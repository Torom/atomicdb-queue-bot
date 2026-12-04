#!/usr/bin/env python3
"""
AtomicDB Minimax Queue Bot
==========================
Automated exploration and queuing of critical minimax leaf nodes
for the Atomic Chess solving project AtomicDB (https://belzedar.duckdns.org/atomicdb/).

How it works:
1. Traverses the Minimax/Negamax game tree starting from a root position (default: start position).
2. Identifies leaf nodes along critical paths (Principal Variations):
   - Within a centipawn tolerance window (strategy 'margin', default: 10 cp)
   - Exactly matching the top evaluation (strategy 'exact')
   - Or using Proof-Number / AND-OR tree logic (strategy 'and_or'):
     * Attacker (White): Explores best winning attempt(s)
     * Defender (Black): Explores all unsolved defensive replies
3. Prioritizes deeper leaves along the main line for maximum leverage on the minimax value.
4. Queues discovered leaves live during traversal via the official AtomicDB API
   ('/atomicdb/api/request-children' with 'select', falling back to '/atomicdb/api/request' for the root),
   logs the result, and continues searching seamlessly.
5. Dynamically updates the minimax tree as new engine evaluations become available.
"""

import argparse
import hashlib
import logging
import os
import re
import stat
import sys
import time
from collections import deque
from dataclasses import dataclass
from heapq import heappop, heappush
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

import requests

import chess
import chess.variant

# Default Server URL
DEFAULT_SERVER = "https://belzedar.duckdns.org/atomicdb"
DEFAULT_START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
REQUEST_CHILDREN_MAX_SELECT = 64

logger = logging.getLogger("AtomicQueueBot")


def canonicalize_fen(fen: str) -> str:
    """
    Standardizes the FEN string to AtomicDB's format:
    Halfmove clock and fullmove number are normalized to '0 1'.
    """
    parts = fen.strip().split()
    if len(parts) >= 4:
        return f"{parts[0]} {parts[1]} {parts[2]} {parts[3]} 0 1"
    return fen


def format_budget(nodes: int) -> str:
    """Formats a node budget into compact human-readable notation (e.g. '128M', '2B')."""
    if nodes >= 1_000_000_000:
        return f"{nodes // 1_000_000_000}B"
    return f"{nodes // 1_000_000}M"


def format_pawns(score_cp: Optional[int], signed: bool = True) -> str:
    """Formats a centipawn integer as a pawn string (e.g. -2032 -> '-20.32', 1980 -> '+19.80')."""
    if score_cp is None:
        return "N/A"
    if score_cp == 0:
        return "0.00"
    pawns = score_cp / 100.0
    return f"{pawns:+.2f}" if signed else f"{pawns:.2f}"


def push_move_fen(board: chess.Board, move: chess.Move) -> str:
    """Applies `move` to a stackless copy of `board` and returns its canonicalized FEN."""
    board_copy = board.copy(stack=False)
    board_copy.push(move)
    return canonicalize_fen(board_copy.fen())


def replay_path(root_fen: str, path: List[str]) -> Tuple[chess.variant.AtomicBoard, Set[str], str]:
    """Replays a UCI path from `root_fen` and returns (board, visited_fens, end_fen)."""
    board = chess.variant.AtomicBoard(root_fen)
    seen_fens: Set[str] = {canonicalize_fen(board.fen())}
    for uci in path:
        board.push(board.parse_uci(uci))
        seen_fens.add(canonicalize_fen(board.fen()))
    return board, seen_fens, canonicalize_fen(board.fen())


def move_tactical_priority(board: chess.Board, move: chess.Move) -> Tuple[int, int, int]:
    """Returns (is_capture, gives_check, is_pawn_move) priority flags using python-chess helpers."""
    return (
        int(board.is_capture(move)),
        int(board.gives_check(move)),
        int(board.piece_type_at(move.from_square) == chess.PAWN),
    )


def move_to_san(board: chess.Board, uci: Optional[str]) -> str:
    """Converts a UCI move to SAN on `board`, falling back to `uci` or '?'."""
    if not uci:
        return "?"
    try:
        return board.san(board.parse_uci(uci))
    except Exception:
        return uci


def format_path_san(root_fen: str, path: List[str]) -> str:
    """Formats a UCI move sequence starting at `root_fen` as numbered SAN."""
    if not path:
        return "(Root)"
    try:
        board = chess.variant.AtomicBoard(root_fen)
        return board.variation_san([chess.Move.from_uci(uci) for uci in path])
    except Exception:
        return " ".join(path)


def wrap_san_path(path_str: str, width: int = 120, indent_len: int = 11, max_cols: int = 7) -> List[str]:
    """
    Formats a SAN variation into aligned full-move columns (`max_cols` per line)
    so move numbers line up vertically across lines without splitting White/Black moves.
    """
    tokens = path_str.split()
    if not tokens:
        return [path_str]

    if not any(tok.endswith(".") or "..." in tok for tok in tokens):
        # Unnumbered fallback (e.g. raw UCI mock paths)
        lines: List[str] = []
        cur = ""
        for tok in tokens:
            cur_cand = tok if not cur else f"{cur} {tok}"
            if len(cur_cand) <= width - indent_len:
                cur = cur_cand
            else:
                if cur:
                    lines.append(cur)
                cur = tok
        if cur:
            lines.append(cur)
        return lines or [path_str]

    def _is_move_num_tok(tok: str) -> bool:
        return bool(re.match(r'^\d+\.(?:\.\..*)?$', tok))

    cell_parts: List[Tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        m_white = re.match(r'^(\d+)\.$', tok)
        m_black_joined = re.match(r'^(\d+)\.\.\.(.+)$', tok)
        m_black_split = re.match(r'^(\d+)\.\.\.$', tok)
        if m_white:
            digits = m_white.group(1)
            if i + 2 < len(tokens) and not _is_move_num_tok(tokens[i + 2]):
                cell_parts.append((digits, f". {tokens[i + 1]} {tokens[i + 2]}"))
                i += 3
            elif i + 1 < len(tokens) and not _is_move_num_tok(tokens[i + 1]):
                cell_parts.append((digits, f". {tokens[i + 1]}"))
                i += 2
            else:
                cell_parts.append((digits, "."))
                i += 1
        elif m_black_joined:
            cell_parts.append((m_black_joined.group(1), f"...{m_black_joined.group(2)}"))
            i += 1
        elif m_black_split:
            digits = m_black_split.group(1)
            if i + 1 < len(tokens) and not _is_move_num_tok(tokens[i + 1]):
                cell_parts.append((digits, f"... {tokens[i + 1]}"))
                i += 2
            else:
                cell_parts.append((digits, "..."))
                i += 1
        else:
            cell_parts.append(("", tok))
            i += 1

    raw_cells = [f"{digits}{rest}" for digits, rest in cell_parts]
    if len(raw_cells) <= max_cols and len(" ".join(raw_cells)) <= width - indent_len:
        return [" ".join(raw_cells)]

    def _format_rows(cols: int) -> Tuple[List[List[str]], List[int]]:
        raw_rows = [cell_parts[r:r + cols] for r in range(0, len(cell_parts), cols)]
        digit_widths = [
            max((len(row[c][0]) for row in raw_rows if c < len(row) and row[c][0]), default=0)
            for c in range(cols)
        ]
        formatted_rows = [
            [
                f"{digits.rjust(digit_widths[c])}{rest}" if digits else rest
                for c, (digits, rest) in enumerate(row)
            ]
            for row in raw_rows
        ]
        col_widths = [
            max((len(row[c]) for row in formatted_rows if c < len(row)), default=0)
            for c in range(cols)
        ]
        return formatted_rows, col_widths

    chosen_rows, chosen_widths = _format_rows(1)
    for cols in range(min(max_cols, len(cell_parts)), 0, -1):
        cand_rows, cand_widths = _format_rows(cols)
        if indent_len + sum(cand_widths) + 2 * (cols - 1) <= width:
            chosen_rows = cand_rows
            chosen_widths = cand_widths
            break

    return [
        "  ".join(
            cell.ljust(chosen_widths[c]) if c < len(row) - 1 else cell
            for c, cell in enumerate(row)
        )
        for row in chosen_rows
    ]


def _parse_move_sequence(base_fen: str, moves_str: Optional[str] = None) -> Tuple[chess.variant.AtomicBoard, List[chess.Move]]:
    """Plays `moves_str` (UCI or SAN) from `base_fen` and returns (end_board, move_list)."""
    board = chess.variant.AtomicBoard(base_fen)
    parsed_moves: List[chess.Move] = []
    if not moves_str:
        return board, parsed_moves

    for token in moves_str.replace(",", " ").split():
        cleaned = token.rstrip(".").strip()
        if not cleaned or cleaned.isdigit():
            continue
        if "." in token:
            token = token.split(".")[-1]
            if not token:
                continue

        try:
            move_obj = board.parse_uci(token)
        except ValueError:
            try:
                move_obj = board.parse_san(token)
            except ValueError as e:
                raise ValueError(f"Could not parse move '{token}' from sequence '{moves_str}': {e}")

        parsed_moves.append(move_obj)
        board.push(move_obj)

    return board, parsed_moves


def resolve_root_fen(base_fen: str, moves_str: Optional[str] = None) -> str:
    """
    Computes the resulting root FEN by playing moves_str (UCI or SAN)
    starting from base_fen.
    """
    board, _ = _parse_move_sequence(base_fen, moves_str)
    return canonicalize_fen(board.fen())


def key_of(fen: str) -> str:
    """Computes the SHA256 key of a position, as used by AtomicDB."""
    return hashlib.sha256(canonicalize_fen(fen).encode('utf-8')).hexdigest()


@dataclass
class LeafCandidate:
    fen: str
    path: List[str]
    depth: int
    score: Optional[int]
    reason: str  # 'not_in_db', 'zero_visits', 'child_zero_visits', 'cycle_exit', 'progress_exit'
    parent_fen: Optional[str] = None
    priority: float = 0.0

    def __lt__(self, other: 'LeafCandidate') -> bool:
        return self.priority < other.priority


class AtomicDBClient:
    """Client for the AtomicDB HTTP API using requests.Session with connection pooling."""

    def __init__(self, base_url: str = DEFAULT_SERVER, username: str = "", password: str = ""):
        self.base_url = base_url.rstrip('/')
        self.username = username
        self.password = password
        self.cache: Dict[str, Optional[dict]] = {}
        self.query_count = 0
        self.last_request_time = 0.0
        self._online_workers_cache: int = 0
        self._online_workers_fetched_at: Optional[float] = None

        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'AtomicMinimaxQueueBot/1.0',
        })

    def close(self):
        """Closes the underlying requests session."""
        self.session.close()

    def _rate_limit(self, min_interval: float = 0.05):
        """
        Enforces a minimum interval between requests (default: 0.05s = 20 req/s)
        to stay safely within Nginx's rate limit of 20 req/s regardless of network RTT.
        """
        now = time.perf_counter()
        elapsed = now - self.last_request_time
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self.last_request_time = time.perf_counter()

    def query(self, fen: str, bypass_cache: bool = False) -> Optional[dict]:
        """
        Queries status and moves of a position (GET /atomicdb/api/query?fen=...).
        Returns None on 404 (position not yet in tree).
        """
        fen = canonicalize_fen(fen)
        if not bypass_cache and fen in self.cache:
            return self.cache[fen]

        self.query_count += 1
        url = f"{self.base_url}/api/query"

        retries = 3
        while retries > 0:
            self._rate_limit()
            try:
                resp = self.session.get(url, params={'fen': fen}, timeout=15)
                if resp.status_code == 200:
                    data = resp.json()
                    self.cache[fen] = data
                    return data
                elif resp.status_code == 404:
                    self.cache[fen] = None
                    return None
                elif resp.status_code in (429, 503):
                    retry_after = int(resp.headers.get('Retry-After', '2'))
                    logger.warning(f"HTTP {resp.status_code} ({resp.reason}) from server. Waiting {retry_after}s...")
                    time.sleep(retry_after)
                    retries -= 1
                    continue
                else:
                    logger.error(f"HTTP error {resp.status_code} querying {fen}: {resp.reason}")
                    return None
            except requests.RequestException as e:
                logger.error(f"Network error querying {fen}: {e}")
                time.sleep(1)
                retries -= 1

        return None

    def request_analysis(
        self,
        fen: str,
        budget: Optional[int] = None,
        only_if_missing: bool = True
    ) -> dict:
        """
        Queues a position for analysis (POST /atomicdb/api/request).
        """
        fen = canonicalize_fen(fen)
        post_data = {'fen': fen}
        if only_if_missing:
            post_data['only_if_missing'] = '1'
        if self.username and self.password:
            post_data['username'] = self.username
            post_data['password'] = self.password
        if budget is not None:
            post_data['budget'] = str(budget)

        self._rate_limit()
        url = f"{self.base_url}/api/request"
        try:
            resp = self.session.post(url, data=post_data, timeout=15)
            try:
                return resp.json()
            except Exception:
                return {'status': 'http_error', 'code': resp.status_code, 'reason': resp.reason}
        except requests.RequestException as e:
            return {'status': 'error', 'reason': str(e)}

    def request_children(
        self,
        fen: str,
        select: List[str],
        budget: Optional[int] = None,
        only_if_missing: bool = True
    ) -> dict:
        """
        Queues selected child moves of a parent position in one batch
        (POST /atomicdb/api/request-children).
        """
        fen = canonicalize_fen(fen)
        post_data = {
            'fen': fen,
            'select': ','.join(select),
        }
        if only_if_missing:
            post_data['only_if_missing'] = '1'
        if self.username and self.password:
            post_data['username'] = self.username
            post_data['password'] = self.password
        if budget is not None:
            post_data['budget'] = str(budget)

        url = f"{self.base_url}/api/request-children"
        retries = 3
        while retries > 0:
            self._rate_limit()
            try:
                resp = self.session.post(url, data=post_data, timeout=15)
                data = None
                try:
                    data = resp.json()
                except Exception:
                    data = None

                # PR #313: queue-full-account returns HTTP 429 with Retry-After: 300;
                # return it immediately as an application status instead of sleeping/retrying.
                if isinstance(data, dict) and data.get('status') in ('queue-full-account', 'queue-full'):
                    return data

                if resp.status_code == 429 or (
                    resp.status_code == 503 and 'Retry-After' in resp.headers
                ):
                    try:
                        retry_after = int(resp.headers.get('Retry-After', '2'))
                    except ValueError:
                        retry_after = 2
                    logger.warning(
                        f"HTTP {resp.status_code} ({resp.reason}) on request-children. "
                        f"Waiting {retry_after}s..."
                    )
                    time.sleep(retry_after)
                    retries -= 1
                    continue

                if data is not None:
                    return data
                return {'status': 'http_error', 'code': resp.status_code, 'reason': resp.reason}
            except requests.RequestException as e:
                return {'status': 'error', 'reason': str(e)}

        return {'status': 'http_error', 'code': 503, 'reason': 'max retries exceeded'}

    def my_queue_info(
        self,
        limit: int = 200,
        offset: int = 0,
        page: Optional[int] = None,
    ) -> Optional[dict]:
        """
        Retrieves the account's queue summary and task slice (POST /atomicdb/api/my-queue/).
        Returns the dict with `tasks`, `total_own`, `total_backed`, `page`,
        `total_pages`, and `max_queue_tasks`, or None on error.
        """
        if not self.username or not self.password:
            return {
                'tasks': [],
                'total_own': 0,
                'total_backed': 0,
                'page': 1,
                'total_pages': 0,
                'max_queue_tasks': 0,
            }

        post_data: Dict[str, Any] = {
            'username': self.username,
            'password': self.password,
        }
        if limit != 200:
            post_data['limit'] = str(max(0, int(limit)))
        if page is not None:
            post_data['page'] = str(max(1, int(page)))
        elif offset > 0:
            post_data['offset'] = str(int(offset))

        self._rate_limit()
        url = f"{self.base_url}/api/my-queue/"
        try:
            resp = self.session.post(url, data=post_data, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                if not isinstance(data, dict):
                    logger.warning(f"Unexpected my-queue payload type: {type(data).__name__}")
                    return None
                if 'error' in data:
                    logger.warning(f"my-queue reported error: {data['error']}")
                    return None
                return {
                    'tasks': data.get('tasks', []),
                    'total_own': int(data['total_own']),
                    'total_backed': int(data['total_backed']),
                    'page': int(data['page']),
                    'total_pages': int(data['total_pages']),
                    'max_queue_tasks': int(data['max_queue_tasks']),
                }
            elif resp.status_code in (429, 503):
                retry_after = int(resp.headers.get('Retry-After', '2'))
                logger.warning(f"HTTP {resp.status_code} ({resp.reason}) on my-queue. Waiting {retry_after}s...")
                time.sleep(retry_after)
                return None
            else:
                logger.warning(f"HTTP {resp.status_code} on my-queue: {resp.reason}")
                return None
        except requests.RequestException as e:
            logger.warning(f"Could not retrieve 'my-queue' ({e}). Retrying in next interval...")
            return None

    def my_queue(self) -> Optional[List[dict]]:
        """
        Retrieves the account's task list (POST /atomicdb/api/my-queue/).
        Returns the list of tasks (found under 'tasks' in the server response).
        """
        info = self.my_queue_info()
        return None if info is None else info['tasks']

    def my_workers_online(self) -> Optional[int]:
        """
        Queries active workers for the account (POST /atomicdb/api/my-workers/).
        Returns the number of online workers, or None on error.
        """
        if not self.username or not self.password:
            return 0

        post_data = {
            'username': self.username,
            'password': self.password,
        }
        self._rate_limit()
        url = f"{self.base_url}/api/my-workers/"
        try:
            resp = self.session.post(url, data=post_data, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    if 'error' in data:
                        logger.warning(f"my-workers reported error: {data['error']}")
                        return None
                    online_val = data.get('online')
                    if isinstance(online_val, int):
                        return max(0, online_val)
                    workers = data.get('workers')
                    if isinstance(workers, list):
                        return sum(1 for w in workers if isinstance(w, dict) and w.get('online'))
                return 0
            elif resp.status_code in (429, 503):
                retry_after = int(resp.headers.get('Retry-After', '2'))
                logger.warning(f"HTTP {resp.status_code} ({resp.reason}) on my-workers. Waiting {retry_after}s...")
                time.sleep(retry_after)
                return None
            else:
                logger.warning(f"HTTP {resp.status_code} on my-workers: {resp.reason}")
                return None
        except requests.RequestException as e:
            logger.warning(f"Could not retrieve 'my-workers' ({e}). Using cached count...")
            return None

    def get_online_workers_cached(self, refresh_interval: float = 600.0) -> int:
        """
        Returns the cached count of online workers, refreshing `/api/my-workers/`
        at most once per `refresh_interval` seconds (default: 10 minutes).
        """
        if not self.username or not self.password:
            return 0
        now = time.monotonic()
        if self._online_workers_fetched_at is None or (now - self._online_workers_fetched_at) >= refresh_interval:
            res = self.my_workers_online()
            if res is not None:
                self._online_workers_cache = res
                self._online_workers_fetched_at = now
                logger.info(f"[Workers] {res} online -> queue trigger threshold: <= {res // 2} waiting.")
        return self._online_workers_cache

    def live_request(self, key: str) -> Optional[dict]:
        """
        Queries the live status of a task (GET /atomicdb/api/live-request/<key>/).
        Returns e.g. {'live': True, 'text': ..., 'chip': ...} or {'live': False}.
        """
        self._rate_limit()
        url = f"{self.base_url}/api/live-request/{key}/"
        try:
            resp = self.session.get(url, timeout=10)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 404:
                return {'live': False}
            logger.warning(f"HTTP {resp.status_code} in live-request for {key}: {resp.reason}")
            return None
        except requests.RequestException as e:
            logger.warning(f"Error in live-request for {key}: {e}")
            return None

    def cancel_task(self, task_id: int) -> dict:
        """
        Withdraws a task from the queue (POST /atomicdb/api/queue-cancel/<task_id>/).
        """
        if not self.username or not self.password:
            return {'status': 'unauthorized', 'reason': 'No credentials provided'}

        post_data = {
            'username': self.username,
            'password': self.password
        }
        self._rate_limit()
        url = f"{self.base_url}/api/queue-cancel/{task_id}/"
        try:
            resp = self.session.post(url, data=post_data, timeout=15)
            return resp.json()
        except requests.RequestException as e:
            return {'status': 'error', 'reason': str(e)}

    def get_roots_extremes(self) -> Optional[dict]:
        """
        Retrieves root and opening record extremes (GET /atomicdb/api/roots).
        Returns the parsed JSON response or None on error.
        """
        self._rate_limit()
        url = f"{self.base_url}/api/roots"
        try:
            resp = self.session.get(url, timeout=15)
            if resp.status_code == 200:
                return resp.json()
            logger.warning(f"HTTP {resp.status_code} in /api/roots: {resp.reason}")
            return None
        except requests.RequestException as e:
            logger.warning(f"Error fetching /api/roots: {e}")
            return None

    def get_position_record(
        self,
        key: Optional[str] = None,
        fen: Optional[str] = None
    ) -> Optional[dict]:
        """
        Finds the record extreme for a given position key or FEN in /api/roots.
        Returns a dictionary with 'key', 'label', 'value', 'best_value', 'worst_value', etc.
        """
        data = self.get_roots_extremes()
        if not data:
            return None

        target_key = key
        if not target_key and fen:
            target_key = key_of(fen)

        all_positions = data.get('positions', []) + data.get('openings', [])
        for p in all_positions:
            if target_key and p.get('key') == target_key:
                return p
        return None


def resolve_attacker_stm(
    root_stm: str,
    root_score: Optional[int],
    attacker_arg: str = "auto"
) -> str:
    """
    Determines which side ('w' or 'b') acts as the attacker (OR node).
    Explicit 'w'/'b' overrides auto-detection. In 'auto' mode, the side with
    positive advantage at the root (using STM-POV root_score) is the attacker;
    for 0 cp or unknown scores, defaults to 'w'.
    """
    if attacker_arg in ("w", "b"):
        return attacker_arg
    if root_score is not None:
        if root_score > 0:
            return root_stm
        if root_score < 0:
            return "b" if root_stm == "w" else "w"
    return "w"


def _to_attacker_pov(score: Optional[int], node_stm: str, attacker_stm: str) -> Optional[int]:
    """Converts a node STM-POV centipawn score into `attacker_stm`-POV."""
    if score is None:
        return None
    return score if node_stm == attacker_stm else -score


class MinimaxFrontierExplorer:
    """Traverses the game tree and determines critical leaf nodes."""

    def __init__(
        self,
        client: AtomicDBClient,
        strategy: str = "target",
        target_score: Optional[int] = None,
        margin_cp: int = 10,
        defender_branching: int = -1,
        max_depth: int = 0,
        max_leaves: int = 0,
        max_queries: int = 0,
        skip_zero_cp: bool = True,
        min_score: Optional[int] = None,
        max_no_progress: int = 100,
        attacker_stm: Optional[str] = None
    ):
        self.client = client
        self.strategy = strategy
        self.target_score = target_score
        self.margin_cp = margin_cp
        self.defender_branching = defender_branching
        self.max_depth = max_depth  # 0 = unlimited
        self.max_leaves = max_leaves  # 0 = unlimited
        self.max_queries = max_queries  # 0 = unlimited
        self.skip_zero_cp = skip_zero_cp
        self.min_score = min_score
        self.max_no_progress = max_no_progress  # 0 = disabled
        self.attacker_stm = attacker_stm  # 'w', 'b', or None (auto from root score)
        self.known_analyzed_fens: Set[str] = set()

    def _effective_defender_branching(self, has_split: bool = False) -> int:
        """
        Resolves max defensive moves for a node based on whether a real defender
        split has already occurred on the path from the root (`has_split`).
        Fixed `defender_branching >= 0` returns itself (`0` = unlimited).
        Auto mode (`defender_branching < 0`) expands all target moves until and including
        the first real defender split (`has_split == False -> 0`), then caps all
        downstream AND nodes (both PV and off-PV) at `2` (`has_split == True -> 2`).
        """
        if self.defender_branching >= 0:
            return self.defender_branching
        return 2 if has_split else 0

    def _is_real_defender_split(self, board: chess.variant.AtomicBoard, selected_moves: List[dict]) -> bool:
        """
        Returns True if `selected_moves` diverge into at least 2 distinct positions
        after the attacker's immediate reply (ignoring fake explosion transpositions
        where all candidate replies collapse to the exact same position).
        """
        if len(selected_moves) < 2:
            return False
        distinct_targets: Set[str] = set()
        for m in selected_moves:
            uci = m.get('uci')
            if not uci:
                continue
            try:
                b_child = board.copy(stack=False)
                b_child.push(chess.Move.from_uci(uci))
                child_fen = canonicalize_fen(b_child.fen())
            except Exception:
                continue
            target_fen = child_fen
            child_data = self.client.query(child_fen)
            if child_data and child_data.get('visits', 0) > 0:
                w_bm = child_data.get('best_move')
                if w_bm:
                    try:
                        b_child.push(chess.Move.from_uci(w_bm))
                        target_fen = canonicalize_fen(b_child.fen())
                    except Exception:
                        pass
            distinct_targets.add(target_fen)
            if len(distinct_targets) >= 2:
                return True
        return False

    @staticmethod
    def _emit_leaves(
        batch: List[LeafCandidate],
        on_leaf: Optional[Callable[[LeafCandidate], None]],
        on_leaves: Optional[Callable[[List[LeafCandidate]], None]],
    ) -> None:
        """Dispatches a discovered leaf batch to `on_leaves` or falls back to `on_leaf`."""
        if not batch:
            return
        if on_leaves:
            on_leaves(batch)
        elif on_leaf:
            for leaf in batch:
                on_leaf(leaf)

    def rebackprop_cache(self, root_fen: Optional[str] = None) -> int:
        """
        Recomputes negamax scores/statuses bottom-up across all nodes currently
        in `self.client.cache` so fresh leaf evaluations propagate locally even
        when the server's deferred propagation queue lags behind.
        When `root_fen` is provided, computes SCCs and excludes true cycle
        back/cross edges (`scc_id(child) == scc_id(parent)` and
        `depth(child) <= depth(parent)`) to avoid repetition echo loops while
        still propagating across acyclic DAG transpositions.
        Returns the number of parent nodes whose score/best_move/status changed.
        """
        cache = self.client.cache
        orig_scores: Dict[str, Optional[int]] = {}
        orig_best_moves: Dict[str, Optional[str]] = {}
        raw_edges: Dict[str, List[Tuple[int, str, str]]] = {}
        stale_bm_nodes: Set[str] = set()

        def _is_best_move_stale(node_data: dict) -> bool:
            bm_uci = node_data.get('best_move')
            if not bm_uci:
                return False
            node_moves = node_data.get('moves') or []
            bm_m = next((m for m in node_moves if m.get('uci') == bm_uci), None)
            if not bm_m or bm_m.get('floor', False):
                return False
            if bm_m.get('visits', 0) <= 0 and bm_m.get('status', 'UNKNOWN') == 'UNKNOWN':
                return False
            bm_score = bm_m.get('score')
            return bm_score is not None and bm_score != node_data.get('score')

        for fen, data in list(cache.items()):
            if not data or data.get('status', 'UNKNOWN') != 'UNKNOWN':
                continue
            orig_scores[fen] = data.get('score')
            orig_best_moves[fen] = data.get('best_move')
            if data.get('visits', 0) <= 0:
                continue
            moves = data.get('moves')
            if not moves:
                continue
            try:
                board = chess.variant.AtomicBoard(fen)
            except Exception:
                continue

            edges_list: List[Tuple[int, str, str]] = []
            for move_idx, m in enumerate(moves):
                uci = m.get('uci')
                if not uci:
                    continue
                try:
                    mv = chess.Move.from_uci(uci)
                    board.push(mv)
                    child_fen = canonicalize_fen(board.fen())
                    board.pop()
                except Exception:
                    continue
                if cache.get(child_fen) is not None:
                    edges_list.append((move_idx, uci, child_fen))
            if edges_list:
                raw_edges[fen] = edges_list
            if _is_best_move_stale(data):
                stale_bm_nodes.add(fen)

        depth_from_root: Dict[str, int] = {}
        if root_fen:
            canon_root = canonicalize_fen(root_fen)
            if cache.get(canon_root) is not None:
                depth_from_root[canon_root] = 0
                bfs = deque([canon_root])
                while bfs:
                    cur_f = bfs.popleft()
                    cur_d = depth_from_root[cur_f]
                    for _mi, _u, ch_f in raw_edges.get(cur_f, ()):
                        if ch_f not in depth_from_root:
                            depth_from_root[ch_f] = cur_d + 1
                            bfs.append(ch_f)

        scc_id: Dict[str, int] = {}
        if depth_from_root:
            index_map: Dict[str, int] = {}
            lowlink: Dict[str, int] = {}
            on_stack: Set[str] = set()
            tarjan_stack: List[str] = []
            next_idx = 0
            next_scc = 0

            for start_fen in depth_from_root:
                if start_fen in index_map:
                    continue
                call_stack: List[Tuple[str, int]] = [(start_fen, 0)]
                index_map[start_fen] = lowlink[start_fen] = next_idx
                next_idx += 1
                tarjan_stack.append(start_fen)
                on_stack.add(start_fen)

                while call_stack:
                    v, edge_pos = call_stack[-1]
                    v_edges = raw_edges.get(v, ())
                    if edge_pos < len(v_edges):
                        call_stack[-1] = (v, edge_pos + 1)
                        w = v_edges[edge_pos][2]
                        if w not in depth_from_root:
                            continue
                        if w not in index_map:
                            index_map[w] = lowlink[w] = next_idx
                            next_idx += 1
                            tarjan_stack.append(w)
                            on_stack.add(w)
                            call_stack.append((w, 0))
                        elif w in on_stack and index_map[w] < lowlink[v]:
                            lowlink[v] = index_map[w]
                    else:
                        call_stack.pop()
                        if call_stack:
                            parent_v = call_stack[-1][0]
                            if lowlink[v] < lowlink[parent_v]:
                                lowlink[parent_v] = lowlink[v]
                        if lowlink[v] == index_map[v]:
                            cid = next_scc
                            next_scc += 1
                            while True:
                                w = tarjan_stack.pop()
                                on_stack.remove(w)
                                scc_id[w] = cid
                                if w == v:
                                    break

        graph: Dict[str, List[Tuple[int, str, str]]] = {}
        back_edge_ucis: Dict[str, Set[str]] = {}
        for fen, edges_list in raw_edges.items():
            parent_d = depth_from_root.get(fen)
            if parent_d is not None:
                fwd_edges: List[Tuple[int, str, str]] = []
                back_ucis: Set[str] = set()
                parent_scc = scc_id.get(fen)
                for item in edges_list:
                    child_fen = item[2]
                    child_d = depth_from_root.get(child_fen)
                    if (
                        child_d is not None
                        and child_d <= parent_d
                        and parent_scc is not None
                        and parent_scc == scc_id.get(child_fen)
                    ):
                        back_ucis.add(item[1])
                    else:
                        fwd_edges.append(item)
                if back_ucis:
                    back_edge_ucis[fen] = back_ucis
                if fwd_edges or fen in stale_bm_nodes:
                    graph[fen] = fwd_edges
            else:
                graph[fen] = edges_list

        for fen in stale_bm_nodes:
            if fen not in graph:
                graph[fen] = []

        if not graph:
            return 0

        updated_fens: Set[str] = set()
        for _ in range(64):
            changed = False
            for fen, edges_list in graph.items():
                data = cache.get(fen)
                if not data or data.get('status', 'UNKNOWN') != 'UNKNOWN':
                    continue
                parent_stm = fen.split()[1] if len(fen.split()) > 1 else 'w'
                moves = data.get('moves', [])
                copied_data: Optional[dict] = None
                copied_moves: Optional[List[dict]] = None
                edge_updated = False

                for move_idx, _uci, child_fen in edges_list:
                    child_data = cache.get(child_fen)
                    if not child_data:
                        continue
                    child_visits = child_data.get('visits', 0)
                    child_status = child_data.get('status', 'UNKNOWN')
                    if child_visits <= 0 and child_status == 'UNKNOWN':
                        continue

                    if child_status == 'DRAW':
                        fresh_score: Optional[int] = 0
                    elif child_status == 'WHITE_WIN':
                        fresh_score = 30000 if parent_stm == 'w' else -30000
                    elif child_status == 'BLACK_WIN':
                        fresh_score = 30000 if parent_stm == 'b' else -30000
                    else:
                        c_score = child_data.get('score')
                        fresh_score = -c_score if c_score is not None else None

                    cur_m = (copied_moves if copied_moves is not None else moves)[move_idx]
                    new_m_score = fresh_score if fresh_score is not None else cur_m.get('score')
                    new_m_visits = max(cur_m.get('visits', 0), child_visits)
                    new_m_borrowed = False if child_visits > 0 else cur_m.get('borrowed', False)

                    if (
                        new_m_score != cur_m.get('score')
                        or child_status != cur_m.get('status', 'UNKNOWN')
                        or new_m_visits != cur_m.get('visits', 0)
                        or new_m_borrowed != cur_m.get('borrowed', False)
                    ):
                        if copied_data is None:
                            copied_data = dict(data)
                            copied_moves = list(moves)
                        m_copy = dict(cur_m)
                        m_copy['score'] = new_m_score
                        m_copy['status'] = child_status
                        m_copy['visits'] = new_m_visits
                        m_copy['borrowed'] = new_m_borrowed
                        copied_moves[move_idx] = m_copy
                        edge_updated = True

                if not edge_updated:
                    if not _is_best_move_stale(data):
                        continue
                    copied_data = dict(data)
                    copied_moves = list(moves)
                elif copied_data is None or copied_moves is None:
                    continue

                orig_s = orig_scores.get(fen)
                orig_bm = orig_best_moves.get(fen)
                back_ucis = back_edge_ucis.get(fen)
                trusted = [
                    m for m in copied_moves
                    if not m.get('floor', False)
                    and m.get('score') is not None
                    and not (
                        m.get('visits', 0) == 0
                        and m.get('status', 'UNKNOWN') == 'UNKNOWN'
                        and orig_s is not None
                        and m['score'] > orig_s
                    )
                ]
                if back_ucis:
                    trusted_no_back = [m for m in trusted if m.get('uci') not in back_ucis]
                    if trusted_no_back:
                        trusted = trusted_no_back

                new_score = copied_data.get('score')
                new_best = copied_data.get('best_move')
                best_m: Optional[dict] = None
                if trusted:
                    best_m = max(
                        trusted,
                        key=lambda m: (
                            m['score'],
                            1 if m.get('uci') == orig_bm else 0,
                            1 if m.get('visits', 0) > 0 else 0,
                            m.get('visits', 0),
                        ),
                    )
                    new_score = best_m['score']
                    new_best = best_m.get('uci')

                win_status = 'WHITE_WIN' if parent_stm == 'w' else 'BLACK_WIN'
                loss_status = 'BLACK_WIN' if parent_stm == 'w' else 'WHITE_WIN'
                new_status = copied_data.get('status', 'UNKNOWN')
                if best_m is not None and best_m.get('status') == win_status:
                    new_status = win_status
                elif copied_moves and all(m.get('status') == loss_status for m in copied_moves):
                    new_status = loss_status

                copied_data['moves'] = copied_moves
                node_changed = (
                    new_score != data.get('score')
                    or new_best != data.get('best_move')
                    or new_status != data.get('status', 'UNKNOWN')
                )
                copied_data['score'] = new_score
                copied_data['best_move'] = new_best
                copied_data['status'] = new_status
                cache[fen] = copied_data

                if node_changed:
                    updated_fens.add(fen)
                    changed = True

            if not changed:
                break

        return len(updated_fens)

    def explore(
        self,
        root_fen: str,
        on_leaf: Optional[Callable[[LeafCandidate], None]] = None,
        on_leaves: Optional[Callable[[List[LeafCandidate]], None]] = None,
    ) -> List[LeafCandidate]:
        """
        Executes a Best-First / Priority-Queue search starting from root_fen.
        If on_leaves (or on_leaf) is provided, discovered leaf nodes are immediately
        passed to this callback (e.g. for live batch queuing and logging).
        Returns prioritized LeafCandidate objects.
        """
        root_fen = canonicalize_fen(root_fen)
        root_stm = root_fen.split()[1] if len(root_fen.split()) > 1 else 'w'
        if self.attacker_stm in ('w', 'b'):
            attacker_stm = self.attacker_stm
        else:
            root_data = self.client.query(root_fen)
            root_score = root_data.get('score') if root_data else None
            attacker_stm = resolve_attacker_stm(root_stm, root_score)
        seen_leaves: Set[str] = set()
        visited_nodes: Set[str] = set()
        cycle_attacker_events: List[Tuple[int, List[str]]] = []
        no_progress_events: List[Tuple[int, int, List[str], bool]] = []

        # Effective min_score:
        # If user explicitly specified min_score, use it.
        # Otherwise, dynamically determine it from the attacker's root advantage:
        # If the attacker is ahead (> 0 cp in attacker POV), protect that advantage (>= 1 cp).
        effective_min_score: Optional[int] = self.min_score
        min_score_initialized = (self.min_score is not None)

        # Frontier node tuple:
        # (priority, depth, path, path_fens, fen, is_pv, no_progress_plies, last_progress_depth, parent_fen)
        initial_nodes = [(0.0, 0, [], {root_fen}, root_fen, True, 0, 0, "")]
        leaves, effective_min_score, min_score_initialized = self._traverse_frontier(
            initial_nodes=initial_nodes,
            root_stm=root_stm,
            attacker_stm=attacker_stm,
            effective_min_score=effective_min_score,
            min_score_initialized=min_score_initialized,
            seen_leaves=seen_leaves,
            visited_nodes=visited_nodes,
            cycle_attacker_events=cycle_attacker_events,
            no_progress_events=no_progress_events,
            on_leaf=on_leaf,
            on_leaves=on_leaves,
            max_leaves_limit=self.max_leaves,
            log_first_defender_split=True,
        )

        # 50-move / Non-Progress Recovery:
        # If PV or all active branches hit max_no_progress without finding open leaves,
        # steer the attacker away from the shuffling trap toward real progress moves
        # (and deepen promising progress alternatives across cycles).
        pv_hit_no_progress = any(ev[3] for ev in no_progress_events)
        if (not leaves or pv_hit_no_progress) and no_progress_events:
            if self.max_leaves == 0 or len(leaves) < self.max_leaves:
                remaining_leaves = (self.max_leaves - len(leaves)) if self.max_leaves > 0 else 0
                progress_leaves = self._recover_no_progress_branches(
                    root_fen=root_fen,
                    root_stm=root_stm,
                    attacker_stm=attacker_stm,
                    effective_min_score=effective_min_score,
                    seen_leaves=seen_leaves,
                    visited_nodes=visited_nodes,
                    no_progress_events=no_progress_events,
                    on_leaf=on_leaf,
                    on_leaves=on_leaves,
                    max_leaves_remaining=remaining_leaves
                )
                leaves.extend(progress_leaves)

        # Cycle Trap Recovery (Cycle-Exit Recovery):
        # If minimax search found no open leaves because all active branches
        # starved in closed repetition cycles:
        # Extract unanalyzed exit moves ('cycle_exit') from attacker cycle nodes
        # to actively break the cycle in the database!
        if not leaves and cycle_attacker_events:
            cycle_attacker_events.sort(key=lambda item: item[0], reverse=True)
            max_recovery = 5 if (self.max_leaves == 0 or self.max_leaves > 5) else self.max_leaves

            candidate_exits = []
            seen_cand_fens = set()
            for att_depth, att_path in cycle_attacker_events:
                if len(candidate_exits) >= max_recovery * 3:
                    break
                try:
                    b_att, _, att_fen = replay_path(root_fen, att_path)
                except Exception:
                    continue

                att_data = self.client.query(att_fen)
                if not att_data:
                    continue

                att_node_score = att_data.get('score')
                min_cycle_score: Optional[int] = None
                if self.strategy == "target" and self.target_score is not None:
                    ref_score = min(self.target_score, att_node_score) if att_node_score is not None else self.target_score
                    min_cycle_score = ref_score - max(self.margin_cp, 100)

                for m in att_data.get('moves', []):
                    uci = m.get('uci')
                    if not uci or m.get('floor', False) or m.get('status') not in ('UNKNOWN', None):
                        continue
                    if m.get('visits', 0) > 0:
                        continue
                    m_score = m.get('score')
                    if self.skip_zero_cp and m_score is not None and m_score == 0:
                        continue
                    if effective_min_score is not None and m_score is not None and m_score < effective_min_score:
                        continue
                    if min_cycle_score is not None:
                        if m_score is not None and m_score < min_cycle_score:
                            continue
                        if m_score is None and self.margin_cp > 0:
                            continue

                    try:
                        move_obj = b_att.parse_uci(uci)
                        cand_fen = push_move_fen(b_att, move_obj)
                    except Exception:
                        continue

                    if cand_fen in seen_leaves or cand_fen in seen_cand_fens or cand_fen in self.known_analyzed_fens:
                        continue
                    seen_cand_fens.add(cand_fen)

                    prio_score = m_score if m_score is not None else -9999
                    prio_tuple = (prio_score, *move_tactical_priority(b_att, move_obj))
                    candidate_exits.append((prio_tuple, att_depth + 1, att_path + [uci], cand_fen, m, att_fen))

            if candidate_exits:
                candidate_exits.sort(key=lambda x: x[0], reverse=True)
                exit_groups: Dict[Optional[str], List[LeafCandidate]] = {}
                for _, depth_val, path_val, cand_fen, m_dict, parent_fen_val in candidate_exits[:max_recovery]:
                    if cand_fen not in seen_leaves:
                        seen_leaves.add(cand_fen)
                        leaf = LeafCandidate(
                            fen=cand_fen,
                            path=path_val,
                            depth=depth_val,
                            score=m_dict.get('score'),
                            reason='cycle_exit',
                            parent_fen=parent_fen_val,
                            priority=-depth_val * 1000.0
                        )
                        leaves.append(leaf)
                        exit_groups.setdefault(parent_fen_val, []).append(leaf)

                for group in exit_groups.values():
                    self._emit_leaves(group, on_leaf, on_leaves)

                if leaves:
                    logger.info(
                        f"Cycle trap resolved: {len(leaves)} unanalyzed exit moves ('cycle_exit') "
                        f"found at depth {leaves[0].depth} to break repetition."
                    )

        # Sort leaves: most important and deepest along main variation first
        leaves.sort(key=lambda l: l.priority)
        return leaves

    def _resolve_effective_visits(self, move: dict, child_fen: str) -> int:
        """Returns cached visit count when available (>0), otherwise the parent edge's visits."""
        cached_child = self.client.cache.get(child_fen)
        if cached_child is not None and cached_child.get('visits', 0) > 0:
            return cached_child['visits']
        return move.get('visits', 0)

    def _is_no_progress_draw_active(self, effective_min_score: Optional[int]) -> bool:
        """Returns True if hitting max_no_progress should be pruned as a 50-move draw."""
        if self.max_no_progress <= 0:
            return False
        return (
            self.skip_zero_cp
            or (self.strategy == "target" and self.target_score is not None and self.target_score > 0)
            or (effective_min_score is not None and effective_min_score > 0)
        )

    def _traverse_frontier(
        self,
        initial_nodes: List[Tuple[float, int, List[str], Set[str], str, bool, int, int, str]],
        root_stm: str,
        attacker_stm: str,
        effective_min_score: Optional[int],
        min_score_initialized: bool,
        seen_leaves: Set[str],
        visited_nodes: Set[str],
        cycle_attacker_events: List[Tuple[int, List[str]]],
        no_progress_events: List[Tuple[int, int, List[str], bool]],
        on_leaf: Optional[Callable[[LeafCandidate], None]] = None,
        on_leaves: Optional[Callable[[List[LeafCandidate]], None]] = None,
        max_leaves_limit: int = 0,
        log_first_defender_split: bool = False,
    ) -> Tuple[List[LeafCandidate], Optional[int], bool]:
        """Executes priority-queue minimax traversal from initial_nodes and returns discovered leaves."""
        attacker_parity = 0 if attacker_stm == root_stm else 1
        leaves: List[LeafCandidate] = []
        frontier: List[Tuple[float, int, List[str], Set[str], str, bool, int, int, str, int, Tuple[dict, ...], int, bool]] = []
        push_seq = 0
        pv_below_target = False
        pv_end_fallback_leaf: Optional[LeafCandidate] = None

        def _push_frontier(
            item: Tuple[float, int, List[str], Set[str], str, bool, int, int, str],
            tokens: Tuple[dict, ...],
            node_branch_depth: int = 0,
            node_has_split: bool = False,
        ) -> None:
            nonlocal push_seq
            for tok in tokens:
                tok['open_nodes'] += 1
            push_seq += 1
            heappush(frontier, (*item, push_seq, tokens, node_branch_depth, node_has_split))

        def _mark_tokens_work(tokens: Tuple[dict, ...]) -> None:
            for tok in tokens:
                tok['found_work'] = True

        def _release_tokens(tokens: Tuple[dict, ...]) -> None:
            for tok in reversed(tokens):
                tok['open_nodes'] -= 1
                if (
                    tok['open_nodes'] == 0
                    and not tok['found_work']
                    and not (max_leaves_limit > 0 and len(leaves) >= max_leaves_limit)
                    and not (self.max_queries > 0 and self.client.query_count >= self.max_queries)
                ):
                    refund = bool(
                        tok.get('was_refill', False)
                        and tok.get('transposition_hit', False)
                    )
                    tok['refill_one'](refund_budget=refund)

        def _step_node(
            priority: float,
            depth: int,
            path: List[str],
            path_fens: Set[str],
            fen: str,
            is_pv: bool,
            no_progress_plies: int,
            last_progress_depth: int,
            parent_fen_str: str,
            branch_tokens: Tuple[dict, ...],
            branch_depth: int,
            has_split: bool,
        ) -> None:
            nonlocal effective_min_score, min_score_initialized, pv_below_target, pv_end_fallback_leaf

            if self.max_depth > 0 and depth > self.max_depth:
                return

            if depth > 0 and self._is_no_progress_draw_active(effective_min_score) and no_progress_plies >= self.max_no_progress:
                _mark_tokens_work(branch_tokens)
                return

            if fen in visited_nodes:
                for tok in branch_tokens:
                    tok['transposition_hit'] = True
                return
            visited_nodes.add(fen)

            data = self.client.query(fen)
            if not data:
                # Position does not yet exist in DB -> leaf node!
                if fen not in seen_leaves:
                    seen_leaves.add(fen)
                    leaf = LeafCandidate(
                        fen=fen,
                        path=path,
                        depth=depth,
                        score=None,
                        reason='not_in_db',
                        parent_fen=parent_fen_str or None,
                        priority=priority
                    )
                    leaves.append(leaf)
                    self._emit_leaves([leaf], on_leaf, on_leaves)
                    if leaf.fen not in self.known_analyzed_fens:
                        _mark_tokens_work(branch_tokens)
                return

            status = data.get('status', 'UNKNOWN')
            if status != 'UNKNOWN':
                # Already proven (WHITE_WIN, BLACK_WIN, DRAW) -> branch closed/solved!
                return

            # Side to move
            stm = fen.split()[1] if len(fen.split()) > 1 else 'w'
            visits = data.get('visits', 0)
            moves = data.get('moves', [])
            best_move = data.get('best_move')
            node_score = data.get('score')

            if is_pv and self.strategy == "target" and self.target_score is not None:
                att_pv_score = _to_attacker_pov(node_score, stm, attacker_stm)
                if att_pv_score is None or att_pv_score < self.target_score:
                    pv_below_target = True

            if not min_score_initialized and depth == 0:
                min_score_initialized = True
                att_root_score = _to_attacker_pov(node_score, stm, attacker_stm)
                if att_root_score is not None and att_root_score > 0:
                    effective_min_score = 1
                else:
                    effective_min_score = None

            # 0 cp / loss check for existing nodes:
            if depth == 0 and self.skip_zero_cp and node_score is not None and node_score == 0:
                logger.info("Root position has score 0.00. With --skip-zero-cp, no tree will be explored.")
                return

            if not is_pv:
                if self.skip_zero_cp and node_score is not None and node_score == 0:
                    return
                if effective_min_score is not None and node_score is not None and stm == attacker_stm and node_score < effective_min_score:
                    return

            if visits == 0:
                # Position exists in DB but has 0 visits -> leaf node!
                if fen in self.known_analyzed_fens:
                    return
                if self.skip_zero_cp and node_score is not None and node_score == 0:
                    return
                if effective_min_score is not None and stm == attacker_stm and node_score is not None and node_score < effective_min_score:
                    return

                # In target strategy, evaluate the leaf strictly against the target score:
                if self.strategy == "target" and self.target_score is not None and node_score is not None:
                    # If this is the root FEN itself (depth == 0) and has 0 visits, always queue it!
                    if depth > 0:
                        # Bottleneck search: We only queue leaves that prevent us from achieving target!
                        # If the leaf score already suffices for target (Attacker >= target), do not queue!
                        # 1. Attacker (stm == attacker_stm): Attacker score is node_score
                        # 2. Defender (stm != attacker_stm): Attacker score is -node_score (>= target iff node_score <= -target)
                        leaf_meets_target = (
                            (stm == attacker_stm and node_score >= self.target_score)
                            or (stm != attacker_stm and node_score <= -self.target_score)
                        )
                        if leaf_meets_target:
                            if is_pv and pv_below_target and pv_end_fallback_leaf is None and fen not in seen_leaves:
                                pv_end_fallback_leaf = LeafCandidate(
                                    fen=fen,
                                    path=path,
                                    depth=depth,
                                    score=node_score,
                                    reason='zero_visits',
                                    parent_fen=parent_fen_str or None,
                                    priority=priority,
                                )
                            return

                if fen not in seen_leaves:
                    seen_leaves.add(fen)
                    leaf = LeafCandidate(
                        fen=fen,
                        path=path,
                        depth=depth,
                        score=node_score,
                        reason='zero_visits',
                        parent_fen=parent_fen_str or None,
                        priority=priority
                    )
                    leaves.append(leaf)
                    self._emit_leaves([leaf], on_leaf, on_leaves)
                    if leaf.fen not in self.known_analyzed_fens:
                        _mark_tokens_work(branch_tokens)
                return

            if not moves:
                # Position already has visits (>0) but no legal follow-up moves (terminal/dead end)
                return

            # Build board before move selection so attacker ties can prefer 50-move-resetting moves
            try:
                board = chess.variant.AtomicBoard(fen)
            except Exception as e:
                logger.error(f"Invalid FEN {fen}: {e}")
                return

            # Select moves to follow according to chosen strategy
            eff_def_branch = self._effective_defender_branching(has_split)
            defender_overflow: List[dict] = []
            selected_moves = self._select_moves(
                stm, moves, best_move,
                attacker_stm=attacker_stm,
                node_score=node_score,
                effective_min_score=effective_min_score,
                is_pv=is_pv,
                board=board,
                overflow_out=defender_overflow,
                has_split=has_split,
            )
            primary_uci = best_move
            if self.strategy == "entropy" and selected_moves:
                primary_uci = selected_moves[0].get('uci') or best_move
            elif self.strategy == "target" and stm == attacker_stm and selected_moves and best_move:
                sel0 = selected_moves[0]
                sel0_uci = sel0.get('uci')
                sel0_score = sel0.get('score')
                bm_entry = next((m for m in moves if m.get('uci') == best_move), None)
                if (
                    sel0_uci
                    and bm_entry is not None
                    and sel0_score is not None
                    and sel0_score == bm_entry.get('score')
                ):
                    primary_uci = sel0_uci
            if has_split:
                child_has_split = True
            elif self.defender_branching < 0 and stm != attacker_stm and len(selected_moves) >= 2:
                child_has_split = self._is_real_defender_split(board, selected_moves)
            else:
                child_has_split = False

            if not selected_moves:
                if self.strategy == "target" and stm != attacker_stm:
                    logger.debug(f"Branch secured at depth {depth}: all defender responses meet target score.")
                return

            # Check which selected moves avoid path repetition (cycle) and 50-move no-progress limit
            enforce_no_progress = self._is_no_progress_draw_active(effective_min_score)
            valid_candidates = []
            repeated_fens = []
            no_progress_hits = []

            def _eval_candidate(m: dict) -> Optional[Tuple[dict, str, int, int]]:
                uci = m['uci']
                try:
                    move_obj = chess.Move.from_uci(uci)
                    is_prog = board.is_zeroing(move_obj)
                    move_san = board.san(move_obj)
                    child_fen = push_move_fen(board, move_obj)
                except Exception as ex:
                    logger.warning(f"Could not execute move {move_to_san(board, uci)} on {fen}: {ex}")
                    return None

                if child_fen in path_fens:
                    repeated_fens.append(child_fen)
                    logger.debug(f"Move {move_san} leads to repetition (position already on path).")
                    return None

                new_no_progress = 0 if is_prog else (no_progress_plies + 1)
                if enforce_no_progress and new_no_progress >= self.max_no_progress:
                    no_progress_hits.append((m, child_fen))
                    return None

                new_last_prog_depth = (depth + 1) if is_prog else last_progress_depth
                return (m, child_fen, new_no_progress, new_last_prog_depth)

            for m in selected_moves:
                cand = _eval_candidate(m)
                if cand is not None:
                    valid_candidates.append(cand)

            if no_progress_hits:
                pv_hit_here = is_pv and (
                    best_move is None or any(m.get('uci') == best_move for m, _ in no_progress_hits)
                )
                if pv_hit_here or not valid_candidates:
                    no_progress_events.append((depth, last_progress_depth, path, is_pv or pv_hit_here))
                if not valid_candidates:
                    logger.info(
                        f"No-progress limit ({self.max_no_progress} plies) reached at depth {depth} "
                        f"(since ply {last_progress_depth}) -> branch treated as 50-move draw."
                    )
                    _mark_tokens_work(branch_tokens)
                    return

            # If ALL selected moves lead to a repetition (draw):
            if not valid_candidates:
                if enforce_no_progress and no_progress_plies >= max(1, self.max_no_progress // 2):
                    logger.info(
                        f"Repetition at depth {depth} after {no_progress_plies} plies without progress "
                        f"(since ply {last_progress_depth}) -> deferred to progress recovery."
                    )
                    no_progress_events.append((depth, last_progress_depth, path, is_pv))
                    _mark_tokens_work(branch_tokens)
                    return

                target_is_non_positive = (
                    self.strategy == "target"
                    and self.target_score is not None
                    and self.target_score <= 0
                )
                if stm != attacker_stm:
                    # Defender forces a draw by repetition (0 cp).
                    # In minimax, a losing defender chooses a draw over losing non-cyclic moves.
                    # This branch ends in a draw and is discarded for the winning-seeking attacker.
                    moves_str = ", ".join(move_to_san(board, m.get('uci')) for m in selected_moves)
                    logger.info(
                        f"Repetition at depth {depth}: Defender forces draw via "
                        f"{moves_str} -> branch discarded."
                    )
                    if not target_is_non_positive and len(path) >= 1:
                        # Inspect attacker nodes from recent moves (within the cycle range)
                        for p_len in range(len(path) - 1, max(0, len(path) - 16), -1):
                            if p_len % 2 == attacker_parity:
                                cycle_attacker_events.append((p_len, path[:p_len]))
                    _mark_tokens_work(branch_tokens)
                    return

                if target_is_non_positive:
                    # Repetition (0.00) already satisfies target <= 0.00 -> accept draw, do not diverge.
                    moves_str = ", ".join(move_to_san(board, m.get('uci')) for m in selected_moves)
                    logger.info(
                        f"Repetition at depth {depth}: {moves_str} achieves 0.00 draw "
                        f"(meets target {format_pawns(self.target_score)}) -> branch closed."
                    )
                    return

                # Only the attacker (stm == attacker_stm) diverges to non-cyclic alternatives
                # to avoid a draw and prove a real win (> 0 cp):
                non_cyclic_scored = []
                non_cyclic_unvisited = []
                min_cycle_score: Optional[int] = None
                if self.strategy == "target" and self.target_score is not None:
                    ref_score = min(self.target_score, node_score) if node_score is not None else self.target_score
                    min_cycle_score = ref_score - max(self.margin_cp, 100)

                for m in moves:
                    uci = m.get('uci')
                    if not uci or m.get('floor', False) or m.get('status') not in ('UNKNOWN', None):
                        continue
                    try:
                        move_obj = chess.Move.from_uci(uci)
                        is_prog = board.is_zeroing(move_obj)
                        c_fen = push_move_fen(board, move_obj)
                    except Exception:
                        continue

                    if c_fen in path_fens:
                        continue  # Circular / repetition

                    cand_np = 0 if is_prog else (no_progress_plies + 1)
                    if enforce_no_progress and cand_np >= self.max_no_progress:
                        continue
                    cand_lpd = (depth + 1) if is_prog else last_progress_depth

                    m_visits = self._resolve_effective_visits(m, c_fen)
                    m_score = m.get('score')
                    if m_visits > 0 or m_score is not None:
                        if self.skip_zero_cp and m_score == 0:
                            continue
                        if stm == attacker_stm and effective_min_score is not None and m_score is not None and m_score < effective_min_score:
                            continue
                        if min_cycle_score is not None and m_score is not None and m_score < min_cycle_score:
                            continue
                        # Do not let server-vetoed unsearched claims (< target_score) inflate
                        # best_non_cyclic and crowd out visited non-cyclic branches; demote them
                        # to Path 2 unvisited cycle exits instead.
                        is_vetoed_claim = (
                            self.strategy == "target"
                            and m_visits == 0
                            and m_score is not None
                            and (self.target_score is None or m_score < self.target_score)
                            and (m.get('borrowed', False) or (node_score is not None and m_score > node_score))
                        )
                        if is_vetoed_claim:
                            non_cyclic_unvisited.append((m, c_fen, cand_np, cand_lpd))
                        else:
                            non_cyclic_scored.append((m, c_fen, cand_np, cand_lpd))
                    else:
                        if min_cycle_score is not None and self.margin_cp > 0:
                            continue
                        non_cyclic_unvisited.append((m, c_fen, cand_np, cand_lpd))

                # Path 1: Scored non-cyclic moves exist
                if non_cyclic_scored:
                    non_cyclic_scored.sort(key=lambda item: item[0].get('score', -99999), reverse=True)
                    best_non_cyclic = non_cyclic_scored[0][0].get('score')
                    if best_non_cyclic is not None:
                        margin_tolerance = 0 if self.strategy == "exact" else self.margin_cp
                        min_allowed = best_non_cyclic - margin_tolerance
                        if self.skip_zero_cp and (stm == attacker_stm or best_non_cyclic > 0):
                            if effective_min_score is not None:
                                min_allowed = max(min_allowed, effective_min_score)
                        for m, c_fen, cand_np, cand_lpd in non_cyclic_scored:
                            if m.get('score') is not None and m['score'] >= min_allowed:
                                m_copy = dict(m)
                                if m_copy.get('visits', 0) == 0:
                                    m_copy['_is_cycle_exit'] = True
                                valid_candidates.append((m_copy, c_fen, cand_np, cand_lpd))

                # Path 2: No scored non-cyclic moves meet margin, but unanalyzed moves exist (visits == 0).
                # When all analyzed moves loop, unanalyzed moves are the only way to break the cycle ('cycle_exit')!
                if not valid_candidates and non_cyclic_unvisited:
                    def unvisited_priority(item):
                        m_cand = item[0]
                        m_cand_score = m_cand.get('score')
                        has_score = 1 if m_cand_score is not None else 0
                        score_val = m_cand_score if m_cand_score is not None else -99999
                        try:
                            tactical = move_tactical_priority(board, chess.Move.from_uci(m_cand['uci']))
                            return (has_score, score_val, *tactical)
                        except Exception:
                            return (has_score, score_val, 0, 0, 0)

                    non_cyclic_unvisited.sort(key=unvisited_priority, reverse=True)
                    # Queue up to 5 unanalyzed exit moves as leaf candidates
                    max_exits = 5 if (self.max_leaves == 0 or self.max_leaves > 5) else self.max_leaves
                    for m, c_fen, cand_np, cand_lpd in non_cyclic_unvisited[:max_exits]:
                        m_copy = dict(m)
                        m_copy['_is_cycle_exit'] = True
                        valid_candidates.append((m_copy, c_fen, cand_np, cand_lpd))

                    if valid_candidates:
                        logger.info(
                            f"Repetition at depth {depth}: "
                            f"{len(valid_candidates)} unanalyzed exit moves ('cycle_exit') selected as leaf candidates."
                        )
                    else:
                        logger.info(
                            f"Repetition at depth {depth}: Attacker has no non-cyclic exits left -> branch discarded."
                        )

            subtree_refills_left = eff_def_branch

            def _refill_one(refund_budget: bool = False) -> None:
                nonlocal subtree_refills_left
                if refund_budget:
                    subtree_refills_left += 1
                if subtree_refills_left <= 0:
                    return
                while (
                    defender_overflow
                    and subtree_refills_left > 0
                    and not (max_leaves_limit > 0 and len(leaves) >= max_leaves_limit)
                    and not (self.max_queries > 0 and self.client.query_count >= self.max_queries)
                ):
                    m_extra = defender_overflow.pop(0)
                    cand = _eval_candidate(m_extra)
                    if cand is None:
                        continue
                    refill_batch: List[LeafCandidate] = []
                    st_res = _dispatch_candidate(
                        *cand,
                        refill_batch,
                        allow_primary_pv_flag=False,
                        attach_and_token=bool(defender_overflow),
                        is_refill_token=True,
                    )
                    if st_res == 'limit':
                        return
                    if st_res == 'pushed_visited':
                        subtree_refills_left -= 1
                        return
                    if st_res == 'leaf' and refill_batch:
                        self._emit_leaves(refill_batch, on_leaf, on_leaves)
                        if any(l.fen not in self.known_analyzed_fens for l in refill_batch):
                            subtree_refills_left -= 1
                            _mark_tokens_work(branch_tokens)
                            return

            def _dispatch_candidate(
                m: dict,
                child_fen: str,
                new_no_progress: int,
                new_last_prog_depth: int,
                out_leaves: List[LeafCandidate],
                allow_primary_pv_flag: bool = True,
                attach_and_token: bool = False,
                is_refill_token: bool = False,
            ) -> str:
                nonlocal pv_end_fallback_leaf
                uci = m['uci']
                move_visits = self._resolve_effective_visits(m, child_fen)
                move_score = m.get('score')
                new_path = path + [uci]
                new_path_fens = path_fens | {child_fen}
                new_depth = depth + 1

                # Use the 'borrowed' flag directly from the API (added in server PR #133):
                is_borrowed = bool(m.get('borrowed', False))

                # 0 cp and min-score check for follow-up moves
                is_primary_pv = allow_primary_pv_flag and primary_uci is not None and uci == primary_uci
                child_is_pv = is_pv and is_primary_pv
                if not child_is_pv:
                    if self.skip_zero_cp and move_score is not None and move_score == 0:
                        return 'filtered'
                    if effective_min_score is not None and stm == attacker_stm and move_score is not None and move_score < effective_min_score:
                        return 'filtered'

                # Branch priority calculation (Best-First / depth-first along PV):
                # 1. Deeper nodes first (factor -new_depth * 1000.0) -> advances to PV head immediately
                # 2. Prefer engine's official best move (or progress-preferred tie)
                # 3. Prefer PV line (-10000.0 bonus)
                # 4. Prefer moves with higher visit count
                # 5. Prefer higher minimax scores
                bm_bonus = -200.0 if is_primary_pv else 0.0
                pv_bonus = -10000.0 if child_is_pv else 0.0
                visit_bonus = -min(move_visits, 50) * 2.0
                score_bonus = -move_score / 10.0 if move_score is not None else 0.0
                if self.strategy == "entropy" and attacker_stm == "w":
                    ent_val = min(self._move_entropy_bits(m), 1000.0) * 0.5
                    tie_or_ent_cost = ent_val if stm == attacker_stm else -ent_val
                else:
                    tie_or_ent_cost = visit_bonus + score_bonus
                child_branch_depth = branch_depth if is_primary_pv else new_depth
                child_priority = (
                    (child_branch_depth * 1_000_000.0)
                    + (-new_depth * 1000.0)
                    + bm_bonus + pv_bonus + tie_or_ent_cost
                )

                if move_visits == 0 and child_fen not in self.known_analyzed_fens:
                    # Child has never been analyzed -> leaf node!
                    # In target strategy, evaluate the leaf strictly against the target score:
                    if self.strategy == "target" and self.target_score is not None and move_score is not None:
                        # 1. Defender (stm != attacker_stm) made the move to this leaf: Attacker score is -move_score.
                        # If Attacker already achieves target score (move_score <= -self.target_score), Defender is
                        # normally refuted here. However, if the parent node's own score is still > -target_score
                        # and this is the parent's unconfirmed best_move (visits == 0), we must search it so the
                        # server updates the parent/root score!
                        # Note: The margin_cp only applies on the way down the tree (in _select_moves), not to leaves!
                        pruned_by_target = False
                        if stm != attacker_stm and move_score <= -self.target_score:
                            if not (
                                is_primary_pv
                                and (node_score is None or node_score > -self.target_score)
                            ):
                                pruned_by_target = True

                        # 2. Attacker (stm == attacker_stm) made the move to this leaf: Attacker score is move_score.
                        # Only prune a move that meets target if this parent node already accepts >= target_score
                        # in its own score; otherwise the server vetoed the unsearched claim (borrowed or walked
                        # with quality=0), so it MUST be searched to lift the parent/root score to the target!
                        if (
                            not pruned_by_target
                            and stm == attacker_stm
                            and node_score is not None
                            and node_score >= self.target_score
                            and move_score >= self.target_score
                        ):
                            pruned_by_target = True

                        if pruned_by_target:
                            if (
                                child_is_pv
                                and pv_below_target
                                and pv_end_fallback_leaf is None
                                and child_fen not in seen_leaves
                            ):
                                if m.get('_is_cycle_exit'):
                                    fb_reason = 'cycle_exit'
                                elif is_borrowed:
                                    fb_reason = 'borrowed_top_move' if (best_move and uci == best_move) else 'borrowed_value'
                                else:
                                    fb_reason = 'child_zero_visits'
                                pv_end_fallback_leaf = LeafCandidate(
                                    fen=child_fen,
                                    path=new_path,
                                    depth=new_depth,
                                    score=move_score,
                                    reason=fb_reason,
                                    parent_fen=fen,
                                    priority=child_priority,
                                )
                            return 'filtered'

                    if child_fen not in seen_leaves:
                        if max_leaves_limit > 0 and len(leaves) >= max_leaves_limit:
                            return 'limit'
                        seen_leaves.add(child_fen)
                        if m.get('_is_cycle_exit'):
                            reason_str = 'cycle_exit'
                        elif is_borrowed:
                            reason_str = 'borrowed_top_move' if (best_move and uci == best_move) else 'borrowed_value'
                        else:
                            reason_str = 'child_zero_visits'
                        leaf = LeafCandidate(
                            fen=child_fen,
                            path=new_path,
                            depth=new_depth,
                            score=move_score,
                            reason=reason_str,
                            parent_fen=fen,
                            priority=child_priority
                        )
                        leaves.append(leaf)
                        out_leaves.append(leaf)
                        return 'leaf'
                    return 'filtered'
                else:
                    has_unconfirmed_ancestor = any(
                        not t['found_work'] and not t.get('from_pv', False)
                        for t in branch_tokens
                    )
                    if (
                        attach_and_token
                        and not has_unconfirmed_ancestor
                        and stm != attacker_stm
                        and eff_def_branch > 0
                        and subtree_refills_left > 0
                        and defender_overflow
                        and move_visits > 0
                    ):
                        tok = {
                            'open_nodes': 0,
                            'found_work': False,
                            'refill_one': _refill_one,
                            'from_pv': is_pv,
                            'was_refill': is_refill_token,
                            'transposition_hit': False,
                        }
                        child_tokens = branch_tokens + (tok,)
                    else:
                        child_tokens = branch_tokens
                    _push_frontier(
                        (child_priority, new_depth, new_path, new_path_fens, child_fen, child_is_pv, new_no_progress, new_last_prog_depth, fen),
                        child_tokens,
                        child_branch_depth,
                        child_has_split,
                    )
                    return 'pushed_visited' if move_visits > 0 else 'pushed_known'

            node_leaves: List[LeafCandidate] = []
            for m, child_fen, new_no_progress, new_last_prog_depth in valid_candidates:
                status_res = _dispatch_candidate(
                    m,
                    child_fen,
                    new_no_progress,
                    new_last_prog_depth,
                    node_leaves,
                    attach_and_token=True,
                )
                if status_res == 'limit':
                    break

            self._emit_leaves(node_leaves, on_leaf, on_leaves)
            if any(l.fen not in self.known_analyzed_fens for l in node_leaves):
                _mark_tokens_work(branch_tokens)

            # Refill AND-node branching slots that immediately came back as already-analyzed
            refill_needed = sum(1 for l in node_leaves if l.fen in self.known_analyzed_fens)
            while stm != attacker_stm and eff_def_branch > 0 and refill_needed > 0 and defender_overflow:
                refill_leaves: List[LeafCandidate] = []
                slots_left = refill_needed
                hit_limit = False
                while slots_left > 0 and defender_overflow:
                    m_extra = defender_overflow.pop(0)
                    cand = _eval_candidate(m_extra)
                    if cand is None:
                        continue
                    status_res = _dispatch_candidate(
                        *cand,
                        refill_leaves,
                        allow_primary_pv_flag=False,
                        attach_and_token=bool(defender_overflow),
                    )
                    if status_res == 'limit':
                        hit_limit = True
                        break
                    if status_res in ('leaf', 'pushed_visited'):
                        slots_left -= 1
                if refill_leaves:
                    self._emit_leaves(refill_leaves, on_leaf, on_leaves)
                    if any(l.fen not in self.known_analyzed_fens for l in refill_leaves):
                        _mark_tokens_work(branch_tokens)
                    refill_needed = sum(1 for l in refill_leaves if l.fen in self.known_analyzed_fens)
                else:
                    break
                if hit_limit:
                    break

        for node in initial_nodes:
            _push_frontier(node, (), 0, False)

        last_logged_query = self.client.query_count
        while frontier:
            if max_leaves_limit > 0 and len(leaves) >= max_leaves_limit:
                logger.info(f"Max leaves limit ({max_leaves_limit}) reached. Terminating traversal early.")
                break

            if self.max_queries > 0 and self.client.query_count >= self.max_queries:
                logger.info(f"Max queries limit ({self.max_queries}) reached for this cycle.")
                break

            if self.client.query_count - last_logged_query >= 20 and self.client.query_count > 0:
                last_logged_query = self.client.query_count
                curr_depth = frontier[0][1] if frontier else 0
                logger.info(
                    f"Traversing: {self.client.query_count} queries | "
                    f"{len(leaves)} leaves queued | Depth: {curr_depth} plies | "
                    f"Open nodes: {len(frontier)}"
                )

            priority, depth, path, path_fens, fen, is_pv, no_progress_plies, last_progress_depth, parent_fen_str, _seq, branch_tokens, branch_depth, has_split = heappop(frontier)
            try:
                _step_node(
                    priority, depth, path, path_fens, fen, is_pv,
                    no_progress_plies, last_progress_depth, parent_fen_str, branch_tokens, branch_depth, has_split,
                )
            finally:
                _release_tokens(branch_tokens)

        if (
            pv_end_fallback_leaf is not None
            and not any(l.fen not in self.known_analyzed_fens for l in leaves)
            and not no_progress_events
            and not cycle_attacker_events
        ):
            logger.info(
                f"PV below target with no open leaves -> queuing PV-end leaf "
                f"(depth {pv_end_fallback_leaf.depth}, {pv_end_fallback_leaf.reason})."
            )
            seen_leaves.add(pv_end_fallback_leaf.fen)
            leaves.append(pv_end_fallback_leaf)
            self._emit_leaves([pv_end_fallback_leaf], on_leaf, on_leaves)

        if log_first_defender_split and self.strategy in ("target", "entropy"):
            defender_name = "Black" if attacker_stm == 'w' else "White"
            confirmed_leaves = [l for l in leaves if l.fen not in self.known_analyzed_fens]
            splits_by_depth_prefix: Dict[Tuple[int, Tuple[str, ...]], List[str]] = {}
            for l in confirmed_leaves:
                for d in range(len(l.path)):
                    if d % 2 != attacker_parity:
                        key_dp = (d, tuple(l.path[:d]))
                        mv_list = splits_by_depth_prefix.setdefault(key_dp, [])
                        mv_uci = l.path[d]
                        if mv_uci not in mv_list:
                            mv_list.append(mv_uci)
            multi_splits = [
                (d, prefix, mv_list)
                for (d, prefix), mv_list in splits_by_depth_prefix.items()
                if len(mv_list) >= 2
            ]
            if multi_splits:
                multi_splits.sort(key=lambda item: item[0])
                split_depth, split_prefix, split_ucis = multi_splits[0]
                move_num = 1 + (split_depth + (1 if root_stm == 'b' else 0)) // 2
                try:
                    if initial_nodes:
                        b_split, _, _ = replay_path(initial_nodes[0][4], list(split_prefix))
                        split_labels = [move_to_san(b_split, u) for u in split_ucis[:5]]
                    else:
                        split_labels = list(split_ucis[:5])
                except Exception:
                    split_labels = list(split_ucis[:5])
                preview_sans = ", ".join(split_labels)
                if len(split_ucis) > 5:
                    preview_sans += ", ..."
                logger.info(
                    f"First confirmed {defender_name} split in {self.strategy}: depth {split_depth} plies "
                    f"(move {move_num}, {len(split_ucis)} moves: {preview_sans})."
                )
            else:
                logger.info(f"First confirmed {defender_name} split in {self.strategy}: none (single confirmed line).")

        return leaves, effective_min_score, min_score_initialized

    def _recover_no_progress_branches(
        self,
        root_fen: str,
        root_stm: str,
        attacker_stm: str,
        effective_min_score: Optional[int],
        seen_leaves: Set[str],
        visited_nodes: Set[str],
        no_progress_events: List[Tuple[int, int, List[str], bool]],
        on_leaf: Optional[Callable[[LeafCandidate], None]] = None,
        on_leaves: Optional[Callable[[List[LeafCandidate]], None]] = None,
        max_leaves_remaining: int = 0
    ) -> List[LeafCandidate]:
        """
        Recovers from 50-move shuffling traps by inspecting attacker nodes from the start
        of the non-progress stretch (earliest ply first). Queues unanalyzed progress moves
        ('progress_exit') and deepens promising already-visited alternative branches so the
        database prefers a real-progress continuation over an endless shuffle.
        """
        attacker_parity = 0 if attacker_stm == root_stm else 1
        unique_att_nodes: Dict[Tuple[str, ...], Tuple[int, int, List[str], bool]] = {}
        shuffling_ucis_by_prefix: Dict[Tuple[str, ...], Set[str]] = {}

        for _ev_depth, last_prog_depth, ev_path, is_pv_ev in no_progress_events:
            start_d = last_prog_depth if (last_prog_depth % 2 == attacker_parity) else (last_prog_depth + 1)
            for d in range(start_d, len(ev_path) + 1, 2):
                prefix = tuple(ev_path[:d])
                if d < len(ev_path):
                    shuffling_ucis_by_prefix.setdefault(prefix, set()).add(ev_path[d])
                prev = unique_att_nodes.get(prefix)
                if prev is None:
                    unique_att_nodes[prefix] = (d, last_prog_depth, ev_path[:d], is_pv_ev)
                elif is_pv_ev and not prev[3]:
                    unique_att_nodes[prefix] = (prev[0], prev[1], prev[2], True)

        sorted_att_nodes = sorted(
            unique_att_nodes.values(),
            key=lambda item: (0 if item[3] else 1, item[0])
        )

        candidates = []
        seen_cand_fens: Set[str] = set()
        for att_depth, last_prog_depth, att_path, is_pv_ev in sorted_att_nodes:
            if self.max_queries > 0 and self.client.query_count >= self.max_queries:
                break

            try:
                b_att, att_path_fens, att_fen = replay_path(root_fen, att_path)
            except Exception:
                continue

            att_data = self.client.query(att_fen)
            if not att_data:
                continue

            att_node_score = att_data.get('score')
            shuffling_ucis = shuffling_ucis_by_prefix.get(tuple(att_path), set())
            no_prog_at_att = max(0, att_depth - last_prog_depth)

            for m in att_data.get('moves', []):
                uci = m.get('uci')
                if not uci or m.get('floor', False) or m.get('status') not in ('UNKNOWN', None):
                    continue
                if uci in shuffling_ucis:
                    continue

                m_score = m.get('score')
                if self.skip_zero_cp and m_score is not None and m_score == 0:
                    continue
                if effective_min_score is not None and m_score is not None and m_score < effective_min_score:
                    continue

                try:
                    move_obj = chess.Move.from_uci(uci)
                    is_prog = b_att.is_zeroing(move_obj)
                    next_no_prog = 0 if is_prog else (no_prog_at_att + 1)
                    if self.max_no_progress > 0 and next_no_prog >= self.max_no_progress:
                        continue
                    cand_fen = push_move_fen(b_att, move_obj)
                except Exception:
                    continue

                if cand_fen in att_path_fens or cand_fen in seen_cand_fens:
                    continue

                m_visits = self._resolve_effective_visits(m, cand_fen)

                if m_visits == 0:
                    if cand_fen in seen_leaves or cand_fen in self.known_analyzed_fens:
                        continue
                else:
                    if cand_fen in visited_nodes or cand_fen in seen_leaves:
                        continue

                seen_cand_fens.add(cand_fen)
                m_backed = m.get('backed_plies', 0)
                within_tol = (
                    (m_visits == 0)
                    or (m_score is None)
                    or (att_node_score is None)
                    or (m_score >= att_node_score - 100)
                )
                not_shuffler = (self.max_no_progress == 0 or m_backed < self.max_no_progress)

                if is_prog and within_tol:
                    tier = 1
                elif (not is_prog) and within_tol and (m_visits == 0 or not_shuffler):
                    tier = 2
                elif is_prog:
                    tier = 3
                else:
                    continue

                is_cap, gives_chk, is_pawn = move_tactical_priority(b_att, move_obj)
                score_rank = m_score if m_score is not None else -99999

                sort_key = (
                    tier,
                    0 if is_pv_ev else 1,
                    att_depth,
                    0 if m_visits == 0 else 1,
                    -score_rank,
                    -is_cap,
                    -gives_chk,
                    -is_pawn
                )
                candidates.append((
                    sort_key, tier, att_depth, last_prog_depth,
                    att_path, att_path_fens, att_fen, m, cand_fen, m_visits, is_prog, b_att.san(move_obj)
                ))

        candidates.sort(key=lambda item: item[0])

        max_recovery = 5 if (self.max_leaves == 0 or self.max_leaves > 5) else self.max_leaves
        if max_leaves_remaining > 0:
            max_recovery = min(max_recovery, max_leaves_remaining)

        recovered: List[LeafCandidate] = []
        unvisited_batch: List[LeafCandidate] = []
        unvisited_anchor: Optional[Tuple[int, int]] = None

        for _sk, tier, att_depth, last_prog_depth, att_path, att_path_fens, att_fen, m_dict, cand_fen, m_visits, is_prog, m_san in candidates:
            if max_leaves_remaining > 0 and len(recovered) >= max_leaves_remaining:
                break

            uci = m_dict['uci']
            if m_visits == 0:
                if unvisited_anchor is not None and (tier, att_depth) != unvisited_anchor:
                    break
                if len(recovered) >= max_recovery:
                    break
                if cand_fen in seen_leaves:
                    continue
                unvisited_anchor = (tier, att_depth)
                seen_leaves.add(cand_fen)
                leaf = LeafCandidate(
                    fen=cand_fen,
                    path=att_path + [uci],
                    depth=att_depth + 1,
                    score=m_dict.get('score'),
                    reason='progress_exit',
                    parent_fen=att_fen,
                    priority=-(att_depth + 1) * 1000.0
                )
                recovered.append(leaf)
                unvisited_batch.append(leaf)
            else:
                if recovered:
                    break
                if self.max_queries > 0 and self.client.query_count >= self.max_queries:
                    break

                no_prog_at_att = max(0, att_depth - last_prog_depth)
                next_no_prog = 0 if is_prog else (no_prog_at_att + 1)
                next_last_prog = (att_depth + 1) if is_prog else last_prog_depth
                sub_initial = [(
                    -10000.0 - (att_depth + 1) * 1000.0,
                    att_depth + 1,
                    att_path + [uci],
                    att_path_fens | {cand_fen},
                    cand_fen,
                    True,
                    next_no_prog,
                    next_last_prog,
                    att_fen
                )]
                rem = (max_leaves_remaining - len(recovered)) if max_leaves_remaining > 0 else 0
                sub_leaves, _, _ = self._traverse_frontier(
                    initial_nodes=sub_initial,
                    root_stm=root_stm,
                    attacker_stm=attacker_stm,
                    effective_min_score=effective_min_score,
                    min_score_initialized=True,
                    seen_leaves=seen_leaves,
                    visited_nodes=visited_nodes,
                    cycle_attacker_events=[],
                    no_progress_events=[],
                    on_leaf=on_leaf,
                    on_leaves=on_leaves,
                    max_leaves_limit=rem
                )
                if sub_leaves:
                    recovered.extend(sub_leaves)
                    logger.info(
                        f"50-move recovery: deepening alternative '{m_san}' at ply {att_depth} "
                        f"(score {format_pawns(m_dict.get('score'))}, Tier {tier}) yielded {len(sub_leaves)} leaf/leaves."
                    )
                    break

        self._emit_leaves(unvisited_batch, on_leaf, on_leaves)

        if recovered and unvisited_anchor is not None:
            logger.info(
                f"50-move recovery: queued {len(recovered)} unanalyzed exit move(s) ('progress_exit', "
                f"Tier {unvisited_anchor[0]}) at ply {unvisited_anchor[1]} to build progress path."
            )

        return recovered

    @staticmethod
    def _move_entropy_bits(m: dict) -> float:
        """Returns a move's proof entropy in bits (`inf` when absent / +inf)."""
        h = m.get("entropy_bits")
        if h is None:
            return float("inf")
        try:
            return float(h)
        except (TypeError, ValueError):
            return float("inf")

    def _select_moves(
        self,
        stm: str,
        moves: List[dict],
        best_move: Optional[str],
        attacker_stm: str = 'w',
        node_score: Optional[int] = None,
        effective_min_score: Optional[int] = None,
        is_pv: bool = False,
        board: Optional[chess.variant.AtomicBoard] = None,
        overflow_out: Optional[List[dict]] = None,
        has_split: bool = False,
    ) -> List[dict]:
        """Selects moves relevant for minimax/solving based on strategy."""
        eff_def_branch = self._effective_defender_branching(has_split)
        def _is_known_analyzed_zero_visit(m: dict) -> bool:
            if m.get('visits', 0) != 0 or board is None or not m.get('uci'):
                return False
            try:
                child_fen = push_move_fen(board, chess.Move.from_uci(m['uci']))
                return child_fen in self.known_analyzed_fens
            except Exception:
                return False

        def _select_with_refill(sorted_cands: List[dict], limit: int) -> Tuple[List[dict], List[dict]]:
            chosen: List[dict] = []
            overflow: List[dict] = []
            active = 0
            for cand in sorted_cands:
                if _is_known_analyzed_zero_visit(cand):
                    chosen.append(cand)
                elif active < limit:
                    chosen.append(cand)
                    active += 1
                else:
                    overflow.append(cand)
            return chosen, overflow
        scored_moves = [
            m for m in moves
            if m.get('score') is not None and not m.get('floor', False)
        ]

        if self.skip_zero_cp:
            # Filter out 0 cp moves (draw), preserving best_move if on PV
            scored_moves = [m for m in scored_moves if m['score'] != 0 or (is_pv and best_move and m['uci'] == best_move)]
            # For attacker, filter out moves below effective_min_score if active
            if stm == attacker_stm and effective_min_score is not None:
                scored_moves = [m for m in scored_moves if m['score'] >= effective_min_score or (is_pv and best_move and m['uci'] == best_move)]

        if not scored_moves:
            if self.strategy == "entropy":
                return []
            if best_move:
                return [m for m in moves if m['uci'] == best_move]
            return []

        best_score = max(m['score'] for m in scored_moves)
        if stm == attacker_stm and node_score is not None:
            # If server node_score is lower than max child score (e.g. child move loops
            # and was devalued by server backpropagation), orient margin on node_score:
            best_score = min(best_score, node_score)

        use_entropy = (attacker_stm == 'w')

        if self.strategy == "target":
            target = self.target_score if self.target_score is not None else 1
            margin_tol = self.margin_cp if self.margin_cp > 0 else 0

            if stm == attacker_stm:
                # Attacker (OR node): chooses its attack freely and strictly plays its
                # single best move (best_move / max score), breaking exact score ties
                # by smallest proof entropy when available.
                if is_pv and best_move:
                    bm_m = next((m for m in scored_moves if m['uci'] == best_move and m.get('status') == 'UNKNOWN'), None)
                    if bm_m:
                        tied = [
                            m for m in scored_moves
                            if m.get('status') == 'UNKNOWN' and m['score'] == bm_m['score']
                        ]
                        if use_entropy and len(tied) > 1:
                            anchor = min(
                                tied,
                                key=lambda m: (self._move_entropy_bits(m), m.get('uci') != best_move),
                            )
                        else:
                            anchor = bm_m
                        selected = [anchor]
                    else:
                        bm_m = next((m for m in moves if m['uci'] == best_move), None)
                        selected = [bm_m] if bm_m else []
                else:
                    best_candidates = [
                        m for m in scored_moves
                        if m['score'] == best_score and m.get('status') == 'UNKNOWN'
                    ]
                    if best_candidates:
                        if use_entropy:
                            anchor = min(
                                best_candidates,
                                key=lambda m: (self._move_entropy_bits(m), m.get('uci') != best_move),
                            )
                        else:
                            anchor = (
                                next((m for m in best_candidates if m['uci'] == best_move), None)
                                if best_move else None
                            )
                            if anchor is None:
                                anchor = best_candidates[0]
                        selected = [anchor]
                    elif best_move:
                        selected = [m for m in scored_moves if m['uci'] == best_move][:1]
                    else:
                        selected = []

                # Direct record shortcut against server Claim-Veto (ingest._backed_for):
                # If this attacker node is still below target, an unsearched non-floor move
                # (borrowed transposition seed or walked line with quality == 0) whose score
                # already meets target (or exceeds node_score in breaker passes) was vetoed
                # by the server only because visits == 0. Include it so we lift the node!
                if node_score is None or node_score < target:
                    selected_ucis = {m.get('uci') for m in selected if m}
                    min_shortcut = (node_score + 1) if (node_score is not None and self.margin_cp > 0) else target
                    vetoed_shortcuts = [
                        m for m in scored_moves
                        if m.get('status') == 'UNKNOWN'
                        and m.get('visits', 0) == 0
                        and m.get('uci') not in selected_ucis
                        and m['score'] >= min_shortcut
                    ]
                    if vetoed_shortcuts:
                        vetoed_shortcuts.sort(
                            key=lambda m: (-m['score'], self._move_entropy_bits(m) if use_entropy else 0.0)
                        )
                        selected.extend(vetoed_shortcuts)
            else:
                # Defender (Black / AND node):
                # Follow candidate defenses that hold White below target (m['score'] > -target - margin_tol).
                # Moves with m['score'] <= -target - margin_tol are pruned as secured for White.
                # Skip vetoed foreign borrowed claims (> node_score when not best_move), because
                # the server ignores them in favor of real searched moves holding node_score.
                candidates = [
                    m for m in scored_moves
                    if m.get('status') == 'UNKNOWN'
                    and m['score'] > -target - margin_tol
                    and not (
                        m.get('borrowed', False)
                        and m.get('uci') != best_move
                        and node_score is not None
                        and m['score'] > node_score
                    )
                ]
                # PV GUARANTEE: If this node is on the PV, Black's best_move is ALWAYS followed,
                # even if its score in the DB is <= -target due to server backprop lag!
                bm_m = None
                if is_pv and best_move:
                    bm_m = next((m for m in scored_moves if m['uci'] == best_move and m.get('status') == 'UNKNOWN'), None)
                    if not bm_m:
                        bm_m = next((m for m in moves if m['uci'] == best_move), None)
                    if bm_m and bm_m not in candidates:
                        candidates.append(bm_m)

                if not candidates and best_move and (node_score is None or node_score > -target):
                    bm_fallback = next(
                        (
                            m for m in scored_moves
                            if m['uci'] == best_move
                            and m.get('status') == 'UNKNOWN'
                            and m.get('visits', 0) == 0
                        ),
                        None,
                    )
                    if bm_fallback:
                        candidates.append(bm_fallback)

                if not candidates:
                    return []

                candidates.sort(key=lambda m: (m['score'], 0 if m.get('borrowed', False) else 1), reverse=True)
                def_branch = eff_def_branch if eff_def_branch > 0 else len(candidates)
                selected, overflow = _select_with_refill(candidates, def_branch)
                if is_pv and bm_m and bm_m not in selected:
                    selected.append(bm_m)
                if overflow_out is not None and overflow:
                    overflow_out.extend(m for m in overflow if m not in selected)
        elif self.strategy == "exact":
            # Strict best score
            selected = [
                m for m in scored_moves
                if m['score'] == best_score and m.get('status') == 'UNKNOWN'
            ]
        elif self.strategy in ("margin", "and_or"):
            if stm == attacker_stm or self.strategy == "margin":
                selected = [
                    m for m in scored_moves
                    if m['score'] >= best_score - self.margin_cp and m.get('status') == 'UNKNOWN'
                ]
                # Transposition/cycle resilience: keep up to 2 attacker moves within 30 cp as backups
                if stm == attacker_stm and len(selected) < 2:
                    backup_margin = max(self.margin_cp, 30)
                    selected = [
                        m for m in scored_moves
                        if m['score'] >= best_score - backup_margin and m.get('status') == 'UNKNOWN'
                    ][:2]
            else:
                # AND node in and_or: toughest unsolved defensive moves
                unsolved = [m for m in moves if m.get('status') == 'UNKNOWN']
                if self.skip_zero_cp:
                    unsolved = [m for m in unsolved if m.get('score') != 0]
                unsolved.sort(key=lambda m: (m.get('score') is not None, m.get('score', -99999)), reverse=True)
                def_branch = eff_def_branch if eff_def_branch > 0 else len(unsolved)
                selected, overflow = _select_with_refill(unsolved, def_branch)
                if overflow_out is not None and overflow:
                    overflow_out.extend(overflow)
        elif self.strategy == "entropy":
            # Proof-closing strategy restricted to known/scored (MultiPV) moves:
            # - OR node (attacker): cheapest proof path (smallest entropy_bits).
            # - AND node (defender): bottleneck unsolved defense(s) first (largest entropy_bits).
            candidates = [m for m in scored_moves if m.get('status') == 'UNKNOWN']
            if stm == attacker_stm:
                if candidates:
                    if use_entropy:
                        best_cand = min(
                            candidates,
                            key=lambda m: (
                                self._move_entropy_bits(m),
                                -m['score'],
                                m.get('uci') != best_move,
                            ),
                        )
                    else:
                        best_cand = min(
                            candidates,
                            key=lambda m: (-m['score'], m.get('uci') != best_move),
                        )
                    selected = [best_cand]
                else:
                    selected = []
            else:
                if not candidates:
                    return []
                if use_entropy:
                    candidates.sort(
                        key=lambda m: (
                            self._move_entropy_bits(m),
                            m['score'],
                            0 if m.get('borrowed', False) else 1,
                        ),
                        reverse=True,
                    )
                else:
                    candidates.sort(
                        key=lambda m: (m['score'], 0 if m.get('borrowed', False) else 1),
                        reverse=True,
                    )
                def_branch = eff_def_branch if eff_def_branch > 0 else len(candidates)
                selected, overflow = _select_with_refill(candidates, def_branch)
                if overflow_out is not None and overflow:
                    overflow_out.extend(overflow)
        else:
            # Default / Top-K
            selected = [
                m for m in scored_moves
                if m['score'] >= best_score - self.margin_cp and m.get('status') == 'UNKNOWN'
            ]

        if not selected and best_move and not self.skip_zero_cp and self.strategy != "entropy":
            selected = [m for m in moves if m['uci'] == best_move]

        if best_move and len(selected) > 1 and self.strategy != "entropy":
            selected.sort(key=lambda m: (
                m.get('uci') != best_move,
                -(m.get('score') if m.get('score') is not None else -99999)
            ))

        return selected


def run_cycle(
    client: AtomicDBClient,
    explorer: MinimaxFrontierExplorer,
    root_fen: str,
    max_queue: int,
    budget: int,
    max_allowed_budget: int,
    dry_run: bool,
    target_arg: str = "auto",
    breaker_max_leaves: int = 32
) -> List[dict]:
    """
    Executes a single analysis and queuing pass.
    Discovered leaf nodes are logged live and queued immediately.
    Returns the list of submitted tasks for monitoring.
    """
    logger.info(f"Starting tree traversal from root FEN (strategy: {explorer.strategy})...")
    client.cache.clear()
    client.query_count = 0

    tracked_tasks: List[dict] = []
    queued_count = 0
    leaf_idx = 0
    already_analyzed_count = 0
    account_queue_full = False
    current_max_queue = max_queue

    def emit_leaf_header(leaf: LeafCandidate) -> None:
        nonlocal leaf_idx
        leaf_idx += 1
        score_str = format_pawns(leaf.score)
        path_str = format_path_san(root_fen, leaf.path)

        logger.info(
            f"[Leaf #{leaf_idx:02d} found] Depth: {leaf.depth:2d} plies | "
            f"Score: {score_str:>7} | Reason: {leaf.reason}"
        )
        wrapped = wrap_san_path(path_str)
        print(f"     Path: {wrapped[0]}")
        for p_line in wrapped[1:]:
            print(f"           {p_line}")
        print(f"     FEN : {leaf.fen}")

    def format_extra(
        task_id: Optional[int] = None,
        task_state: Optional[str] = None,
        budget_nodes: Optional[int] = None,
        ahead: object = '',
        reason: str = '',
        backed: bool = False,
    ) -> str:
        extra = []
        if task_id:
            extra.append(f"Task #{task_id}")
        if task_state:
            extra.append(f"Status: {task_state}")
        if budget_nodes:
            extra.append(format_budget(budget_nodes))
        if ahead != '':
            extra.append(f"Queue pos: {ahead}")
        if backed:
            extra.append("backed")
        if reason:
            r_clean = reason.replace("this address already has a live request on this position; wait for it to land", "live request active")
            if len(r_clean) > 30:
                r_clean = r_clean[:27] + "..."
            extra.append(f"Reason: {r_clean}")
        return f" ({', '.join(extra)})" if extra else ""

    def handle_single_request(leaf: LeafCandidate) -> None:
        nonlocal queued_count, already_analyzed_count, account_queue_full
        if account_queue_full:
            return
        if current_max_queue and current_max_queue > 0 and queued_count >= current_max_queue:
            return

        emit_leaf_header(leaf)

        resp = client.request_analysis(leaf.fen, budget=budget)
        status = resp.get('status', 'unknown')
        reason = resp.get('reason', '')
        ahead = resp.get('ahead', '')
        task_id = resp.get('task')
        key = resp.get('key') or key_of(leaf.fen)
        budget_nodes = resp.get('budget_nodes')
        task_state = resp.get('task_state')

        # Response to only_if_missing: Position already analyzed with >= budget
        if status in ('already-analyzed', 'closed', 'already-solved', 'ladder-spent'):
            explorer.known_analyzed_fens.add(leaf.fen)
            already_analyzed_count += 1
            client.query(leaf.fen, bypass_cache=True)
            completed_budget = resp.get('completed_budget')
            if completed_budget:
                b_label = format_budget(completed_budget)
                print(f"     --> Status: {status} (already analyzed with {b_label} nodes)\n")
            else:
                print(f"     --> Status: {status}\n")
            return

        # Emergency safety net AFTER request:
        # If the server unexpectedly assigns more than the allowed budget (> max_allowed_budget),
        # cancel the task immediately!
        if budget_nodes and budget_nodes > max_allowed_budget:
            b_str = format_budget(budget_nodes)
            max_str = format_budget(max_allowed_budget)
            if status == 'queued' and task_id:
                cancel_resp = client.cancel_task(task_id)
                cancel_st = cancel_resp.get('status', 'unknown')
                print(
                    f"     --> [CANCELLED] Server assigned {b_str} nodes (> {max_str}). "
                    f"Task #{task_id} cancelled immediately ({cancel_st})!\n"
                )
                return
            elif status in ('already-queued', 'moved-to-front'):
                print(
                    f"     --> [IGNORED] Task #{task_id} running with {b_str} nodes "
                    f"(> {max_str}). Not tracking.\n"
                )
                return

        extra_str = format_extra(
            task_id=task_id,
            task_state=task_state,
            budget_nodes=budget_nodes,
            ahead=ahead,
            reason=reason,
        )
        print(f"     --> Status: {status:<15}{extra_str}\n")
        if status in ('queue-full-account', 'queue-full'):
            account_queue_full = True
            return
        if status in ('queued', 'already-queued', 'moved-to-front', 'already-requested', 'expanded'):
            queued_count += 1
            tracked_tasks.append({
                'fen': leaf.fen,
                'key': key,
                'task_id': task_id,
                'status': status,
                'path': leaf.path
            })

    def handle_leaves(batch: List[LeafCandidate]) -> None:
        nonlocal queued_count, already_analyzed_count, account_queue_full
        if account_queue_full:
            return
        if current_max_queue and current_max_queue > 0 and queued_count >= current_max_queue:
            return

        filtered: List[LeafCandidate] = []
        for leaf in batch:
            if explorer.skip_zero_cp and leaf.score is not None and leaf.score == 0:
                logger.info(f"Skipping 0.00 leaf ({leaf.fen}).")
                continue
            filtered.append(leaf)

        if not filtered:
            return

        if dry_run:
            for leaf in filtered:
                if current_max_queue and current_max_queue > 0 and queued_count >= current_max_queue:
                    break
                emit_leaf_header(leaf)
                queued_count += 1
                print(f"     [DRY-RUN] Would queue: {leaf.fen}\n")
            return

        singles: List[LeafCandidate] = []
        by_parent: Dict[str, List[LeafCandidate]] = {}
        for leaf in filtered:
            if leaf.parent_fen and leaf.path:
                by_parent.setdefault(leaf.parent_fen, []).append(leaf)
            else:
                singles.append(leaf)

        for leaf in singles:
            if account_queue_full:
                return
            if current_max_queue and current_max_queue > 0 and queued_count >= current_max_queue:
                return
            handle_single_request(leaf)

        for parent_fen, parent_leaves in by_parent.items():
            idx = 0
            while idx < len(parent_leaves):
                if account_queue_full:
                    return
                if current_max_queue and current_max_queue > 0:
                    remaining = current_max_queue - queued_count
                    if remaining <= 0:
                        return
                    chunk_size = min(REQUEST_CHILDREN_MAX_SELECT, remaining)
                else:
                    chunk_size = REQUEST_CHILDREN_MAX_SELECT

                chunk = parent_leaves[idx:idx + chunk_size]
                idx += len(chunk)

                if len(chunk) == 1:
                    handle_single_request(chunk[0])
                    continue

                select_ucis = [l.path[-1].lower() for l in chunk]
                resp = client.request_children(
                    parent_fen,
                    select=select_ucis,
                    budget=budget,
                    only_if_missing=True,
                )
                top_status = resp.get('status', 'unknown')
                top_reason = resp.get('reason', '')
                queued_list = resp.get('queued')
                skipped_list = resp.get('skipped')

                if (
                    top_status in ('refused', 'queue-full-account', 'queue-full', 'http_error', 'error', 'already-solved')
                    or not isinstance(queued_list, list)
                    or not isinstance(skipped_list, list)
                ):
                    extra_str = format_extra(reason=top_reason)
                    for leaf in chunk:
                        emit_leaf_header(leaf)
                        if top_status == 'already-solved':
                            explorer.known_analyzed_fens.add(leaf.fen)
                            already_analyzed_count += 1
                        print(f"     --> Status: {top_status:<15}{extra_str}\n")
                    if top_status in ('queue-full-account', 'queue-full'):
                        account_queue_full = True
                        return
                    continue

                queued_by_move = {
                    e['move'].lower(): e
                    for e in queued_list
                    if isinstance(e, dict) and e.get('move')
                }
                skipped_by_move = {
                    e['move'].lower(): e
                    for e in skipped_list
                    if isinstance(e, dict) and e.get('move')
                }

                for leaf in chunk:
                    emit_leaf_header(leaf)
                    uci = leaf.path[-1].lower()

                    if uci in queued_by_move:
                        entry = queued_by_move[uci]
                        task_id = entry.get('task')
                        key = entry.get('key') or key_of(leaf.fen)
                        budget_nodes = entry.get('budget_nodes')
                        task_state = entry.get('task_state')

                        if budget_nodes and budget_nodes > max_allowed_budget:
                            b_str = format_budget(budget_nodes)
                            max_str = format_budget(max_allowed_budget)
                            if task_id:
                                cancel_resp = client.cancel_task(task_id)
                                cancel_st = cancel_resp.get('status', 'unknown')
                                print(
                                    f"     --> [CANCELLED] Server assigned {b_str} nodes (> {max_str}). "
                                    f"Task #{task_id} cancelled immediately ({cancel_st})!\n"
                                )
                            else:
                                print(
                                    f"     --> [IGNORED] Server assigned {b_str} nodes (> {max_str}). "
                                    f"Not tracking.\n"
                                )
                            continue

                        extra_str = format_extra(
                            task_id=task_id,
                            task_state=task_state,
                            budget_nodes=budget_nodes,
                        )
                        print(f"     --> Status: {'queued':<15}{extra_str}\n")
                        queued_count += 1
                        tracked_tasks.append({
                            'fen': leaf.fen,
                            'key': key,
                            'task_id': task_id,
                            'status': 'queued',
                            'path': leaf.path
                        })
                    elif uci in skipped_by_move:
                        entry = skipped_by_move[uci]
                        st = entry.get('reason', 'skipped')
                        if st in ('already-analyzed', 'closed', 'already-solved', 'ladder-spent'):
                            explorer.known_analyzed_fens.add(leaf.fen)
                            already_analyzed_count += 1
                            client.query(leaf.fen, bypass_cache=True)
                            completed_budget = entry.get('completed_budget')
                            if completed_budget:
                                b_label = format_budget(completed_budget)
                                print(f"     --> Status: {st} (already analyzed with {b_label} nodes)\n")
                            else:
                                print(f"     --> Status: {st}\n")
                        elif st in ('already-queued', 'moved-to-front', 'already-requested'):
                            task_id = entry.get('task')
                            key = entry.get('key') or key_of(leaf.fen)
                            budget_nodes = entry.get('budget_nodes')
                            task_state = entry.get('task_state')
                            if st in ('already-queued', 'moved-to-front') and budget_nodes and budget_nodes > max_allowed_budget:
                                b_str = format_budget(budget_nodes)
                                max_str = format_budget(max_allowed_budget)
                                print(
                                    f"     --> [IGNORED] Task #{task_id} running with {b_str} nodes "
                                    f"(> {max_str}). Not tracking.\n"
                                )
                                continue
                            extra_str = format_extra(
                                task_id=task_id,
                                task_state=task_state,
                                budget_nodes=budget_nodes,
                                backed=bool(entry.get('backed', False)),
                            )
                            print(f"     --> Status: {st:<15}{extra_str}\n")
                            queued_count += 1
                            tracked_tasks.append({
                                'fen': leaf.fen,
                                'key': key,
                                'task_id': task_id,
                                'status': st,
                                'path': leaf.path
                            })
                        else:
                            print(f"     --> Status: {st:<15}\n")
                            if st in ('queue-full', 'queue-full-account'):
                                account_queue_full = True
                    else:
                        print(f"     --> Status: {top_status:<15}\n")

                if account_queue_full:
                    return

    leaves = explorer.explore(root_fen, on_leaves=handle_leaves)

    print("=" * 78)
    if not leaves or queued_count == 0:
        if not leaves:
            logger.info("No open leaf nodes found (tree is solved or saturated at frontier).")
        else:
            logger.info("No open leaf nodes queued (all discovered leaves already analyzed).")

        if account_queue_full:
            logger.info("Account queue is full (queue-full-account); stopping requests for this cycle.")
        elif explorer.strategy == "target" and explorer.target_score is not None:
            orig_target = explorer.target_score
            server_target_updated = False
            canon_root = canonicalize_fen(root_fen)
            root_stm = canon_root.split()[1] if len(canon_root.split()) > 1 else 'w'

            def _maybe_advance_local_target(log_prefix: str = "[RE-BACKPROP]") -> bool:
                root_cached = client.cache.get(canon_root)
                local_raw = root_cached.get('score') if root_cached else None
                eff_att = (
                    explorer.attacker_stm if explorer.attacker_stm in ('w', 'b')
                    else resolve_attacker_stm(root_stm, local_raw)
                )
                local_att = _to_attacker_pov(local_raw, root_stm, eff_att)
                if local_att is not None and explorer.target_score is not None and local_att >= explorer.target_score:
                    local_target = local_att + 1
                    prev_target = explorer.target_score
                    explorer.target_score = local_target
                    logger.info(
                        f"{log_prefix} Local root score reached {format_pawns(local_att)} "
                        f"(>= target {format_pawns(prev_target)}); advancing pass target locally to {format_pawns(local_target)}."
                    )
                    return True
                return False

            def _run_rebackprop_pass(log_msg: str) -> int:
                logger.info(log_msg)
                client.query_count = 0
                queued_before_re = queued_count
                analyzed_before_re = already_analyzed_count
                re_leaves = explorer.explore(root_fen, on_leaves=handle_leaves)
                print("=" * 78)
                re_queued = queued_count - queued_before_re
                re_analyzed = already_analyzed_count - analyzed_before_re
                if re_queued > 0:
                    extra_info = [f"{re_queued} queued"]
                    if re_analyzed > 0:
                        extra_info.append(f"{re_analyzed} already analyzed")
                    logger.info(
                        f"[RE-BACKPROP] Traversal complete: {len(re_leaves)} leaves found, "
                        f"{', '.join(extra_info)} ({client.query_count} queries)."
                    )
                else:
                    logger.info(
                        f"[RE-BACKPROP] No leaves queued ({len(re_leaves)} found, "
                        f"{re_analyzed} already analyzed, {client.query_count} queries)."
                    )
                return re_queued

            try:
                # 1. Local In-Memory Re-Backprop across cached nodes before escalating:
                for _re_round in range(10):
                    updated_nodes = explorer.rebackprop_cache(root_fen)
                    if updated_nodes <= 0:
                        break
                    logger.info(
                        f"[RE-BACKPROP] Locally updated {updated_nodes} stale parent node(s) in cache; "
                        f"re-traversing at base settings..."
                    )
                    _maybe_advance_local_target("[RE-BACKPROP]")
                    branch_label = "auto" if explorer.defender_branching < 0 else str(explorer.defender_branching)
                    if _run_rebackprop_pass(
                        f"[RE-BACKPROP] Exploring at {format_pawns(explorer.target_score)} (def-branch: {branch_label})..."
                    ) > 0:
                        break

                if queued_count == 0 and explorer.defender_branching != 0:
                    orig_branching = explorer.defender_branching
                    orig_branch_label = "auto" if orig_branching < 0 else str(orig_branching)
                    orig_max_leaves = explorer.max_leaves
                    orig_max_queue = current_max_queue

                    if max_queue > 0 and breaker_max_leaves > 0:
                        breaker_limit = min(max_queue, breaker_max_leaves)
                    elif breaker_max_leaves > 0:
                        breaker_limit = breaker_max_leaves
                    else:
                        breaker_limit = max_queue

                    stage_label = f"AND-width (def=unlimited, {format_pawns(explorer.margin_cp, signed=False)})"
                    try:
                        new_target = refresh_target_score(
                            client=client,
                            root_fen=root_fen,
                            target_arg=target_arg,
                            current_target=orig_target,
                            attacker_stm=explorer.attacker_stm,
                            banner_pad=True
                        )
                        if new_target is not None:
                            explorer.target_score = new_target
                            server_target_updated = True
                            logger.info(
                                f"[BREAKER] Target updated to {format_pawns(new_target)}; "
                                f"aborting breaker pass to restart from def-branch {orig_branch_label}."
                            )
                        else:
                            explorer.rebackprop_cache(root_fen)
                            if _maybe_advance_local_target("[RE-BACKPROP]"):
                                _run_rebackprop_pass(
                                    f"[RE-BACKPROP] Re-traversing at new local target {format_pawns(explorer.target_score)} "
                                    f"with base settings (def-branch: {orig_branch_label})..."
                                )
                            if queued_count == 0:
                                logger.info(
                                    f"[BREAKER] Saturated at {format_pawns(explorer.target_score)}. "
                                    f"Trying {stage_label} "
                                    f"(max leaves: {breaker_limit if breaker_limit > 0 else 'unlimited'})..."
                                )
                                explorer.defender_branching = 0
                                explorer.max_leaves = breaker_limit
                                current_max_queue = breaker_limit
                                client.query_count = 0
                                queued_before_breaker = queued_count
                                analyzed_before_breaker = already_analyzed_count
                                breaker_leaves = explorer.explore(root_fen, on_leaves=handle_leaves)
                                print("=" * 78)
                                breaker_queued = queued_count - queued_before_breaker
                                breaker_analyzed = already_analyzed_count - analyzed_before_breaker

                                if breaker_queued > 0:
                                    extra_info = [f"{breaker_queued} queued"]
                                    if breaker_analyzed > 0:
                                        extra_info.append(f"{breaker_analyzed} already analyzed")
                                    summary_str = ", ".join(extra_info)
                                    logger.info(
                                        f"[BREAKER] Traversal complete ({stage_label}): {len(breaker_leaves)} leaves found, "
                                        f"{summary_str} ({client.query_count} queries)."
                                    )
                                elif not breaker_leaves:
                                    logger.info(f"[BREAKER] No open leaf nodes found ({stage_label}).")
                                else:
                                    logger.info(
                                        f"[BREAKER] No leaves queued ({len(breaker_leaves)} found, 0 queued at {stage_label})."
                                    )
                    finally:
                        explorer.defender_branching = orig_branching
                        explorer.max_leaves = orig_max_leaves
                        current_max_queue = orig_max_queue
            finally:
                if not server_target_updated:
                    explorer.target_score = orig_target
    else:
        extra_info = [f"{queued_count} queued"]
        if already_analyzed_count > 0:
            extra_info.append(f"{already_analyzed_count} already analyzed")
        summary_str = ", ".join(extra_info)
        logger.info(
            f"Tree traversal complete: {len(leaves)} leaves found, "
            f"{summary_str} ({client.query_count} queries)."
        )
    print("=" * 78 + "\n")

    return tracked_tasks


def wait_for_completion(
    client: AtomicDBClient,
    tracked_tasks: List[dict],
    poll_interval: int = 5,
    max_wait: int = 600
) -> bool:
    """
    Dynamically waits for submitted tasks to reach the next cycle condition.
    Returns immediately once:
    1. Remaining waiting tasks are at or below `online_workers // 2` (or 0 if no workers online).
    2. At least one task has completed (active queue length decreased by at least 1).

    Efficiency & Rate-Limiting:
    - For logged-in user: Polls the central 'my-queue' endpoint directly (1 request per poll),
      instead of sending hundreds of individual queries for each position.
    - For external/anonymous tasks: Strictly throttled polling (max 20 queries/s, max 10 per interval),
      to never exceed the server rate limit (20 req/s).
    """
    if not tracked_tasks:
        return True

    start_time = time.time()
    active_tasks = {t.get('key') or key_of(t.get('fen', '')): t for t in tracked_tasks}
    initial_count = len(tracked_tasks)

    tracked_keys = {t['key'] for t in tracked_tasks if t.get('key')}
    tracked_task_ids = {t['task_id'] for t in tracked_tasks if t.get('task_id') is not None}
    tracked_fens = {canonicalize_fen(t['fen']) for t in tracked_tasks if t.get('fen')}

    online_workers = client.get_online_workers_cached(refresh_interval=600.0) if (client.username and client.password) else 0
    waiting_threshold = (online_workers // 2) if online_workers > 0 else 0
    threshold_info = f"trigger <= {waiting_threshold} waiting, " if waiting_threshold > 0 else ""

    logger.info(
        f"Waiting for {initial_count} task(s) "
        f"({threshold_info}poll {poll_interval}s, max {max_wait if max_wait > 0 else '∞'}s)..."
    )

    seen_active_ids: Set[int] = set()
    completed_ids: Set[int] = set()
    last_status_msg = ""

    while True:
        elapsed = int(time.time() - start_time)
        if max_wait > 0 and elapsed >= max_wait:
            logger.info(f"Max wait interval ({max_wait}s) reached. Starting next cycle...")
            return False

        # --- PATH 1: Logged-in user (my-queue) ---
        if client.username and client.password:
            q_info = client.my_queue_info(limit=200)

            # On network/connection error: DO NOT abort, wait and retry!
            if q_info is None:
                time.sleep(poll_interval)
                continue

            user_queue = q_info['tasks']
            total_own = int(q_info['total_own'])
            total_backed = int(q_info['total_backed'])

            # my-queue was successfully queried and is empty:
            # All account tasks have finished!
            if not user_queue and total_own == 0:
                logger.info(f"All submitted tasks completed ({elapsed}s)")
                return True

            leased = sum(1 for t in user_queue if t.get('state') == 'LEASED')
            pending = sum(1 for t in user_queue if t.get('state') == 'PENDING')
            total_active = total_own + total_backed
            count_str = str(total_active)
            is_queue_capped = total_own > len(user_queue)
            display_pending = max(pending, total_own - leased)
            first_tid = user_queue[0].get('task_id') if user_queue else None
            extra = f" | Task #{first_tid}" if first_tid else ""

            # Match tasks in user_queue against tracked tasks from this batch:
            our_in_queue = []
            for item in user_queue:
                tid = item.get('task_id')
                if tid is not None and tid in tracked_task_ids:
                    our_in_queue.append(item)
                    seen_active_ids.add(tid)
                    continue
                pos = item.get('position')
                if pos is not None:
                    if pos in tracked_keys or pos in tracked_fens:
                        our_in_queue.append(item)
                        if tid is not None:
                            seen_active_ids.add(tid)
                        continue
                    try:
                        pos_canon = canonicalize_fen(pos)
                        if pos_canon in tracked_fens or key_of(pos_canon) in tracked_keys:
                            our_in_queue.append(item)
                            if tid is not None:
                                seen_active_ids.add(tid)
                            continue
                    except Exception:
                        pass

            # Detect finished tasks among tasks that WERE in the queue window:
            current_tids = {item.get('task_id') for item in user_queue if item.get('task_id') is not None}
            completed_ids.update(seen_active_ids - current_tids)

            our_pending = sum(1 for t in our_in_queue if t.get('state') == 'PENDING')
            our_leased = sum(1 for t in our_in_queue if t.get('state') == 'LEASED')

            # Special case for 200+ capped queue:
            # If the queue has >200 tasks, any tracked task that hasn't even appeared
            # in the 200-task window yet is queued beyond position 200 (still waiting).
            # We don't need any extra API calls: unseen tasks are simply pending in line.
            if is_queue_capped:
                seen_task_keys_or_fens = {
                    item.get('position') for item in our_in_queue if item.get('position')
                }
                for t in tracked_tasks:
                    t_id = t.get('task_id')
                    t_key = t.get('key')
                    if (t_id is not None and (t_id in completed_ids or t_id in current_tids)) or \
                       (t_key is not None and t_key in seen_task_keys_or_fens):
                        continue
                    # Never seen in the 200 window and not completed -> waiting at position 201+!
                    our_pending += 1

                finished_count = len(completed_ids)
                at_least_one_done = (finished_count >= 1)
            else:
                # Normal case (< 200 tasks in queue): All tasks in account queue are visible.
                finished_count = max(len(completed_ids), initial_count - len(our_in_queue))
                at_least_one_done = (finished_count >= 1) or (len(user_queue) <= initial_count - 1)

            # Condition to start next cycle early:
            # 1. Remaining queued tasks are at or below waiting_threshold (online_workers // 2, or 0)
            # 2. At least one task has completed (finished_count >= 1 or user_queue <= initial_count - 1)
            effective_pending = max(pending, our_pending)
            queue_low_enough = (effective_pending <= waiting_threshold)

            if queue_low_enough and at_least_one_done:
                if finished_count >= initial_count:
                    logger.info(f"All submitted tasks completed ({elapsed}s)")
                else:
                    logger.info(
                        f"Cycle trigger: {leased} searching, {effective_pending} waiting "
                        f"(<= {waiting_threshold}), {finished_count}/{initial_count} done ({elapsed}s)"
                    )
                return True

            msg = f"[Waiting] {count_str} in my-queue ({leased} searching, {display_pending} queued{extra}) · {elapsed}s"
            if len(msg) > 98:
                msg = msg[:95] + "..."
            if msg != last_status_msg:
                logger.info(msg)
                last_status_msg = msg

            time.sleep(poll_interval)
            continue

        # --- PATH 2: External or anonymous tasks (throttled!) ---
        # Check at most 10 tasks per poll step (throttled to 20 req/s via _rate_limit)
        check_batch = list(active_tasks.items())[:10]
        finished_keys = []
        leased_count = 0

        for key, task in check_batch:
            fen = task.get('fen', '')
            if fen:
                data = client.query(fen, bypass_cache=True)
                if data and (data.get('visits', 0) > 0 or data.get('status', 'UNKNOWN') != 'UNKNOWN'):
                    finished_keys.append(key)
                else:
                    lr = client.live_request(key)
                    if lr and not lr.get('live', True):
                        finished_keys.append(key)
                    else:
                        leased_count += 1
            else:
                finished_keys.append(key)

        for k in finished_keys:
            if k in active_tasks:
                del active_tasks[k]

        finished_count = initial_count - len(active_tasks)
        if not active_tasks:
            logger.info(f"All submitted tasks completed ({elapsed}s)")
            return True

        running_count = len(active_tasks)
        pending_count = max(0, running_count - leased_count)

        if pending_count == 0 and finished_count >= 1:
            active_searching = max(0, initial_count - finished_count)
            logger.info(
                f"Cycle trigger: {active_searching} searching, 0 waiting, "
                f"{finished_count}/{initial_count} completed ({elapsed}s)"
            )
            return True

        state_parts = []
        if leased_count > 0:
            state_parts.append(f"{leased_count} searching")
        if pending_count > 0:
            state_parts.append(f"{pending_count} queued")
        state_summary = ", ".join(state_parts) if state_parts else "waiting"

        msg = f"[Waiting] {running_count}/{initial_count} active ({state_summary}) · {elapsed}s"
        if len(msg) > 98:
            msg = msg[:95] + "..."
        if msg != last_status_msg:
            logger.info(msg)
            last_status_msg = msg

        time.sleep(poll_interval)


def _parse_dotenv_file(dotenv_path: Path) -> Dict[str, str]:
    """Parses simple KEY=VALUE pairs from a `.env` file without extra dependencies."""
    values: Dict[str, str] = {}
    if not dotenv_path.is_file():
        return values

    try:
        if os.name == "posix" and (stat.S_IMODE(dotenv_path.stat().st_mode) & 0o077):
            logger.warning(
                f"Credentials file '{dotenv_path}' is readable by group/others; "
                f"consider running 'chmod 600 {dotenv_path}'."
            )
        text = dotenv_path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning(f"Could not read '{dotenv_path}': {exc}")
        return values

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            quote = val[0]
            val = val[1:-1]
            if quote == '"':
                val = re.sub(r'\\(["\\])', r'\1', val)
        else:
            val = re.sub(r'\s+#.*$', '', val).strip()
        values[key] = val

    return values


def resolve_credentials(
    cli_username: str,
    cli_password: str,
    dotenv_paths: Optional[List[Path]] = None,
) -> Tuple[str, str, str]:
    """
    Resolves (username, password, source_label) with precedence:
      1. CLI (-U/--username, -P/--password)
      2. Process environment (ATOMICDB_USER, ATOMICDB_PASSWORD)
      3. .env file in working directory or next to the script
    """
    if dotenv_paths is None:
        candidates = [Path.cwd() / ".env", Path(__file__).resolve().parent / ".env"]
        dotenv_paths = []
        seen_paths: Set[Path] = set()
        for cand in candidates:
            resolved = cand.resolve()
            if resolved not in seen_paths:
                seen_paths.add(resolved)
                dotenv_paths.append(cand)

    dotenv_vars: Dict[str, str] = {}
    dotenv_source: Optional[Path] = None
    for path in dotenv_paths:
        parsed = _parse_dotenv_file(path)
        if parsed:
            for k, v in parsed.items():
                dotenv_vars.setdefault(k, v)
            if dotenv_source is None and ("ATOMICDB_USER" in parsed or "ATOMICDB_PASSWORD" in parsed):
                dotenv_source = path

    env_user = os.environ.get("ATOMICDB_USER", "")
    env_pass = os.environ.get("ATOMICDB_PASSWORD", "")
    file_user = dotenv_vars.get("ATOMICDB_USER", "")
    file_pass = dotenv_vars.get("ATOMICDB_PASSWORD", "")

    fallback_user = env_user or file_user
    fallback_pass = env_pass or file_pass

    username = cli_username or fallback_user
    if cli_username and not cli_password and fallback_user and cli_username != fallback_user:
        logger.warning(
            f"CLI username '{cli_username}' differs from ATOMICDB_USER '{fallback_user}'; "
            "ignoring stored ATOMICDB_PASSWORD."
        )
        password = ""
    else:
        password = cli_password or fallback_pass

    if cli_username or cli_password:
        source = "CLI"
    elif env_user or env_pass:
        source = "env"
    elif dotenv_source is not None:
        source = str(dotenv_source)
    else:
        source = ""

    return username, password, source


def _parse_defender_branching(value: str) -> int:
    """Parses --defender-branching ('auto' -> -1, or non-negative integer >= 0)."""
    norm = value.strip().lower()
    if norm == "auto":
        return -1
    try:
        ival = int(norm)
    except ValueError as ex:
        raise argparse.ArgumentTypeError(
            f"invalid --defender-branching value '{value}' (expected 'auto' or integer >= 0)"
        ) from ex
    if ival < 0:
        raise argparse.ArgumentTypeError(
            f"invalid --defender-branching value '{value}' (expected 'auto' or integer >= 0)"
        )
    return ival


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="AtomicDB Minimax Queue Bot: Finds and queues critical leaf nodes."
    )
    parser.add_argument("--fen", default=DEFAULT_START_FEN, help="Root FEN (default: starting position)")
    parser.add_argument(
        "--moves",
        type=str,
        default=None,
        help="Initial move sequence (e.g. 'g1f3 f7f6' or '1. Nf3 f6') to apply to base FEN to set the root position."
    )
    parser.add_argument(
        "--strategy",
        choices=["target", "margin", "exact", "and_or", "entropy"],
        default="target",
        help="Search strategy: 'target' (proof-frontier for target score, default), "
             "'margin' (all moves within margin-cp), "
             "'exact' (strict best values along principal variation), "
             "'and_or' (attacker=OR, defender=AND), "
             "'entropy' (close variations using entropy_bits on known/scored MultiPV moves)"
    )
    parser.add_argument(
        "--attacker",
        choices=["auto", "w", "b"],
        default="auto",
        help="Side treated as attacker (OR node): 'auto' (side with positive root score, or 'w' at 0/unknown), 'w', or 'b'."
    )
    parser.add_argument(
        "--target-score",
        default="auto",
        help="Target score in cp to reach in 'target' strategy (default: 'auto' = fetches record from /atomicdb/api/roots + 1 cp, or specify integer like 1256)"
    )
    parser.add_argument(
        "--margin-cp",
        type=int,
        default=0,
        help="Centipawn tolerance for near-ties (default: 0 = strictly best move in target mode; 10 in margin mode)"
    )
    parser.add_argument(
        "--defender-branching",
        type=_parse_defender_branching,
        default="auto",
        help="Max defensive moves per AND node: 'auto' (default: all at first split, 2 afterwards), or fixed integer >= 0 (0 = unlimited)"
    )
    parser.add_argument("--max-depth", type=int, default=0, help="Max search depth in plies (0 = unlimited, default: 0)")
    parser.add_argument(
        "--max-no-progress",
        type=int,
        default=100,
        help="Max plies without capture or pawn move before treating as a 50-move draw and building progress paths (0 = disabled, default: 100)"
    )
    parser.add_argument("--max-leaves", type=int, default=0, help="Max leaves per cycle (0 = all discovered, default: 0)")
    parser.add_argument(
        "--breaker-max-leaves",
        type=int,
        default=32,
        help="Max leaves to queue per breaker pass in target mode (0 = unlimited, default: 32)"
    )
    parser.add_argument("--max-queries", type=int, default=0, help="Max API queries per cycle (0 = unlimited, default: 0)")
    parser.add_argument(
        "--skip-zero-cp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip 0 cp positions (draw / perpetual) and do not queue them as leaves (default: auto — True when target > 0, False when target <= 0)"
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=None,
        help="Minimum centipawn score for root player moves (default: auto: 1 cp if root advantage > 0, disabled if root <= 0). Filters out draws and losing moves."
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=None,
        choices=[128000000, 512000000, 2000000000],
        help="Node budget (default: 128000000. Larger budgets like 512000000 or 2000000000 only when explicitly specified)."
    )
    parser.add_argument(
        "-U", "--username",
        default="",
        help="OpenBench username (or set ATOMICDB_USER in environment / .env)"
    )
    parser.add_argument(
        "-P", "--password",
        default="",
        help="OpenBench password (or set ATOMICDB_PASSWORD in environment / .env)"
    )
    parser.add_argument("--server", default=DEFAULT_SERVER, help="AtomicDB base URL")
    parser.add_argument("--dry-run", action="store_true", help="Simulate only, do not send real requests")
    parser.add_argument(
        "--mode",
        choices=["once", "loop"],
        default="loop",
        help="Operating mode: 'once' (single pass) or 'loop' (reactive daemon, default: loop)"
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=5,
        help="Interval in seconds for polling task completion (default: 5s)"
    )
    parser.add_argument(
        "--max-wait",
        type=int,
        default=600,
        help="Max wait time in seconds before re-checking (default: 600s, 0 = unlimited)"
    )
    parser.add_argument(
        "--idle-interval",
        type=int,
        default=5,
        help="Wait time in seconds if no tasks are active or during dry run (default: 5s)"
    )
    return parser.parse_args()


def resolve_target_score(
    client: AtomicDBClient,
    root_fen: str,
    target_arg: str,
    min_target: Optional[int] = None,
    curr_score: Optional[int] = None,
    attacker_stm: str = "w"
) -> Tuple[int, str, Optional[dict]]:
    """
    Resolves the target score (in centipawns, in `attacker_stm` POV) for the given root position.
    `curr_score`, if provided, is the raw STM-POV score from `/api/query` for `root_fen`.
    Returns (target_score, description, position_record).
    """
    if target_arg.lower() != "auto":
        try:
            target = int(target_arg)
            if min_target is not None and target < min_target:
                target = min_target
                return target, f"advanced beyond root score: {format_pawns(target)}", None
            return target, f"explicitly set to {format_pawns(target)}", None
        except ValueError:
            logger.warning(f"Invalid --target-score value '{target_arg}'. Defaulting to 'auto'.")

    root_stm = root_fen.split()[1] if len(root_fen.split()) > 1 else 'w'

    # Auto resolution from /atomicdb/api/roots combined with live root score
    rec = client.get_position_record(fen=root_fen)
    if rec:
        if attacker_stm == 'w':
            best_rec_val = rec.get('best_value')
        else:
            worst_val = rec.get('worst_value')
            best_rec_val = -worst_val if worst_val is not None else None
    else:
        best_rec_val = None

    # Fetch live score to ensure target doesn't lag behind asynchronous record updates
    if curr_score is None:
        data = client.query(root_fen, bypass_cache=True)
        curr_score = data.get('score') if data else None
    att_curr_score = _to_attacker_pov(curr_score, root_stm, attacker_stm)

    if best_rec_val is not None or att_curr_score is not None:
        if best_rec_val is not None and (att_curr_score is None or best_rec_val >= att_curr_score):
            effective_record = best_rec_val
            source = "from /api/roots: record"
        else:
            effective_record = att_curr_score
            source = "from /api/query: current score"

        target = effective_record + 1
        if min_target is not None and target < min_target:
            target = min_target

        if effective_record is not None and target == effective_record + 1:
            return target, f"auto-fetched {source} {format_pawns(effective_record)} + 0.01", rec
        else:
            return target, f"auto-advanced beyond current root score: {format_pawns(target)}", rec

    # Fallback default
    target = min_target if min_target is not None else 1
    return target, f"default advantage target: {format_pawns(target)}", None


def refresh_target_score(
    client: AtomicDBClient,
    root_fen: str,
    target_arg: str,
    current_target: int,
    attacker_stm: Optional[str] = None,
    banner_pad: bool = False
) -> Optional[int]:
    """
    Re-queries live root score and (in 'auto' mode) /api/roots.
    If the target was reached or superseded by a higher record, prints a banner
    and returns the updated target_score; otherwise returns None.
    """
    root_stm = root_fen.split()[1] if len(root_fen.split()) > 1 else 'w'
    root_data = client.query(root_fen, bypass_cache=True)
    raw_score = root_data.get('score') if root_data else None
    eff_attacker = attacker_stm if attacker_stm in ('w', 'b') else resolve_attacker_stm(root_stm, raw_score)
    cur_score = _to_attacker_pov(raw_score, root_stm, eff_attacker)

    if cur_score is not None and cur_score >= current_target:
        if banner_pad:
            print()
        print("=" * 80)
        print(f" 🏆 TARGET ACHIEVED! Root score reached {format_pawns(cur_score)} (Target was: {format_pawns(current_target)}) 🏆")
        print("=" * 80 + ("\n" if banner_pad else ""))
        new_target, desc, _ = resolve_target_score(
            client=client,
            root_fen=root_fen,
            target_arg=target_arg,
            min_target=cur_score + 1,
            curr_score=raw_score,
            attacker_stm=eff_attacker
        )
        logger.info(f"Advancing to next target: {format_pawns(new_target)} ({desc})\n")
        return new_target

    if target_arg.lower() == "auto":
        fresh_target, fresh_desc, fresh_rec = resolve_target_score(
            client=client,
            root_fen=root_fen,
            target_arg="auto",
            min_target=current_target,
            curr_score=raw_score,
            attacker_stm=eff_attacker
        )
        if fresh_target > current_target:
            if fresh_rec:
                rec_val = (
                    fresh_rec.get('best_value') if eff_attacker == 'w'
                    else (-fresh_rec['worst_value'] if fresh_rec.get('worst_value') is not None else None)
                )
            else:
                rec_val = None
            if rec_val is None:
                rec_val = fresh_target - 1
            if banner_pad:
                print()
            print("=" * 80)
            print(f" 🏆 NEW RECORD IN /api/roots: {format_pawns(rec_val)} (Previous target was: {format_pawns(current_target)}) 🏆")
            print("=" * 80 + ("\n" if banner_pad else ""))
            logger.info(f"Advancing to next target: {format_pawns(fresh_target)} ({fresh_desc})\n")
            return fresh_target

    return None


def _wait_for_existing_user_queue(
    client: AtomicDBClient,
    poll_interval: int,
    max_wait: int,
    log_msg: str
) -> bool:
    """If the user has active tasks in `my-queue`, waits for them and returns True."""
    if not (client.username and client.password):
        return False
    q_info = client.my_queue_info(limit=200)
    if not q_info:
        return False
    user_tasks = q_info['tasks']
    total_own = int(q_info['total_own'])
    total_backed = int(q_info['total_backed'])
    if not user_tasks and total_own == 0:
        return False
    logger.info(log_msg.format(count=total_own + total_backed))
    wait_for_completion(
        client=client,
        tracked_tasks=[
            {
                'task_id': t.get('task_id'),
                'key': t.get('position'),
                'fen': t.get('fen'),
            }
            for t in user_tasks if isinstance(t, dict)
        ],
        poll_interval=poll_interval,
        max_wait=max_wait,
    )
    return True


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S"
    )
    args = parse_arguments()

    target_budget = args.budget if args.budget is not None else 128_000_000
    max_allowed_budget = target_budget

    b_label = f"{format_budget(target_budget)} nodes"
    if args.budget is None:
        b_label += " (default limit: max 128M)"
    else:
        b_label += " (explicitly specified)"

    effective_root_fen = resolve_root_fen(args.fen, args.moves)
    root_stm = effective_root_fen.split()[1] if len(effective_root_fen.split()) > 1 else 'w'
    stm_name = "White" if root_stm == 'w' else "Black"
    moves_san_display = None
    if args.moves:
        _, parsed_root_moves = _parse_move_sequence(args.fen, args.moves)
        moves_san_display = chess.variant.AtomicBoard(args.fen).variation_san(parsed_root_moves)

    min_score_display = (
        f"{format_pawns(args.min_score)} (explicit)" if args.min_score is not None
        else "Auto (>= +0.01 if winning, unrestricted if <= 0.00)"
    )

    username, password, auth_source = resolve_credentials(args.username, args.password)
    if username and not password:
        logger.warning(f"Username '{username}' provided without a password; requests will be unauthenticated.")

    client = AtomicDBClient(base_url=args.server, username=username, password=password)

    init_root_data = client.query(effective_root_fen, bypass_cache=True)
    init_raw_score = init_root_data.get('score') if init_root_data else None
    attacker_stm = resolve_attacker_stm(root_stm, init_raw_score, args.attacker)
    attacker_name = "White" if attacker_stm == 'w' else "Black"
    init_att_score = _to_attacker_pov(init_raw_score, root_stm, attacker_stm)
    if args.attacker != "auto":
        att_desc = f"explicit --attacker {args.attacker}"
    elif init_att_score is not None:
        att_desc = f"auto from root score: {format_pawns(init_att_score)}"
    else:
        att_desc = "default White (root score unavailable)"

    target_score: Optional[int] = None
    target_desc: str = ""
    rec_dict: Optional[dict] = None
    if args.strategy == "target":
        target_score, target_desc, rec_dict = resolve_target_score(
            client=client,
            root_fen=effective_root_fen,
            target_arg=args.target_score,
            curr_score=init_raw_score,
            attacker_stm=attacker_stm
        )

    eff_margin_cp = 10 if (args.strategy == "margin" and args.margin_cp == 0) else args.margin_cp
    eff_defender_branching = args.defender_branching

    def _resolve_skip_zero_cp(curr_target: Optional[int]) -> bool:
        if args.skip_zero_cp is not None:
            return args.skip_zero_cp
        return not (
            args.strategy == "target"
            and curr_target is not None
            and curr_target <= 0
        )

    eff_skip_zero_cp = _resolve_skip_zero_cp(target_score)

    print("================================================================================")
    print("                     ATOMICDB MINIMAX QUEUE BOT                                 ")
    print("================================================================================")
    print(f" Server     : {args.server}")
    if args.strategy == "entropy":
        strategy_detail = "min H on OR, max H on AND, scored moves only"
    elif eff_margin_cp > 0:
        strategy_detail = f"margin: {format_pawns(eff_margin_cp, signed=False)}"
    else:
        strategy_detail = "strict best move"
    print(f" Strategy   : {args.strategy.upper()} ({strategy_detail})")
    if args.strategy == "target" and target_score is not None:
        print(f" Target     : {format_pawns(target_score)} for {attacker_name} ({target_desc})")
    print(f" Root FEN   : {effective_root_fen} ({stm_name} to move)")
    print(f" Attacker   : {attacker_name} (OR) vs {'Black' if attacker_stm == 'w' else 'White'} (AND) [{att_desc}]")
    if moves_san_display:
        wrapped_moves = wrap_san_path(moves_san_display, indent_len=14)
        print(f" Moves      : {wrapped_moves[0]}")
        for m_line in wrapped_moves[1:]:
            print(f"              {m_line}")
    depth_str = "Unlimited" if args.max_depth == 0 else f"{args.max_depth} plies"
    no_prog_str = "Disabled" if args.max_no_progress == 0 else f"{args.max_no_progress} plies"
    leaves_str = "All discovered" if args.max_leaves == 0 else str(args.max_leaves)
    if eff_defender_branching < 0:
        branching_str = "auto (1st split:all, then:2)"
    elif eff_defender_branching == 0:
        branching_str = "Unlimited"
    else:
        branching_str = str(eff_defender_branching)
    if args.strategy in ("target", "and_or", "entropy"):
        print(f" Defender Br: {branching_str} max defensive tries per AND node")
    if args.strategy == "target":
        breaker_max_str = "Unlimited" if args.breaker_max_leaves == 0 else str(args.breaker_max_leaves)
        print(f" Breaker Max: {breaker_max_str} leaves per breaker pass")
    print(f" Max Depth  : {depth_str} | No-Progress: {no_prog_str} | Max Leaves: {leaves_str}")
    if eff_skip_zero_cp:
        zero_filter_str = "Active (skip 0.00 / draw)"
    elif args.skip_zero_cp is None:
        zero_filter_str = "Inactive (auto-disabled for target <= 0.00)"
    else:
        zero_filter_str = "Inactive"
    print(f" 0.00 Filter: {zero_filter_str} | Min Score: {min_score_display}")
    print(f" Budget     : {b_label}")
    print(f" Mode       : {args.mode.upper()}" + (f" (polling: every {args.poll_interval}s)" if args.mode == "loop" else ""))
    print(f" Dry Run    : {args.dry_run}")
    if username:
        source_suffix = f" (via {auth_source})" if auth_source else ""
        print(f" Account    : {username}{source_suffix}")
    print("================================================================================\n")

    if args.strategy == "entropy" and attacker_stm != "w":
        logger.warning(
            "AtomicDB entropy_bits is computed for the White campaign; "
            "falling back to score ordering for Black attacker."
        )

    explorer = MinimaxFrontierExplorer(
        client=client,
        strategy=args.strategy,
        target_score=target_score,
        margin_cp=eff_margin_cp,
        defender_branching=eff_defender_branching,
        max_depth=args.max_depth,
        max_leaves=args.max_leaves,
        max_queries=args.max_queries,
        skip_zero_cp=eff_skip_zero_cp,
        min_score=args.min_score,
        max_no_progress=args.max_no_progress,
        attacker_stm=attacker_stm
    )

    if args.strategy == "target" and target_score is not None:
        if init_att_score is not None and init_att_score >= target_score:
            print("=" * 80)
            print(f" 🏆 TARGET ALREADY ACHIEVED! Root score is {format_pawns(init_att_score)} (Target was: {format_pawns(target_score)}) 🏆")
            print("=" * 80)
            target_score, target_desc, _ = resolve_target_score(
                client=client,
                root_fen=effective_root_fen,
                target_arg=args.target_score,
                min_target=init_att_score + 1,
                curr_score=init_raw_score,
                attacker_stm=attacker_stm
            )
            explorer.target_score = target_score
            explorer.skip_zero_cp = _resolve_skip_zero_cp(target_score)
            logger.info(f"Advancing to next target: {format_pawns(target_score)} ({target_desc})\n")

    try:
        if args.mode == "once":
            run_cycle(
                client=client,
                explorer=explorer,
                root_fen=effective_root_fen,
                max_queue=args.max_leaves,
                budget=target_budget,
                max_allowed_budget=max_allowed_budget,
                dry_run=args.dry_run,
                target_arg=args.target_score,
                breaker_max_leaves=args.breaker_max_leaves
            )
        else:
            logger.info("Starting reactive monitoring loop...")

            while True:
                try:
                    if explorer.strategy == "target" and target_score is not None:
                        new_target = refresh_target_score(
                            client=client,
                            root_fen=effective_root_fen,
                            target_arg=args.target_score,
                            current_target=target_score,
                            attacker_stm=attacker_stm,
                            banner_pad=True
                        )
                        if new_target is not None:
                            target_score = new_target
                            explorer.target_score = new_target
                            explorer.skip_zero_cp = _resolve_skip_zero_cp(new_target)

                    tracked_tasks = run_cycle(
                        client=client,
                        explorer=explorer,
                        root_fen=effective_root_fen,
                        max_queue=args.max_leaves,
                        budget=target_budget,
                        max_allowed_budget=max_allowed_budget,
                        dry_run=args.dry_run,
                        target_arg=args.target_score,
                        breaker_max_leaves=args.breaker_max_leaves
                    )

                    if explorer.strategy == "target" and explorer.target_score is not None and target_score != explorer.target_score:
                        target_score = explorer.target_score
                        explorer.skip_zero_cp = _resolve_skip_zero_cp(target_score)
                        if not tracked_tasks and not args.dry_run:
                            continue

                    if args.dry_run:
                        logger.info(f"Dry run: Pausing {args.idle_interval}s before next check...")
                        time.sleep(args.idle_interval)
                        continue

                    if not tracked_tasks:
                        if _wait_for_existing_user_queue(
                            client, args.poll_interval, args.max_wait,
                            "{count} active task(s) found in 'my-queue'. Waiting for completion..."
                        ):
                            continue

                        logger.info(f"No active tasks to monitor. Waiting {args.idle_interval}s before next check...")
                        time.sleep(args.idle_interval)
                        continue

                    # Dynamically and reactively wait for completion of tasks!
                    wait_for_completion(
                        client=client,
                        tracked_tasks=tracked_tasks,
                        poll_interval=args.poll_interval,
                        max_wait=args.max_wait
                    )

                except KeyboardInterrupt:
                    logger.info("Terminated by user.")
                    break
                except Exception as e:
                    logger.error(f"Unexpected error in cycle: {e}", exc_info=True)
                    time.sleep(args.idle_interval)
    finally:
        client.close()


if __name__ == '__main__':
    main()
