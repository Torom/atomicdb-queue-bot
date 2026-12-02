#!/usr/bin/env python3
"""
AtomicDB PGN / .pgn.zst Batch Uploader
======================================
Streams `.pgn` and `.pgn.zst` files (single files or directory trees), filters
games and positions by depth, piece counts, frequency, Elo, player, and result,
deduplicates transpositions, skips known analyzed positions via a persistent
SQLite cache + parent-move pruning, and queues missing positions cleanly into
AtomicDB via `/api/request-children` (batched) and `/api/request` (singles).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import io
import logging
import multiprocessing
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
from typing import Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Set, TextIO, Tuple

import chess
import chess.variant

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from atomic_minimax_queue import (
    AtomicDBClient,
    DEFAULT_SERVER,
    REQUEST_CHILDREN_MAX_SELECT,
    canonicalize_fen,
    format_budget,
    key_of,
    resolve_credentials,
)

logger = logging.getLogger("AtomicPGNUpload")

DEFAULT_BUDGET = 128_000_000
DEFAULT_CACHE_DB = ".atomicdb_pgn_cache.sqlite"
DEFAULT_POLL_INTERVAL = 15
DONE_REASONS = ("already-analyzed", "closed", "already-solved", "ladder-spent")


@dataclass
class PositionRecord:
    """Aggregated metadata for a deduplicated canonical FEN across scanned games."""
    fen: str
    min_ply: int
    count: int
    first_idx: int


HEADER_UNESCAPE_RE = re.compile(r'\\(["\\])')
RESULT_TOKENS = frozenset({"1-0", "0-1", "1/2-1/2", "*"})
BRACE_COMMENT_RE = re.compile(r'\{[^}]*\}')
ZERO_CASTLE_RE = re.compile(r'^0-0(?:-0)?[+#]?[!?]*$')
STARTPOS_FEN = canonicalize_fen(chess.variant.AtomicBoard().fen())
MAX_TRANSITION_CACHE_SIZE = 200_000

# (child_fen, uci, total_pieces, non_pawn, pawns, is_variant_end, has_legal_moves)
TransitionEntry = Tuple[str, str, int, int, int, bool, Optional[bool]]


@dataclass(frozen=True)
class ScanConfig:
    """Picklable scanning parameters passed to single-file worker processes."""
    max_ply: int
    min_ply: int
    min_pieces: int
    min_non_pawn_pieces: int
    min_elo: int
    player: str
    result: str
    min_game_plies: int
    max_games: int
    require_atomic_variant: bool
    titles: FrozenSet[str] = frozenset()

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "ScanConfig":
        raw_title = getattr(args, "title", "") or ""
        titles = frozenset(t.strip().upper() for t in raw_title.split(",") if t.strip())
        return cls(
            max_ply=args.max_ply,
            min_ply=args.min_ply,
            min_pieces=args.min_pieces,
            min_non_pawn_pieces=args.min_non_pawn_pieces,
            min_elo=args.min_elo,
            player=args.player,
            result=args.result,
            min_game_plies=args.min_game_plies,
            max_games=args.max_games,
            require_atomic_variant=args.require_atomic_variant,
            titles=titles,
        )

    def wanted_tags(self) -> FrozenSet[str]:
        tags = {"Variant", "FEN", "Site"}
        if self.min_elo > 0:
            tags.update(("WhiteElo", "BlackElo"))
        if self.player:
            tags.update(("White", "Black"))
        if self.titles:
            tags.update(("WhiteTitle", "BlackTitle"))
        if self.result != "any":
            tags.add("Result")
        return frozenset(tags)


@dataclass
class ScanStats:
    """Summary counters produced by PGN scanning."""
    files_processed: int = 0
    games_seen: int = 0
    games_matched: int = 0
    games_skipped_variant: int = 0
    games_skipped_filter: int = 0
    games_skipped_errors: int = 0
    positions_seen: int = 0


@dataclass
class UploadStats:
    """Summary counters produced by the upload stage."""
    cache_hits: int = 0
    parent_pruned: int = 0
    queued: int = 0
    already_queued: int = 0
    already_analyzed: int = 0
    dry_run_would_queue: int = 0
    cancelled_budget: int = 0
    errors: int = 0
    http_get_parent: int = 0
    http_get_single: int = 0
    http_post_batch: int = 0
    http_post_single: int = 0


def discover_pgn_files(inputs: Iterable[str], recursive: bool = True) -> List[Path]:
    """
    Collects `.pgn` and `.pgn.zst` files from file or directory arguments,
    sorted stably and deduplicated by resolved path.
    """
    found: List[Path] = []
    seen_resolved: Set[Path] = set()

    def _is_pgn(p: Path) -> bool:
        name = p.name.lower()
        return name.endswith(".pgn") or name.endswith(".pgn.zst")

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen_resolved:
            seen_resolved.add(rp)
            found.append(p)

    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            logger.warning(f"Input path does not exist, skipping: {p}")
            continue
        if p.is_file():
            if _is_pgn(p):
                _add(p)
            else:
                logger.warning(f"Skipping non-.pgn/.pgn.zst file: {p}")
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.iterdir()
            dir_files = sorted(
                (child for child in iterator if child.is_file() and _is_pgn(child)),
                key=lambda item: str(item),
            )
            for child in dir_files:
                _add(child)
        else:
            logger.warning(f"Ignoring non-file/non-directory path: {p}")

    return found


@contextmanager
def open_pgn_text(path: Path) -> Iterator[TextIO]:
    """
    Opens a `.pgn` or `.pgn.zst` file as a UTF-8 text stream.
    Uses Python 3.14+ stdlib `compression.zstd` first, falling back to `zstandard`
    or `zstd -dc` subprocess streaming.
    """
    is_zst = path.name.lower().endswith(".zst")
    if not is_zst:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            yield f
        return

    try:
        import compression.zstd as std_zstd  # type: ignore[import-not-found]
        with std_zstd.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield f
        return
    except ImportError:
        pass

    try:
        import zstandard  # type: ignore[import-not-found]
        with zstandard.open(path, "rt", encoding="utf-8", errors="replace") as f:
            yield f
        return
    except ImportError:
        pass

    proc = subprocess.Popen(
        ["zstd", "-dc", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.stdout is None:
        proc.kill()
        proc.wait()
        raise RuntimeError(f"Failed to open stdout pipe for zstd on {path}")
    wrapper = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace")
    try:
        yield wrapper
    finally:
        try:
            wrapper.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.stderr is not None:
            proc.stderr.close()


class KnownDoneCache:
    """Persistent SQLite cache of AtomicDB positions already solved or analyzed."""

    def __init__(self, db_path: Optional[Path]):
        self.db_path = db_path
        self.conn: Optional[sqlite3.Connection] = None
        self._dirty = 0
        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(db_path))
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS done_positions (
                    fen TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    completed_budget INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self.conn.commit()

    def is_done(self, fen: str, requested_budget: int) -> bool:
        """Returns True if `fen` is proven or analyzed with at least `requested_budget`."""
        if self.conn is None:
            return False
        cur = self.conn.execute(
            "SELECT status, completed_budget FROM done_positions WHERE fen = ?",
            (canonicalize_fen(fen),),
        )
        row = cur.fetchone()
        if row is None:
            return False
        status, completed_budget = row
        return status != "UNKNOWN" or completed_budget >= requested_budget

    def mark_done(self, fen: str, status: str, completed_budget: int) -> None:
        """Records `fen` as solved or analyzed at `completed_budget`."""
        if self.conn is None:
            return
        cf = canonicalize_fen(fen)
        self.conn.execute(
            """
            INSERT INTO done_positions (fen, status, completed_budget, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(fen) DO UPDATE SET
                status = CASE
                    WHEN excluded.status != 'UNKNOWN' THEN excluded.status
                    ELSE done_positions.status
                END,
                completed_budget = MAX(done_positions.completed_budget, excluded.completed_budget),
                updated_at = excluded.updated_at
            """,
            (cf, status or "UNKNOWN", max(0, int(completed_budget)), time.time()),
        )
        self._dirty += 1
        if self._dirty >= 50:
            self.conn.commit()
            self._dirty = 0

    def commit(self) -> None:
        if self.conn is not None and self._dirty > 0:
            self.conn.commit()
            self._dirty = 0

    def close(self) -> None:
        if self.conn is not None:
            self.conn.commit()
            self.conn.close()
            self.conn = None


def _iter_pgn_records(
    stream: TextIO,
    wanted_tags: Optional[FrozenSet[str]] = None,
    header_filter: Optional[Callable[[Dict[str, str]], Tuple[bool, str]]] = None,
) -> Iterator[Tuple[Dict[str, str], str, bool, str]]:
    """
    Fast single-pass PGN record reader.
    Parses `[Tag "Value"]` lines with string indexing instead of per-line regex,
    retains only `wanted_tags` when specified, and skips buffering movetext lines
    when `header_filter` rejects a game.
    """
    headers: Dict[str, str] = {}
    move_lines: List[str] = []
    has_headers = False
    in_moves = False
    saw_blank_after_headers = False
    checked = False
    passed = True
    reason = "ok"

    def _finalize() -> Tuple[Dict[str, str], str, bool, str]:
        nonlocal checked, passed, reason
        if not checked and header_filter is not None:
            passed, reason = header_filter(headers)
        movetext = "\n".join(move_lines) if (passed and move_lines) else ""
        return headers, movetext, passed, reason

    def _reset() -> None:
        nonlocal headers, move_lines, has_headers, in_moves, saw_blank_after_headers, checked, passed, reason
        headers = {}
        move_lines = []
        has_headers = False
        in_moves = False
        saw_blank_after_headers = False
        checked = False
        passed = True
        reason = "ok"

    for raw_line in stream:
        line = raw_line.strip()
        if line and line[0] == "\ufeff":
            line = line.lstrip("\ufeff").strip()

        if not line:
            if in_moves:
                yield _finalize()
                _reset()
            elif has_headers:
                saw_blank_after_headers = True
            continue

        if line[0] == "[" and line[-1] == "]":
            sp = line.find(" ")
            if sp > 1:
                q1 = line.find('"', sp + 1)
                q2 = line.rfind('"')
                if (
                    q1 != -1
                    and q2 > q1
                    and not line[sp + 1:q1].strip()
                    and not line[q2 + 1:-1].strip()
                ):
                    if in_moves or saw_blank_after_headers:
                        yield _finalize()
                        _reset()
                    has_headers = True
                    tag = line[1:sp]
                    if wanted_tags is None or tag in wanted_tags:
                        val = line[q1 + 1:q2]
                        if "\\" in val:
                            val = HEADER_UNESCAPE_RE.sub(r"\1", val)
                        headers[tag] = val
                    continue

        saw_blank_after_headers = False
        if not in_moves:
            in_moves = True
            if header_filter is not None:
                passed, reason = header_filter(headers)
                checked = True
        if passed:
            move_lines.append(line)

    if has_headers or in_moves:
        yield _finalize()


def iter_raw_pgn_games(
    stream: TextIO,
    wanted_tags: Optional[FrozenSet[str]] = None,
) -> Iterator[Tuple[Dict[str, str], str]]:
    """Streams `(headers, movetext)` tuples from a PGN text stream."""
    for headers, movetext, _, _ in _iter_pgn_records(stream, wanted_tags=wanted_tags):
        yield headers, movetext


def _strip_parens(text: str) -> str:
    """Removes possibly nested `(...)` PGN variations."""
    out: List[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def extract_mainline_sans(movetext: str) -> List[str]:
    """Extracts mainline SAN move strings from raw PGN movetext."""
    if not movetext:
        return []
    if "{" in movetext:
        movetext = BRACE_COMMENT_RE.sub(" ", movetext)
    if ";" in movetext:
        movetext = "\n".join(ln.split(";", 1)[0] for ln in movetext.splitlines())
    if "(" in movetext:
        movetext = _strip_parens(movetext)

    sans: List[str] = []
    for tok in movetext.split():
        if tok in RESULT_TOKENS:
            break
        if tok.startswith("$") or tok == "...":
            continue
        if ZERO_CASTLE_RE.match(tok):
            clean = tok.rstrip("!?")
            if clean:
                sans.append(clean)
            continue
        if tok[0].isdigit():
            dot = tok.rfind(".")
            if dot == -1:
                continue
            tok = tok[dot + 1:]
            if not tok:
                continue
            if ZERO_CASTLE_RE.match(tok):
                clean = tok.rstrip("!?")
                if clean:
                    sans.append(clean)
                continue
        if tok in RESULT_TOKENS:
            break
        clean = tok.rstrip("!?")
        if clean:
            sans.append(clean)
    return sans


def _parse_elo(raw: Optional[str]) -> Optional[int]:
    if not raw:
        return None
    try:
        return int(raw.strip())
    except ValueError:
        return None


def _game_passes_headers(headers: Dict[str, str], cfg: ScanConfig) -> Tuple[bool, str]:
    """Checks Variant, Elo, player, and result headers before parsing moves."""
    variant = (headers.get("Variant") or "").strip().lower()
    if cfg.require_atomic_variant:
        if variant != "atomic":
            return False, "variant"
    elif variant and variant not in ("atomic", "atomic chess"):
        return False, "variant"

    if cfg.min_elo > 0:
        w_elo = _parse_elo(headers.get("WhiteElo"))
        b_elo = _parse_elo(headers.get("BlackElo"))
        if w_elo is None or b_elo is None or w_elo < cfg.min_elo or b_elo < cfg.min_elo:
            return False, "filter"

    if cfg.player:
        needle = cfg.player.lower()
        white_p = (headers.get("White") or "").lower()
        black_p = (headers.get("Black") or "").lower()
        if needle not in white_p and needle not in black_p:
            return False, "filter"

    if cfg.titles:
        w_title = (headers.get("WhiteTitle") or "").strip().upper()
        b_title = (headers.get("BlackTitle") or "").strip().upper()
        if w_title not in cfg.titles or b_title not in cfg.titles:
            return False, "filter"

    res_filter = cfg.result
    if res_filter != "any":
        res = (headers.get("Result") or "").strip()
        if res_filter == "decisive":
            if res not in ("1-0", "0-1"):
                return False, "filter"
        elif res != res_filter:
            return False, "filter"

    return True, "ok"


def _check_position_metrics(
    ply: int,
    total_pieces: int,
    non_pawn: int,
    pawns: int,
    is_terminal: bool,
    cfg: ScanConfig,
) -> Tuple[bool, bool]:
    """Returns `(include_this_pos, should_continue_replay)` from precomputed position metrics."""
    if is_terminal:
        return False, False
    if cfg.max_ply > 0 and ply > cfg.max_ply:
        return False, False
    if cfg.min_pieces > 0 and total_pieces < cfg.min_pieces:
        return False, False
    if cfg.min_non_pawn_pieces > 0 and non_pawn < cfg.min_non_pawn_pieces:
        # If even promoting every remaining pawn cannot reach the threshold, stop.
        if non_pawn + pawns < cfg.min_non_pawn_pieces:
            return False, False
        return False, True
    if ply < cfg.min_ply:
        return False, True
    return True, True


def _scan_single_file(
    file_path: Path,
    cfg: ScanConfig,
    trans_cache: Optional[Dict[Tuple[str, str], TransitionEntry]] = None,
    max_games_limit: int = 0,
) -> Tuple[Dict[str, PositionRecord], Dict[str, Dict[str, str]], ScanStats]:
    """Scans one `.pgn` / `.pgn.zst` file using header pre-filtering and a bounded transition cache."""
    positions: Dict[str, PositionRecord] = {}
    parent_children: Dict[str, Dict[str, str]] = {}
    stats = ScanStats(files_processed=1)
    next_idx = 0
    if trans_cache is None:
        trans_cache = {}

    wanted = cfg.wanted_tags()
    header_cb = lambda h: _game_passes_headers(h, cfg)

    with open_pgn_text(file_path) as stream:
        for headers, movetext, ok, skip_reason in _iter_pgn_records(
            stream,
            wanted_tags=wanted,
            header_filter=header_cb,
        ):
            if max_games_limit > 0 and stats.games_seen >= max_games_limit:
                break
            stats.games_seen += 1

            if not ok:
                if skip_reason == "variant":
                    stats.games_skipped_variant += 1
                else:
                    stats.games_skipped_filter += 1
                continue

            sans = extract_mainline_sans(movetext)
            num_sans = len(sans)
            if cfg.min_game_plies > 0 and num_sans < cfg.min_game_plies:
                stats.games_skipped_filter += 1
                continue

            fen_hdr = headers.get("FEN")
            board: Optional[chess.variant.AtomicBoard]
            if fen_hdr:
                try:
                    board = chess.variant.AtomicBoard(fen_hdr)
                except Exception as ex:
                    logger.debug(f"Skipping game with invalid FEN '{fen_hdr}': {ex}")
                    stats.games_skipped_errors += 1
                    continue
                cur_fen = canonicalize_fen(board.fen())
                total0 = board.occupied.bit_count()
                pawns0 = board.pawns.bit_count()
                non_pawn0 = (board.occupied & ~(board.pawns | board.kings)).bit_count()
                term0 = board.is_variant_end() or not any(board.generate_legal_moves())
            else:
                board = None
                cur_fen = STARTPOS_FEN
                total0 = 32
                non_pawn0 = 14
                pawns0 = 16
                term0 = False

            game_records: List[Tuple[str, int, Optional[str], Optional[str]]] = []
            inc0, cont0 = _check_position_metrics(0, total0, non_pawn0, pawns0, term0, cfg)
            if inc0:
                game_records.append((cur_fen, 0, None, None))

            had_error = False
            if not cont0 and term0 and num_sans > 0:
                had_error = True
            elif cont0:
                ply = 0
                for san_idx, san in enumerate(sans):
                    is_last_san = san_idx + 1 == num_sans
                    next_ply = ply + 1

                    entry = trans_cache.get((cur_fen, san)) if board is None else None
                    if entry is not None:
                        child_fen, uci, total_pieces, non_pawn, pawns, is_var_end, has_legal = entry
                        need_legal_check = (not is_var_end) and (
                            is_last_san or (cfg.max_ply > 0 and next_ply == cfg.max_ply)
                        )
                        if need_legal_check and has_legal is None:
                            tmp_b = chess.variant.AtomicBoard(child_fen)
                            has_legal = any(tmp_b.generate_legal_moves())
                            trans_cache[(cur_fen, san)] = (
                                child_fen,
                                uci,
                                total_pieces,
                                non_pawn,
                                pawns,
                                is_var_end,
                                has_legal,
                            )
                        is_terminal = is_var_end or (has_legal is False)
                    else:
                        if board is None:
                            board = chess.variant.AtomicBoard(cur_fen)
                        try:
                            move = board.parse_san(san)
                        except ValueError:
                            site = headers.get("Site", "?")
                            logger.debug(
                                f"Discarding corrupt Atomic game ({site}) at ply {ply}: illegal SAN '{san}'"
                            )
                            had_error = True
                            break

                        board.push(move)
                        child_fen = canonicalize_fen(board.fen())
                        uci = move.uci().lower()
                        total_pieces = board.occupied.bit_count()
                        pawns = board.pawns.bit_count()
                        non_pawn = (board.occupied & ~(board.pawns | board.kings)).bit_count()
                        is_var_end = board.is_variant_end()
                        need_legal_check = (not is_var_end) and (
                            is_last_san or (cfg.max_ply > 0 and next_ply == cfg.max_ply)
                        )
                        has_legal = any(board.generate_legal_moves()) if need_legal_check else None
                        if len(trans_cache) < MAX_TRANSITION_CACHE_SIZE and (cur_fen, san) not in trans_cache:
                            trans_cache[(cur_fen, san)] = (
                                child_fen,
                                uci,
                                total_pieces,
                                non_pawn,
                                pawns,
                                is_var_end,
                                has_legal,
                            )
                        is_terminal = is_var_end or (has_legal is False)

                    inc, cont = _check_position_metrics(
                        next_ply, total_pieces, non_pawn, pawns, is_terminal, cfg
                    )
                    if inc:
                        game_records.append((child_fen, next_ply, cur_fen, uci))
                    ply = next_ply
                    cur_fen = child_fen
                    if not cont:
                        if is_terminal and not is_last_san:
                            site = headers.get("Site", "?")
                            logger.debug(
                                f"Discarding corrupt Atomic game ({site}) at ply {ply}: moves continue after game end"
                            )
                            had_error = True
                        break

            if had_error:
                stats.games_skipped_errors += 1
                continue

            stats.games_matched += 1
            game_seen_fens: Set[str] = set()
            for pos_fen, rec_ply, p_fen, move_uci in game_records:
                stats.positions_seen += 1
                rec = positions.get(pos_fen)
                is_new_in_game = pos_fen not in game_seen_fens
                if is_new_in_game:
                    game_seen_fens.add(pos_fen)
                if rec is None:
                    positions[pos_fen] = PositionRecord(
                        fen=pos_fen,
                        min_ply=rec_ply,
                        count=1,
                        first_idx=next_idx,
                    )
                    next_idx += 1
                else:
                    if rec_ply < rec.min_ply:
                        rec.min_ply = rec_ply
                    if is_new_in_game:
                        rec.count += 1
                if p_fen is not None and move_uci is not None:
                    parent_children.setdefault(p_fen, {}).setdefault(move_uci, pos_fen)

    return positions, parent_children, stats


def _scan_single_file_worker(
    task: Tuple[Path, ScanConfig],
) -> Tuple[Dict[str, PositionRecord], Dict[str, Dict[str, str]], ScanStats]:
    """Top-level picklable worker entry point for `ProcessPoolExecutor`."""
    file_path, cfg = task
    return _scan_single_file(file_path, cfg)


def _merge_scan_results(
    results: Iterable[Tuple[Dict[str, PositionRecord], Dict[str, Dict[str, str]], ScanStats]],
) -> Tuple[Dict[str, PositionRecord], Dict[str, Dict[str, str]], ScanStats]:
    """Merges per-file scan outputs deterministically in file order."""
    positions: Dict[str, PositionRecord] = {}
    parent_children: Dict[str, Dict[str, str]] = {}
    stats = ScanStats()
    next_idx = 0

    for f_pos, f_pc, f_stats in results:
        stats.files_processed += f_stats.files_processed
        stats.games_seen += f_stats.games_seen
        stats.games_matched += f_stats.games_matched
        stats.games_skipped_variant += f_stats.games_skipped_variant
        stats.games_skipped_filter += f_stats.games_skipped_filter
        stats.games_skipped_errors += f_stats.games_skipped_errors
        stats.positions_seen += f_stats.positions_seen

        # Sort file records by local first_idx so merged first_idx preserves exact file+game order
        for rec in sorted(f_pos.values(), key=lambda r: r.first_idx):
            existing = positions.get(rec.fen)
            if existing is None:
                positions[rec.fen] = PositionRecord(
                    fen=rec.fen,
                    min_ply=rec.min_ply,
                    count=rec.count,
                    first_idx=next_idx,
                )
                next_idx += 1
            else:
                if rec.min_ply < existing.min_ply:
                    existing.min_ply = rec.min_ply
                existing.count += rec.count

        for p_fen, edge_map in f_pc.items():
            dst = parent_children.setdefault(p_fen, {})
            for uci, c_fen in edge_map.items():
                dst.setdefault(uci, c_fen)

    return positions, parent_children, stats


def scan_pgn_files(
    files: List[Path],
    args: argparse.Namespace,
) -> Tuple[Dict[str, PositionRecord], Dict[str, Dict[str, str]], ScanStats]:
    """
    Streams all PGN files (across worker processes when scanning multiple files),
    extracts filtered Atomic positions, deduplicates by canonical FEN, and maps
    `(parent_fen, uci) -> child_fen`.
    """
    cfg = ScanConfig.from_args(args)
    req_workers = getattr(args, "workers", 0)
    workers = req_workers if req_workers > 0 else min(os.cpu_count() or 1, len(files))

    if len(files) <= 1 or workers <= 1 or cfg.max_games > 0:
        shared_cache: Dict[Tuple[str, str], TransitionEntry] = {}
        total_games = 0
        file_results: List[Tuple[Dict[str, PositionRecord], Dict[str, Dict[str, str]], ScanStats]] = []
        for file_path in files:
            remaining_limit = 0
            if cfg.max_games > 0:
                remaining_limit = cfg.max_games - total_games
                if remaining_limit <= 0:
                    break
            logger.info(f"Scanning {file_path}...")
            f_pos, f_pc, f_stats = _scan_single_file(
                file_path,
                cfg,
                trans_cache=shared_cache,
                max_games_limit=remaining_limit,
            )
            total_games += f_stats.games_seen
            file_results.append((f_pos, f_pc, f_stats))

        if len(file_results) == 1:
            return file_results[0]
        return _merge_scan_results(file_results)

    logger.info(f"Scanning {len(files)} files across {workers} worker processes...")
    mp_ctx = (
        multiprocessing.get_context("fork")
        if "fork" in multiprocessing.get_all_start_methods()
        else None
    )
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as executor:
        results = list(executor.map(_scan_single_file_worker, [(fp, cfg) for fp in files]))
    return _merge_scan_results(results)


def select_and_order_positions(
    positions: Dict[str, PositionRecord],
    min_frequency: int,
    max_positions: int,
    order: str,
) -> List[PositionRecord]:
    """Applies `--min-frequency`, `--order`, and `--max-positions` to scanned positions."""
    recs = [rec for rec in positions.values() if rec.count >= min_frequency]
    if order == "depth":
        recs.sort(key=lambda r: (r.min_ply, -r.count, r.first_idx))
    elif order == "frequency":
        recs.sort(key=lambda r: (-r.count, r.min_ply, r.first_idx))
    else:  # "file"
        recs.sort(key=lambda r: r.first_idx)

    if max_positions > 0:
        recs = recs[:max_positions]
    return recs


def _move_already_analyzed(move_entry: Optional[dict], budget: int) -> Tuple[bool, str, int]:
    """
    Determines whether a move entry inside a visited parent response satisfies `budget`.
    Returns `(is_satisfied, status, completed_budget)`.
    """
    if not move_entry:
        return False, "UNKNOWN", 0
    st = move_entry.get("status") or "UNKNOWN"
    if st != "UNKNOWN":
        return True, st, max(budget, move_entry.get("searched_nodes") or 0)
    if move_entry.get("visits", 0) > 0:
        searched = move_entry.get("searched_nodes")
        if searched is not None and searched >= budget:
            return True, st, int(searched)
        if searched is None and budget <= DEFAULT_BUDGET:
            return True, st, DEFAULT_BUDGET
    return False, st, 0


def _node_already_analyzed(node_data: Optional[dict], budget: int) -> Tuple[bool, str, int]:
    """Determines whether a queried node satisfies `budget`."""
    if not node_data:
        return False, "UNKNOWN", 0
    st = node_data.get("status") or "UNKNOWN"
    if st != "UNKNOWN":
        return True, st, max(budget, node_data.get("nodes") or 0)
    if node_data.get("visits", 0) > 0:
        nodes = node_data.get("nodes")
        if nodes is not None and nodes >= budget:
            return True, st, int(nodes)
        if nodes is None and budget <= DEFAULT_BUDGET:
            return True, st, DEFAULT_BUDGET
    return False, st, 0


def _is_queue_full(resp: dict) -> bool:
    return resp.get("status") in ("queue-full", "queue-full-account") or (
        resp.get("status") == "http_error" and resp.get("code") == 429
    )


def _request_analysis_with_retry(
    client: AtomicDBClient,
    fen: str,
    budget: int,
) -> dict:
    """Calls `client.request_analysis()` retrying transient 429/503 responses (except queue-full)."""
    for attempt in range(3):
        resp = client.request_analysis(fen, budget=budget, only_if_missing=True)
        status = resp.get("status")
        if status in ("queue-full", "queue-full-account"):
            return resp
        if status == "http_error" and resp.get("code") in (429, 503) and attempt < 2:
            time.sleep(2)
            continue
        return resp
    return resp  # type: ignore[misc]


def _wait_for_queue_space(
    client: AtomicDBClient,
    poll_interval: int,
    stop_on_queue_full: bool,
) -> bool:
    """
    Handles `queue-full` / `queue-full-account`.
    Returns True if caller should retry after waiting, False if uploading should stop.
    """
    if stop_on_queue_full or not (client.username and client.password):
        return False

    logger.info(f"Account queue is full. Polling my-queue every {poll_interval}s for space...")
    while True:
        user_queue = client.my_queue()
        if user_queue is None:
            time.sleep(poll_interval)
            continue
        pending = sum(1 for item in user_queue if item.get("state") == "PENDING")
        # Wait until pending queue clearly drops below the capped window
        if len(user_queue) < 180 and pending <= 32:
            logger.info(f"Queue space available ({len(user_queue)} in my-queue, {pending} pending). Resuming...")
            return True
        logger.info(f"[Waiting] {len(user_queue)} in my-queue ({pending} pending)...")
        time.sleep(poll_interval)


def _handle_single_task_result(
    client: AtomicDBClient,
    cache: KnownDoneCache,
    fen: str,
    status: str,
    task_id: Optional[int],
    budget_nodes: Optional[int],
    completed_budget: Optional[int],
    budget: int,
    stats: UploadStats,
) -> None:
    """Processes the outcome for one child position after a POST."""
    if status == "queued":
        if budget_nodes and budget_nodes > budget and task_id:
            cancel_resp = client.cancel_task(task_id)
            stats.cancelled_budget += 1
            logger.warning(
                f"Cancelled Task #{task_id} for {fen}: server assigned {format_budget(budget_nodes)} "
                f"(> {format_budget(budget)}, cancel={cancel_resp.get('status')})."
            )
        else:
            stats.queued += 1
    elif status in ("already-queued", "moved-to-front", "already-requested", "expanded"):
        stats.already_queued += 1
    elif status in DONE_REASONS:
        stats.already_analyzed += 1
        done_status = "UNKNOWN" if status in ("already-analyzed", "ladder-spent") else status
        cache.mark_done(fen, done_status, completed_budget or budget)
    else:
        stats.errors += 1
        logger.warning(f"Unexpected status '{status}' for {fen}")


def upload_positions(
    client: AtomicDBClient,
    cache: KnownDoneCache,
    selected: List[PositionRecord],
    parent_children: Dict[str, Dict[str, str]],
    budget: int,
    dry_run: bool,
    poll_interval: int,
    stop_on_queue_full: bool,
) -> UploadStats:
    """
    Uploads `selected` positions cleanly via the hybrid strategy:
    - Parent groups with >= 2 uncached children use 1 GET `/api/query` + `/api/request-children` batches.
    - Single uncached children with uncached parent go directly to POST `/api/request` (1 request total).
    """
    stats = UploadStats()
    selected_map: Dict[str, PositionRecord] = {r.fen: r for r in selected}
    rank_of: Dict[str, int] = {r.fen: idx for idx, r in enumerate(selected)}

    # Build ordered work units: group each selected FEN under its best parent (if any)
    child_to_parent: Dict[str, Tuple[str, str]] = {}
    parent_groups: Dict[str, List[Tuple[str, str]]] = {}

    for p_fen, edge_map in parent_children.items():
        matching = [(uci, c_fen) for uci, c_fen in edge_map.items() if c_fen in selected_map]
        if matching:
            parent_groups[p_fen] = matching

    # Prefer grouping a child with whichever parent already owns the largest batch
    for p_fen, pairs in sorted(parent_groups.items(), key=lambda kv: (-len(kv[1]), min(rank_of[c] for _, c in kv[1]))):
        for uci, c_fen in pairs:
            if c_fen not in child_to_parent:
                child_to_parent[c_fen] = (p_fen, uci)

    grouped: Dict[str, List[Tuple[str, str]]] = {}
    orphans: List[str] = []
    for rec in selected:
        link = child_to_parent.get(rec.fen)
        if link is None:
            orphans.append(rec.fen)
        else:
            grouped.setdefault(link[0], []).append((link[1], rec.fen))

    # Interleave parent groups and orphans in target priority order
    work_items: List[Tuple[int, str, Optional[str], List[Tuple[str, str]]]] = []
    for p_fen, pairs in grouped.items():
        min_rank = min(rank_of[c_fen] for _, c_fen in pairs)
        work_items.append((min_rank, "group", p_fen, pairs))
    for c_fen in orphans:
        work_items.append((rank_of[c_fen], "orphan", None, [("", c_fen)]))
    work_items.sort(key=lambda item: item[0])

    handled_fens: Set[str] = set()
    total_target = len(selected)

    def _filter_uncached(pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
        rem: List[Tuple[str, str]] = []
        for uci, c_fen in pairs:
            if c_fen in handled_fens:
                continue
            if cache.is_done(c_fen, budget):
                handled_fens.add(c_fen)
                stats.cache_hits += 1
                continue
            rem.append((uci, c_fen))
        return rem

    def _submit_singles(pairs: List[Tuple[str, str]]) -> bool:
        """Submits each child individually via POST /api/request (or GET in dry-run). Returns False to abort."""
        for _uci, c_fen in pairs:
            if c_fen in handled_fens:
                continue
            if dry_run:
                stats.http_get_single += 1
                node_data = client.query(c_fen)
                ok_done, done_st, _ = _node_already_analyzed(node_data, budget)
                if ok_done:
                    stats.already_analyzed += 1
                else:
                    stats.dry_run_would_queue += 1
                handled_fens.add(c_fen)
                continue

            while True:
                stats.http_post_single += 1
                resp = _request_analysis_with_retry(client, c_fen, budget=budget)
                if _is_queue_full(resp):
                    if _wait_for_queue_space(client, poll_interval, stop_on_queue_full):
                        continue
                    logger.info("Stopping upload cleanly on queue-full.")
                    return False
                status = resp.get("status", "unknown")
                _handle_single_task_result(
                    client=client,
                    cache=cache,
                    fen=c_fen,
                    status=status,
                    task_id=resp.get("task"),
                    budget_nodes=resp.get("budget_nodes"),
                    completed_budget=resp.get("completed_budget"),
                    budget=budget,
                    stats=stats,
                )
                handled_fens.add(c_fen)
                break
        return True

    for item_idx, (_rank, kind, p_fen, raw_pairs) in enumerate(work_items, 1):
        remaining = _filter_uncached(raw_pairs)
        if not remaining:
            continue

        use_parent = (
            kind == "group"
            and p_fen is not None
            and (len(remaining) >= 2 or p_fen in client.cache)
        )

        if not use_parent:
            if not _submit_singles(remaining):
                return stats
        else:
            assert p_fen is not None
            if p_fen not in client.cache:
                stats.http_get_parent += 1
            parent_data = client.query(p_fen)

            if parent_data and parent_data.get("visits", 0) > 0:
                move_map = {m.get("uci"): m for m in (parent_data.get("moves") or []) if m.get("uci")}
                after_prune: List[Tuple[str, str]] = []
                for uci, c_fen in remaining:
                    ok_done, done_st, done_b = _move_already_analyzed(move_map.get(uci), budget)
                    if ok_done:
                        stats.parent_pruned += 1
                        handled_fens.add(c_fen)
                        if not dry_run:
                            cache.mark_done(c_fen, done_st, done_b)
                    else:
                        after_prune.append((uci, c_fen))
                remaining = after_prune

            if not remaining:
                continue

            if dry_run:
                if parent_data and parent_data.get("visits", 0) > 0:
                    stats.dry_run_would_queue += len(remaining)
                    for _, c_fen in remaining:
                        handled_fens.add(c_fen)
                else:
                    if not _submit_singles(remaining):
                        return stats
            elif not parent_data or parent_data.get("visits", 0) == 0:
                if not _submit_singles(remaining):
                    return stats
            elif len(remaining) == 1:
                if not _submit_singles(remaining):
                    return stats
            else:
                # Batch submit in chunks of REQUEST_CHILDREN_MAX_SELECT
                idx = 0
                while idx < len(remaining):
                    chunk = remaining[idx:idx + REQUEST_CHILDREN_MAX_SELECT]
                    if len(chunk) == 1:
                        if not _submit_singles(chunk):
                            return stats
                        idx += 1
                        continue

                    select_ucis = [uci for uci, _ in chunk]
                    chunk_by_uci = {uci: c_fen for uci, c_fen in chunk}
                    while True:
                        stats.http_post_batch += 1
                        resp = client.request_children(
                            p_fen,
                            select=select_ucis,
                            budget=budget,
                            only_if_missing=True,
                        )
                        if _is_queue_full(resp):
                            if _wait_for_queue_space(client, poll_interval, stop_on_queue_full):
                                continue
                            logger.info("Stopping upload cleanly on queue-full.")
                            return stats

                        top_status = resp.get("status", "unknown")
                        if top_status in ("refused", "http_error", "error"):
                            logger.debug(
                                f"request-children returned '{top_status}' ({resp.get('reason', '')}); "
                                f"falling back to /api/request for {len(chunk)} position(s)."
                            )
                            if not _submit_singles(chunk):
                                return stats
                            break

                        queued_map = {
                            q.get("move"): q
                            for q in (resp.get("queued") or [])
                            if isinstance(q, dict) and q.get("move")
                        }
                        skipped_map = {
                            s.get("move"): s
                            for s in (resp.get("skipped") or [])
                            if isinstance(s, dict) and s.get("move")
                        }

                        retry_after_full: List[Tuple[str, str]] = []
                        for uci, c_fen in chunk:
                            if uci in queued_map:
                                q = queued_map[uci]
                                _handle_single_task_result(
                                    client=client,
                                    cache=cache,
                                    fen=c_fen,
                                    status="queued",
                                    task_id=q.get("task"),
                                    budget_nodes=q.get("budget_nodes"),
                                    completed_budget=None,
                                    budget=budget,
                                    stats=stats,
                                )
                                handled_fens.add(c_fen)
                            elif uci in skipped_map:
                                s = skipped_map[uci]
                                st = s.get("reason", "skipped")
                                if st in ("queue-full", "queue-full-account"):
                                    retry_after_full.append((uci, c_fen))
                                else:
                                    _handle_single_task_result(
                                        client=client,
                                        cache=cache,
                                        fen=c_fen,
                                        status=st,
                                        task_id=s.get("task"),
                                        budget_nodes=s.get("budget_nodes"),
                                        completed_budget=s.get("completed_budget"),
                                        budget=budget,
                                        stats=stats,
                                    )
                                    handled_fens.add(c_fen)
                            else:
                                _handle_single_task_result(
                                    client=client,
                                    cache=cache,
                                    fen=c_fen,
                                    status=top_status,
                                    task_id=None,
                                    budget_nodes=None,
                                    completed_budget=None,
                                    budget=budget,
                                    stats=stats,
                                )
                                handled_fens.add(c_fen)

                        if retry_after_full:
                            if _wait_for_queue_space(client, poll_interval, stop_on_queue_full):
                                chunk = retry_after_full
                                select_ucis = [uci for uci, _ in chunk]
                                chunk_by_uci = {uci: c_fen for uci, c_fen in chunk}
                                continue
                            logger.info("Stopping upload cleanly on queue-full.")
                            return stats
                        break

                    idx += len(chunk)

        if item_idx % 50 == 0 or len(handled_fens) == total_target:
            logger.info(
                f"Progress: {len(handled_fens)}/{total_target} positions | "
                f"queued={stats.queued}, cached={stats.cache_hits}, "
                f"pruned={stats.parent_pruned}, analyzed={stats.already_analyzed}"
            )

    return stats


def parse_arguments(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload filtered Atomic chess positions from .pgn / .pgn.zst files to AtomicDB."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Input .pgn / .pgn.zst files and/or directories containing them",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not recurse into subdirectories when a directory is passed",
    )
    parser.add_argument(
        "--max-ply", "--max-depth",
        dest="max_ply",
        type=int,
        default=0,
        help="Max half-moves (plies) from root to import per game (0 = unlimited)",
    )
    parser.add_argument(
        "--min-ply",
        type=int,
        default=1,
        help="Min half-moves (plies) from root to import (default: 1, skips startpos)",
    )
    parser.add_argument(
        "--min-pieces",
        type=int,
        default=0,
        help="Min total pieces on board (including kings); stops replaying game once below (0 = disabled)",
    )
    parser.add_argument(
        "--min-non-pawn-pieces",
        type=int,
        default=0,
        help="Min non-pawn non-king pieces on board (0 = disabled)",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=1,
        help="Only upload positions appearing in at least N games (default: 1)",
    )
    parser.add_argument(
        "--min-elo",
        type=int,
        default=0,
        help="Only include games where both WhiteElo and BlackElo >= N (default: 0)",
    )
    parser.add_argument(
        "--player",
        type=str,
        default="",
        help="Only include games where White or Black matches substring (case-insensitive)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="",
        help="Only include games where both WhiteTitle and BlackTitle match (e.g. 'BOT', 'GM', or comma-separated 'GM,IM')",
    )
    parser.add_argument(
        "--result",
        choices=["any", "1-0", "0-1", "1/2-1/2", "decisive"],
        default="any",
        help="Filter games by Result header (default: any)",
    )
    parser.add_argument(
        "--min-game-plies",
        type=int,
        default=0,
        help="Skip games shorter than N total plies (default: 0)",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=0,
        help="Max number of games to scan across all files (0 = unlimited)",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=0,
        help="Max unique positions to queue/check after filtering & ordering (0 = unlimited)",
    )
    parser.add_argument(
        "--order",
        choices=["depth", "frequency", "file"],
        default="depth",
        help="Upload ordering: 'depth' (shallowest first, default), 'frequency' (most common first), or 'file'",
    )
    parser.add_argument(
        "--require-atomic-variant",
        action="store_true",
        help="Strictly require [Variant \"Atomic\"] PGN header (otherwise missing Variant header is also allowed)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel worker processes for scanning multiple files (0 = auto, 1 = single-process)",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=DEFAULT_BUDGET,
        help=f"Node budget for analysis tasks (default: {DEFAULT_BUDGET})",
    )
    parser.add_argument(
        "--server",
        default=DEFAULT_SERVER,
        help=f"AtomicDB server base URL (default: {DEFAULT_SERVER})",
    )
    parser.add_argument("--username", type=str, default="", help="AtomicDB username")
    parser.add_argument("--password", type=str, default="", help="AtomicDB password")
    parser.add_argument(
        "--cache-db",
        default=DEFAULT_CACHE_DB,
        help=f"SQLite cache file for already-done positions (default: {DEFAULT_CACHE_DB})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent SQLite cache",
    )
    parser.add_argument(
        "--poll-interval",
        type=int,
        default=DEFAULT_POLL_INTERVAL,
        help=f"Seconds between queue polls when waiting on queue-full (default: {DEFAULT_POLL_INTERVAL})",
    )
    parser.add_argument(
        "--stop-on-queue-full",
        action="store_true",
        help="Stop immediately on queue-full instead of waiting for space",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and check without submitting POST requests or modifying the cache",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_arguments(argv)
    username, password, auth_source = resolve_credentials(args.username, args.password)

    files = discover_pgn_files(args.inputs, recursive=not args.no_recursive)
    if not files:
        logger.error("No .pgn or .pgn.zst files found.")
        return 1

    workers = args.workers if args.workers > 0 else min(os.cpu_count() or 1, len(files))
    print("================================================================================")
    print("                     ATOMICDB PGN / .PGN.ZST UPLOADER                           ")
    print("================================================================================")
    print(f" Server     : {args.server}")
    print(f" Files      : {len(files)} (.pgn / .pgn.zst)")
    if len(files) > 1 or args.workers > 0:
        eff_workers = 1 if (len(files) <= 1 or args.max_games > 0) else workers
        print(f" Workers    : {eff_workers}")
    print(f" Plies      : {args.min_ply}..{args.max_ply if args.max_ply > 0 else '∞'}")
    if args.min_pieces > 0 or args.min_non_pawn_pieces > 0:
        print(f" Pieces     : total >= {args.min_pieces}, non-pawn >= {args.min_non_pawn_pieces}")
    title_suffix = f", title={args.title}" if args.title else ""
    print(f" Filters    : min_freq={args.min_frequency}, min_elo={args.min_elo}, result={args.result}, order={args.order}{title_suffix}")
    print(f" Budget     : {format_budget(args.budget)} nodes")
    print(f" Dry Run    : {args.dry_run}")
    if username:
        src_suffix = f" (via {auth_source})" if auth_source else ""
        print(f" Account    : {username}{src_suffix}")
    print("================================================================================\n")

    t0 = time.time()
    positions, parent_children, scan_stats = scan_pgn_files(files, args)
    selected = select_and_order_positions(
        positions=positions,
        min_frequency=args.min_frequency,
        max_positions=args.max_positions,
        order=args.order,
    )
    logger.info(
        f"Scan complete in {time.time() - t0:.1f}s: "
        f"{scan_stats.games_matched}/{scan_stats.games_seen} games matched "
        f"(skipped variant={scan_stats.games_skipped_variant}, "
        f"filter={scan_stats.games_skipped_filter}, "
        f"errors={scan_stats.games_skipped_errors}) | "
        f"{len(positions)} unique FENs -> {len(selected)} selected."
    )

    if not selected:
        return 0

    cache_path = None if args.no_cache else Path(args.cache_db)
    cache = KnownDoneCache(cache_path)
    client = AtomicDBClient(base_url=args.server, username=username, password=password)
    try:
        up_stats = upload_positions(
            client=client,
            cache=cache,
            selected=selected,
            parent_children=parent_children,
            budget=args.budget,
            dry_run=args.dry_run,
            poll_interval=args.poll_interval,
            stop_on_queue_full=args.stop_on_queue_full,
        )
    except KeyboardInterrupt:
        logger.info("Interrupted by user. Saving SQLite cache...")
        cache.commit()
        return 130
    finally:
        cache.close()
        client.close()

    print("\n================================================================================")
    print(" Upload summary:")
    if args.dry_run:
        print(f"   Would queue     : {up_stats.dry_run_would_queue}")
    else:
        print(f"   Queued          : {up_stats.queued}")
        print(f"   Already queued  : {up_stats.already_queued}")
    print(f"   Already analyzed: {up_stats.already_analyzed}")
    print(f"   Parent pruned   : {up_stats.parent_pruned}")
    print(f"   SQLite cached   : {up_stats.cache_hits}")
    if up_stats.cancelled_budget > 0:
        print(f"   Cancelled >bdgt : {up_stats.cancelled_budget}")
    if up_stats.errors > 0:
        print(f"   Errors          : {up_stats.errors}")
    print(
        f"   HTTP requests   : GET(parent={up_stats.http_get_parent}, single={up_stats.http_get_single}) | "
        f"POST(batch={up_stats.http_post_batch}, single={up_stats.http_post_single})"
    )
    print("================================================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
