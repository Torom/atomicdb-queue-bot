# AtomicDB Tools

Helper scripts for importing and managing Atomic chess data alongside the main [`atomic_minimax_queue.py`](../atomic_minimax_queue.py) bot.

---

## `atomic_pgn_upload.py` — PGN / `.pgn.zst` Batch Uploader

Streams individual `.pgn` / `.pgn.zst` files or entire directory trees, filters games and positions, deduplicates transpositions, skips positions already solved or sufficiently analyzed, and queues remaining positions into AtomicDB.

### How It Works & Efficiency Features

1. **Tag-Filtered Streaming PGN Reader**: Uses fast string-based tag parsing (`_iter_pgn_records`), retains only the PGN headers needed for active filters, and discards movetext of rejected games before building move lists. Supports Python 3.14+ stdlib `compression.zstd`, `zstandard`, or `zstd -dc` streaming.
2. **Bounded Transition Cache & Lazy `AtomicBoard` Replay**: Caches `(parent_fen, san)` transitions (up to `200,000` entries per worker) together with canonical FENs, UCI moves, and piece counts, and defers `generate_legal_moves()` terminal checks to the final replayed ply. Corrupt games (illegal SANs or moves continuing after king explosions / checkmate, e.g. early 2015 Lichess Atomic data) are cleanly discarded.
3. **Parallel Directory Scanning (`--workers`)**: Automatically distributes multiple files across worker processes via `ProcessPoolExecutor` and merges position counts and parent edges deterministically in file order.
4. **Persistent SQLite Cache (`.atomicdb_pgn_cache.sqlite`)**: Records proven positions and positions analyzed at or above the requested node budget locally, skipping known positions with zero HTTP requests across runs.
5. **Hybrid API Submission**:
   - Parent groups with `>= 2` uncached candidate child positions do a single `GET /api/query` on the parent to prune already-analyzed moves, then queue remaining children in `/api/request-children` batches (up to 64 moves per call).
   - Single-child uncached groups go straight to `POST /api/request` with `only_if_missing=1` (1 request instead of 2).
   - Automatically waits and polls `my-queue` on `queue-full` / `queue-full-account` unless `--stop-on-queue-full` is passed.

---

### Usage Examples

All commands assume you run from the repository root (credentials are read from `.env`, environment variables `ATOMICDB_USER` / `ATOMICDB_PASSWORD`, or `--username` / `--password`):

```bash
# Dry-run on a single compressed Lichess monthly archive (no POST requests, no cache writes)
uv run python tools/atomic_pgn_upload.py lichess_atomic_pgns/lichess_db_atomic_rated_2026-10.pgn.zst \
  --min-elo 2200 --max-ply 16 --min-pieces 20 --min-frequency 2 --dry-run

# Upload BOT-vs-BOT opening/middlegame positions from a whole directory
uv run python tools/atomic_pgn_upload.py lichess_atomic_pgns/ \
  --title BOT --max-ply 20 --min-pieces 18 --min-frequency 3

# Focus on GM or IM games, high piece count, ordered by frequency
uv run python tools/atomic_pgn_upload.py lichess_atomic_pgns/ \
  --title GM,IM --max-ply 24 --min-non-pawn-pieces 8 --order frequency
```

---

### Command-Line Options

| Option | Default | Description |
|---|---|---|
| `inputs` | *(required)* | One or more `.pgn` / `.pgn.zst` files and/or directories containing them |
| `--no-recursive` | `False` | Do not recurse into subdirectories when a directory is passed |
| `--max-ply`, `--max-depth` | `0` | Max half-moves (plies) from root to import per game (`0` = unlimited) |
| `--min-ply` | `1` | Min half-moves (plies) from root to import (`1` skips root/startpos) |
| `--min-pieces` | `0` | Min total pieces on board (including kings); stops replaying once below (`0` = disabled) |
| `--min-non-pawn-pieces` | `0` | Min non-pawn non-king pieces on board (`0` = disabled) |
| `--min-frequency` | `1` | Only upload positions appearing in at least `N` games |
| `--min-elo` | `0` | Only include games where both `WhiteElo` and `BlackElo` `>= N` |
| `--player` | `""` | Only include games where `White` or `Black` matches substring (case-insensitive) |
| `--title` | `""` | Only include games where both `WhiteTitle` and `BlackTitle` match (e.g. `BOT`, `GM`, or comma-separated `GM,IM`) |
| `--result` | `any` | Filter by `Result` header (`any`, `1-0`, `0-1`, `1/2-1/2`, `decisive`) |
| `--min-game-plies` | `0` | Skip games shorter than `N` total plies (`0` = disabled) |
| `--max-games` | `0` | Max number of games to scan across all files (`0` = unlimited) |
| `--max-positions` | `0` | Max unique positions to queue/check after filtering & ordering (`0` = unlimited) |
| `--order` | `depth` | Upload ordering: `depth` (shallowest first), `frequency` (most common first), or `file` |
| `--require-atomic-variant` | `False` | Strictly require `[Variant "Atomic"]` PGN header (otherwise missing `Variant` header is also allowed) |
| `--workers` | `0` | Number of parallel worker processes for scanning multiple files (`0` = auto, `1` = single-process) |
| `--budget` | `128000000` | Node budget for analysis tasks (default: `128M`) |
| `--server` | `https://belzedar.duckdns.org/atomicdb` | AtomicDB server base URL |
| `--username` | `""` | AtomicDB username (or via `.env` / `ATOMICDB_USER`) |
| `--password` | `""` | AtomicDB password (or via `.env` / `ATOMICDB_PASSWORD`) |
| `--cache-db` | `.atomicdb_pgn_cache.sqlite` | SQLite cache file for already-done positions |
| `--no-cache` | `False` | Disable persistent SQLite cache |
| `--poll-interval` | `15` | Seconds between queue polls when waiting on `queue-full` |
| `--stop-on-queue-full` | `False` | Stop immediately on `queue-full` instead of waiting for queue space |
| `--dry-run` | `False` | Scan and query server without submitting `POST` requests or modifying the SQLite cache |
