# AtomicDB Minimax Queue Bot

An intelligent automation bot for the **[AtomicDB](https://belzedar.duckdns.org/atomicdb/)** project to solve atomic chess. Managed with the modern Python project manager **`uv`**.

---

## Overview & How It Works

The bot traverses the minimax / negamax game tree starting from a root position (by default, the standard atomic chess opening) and submits critical **leaf nodes live to the server queue** via the official AtomicDB API (`POST /atomicdb/api/request-children` with `select`, falling back to `POST /atomicdb/api/request` for the root position).

Because leaves are submitted immediately as they are discovered during tree traversal, server workers can start computing positions right away while the bot continues analyzing further branches.

### Key Features

1. **Automated Record Breaking (`target`, Default)**: Automatically queries the all-time highest evaluation from the official API (`GET /atomicdb/api/roots`) and sets `target = record + 1 cp`. It isolates the exact bottleneck leaf nodes of the critical principal variations holding down the score, logs achievement celebrations, and dynamically advances to the next record.
2. **Live Queue Submissions**: Discovered leaf nodes are submitted directly, minimizing worker idle time.
3. **Near-Tie Exploration (`margin`)**: The tree frequently features moves that share the top score or differ by only a few centipawns. The bot explores these near-optimal alternatives within a configurable margin.
4. **Game-Theoretic AND/OR Proof Search (`and_or`)**: When solving an advantage (e.g. White winning after `1. Nf3`), the attacker (OR node) plays the best moves while the defender (AND node) must have every legal response refuted. The bot systematically identifies and refutes defensive tries.
5. **Cycle & Transposition Handling**: Detects repetition loops in the database and breaks cycles cleanly (`cycle_exit`) by queuing unanalyzed alternative moves.
6. **50-Move Progress Recovery**: Detects non-progress shuffling stretches (default 100 plies without captures or pawn moves via `--max-no-progress`), avoids queuing dead 50-move draws, and steers the attacker toward real-progress paths (`progress_exit`) while deepening promising alternatives until the database prefers them.
7. **Draw & 0 cp Filtering**: By default, avoids queuing draws and 0 cp perpetual check traps (`--skip-zero-cp`), focusing computing power on decisive advantages.
8. **Reactive Daemon Mode (`--mode loop`)**: Rather than sleeping for fixed intervals, the daemon actively monitors submitted tasks. As soon as workers finish a task, the bot instantly re-traverses the updated tree.
9. **Dynamic Minimax Updates**: As workers submit evaluations, values backpropagate through the database. The bot recalculates paths dynamically on each cycle, adapting immediately to refuted lines or deepened variations.
10. **Local Re-Backprop & Saturation Breaker**: When the frontier saturates in target mode without finding open leaves (e.g. due to deferred server backpropagation), the bot first performs a local in-memory negamax re-backpropagation across all cached nodes (up to 5 rounds, advancing the pass target locally if needed) and re-traverses at base settings. If still saturated and `--defender-branching > 0`, it runs a single `AND-width (def=unlimited)` pass at base margin (capped by `--breaker-max-leaves`), immediately reverting to base settings afterward.

---

## Installation & Setup with `uv`

The project is fully managed using `pyproject.toml` and [`uv`](https://docs.astral.sh/uv/).

### 1. Install `uv` (if not already installed)

**Linux / macOS:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
*(Alternatively on Windows via winget: `winget install --id=astral-sh.uv -e`)*

> [!NOTE]
> On Windows, restart your terminal after installation so that `uv` is added to your `PATH`.

### 2. Clone Repository & Setup Environment

```bash
# Clone the repository
git clone https://github.com/Torom/atomicdb-queue-bot.git
cd atomicdb-queue-bot

# Automatically create virtual environment and install all dependencies
uv sync
```

---

## Usage

### 1. Dry Run (Simulation)
Test traversal and see which positions would be queued without sending any real API requests:
```bash
uv run atomic_minimax_queue.py --dry-run
```

Limit the number of discovered leaves for a quick test:
```bash
uv run atomic_minimax_queue.py --max-leaves 2 --dry-run
```

---

### 2. Search Strategies

- **`--strategy target` (Default, Proof-Frontier / Record Breaking)**:
  Directly aims to break or achieve a target score (by default auto-fetched as `highest_score + 1` from `/atomicdb/api/roots`).
  The attacker (automatically determined from the root advantage, e.g. White even after `1. Nf3`, or explicitly set via `--attacker`) explores top winning candidates (OR nodes), breaking exact score ties by smallest `entropy_bits` (lowest remaining proof work). The defender explores unrefuted defenses (AND nodes, up to `--defender-branching 2` by default) that hold the attacker below the target score, cutting off branches that already reach the target.
  If the tree saturates without finding open leaves, the bot first runs a local in-memory negamax re-backpropagation over cached nodes to bypass deferred server backpropagation lag, and if still needed (when `--defender-branching > 0`) executes a single **saturation breaker** pass (`AND-width`, `def=unlimited` at base margin, capped by `--breaker-max-leaves`), reverting to base settings afterward.
  Once the target score is achieved in daemon mode, it logs success and automatically advances to the next record!
  ```bash
  # Auto-fetch record from API (e.g. +1255 cp) and queue all leaves needed to reach +1256 cp:
  uv run atomic_minimax_queue.py

  # Or specify an explicit target score:
  uv run atomic_minimax_queue.py --target-score 1260
  ```

- **`--strategy margin` (Relative Margin Exploration)**:
  Explores all branches within a centipawn margin (`--margin-cp 10` by default) of the best move at each ply.
  ```bash
  uv run atomic_minimax_queue.py --strategy margin --margin-cp 10
  ```

- **`--strategy exact` (Strict Principal Variation)**:
  Only follows moves that exactly share the top minimax evaluation (`score == best_score`).
  ```bash
  uv run atomic_minimax_queue.py --strategy exact
  ```

- **`--strategy and_or` (Game Tree Solving)**:
  Treats the advantaged side at the root (or `--attacker w|b`) as the attacker (OR nodes, picking best moves within margin) and the opponent as the defender (AND nodes, queuing multiple unrefuted defensive options up to `--defender-branching`).
  ```bash
  uv run atomic_minimax_queue.py --strategy and_or --margin-cp 10 --defender-branching 3
  ```

- **`--strategy entropy` (Proof-Closing Search)**:
  Aims to close winning variations using the server's `entropy_bits` estimate while staying strictly on known/scored (MultiPV) moves (ignoring completely unexplored `score is None` / `floor` moves). On OR nodes (attacker), it chooses the unsolved move with the smallest `entropy_bits` (cheapest proof path); on AND nodes (defender), it prioritizes the hardest/bottleneck unsolved defenses first (largest `entropy_bits`, up to `--defender-branching`).
  ```bash
  uv run atomic_minimax_queue.py --strategy entropy
  ```

---

### 3. Reactive Daemon Mode (`--mode loop`)

Runs continuously in the background as a self-driving service:
- Tracks submitted task IDs using real-time polling.
- Displays live status updates (task ID, queue position, active worker, node budget).
- Triggers the next tree traversal **immediately** when an active task finishes.
```bash
uv run atomic_minimax_queue.py --mode loop
```

---

### 4. Authenticated Runs (OpenBench / AtomicDB Account)

When providing your OpenBench account credentials, queued tasks are assigned to your account, granting worker affinity, priority handling, and tracking via your user queue (`my-queue`).

Credentials are resolved in the following priority order:
1. CLI flags (`-U` / `--username`, `-P` / `--password`)
2. Environment variables (`ATOMICDB_USER`, `ATOMICDB_PASSWORD`)
3. A `.env` file in the current working directory or next to `atomic_minimax_queue.py` (ignored by Git via `.gitignore`)

Recommended setup using `.env` (compatible with the OpenBench worker) so your password never appears in shell history or `ps`:
```bash
cat <<'EOF' > .env
ATOMICDB_USER=YOUR_USERNAME
ATOMICDB_PASSWORD=YOUR_PASSWORD
EOF
chmod 600 .env
uv run atomic_minimax_queue.py --mode loop
```

Or via CLI flags:
```bash
uv run atomic_minimax_queue.py -U YOUR_USERNAME -P YOUR_PASSWORD --mode loop
```

---

### 5. Analyzing Specific Variations or Openings (`--moves` or `--fen`)

You can anchor the search at any line or defense variation:

- **Via Move Sequence (`--moves`)** *(Easiest)*:
  Accepts moves in standard UCI or SAN format:
  ```bash
  # Analyze Black's defenses after 1. Nf3:
  uv run atomic_minimax_queue.py --moves "g1f3"

  # Analyze a specific variation (e.g. 1. Nf3 f6 2. e4 c6):
  uv run atomic_minimax_queue.py --moves "1. Nf3 f6 2. e4 c6"
  ```

- **Via Custom FEN (`--fen`)**:
  Works whether White or Black is to move (scores are automatically evaluated from the mover's perspective):
  ```bash
  # Position after 1. Nf3 (Black to move):
  uv run atomic_minimax_queue.py --fen "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 0 1"
  ```

---

## Command-Line Options

| Parameter | Default | Description |
|---|---|---|
| `--fen` | Start position | Root FEN position for tree traversal |
| `--moves` | `None` | Initial move sequence in UCI or SAN (`"1. Nf3 f6"`) to set root position |
| `--strategy` | `target` | Traversal strategy (`target` [default, with OR `entropy_bits` tie-break], `margin`, `exact`, `and_or`, `entropy`) |
| `--attacker` | `auto` | Attacker side (`auto` = side with positive root score, or `w` at 0/unknown; `w` / `b` to override) |
| `--target-score` | `auto` | Target minimax score in cp (`auto` [default: fetches API record + 1 cp] or explicit integer) |
| `--margin-cp` | `0` | Centipawn tolerance for near-ties (`0` = strictly best move in `target` mode; `10` in `margin` mode) |
| `--defender-branching`| `auto` | Max defensive moves per AND node (`auto` [default]: all at first split, `2` afterwards; or fixed `0`=unlimited, `1`, `2`, ...) |
| `--max-depth` | `0` | Max search depth in plies (`0` = unlimited) |
| `--max-no-progress` | `100` | Max plies without capture or pawn move before pruning / progress recovery (`0` = disabled) |
| `--max-leaves` | `0` | Max leaves to queue per cycle (`0` = unlimited) |
| `--breaker-max-leaves` | `32` | Max leaves to queue per breaker pass in `target` mode (`0` = unlimited) |
| `--max-queries` | `0` | Max API queries per cycle (`0` = unlimited) |
| `--skip-zero-cp` | `Auto` | Skip 0 cp positions (draws / perpetuals; auto `True` when target > 0, `False` when target <= 0) |
| `--min-score` | `Auto` | Minimum score for attacker moves (`>= 1 cp` if winning, unrestricted if `<= 0 cp`) |
| `--budget` | `128000000` | Node budget for analysis tasks (default: 128M) |
| `--mode` | `loop` | Operating mode: `once` (single run) or `loop` (reactive daemon) |
| `--poll-interval` | `5` | Polling interval in seconds to check task progress in loop mode |
| `--max-wait` | `600` | Max wait time in seconds for active tasks before forcing a new cycle (`0` = unlimited) |
| `--idle-interval` | `5` | Idle wait time in seconds if no tasks are active |
| `--server` | `https://belzedar.duckdns.org/atomicdb` | AtomicDB base URL |
| `-U`, `--username` | `""` | OpenBench username (or `ATOMICDB_USER` via env / `.env`) |
| `-P`, `--password` | `""` | OpenBench password (or `ATOMICDB_PASSWORD` via env / `.env`) |
| `--dry-run` | `False` | Simulate traversal without sending queue requests |

---

## Tools

Additional helper utilities live in [`tools/`](tools/README.md):

- **[`tools/atomic_pgn_upload.py`](tools/atomic_pgn_upload.py)** — Fast streaming batch uploader for `.pgn` and `.pgn.zst` files (single files or directory trees) with depth, piece-count, Elo, title, frequency, SQLite caching, and `/api/request-children` batching. See [`tools/README.md`](tools/README.md).

---

## License

MIT License. See repository for details.
