# Square One Task 2 chess bot

`bot.py` exposes `get_move(fen: str) -> str` and returns a legal UCI move. The
implementation uses iterative-deepening negamax with alpha-beta pruning,
quiescence search, move ordering, a small transposition table, and a compact
material/positional evaluation. Search stops before the one-second per-move
limit and retains a legal fallback move throughout.

## Runtime

- Python 3.11; install the sole dependency with `pip install -r requirements.txt`.
- No network, subprocesses, external engines, opening books, tablebases, or
position lookup data are used.
- There are no trained weights or external training data.

The requested archive can be renamed to `Your_Name.zip`; place this directory's
three files at the archive's top level. The candidate-specific archive name is
left generic because no name was provided.
