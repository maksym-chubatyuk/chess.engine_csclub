# Dataset Card: Chess Training Shards

## Source and License

- **Source:** Lichess monthly PGN database dumps (`lichess_db_standard_rated_*.pgn.zst`)
- **License:** CC0 (public domain). The Lichess open database is released under CC0.
- **Citation:** Lichess open database, https://database.lichess.org/

## Filters

Games are filtered to keep only those meeting ALL of:

| Filter | Condition | Rejection Reason |
|--------|-----------|------------------|
| Elo | Both WhiteElo and BlackElo present, numeric, >= 2200 | `missing_elo`, `non_numeric_elo`, `low_elo` |
| Result | In {"1-0", "0-1", "1/2-1/2"} | `invalid_result` |
| Time Control | Base seconds (before "+") >= 180 | `missing_timecontrol`, `invalid_timecontrol`, `low_timecontrol` |
| Termination | == "Normal" (rejects abandoned/time-forfeit) | `termination` |
| Variant | "Standard" or absent | `variant` |

## Record Schema

Each record in a shard `.npz` file contains:

| Array | Dtype | Shape | Description |
|-------|-------|-------|-------------|
| `x` | int8 | (N, 18, 8, 8) | Board encoding from side-to-move perspective. Planes 0-16: binary 0/1. Plane 17: halfmove clock (0-100, divide by 100 for float). |
| `move_idx` | int16 | (N,) | Policy index (from_square*64 + to_square) in [0, 4096). Underpromotions excluded. |
| `result` | int8 | (N,) | Game result from side-to-move perspective: +1 win, 0 draw, -1 loss. |
| `eval_cp` | int16 | (N,) | Eval in centipawns from side-to-move perspective, clamped [-3000, 3000]. Mate -> +/-3000. -32768 = no eval. |
| `game_id` | int64 | (N,) | Stable CRC-32 hash of the game's "Site" header. |

### Eval Convention

Lichess PGN comments (`[%eval X]`) describe the position **after** the move was played.
The pipeline uses `python-chess`'s `node.eval()` on the node representing the position
**before** the move, which corresponds to the eval from the previous node's comment.
For the start position (no previous move), eval is `-32768` (sentinel).

### Shard Files

Files are named `{basename}_{shardindex:04d}_{split}.npz` and written with `np.savez`
(uncompressed) so they can be memory-mapped with `np.load(..., mmap_mode='r')`.

## Split Rule

Split by `game_id % 100`:
- `0` -> test
- `1` -> val
- else -> train

This ensures no game appears in more than one split.

## Known Limitations

- **Rating filter bias:** The >= 2200 Elo threshold biases toward stronger players
  (blitz/rapid), reducing diversity and underrepresenting amateur play.
- **Result labels are noisy:** The game result is assigned to every position in the
  game, even if the position itself is drawn or losing. This is a known limitation of
  using game outcome as a position-level label.
- **Underpromotions dropped:** Moves where the played move is an underpromotion
  (promotion to knight, bishop, or rook) are skipped because the encoding only supports
  queen promotions. These are counted in the manifest.
- **Eval coverage:** Only positions with a Lichess `[%eval]` comment have eval data.
  Games without evals store `-32768` sentinel.