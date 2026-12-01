"""Extract records from PGN games: pack/unpack board and position extraction."""

import chess
import zlib
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import numpy as np
from engine.encoding import encode_board, move_to_index


NUM_PLANES = 18
POLICY_SIZE = 4096


@dataclass(frozen=True)
class Record:
    """One training record from a PGN game."""
    x: np.ndarray  # shape (18, 8, 8), dtype int8
    move_idx: int  # int16
    result: int  # int8 from side-to-move perspective
    eval_cp: int  # int16 clamped [-3000, 3000], or -32768 sentinel
    game_id: int  # int64 stable hash of Site header


def pack_board(board: chess.Board) -> np.ndarray:
    """
    Encode a board to int8 array (18,8,8) from side-to-move perspective.

    Plane 0-16: 0/1 from encode_board, stored as int8.
    Plane 17: halfmove clock capped at 100, stored as int8 in 0..100.
    Other planes remain 0/1 int8 from encode_board.

    The loader must divide plane 17 by 100 to recover the float value used
    by encode_board: min(halfmove_clock, 100) / 100.0
    """
    enc = encode_board(board)  # float32 (18,8,8)
    planes = enc.astype(np.int8)  # 0/1 from truncation
    # Override plane 17 with halfmove clock
    hmc = min(board.halfmove_clock, 100)
    planes[17, :, :] = np.int8(hmc)
    return planes


def unpack_board(x: np.ndarray) -> np.ndarray:
    """
    Convert a packed int8 board back to float32 encode_board representation.

    Plane 17 is divided by 100; other planes are 0/1 int8 cast to float32.

    The loader should divide plane 17 by 100 to recover the halfmove clock
    normalized value.
    """
    enc = x.astype(np.float32)
    # Plane 17: divide by 100
    enc[17, :, :] = enc[17, :, :] / 100.0
    return enc


def game_id_from_site(site: str) -> int:
    """
    Compute a stable int64 game ID from the ``Site`` header.

    Uses CRC-32 so the value is deterministic across processes (unlike
    Python's ``hash()``). The result is always non-negative.
    """
    return zlib.crc32(site.encode("utf-8")) & 0xFFFFFFFF


def _result_from_side(result_header: str, side_to_move: chess.Color) -> int:
    """
    Convert game result from the side-to-move's perspective.

    +1 win, 0 draw, -1 loss from the POV of the side to move.
    """
    if result_header == "1-0":
        return +1 if side_to_move == chess.WHITE else -1
    if result_header == "0-1":
        return +1 if side_to_move == chess.BLACK else -1
    # "1/2-1/2"
    return 0


def _eval_cp_from_node(node: chess.pgn.GameNode, result_header: str) -> int:
    """
    Get eval_cp from a PGN node, from the side-to-move's perspective.

    Lichess puts the ``[%eval]`` comment on the move that was just played,
    describing the position AFTER it.  ``node.eval()`` returns the ``PovScore``
    from the position represented by *that node* (i.e. the position after the
    move was played, from the side-to-move perspective of that position).

    Returns int16 clamped to [-3000, 3000].  Mate scores map to +/-3000.
    If the position has no eval, returns -32768 sentinel.
    """
    ev = node.eval()
    if ev is None:
        return -32768

    # Determine if the eval is a mate
    mate_score = ev.relative.mate()
    if mate_score is not None:
        # mate() returns positive if side-to-move is mated (loses),
        # negative if opponent is mated (we win)
        if mate_score > 0:
            return 3000
        else:
            return -3000

    # Centipawn score from the side-to-move perspective
    score = ev.relative.score()
    if score is None:
        return -32768

    val = int(score)
    return max(-3000, min(3000, val))


def _is_underpromotion(move: chess.Move) -> bool:
    """Check if a move is an underpromotion (promotion to non-QUEEN)."""
    return move.promotion is not None and move.promotion != chess.QUEEN


def positions_from_game(
    game: chess.pgn.Game,
    skip_plies: int = 10,
    min_plies: int = 20,
) -> Tuple[List[Record], int]:
    """
    Extract (position, move, outcome) records from a PGN game.

    Args:
        game: A parsed ``chess.pgn.Game`` object.
        skip_plies: Only emit records for ply indices >= this value.
        min_plies: If the game has fewer than this many plies, return
            ``([], 0)`` (no records, zero underpromotions counted).

    Returns:
        Tuple of ``(records, underpromotion_count)``.  ``records`` is a list
        of :class:`Record` objects.  The underpromotion count tells how many
        underpromotion moves were skipped.
    """
    # Not enough plies
    mainline_moves = list(game.mainline_moves())
    if min_plies is not None and len(mainline_moves) < min_plies:
        return [], 0

    # Also check for parse errors
    if game.errors:
        return [], 0

    # Pre-compute game result from headers
    result_header = game.headers.get("Result", "")
    site = game.headers.get("Site", "")
    gid = game_id_from_site(site) if site else -1

    # Walk the mainline
    records: List[Record] = []
    underpromotion_count = 0

    # Start from the initial node
    node = game  # start node (move=None)
    ply_index = 0

    # We iterate through mainline nodes.  Each node represents the position
    # BEFORE the next move is played.  We emit a record at ply_index >= skip_plies
    # BEFORE pushing the next move.

    while node is not None:
        board = node.board()
        side_to_move = board.turn

        # Get the move that will be played FROM this position
        next_node = node.next()
        if next_node is None:
            # End of mainline, no more moves
            break

        move = next_node.move  # the move played from this position

        # Check for underpromotion BEFORE emitting
        if _is_underpromotion(move):
            underpromotion_count += 1
            # Still advance ply index, but don't emit a record
            ply_index += 1
            node = next_node
            continue

        # Check ply index threshold
        if ply_index >= skip_plies:
            # Emit record BEFORE pushing the move
            # eval_cp from the current node (position before the move)
            eval_cp = _eval_cp_from_node(node, result_header)

            # Result from side-to-move perspective
            result = _result_from_side(result_header, side_to_move)

            # Board encoding
            x = pack_board(board)

            # Move index (from encoding.py, handles perspective)
            move_idx = move_to_index(move, board)

            # Game ID
            # game_id is already computed as gid above

            rec = Record(
                x=x,
                move_idx=move_idx,
                result=result,
                eval_cp=eval_cp,
                game_id=gid,
            )
            records.append(rec)

        # Advance
        ply_index += 1
        node = next_node

    # If there were parse errors but we somehow got here, filter them
    # (This should not happen because we checked game.errors above.)

    return records, underpromotion_count