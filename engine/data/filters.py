"""Game-level filters for the data pipeline."""

from typing import Dict, Tuple

DEFAULT_MIN_ELO = 2200
DEFAULT_MIN_BASE_SECONDS = 180


def keep_game(
    headers,
    min_elo: int = DEFAULT_MIN_ELO,
    min_base_seconds: int = DEFAULT_MIN_BASE_SECONDS,
    min_plies: int = None,
) -> Tuple[bool, str]:
    """
    Decide whether to keep a game for training.

    Args:
        headers: Mapping of PGN header names to values (e.g. from
            ``chess.pgn.read_game().headers``). Missing headers return ``None``.
        min_elo: Minimum rating (both White and Black) required to keep the
            game. Games where either side has a missing (``"?"``) or non-numeric
            rating are rejected.
        min_base_seconds: Minimum base time in seconds (time control part before
            ``"+"``) required to keep the game.
        min_plies: Optional minimum number of plies required to keep the
            game. Not applied here (headers do not carry ply counts); reserved
            for future use.

    Returns:
        Tuple of ``(keep: bool, reason: str)``. ``reason`` is ``"ok"`` when the
        game is kept, otherwise it is a stable short string describing why the
        game was rejected (used for rejection counting).
    """
    if "WhiteElo" not in headers or "BlackElo" not in headers:
        return False, "missing_elo"

    try:
        white_elo = float(headers["WhiteElo"])
        black_elo = float(headers["BlackElo"])
    except (ValueError, TypeError):
        return False, "non_numeric_elo"

    if not (white_elo >= min_elo and black_elo >= min_elo):
        return False, "low_elo"

    result = headers.get("Result", "")
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return False, "invalid_result"

    time_control = headers.get("TimeControl", "")
    if time_control is None or time_control == "":
        return False, "missing_timecontrol"

    base_seconds_str = str(time_control).split("+", 1)[0]
    if base_seconds_str == "":
        return False, "invalid_timecontrol"

    try:
        base_seconds = int(base_seconds_str)
    except ValueError:
        return False, "invalid_timecontrol"

    if base_seconds < min_base_seconds:
        return False, "low_timecontrol"

    termination = headers.get("Termination", "")
    if termination is None or termination != "Normal":
        return False, "termination"

    variant = headers.get("Variant", "Standard")
    if variant is None or str(variant) != "Standard":
        return False, "variant"

    return True, "ok"
