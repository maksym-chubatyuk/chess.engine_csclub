"""CLI entry point: convert Lichess PGN dumps into training shards."""

import argparse
import io
import json
import multiprocessing
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import chess.pgn
import numpy as np
import zstandard
from tqdm import tqdm

from engine.data.filters import keep_game
from engine.data.extract import (
    pack_board,
    unpack_board,
    positions_from_game,
    game_id_from_site,
    Record,
)
from engine.encoding import encode_board


# Split boundaries from game_id % 100
SPLIT_TEST = 0
SPLIT_VAL = 1


def _split_for_game_id(game_id: int) -> str:
    r = game_id % 100
    if r == SPLIT_TEST:
        return "test"
    if r == SPLIT_VAL:
        return "val"
    return "train"


def _get_git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _parse_time_control_base_seconds(time_control: str) -> Optional[int]:
    if time_control is None or time_control == "":
        return None
    base_str = str(time_control).split("+", 1)[0]
    if base_str == "":
        return None
    try:
        return int(base_str)
    except ValueError:
        return None


def _filter_game_headers(headers) -> Tuple[bool, str]:
    """Compatibility wrapper exposing keep_game at the header-filtering stage."""
    return keep_game(headers)


class _FilteringVisitor:
    """Custom PGN visitor that filters games at header time.

    When headers indicate rejection, returns SKIP from end_headers so that
    read_game fast-path skips the movetext without parsing moves.
    """

    def __init__(self, keep_fn):
        self.keep_fn = keep_fn
        self.game_builder = chess.pgn.GameBuilder()
        self.headers = {}
        self.keep = False
        self.reason = None

    def begin_game(self):
        self.headers = {}
        self.keep = False
        self.reason = None
        return self.game_builder.begin_game()

    def begin_headers(self):
        return self.game_builder.begin_headers()

    def visit_header(self, tagname, tagvalue):
        self.headers[tagname] = tagvalue
        self.game_builder.visit_header(tagname, tagvalue)

    def end_headers(self):
        self.keep, self.reason = self.keep_fn(self.headers)
        if not self.keep:
            return chess.pgn.SKIP
        return self.game_builder.end_headers()

    def visit_move(self, board, move):
        if self.keep:
            self.game_builder.visit_move(board, move)

    def visit_board(self, board):
        if self.keep:
            self.game_builder.visit_board(board)

    def visit_comment(self, comment):
        if self.keep:
            self.game_builder.visit_comment(comment)

    def visit_nag(self, nag):
        if self.keep:
            self.game_builder.visit_nag(nag)

    def begin_parse_san(self, board, san):
        if self.keep:
            return self.game_builder.begin_parse_san(board, san)
        return chess.pgn.SKIP

    def parse_san(self, board, san):
        if self.keep:
            return self.game_builder.parse_san(board, san)
        return chess.pgn.NULL_MOVE

    def begin_variation(self):
        if self.keep:
            return self.game_builder.begin_variation()
        return chess.pgn.SKIP

    def end_variation(self):
        if self.keep:
            self.game_builder.end_variation()

    def visit_result(self, result):
        if self.keep:
            self.game_builder.visit_result(result)

    def end_game(self):
        if self.keep:
            self.game_builder.end_game()

    def result(self):
        import chess.pgn

        if self.keep:
            game = self.game_builder.result()
            return game, True, self.reason
        return None, False, self.reason


@dataclass
class WorkerStats:
    input_file: str
    games_seen: int
    games_kept: int
    rejected_by_reason: Dict[str, int]
    underpromotions_skipped: int
    parse_errors: int
    positions_per_split: Dict[str, int]
    eval_count: int


def _iter_games(handle):
    """Yield (game_or_none, keep, reason) tuples for each game in handle."""
    import chess.pgn

    while True:
        result = chess.pgn.read_game(handle, Visitor=lambda: _FilteringVisitor(_filter_game_headers))
        if result is None:
            break
        game, keep, reason = result
        yield game, keep, reason


def _extract_game_records(
    game, skip_plies: int, min_plies: int
) -> Tuple[List[Record], int]:
    """Extract records from a kept game, catching parse errors."""
    try:
        records, underpromotions = positions_from_game(
            game, skip_plies=skip_plies, min_plies=min_plies
        )
    except Exception:
        records = []
        underpromotions = 0
    return records, underpromotions


def _flush_shard(out_dir: str, basename: str, shard_index: int, split: str,
                 records: List[Record], resume: bool) -> int:
    """Write records to an npz shard file. Returns number of records written."""
    if not records:
        return 0

    filepath = os.path.join(out_dir, f"{basename}_{shard_index:04d}_{split}.npz")
    if resume and os.path.exists(filepath):
        # Skip rewriting existing shard in resume mode; discard buffer.
        return 0

    x = np.stack([r.x for r in records]).astype(np.int8)
    move_idx = np.array([r.move_idx for r in records], dtype=np.int16)
    result = np.array([r.result for r in records], dtype=np.int8)
    eval_cp = np.array([r.eval_cp for r in records], dtype=np.int16)
    game_id = np.array([r.game_id for r in records], dtype=np.int64)

    np.savez(filepath, x=x, move_idx=move_idx, result=result, eval_cp=eval_cp, game_id=game_id)
    return len(records)


def process_file(
    input_path: str,
    out_dir: str,
    min_elo: int,
    min_base_seconds: int,
    skip_plies: int,
    min_plies: Optional[int] = 20,
    shard_size: int = 1000000,
    max_games: int = 0,
    resume: bool = False,
) -> WorkerStats:
    """Process one input PGN (.pgn or .pgn.zst) and write shards."""
    import chess.pgn

    basename = os.path.splitext(os.path.basename(input_path))[0]
    if basename.endswith(".pgn"):
        basename = basename[:-4]

    stats = WorkerStats(
        input_file=input_path,
        games_seen=0,
        games_kept=0,
        rejected_by_reason={},
        underpromotions_skipped=0,
        parse_errors=0,
        positions_per_split={"train": 0, "val": 0, "test": 0},
        eval_count=0,
    )

    # Open input: zstd stream if needed, plain text otherwise
    if input_path.endswith(".zst"):
        dctx = zstandard.ZstdDecompressor()
        raw_reader = dctx.stream_reader(open(input_path, "rb"))
        handle = io.TextIOWrapper(raw_reader, encoding="utf-8")
    else:
        handle = open(input_path, "r", encoding="utf-8")

    # Three in-memory buffers per split
    buffers: Dict[str, List[Record]] = {"train": [], "val": [], "test": []}
    shard_index: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    keep_count = 0
    games_seen = 0

    pbar = tqdm(
        desc=os.path.basename(input_path),
        unit="games",
        leave=True,
        dynamic_ncols=True,
    )

    try:
        for game, keep, reason in _iter_games(handle):
            games_seen += 1
            stats.games_seen += 1

            if not keep:
                stats.rejected_by_reason[reason] = stats.rejected_by_reason.get(reason, 0) + 1
                pbar.set_postfix({"games_seen": games_seen, "kept": keep_count, "rej": reason})
                continue

            # Fully parsed kept game
            keep_count += 1

            # Parse errors detected on the parsed game
            if game.errors:
                stats.parse_errors += 1
                pbar.set_postfix({"games_seen": games_seen, "kept": keep_count, "rej": "parse_error"})
                continue

            # Extract positions
            records, underpromotions = _extract_game_records(game, skip_plies, min_plies)
            stats.underpromotions_skipped += underpromotions

            if not records:
                pbar.set_postfix({"games_seen": games_seen, "kept": keep_count})
                continue

            stats.games_kept += 1

            # Determine split from game_id
            site = game.headers.get("Site", "")
            gid = game_id_from_site(site) if site else -1
            split = _split_for_game_id(gid)

            # Count eval presence
            for rec in records:
                if rec.eval_cp != -32768:
                    stats.eval_count += 1

            buffers[split].extend(records)

            # Flush buffers that reach shard_size
            for split_name in ("train", "val", "test"):
                while len(buffers[split_name]) >= shard_size:
                    chunk = buffers[split_name][:shard_size]
                    buffers[split_name] = buffers[split_name][shard_size:]
                    written = _flush_shard(
                        out_dir, basename, shard_index[split_name], split_name,
                        chunk, resume,
                    )
                    stats.positions_per_split[split_name] += written
                    shard_index[split_name] += 1

            pbar.set_postfix({"games_seen": games_seen, "kept": keep_count})

            if max_games > 0 and keep_count >= max_games:
                break

    finally:
        pbar.close()
        handle.close()

    # Flush remaining buffers
    for split_name in ("train", "val", "test"):
        if buffers[split_name]:
            written = _flush_shard(
                out_dir, basename, shard_index[split_name], split_name,
                buffers[split_name], resume,
            )
            stats.positions_per_split[split_name] += written
            shard_index[split_name] += 1

    return stats


def _worker_wrapper(args_tuple):
    input_path, out_dir, min_elo, min_base_seconds, skip_plies, min_plies, \
        shard_size, max_games, resume = args_tuple
    return process_file(
        input_path=input_path,
        out_dir=out_dir,
        min_elo=min_elo,
        min_base_seconds=min_base_seconds,
        skip_plies=skip_plies,
        min_plies=min_plies,
        shard_size=shard_size,
        max_games=max_games,
        resume=resume,
    )


def _aggregate_stats(stats_list: List[WorkerStats]) -> dict:
    total_games_seen = sum(s.games_seen for s in stats_list)
    total_games_kept = sum(s.games_kept for s in stats_list)
    total_underpromo = sum(s.underpromotions_skipped for s in stats_list)
    total_parse_errors = sum(s.parse_errors for s in stats_list)
    total_eval_count = sum(s.eval_count for s in stats_list)

    rejected: Dict[str, int] = {}
    for s in stats_list:
        for reason, count in s.rejected_by_reason.items():
            rejected[reason] = rejected.get(reason, 0) + count

    pos_per_split = {"train": 0, "val": 0, "test": 0}
    for s in stats_list:
        for split_name in pos_per_split:
            pos_per_split[split_name] += s.positions_per_split.get(split_name, 0)

    total_positions = sum(pos_per_split.values())
    eval_fraction = (total_eval_count / total_positions) if total_positions > 0 else 0.0

    return {
        "games_seen": total_games_seen,
        "games_kept": total_games_kept,
        "rejected_by_reason": rejected,
        "underpromotions_skipped": total_underpromo,
        "parse_errors": total_parse_errors,
        "positions_per_split": pos_per_split,
        "eval_fraction": eval_fraction,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert Lichess PGN dumps into training shards.",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input .pgn or .pgn.zst file(s)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output shards directory",
    )
    parser.add_argument("--min-elo", type=int, default=2200)
    parser.add_argument("--min-base-seconds", type=int, default=180)
    parser.add_argument("--skip-plies", type=int, default=10)
    parser.add_argument("--shard-size", type=int, default=1000000)
    parser.add_argument("--max-games", type=int, default=0,
                        help="Stop after N KEPT games (0 = unlimited)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true",
                        help="Skip rewriting existing shard files")

    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)

    input_files = args.input
    num_workers = args.workers if len(input_files) > 1 else 1

    start_time = time.time()

    if num_workers > 1:
        tasks = []
        for input_path in input_files:
            tasks.append((
                input_path, args.out, args.min_elo, args.min_base_seconds,
                args.skip_plies, None, args.shard_size, args.max_games, args.resume,
            ))
        with multiprocessing.Pool(processes=num_workers) as pool:
            stats_results = pool.map(_worker_wrapper, tasks)
    else:
        stats_results = []
        for input_path in input_files:
            s = process_file(
                input_path=input_path,
                out_dir=args.out,
                min_elo=args.min_elo,
                min_base_seconds=args.min_base_seconds,
                skip_plies=args.skip_plies,
                min_plies=None,
                shard_size=args.shard_size,
                max_games=args.max_games,
                resume=args.resume,
            )
            stats_results.append(s)

    stats = _aggregate_stats(stats_results)

    elapsed = time.time() - start_time
    games_sec = stats["games_seen"] / elapsed if elapsed > 0 else 0.0

    git_commit = _get_git_commit()
    created_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    manifest = {
        "input_files": sorted(os.path.abspath(p) for p in input_files),
        "filter_params": {
            "min_elo": args.min_elo,
            "min_base_seconds": args.min_base_seconds,
            "skip_plies": args.skip_plies,
            "shard_size": args.shard_size,
            "max_games": args.max_games,
        },
        "counts": {
            "games_seen": stats["games_seen"],
            "games_kept": stats["games_kept"],
            "rejected_by_reason": stats["rejected_by_reason"],
            "underpromotions_skipped": stats["underpromotions_skipped"],
            "parse_errors": stats["parse_errors"],
        },
        "positions_per_split": stats["positions_per_split"],
        "eval_fraction": stats["eval_fraction"],
        "git_commit": git_commit,
        "creation_time": created_at,
        "elapsed_seconds": elapsed,
        "games_per_sec": games_sec,
    }

    manifest_path = os.path.join(args.out, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone in {elapsed:.1f}s ({games_sec:.1f} games/sec)")
    print(f"Games seen: {stats['games_seen']}, kept: {stats['games_kept']}")
    print(f"Positions: {stats['positions_per_split']}")
    print(f"Manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())