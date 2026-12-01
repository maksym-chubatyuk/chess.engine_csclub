"""CLI: inspect training shards and print per-split statistics."""

import argparse
import json
import sys
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


def _find_shard_files(shard_dir: str) -> Dict[str, List[str]]:
    """Find all .npz shard files, grouped by split."""
    import os

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    for fname in os.listdir(shard_dir):
        if not fname.endswith(".npz"):
            continue
        # Filename format: {basename}_{index}_{split}.npz
        parts = fname[:-4].split("_")
        if len(parts) >= 2:
            split = parts[-1]
            if split in splits:
                splits[split].append(os.path.join(shard_dir, fname))
    return splits


def _load_shard(filepath: str) -> dict:
    """Load a single .npz shard into memory."""
    data = np.load(filepath)
    return {
        "x": data["x"],
        "move_idx": data["move_idx"],
        "result": data["result"],
        "eval_cp": data["eval_cp"],
        "game_id": data["game_id"],
    }


def _analyze_split(records: List[dict]) -> dict:
    """Analyze records for a single split."""
    if not records:
        return {
            "positions": 0,
            "games": 0,
            "eval_fraction": 0.0,
            "result_balance": {},
            "mean_move_idx": 0.0,
            "top10_move_idx": [],
        }

    total = len(records)
    all_game_ids = [int(r["game_id"][i]) for r in records for i in range(len(r["game_id"]))]
    unique_games = len(set(all_game_ids))

    eval_flags = np.concatenate([r["eval_cp"] for r in records])
    eval_fraction = float((eval_flags != -32768).mean())

    result_vals = np.concatenate([r["result"] for r in records])
    result_balance = {
        "+1": float((result_vals == 1).mean()),
        "0": float((result_vals == 0).mean()),
        "-1": float((result_vals == -1).mean()),
    }

    move_idx_vals = np.concatenate([r["move_idx"] for r in records])
    mean_move_idx = float(move_idx_vals.mean())

    # Top 10 most common move indices
    counter = Counter(int(v) for v in move_idx_vals)
    top10 = counter.most_common(10)
    top10_move_idx = [(idx, count) for idx, count in top10]

    return {
        "positions": total,
        "games": unique_games,
        "eval_fraction": eval_fraction,
        "result_balance": result_balance,
        "mean_move_idx": mean_move_idx,
        "top10_move_idx": top10_move_idx,
    }


def _check_split_integrity(shard_files: Dict[str, List[str]]) -> bool:
    """Verify no game_id appears in more than one split. Returns True if OK."""
    game_ids_by_split: Dict[str, Set[int]] = {}
    for split, files in shard_files.items():
        game_ids_by_split[split] = set()
        for f in files:
            data = np.load(f)
            game_ids_by_split[split].update(int(g) for g in data["game_id"])

    # Check for overlaps
    splits = list(game_ids_by_split.keys())
    overlaps = []
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1 = game_ids_by_split[splits[i]]
            s2 = game_ids_by_split[splits[j]]
            common = s1 & s2
            if common:
                overlaps.append((splits[i], splits[j], len(common)))

    if overlaps:
        print("ERROR: Split integrity violation! Game IDs appear in multiple splits:")
        for s1, s2, count in overlaps:
            print(f"  {count} game IDs appear in both {s1} and {s2}")
        return False

    print("Split integrity: OK (no game_id appears in more than one split)")
    return True


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect training shards and print per-split statistics.",
    )
    parser.add_argument("shard_dir", help="Directory containing .npz shard files")
    args = parser.parse_args(argv)

    shard_files = _find_shard_files(args.shard_dir)

    if not any(shard_files.values()):
        print(f"No .npz shard files found in {args.shard_dir}")
        return 1

    # Check integrity first
    if not _check_split_integrity(shard_files):
        return 1

    for split in ("train", "val", "test"):
        files = shard_files.get(split, [])
        if not files:
            print(f"\n[{split}] No shard files")
            continue

        print(f"\n[{split}] {len(files)} shard files")

        # Load all records for this split
        all_records = [_load_shard(f) for f in sorted(files)]
        stats = _analyze_split(all_records)

        print(f"  positions:      {stats['positions']}")
        print(f"  games:          {stats['games']}")
        print(f"  eval fraction:  {stats['eval_fraction']:.4f}")
        print(f"  result balance: +1={stats['result_balance']['+1']:.3f}, "
              f"0={stats['result_balance']['0']:.3f}, "
              f"-1={stats['result_balance']['-1']:.3f}")
        print(f"  mean move idx:  {stats['mean_move_idx']:.1f}")
        print(f"  top 10 move indices:")
        for idx, count in stats["top10_move_idx"]:
            print(f"    {idx:5d}  x{count}")

    return 0


if __name__ == "__main__":
    sys.exit(main())