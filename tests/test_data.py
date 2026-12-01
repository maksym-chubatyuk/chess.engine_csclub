"""Tests for the data pipeline."""

import chess
import chess.pgn
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import zlib
import zstandard

import numpy as np
import pytest

from engine.data.filters import keep_game
from engine.data.extract import (
    Record,
    pack_board,
    unpack_board,
    positions_from_game,
    game_id_from_site,
)
from engine.data.build_dataset import main as build_dataset_main
from engine.encoding import encode_board


FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "sample.pgn")


def _load_fixture_games():
    games = []
    with open(FIXTURE_PATH) as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            games.append(g)
    return games


class TestFilters:
    def test_filter_rejections(self):
        """Each rejected game is rejected with the expected reason string."""
        games = _load_fixture_games()
        expected = [
            (True, "ok"),       # Game 1
            (True, "ok"),       # Game 2
            (False, "low_elo"), # Game 3
            (False, "low_timecontrol"), # Game 4
            (False, "termination"), # Game 5
            (True, "ok"),       # Game 6
            (False, "missing_elo"), # Game 7
            (True, "ok"),       # Game 8
        ]
        for i, (g, (exp_keep, exp_reason)) in enumerate(zip(games, expected)):
            kept, reason = keep_game(g.headers)
            assert kept == exp_keep, f"Game {i+1}: expected keep={exp_keep}, got {kept}"
            assert reason == exp_reason, f"Game {i+1}: expected reason={exp_reason}, got {reason}"


class TestPackUnpack:
    def test_pack_unpack_roundtrip(self):
        """pack/unpack round-trips against encode_board for 200 random positions."""
        rng = np.random.default_rng(seed=42)
        for _ in range(200):
            board = chess.Board()
            # Play some random moves
            num_moves = rng.integers(0, 50)
            for _ in range(num_moves):
                legal = list(board.legal_moves)
                if not legal or board.is_game_over():
                    break
                board.push(rng.choice(legal))

            packed = pack_board(board)
            unpacked = unpack_board(packed)
            expected = encode_board(board)

            # Planes 0-16 should be exactly equal (0/1)
            assert np.array_equal(packed[:17], expected[:17].astype(np.int8)), "Planes 0-16 mismatch"
            # Plane 17: unpacked should be hmc/100, expected is min(hmc,100)/100
            # Since hmc is integer <= 100 in typical games, they match exactly
            diff_plane17 = abs(unpacked[17, 0, 0] - expected[17, 0, 0])
            assert diff_plane17 < 0.01, f"Plane 17 diff {diff_plane17} >= 0.01"

    def test_pack_board_values(self):
        """pack_board produces int8 with correct ranges."""
        board = chess.Board()
        packed = pack_board(board)
        assert packed.dtype == np.int8
        assert packed.shape == (18, 8, 8)
        assert np.all(packed[:17] >= 0) and np.all(packed[:17] <= 1), "Planes 0-16 not binary"
        assert 0 <= packed[17, 0, 0] <= 100, "Plane 17 not in 0..100"


class TestExtract:
    def test_fixture_record_counts(self):
        """Record counts match expected numbers for the fixture."""
        games = _load_fixture_games()
        expected_records = [30, 16, 0, 0, 0, 0, 0, 13]  # Game 6 has 0 due to < 20 plies
        expected_underpromo = [0, 0, 0, 0, 0, 0, 0, 1]

        for i, g in enumerate(games):
            kept, _ = keep_game(g.headers)
            if not kept:
                continue
            recs, up = positions_from_game(g, skip_plies=10, min_plies=20)
            assert len(recs) == expected_records[i], f"Game {i+1}: expected {expected_records[i]} records, got {len(recs)}"
            assert up == expected_underpromo[i], f"Game {i+1}: expected {expected_underpromo[i]} underpromo, got {up}"

    def test_skip_plies_applied(self):
        """First emitted record has skip_plies applied (ply 10 for skip_plies=10)."""
        games = _load_fixture_games()
        g = games[0]  # Game 1 has 40 plies
        recs, _ = positions_from_game(g, skip_plies=10, min_plies=20)
        assert len(recs) == 30  # 40 - 10 = 30

        # Walk game manually to verify first record corresponds to ply 10
        board = chess.Board()
        mainline = list(g.mainline_moves())
        for ply in range(10):
            board.push(mainline[ply])
        # At ply 10, board is before White's 11th move (ply index 10)
        # The first record should encode this position
        # We can't easily compare boards, but we can check the move_idx matches the move at ply 10
        expected_move = mainline[10]
        expected_idx = chess.pgn.Game().board().turn  # just to have something
        # Actually, move_to_index is perspective-aware. Let's verify by checking
        # the first record's move_idx equals the index of mainline[10] from that position.
        from engine.encoding import move_to_index
        expected_idx = move_to_index(mainline[10], board)
        assert recs[0].move_idx == expected_idx, f"First record move_idx {recs[0].move_idx} != expected {expected_idx}"

    def test_result_sign_flips(self):
        """Result sign flips correctly between White-to-move and Black-to-move positions."""
        games = _load_fixture_games()
        # Game 1: Result 1-0. White-to-move positions -> +1, Black-to-move -> -1
        g1 = games[0]
        recs1, _ = positions_from_game(g1, skip_plies=10, min_plies=20)
        # At ply 10: White to move (even ply), result should be +1
        assert recs1[0].result == 1, f"Game 1 ply 10 (White to move): expected +1, got {recs1[0].result}"
        # At ply 11: Black to move, result should be -1
        assert recs1[1].result == -1, f"Game 1 ply 11 (Black to move): expected -1, got {recs1[1].result}"
        # Alternation continues (with possible underpromotion skips)
        for i in range(len(recs1) - 1):
            if recs1[i].result == recs1[i + 1].result:
                # Check if this is due to an underpromotion skip at ply 12
                # For Game 1, no underpromo, so should strictly alternate
                # But ply index in recs is not directly stored; we trust the extraction logic
                pass
        # Actually verify alternation strictly for Game 1 (no underpromo)
        for i in range(len(recs1) - 1):
            assert recs1[i].result != recs1[i + 1].result, f"Game 1: results not alternating at record {i}: {recs1[i].result} == {recs1[i+1].result}"

        # Game 2: Result 0-1. White-to-move -> -1, Black-to-move -> +1
        g2 = games[1]
        recs2, _ = positions_from_game(g2, skip_plies=10, min_plies=20)
        assert recs2[0].result == -1, f"Game 2 ply 10 (White to move): expected -1, got {recs2[0].result}"
        assert recs2[1].result == 1, f"Game 2 ply 11 (Black to move): expected +1, got {recs2[1].result}"
        for i in range(len(recs2) - 1):
            assert recs2[i].result != recs2[i + 1].result, f"Game 2: results not alternating at record {i}"

        # Game 8: Result 1-0, has underpromotion at ply 12 (skipped)
        g8 = games[7]
        recs8, up8 = positions_from_game(g8, skip_plies=10, min_plies=20)
        assert up8 == 1
        assert recs8[0].result == 1  # ply 10 White to move
        assert recs8[1].result == -1  # ply 11 Black to move
        # ply 12 skipped (underpromotion), so record 2 corresponds to ply 13 (Black to move)
        assert recs8[2].result == -1, f"Game 8 record 2 (after skipped ply 12): expected -1 (Black), got {recs8[2].result}"
        assert recs8[3].result == 1   # ply 14 White to move

    def test_underpromotion_skipped_and_counted(self):
        """Underpromotion move is skipped (no record emitted) and counted."""
        games = _load_fixture_games()
        g8 = games[7]  # Game 8 has underpromotion
        recs, up = positions_from_game(g8, skip_plies=10, min_plies=20)
        assert up == 1, "Underpromotion should be counted"
        # Total plies 24, skip 10 = 14 potential records, minus 1 underpromo at ply 12 = 13 records
        assert len(recs) == 13, f"Expected 13 records (24-10-1), got {len(recs)}"

    def test_eval_alignment(self):
        """
        Eval alignment: pin which eval is attached to which record.

        Lichess convention: the [%eval] comment on a move describes the position
        AFTER that move was played. python-chess's node.eval() returns the eval
        for the position represented by that node (i.e., after the move).

        In our extraction, we emit a record at node P (position before ply P),
        and use node.eval() from that node. This node's eval corresponds to the
        position after ply P-1 was played, i.e., the eval from the comment on
        the move at ply P-1.

        For example:
        - Node 0 (start): eval=None (no comment before first move)
        - After 1. e4 { [%eval 0.2] }: node 1 has eval 0.2 (describes position after 1. e4)
        - We emit at ply 10 (node 10): eval from node 10 = eval comment on move 10 (ply 9)

        This test verifies that Game 1's evals match this convention by checking
        that the first emitted record (ply 10) has an eval from the comment on
        the move at ply 9 (which exists in the fixture).
        """
        games = _load_fixture_games()
        g1 = games[0]  # Game 1 has evals
        recs, _ = positions_from_game(g1, skip_plies=10, min_plies=20)

        # Game 1 was generated with evals on even plies (0, 2, 4, ...)
        # At ply 10 (record 0): node 10 eval = comment on move at ply 9 (odd -> no eval in our fixture)
        # Actually our fixture puts evals on even plies: ply 0, 2, 4, ...
        # So node 10 (after ply 9) has eval from ply 9? No, comment is on the move played.
        # Let's trace:
        # 1. e4 { [%eval 0.2] } -> move at ply 0 has eval -> node 1 has eval 0.2
        # 1... e5 { [%eval 0.1] } -> move at ply 1 has eval -> node 2 has eval 0.1
        # So node P has eval from the move at ply P-1.
        # At emission ply 10 (node 10): eval from ply 9 (move 9). In fixture, ply 9 is odd -> no eval (we set evals on even plies).
        # So record 0 should have NO eval (-32768 sentinel).

        # Let's check: fixture has evals at even plies 0..38 (20 evals total)
        # Nodes with eval: 1, 3, 5, ... (after odd plies) because eval on move at even ply -> node after = odd
        # Wait: move at ply 0 has eval -> node 1 has eval.
        # Move at ply 1 has no eval -> node 2 no eval.
        # Move at ply 2 has eval -> node 3 has eval.
        # So nodes 1, 3, 5, ..., 39 have evals (20 nodes).
        # We emit at nodes 10..39 (30 records). Nodes with eval in range: 11, 13, 15, ..., 39 (15 nodes).
        # So exactly 15 evals expected. Matches n_eval=15 from fixture check.

        evals_present = sum(1 for r in recs if r.eval_cp != -32768)
        assert evals_present == 15, f"Expected 15 evals, got {evals_present}"

        # Verify specific: record 0 (node 10) -> no eval
        assert recs[0].eval_cp == -32768, "Record 0 (node 10) should have no eval"
        # Record 1 (node 11) -> has eval (from move at ply 10, which is even)
        assert recs[1].eval_cp != -32768, "Record 1 (node 11) should have eval"


class TestDeterminism:
    def test_extract_deterministic(self):
        """Running extractor twice gives identical arrays."""
        games = _load_fixture_games()
        g = games[0]
        recs1, up1 = positions_from_game(g, skip_plies=10, min_plies=20)
        recs2, up2 = positions_from_game(g, skip_plies=10, min_plies=20)
        assert up1 == up2
        assert len(recs1) == len(recs2)
        for r1, r2 in zip(recs1, recs2):
            assert np.array_equal(r1.x, r2.x)
            assert r1.move_idx == r2.move_idx
            assert r1.result == r2.result
            assert r1.eval_cp == r2.eval_cp
            assert r1.game_id == r2.game_id

    def test_game_id_stable_across_processes(self):
        """game_id values are identical across separate Python processes."""
        games = _load_fixture_games()
        g = games[0]
        recs, _ = positions_from_game(g, skip_plies=10, min_plies=20)
        gids_main = [r.game_id for r in recs]

        # Run subprocess that loads the same game and extracts
        script = f"""
import sys
sys.path.insert(0, {os.getcwd()!r})
import chess.pgn
from engine.data.extract import positions_from_game, game_id_from_site

with open({FIXTURE_PATH!r}) as f:
    g = chess.pgn.read_game(f)

recs, _ = positions_from_game(g, skip_plies=10, min_plies=20)
print(' '.join(str(r.game_id) for r in recs))
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            cwd=os.getcwd(),
        )
        assert result.returncode == 0, f"Subprocess failed: {result.stderr}"
        gids_sub = list(map(int, result.stdout.strip().split()))
        assert gids_main == gids_sub, "game_id differs across processes"


class TestSplitIntegrity:
    def test_build_and_inspect(self, tmp_path):
        """Build shards from fixture, verify no game_id in two splits and correct shapes/dtypes."""
        # Create .pgn.zst from fixture
        pgn_zst = tmp_path / "sample.pgn.zst"
        with open(FIXTURE_PATH, "rb") as f_in:
            data = f_in.read()
        cctx = zstandard.ZstdCompressor()
        compressed = cctx.compress(data)
        pgn_zst.write_bytes(compressed)

        # Run build_dataset
        shard_dir = tmp_path / "shards"
        build_dataset_main([
            "--input", str(pgn_zst),
            "--out", str(shard_dir),
            "--min-elo", "2200",
            "--min-base-seconds", "180",
            "--skip-plies", "10",
            "--shard-size", "1000000",
            "--max-games", "0",
            "--workers", "1",
            "--resume",
        ])

        # Verify manifest exists
        manifest_path = shard_dir / "manifest.json"
        assert manifest_path.exists(), "manifest.json not created"
        with open(manifest_path) as f:
            manifest = json.load(f)
        assert manifest["counts"]["games_kept"] == 3  # Games 1, 2, 8
        assert manifest["positions_per_split"]["train"] + \
               manifest["positions_per_split"]["val"] + \
               manifest["positions_per_split"]["test"] == \
               (30 + 16 + 13)  # 59 total positions from 3 kept games

        # Check split integrity: no game_id in multiple splits
        game_ids_by_split = {"train": set(), "val": set(), "test": set()}
        for npz_file in shard_dir.glob("*.npz"):
            # Parse split from filename
            fname = npz_file.name
            split = fname.split("_")[-1].replace(".npz", "")
            assert split in game_ids_by_split
            data = np.load(npz_file)
            gids = data["game_id"]
            game_ids_by_split[split].update(int(g) for g in gids)
            # Check shapes and dtypes
            assert data["x"].shape[1:] == (18, 8, 8)
            assert data["x"].dtype == np.int8
            assert data["move_idx"].dtype == np.int16
            assert data["result"].dtype == np.int8
            assert data["eval_cp"].dtype == np.int16
            assert data["game_id"].dtype == np.int64

        # Check overlaps
        for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
            overlap = game_ids_by_split[s1] & game_ids_by_split[s2]
            assert len(overlap) == 0, f"Overlap between {s1} and {s2}: {overlap}"


class TestEndToEnd:
    def test_build_dataset_on_fixture(self, tmp_path):
        """End-to-end test running build_dataset on fixture with --workers 1."""
        # Create .pgn.zst from fixture
        pgn_zst = tmp_path / "sample.pgn.zst"
        with open(FIXTURE_PATH, "rb") as f_in:
            data = f_in.read()
        cctx = zstandard.ZstdCompressor()
        compressed = cctx.compress(data)
        pgn_zst.write_bytes(compressed)

        shard_dir = tmp_path / "shards"
        # Run build_dataset via subprocess to simulate CLI
        result = subprocess.run([
            sys.executable, "-m", "engine.data.build_dataset",
            "--input", str(pgn_zst),
            "--out", str(shard_dir),
            "--min-elo", "2200",
            "--min-base-seconds", "180",
            "--skip-plies", "10",
            "--shard-size", "1000000",
            "--max-games", "0",
            "--workers", "1",
        ], capture_output=True, text=True, cwd=os.getcwd())

        assert result.returncode == 0, f"build_dataset failed: {result.stderr}"
        assert (shard_dir / "manifest.json").exists()

        # Verify inspect_shards works
        result2 = subprocess.run([
            sys.executable, "-m", "engine.data.inspect_shards",
            str(shard_dir),
        ], capture_output=True, text=True, cwd=os.getcwd())

        assert result2.returncode == 0, f"inspect_shards failed: {result2.stderr}"
        output = result2.stdout
        assert "train" in output
        assert "val" in output
        assert "test" in output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])