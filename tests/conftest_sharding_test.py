from __future__ import annotations

import math
import pathlib
import tempfile
import types
import unittest

import pytest

from tests import conftest as tests_conftest


class ConftestLptShardingTest(unittest.TestCase):
    """Tests for LPT-weighted CI sharding and weight-file loading in conftest."""

    def test_lpt_weighted_sharding_balances_loads_and_orders_heavy_first(self) -> None:
        weights = {
            "tests/heavy_a.py::t0": 16.0,
            "tests/heavy_a.py::t1": 14.0,
            "tests/heavy_a.py::t2": 12.0,
            "tests/heavy_a.py::t3": 10.0,
            "tests/heavy_b.py": 4.0,  # file-level fallback weight
        }
        items = [
            *(
                types.SimpleNamespace(nodeid=f"tests/heavy_a.py::t{i}")
                for i in range(4)
            ),
            *(
                types.SimpleNamespace(nodeid=f"tests/heavy_b.py::b{i}")
                for i in range(4)
            ),
            *(types.SimpleNamespace(nodeid=f"tests/fast.py::f{i}") for i in range(12)),
        ]
        shards = [
            tests_conftest.partition_and_interleave_items(
                items,  # type: ignore[arg-type]
                n_buckets=4,
                shard_index=idx,
                shard_count=4,
                item_weights=weights,
            )
            for idx in range(1, 5)
        ]
        seen = [it.nodeid for shard in shards for it in shard]
        self.assertEqual(len(seen), len(items))
        self.assertEqual(set(seen), {it.nodeid for it in items})

        # Greedy LPT packs 16, 14, 12, 10 + 4x4 into loads [16, 18, 16, 18]
        # (better than round-robin [20, 18, 16, 14]) and orders heavy items first.
        loads: list[float] = []
        for shard in shards:
            self.assertTrue(shard[0].nodeid.startswith("tests/heavy_a.py::"))
            shard_weights = [
                tests_conftest._lookup_item_weight(it.nodeid, weights) for it in shard
            ]
            weighted_prefix = [w for w in shard_weights if w is not None]
            self.assertEqual(weighted_prefix, sorted(weighted_prefix, reverse=True))
            # All weighted items precede all unweighted items within the shard.
            self.assertEqual(
                shard_weights[: len(weighted_prefix)],
                weighted_prefix,
            )
            loads.append(sum(weighted_prefix))
        self.assertEqual(sorted(loads), [16.0, 16.0, 18.0, 18.0])

        # Unsharded weighted run places weighted tests first in descending LPT order.
        unsharded = tests_conftest.partition_and_interleave_items(
            items,  # type: ignore[arg-type]
            n_buckets=4,
            shard_index=0,
            shard_count=0,
            item_weights=weights,
        )
        self.assertEqual(
            [it.nodeid for it in unsharded[:4]],
            [f"tests/heavy_a.py::t{i}" for i in range(4)],
        )

        # Validation errors still raise pytest.UsageError.
        with self.assertRaises(pytest.UsageError):
            tests_conftest.partition_and_interleave_items(
                items,  # type: ignore[arg-type]
                shard_index=2,
                shard_count=1,
                item_weights=weights,
            )

    def test_load_shard_weights_handles_edge_cases_and_validates_repo_file(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = pathlib.Path(tmp)
            self.assertEqual(
                tests_conftest._load_shard_weights(tmp_dir / "missing.json"), {}
            )
            bad_json = tmp_dir / "bad.json"
            bad_json.write_text("{not json", encoding="utf-8")
            self.assertEqual(tests_conftest._load_shard_weights(bad_json), {})
            non_dict = tmp_dir / "list.json"
            non_dict.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(tests_conftest._load_shard_weights(non_dict), {})
            mixed = tmp_dir / "mixed.json"
            mixed.write_text(
                '{"a": 2.5, "neg": -1.0, "zero": 0, "bool": true, "str": "x"}',
                encoding="utf-8",
            )
            self.assertEqual(tests_conftest._load_shard_weights(mixed), {"a": 2.5})

        self.assertEqual(
            tests_conftest._lookup_item_weight(
                "tests\\foo_test.py::test_x", {"tests/foo_test.py": 3.5}
            ),
            3.5,
        )
        self.assertIsNone(
            tests_conftest._lookup_item_weight(
                "tests/foo_test.py::test_x",
                {"tests/foo_test.py::test_x": float("nan")},
            )
        )

        repo_weights = tests_conftest._load_shard_weights()
        self.assertGreater(len(repo_weights), 100)
        file_level_weights: list[float] = []
        node_level_weights: list[float] = []
        for key, val in repo_weights.items():
            self.assertIsInstance(key, str)
            self.assertNotIn("\\", key)
            file_rel = key.split("::", 1)[0]
            self.assertTrue(file_rel.startswith("tests/"), key)
            self.assertTrue(file_rel.endswith("_test.py"), key)
            self.assertTrue(math.isfinite(val) and val > 0.0)
            if "::" in key:
                node_level_weights.append(val)
            else:
                file_level_weights.append(val)
        # Keep every file-level fallback weight strictly below the smallest
        # explicit slow-node weight so fast tests never sort ahead of slow nodes.
        self.assertTrue(file_level_weights)
        self.assertTrue(node_level_weights)
        self.assertLess(max(file_level_weights), min(node_level_weights))

    def test_seed_numba_cache_dir_copies_files_and_guards_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            seed = root / "seed"
            (seed / "sub").mkdir(parents=True)
            (seed / "sub" / "fn.nbi").write_bytes(b"idx")
            (seed / "sub" / "fn.nbc").write_bytes(b"obj")
            target = root / "worker_numba"
            target.mkdir()

            # Missing seed is a safe no-op.
            tests_conftest._seed_numba_cache_dir(root / "missing", target)
            self.assertEqual(list(target.iterdir()), [])

            # Overlapping seed/target paths are ignored without recursion.
            tests_conftest._seed_numba_cache_dir(seed, seed)
            tests_conftest._seed_numba_cache_dir(seed, seed / "sub")
            tests_conftest._seed_numba_cache_dir(seed / "sub", seed)

            # Distinct worker target receives a private copy of the seed tree.
            tests_conftest._seed_numba_cache_dir(seed, target)
            self.assertEqual((target / "sub" / "fn.nbi").read_bytes(), b"idx")
            self.assertEqual((target / "sub" / "fn.nbc").read_bytes(), b"obj")

    def test_partition_test_files_balances_and_disjointly_covers_repo(self) -> None:
        files = [
            "tests/heavy_a_test.py",
            "tests/heavy_b_test.py",
            "tests/med_test.py",
            "tests/light_1_test.py",
            "tests/light_2_test.py",
        ]
        weights = {
            "tests/heavy_a_test.py::t1": 20.0,
            "tests/heavy_b_test.py::t1": 18.0,
            "tests/med_test.py": 2.5,  # 2.5 * 4 = 10.0
            "tests/other_missing_test.py::x": 99.0,
            "tests/heavy_a_test.py::bad": float("nan"),
        }
        mapping = tests_conftest.partition_test_files(
            files, shard_count=2, item_weights=weights
        )
        self.assertEqual(set(mapping.keys()), set(files))
        self.assertTrue(all(v in (0, 1) for v in mapping.values()))
        # Two heaviest files must be placed on different shards.
        self.assertNotEqual(
            mapping["tests/heavy_a_test.py"], mapping["tests/heavy_b_test.py"]
        )
        # shard_count <= 1 maps everything to shard 0.
        self.assertEqual(
            tests_conftest.partition_test_files(files, shard_count=1),
            dict.fromkeys(files, 0),
        )

        # Verify controller detection distinguishes controller vs worker vs single-proc.
        ctrl = types.SimpleNamespace(option=types.SimpleNamespace(numprocesses="auto"))
        worker = types.SimpleNamespace(
            workerinput={"workerid": "gw0"},
            option=types.SimpleNamespace(numprocesses="auto"),
        )
        single = types.SimpleNamespace(option=types.SimpleNamespace(numprocesses=None))
        self.assertTrue(tests_conftest._is_xdist_controller(ctrl))  # type: ignore[arg-type]
        self.assertFalse(tests_conftest._is_xdist_controller(worker))  # type: ignore[arg-type]
        self.assertFalse(tests_conftest._is_xdist_controller(single))  # type: ignore[arg-type]

        # Real repo partition across 7, 8, and 9 shards covers every *_test.py disjointly.
        repo_files = sorted(
            p.relative_to(tests_conftest._REPO_ROOT).as_posix()
            for p in tests_conftest._TESTS_ROOT.rglob("*_test.py")
            if p.is_file()
        )
        repo_weights = tests_conftest._load_shard_weights()
        for n_shards in (7, 8, 9):
            repo_map = tests_conftest.partition_test_files(
                repo_files, shard_count=n_shards, item_weights=repo_weights
            )
            self.assertEqual(set(repo_map.keys()), set(repo_files))
            self.assertEqual(set(repo_map.values()), set(range(n_shards)))
