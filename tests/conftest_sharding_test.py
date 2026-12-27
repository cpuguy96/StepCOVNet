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
        for key, val in repo_weights.items():
            self.assertIsInstance(key, str)
            self.assertTrue(math.isfinite(val) and val > 0.0)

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
