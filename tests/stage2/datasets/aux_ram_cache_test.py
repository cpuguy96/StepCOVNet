from __future__ import annotations

import gc
import os
import threading
import unittest
import weakref
from unittest import mock

import numpy as np

from stepcovnet.stage2.datasets import aux_ram_cache, chart


def _dummy_chart(song_key: str) -> chart.SelectionChart:
    return chart.SelectionChart(
        song_key=song_key,
        difficulty="challenge",
        meter=10,
        bpm=140.0,
        density=2.0,
        times_sec=np.array([0.5, 1.0, 1.5], dtype=np.float32),
        beats=np.array([0.0, 1.0, 2.0], dtype=np.float32),
        arrow_codes=np.array([1, 2, 4], dtype=np.int64),
        delta_beat_prev=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        delta_beat_next=np.array([1.0, 1.0, 1.0], dtype=np.float32),
        beat_phase=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        hold_states=np.zeros((3, 4), dtype=np.float32),
        audio_path="fake.ogg",
    )


class AuxRamCacheTest(unittest.TestCase):
    def _reset_caches(self) -> None:
        with aux_ram_cache._AUX_LRU_LOCK:
            aux_ram_cache._drain_dead_refs_locked()
            aux_ram_cache._AUX_LRU.clear()
            aux_ram_cache._AUX_LRU_BYTES = 0
        with chart._MOTIF_V3_LRU_LOCK:
            chart._drain_dead_motif_v3_refs_locked()
            chart._MOTIF_V3_LRU.clear()
            chart._MOTIF_V3_LRU_BYTES = 0

    def setUp(self) -> None:
        self._reset_caches()

    def tearDown(self) -> None:
        self._reset_caches()

    def test_budget_env_override_and_mem_total_fallbacks(self) -> None:
        with mock.patch.dict(os.environ, {"STEPCOVNET_AUX_CACHE_MB": "16"}):
            self.assertEqual(aux_ram_cache.aux_cache_budget_bytes(), 16 * 1024 * 1024)
        with mock.patch.dict(os.environ, {"STEPCOVNET_AUX_CACHE_MB": "-5"}):
            self.assertEqual(aux_ram_cache.aux_cache_budget_bytes(), 0)
        for bad_val in ("invalid", "inf", "-inf", "nan"):
            with mock.patch.dict(os.environ, {"STEPCOVNET_AUX_CACHE_MB": bad_val}):
                self.assertEqual(
                    aux_ram_cache.aux_cache_budget_bytes(host_mem_total_bytes=None),
                    aux_ram_cache._AUX_MAX_CACHE_BYTES_CEILING,
                )
                self.assertEqual(
                    aux_ram_cache.aux_cache_budget_bytes(host_mem_total_bytes=0),
                    aux_ram_cache._AUX_MAX_CACHE_BYTES_CEILING,
                )
        with mock.patch.dict(os.environ, {"STEPCOVNET_AUX_CACHE_MB": ""}):
            self.assertEqual(
                aux_ram_cache.aux_cache_budget_bytes(host_mem_total_bytes=16 * 1024**3),
                int(16 * 1024**3 * aux_ram_cache._AUX_RAM_FRACTION),
            )
            live_budget = aux_ram_cache.aux_cache_budget_bytes()
            self.assertGreaterEqual(live_budget, aux_ram_cache._AUX_MIN_CACHE_BYTES)
            self.assertLessEqual(
                live_budget, aux_ram_cache._AUX_MAX_CACHE_BYTES_CEILING
            )
        # Sibling Motif v3 budget also guards non-finite env overrides safely.
        with mock.patch.dict(os.environ, {"STEPCOVNET_MOTIF_V3_CACHE_MB": "inf"}):
            self.assertGreater(chart._motif_v3_cache_budget_bytes(), 0)

    def test_record_eviction_get_touch_gc_oversized_and_clear(self) -> None:
        c1 = _dummy_chart("s/1")
        c2 = _dummy_chart("s/2")
        c3 = _dummy_chart("s/3")
        arr = np.ones((1024, 8), dtype=np.float32)  # 32 KiB
        big = np.ones((4096, 8), dtype=np.float32)  # 128 KiB
        nbytes = int(arr.nbytes)

        # Budget == 0 skips caching.
        with mock.patch.dict(os.environ, {"STEPCOVNET_AUX_CACHE_MB": "0"}):
            aux_ram_cache.aux_cache_record(c1, ("k",), arr)
        self.assertEqual(c1._aux_cache, {})

        # Budget fits 2 entries; touching/getting c1 makes c2 evict first; dead GC reclaims.
        with mock.patch.dict(
            os.environ,
            {"STEPCOVNET_AUX_CACHE_MB": str((2.1 * nbytes) / (1024 * 1024))},
        ):
            dead = _dummy_chart("s/dead")
            aux_ram_cache.aux_cache_record(dead, ("k",), arr)
            self.assertEqual(aux_ram_cache.aux_cache_bytes(), nbytes)
            del dead
            gc.collect()
            self.assertEqual(aux_ram_cache.aux_cache_bytes(), 0)

            # Eviction while another chart is GC'd under lock must never deadlock.
            victim = _dummy_chart("s/victim")
            aux_ram_cache.aux_cache_record(victim, ("k",), arr)
            aux_ram_cache.aux_cache_record(c1, ("k",), arr)
            del victim
            gc.collect()
            aux_ram_cache.aux_cache_record(c2, ("k",), arr)
            # Duplicate record overwrites accounting without double-counting.
            aux_ram_cache.aux_cache_record(c1, ("k",), arr)
            self.assertIs(aux_ram_cache.aux_cache_get(c1, ("k",)), arr)
            self.assertIsNone(aux_ram_cache.aux_cache_get(c1, ("missing",)))
            aux_ram_cache.aux_cache_touch(c1, ("k",))
            aux_ram_cache.aux_cache_touch(c1, ("missing",))
            # Inserting c3 evicts c2 (c1 was touched more recently).
            aux_ram_cache.aux_cache_record(c3, ("k",), arr)
            self.assertIn(("k",), c1._aux_cache)
            self.assertNotIn(("k",), c2._aux_cache)
            self.assertIn(("k",), c3._aux_cache)
            self.assertEqual(aux_ram_cache._AUX_LRU_BYTES, 2 * nbytes)

            # Overwriting an existing smaller key with nbytes > budget evicts stale key cleanly.
            aux_ram_cache.aux_cache_record(c1, ("k",), big)
            self.assertNotIn(("k",), c1._aux_cache)
            self.assertEqual(aux_ram_cache._AUX_LRU_BYTES, nbytes)

            # Manual entry not in LRU + real entry cleared cleanly; GC after clear is a no-op.
            c3._aux_cache[("untracked",)] = arr
            self.assertIs(aux_ram_cache.aux_cache_get(c3, ("untracked",)), arr)
            aux_ram_cache.clear_aux_cache(c3)
            self.assertEqual(c3._aux_cache, {})
            self.assertEqual(aux_ram_cache._AUX_LRU_BYTES, 0)
            cleared_tmp = _dummy_chart("s/cleared_then_gc")
            aux_ram_cache.aux_cache_record(cleared_tmp, ("k",), arr)
            aux_ram_cache.clear_aux_cache(cleared_tmp)
            del cleared_tmp
            gc.collect()
            aux_ram_cache._evict_dead_ref(weakref.ref(c1), (id(c1), ("stale",)))
            self.assertEqual(aux_ram_cache.aux_cache_bytes(), 0)

            # Evicting an entry whose weakref already went dead skips stale chart pop.
            ghost = _dummy_chart("s/ghost")
            ghost_ref = weakref.ref(ghost)
            del ghost
            gc.collect()
            with aux_ram_cache._AUX_LRU_LOCK:
                aux_ram_cache._AUX_LRU[(999999, ("ghost",))] = (ghost_ref, 2 * nbytes)
                aux_ram_cache._AUX_LRU_BYTES = 2 * nbytes
            aux_ram_cache.aux_cache_record(c1, ("k",), arr)
            self.assertEqual(aux_ram_cache.aux_cache_bytes(), nbytes)
            aux_ram_cache.clear_aux_cache(c1)

        # Sibling Motif v3 cache handles oversized overwrite & GC auto-reclaim.
        v3_small = (arr, arr, arr)
        v3_big = (big, big, big)
        v3_nbytes = int(3 * nbytes)
        with mock.patch.dict(
            os.environ,
            {"STEPCOVNET_MOTIF_V3_CACHE_MB": str((1.5 * v3_nbytes) / (1024 * 1024))},
        ):
            dead_v3 = _dummy_chart("s/dead_v3")
            chart._motif_v3_cache_record(dead_v3, ("v3",), v3_small)
            self.assertEqual(chart._MOTIF_V3_LRU_BYTES, v3_nbytes)
            del dead_v3
            gc.collect()
            chart._motif_v3_cache_touch(c1, ("missing",))
            self.assertEqual(chart._MOTIF_V3_LRU_BYTES, 0)

            chart._motif_v3_cache_record(c1, ("v3",), v3_small)
            chart._motif_v3_cache_touch(c1, ("v3",))
            chart._motif_v3_cache_record(c1, ("v3",), v3_big)
            self.assertNotIn(("v3",), c1._motif_v3_cand_cache)
            self.assertEqual(chart._MOTIF_V3_LRU_BYTES, 0)

            # Clear-then-GC no-op drain & dead weakref eviction skip for Motif v3.
            cleared_v3 = _dummy_chart("s/cleared_v3")
            chart._motif_v3_cache_record(cleared_v3, ("v3",), v3_small)
            chart.clear_motif_v3_cache(cleared_v3)
            del cleared_v3
            gc.collect()
            chart._evict_dead_motif_v3_ref(weakref.ref(c1), (id(c1), ("stale",)))
            chart._motif_v3_cache_touch(c1, ("missing",))
            self.assertEqual(chart._MOTIF_V3_LRU_BYTES, 0)

            ghost_v3 = _dummy_chart("s/ghost_v3")
            ghost_v3_ref = weakref.ref(ghost_v3)
            del ghost_v3
            gc.collect()
            with chart._MOTIF_V3_LRU_LOCK:
                chart._MOTIF_V3_LRU[(888888, ("ghost",))] = (ghost_v3_ref, v3_nbytes)
                chart._MOTIF_V3_LRU_BYTES = v3_nbytes
            chart._motif_v3_cache_record(c1, ("v3",), v3_small)
            self.assertEqual(chart._MOTIF_V3_LRU_BYTES, v3_nbytes)
            chart.clear_motif_v3_cache(c1)
            self.assertEqual(chart._MOTIF_V3_LRU_BYTES, 0)

    def test_concurrent_record_get_and_clear(self) -> None:
        charts = [_dummy_chart(f"s/{i}") for i in range(6)]
        arr = np.ones((256, 4), dtype=np.float32)  # 4 KiB
        errors: list[BaseException] = []

        def _worker(idx: int) -> None:
            try:
                ch = charts[idx % len(charts)]
                for step in range(25):
                    key = ("k", step % 3)
                    aux_ram_cache.aux_cache_record(ch, key, arr)
                    aux_ram_cache.aux_cache_get(ch, key)
                    if step % 7 == 0:
                        aux_ram_cache.clear_aux_cache(ch)
            except BaseException as exc:  # pragma: no cover - assertion guard
                errors.append(exc)

        with mock.patch.dict(os.environ, {"STEPCOVNET_AUX_CACHE_MB": "0.02"}):
            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        for ch in charts:
            aux_ram_cache.clear_aux_cache(ch)
        self.assertEqual(aux_ram_cache._AUX_LRU_BYTES, 0)
