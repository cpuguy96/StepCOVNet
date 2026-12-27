from __future__ import annotations

import dataclasses
import os
import pathlib
import types
from unittest import mock

import numpy as np

from stepcovnet.stage2 import config
from stepcovnet.stage2.datasets import aux_disk_cache, aux_features
from stepcovnet.stage2.datasets import chart as chart_mod

_GIB = 1024 * 1024 * 1024


def _make_chart(
    song_key: str,
    n_steps: int,
    *,
    audio_path: str = "",
    audio_arr: np.ndarray | None = None,
) -> chart_mod.SelectionChart:
    ch = chart_mod.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=8,
        bpm=140.0,
        density=2.0,
        times_sec=np.linspace(0.1, 0.9, n_steps, dtype=np.float32),
        beats=np.linspace(0.0, 4.0, n_steps, dtype=np.float32),
        arrow_codes=np.arange(n_steps, dtype=np.int64) % 4,
        delta_beat_prev=np.full(n_steps, 0.5, dtype=np.float32),
        delta_beat_next=np.full(n_steps, 0.5, dtype=np.float32),
        beat_phase=np.zeros(n_steps, dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path=audio_path,
    )
    if audio_arr is not None:
        ch._song_audio_loader = lambda arr=audio_arr: arr
    return ch


def _make_ds_cfg(
    data_root: pathlib.Path, *, radius: int = 2
) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path=str(data_root / "idx.json"),
        data_root=str(data_root),
        audio_feature_type="mert",
        audio_radius=radius,
        audio_cache_dtype="float16",
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_motif_input=False,
        mirror_augment=False,
    )


def test_materialize_song_audio_prefers_sequential_load_over_memmap_copy(
    tmp_path: pathlib.Path,
) -> None:
    arr = np.arange(32, dtype=np.float16).reshape(8, 4)
    npy_path = tmp_path / "song.muq.npy"
    np.save(npy_path, arr)

    # Non-memmap passthrough (including None).
    assert aux_features._materialize_song_audio(None) is None
    assert aux_features._materialize_song_audio(arr) is arr

    # Real memmap loads sequentially via np.load instead of 4 KiB page-fault copy.
    mm = np.load(npy_path, mmap_mode="r")
    assert isinstance(mm, np.memmap)
    with mock.patch.object(
        aux_features.np, "load", wraps=np.load, autospec=True
    ) as spy_load:
        out = aux_features._materialize_song_audio(mm)
    assert spy_load.call_count == 1
    assert out is not None and not isinstance(out, np.memmap)
    np.testing.assert_array_equal(out, arr)

    # Graceful fallback to copy when unreadable (OSError/EOFError) or shape differs.
    with mock.patch.object(
        aux_features.np, "load", side_effect=OSError("transient"), autospec=True
    ):
        fb = aux_features._materialize_song_audio(mm)
    assert fb is not None and not isinstance(fb, np.memmap)
    np.testing.assert_array_equal(fb, arr)

    with mock.patch.object(
        aux_features.np, "load", side_effect=EOFError("truncated"), autospec=True
    ):
        fb_eof = aux_features._materialize_song_audio(mm)
    assert fb_eof is not None and not isinstance(fb_eof, np.memmap)
    np.testing.assert_array_equal(fb_eof, arr)

    # Reversed or sliced memmap views must NEVER bypass into un-reversed np.load(fname).
    rev_mm = mm[::-1]
    with mock.patch.object(
        aux_features.np, "load", wraps=np.load, autospec=True
    ) as spy_rev:
        fb_rev = aux_features._materialize_song_audio(rev_mm)
    assert spy_rev.call_count == 0
    assert fb_rev is not None
    np.testing.assert_array_equal(fb_rev, arr[::-1])

    with mock.patch.object(
        aux_features.np,
        "load",
        return_value=np.zeros((2, 4), dtype=np.float16),
        autospec=True,
    ):
        fb_shape = aux_features._materialize_song_audio(mm)
    assert fb_shape is not None
    np.testing.assert_array_equal(fb_shape, arr)

    sub_mm = mm[:4]
    with mock.patch.object(
        aux_features.np, "load", wraps=np.load, autospec=True
    ) as spy_sub:
        fb_slice = aux_features._materialize_song_audio(sub_mm)
    assert spy_sub.call_count == 0
    assert fb_slice is not None
    np.testing.assert_array_equal(fb_slice, arr[:4])
    mm_obj = getattr(mm, "_mmap", None)
    if mm_obj is not None:
        mm_obj.close()


def test_base_cache_derivation_reads_local_sim_sequentially_and_groups_drum_sim(
    tmp_path: pathlib.Path,
) -> None:
    """Base-cache HIT deriving local+drum sim scans pooled sequentially then groups stems."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    base_cfg = _make_ds_cfg(tmp_path, radius=2)
    # Intentionally order songs Z, A, Z so chart order != alphabetical stems order.
    specs = [("b/z_song", "z_e", 6), ("b/a_song", "a_e", 5), ("b/z_song", "z_h", 4)]
    audio_map = {
        "b/z_song": np.linspace(0.1, 1.0, 40 * 4, dtype=np.float16).reshape(40, 4),
        "b/a_song": np.linspace(0.2, 2.0, 40 * 4, dtype=np.float16).reshape(40, 4),
    }
    stems_map = {
        "b/z_song": np.ones((24, 48, 4), dtype=np.float32),
        "b/a_song": np.full((24, 48, 4), 2.0, dtype=np.float32),
    }
    for sk, arr in audio_map.items():
        ogg_p = tmp_path / f"{sk}.ogg"
        ogg_p.parent.mkdir(parents=True, exist_ok=True)
        ogg_p.write_bytes(b"fake")
        np.save(tmp_path / f"{sk}.mert.npy", arr)
        np.save(ogg_p.with_suffix(".stems48_44k.npy"), stems_map[sk])

    def _build_charts() -> list[chart_mod.SelectionChart]:
        out: list[chart_mod.SelectionChart] = []
        for sk, diff, n_st in specs:
            ch = _make_chart(
                sk,
                n_st,
                audio_path=str(tmp_path / f"{sk}.ogg"),
                audio_arr=audio_map[sk],
            )
            ch.difficulty = diff
            out.append(ch)
        return out

    fake_usage = types.SimpleNamespace(free=50 * _GIB)
    base_charts = _build_charts()
    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_dir),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
    ):
        aux_features.precompute_selection_aux(
            base_charts,
            base_cfg,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=True,
            num_workers=1,
        )

    derived_cfg = dataclasses.replace(
        base_cfg,
        use_local_audio_sim_input=True,
        use_drum_local_sim_input=True,
    )
    derived_charts = _build_charts()
    local_order: list[int] = []
    drum_order: list[int] = []
    orig_lsim = aux_features.motif_audio.compute_local_audio_sim_features
    orig_dsim = aux_features.motif_audio.compute_drum_local_sim_features

    def _spy_lsim(song_aud, times_sec, **kwargs):
        local_order.append(len(times_sec))
        return orig_lsim(song_aud, times_sec, **kwargs)

    def _spy_dsim(stems, beats, **kwargs):
        drum_order.append(len(beats))
        return orig_dsim(stems, beats, **kwargs)

    with (
        mock.patch.dict(
            os.environ,
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_dir),
                aux_disk_cache.POOLED_MMAP_ENV_VAR: "0",
            },
        ),
        mock.patch.object(
            aux_disk_cache.shutil, "disk_usage", return_value=fake_usage, autospec=True
        ),
        mock.patch.object(
            aux_features.motif_audio,
            "compute_local_audio_sim_features",
            side_effect=_spy_lsim,
            autospec=True,
        ),
        mock.patch.object(
            aux_features.motif_audio,
            "compute_drum_local_sim_features",
            side_effect=_spy_dsim,
            autospec=True,
        ),
        mock.patch.object(
            aux_disk_cache,
            "try_load_cached_aux",
            wraps=aux_disk_cache.try_load_cached_aux,
            autospec=True,
        ) as spy_try_load,
    ):
        aux_features.precompute_selection_aux(
            derived_charts,
            derived_cfg,
            include_ddcl_mert_pooled=True,
            save_pooled_to_disk=True,
            num_workers=1,
        )

    # Pass 1 scanned local_sim in strict chart index order (6, 5, 4);
    # Pass 2 grouped drum_sim by song (a_song=5, then z_song=6, 4).
    assert local_order == [6, 5, 4]
    assert drum_order == [5, 6, 4]
    # Base load disabled background prewarm to avoid contending with Pass 1 scan.
    assert spy_try_load.call_count == 2
    assert spy_try_load.call_args_list[1].kwargs["allow_prewarm"] is False
    for ch in derived_charts:
        assert ch._local_audio_sim_cache is not None
        assert ch._drum_local_sim_cache is not None
        ch._ddcl_mert_pooled_cache = None
