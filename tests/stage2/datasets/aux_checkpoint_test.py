from __future__ import annotations

import pathlib
import types
from unittest import mock

import numpy as np
import pytest

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.datasets import (
    aux_checkpoint,
    aux_disk_cache,
    aux_features,
    aux_pooled_stream,
)
from tests.stage2.datasets import aux_shard_reuse_test


def _make_dataset_cfg(root: pathlib.Path) -> config.SelectionDatasetConfig:
    return config.SelectionDatasetConfig(
        training_index_path=str(root / "training_index.json"),
        data_root=str(root),
        audio_feature_type=constants.AUDIO_TYPE_MERT,
        mert_features_dir="",
        mert_file_suffix=".muq.npy",
        audio_radius=1,
        use_mert_accent_input=True,
        use_sustain_to_next_input=True,
        use_local_audio_sim_input=True,
        use_motif_input=True,
    )


def _build_songs(
    root: pathlib.Path,
    n_songs: int,
    *,
    load_counter: dict[str, int] | None = None,
    write_assets: bool = True,
) -> list:
    charts = []
    for idx in range(n_songs):
        song_dir = root / "pack" / f"song_{idx}"
        ap = song_dir / f"song_{idx}.ogg"
        if write_assets:
            rng = np.random.default_rng(100 + idx)
            mert = rng.normal(size=(260, 8)).astype(np.float32)
            ap = aux_shard_reuse_test._write_song_assets(
                root, "pack", f"song_{idx}", mert_arr=mert
            )
        charts.append(
            aux_shard_reuse_test._make_chart(
                f"pack/song_{idx}",
                "challenge",
                ap,
                n_steps=6,
                seed=200 + idx,
                load_counter=load_counter,
            )
        )
    return charts


def test_aux_checkpoint_env_and_failure_paths(tmp_path: pathlib.Path) -> None:
    with mock.patch.dict("os.environ", {}, clear=True):
        assert (
            aux_checkpoint.resolve_aux_checkpoint_every_songs()
            == aux_checkpoint.DEFAULT_AUX_CHECKPOINT_EVERY_SONGS
        )
    with mock.patch.dict(
        "os.environ",
        {aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "0"},
    ):
        assert aux_checkpoint.resolve_aux_checkpoint_every_songs() == 0
    with (
        mock.patch.dict(
            "os.environ",
            {aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "bad"},
        ),
        pytest.warns(UserWarning, match="invalid"),
    ):
        assert (
            aux_checkpoint.resolve_aux_checkpoint_every_songs()
            == aux_checkpoint.DEFAULT_AUX_CHECKPOINT_EVERY_SONGS
        )
    with (
        mock.patch.dict(
            "os.environ",
            {aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "-5"},
        ),
        pytest.warns(UserWarning, match="negative"),
    ):
        assert (
            aux_checkpoint.resolve_aux_checkpoint_every_songs()
            == aux_checkpoint.DEFAULT_AUX_CHECKPOINT_EVERY_SONGS
        )

    assert aux_checkpoint.next_checkpoint_seq(tmp_path, "abc") == 1
    (tmp_path / "abc.__ckpt_0002.core.npz").write_bytes(b"")
    (tmp_path / "abc.__ckpt_0001.pooled.npy").write_bytes(b"")
    (tmp_path / "abc.__ckpt_bad.core.npz").write_bytes(b"")
    assert aux_checkpoint.next_checkpoint_seq(tmp_path, "abc") == 3
    assert aux_checkpoint.cleanup_checkpoint_shards(tmp_path, "abc") == 3
    assert aux_checkpoint.cleanup_checkpoint_shards(tmp_path, "abc") == 0

    cfg = _make_dataset_cfg(tmp_path)
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path, "k", 1, [], cfg, motif_k=1, need_pooled=True
    ) == (False, False)

    charts = _build_songs(tmp_path, 1)
    # Missing pooled slice aborts cleanly.
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path, "k", 1, [(0, charts[0])], cfg, motif_k=1, need_pooled=True
    ) == (False, False)

    # Pooled write OSError aborts cleanly.
    with mock.patch.object(
        pathlib.Path, "replace", side_effect=OSError("disk"), autospec=True
    ):
        assert aux_checkpoint.flush_checkpoint_shard(
            tmp_path,
            "k",
            1,
            [(0, charts[0])],
            cfg,
            motif_k=1,
            need_pooled=True,
            pooled_slice_fn=lambda _i: np.ones((6, 2, 8), dtype=np.float32),
        ) == (False, False)

    # Inconsistent tail shapes fail pooled write.
    c2 = _build_songs(tmp_path / "sub", 1)[0]
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path,
        "k",
        1,
        [(0, charts[0]), (1, c2)],
        cfg,
        motif_k=1,
        need_pooled=True,
        pooled_slice_fn=lambda i: (
            np.ones((6, 2, 8), dtype=np.float32)
            if i == 0
            else np.ones((6, 2, 4), dtype=np.float32)
        ),
    ) == (False, False)

    # Core save failure removes newly written pooled mini-shard.
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path,
        "k",
        1,
        [(0, charts[0])],
        cfg,
        motif_k=1,
        need_pooled=True,
        pooled_slice_fn=lambda _i: np.ones((6, 2, 8), dtype=np.float32),
    ) == (False, False)
    assert not list(tmp_path.glob("k.__ckpt_*"))

    # need_pooled=False coverage.
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path, "k_nopool", 1, [(0, charts[0])], cfg, motif_k=1, need_pooled=False
    ) == (False, False)
    # In-RAM _ddcl_mert_pooled_cache path without pooled_slice_fn.
    charts[0]._ddcl_mert_pooled_cache = (
        cfg.audio_radius,
        np.ones((6, 2, 8), dtype=np.float32),
    )
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path, "k_ram", 1, [(0, charts[0])], cfg, motif_k=1, need_pooled=True
    ) == (False, False)

    # All-zero-step charts abort cleanly before writing pooled mini-shard.
    c_zero = aux_shard_reuse_test._make_chart(
        "pack/song_zero", "challenge", tmp_path / "z.ogg", n_steps=0, seed=99
    )
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path, "k_allzero", 1, [(0, c_zero)], cfg, motif_k=1, need_pooled=True
    ) == (False, False)

    # Prefetch rejects wrong row count and 0D slices before disk-usage checks.
    c_bad_pf = _build_songs(tmp_path / "sub_bad_pf", 1)[0]
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path,
        "k_badrow",
        1,
        [(0, c_bad_pf)],
        cfg,
        motif_k=1,
        need_pooled=True,
        pooled_slice_fn=lambda _i: np.ones((2, 2, 8), dtype=np.float32),
    ) == (False, False)
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path,
        "k_bad0d",
        1,
        [(0, c_bad_pf)],
        cfg,
        motif_k=1,
        need_pooled=True,
        pooled_slice_fn=lambda _i: np.array(1.0, dtype=np.float32),
    ) == (False, False)

    # Zero-step leading chart followed by non-empty chart fetches slice once.
    c_lead = _build_songs(tmp_path / "sub_lead", 1)[0]
    seen_calls: list[int] = []

    def _once_slice(idx: int) -> np.ndarray:
        seen_calls.append(idx)
        return np.ones((6, 2, 8), dtype=np.float32)

    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path,
        "k_zlead",
        1,
        [(0, c_zero), (1, c_lead)],
        cfg,
        motif_k=1,
        need_pooled=True,
        pooled_slice_fn=_once_slice,
    ) == (False, False)
    assert seen_calls == [1]

    # Second chart reading from _ddcl_mert_pooled_cache while first used pooled_slice_fn.
    c_ram2 = _build_songs(tmp_path / "sub_ram2", 1)[0]
    c_ram2._ddcl_mert_pooled_cache = (
        cfg.audio_radius,
        np.ones((6, 2, 8), dtype=np.float32),
    )
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path,
        "k_mix",
        1,
        [(0, c_lead), (1, c_ram2)],
        cfg,
        motif_k=1,
        need_pooled=True,
        pooled_slice_fn=_once_slice,
    ) == (False, False)

    # Missing slice on second chart aborts cleanly and leaves no temp/shard file.
    c_m2_a = _build_songs(tmp_path / "sub_m2a", 1)[0]
    c_m2_b = _build_songs(tmp_path / "sub_m2b", 1)[0]
    assert aux_checkpoint.flush_checkpoint_shard(
        tmp_path,
        "k_miss2",
        1,
        [(0, c_m2_a), (1, c_m2_b)],
        cfg,
        motif_k=1,
        need_pooled=True,
        pooled_slice_fn=lambda i: (
            np.ones((6, 2, 8), dtype=np.float32) if i == 0 else None
        ),
    ) == (False, False)
    assert not list(tmp_path.glob("k_miss2.__ckpt_*"))

    # Low disk free space and disk_usage OSError warn and skip pooled mini-shard cleanly.
    with (
        mock.patch.object(
            aux_checkpoint.shutil,
            "disk_usage",
            return_value=types.SimpleNamespace(free=1024),
            autospec=True,
        ),
        pytest.warns(RuntimeWarning, match="skipping pooled mini-shard"),
    ):
        assert aux_checkpoint.flush_checkpoint_shard(
            tmp_path, "k_low", 1, [(0, charts[0])], cfg, motif_k=1, need_pooled=True
        ) == (False, False)
    with (
        mock.patch.object(
            aux_checkpoint.shutil,
            "disk_usage",
            side_effect=OSError("statvfs"),
            autospec=True,
        ),
        pytest.warns(RuntimeWarning, match="skipping pooled mini-shard"),
    ):
        assert aux_checkpoint.flush_checkpoint_shard(
            tmp_path, "k_err", 1, [(0, charts[0])], cfg, motif_k=1, need_pooled=True
        ) == (False, False)


def test_aux_warmup_checkpoint_crash_resume_bit_exact_parity(
    tmp_path: pathlib.Path,
) -> None:
    data_root = tmp_path / "data"
    cache_base = tmp_path / "cache_base"
    cache_res = tmp_path / "cache_res"
    cfg = _make_dataset_cfg(data_root)

    # 1. Uninterrupted reference build.
    base_charts = _build_songs(data_root, 5)
    with mock.patch.dict(
        "os.environ",
        {
            aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_base),
            aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "0",
        },
    ):
        aux_features.precompute_selection_aux(
            base_charts, cfg, include_ddcl_mert_pooled=True, num_workers=1
        )

    # 2. Interrupted build: flush after 2 songs, crash loading song_4.
    crash_loads: dict[str, int] = {}
    crash_charts = _build_songs(
        data_root, 5, load_counter=crash_loads, write_assets=False
    )

    def _boom_loader() -> np.ndarray:
        raise RuntimeError("simulated warmup crash")

    crash_charts[4]._song_audio_loader = _boom_loader
    with (
        mock.patch.dict(
            "os.environ",
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_res),
                aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "2",
            },
        ),
        pytest.raises(RuntimeError, match="simulated warmup crash"),
    ):
        aux_features.precompute_selection_aux(
            crash_charts, cfg, include_ddcl_mert_pooled=True, num_workers=1
        )
    ckpts = list(cache_res.glob("*.__ckpt_*.core.npz"))
    assert len(ckpts) == 2
    assert len(list(cache_res.glob("*.__ckpt_*.pooled.npy"))) == 2

    # 3. Resume: must reuse songs 0..3 via Mode-B shards, warm ONLY song_4, and clean up!
    res_loads: dict[str, int] = {}
    res_charts = _build_songs(data_root, 5, load_counter=res_loads, write_assets=False)
    with mock.patch.dict(
        "os.environ",
        {
            aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_res),
            aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "2",
        },
    ):
        aux_features.precompute_selection_aux(
            res_charts, cfg, include_ddcl_mert_pooled=True, num_workers=1
        )
    # Only song_4 needed raw audio loading!
    assert list(res_loads.keys()) == ["pack/song_4"]
    assert not list(cache_res.glob("*.__ckpt_*"))

    # Bit-exact parity vs uninterrupted build on every chart artifact.
    for b_ch, r_ch in zip(base_charts, res_charts, strict=True):
        np.testing.assert_array_equal(
            b_ch._mert_accent_cache[1], r_ch._mert_accent_cache[1]
        )
        np.testing.assert_array_equal(
            b_ch._sustain_to_next_cache[1], r_ch._sustain_to_next_cache[1]
        )
        np.testing.assert_array_equal(
            b_ch._local_audio_sim_cache[1], r_ch._local_audio_sim_cache[1]
        )
        np.testing.assert_array_equal(
            b_ch._ddcl_mert_pooled_cache[1], r_ch._ddcl_mert_pooled_cache[1]
        )


def test_aux_warmup_checkpoint_streaming_writer_and_threaded(
    tmp_path: pathlib.Path,
) -> None:
    data_root = tmp_path / "data"
    cache_dir = tmp_path / "cache_stream"
    cache_dir.mkdir()
    cfg = _make_dataset_cfg(data_root)
    charts = _build_songs(data_root, 3)

    # Direct read_chart coverage in StreamingPooledWriter.
    with aux_pooled_stream.StreamingPooledWriter(
        cache_dir, "streamkey", charts, cfg, force_mmap_pooled=True
    ) as writer:
        assert writer.read_chart(0) is None
        sample = np.arange(6 * 2 * 8, dtype=np.float32).reshape(6, 2, 8)
        with mock.patch.object(
            aux_pooled_stream.shutil,
            "disk_usage",
            return_value=types.SimpleNamespace(free=20 * 1024**3),
            autospec=True,
        ):
            writer.write_chart(0, sample)
        assert writer.is_streaming
        got = writer.read_chart(0)
        assert got is not None
        np.testing.assert_array_equal(got, sample)
        assert writer.read_chart(1) is None

    # Threaded warmup flushes mini-shard and cleans up after commit.
    with mock.patch.dict(
        "os.environ",
        {
            aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_dir),
            aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "1",
        },
    ):
        aux_features.precompute_selection_aux(
            charts, cfg, include_ddcl_mert_pooled=True, num_workers=2
        )
    assert not list(cache_dir.glob("*.__ckpt_*"))
    assert len(list(cache_dir.glob("*.core.npz"))) == 1
    assert len(list(cache_dir.glob("*.pooled.npy"))) == 1

    # Flush failure disables incremental checkpoints after a single warning.
    cache_fail = tmp_path / "cache_fail"
    fail_charts = _build_songs(data_root, 3, write_assets=False)
    with (
        mock.patch.dict(
            "os.environ",
            {
                aux_disk_cache.AUX_CACHE_ENV_VAR: str(cache_fail),
                aux_checkpoint.AUX_CHECKPOINT_EVERY_SONGS_ENV_VAR: "1",
            },
        ),
        mock.patch.object(
            aux_checkpoint,
            "flush_checkpoint_shard",
            return_value=(False, False),
            autospec=True,
        ) as mock_flush,
        pytest.warns(RuntimeWarning, match="disabling incremental checkpoints"),
    ):
        aux_features.precompute_selection_aux(
            fail_charts, cfg, include_ddcl_mert_pooled=True, num_workers=1
        )
    assert mock_flush.call_count == 1
