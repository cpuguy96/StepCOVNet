from __future__ import annotations

import contextlib
import pathlib
import tempfile
import types
import warnings
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.slot48 import dataset_cache as ddcl_dataset_cache
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.slot48 import eval as slot48_eval
from stepcovnet.stage1 import config, constants
from stepcovnet.stage1.evaluation import forward, predict, shared_prefix, song_cache
from stepcovnet.stage1.evaluation import slot48 as s1_slot48
from stepcovnet.stage1.trainers import cuda_prefetch, loop


def _ref_sweep(
    pred_all: np.ndarray,
    tgt_all: np.ndarray,
    threshold: float,
    thresholds: tuple[float, ...],
) -> tuple[slot48_eval.Slot48Counts, float, float]:
    pf = np.asarray(pred_all, dtype=np.float64)
    tb = np.asarray(tgt_all, dtype=np.float64) >= 0.5
    n_pos = int(np.count_nonzero(tb))
    cp = slot48_eval._counts_from_bool(pf >= float(threshold), tb, n_pos)
    best_th = float(threshold)
    best_f1 = cp.f_score
    for tau in thresholds:
        sc = slot48_eval._counts_from_bool(pf >= float(tau), tb, n_pos).f_score
        if sc > best_f1:
            best_f1 = sc
            best_th = float(tau)
    return cp, best_f1, best_th


def test_sweep_slot_counts_exact_parity_dtypes_and_nan() -> None:
    rng = np.random.default_rng(7)
    thresholds = (0.1, 0.3, 0.5, 0.7, 0.9)
    tgt = (rng.random((200, 48)) < 0.05).astype(np.float32)

    # float32 with exact nextafter boundary (0.3 rounds down in float32)
    pred_f32 = rng.random((200, 48), dtype=np.float32)
    pred_f32[0, 0] = np.float32(0.3)
    pred_f32[0, 1] = np.nextafter(np.float32(0.3), np.float32(np.inf))
    pred_f32[1, 0] = np.nan
    tgt[1, 0] = 1.0
    assert slot48_eval.sweep_slot_counts(
        pred_f32, tgt, threshold=0.3, thresholds=thresholds
    ) == _ref_sweep(pred_f32, tgt, 0.3, thresholds)

    # float16 converts cleanly via float64 path
    pred_f16 = pred_f32.astype(np.float16)
    assert slot48_eval.sweep_slot_counts(
        pred_f16, tgt, threshold=0.5, thresholds=thresholds
    ) == _ref_sweep(pred_f16, tgt, 0.5, thresholds)

    # float64 exact parity
    pred_f64 = np.where(np.isnan(pred_f32), 0.25, pred_f32).astype(np.float64)
    assert slot48_eval.sweep_slot_counts(
        pred_f64, tgt, threshold=0.5, thresholds=thresholds
    ) == _ref_sweep(pred_f64, tgt, 0.5, thresholds)

    # score_slot48_predictions with threshold_primary outside (0, 1]
    rep = slot48_eval.score_slot48_predictions(
        [pred_f64], [tgt], seed=3, threshold_primary=1.5
    )
    assert rep.counts_at_05.true_positives == 0
    assert rep.null_f1_at_05 == 0.0


def test_binary_auroc_large_imbalanced_both_polarities_and_ties() -> None:
    rng = np.random.default_rng(11)
    n = 70000

    # pos_is_small=True with overlap, ties, below-min, above-max
    y_pos_small = np.zeros(n, dtype=np.bool_)
    y_pos_small[:200] = True
    s_overlap = rng.random(n, dtype=np.float32)
    s_overlap[:50] = 0.5
    s_overlap[200:250] = 0.5
    s_overlap[:100] = np.clip(s_overlap[:100] + 0.35, 0.2, 0.9)
    ref_ps = s1_slot48._binary_auroc_argsort(s_overlap, y_pos_small, 200, n - 200)
    got_ps = s1_slot48._binary_auroc(s_overlap, y_pos_small)
    assert got_ps == pytest.approx(ref_ps, abs=1e-12)

    # pos_is_small=False with zero overlap (mid_mask all False)
    y_neg_small = ~y_pos_small
    s_sep = np.where(y_neg_small, 0.9, 0.1).astype(np.float32)
    assert s1_slot48._binary_auroc(s_sep, y_neg_small) == 1.0

    # pos_is_small=False with partial overlap & ties
    s_neg_ov = rng.random(n, dtype=np.float32)
    s_neg_ov[:50] = 0.4
    s_neg_ov[200:250] = 0.4
    ref_ns = s1_slot48._binary_auroc_argsort(s_neg_ov, y_neg_small, n - 200, 200)
    got_ns = s1_slot48._binary_auroc(s_neg_ov, y_neg_small)
    assert got_ns == pytest.approx(ref_ns, abs=1e-12)

    # Tiny array uses direct argsort path
    y_tiny = np.array([False, True, False, True])
    s_tiny = np.array([0.1, 0.4, 0.4, 0.9], dtype=np.float32)
    assert s1_slot48._binary_auroc(s_tiny, y_tiny) == pytest.approx(0.875)


def test_song_eval_tensor_cache_reuse_readonly_and_cuda_branches() -> None:
    audio_ro = np.arange(10 * 4 * 2, dtype=np.float16).reshape(10, 4, 2)
    audio_ro.setflags(write=False)
    tr_shared = np.ones((10, 4, 3), dtype=np.float32)
    tr_shared.setflags(write=False)
    act_unique = np.full((8, 4, 2), 2.0, dtype=np.float32)
    sb_shared = np.full((10, 2), 0.5, dtype=np.float32)

    c0 = ddcl_datasets.DdclChart(
        song_key="s/a",
        difficulty="easy",
        meter=4,
        beat_audio=audio_ro[:8],
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
        transient_features=tr_shared[:8],
        beat_activations=act_unique,
        struct_bar=sb_shared[:8],
    )
    c1 = ddcl_datasets.DdclChart(
        song_key="s/a",
        difficulty="hard",
        meter=10,
        beat_audio=audio_ro[:10],
        stream=np.full((10, 2), 120.0, dtype=np.float32),
        slots=np.zeros((10, 48), dtype=np.float32),
        memlen=0,
        transient_features=tr_shared[:10],
        beat_activations=None,
        struct_bar=sb_shared[:10],
    )

    # Build a chart belonging to the same song group via shared lazy loader identity
    def _loader(nb: int) -> np.ndarray:
        return audio_ro[:nb]

    lc0 = ddcl_datasets.DdclChart(
        song_key="s/lazy",
        difficulty="easy",
        meter=4,
        beat_audio=np.empty(0, dtype=np.float16),
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
        transient_features=tr_shared[:8],
        beat_activations=act_unique,
        struct_bar=sb_shared[:8],
        _beat_audio_loader=(lambda _fn=_loader, _nb=8: _fn(_nb)),
    )
    lc1 = ddcl_datasets.DdclChart(
        song_key="s/lazy",
        difficulty="hard",
        meter=10,
        beat_audio=np.empty(0, dtype=np.float16),
        stream=np.full((10, 2), 120.0, dtype=np.float32),
        slots=np.zeros((10, 48), dtype=np.float32),
        memlen=0,
        transient_features=tr_shared[:10],
        beat_activations=None,
        struct_bar=sb_shared[:10],
        _beat_audio_loader=(lambda _fn=_loader, _nb=10: _fn(_nb)),
    )
    solo = ddcl_datasets.DdclChart(
        song_key="s/solo",
        difficulty="easy",
        meter=3,
        beat_audio=np.zeros((4, 4, 2), dtype=np.float16),
        stream=np.full((4, 2), 120.0, dtype=np.float32),
        slots=np.zeros((4, 48), dtype=np.float32),
        memlen=0,
    )

    cache = shared_prefix.SongEvalTensorCache(
        [lc0, lc1, solo],
        max_beats=10,
        target_device=torch.device("cpu"),
        amp_dtype=None,
    )
    assert cache.is_shared_audio(lc0)
    assert not cache.is_shared_audio(solo)
    assert (
        cache.pack_single_chart_inputs(
            solo, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_METER
        )
        is None
    )

    # Cover lazy loader with no __defaults__, density diff_src, and shorter sidecar
    def _no_def_loader() -> np.ndarray:
        return audio_ro[:8]

    nd0 = ddcl_datasets.DdclChart(
        song_key="s/nd",
        difficulty="easy",
        meter=4,
        beat_audio=np.empty(0, dtype=np.float16),
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.ones((8, 48), dtype=np.float32),
        memlen=0,
        transient_features=tr_shared[:8],
        _beat_audio_loader=_no_def_loader,
    )
    nd1 = ddcl_datasets.DdclChart(
        song_key="s/nd",
        difficulty="hard",
        meter=8,
        beat_audio=np.empty(0, dtype=np.float16),
        stream=np.full((6, 2), 120.0, dtype=np.float32),
        slots=np.zeros((6, 48), dtype=np.float32),
        memlen=0,
        transient_features=tr_shared[:6],
        _beat_audio_loader=_no_def_loader,
    )
    nd_cache = shared_prefix.SongEvalTensorCache(
        [nd0, nd1],
        max_beats=10,
        target_device=torch.device("cpu"),
        amp_dtype=None,
    )
    nd_inp, _ = nd_cache.pack_single_chart_inputs(
        nd0, padded_len=8, diff_src=constants.DIFFICULTY_SOURCE_DENSITY
    )  # type: ignore[misc]
    assert float(nd_inp["difficulty"].item()) == pytest.approx(48.0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inp0, mask0 = cache.pack_single_chart_inputs(
            lc0, padded_len=10, diff_src=constants.DIFFICULTY_SOURCE_METER
        )  # type: ignore[misc]
        inp1, mask1 = cache.pack_single_chart_inputs(
            lc1, padded_len=10, diff_src=constants.DIFFICULTY_SOURCE_METER
        )  # type: ignore[misc]
    assert not [w for w in caught if "not writable" in str(w.message)]
    assert inp0["audio"].shape == (1, 10, 4, 2)
    assert inp0["audio"].dtype == torch.float32
    assert float(inp0["audio"][0, 8:].abs().sum().item()) == 0.0
    assert float(mask0.sum().item()) == 8.0
    assert float(mask1.sum().item()) == 10.0
    assert "beat_act" in inp0 and "beat_act" not in inp1
    assert "transient" in inp0 and "struct_bar" in inp0

    # Zero-usable guard on _pad_or_slice_device_tensor and pack_single_chart_inputs
    zero_ch = ddcl_datasets.DdclChart(
        song_key="s/lazy",
        difficulty="nov",
        meter=1,
        beat_audio=np.empty(0, dtype=np.float16),
        stream=np.zeros((0, 2), dtype=np.float32),
        slots=np.zeros((0, 48), dtype=np.float32),
        memlen=0,
        beat_activations=np.zeros((0, 4, 2), dtype=np.float32),
        _beat_audio_loader=(lambda _fn=_loader, _nb=0: _fn(_nb)),
    )
    z_cache = shared_prefix.SongEvalTensorCache(
        [zero_ch, lc0],
        max_beats=10,
        target_device=torch.device("cpu"),
        amp_dtype=None,
    )
    z_inp, z_mask = z_cache.pack_single_chart_inputs(
        zero_ch, padded_len=4, diff_src=constants.DIFFICULTY_SOURCE_METER
    )  # type: ignore[misc]
    assert float(z_mask.sum().item()) == 0.0
    assert float(z_inp["audio"].abs().sum().item()) == 0.0

    # Verify refcount release drops tensors when last chart completes
    cache.release_charts([lc0])
    assert len(cache._audio_tensors) == 1
    cache.release_charts([lc1, solo])
    assert len(cache._audio_tensors) == 0
    assert len(cache._sidecar_tensors) == 0
    cache.clear()

    # Exercise CUDA read-only upload & dtype widening/matching branches without a GPU
    fake_cuda_cache = shared_prefix.SongEvalTensorCache(
        [c0, c1],
        max_beats=10,
        target_device=torch.device("cuda"),
        amp_dtype=torch.bfloat16,
    )

    orig_to = torch.Tensor.to

    def _fake_to(self_t: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        dtype = kwargs.get("dtype")
        return self_t.clone() if dtype is None else orig_to(self_t, dtype=dtype)

    with mock.patch.object(torch.Tensor, "to", new=_fake_to):
        w_out = fake_cuda_cache._upload_tensor(audio_ro, desired_dtype=torch.bfloat16)
        assert w_out.dtype == torch.bfloat16
        eq_out = fake_cuda_cache._upload_tensor(
            audio_ro.astype(np.float32), desired_dtype=torch.float32
        )
        assert eq_out.dtype == torch.float32
        n_out = fake_cuda_cache._upload_tensor(
            np.zeros((2, 2), dtype=np.float32), desired_dtype=torch.float16
        )
        assert n_out.dtype == torch.float16


def test_predict_shared_audio_different_n_beats_and_parallel_prefetch() -> None:
    class _ToyPrefixModel(nn.Module):
        difficulty_source = constants.DIFFICULTY_SOURCE_METER

        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(2, 48)

        def encode_audio_prefix(
            self, inputs: dict[str, torch.Tensor]
        ) -> dict[str, torch.Tensor]:
            audio = inputs["audio"]
            return {
                "h": audio.mean(dim=2),
                "beat_mask": inputs["beat_mask"],
                "audio_nonzero": audio.abs().amax(dim=(2, 3)) > 0,
            }

        def forward_from_audio_prefix(
            self,
            prefix: dict[str, torch.Tensor],
            *,
            bpm: torch.Tensor,
            difficulty: torch.Tensor,
            draft_probs: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, None]:
            del bpm, draft_probs
            h = prefix["h"].expand(difficulty.shape[0], -1, -1)
            return self.proj(h) + difficulty.unsqueeze(-1) * 0.01, None

        def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
            logits, _ = self.forward_from_audio_prefix(
                self.encode_audio_prefix(inputs),
                bpm=inputs["bpm"],
                difficulty=inputs["difficulty"],
            )
            return torch.sigmoid(logits)

    model = _ToyPrefixModel().eval()
    rng = np.random.default_rng(19)
    with tempfile.TemporaryDirectory() as td:
        cache = ddcl_dataset_cache.LazyMertBeatCache(max_songs=4)
        charts: list[ddcl_datasets.DdclChart] = []
        load_counts: dict[str, int] = {}
        for s in range(3):
            arr = rng.standard_normal((12, 4, 2)).astype(np.float16)
            p = pathlib.Path(td) / f"s{s}.npy"
            np.save(p, arr)

            def _make_loader(sk: str, path: pathlib.Path):
                def _load() -> np.ndarray:
                    load_counts[sk] = load_counts.get(sk, 0) + 1
                    return np.load(path, mmap_mode="r", allow_pickle=False)

                def _pref(n_beats_req: int) -> np.ndarray:
                    return cache.get_or_load(sk, _load)[:n_beats_req]

                _pref._lazy_cache = cache  # type: ignore[attr-defined]
                _pref._lazy_song_key = sk  # type: ignore[attr-defined]
                _pref._lazy_ssd_path = path  # type: ignore[attr-defined]
                _pref._lazy_source_paths = (path,)  # type: ignore[attr-defined]
                return _pref

            ldr = _make_loader(f"s{s}", p)
            # Same-bucket differing n_beats (8, 8, 10) for song 0; singletons otherwise
            deltas = (8, 8, 10) if s == 0 else (8,)
            for d, nb in enumerate(deltas):
                charts.append(
                    ddcl_datasets.DdclChart(
                        song_key=f"s{s}",
                        difficulty=f"d{d}",
                        meter=4 + d * 3,
                        beat_audio=np.empty(0, dtype=np.float16),
                        stream=np.full((nb, 2), 120.0, dtype=np.float32),
                        slots=np.zeros((nb, 48), dtype=np.float32),
                        memlen=0,
                        _beat_audio_loader=(lambda _fn=ldr, _nb=nb: _fn(_nb)),
                    )
                )

        # Force 2 blocks so parallel per-song prefetch runs
        with mock.patch.object(
            shared_prefix,
            "warm_eval_charts",
            wraps=shared_prefix.warm_eval_charts,
            autospec=True,
        ) as spy_warm:
            preds, _, _ = predict.predict_charts_slots_and_holds(
                model,
                charts,
                max_beats=64,
                device=torch.device("cpu"),
                batch_size=2,
            )
            assert spy_warm.call_count >= 1
        assert all(v == 1 for v in load_counts.values())

        for i, ch in enumerate(charts):
            inp, _, msk = predict.datasets.pack_charts_tensors(
                [ch], max_beats=64, difficulty_source=constants.DIFFICULTY_SOURCE_METER
            )
            tinp = forward.prepare_eval_tensor_inputs(inp, torch.device("cpu"), None)
            with torch.inference_mode():
                ref = model(tinp)[0, : int(msk[0].sum().item())].numpy()
            np.testing.assert_allclose(preds[i], ref, atol=1e-6)


def test_loop_tight_dual_ssl_48f_and_epoch1_empty_cache(tmp_path: pathlib.Path) -> None:
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path=str(tmp_path / "idx.json"),
            data_root=str(tmp_path),
            batch_size=2,
            max_beats=64,
            audio_feature_type="mert",
            n_frames_per_beat=48,
            mert_cache_suffix=".omar_rq.npy",
            secondary_mert_cache_suffix=".muq.npy",
            lazy_mert_cache_size=16,
        ),
        model=config.ItgptModelConfig(d_model=16, n_heads=2, n_enc_layers=1),
        run=config.ItgptRunConfig(
            epoch=4,
            steps_per_epoch=1,
            validation_steps=1,
            eval_slot_f1_every=2,
            backup_every_epochs=0,
            use_ema=False,
            model_output_dir=str(tmp_path / "out"),
            model_name="m",
        ),
    )
    dummy_chart = ddcl_datasets.DdclChart(
        song_key="p/s",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros((8, 48, 8), dtype=np.float16),
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
    )
    dummy_chart._secondary_feature_dim = 4  # type: ignore[attr-defined]
    dummy_chart._primary_n_mert_layers = 1  # type: ignore[attr-defined]
    dummy_chart._ssl_feature_dim = 8  # type: ignore[attr-defined]

    class _TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward_logits(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.zeros(
                (inp["audio"].shape[0], inp["audio"].shape[1], 48),
                dtype=torch.float32,
            )

        def forward_with_aux(self, inp: dict[str, torch.Tensor]):
            return self.forward_logits(inp), None

    seen_val_bs: list[int] = []

    def _fake_eval_f1(**kw):
        seen_val_bs.append(int(kw["val_eval_batch_size"]))
        return (" val_slot_f1=0.5000(0.5000)", 0.5, 2, 0, False)

    fake_batch = (
        {"audio": torch.zeros((1, 8, 48, 8), dtype=torch.float16)},
        torch.zeros((1, 8, 48), dtype=torch.float32),
        torch.ones((1, 8), dtype=torch.float32),
    )
    patches = [
        mock.patch.object(
            loop.pc,
            "load_train_val_splits",
            return_value=([dummy_chart], [dummy_chart]),
            autospec=True,
        ),
        mock.patch.object(
            loop.pc, "open_summary_writer", return_value=None, autospec=True
        ),
        mock.patch.object(
            loop.datasets, "build_dataloader", return_value=[fake_batch], autospec=True
        ),
        mock.patch(
            "stepcovnet.stage1.trainers.build_model",
            return_value=_TinyModel(),
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.trainers.build_optimizer",
            side_effect=lambda m, r: torch.optim.SGD(m.parameters(), lr=1e-3),
            autospec=True,
        ),
        mock.patch.object(
            loop.step_exec,
            "run_train_epoch",
            return_value=(0.1, 1, 0.0, 0.1, None, None),
            autospec=True,
        ),
        mock.patch.object(
            loop.eval_hooks, "run_val_loss_pass", return_value=0.1, autospec=True
        ),
        mock.patch.object(
            loop.eval_hooks,
            "save_epoch_loss_checkpoints",
            return_value=0.1,
            autospec=True,
        ),
        mock.patch.object(
            loop.eval_hooks,
            "evaluate_and_save_slot_f1",
            side_effect=_fake_eval_f1,
            autospec=True,
        ),
        mock.patch.object(loop.eval_hooks, "evaluate_final_checkpoints", autospec=True),
        mock.patch.object(loop.eval_hooks, "log_epoch_diagnostics", autospec=True),
        mock.patch.object(loop.checkpoints, "save_checkpoint", autospec=True),
        mock.patch.object(
            loop.runtime,
            "resolve_device",
            return_value=torch.device("cuda"),
            autospec=True,
        ),
        mock.patch.object(
            loop.runtime,
            "configure_cuda_performance",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            loop.runtime, "resolve_amp_dtype", return_value=None, autospec=True
        ),
        mock.patch.object(
            cuda_prefetch,
            "should_use_cuda_async_prefetch",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(total_memory=int(14.56 * 1024**3)),
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda,
            "memory_reserved",
            return_value=int(4.0 * 1024**3),
            autospec=True,
        ),
        mock.patch.object(
            torch.nn.Module,
            "to",
            side_effect=lambda self_m, *a, **kw: self_m,
            autospec=True,
        ),
        mock.patch.object(loop.runtime, "prepare_model_for_tpu", autospec=True),
        mock.patch.object(
            loop.model_builder,
            "resolve_train_num_workers",
            return_value=0,
            autospec=True,
        ),
        mock.patch.object(
            loop.model_builder,
            "resolve_train_pin_memory",
            return_value=False,
            autospec=True,
        ),
    ]
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        mock_empty = stack.enter_context(
            mock.patch.object(torch.cuda, "empty_cache", autospec=True)
        )
        mock_reset_peak = stack.enter_context(
            mock.patch.object(torch.cuda, "reset_peak_memory_stats", autospec=True)
        )
        loop.train_placement(exp)

    # T4 Dual-SSL 48f batches inference_mode eval at 3, empties cache at Ep 1
    # boundary, and resets peak VRAM stats once after logging diagnostics so
    # Ep 2+ [perf-steady] doesn't latch Ep 1's TorchInductor compile spike.
    assert seen_val_bs == [3, 3]
    assert mock_empty.call_count >= 3
    mock_reset_peak.assert_called_once_with(torch.device("cuda"))


def test_song_cache_max_beats_pad_overflow_and_closure_identity() -> None:
    arr = np.ones((120, 4, 8), dtype=np.float32)
    c1 = ddcl_datasets.DdclChart(
        song_key="pack/s",
        difficulty="easy",
        meter=4,
        beat_audio=arr,
        stream=np.full((120, 2), 120.0, dtype=np.float32),
        slots=np.zeros((120, 48), dtype=np.float32),
        memlen=0,
    )
    c2 = ddcl_datasets.DdclChart(
        song_key="pack/s",
        difficulty="hard",
        meter=8,
        beat_audio=arr,
        stream=np.full((120, 2), 120.0, dtype=np.float32),
        slots=np.zeros((120, 48), dtype=np.float32),
        memlen=0,
    )
    cache = song_cache.SongEvalTensorCache(
        [c1, c2],
        max_beats=100,
        target_device=torch.device("cpu"),
        amp_dtype=None,
    )
    # When pad_length rounds up past max_beats (e.g. max_beats=100 -> bucket 128),
    # pack_single_chart_inputs must return None cleanly instead of raising RuntimeError.
    assert cache.pack_single_chart_inputs(c1, padded_len=128, diff_src="meter") is None

    # Distinct no-__defaults__ lazy closures with identical song_key/offset_sec must not collide.
    lc1 = ddcl_datasets.DdclChart(
        song_key="pack/same",
        difficulty="easy",
        meter=4,
        beat_audio=np.empty((0, 4, 8), dtype=np.float32),
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
        _beat_audio_loader=lambda: np.ones((8, 4, 8), dtype=np.float32),
    )
    lc2 = ddcl_datasets.DdclChart(
        song_key="pack/same",
        difficulty="hard",
        meter=8,
        beat_audio=np.empty((0, 4, 8), dtype=np.float32),
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
        _beat_audio_loader=lambda: np.full((8, 4, 8), 9.0, dtype=np.float32),
    )
    assert song_cache.chart_audio_identity(lc1) != song_cache.chart_audio_identity(lc2)
    assert shared_prefix.chart_audio_identity(lc1) == song_cache.chart_audio_identity(
        lc1
    )

    # Exercise score_bucket_chunk shared-prefix song_tensor_cache reuse path (line 545).
    small_arr = np.ones((8, 4, 8), dtype=np.float32)
    s1 = ddcl_datasets.DdclChart(
        song_key="pack/tiny",
        difficulty="easy",
        meter=4,
        beat_audio=small_arr,
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
    )
    s2 = ddcl_datasets.DdclChart(
        song_key="pack/tiny",
        difficulty="hard",
        meter=8,
        beat_audio=small_arr,
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
    )
    scache = song_cache.SongEvalTensorCache(
        [s1, s2],
        max_beats=64,
        target_device=torch.device("cpu"),
        amp_dtype=None,
    )

    class _PrefixModel(nn.Module):
        def encode_audio_prefix(
            self, inp: dict[str, torch.Tensor]
        ) -> dict[str, torch.Tensor]:
            return {
                "feat": inp["audio"].mean(dim=(-1, -2), keepdim=True),
                "audio_nonzero": inp["audio"].abs().sum(dim=(-1, -2)) > 0,
            }

        def forward_from_audio_prefix(
            self,
            prefix: dict[str, torch.Tensor],
            *,
            bpm: torch.Tensor,
            difficulty: torch.Tensor,
            draft_probs: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
            del difficulty, draft_probs
            logits = torch.zeros(
                (bpm.shape[0], prefix["feat"].shape[1], 48), dtype=torch.float32
            )
            return logits, None

    mask_out, probs_out, *_ = shared_prefix.score_bucket_chunk(
        _PrefixModel(),
        [s1, s2],
        max_beats=64,
        padded_len=8,
        diff_src="meter",
        target_device=torch.device("cpu"),
        amp_dtype=None,
        need_aux=False,
        forward_aux_fn=None,
        has_hold=False,
        resolved_hold_fn=None,
        want_trans_probs=False,
        want_subslot_offsets=False,
        want_card_logits=False,
        want_hold_dur_logits=False,
        blend_w=0.0,
        blend_temp=1.0,
        vocab_patterns=None,
        sc_passes=1,
        sc_mask_ratio=0.0,
        sc_blend=0.0,
        song_tensor_cache=scache,
    )
    assert mask_out.shape == (2, 8) and probs_out.shape == (2, 8, 48)


def test_binary_auroc_nan_parity_large_array() -> None:
    rng = np.random.default_rng(17)
    n = 70_000
    scores = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    y = np.zeros(n, dtype=np.bool_)
    y[:500] = True
    # NaN in majority (large) class.
    scores_large_nan = scores.copy()
    scores_large_nan[1000] = np.nan
    got1 = s1_slot48._binary_auroc(scores_large_nan, y)
    ref1 = s1_slot48._binary_auroc_argsort(scores_large_nan, y, 500, n - 500)
    assert np.isclose(got1, ref1, rtol=0.0, atol=1e-12)
    # NaN in minority (small) class falls back to exact argsort parity.
    scores_small_nan = scores.copy()
    scores_small_nan[5] = np.nan
    got2 = s1_slot48._binary_auroc(scores_small_nan, y)
    ref2 = s1_slot48._binary_auroc_argsort(scores_small_nan, y, 500, n - 500)
    assert np.isclose(got2, ref2, rtol=0.0, atol=1e-12)
