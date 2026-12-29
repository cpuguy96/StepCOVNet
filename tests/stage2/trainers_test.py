from __future__ import annotations

import io
import os
import pathlib
import types
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, constants, datasets, trainers
from stepcovnet.stage2.datasets import aux_disk_cache


def _tiny_chart(n_steps: int = 8) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="final_data/t",
        difficulty="hard",
        meter=8,
        bpm=120.0,
        density=2.0,
        times_sec=np.arange(n_steps, dtype=np.float64) * 0.5,
        beats=np.arange(n_steps, dtype=np.float64),
        arrow_codes=np.array([1, 4, 16, 64] * (n_steps // 4), dtype=np.int64),
        delta_beat_prev=np.full(n_steps, 0.5, dtype=np.float32),
        delta_beat_next=np.full(n_steps, 0.5, dtype=np.float32),
        beat_phase=np.zeros(n_steps, dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


def test_trainers_empty_val_clipnorm_zero_and_table_prewarm(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ch = _tiny_chart(8)
    exp = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            batch_size=2,
            context_len=4,
            mirror_augment=False,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
            jump_history_dropout_prob=0.1,
            hold_history_dropout_prob=0.1,
        ),
        run=config.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            clipnorm=0.0,
            use_ema=False,
            model_output_dir=str(tmp_path / "run1"),
        ),
    )
    with mock.patch.object(
        datasets,
        "load_selection_split",
        side_effect=[[ch], []],
        autospec=True,
    ):
        summary = trainers.train_selection(exp, device="cpu", precision="fp32")
    assert summary["epochs_completed"] == 1

    capsys.readouterr()
    # Resume with use_ema=False skips EMA state loading and shifts steady_ep to start_epoch + 2.
    exp_res = config.SelectionExperimentConfig(
        dataset=exp.dataset,
        model=exp.model,
        run=config.SelectionRunConfig(
            epoch=3,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            clipnorm=0.0,
            use_ema=False,
            resume=True,
            model_output_dir=str(tmp_path / "run1"),
        ),
    )
    with mock.patch.object(
        datasets,
        "load_selection_split",
        side_effect=[[ch], []],
        autospec=True,
    ):
        summary_r = trainers.train_selection(exp_res, device="cpu", precision="fp32")
    assert summary_r["epochs_completed"] == 3
    resumed_out = capsys.readouterr().out
    assert "[perf-steady] ep=2" not in resumed_out
    assert "[perf-steady] ep=3" in resumed_out


def test_trainers_3d_motif_dropout_and_scaler_and_tpu_cast_paths(
    tmp_path: pathlib.Path,
) -> None:
    ch = _tiny_chart(8)
    # 1) 3D motif_cand_feats dropout branch + simulated fp16 CUDA GradScaler branch.
    exp_fp16 = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            batch_size=2,
            context_len=4,
            use_motif_input=True,
            motif_dropout_prob=0.5,
            mirror_augment=False,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_DDC,
            lstm_units=8,
            lstm_layers=1,
        ),
        run=config.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            mixed_precision=True,
            clipnorm=1.0,
            use_ema=False,
            model_output_dir=str(tmp_path / "run_fp16"),
        ),
    )
    fake_batch = {
        "prev_tokens": torch.zeros((2, 4), dtype=torch.long),
        "aux": torch.ones((2, 4, exp_fp16.dataset.aux_dim), dtype=torch.float32),
        "targets": torch.zeros((2, 4), dtype=torch.long),
        "motif_cand_feats": torch.ones((2, 2, 4), dtype=torch.float32),
        "motif_cand_targets": torch.zeros((2, 2, 4), dtype=torch.long),
        "motif_cand_valid": torch.ones((2, 2), dtype=torch.bool),
    }

    class _FakeCudaDev:
        type = "cuda"

        def __str__(self) -> str:
            return "cuda:0"

    class _FakeScaler:
        def __init__(self, *_a: object, **_kw: object) -> None:
            self.stepped = False

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            return loss

        def unscale_(self, _opt: object) -> None:
            return None

        def step(self, opt: torch.optim.Optimizer) -> None:
            self.stepped = True
            opt.step()

        def update(self) -> None:
            return None

    class _TinyMdl(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def to(self, *_a: object, **_kw: object) -> _TinyMdl:
            return self

        def forward(self, *_a: object, **_kw: object) -> dict[str, torch.Tensor]:
            return {"logits": torch.zeros((2, 4, 256)) + self.w}

    import contextlib

    orig_zeros = torch.zeros
    orig_rand = torch.rand
    patches = [
        mock.patch.object(
            trainers.runtime,
            "resolve_device",
            return_value=_FakeCudaDev(),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime, "is_tpu_device", return_value=False, autospec=True
        ),
        mock.patch.object(
            trainers.runtime,
            "configure_cuda_performance",
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "resolve_amp_dtype",
            return_value=torch.float16,
            autospec=True,
        ),
        mock.patch.object(trainers.runtime, "prepare_model_for_tpu", autospec=True),
        mock.patch.object(
            trainers.runtime,
            "compile_for_device",
            side_effect=lambda m, *a, **kw: m,
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "autocast_context",
            side_effect=lambda *_a, **_kw: torch.enable_grad(),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "format_perf_meta_line",
            return_value="meta",
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "collect_epoch_perf_warnings",
            return_value=[],
            autospec=True,
        ),
        mock.patch.object(torch.amp, "GradScaler", _FakeScaler),
        mock.patch.object(
            torch.Tensor,
            "to",
            new=lambda self_t, *a, **kw: self_t,
        ),
        mock.patch.object(
            torch,
            "zeros",
            new=lambda *a, **kw: orig_zeros(
                *a, **{**kw, "device": torch.device("cpu")}
            ),
        ),
        mock.patch.object(
            torch,
            "rand",
            new=lambda *a, **kw: orig_rand(*a, **{**kw, "device": torch.device("cpu")}),
        ),
        mock.patch.object(
            datasets, "load_selection_split", side_effect=[[ch], []], autospec=True
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            trainers.models,
            "build_selection_model",
            return_value=_TinyMdl(),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "sample_sequence_batch",
            return_value={k: v.numpy() for k, v in fake_batch.items()},
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "compute_batch_losses",
            side_effect=lambda mdl, **_kw: (mdl.w.sum(), mdl.w.sum().detach()),
            autospec=True,
        ),
        mock.patch.object(trainers, "save_resume_checkpoint", autospec=True),
        mock.patch.object(
            trainers,
            "save_final_checkpoints_and_summary",
            return_value={"epochs_completed": 1},
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "run_epoch_validation_and_checkpoints",
            return_value=(False, 0.0),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "create_summary_writer",
            return_value=__import__("types").SimpleNamespace(
                add_scalar=lambda *_a, **_kw: None, close=lambda: None
            ),
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "build_adamw_optimizer",
            side_effect=lambda m, *_a: torch.optim.SGD(m.parameters(), lr=1e-3),
            autospec=True,
        ),
        mock.patch.object(torch.Tensor, "pin_memory", new=lambda self_t: self_t),
    ]
    with contextlib.ExitStack() as stack:
        for patcher in patches:
            stack.enter_context(patcher)
        res = trainers.train_selection(exp_fp16, device="cuda", precision="fp16")
    assert res["epochs_completed"] == 1

    # 2) DDCL with bf16 amp_dtype + use_scaler=True with clipnorm=0.0.
    exp_ddcl_bf16 = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            batch_size=2,
            context_len=4,
            mirror_augment=False,
        ),
        model=config.SelectionModelConfig(model_type="ddcl_convlstm"),
        run=config.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            mixed_precision=True,
            clipnorm=0.0,
            use_ema=False,
            model_output_dir=str(tmp_path / "run_ddcl_bf16"),
        ),
    )
    ddcl_batch = {
        "prev_tokens": torch.zeros((2, 4), dtype=torch.long),
        "aux": torch.ones((2, 4, exp_ddcl_bf16.dataset.aux_dim), dtype=torch.float32),
        "targets": torch.zeros((2, 4), dtype=torch.long),
        "past_audio": torch.zeros((2, 4, 2), dtype=torch.float32),
        "future_audio": torch.zeros((2, 4, 2), dtype=torch.float32),
    }
    ddcl_patches = [
        mock.patch.object(
            trainers.runtime,
            "resolve_device",
            return_value=_FakeCudaDev(),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime, "is_tpu_device", return_value=False, autospec=True
        ),
        mock.patch.object(
            trainers.runtime, "configure_cuda_performance", autospec=True
        ),
        mock.patch.object(
            trainers.runtime,
            "resolve_amp_dtype",
            return_value=torch.float16,
            autospec=True,
        ),
        mock.patch.object(trainers.runtime, "prepare_model_for_tpu", autospec=True),
        mock.patch.object(
            trainers.runtime,
            "compile_for_device",
            side_effect=lambda m, *a, **kw: m,
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "autocast_context",
            side_effect=lambda *_a, **_kw: torch.enable_grad(),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime, "format_perf_meta_line", return_value="m", autospec=True
        ),
        mock.patch.object(
            trainers.runtime,
            "collect_epoch_perf_warnings",
            return_value=[],
            autospec=True,
        ),
        mock.patch.object(torch.amp, "GradScaler", _FakeScaler),
        mock.patch.object(torch.Tensor, "to", new=lambda self_t, *a, **kw: self_t),
        mock.patch.object(
            torch,
            "zeros",
            new=lambda *a, **kw: orig_zeros(
                *a, **{**kw, "device": torch.device("cpu")}
            ),
        ),
        mock.patch.object(
            datasets, "load_selection_split", side_effect=[[ch], []], autospec=True
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            trainers.models,
            "build_selection_model",
            return_value=_TinyMdl(),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "sample_ddcl_batch",
            return_value={k: v.numpy() for k, v in ddcl_batch.items()},
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "compute_batch_losses",
            side_effect=lambda mdl, **_kw: (mdl.w.sum(), mdl.w.sum().detach()),
            autospec=True,
        ),
        mock.patch.object(trainers, "save_resume_checkpoint", autospec=True),
        mock.patch.object(
            trainers,
            "save_final_checkpoints_and_summary",
            return_value={"epochs_completed": 1},
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "run_epoch_validation_and_checkpoints",
            return_value=(False, 0.0),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "create_summary_writer",
            return_value=__import__("types").SimpleNamespace(
                add_scalar=lambda *_a, **_kw: None, close=lambda: None
            ),
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "build_adamw_optimizer",
            side_effect=lambda m, *_a: torch.optim.SGD(m.parameters(), lr=1e-3),
            autospec=True,
        ),
        mock.patch.object(torch.Tensor, "pin_memory", new=lambda self_t: self_t),
    ]
    with contextlib.ExitStack() as stack:
        for patcher in ddcl_patches:
            stack.enter_context(patcher)
        assert (
            trainers.train_selection(exp_ddcl_bf16, device="cuda", precision="fp16")[
                "epochs_completed"
            ]
            == 1
        )

    # 3) TPU bf16 step_audio cast branch (trainers.py:498).
    exp_tpu = config.SelectionExperimentConfig(
        dataset=config.SelectionDatasetConfig(
            training_index_path="idx.json",
            audio_feature_type=constants.AUDIO_TYPE_NONE,
            batch_size=2,
            context_len=4,
            mirror_augment=False,
        ),
        model=config.SelectionModelConfig(
            model_type=constants.MODEL_TYPE_K4_ITGPT,
            d_model=16,
            n_heads=2,
            n_audio_layers=0,
            n_pre_cross_layers=1,
            n_cross_layers=0,
            n_post_cross_layers=1,
        ),
        run=config.SelectionRunConfig(
            epoch=1,
            steps_per_epoch=1,
            mixed_precision=True,
            clipnorm=0.0,
            use_ema=False,
            model_output_dir=str(tmp_path / "run_tpu"),
        ),
    )
    tpu_batch = {
        "prev_tokens": torch.zeros((2, 4), dtype=torch.long),
        "aux": torch.ones((2, 4, exp_tpu.dataset.aux_dim), dtype=torch.float32),
        "targets": torch.zeros((2, 4), dtype=torch.long),
        "valid_mask": torch.ones((2, 4), dtype=torch.bool),
        "step_audio": torch.zeros((2, 4, 2), dtype=torch.float32),
    }

    class _FakeTpuDev:
        type = "tpu"

        def __str__(self) -> str:
            return "xla:0"

    tpu_patches = [
        mock.patch.object(
            trainers.runtime,
            "resolve_device",
            return_value=_FakeTpuDev(),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime, "is_tpu_device", return_value=True, autospec=True
        ),
        mock.patch.object(
            trainers.runtime, "configure_cuda_performance", autospec=True
        ),
        mock.patch.object(
            trainers.runtime,
            "resolve_amp_dtype",
            return_value=torch.bfloat16,
            autospec=True,
        ),
        mock.patch.object(trainers.runtime, "prepare_model_for_tpu", autospec=True),
        mock.patch.object(
            trainers.runtime,
            "compile_for_device",
            side_effect=lambda m, *a, **kw: m,
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "autocast_context",
            side_effect=lambda *_a, **_kw: torch.enable_grad(),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime, "format_perf_meta_line", return_value="m", autospec=True
        ),
        mock.patch.object(
            trainers.runtime,
            "collect_epoch_perf_warnings",
            return_value=[],
            autospec=True,
        ),
        mock.patch.object(trainers.runtime, "optimizer_step", autospec=True),
        mock.patch.object(trainers.runtime, "synchronize", autospec=True),
        mock.patch.object(torch.Tensor, "to", new=lambda self_t, *a, **kw: self_t),
        mock.patch.object(
            torch,
            "zeros",
            new=lambda *a, **kw: orig_zeros(
                *a, **{**kw, "device": torch.device("cpu")}
            ),
        ),
        mock.patch.object(
            datasets, "load_selection_split", side_effect=[[ch], [ch]], autospec=True
        ),
        mock.patch.object(datasets, "precompute_selection_aux", autospec=True),
        mock.patch.object(
            trainers.models,
            "build_selection_model",
            return_value=_TinyMdl(),
            autospec=True,
        ),
        mock.patch.object(
            datasets,
            "sample_sequence_batch",
            return_value={k: v.numpy() for k, v in tpu_batch.items()},
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "compute_batch_losses",
            side_effect=lambda mdl, **_kw: (mdl.w.sum(), mdl.w.sum().detach()),
            autospec=True,
        ),
        mock.patch.object(trainers, "save_resume_checkpoint", autospec=True),
        mock.patch.object(
            trainers,
            "save_final_checkpoints_and_summary",
            return_value={"epochs_completed": 1},
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "run_epoch_validation_and_checkpoints",
            return_value=(False, 0.0),
            autospec=True,
        ),
        mock.patch.object(
            trainers.runtime,
            "create_summary_writer",
            return_value=__import__("types").SimpleNamespace(
                add_scalar=lambda *_a, **_kw: None, close=lambda: None
            ),
            autospec=True,
        ),
        mock.patch.object(
            trainers,
            "build_adamw_optimizer",
            side_effect=lambda m, *_a: torch.optim.SGD(m.parameters(), lr=1e-3),
            autospec=True,
        ),
        mock.patch.object(torch.Tensor, "pin_memory", new=lambda self_t: self_t),
    ]
    with contextlib.ExitStack() as stack:
        for patcher in tpu_patches:
            stack.enter_context(patcher)
        rewarm_spy = stack.enter_context(
            mock.patch.object(
                aux_disk_cache,
                "rewarm_active_pooled_mmap_if_needed",
                wraps=aux_disk_cache.rewarm_active_pooled_mmap_if_needed,
                autospec=True,
            )
        )
        assert (
            trainers.train_selection(exp_tpu, device="tpu", precision="bf16")[
                "epochs_completed"
            ]
            == 1
        )
        assert rewarm_spy.call_count == 1


def test_maybe_rewarm_post_ep1_mmap_triggers_only_on_stalled_ep1(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_ENV_VAR, raising=False)
    monkeypatch.delenv(aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR, raising=False)

    ch = _tiny_chart(8)
    pooled_arr = np.full((8, 2, 4), 1.0, dtype=np.float16)
    pooled_path = tmp_path / "stalled.pooled.npy"
    np.save(pooled_path, pooled_arr)
    resolved = pooled_path.resolve()
    ds_cfg = config.SelectionDatasetConfig(
        training_index_path="unused.json",
        data_root="unused",
        audio_feature_type="mert",
        audio_radius=2,
        audio_cache_dtype="float16",
    )
    saved_mmaps = dict(aux_disk_cache._ACTIVE_POOLED_MMAPS)
    saved_threads = dict(aux_disk_cache._ACTIVE_PREWARM_THREADS)
    aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
    aux_disk_cache._ACTIVE_PREWARM_THREADS.clear()
    try:
        # Ep 2, final single epoch, early stop, non-finite, negative, sub-5s, low ratio -> no-op.
        trainers._maybe_rewarm_post_ep1_mmap(1, 10.0, 1.0, total_epochs=5)
        trainers._maybe_rewarm_post_ep1_mmap(0, 10.0, 1.0, total_epochs=1)
        trainers._maybe_rewarm_post_ep1_mmap(
            0, 10.0, 1.0, total_epochs=5, stopped_early=True
        )
        for bad_d, bad_g in (
            (float("nan"), 5.0),
            (float("inf"), 5.0),
            (-1.0, 10.0),
            (5.0, -1.0),
            (1.0, 1.0),
            (0.5, 10.0),
        ):
            trainers._maybe_rewarm_post_ep1_mmap(0, bad_d, bad_g, total_epochs=5)
        # Stalled Ep 1 with no active mmap -> silent no-op.
        trainers._maybe_rewarm_post_ep1_mmap(0, 5.0, 5.0, total_epochs=5)
        assert capsys.readouterr().out == ""

        # Stalled Ep 1 with active mmap -> spawns rewarm and logs filename.
        assert aux_disk_cache._load_pooled_bundle(
            pooled_path, [ch], ds_cfg, force_mmap=True, allow_prewarm=False
        )
        with mock.patch.dict(
            os.environ, {aux_disk_cache.POOLED_MMAP_PREWARM_ENV_VAR: "1"}
        ):
            trainers._maybe_rewarm_post_ep1_mmap(0, 5.0, 5.0, total_epochs=5)
        thread = aux_disk_cache._ACTIVE_PREWARM_THREADS.get(resolved)
        if thread is not None:
            thread.join(timeout=5.0)
            assert not thread.is_alive()
        out = capsys.readouterr().out
        assert "post-ep1 mmap page-cache rewarm started (stalled.pooled.npy)" in out

        # Without env override, post-Ep 1 steady-state rewarm uses the 2 GiB
        # post-compile headroom floor (not pre-compile 8 GiB): 26 GiB file fits
        # in 31 GiB post-XLA MemAvailable (5 GiB spare >= 2 GiB).
        orig_stat = pathlib.Path.stat
        orig_open = pathlib.Path.open
        meminfo_path = pathlib.Path("/proc/meminfo")

        def _fake_stat_26g(
            self_p: pathlib.Path, *args: object, **kwargs: object
        ) -> object:
            if self_p == resolved:
                return types.SimpleNamespace(st_size=26 * (1024**3))
            return orig_stat(self_p, *args, **kwargs)  # type: ignore[arg-type]

        def _fake_meminfo(avail_gib: int):
            def _opener(
                self_p: pathlib.Path, *args: object, **kwargs: object
            ) -> object:
                if self_p == meminfo_path:
                    return io.StringIO(f"MemAvailable: {avail_gib * 1024 * 1024} kB\n")
                return orig_open(self_p, *args, **kwargs)  # type: ignore[arg-type]

            return _opener

        with (
            mock.patch.object(
                pathlib.Path, "stat", side_effect=_fake_stat_26g, autospec=True
            ),
            mock.patch.object(
                pathlib.Path, "open", side_effect=_fake_meminfo(31), autospec=True
            ),
        ):
            trainers._maybe_rewarm_post_ep1_mmap(0, 800.0, 310.0, total_epochs=30)
        thread2 = aux_disk_cache._ACTIVE_PREWARM_THREADS.get(resolved)
        if thread2 is not None:
            thread2.join(timeout=5.0)
            assert not thread2.is_alive()
        out2 = capsys.readouterr().out
        assert "post-ep1 mmap page-cache rewarm started (stalled.pooled.npy)" in out2

        # Rejecting side of the 2 GiB post-Ep 1 floor: 27 GiB - 26 GiB = 1 GiB < 2 GiB.
        with (
            mock.patch.object(
                pathlib.Path, "stat", side_effect=_fake_stat_26g, autospec=True
            ),
            mock.patch.object(
                pathlib.Path, "open", side_effect=_fake_meminfo(27), autospec=True
            ),
        ):
            trainers._maybe_rewarm_post_ep1_mmap(0, 800.0, 310.0, total_epochs=30)
        assert resolved not in aux_disk_cache._ACTIVE_PREWARM_THREADS
        assert capsys.readouterr().out == ""
    finally:
        ch._ddcl_mert_pooled_cache = None
        aux_disk_cache._ACTIVE_POOLED_MMAPS.clear()
        aux_disk_cache._ACTIVE_POOLED_MMAPS.update(saved_mmaps)
        aux_disk_cache._ACTIVE_PREWARM_THREADS.clear()
        aux_disk_cache._ACTIVE_PREWARM_THREADS.update(saved_threads)
