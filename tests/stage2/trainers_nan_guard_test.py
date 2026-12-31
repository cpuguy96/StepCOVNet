from __future__ import annotations

import pathlib
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import config, constants, datasets, trainers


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


def test_trainers_aborts_early_on_nonfinite_train_loss(tmp_path: pathlib.Path) -> None:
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
        ),
        run=config.SelectionRunConfig(
            epoch=3,
            steps_per_epoch=1,
            eval_every_epochs=1,
            mixed_precision=False,
            use_ema=False,
            model_output_dir=str(tmp_path / "run_nan"),
        ),
    )
    poisoned_ckpt = tmp_path / "nan_init.pt"
    bad_model = trainers.models.build_selection_model(exp)
    with torch.no_grad():
        next(bad_model.parameters()).fill_(float("nan"))
    trainers.models.save_selection_checkpoint(bad_model, exp, poisoned_ckpt)
    exp.run.init_weights_path = str(poisoned_ckpt)

    class _RecWriter:
        def __init__(self) -> None:
            self.scalars: dict[str, list[float]] = {}

        def add_scalar(self, tag: str, val: float, _step: int) -> None:
            self.scalars.setdefault(tag, []).append(float(val))

        def close(self) -> None:
            pass

    rec_nan = _RecWriter()
    with (
        mock.patch.object(
            datasets, "load_selection_split", side_effect=[[ch], []], autospec=True
        ),
        mock.patch.object(
            trainers.runtime,
            "create_summary_writer",
            return_value=rec_nan,
            autospec=True,
        ),
        pytest.raises(
            RuntimeError,
            match=r"Non-finite Stage-2 training loss at epoch 1/3: 1/1 non-finite steps \(amp=None, model=k4_itgpt",
        ),
    ):
        trainers.train_selection(exp, device="cpu", compile_model=False)
    run_dir = tmp_path / "run_nan"
    assert not (run_dir / "resume_state.pt").exists()
    assert not (run_dir / "best.pt").exists()
    assert rec_nan.scalars == {}


def test_trainers_nonfinite_step_budget_for_scaler_vs_non_scaler(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import contextlib

    ch = _tiny_chart(8)

    class _FakeCudaDev:
        type = "cuda"

    class _SkippingScaler:
        def __init__(self, *_a: object, **_kw: object) -> None:
            self._skip = False

        def scale(self, loss: torch.Tensor) -> torch.Tensor:
            self._skip = not bool(torch.isfinite(loss.detach()).all())
            return loss

        def unscale_(self, _opt: object) -> None:
            pass

        def step(self, opt: torch.optim.Optimizer) -> None:
            if not self._skip:
                opt.step()

        def update(self) -> None:
            pass

    class _RecWriter:
        def __init__(self) -> None:
            self.scalars: dict[str, list[float]] = {}

        def add_scalar(self, tag: str, val: float, _step: int) -> None:
            self.scalars.setdefault(tag, []).append(float(val))

        def close(self) -> None:
            pass

    def _run_case(
        *,
        name: str,
        bad_steps: set[int],
        use_fp16_scaler: bool,
    ) -> tuple[_RecWriter, str]:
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
            ),
            run=config.SelectionRunConfig(
                epoch=1,
                steps_per_epoch=10,
                eval_every_epochs=1,
                mixed_precision=use_fp16_scaler,
                use_ema=use_fp16_scaler,
                ema_decay=0.9 if use_fp16_scaler else 0.0,
                model_output_dir=str(tmp_path / name),
            ),
        )
        orig_compute = trainers.compute_batch_losses
        orig_zeros = torch.zeros
        orig_rand = torch.rand
        rec = _RecWriter()
        calls = {"n": 0}

        def _inject_bad(*args: object, **kwargs: object):
            calls["n"] += 1
            total_loss, step0_loss = orig_compute(*args, **kwargs)  # type: ignore[arg-type]
            if calls["n"] in bad_steps:
                # Both total_loss and step0_loss become non-finite; with GradScaler,
                # optimizer step is skipped so finite steps keep training cleanly.
                return (
                    total_loss * 0.0 + float("inf"),
                    step0_loss.detach() * 0.0 + float("nan"),
                )
            return total_loss, step0_loss

        patches: list[object] = [
            mock.patch.object(
                datasets, "load_selection_split", side_effect=[[ch], []], autospec=True
            ),
            mock.patch.object(
                trainers, "compute_batch_losses", side_effect=_inject_bad, autospec=True
            ),
            mock.patch.object(
                trainers.runtime,
                "create_summary_writer",
                return_value=rec,
                autospec=True,
            ),
        ]
        if use_fp16_scaler:
            patches.extend(
                [
                    mock.patch.object(
                        trainers.runtime,
                        "resolve_device",
                        return_value=_FakeCudaDev(),
                        autospec=True,
                    ),
                    mock.patch.object(
                        trainers.runtime,
                        "is_tpu_device",
                        return_value=False,
                        autospec=True,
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
                    mock.patch.object(
                        trainers.runtime, "prepare_model_for_tpu", autospec=True
                    ),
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
                    mock.patch.object(torch.amp, "GradScaler", _SkippingScaler),
                    mock.patch.object(
                        torch.nn.Module, "to", new=lambda self_m, *_a, **_kw: self_m
                    ),
                    mock.patch.object(
                        torch.Tensor, "to", new=lambda self_t, *_a, **_kw: self_t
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
                        new=lambda *a, **kw: orig_rand(
                            *a, **{**kw, "device": torch.device("cpu")}
                        ),
                    ),
                ]
            )
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)  # type: ignore[arg-type]
            trainers.train_selection(exp, device="cpu", compile_model=False)
        return rec, capsys.readouterr().out

    # 1) CUDA fp16 GradScaler path: 1/10 transient overflow stays within <=10% budget,
    # excludes the poisoned step from BOTH tr_total and tr_ce (dividing by finite_steps=9),
    # skips EMA update via step_finite, and logs [PERF WARNING].
    rec_ok, out_ok = _run_case(name="scaler_1of10", bad_steps={1}, use_fp16_scaler=True)
    assert "[PERF WARNING] epoch 1: 1/10 non-finite training steps detected" in out_ok
    assert "tr_ce=nan" not in out_ok and "tr_ce=inf" not in out_ok
    assert len(rec_ok.scalars["train/total_loss"]) == 1
    assert np.isfinite(rec_ok.scalars["train/total_loss"][0])
    assert np.isfinite(rec_ok.scalars["train/step0_ce"][0])
    # Finite step0 CE for 256-class untrained logits is ~log(256)=5.545; dividing by 9
    # (not 10) keeps the mean near ~5.5 rather than ~4.99.
    assert rec_ok.scalars["train/step0_ce"][0] > 5.25

    # 2) CUDA fp16 GradScaler path: 2/10 non-finite steps (>10% with finite_steps=8 > 0)
    # must abort before TensorBoard logging.
    with pytest.raises(
        RuntimeError,
        match=r"Non-finite Stage-2 training loss at epoch 1/1: 2/10 non-finite steps \(amp=torch\.float16, model=k4_itgpt",
    ):
        _run_case(name="scaler_2of10", bad_steps={1, 2}, use_fp16_scaler=True)
    assert not (tmp_path / "scaler_2of10" / "resume_state.pt").exists()

    # 3) Non-scaler (fp32/bf16) path: even 1/10 non-finite steps aborts immediately so
    # corrupted weights cannot be saved to resume_state.pt.
    with pytest.raises(
        RuntimeError,
        match=r"Non-finite Stage-2 training loss at epoch 1/1: 1/10 non-finite steps \(amp=None, model=k4_itgpt",
    ):
        _run_case(name="nonscaler_1of10", bad_steps={1}, use_fp16_scaler=False)
    assert not (tmp_path / "nonscaler_1of10" / "resume_state.pt").exists()
