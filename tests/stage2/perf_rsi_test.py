from __future__ import annotations

import contextlib
import dataclasses
import io
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    hold_state,
    losses,
    models,
    trainers,
)
from tests.stage2._perf_rsi_helpers import _write_tiny_mert_dataset


class PerfRsiAndDdclSpeedupTest(unittest.TestCase):
    """Tests for DDCL step cadence, fused R-Drop parity, and PR #22 TPU speedups."""

    def test_ddcl_steps_per_chart_config_and_expand_teacher_probs_parity(self) -> None:
        """Verify ddcl_steps_per_chart validation, grouped sampling, and K4 parity."""
        ds_def = config.SelectionDatasetConfig(training_index_path="unused.json")
        self.assertEqual(ds_def.ddcl_steps_per_chart, 1)
        with self.assertRaises(ValueError):
            config.SelectionDatasetConfig(
                training_index_path="unused.json", ddcl_steps_per_chart=0
            )

        # Verify _expand_teacher_probs matches dense mirror_class_distribution <= 1e-6.
        rng = np.random.default_rng(12)
        prob_sub = rng.uniform(0.001, 0.03, size=(7, 64)).astype(np.float16)
        idx_sub = np.stack(
            [
                rng.choice(constants.N_ARROW_CLASSES, size=64, replace=False)
                for _ in range(7)
            ]
        ).astype(np.uint8)
        for m in constants.MIRROR_MODES:
            got = datasets._expand_teacher_probs(prob_sub, idx_sub, mirror_mode=m)
            base_m0 = datasets._expand_teacher_probs(prob_sub, idx_sub, mirror_mode=0)
            ref = hold_state.mirror_class_distribution(base_m0, m)
            np.testing.assert_allclose(got, ref, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(got.sum(axis=-1), np.ones((7,)), atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=20, mert_dim=16)
            ds1 = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                context_len=16,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=1,
                batch_size=14,
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            ds4 = dataclasses.replace(ds1, ddcl_steps_per_chart=4)
            loaded = datasets.load_selection_split(ds1, split="train")
            weights = datasets.chart_sampling_weights(loaded)
            datasets.precompute_selection_aux(
                loaded, ds1, include_ddcl_mert_pooled=True
            )
            kd_entries = {
                (ch.song_key, ch.difficulty): datasets.TeacherChartDistribution(
                    n_steps=ch.n_steps,
                    probs=np.full((ch.n_steps, 16), 1.0 / 16.0, dtype=np.float16),
                    top_k_indices=np.tile(
                        np.arange(16, dtype=np.uint8), (ch.n_steps, 1)
                    ),
                )
                for ch in loaded
            }
            tb = datasets.TeacherKdBundle(charts=kd_entries, top_k=16, temperature=1.25)
            batch4 = datasets.sample_ddcl_batch(
                loaded,
                ds4,
                np.random.default_rng(7),
                batch_size=14,
                chart_weights=weights,
                include_future_rhythm=True,
                teacher_bundle=tb,
                include_motif_v3=True,
                mtp_horizons=2,
            )
            self.assertEqual(batch4["prev_tokens"].shape, (14, 16))
            self.assertEqual(batch4["aux"].shape, (14, 16, ds4.aux_dim))
            self.assertEqual(batch4["targets"].shape, (14,))
            self.assertEqual(batch4["future_targets"].shape, (14, 2))
            self.assertEqual(batch4["teacher_probs"].shape, (14, 256))
            self.assertTrue(np.isfinite(batch4["aux"]).all())
            self.assertTrue(np.isfinite(batch4["teacher_probs"]).all())

    def test_ddcl_fuse_rdrop_batch_parity_with_causal_mem_and_mtp2(self) -> None:
        """Verify fuse_rdrop_batch=True == False on DdclSelectionModel+CausalMem+MTP2."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=18, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=4,
                context_len=16,
                batch_size=4,
                mirror_augment=True,
                mirror_modes=(0, 1, 2, 3),
                use_hold_state_input=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                use_future_rhythm_lookahead=True,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=32,
                lstm_layers=2,
                lstm_dropout=0.0,
                fc_dims=(48, 32),
                fc_dropout=0.0,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                use_causal_song_memory=True,
                causal_song_memory_dim=16,
                mtp_horizons=2,
            )
            losses_seen: dict[bool, tuple[float, float]] = {}
            weights_seen: dict[bool, list[tuple[str, torch.Tensor]]] = {}
            for fused in (False, True):
                out_dir = root / f"run_fused_{int(fused)}"
                exp = config.SelectionExperimentConfig(
                    dataset=ds_cfg,
                    model=mc_cfg,
                    run=config.SelectionRunConfig(
                        epoch=1,
                        steps_per_epoch=2,
                        eval_every_epochs=1,
                        rdrop_kl_weight=0.5,
                        k4_rdrop=True,
                        fuse_rdrop_batch=fused,
                        mtp_loss_weight=0.2,
                        mixed_precision=False,
                        seed=42,
                        model_output_dir=str(out_dir),
                    ),
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    summary = trainers.train_selection(
                        exp, device="cpu", precision="fp32"
                    )
                self.assertTrue(np.isfinite(summary["best_val_loss"]))
                losses_seen[fused] = (
                    float(summary["best_val_loss"]),
                    float(summary["best_val_acc"]),
                )
                mdl, _, _ = models.load_selection_checkpoint(
                    out_dir / "best.pt", device="cpu"
                )
                weights_seen[fused] = [
                    (name, p.detach().clone()) for name, p in mdl.named_parameters()
                ]
            self.assertAlmostEqual(
                losses_seen[False][0], losses_seen[True][0], places=5
            )
            self.assertAlmostEqual(
                losses_seen[False][1], losses_seen[True][1], places=6
            )
            for (name, p_un), (_, p_fu) in zip(
                weights_seen[False], weights_seen[True], strict=True
            ):
                # Softmax key-projection biases have zero mathematical gradient;
                # AdamW can amplify ~1e-8 float32 rounding across batch layouts.
                tol = 2.5e-3 if name.endswith("k_proj.bias") else 1e-4
                torch.testing.assert_close(p_un, p_fu, atol=tol, rtol=1e-3)

    def test_trainer_telemetry_data_gpu_val_and_perf_warnings(self) -> None:
        """Verify data=/gpu=/val= telemetry and [PERF WARNING] triggers."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=16, mert_dim=16)
            ds_cfg = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                audio_radius=2,
                ddcl_audio_steps=4,
                ddcl_steps_per_chart=4,
                context_len=16,
                batch_size=4,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=16,
                lstm_layers=1,
                lstm_dropout=0.0,
                fc_dims=(32, 16),
                fc_dropout=0.0,
                mert_dim=16,
                ddcl_mert_hidden_dim=16,
            )
            # 1. rdrop_kl_weight > 0 and fuse_rdrop_batch=False -> R-Drop PERF WARNING.
            buf_unfused = io.StringIO()
            exp_unfused = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=2,
                    steps_per_epoch=2,
                    eval_every_epochs=2,
                    rdrop_kl_weight=0.5,
                    fuse_rdrop_batch=False,
                    mixed_precision=False,
                    model_output_dir=str(root / "unfused_warn"),
                ),
            )
            with contextlib.redirect_stdout(buf_unfused):
                trainers.train_selection(exp_unfused, device="cpu", precision="fp32")
            out1 = buf_unfused.getvalue()
            self.assertIn("[PERF WARNING]", out1)
            self.assertIn("fuse_rdrop_batch=False", out1)
            self.assertIn("[ep 001/002]", out1)
            self.assertIn("[ep 002/002]", out1)
            for line in out1.splitlines():
                if line.startswith("[ep "):
                    self.assertIn("data=", line)
                    self.assertIn("gpu=", line)
                    self.assertIn("val=", line)

            # 2. Simulated >30% data stall with train_step_s >= 5s -> stall PERF WARNING.
            # Epoch 1 (steps_per_epoch=1): perf_counter calls:
            # t0=0.0, t_wait0=0.0, data_end=4.0, t_gpu0=4.0, gpu_end=6.0, t_wait0=6.0,
            # t_sync0=6.0, sync_end=6.0, t_val0=6.0, val_end=7.0, elapsed=7.0
            fake_clock = iter([0.0, 0.0, 4.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 7.0, 7.0])
            last_t = [7.0]

            def _fake_perf() -> float:
                try:
                    last_t[0] = next(fake_clock)
                except StopIteration:
                    last_t[0] += 0.1
                return last_t[0]

            buf_stall = io.StringIO()
            exp_fused = config.SelectionExperimentConfig(
                dataset=ds_cfg,
                model=mc_cfg,
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=1,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    fuse_rdrop_batch=True,
                    mixed_precision=False,
                    model_output_dir=str(root / "stall_warn"),
                ),
            )
            with (
                mock.patch.object(
                    trainers.time, "perf_counter", side_effect=_fake_perf, autospec=True
                ),
                contextlib.redirect_stdout(buf_stall),
            ):
                trainers.train_selection(exp_fused, device="cpu", precision="fp32")
            out2 = buf_stall.getvalue()
            self.assertNotIn("fuse_rdrop_batch=False", out2)
            self.assertIn("[PERF WARNING] epoch 1: CPU data stall", out2)
            self.assertIn("data=4.0s gpu=2.0s val=1.0s", out2)

    def test_wave6b_d12_fast_configs_validate_and_build(self) -> None:
        """Verify Wave-6b D12 fast 2nd-seed configs validate & enable PR #18 speedups."""
        repo_root = pathlib.Path(__file__).resolve().parents[2]
        cfg_dir = repo_root / "configs" / "stage2"
        specs = (
            (
                "ddcl_mert_allpad_xxl_768u_ctx256_s10_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv4_s42_cos52.json",
                42,
                256,
            ),
            (
                "ddcl_mert_allpad_xl_ctx160_s10_causalmem_motifv3plus_futrhythm_biaudio_k4rdrop_mtp2_ema_kdv4_s123_cos48.json",
                123,
                160,
            ),
        )
        for fname, exp_seed, exp_ctx in specs:
            p = cfg_dir / fname
            self.assertTrue(p.is_file(), f"Missing {p}")
            exp = config.SelectionExperimentConfig.from_json(p)
            self.assertEqual(exp.model.model_type, constants.MODEL_TYPE_DDCL)
            self.assertTrue(exp.model.use_causal_song_memory)
            self.assertEqual(exp.model.mtp_horizons, 2)
            self.assertEqual(exp.dataset.context_len, exp_ctx)
            self.assertEqual(exp.dataset.ddcl_steps_per_chart, 4)
            self.assertTrue(exp.run.fuse_rdrop_batch)
            self.assertEqual(exp.run.seed, exp_seed)
            self.assertEqual(
                exp.run.kd_teacher_logits_path,
                "data/allpad_kd_teacher_v4/allpad_w5_k4_top64.npz",
            )
            self.assertAlmostEqual(exp.run.kd_temperature, 1.25)
            self.assertAlmostEqual(exp.run.kd_kl_weight, 0.65)
            self.assertEqual(pathlib.Path(exp.run.model_output_dir).name, p.stem)
            mdl = models.build_selection_model(exp)
            self.assertIsInstance(mdl, models.DdclSelectionModel)

    def test_pr22_tpu_sync_cadence_adamw_foreach_and_step_tail(self) -> None:
        """Verify PR #22 TPU sync cadence, AdamW foreach, and compiled step tail."""
        default_run = config.SelectionRunConfig()
        self.assertEqual(default_run.tpu_sync_every_steps, 1)
        self.assertFalse(default_run.tpu_compile_step_tail)
        with self.assertRaises(ValueError):
            config.SelectionRunConfig(tpu_sync_every_steps=0)

        self.assertEqual(
            [
                i
                for i in range(1, 11)
                if trainers._should_tpu_sync_step(
                    i, steps_per_epoch=10, sync_every_steps=4
                )
            ],
            [4, 8, 10],
        )

        # AdamW tries foreach=True on tpu and falls back cleanly on RuntimeError.
        tiny = torch.nn.Linear(4, 4)
        fake_tpu = mock.create_autospec(torch.device, instance=True)
        fake_tpu.type = "tpu"
        recorded_kwargs: list[dict[str, object]] = []

        class _FakeAdamWSuccess:
            def __init__(
                self,
                params: object,
                *,
                lr: float = 1e-3,
                weight_decay: float = 0.0,
                foreach: bool | None = None,
            ) -> None:
                _ = params, lr, weight_decay
                recorded_kwargs.append({"foreach": foreach})

        with mock.patch("torch.optim.AdamW", new=_FakeAdamWSuccess):
            trainers._build_adamw_optimizer(tiny, default_run, fake_tpu)
            self.assertEqual(recorded_kwargs, [{"foreach": True}])

        fb_kwargs: list[dict[str, object]] = []

        class _FakeAdamWFallback:
            def __init__(
                self,
                params: object,
                *,
                lr: float = 1e-3,
                weight_decay: float = 0.0,
                foreach: bool | None = None,
            ) -> None:
                _ = params, lr, weight_decay
                if foreach is not None:
                    fb_kwargs.append({"foreach": foreach})
                    raise RuntimeError("no foreach")
                fb_kwargs.append({})

        with mock.patch("torch.optim.AdamW", new=_FakeAdamWFallback):
            trainers._build_adamw_optimizer(tiny, default_run, fake_tpu)
            self.assertEqual(fb_kwargs, [{"foreach": True}, {}])

        # _compile_step_tail_fn uses backend="tpu" and falls back cleanly on failure.
        def _id(x: torch.Tensor) -> torch.Tensor:
            return x

        with mock.patch(
            "torch.compile", return_value="compiled_fn", autospec=True
        ) as mock_comp:
            out_fn = trainers._compile_step_tail_fn(_id, fake_tpu, enable=True)
            self.assertEqual(out_fn, "compiled_fn")
            self.assertEqual(mock_comp.call_args.kwargs.get("backend"), "tpu")
        with mock.patch(
            "torch.compile", side_effect=RuntimeError("compile fail"), autospec=True
        ):
            self.assertIs(
                trainers._compile_step_tail_fn(_id, fake_tpu, enable=True), _id
            )

        # Loss tail + RDrop tail match reference math within <= 1e-6.
        torch.manual_seed(13)
        logits1 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        logits2 = torch.randn(2, 6, constants.N_ARROW_CLASSES, requires_grad=True)
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2, 6))
        teacher_p = torch.softmax(torch.randn(2, 6, constants.N_ARROW_CLASSES), dim=-1)
        cls_perm = torch.tensor(constants.MIRROR_TABLES[1], dtype=torch.long)

        t_loss, s0_loss = trainers._compute_loss_tail_impl(
            logits1,
            targets,
            future_logits=None,
            future_targets_t=None,
            horizon_weights=None,
            vq_loss=None,
            label_smoothing=0.05,
            polyloss_eps=0.5,
            logit_bias_t=None,
            panel_aux_w=0.15,
            note_kind_aux_w=0.2,
            note_kind_class_weights=(1.0, 1.5, 1.5, 1.0, 1.0),
            kd_w=0.65,
            teacher_probs_t=teacher_p,
            kd_temperature=1.25,
        )
        kl_term = trainers._compute_rdrop_tail_impl(
            logits1, logits2, targets, cls_perm, 0.5
        )
        ref_t, ref_s0 = losses.compute_selection_loss(
            logits1, targets, label_smoothing=0.05, polyloss_eps=0.5
        )
        ref_t = (
            ref_t
            + 0.15 * losses.selection_panel_marginal_ce(logits1, targets)
            + 0.2
            * losses.selection_note_kind_marginal_ce(
                logits1, targets, class_weights=(1.0, 1.5, 1.5, 1.0, 1.0)
            )
            + 0.65
            * losses.selection_kd_kl(logits1, teacher_p, targets, temperature=1.25)
        )
        ref_kl = 0.5 * losses.selection_rdrop_kl(
            logits1, logits2[..., cls_perm], targets
        )
        self.assertLessEqual(float((t_loss - ref_t).abs().item()), 1e-6)
        self.assertLessEqual(float((s0_loss - ref_s0).abs().item()), 1e-6)
        self.assertLessEqual(float((kl_term - ref_kl).abs().item()), 1e-6)

        # E2E cadence in train_selection with mocked TPU: 3 steps, sync every 2 -> 2 mark_step calls.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_tiny_mert_dataset(root, n_steps=10)
            out_dir = root / "tpu_cadence"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    data_root=str(idx_path.parent),
                    audio_feature_type=constants.AUDIO_TYPE_NONE,
                    context_len=8,
                    mirror_augment=False,
                    mirror_modes=(0,),
                    batch_size=2,
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDC,
                    lstm_units=16,
                    lstm_layers=1,
                    fc_dims=(16, 16),
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=3,
                    eval_every_epochs=1,
                    use_ema=True,
                    mixed_precision=False,
                    eval_precision="fp32",
                    tpu_sync_every_steps=2,
                    tpu_compile_step_tail=True,
                    note_kind_aux_loss_weight=0.2,
                    model_output_dir=str(out_dir),
                ),
            )
            call_order: list[str] = []
            orig_get_tables = losses._get_note_kind_tables

            def _track_tables(
                dev: torch.device,
            ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
                call_order.append("prewarm")
                return orig_get_tables(dev)

            def _track_tail_comp(fn: object, _d: torch.device, **_kw: object) -> object:
                call_order.append("compile_tail")
                return fn

            with (
                mock.patch.object(
                    losses,
                    "_get_note_kind_tables",
                    side_effect=_track_tables,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers.runtime, "is_tpu_device", return_value=True, autospec=True
                ),
                mock.patch.object(trainers.runtime, "synchronize", autospec=True),
                mock.patch.object(
                    trainers.runtime, "mark_step", autospec=True
                ) as mock_mark,
                mock.patch.object(
                    trainers.runtime,
                    "compile_for_device",
                    side_effect=lambda m, _d, **_kw: m,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "_compile_step_tail_fn",
                    side_effect=_track_tail_comp,
                    autospec=True,
                ) as mock_tail_comp,
            ):
                trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertEqual(mock_mark.call_count, 2)
            self.assertTrue(mock_tail_comp.call_args.kwargs.get("enable"))
            self.assertGreaterEqual(len(call_order), 2)
            self.assertEqual(call_order[0], "prewarm")
            self.assertIn("compile_tail", call_order)

            # _get_note_kind_tables caches concrete device strings too ("tpu" -> "tpu:0").
            fake_tbl = torch.zeros(256, dtype=torch.long)

            class _AliasDev:
                def __str__(self) -> str:
                    return "tpu"

            with mock.patch.dict(losses._NOTE_KIND_DEVICE_CACHE, {}, clear=True):
                with mock.patch(
                    "torch.as_tensor", return_value=fake_tbl, autospec=True
                ):
                    res_pair = losses._get_note_kind_tables(_AliasDev())  # type: ignore[arg-type]
                self.assertIs(losses._NOTE_KIND_DEVICE_CACHE["tpu"], res_pair)
                self.assertIs(losses._NOTE_KIND_DEVICE_CACHE["cpu"], res_pair)

            # ProphetNet horizons > 1 skips compiled loss tail (dynamic h_weights)
            # while still compiling rdrop_tail_fn.
            exp_mtp = dataclasses.replace(
                exp,
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_ITGPT,
                    d_model=16,
                    n_heads=2,
                    n_audio_layers=1,
                    n_pre_cross_layers=1,
                    n_cross_layers=1,
                    n_post_cross_layers=1,
                    prophetnet_horizons=2,
                ),
                run=dataclasses.replace(
                    exp.run,
                    use_ema=False,
                    ema_decay=0.0,
                    model_output_dir=str(root / "out_mtp"),
                ),
            )
            with (
                mock.patch.object(
                    trainers.runtime, "is_tpu_device", return_value=True, autospec=True
                ),
                mock.patch.object(trainers.runtime, "synchronize", autospec=True),
                mock.patch.object(trainers.runtime, "mark_step", autospec=True),
                mock.patch.object(
                    trainers.runtime,
                    "compile_for_device",
                    side_effect=lambda m, _d, **_kw: m,
                    autospec=True,
                ),
                mock.patch.object(
                    trainers,
                    "_compile_step_tail_fn",
                    side_effect=lambda fn, _d, **_kw: fn,
                    autospec=True,
                ) as mock_mtp_comp,
            ):
                trainers.train_selection(exp_mtp, device="cpu", precision="fp32")
            enables = [c.kwargs.get("enable") for c in mock_mtp_comp.call_args_list]
            self.assertEqual(enables, [False, True])


if __name__ == "__main__":
    unittest.main()
