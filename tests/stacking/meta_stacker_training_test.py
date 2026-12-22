from __future__ import annotations

import pathlib
import unittest

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.stacking import meta_stacker, meta_stacker_training
from stepcovnet.stage2 import constants, datasets, hold_state


def _make_chart(
    codes: list[int],
    *,
    song_key: str = "train_test_song",
    dt_sec: float = 0.25,
    db_beat: float = 0.5,
) -> datasets.SelectionChart:
    n_steps = len(codes)
    delta_prev = np.full((n_steps,), db_beat, dtype=np.float32)
    delta_next = np.full((n_steps,), db_beat, dtype=np.float32)
    if n_steps > 0:
        delta_prev[0] = 0.0
        delta_next[-1] = 0.0
    return datasets.SelectionChart(
        song_key=song_key,
        difficulty="hard",
        meter=10,
        bpm=130.0,
        density=2.5,
        times_sec=np.arange(n_steps, dtype=np.float64) * dt_sec,
        beats=np.arange(n_steps, dtype=np.float64) * db_beat,
        arrow_codes=np.asarray(codes, dtype=np.int64),
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
        audio_path="",
        panel_recency=np.ones((n_steps, constants.N_PANELS), dtype=np.float32),
    )


def _make_synthetic_item(
    codes: list[int],
    *,
    song_key: str,
    n_models: int = 2,
    top_k: int = 8,
    seed: int = 0,
) -> dict[str, object]:
    chart = _make_chart(codes, song_key=song_key)
    rng = np.random.default_rng(seed)
    logits = [
        rng.normal(0.0, 1.5, size=(chart.n_steps, constants.N_ARROW_CLASSES)).astype(
            np.float32
        )
        for _ in range(n_models)
    ]
    for t_i, code in enumerate(codes):
        for m_arr in logits:
            m_arr[t_i, code] += 2.0
    top_idx, base_lp_k, cand_xf, step_xf, cand_valid, base_lp_full = (
        meta_stacker.build_chart_cand_features(
            logits,
            chart,
            weights=(0.5, 0.5),
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            top_k=top_k,
            scores_are_logits=True,
        )
    )
    return {
        "song_key": song_key,
        "chart": chart,
        "per_model_logits": logits,
        "top_idx": top_idx,
        "base_lp_topk": base_lp_k,
        "cand_xf": cand_xf,
        "step_xf": step_xf,
        "cand_valid": cand_valid,
        "base_lp_full": base_lp_full,
        "targets": np.asarray(codes, dtype=np.int64),
        "traj_weights": meta_stacker_training.compute_trajectory_step_weights(
            np.asarray(codes, dtype=np.int64), hold_span_bonus=0.4
        ),
    }


class MetaStackerTrainingTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(
            all(not sym.startswith("_") for sym in meta_stacker_training.__all__)
        )
        for sym in meta_stacker_training.__all__:
            self.assertTrue(hasattr(meta_stacker_training, sym), sym)

    def test_trajectory_weights_and_logits_metrics(self) -> None:
        # Step 0: hold_start on left panel (128), Steps 1-2: empty (0), Step 3: hold_end (192), Step 4: tap (64)
        codes = np.array([128, 0, 0, 192, 64], dtype=np.int64)
        w = meta_stacker_training.compute_trajectory_step_weights(
            codes, hold_span_bonus=0.8
        )
        self.assertEqual(w.shape, (5,))
        self.assertGreater(float(w[0]), 1.0)
        np.testing.assert_allclose(w[1:], [1.0, 1.0, 1.0, 1.0])

        # Verify hs->tap and jmp->tap confusion counts.
        logits = np.full((3, constants.N_ARROW_CLASSES), -5.0, dtype=np.float32)
        logits[0, 64] = 3.0  # predicts tap when target is hold_start (128) -> hs->tap
        logits[1, 64] = 3.0  # predicts tap when target is jump (65) -> jmp->tap
        logits[2, 16] = 3.0  # predicts tap when target is tap (16) -> exact match
        tgts = np.array([128, 65, 16], dtype=np.int64)
        m = meta_stacker_training.compute_logits_metrics(logits, tgts)
        self.assertEqual(m["hs_to_tap"], 1)
        self.assertEqual(m["jmp_to_tap"], 1)
        self.assertAlmostEqual(m["top1_acc"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(m["kind_acc"], 1.0 / 3.0, places=5)

    def test_loss_default_ce_parity_and_dpo_finite_gradients(self) -> None:
        torch.manual_seed(7)
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            weights=(0.5, 0.5),
            dropout=0.0,
        )
        bsz, t_len, k_val = 2, 6, 8
        base_full = torch.randn((bsz, t_len, constants.N_ARROW_CLASSES))
        top_idx = torch.topk(base_full, k=k_val, dim=-1).indices
        base_k = torch.gather(base_full, -1, top_idx)
        cand_xf = torch.randn((bsz, t_len, k_val, mdl.n_cand_feats))
        step_xf = torch.randn((bsz, t_len, mdl.n_step_feats))
        targets = torch.tensor(
            [[128, 0, 192, 65, 64, -100], [64, 16, 4, 1, -100, -100]],
            dtype=torch.long,
        )

        # Default config matches exact unweighted cross_entropy.
        delta = mdl(base_k, cand_xf, step_xf)
        full_logits = mdl.apply_full_logits(base_full, top_idx, delta)
        loss_default = meta_stacker_training.compute_meta_stacker_loss(
            full_logits, base_full, targets
        )
        loss_ref = nn_func.cross_entropy(
            full_logits.reshape(-1, constants.N_ARROW_CLASSES),
            targets.reshape(-1),
            ignore_index=-100,
        )
        torch.testing.assert_close(loss_default, loss_ref)

        # Cost-weighted + kind-CE + tap confusion + DPO yields finite non-zero gradients.
        loss_cfg = meta_stacker_training.MetaStackerLossConfig(
            hs_target_weight=1.5,
            jmp_target_weight=1.3,
            hold_span_bonus=0.5,
            kind_ce_weight=0.25,
            dpo_weight=0.35,
            dpo_beta=1.5,
            hs_dpo_weight=1.5,
            jmp_dpo_weight=1.2,
            other_dpo_weight=0.1,
            tap_confusion_penalty=0.2,
        )
        traj_w = torch.ones((bsz, t_len), dtype=torch.float32)
        traj_w[0, 0] = 1.4
        mdl.zero_grad()
        delta_2 = mdl(base_k, cand_xf, step_xf)
        full_2 = mdl.apply_full_logits(base_full, top_idx, delta_2)
        loss_dpo = meta_stacker_training.compute_meta_stacker_loss(
            full_2, base_full, targets, loss_cfg=loss_cfg, traj_weights=traj_w
        )
        self.assertTrue(torch.isfinite(loss_dpo))
        loss_dpo.backward()
        grads = [p.grad for p in mdl.parameters() if p.grad is not None]
        self.assertTrue(len(grads) > 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))

        # All-ignored target batch produces finite zero loss safely.
        all_ign = torch.full_like(targets, -100)
        z_loss = meta_stacker_training.compute_meta_stacker_loss(
            full_2.detach(), base_full, all_ign, loss_cfg=loss_cfg
        )
        self.assertEqual(float(z_loss.item()), 0.0)

    def test_rollout_chart_item_scheduled_sampling_masks_illegal_gt(self) -> None:
        # GT: step 0 hold_start (128), step 1 hold_end (192), step 2 tap (64), step 3 tap (16).
        # Model strongly favors single tap (64), so with ss_prob=1.0 it drops step 0 hold_start,
        # making GT hold_end (192) at step 1 illegal and masked to -100.
        chart = _make_chart([128, 192, 64, 16])
        logits_m1 = np.full((4, constants.N_ARROW_CLASSES), -6.0, dtype=np.float32)
        logits_m1[:, 64] = 4.0
        logits_m2 = logits_m1.copy()
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            weights=(0.5, 0.5),
            dropout=0.0,
        ).eval()
        rng = np.random.default_rng(13)
        item = meta_stacker_training.build_rollout_chart_item(
            mdl,
            [logits_m1, logits_m2],
            chart,
            scheduled_sampling_prob=1.0,
            rng=rng,
            sample_stochastic=False,
            hold_span_bonus=0.5,
        )
        self.assertEqual(item["targets"][0], 128)
        self.assertEqual(item["targets"][1], -100)
        self.assertEqual(item["targets"][2], 64)
        self.assertEqual(item["targets"][3], 16)
        self.assertGreater(float(item["traj_weights"][0]), 1.0)

    def test_stage1_jitter_config_validation_and_default_off_parity(self) -> None:
        default_cfg = meta_stacker_training.Stage1JitterConfig()
        self.assertFalse(default_cfg.is_active)
        self.assertTrue(
            meta_stacker_training.Stage1JitterConfig(dt_jitter_sec=0.01).is_active
        )
        self.assertTrue(
            meta_stacker_training.Stage1JitterConfig(onset_drop_prob=0.1).is_active
        )
        self.assertTrue(
            meta_stacker_training.Stage1JitterConfig(onset_insert_prob=0.1).is_active
        )
        with self.assertRaises(ValueError):
            meta_stacker_training.Stage1JitterConfig(dt_jitter_sec=-0.01)
        with self.assertRaises(ValueError):
            meta_stacker_training.Stage1JitterConfig(onset_drop_prob=1.2)
        with self.assertRaises(ValueError):
            meta_stacker_training.Stage1JitterConfig(onset_insert_prob=-0.1)
        with self.assertRaises(ValueError):
            meta_stacker_training.Stage1JitterConfig(insert_logit_noise_std=-0.1)

        chart = _make_chart([128, 192, 64, 16, 4, 1])
        logits = [
            np.full((6, constants.N_ARROW_CLASSES), -2.0, dtype=np.float32),
            np.full((6, constants.N_ARROW_CLASSES), -2.0, dtype=np.float32),
        ]
        rng_ref = np.random.default_rng(101)
        rng_a = np.random.default_rng(101)
        rng_b = np.random.default_rng(101)

        out_none, ch_none, chg_none = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=None, rng=rng_a
        )
        out_off, ch_off, chg_off = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=default_cfg, rng=rng_b
        )
        self.assertFalse(chg_none)
        self.assertFalse(chg_off)
        self.assertIs(ch_none, chart)
        self.assertIs(ch_off, chart)
        np.testing.assert_array_equal(out_none[0], logits[0])
        np.testing.assert_array_equal(out_off[0], logits[0])
        # Inactive jitter must not consume any RNG draws.
        expected_rand = rng_ref.random()
        self.assertEqual(rng_a.random(), expected_rand)
        self.assertEqual(rng_b.random(), expected_rand)

        # Empty chart is handled safely without touching RNG.
        empty_chart = _make_chart([])
        empty_logits = [np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)]
        _, ch_empty, chg_empty = meta_stacker_training.apply_stage1_chart_jitter(
            empty_logits,
            empty_chart,
            jitter_cfg=meta_stacker_training.Stage1JitterConfig(dt_jitter_sec=0.02),
            rng=rng_a,
        )
        self.assertFalse(chg_empty)
        self.assertIs(ch_empty, empty_chart)
        self.assertEqual(rng_a.random(), rng_ref.random())

    def test_stage1_jitter_deterministic_seeding_and_perturbations(self) -> None:
        chart = _make_chart([128, 0, 192, 64, 16, 4, 1, 65])
        rng_l = np.random.default_rng(5)
        logits = [
            rng_l.normal(size=(8, constants.N_ARROW_CLASSES)).astype(np.float32)
            for _ in range(2)
        ]
        cfg = meta_stacker_training.Stage1JitterConfig(
            dt_jitter_sec=0.02,
            onset_drop_prob=0.2,
            onset_insert_prob=0.25,
            insert_logit_noise_std=0.1,
        )
        jit_1, ch_1, chg_1 = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=cfg, rng=np.random.default_rng(999)
        )
        jit_2, ch_2, chg_2 = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=cfg, rng=np.random.default_rng(999)
        )
        jit_3, ch_3, _ = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=cfg, rng=np.random.default_rng(1000)
        )
        self.assertEqual(chg_1, chg_2)
        np.testing.assert_array_equal(jit_1[0], jit_2[0])
        np.testing.assert_array_equal(ch_1.times_sec, ch_2.times_sec)
        np.testing.assert_array_equal(ch_1.beats, ch_2.beats)
        np.testing.assert_array_equal(ch_1.delta_beat_prev, ch_2.delta_beat_prev)
        np.testing.assert_array_equal(ch_1.delta_beat_next, ch_2.delta_beat_next)
        np.testing.assert_array_equal(ch_1.arrow_codes, ch_2.arrow_codes)
        self.assertFalse(np.array_equal(ch_1.beats, ch_3.beats))

        # Pure timing jitter preserves step count/codes and monotonicity.
        dt_cfg = meta_stacker_training.Stage1JitterConfig(dt_jitter_sec=0.025)
        jit_dt, ch_dt, chg_dt = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=dt_cfg, rng=np.random.default_rng(42)
        )
        self.assertFalse(chg_dt)
        self.assertEqual(ch_dt.n_steps, chart.n_steps)
        self.assertEqual(jit_dt[0].shape[0], chart.n_steps)
        np.testing.assert_array_equal(ch_dt.arrow_codes, chart.arrow_codes)
        self.assertTrue(np.all(np.diff(ch_dt.times_sec) >= 0.0))
        self.assertTrue(np.all(np.diff(ch_dt.beats) >= 0.0))
        self.assertFalse(np.allclose(ch_dt.delta_beat_prev, chart.delta_beat_prev))

        # Extreme dropout (prob=1.0) still preserves at least one valid step.
        drop_all_cfg = meta_stacker_training.Stage1JitterConfig(onset_drop_prob=1.0)
        jit_da, ch_da, chg_da = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=drop_all_cfg, rng=np.random.default_rng(7)
        )
        self.assertTrue(chg_da)
        self.assertEqual(ch_da.n_steps, 1)
        self.assertEqual(jit_da[0].shape[0], 1)

        # Pure insertion marks inserted steps with -100 and keeps trajectory weights safe.
        ins_cfg = meta_stacker_training.Stage1JitterConfig(onset_insert_prob=1.0)
        jit_ins, ch_ins, chg_ins = meta_stacker_training.apply_stage1_chart_jitter(
            logits, chart, jitter_cfg=ins_cfg, rng=np.random.default_rng(11)
        )
        self.assertTrue(chg_ins)
        self.assertEqual(ch_ins.n_steps, 2 * chart.n_steps - 1)
        self.assertEqual(jit_ins[0].shape[0], ch_ins.n_steps)
        self.assertEqual(int(np.sum(ch_ins.arrow_codes == -100)), chart.n_steps - 1)
        tw_ins = meta_stacker_training.compute_trajectory_step_weights(
            ch_ins.arrow_codes, hold_span_bonus=0.5
        )
        self.assertEqual(tw_ins.shape, (ch_ins.n_steps,))
        np.testing.assert_allclose(tw_ins[ch_ins.arrow_codes == -100], 1.0)

    def test_rollout_item_handles_stage1_drop_and_insert_legality(self) -> None:
        # Hold_start (128) followed by hold_end (192) and taps; dropping step 0
        # makes hold_end illegal, while inserted steps carry -100 safely.
        chart = _make_chart([128, 192, 64, 16, 4])
        logits = [
            np.full((5, constants.N_ARROW_CLASSES), -5.0, dtype=np.float32),
            np.full((5, constants.N_ARROW_CLASSES), -5.0, dtype=np.float32),
        ]
        for arr in logits:
            arr[:, 64] = 3.0
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            weights=(0.5, 0.5),
            dropout=0.0,
        ).eval()

        # Default-OFF parity at ss_prob=0.5.
        item_none = meta_stacker_training.build_rollout_chart_item(
            mdl,
            logits,
            chart,
            scheduled_sampling_prob=0.5,
            rng=np.random.default_rng(21),
            stage1_jitter_cfg=None,
        )
        item_off = meta_stacker_training.build_rollout_chart_item(
            mdl,
            logits,
            chart,
            scheduled_sampling_prob=0.5,
            rng=np.random.default_rng(21),
            stage1_jitter_cfg=meta_stacker_training.Stage1JitterConfig(),
        )
        for key in ("cand_xf", "step_xf", "targets", "traj_weights"):
            np.testing.assert_array_equal(item_none[key], item_off[key])

        # With drop+insert at ss_prob=0.0, structural changes route through causal
        # legality masking cleanly without out-of-bounds indexing on -100.
        item_struct = meta_stacker_training.build_rollout_chart_item(
            mdl,
            logits,
            chart,
            scheduled_sampling_prob=0.0,
            rng=np.random.default_rng(5),
            stage1_jitter_cfg=meta_stacker_training.Stage1JitterConfig(
                dt_jitter_sec=0.01,
                onset_drop_prob=0.4,
                onset_insert_prob=0.5,
            ),
        )
        self.assertTrue(np.all(np.isfinite(item_struct["cand_xf"])))
        self.assertTrue(np.all(np.isfinite(item_struct["step_xf"])))
        self.assertTrue(np.any(item_struct["targets"] == -100))

    def test_train_meta_stacker_fold_default_parity_determinism_and_grads(self) -> None:
        tr_items = [
            _make_synthetic_item(
                [128, 0, 192, 64, 16, 4], song_key=f"s_tr_{i}", seed=10 + i
            )
            for i in range(4)
        ]
        va_items = [
            _make_synthetic_item([64, 16, 4, 1, 65, 16], song_key="s_va_0", seed=99)
        ]
        common_kw = {
            "n_models": 2,
            "top_k": 8,
            "seq_dim": 16,
            "model_families": ("k4_ddcl", "k4_itgpt"),
            "model_backbones": ("mert", "muq"),
            "use_kind_calibration_features": True,
            "weights": (0.5, 0.5),
            "epochs": 2,
            "lr": 2e-3,
            "weight_decay": 1e-2,
            "dropout": 0.0,
            "batch_charts": 2,
            "seed": 42,
            "device": torch.device("cpu"),
            "loss_cfg": meta_stacker_training.MetaStackerLossConfig(
                hold_span_bonus=0.4,
                kind_ce_weight=0.1,
                dpo_weight=0.25,
            ),
            "rollout_ss_prob": 0.5,
            "rollout_chart_frac": 0.5,
        }
        va_none, _, mdl_none = meta_stacker_training.train_meta_stacker_fold(
            tr_items, va_items, stage1_jitter_cfg=None, **common_kw
        )
        va_off, _, mdl_off = meta_stacker_training.train_meta_stacker_fold(
            tr_items,
            va_items,
            stage1_jitter_cfg=meta_stacker_training.Stage1JitterConfig(),
            **common_kw,
        )
        np.testing.assert_allclose(va_none[0], va_off[0], atol=0.0, rtol=0.0)
        for k, v in mdl_none.state_dict().items():
            torch.testing.assert_close(v, mdl_off.state_dict()[k])

        jitter_cfg = meta_stacker_training.Stage1JitterConfig(
            dt_jitter_sec=0.015,
            onset_drop_prob=0.2,
            onset_insert_prob=0.2,
        )
        va_j1, _, mdl_j1 = meta_stacker_training.train_meta_stacker_fold(
            tr_items, va_items, stage1_jitter_cfg=jitter_cfg, **common_kw
        )
        va_j2, _, mdl_j2 = meta_stacker_training.train_meta_stacker_fold(
            tr_items, va_items, stage1_jitter_cfg=jitter_cfg, **common_kw
        )
        np.testing.assert_allclose(va_j1[0], va_j2[0], atol=0.0, rtol=0.0)
        self.assertTrue(np.all(np.isfinite(va_j1[0])))
        for k, v in mdl_j1.state_dict().items():
            self.assertTrue(torch.isfinite(v).all(), k)
            torch.testing.assert_close(v, mdl_j2.state_dict()[k])
        # Perturbed training must differ from unjittered training and move head weights.
        self.assertFalse(np.allclose(va_none[0], va_j1[0]))
        head_w = mdl_j1.state_dict()["head.3.weight"]
        self.assertGreater(float(head_w.abs().sum().item()), 0.0)

    def test_train_selection_meta_stacker_cli_exposes_stage1_jitter_flags(self) -> None:
        import contextlib
        import importlib.util
        import io

        repo_root = pathlib.Path(__file__).resolve().parents[2]
        script = repo_root / "scripts" / "train_selection_meta_stacker.py"
        spec = importlib.util.spec_from_file_location(
            "train_selection_meta_stacker_cli_mod", script
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as exc:
            mod.main(["--help"])
        self.assertEqual(exc.exception.code, 0)
        help_text = buf.getvalue()
        for flag in (
            "--stage1_dt_jitter_sec",
            "--stage1_onset_drop_prob",
            "--stage1_onset_insert_prob",
        ):
            self.assertIn(flag, help_text)

    def test_rollout_chart_item_matches_step_reference_and_stochastic(self) -> None:
        codes = [128, 0, 192, 64, 16, 4, 65, 1]
        chart = _make_chart(codes)
        rng_l = np.random.default_rng(77)
        logits = [
            rng_l.normal(0.0, 1.5, size=(len(codes), constants.N_ARROW_CLASSES)).astype(
                np.float32
            )
            for _ in range(2)
        ]
        mdl = meta_stacker.CausalEnsembleMetaStacker(
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            weights=(0.6, 0.4),
            dropout=0.0,
        ).eval()
        with torch.no_grad():
            last_lin = mdl.head[-1]
            assert isinstance(last_lin, torch.nn.Linear)
            torch.nn.init.normal_(last_lin.weight, mean=0.0, std=0.1)
            mdl.alpha.fill_(1.05)

        item = meta_stacker_training.build_rollout_chart_item(
            mdl,
            logits,
            chart,
            scheduled_sampling_prob=0.5,
            rng=np.random.default_rng(31),
            sample_stochastic=False,
            hold_span_bonus=0.25,
        )
        # Re-run step-by-step reference using the exact same RNG sequence.
        rng_ref = np.random.default_rng(31)
        use_pred_ref = rng_ref.random(len(codes)) < 0.5
        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
        fs = hold_state.FootStanceState()
        hidden: torch.Tensor | None = None
        alpha_f = float(mdl.alpha.item())
        for t in range(len(codes)):
            is_last = t == len(codes) - 1
            sf = meta_stacker.build_step_cand_features(
                [m[t] for m in logits],
                weights=mdl.weights,
                model_families=mdl.model_families,
                model_backbones=mdl.model_backbones,
                use_kind_calibration_features=True,
                holding=holding,
                is_last_step=is_last,
                progress=float(t) / float(len(codes) - 1),
                delta_beat_prev=float(chart.delta_beat_prev[t]),
                delta_beat_next=float(chart.delta_beat_next[t]),
                difficulty=chart.difficulty,
                foot_state=fs,
                step_beat=float(chart.beats[t]),
                step_time_sec=float(chart.times_sec[t]),
                top_k=mdl.top_k,
                scores_are_logits=True,
            )
            np.testing.assert_array_equal(item["top_idx"][t], sf.top_idx)
            np.testing.assert_array_equal(item["cand_valid"][t], sf.cand_valid)
            np.testing.assert_allclose(item["cand_xf"][t], sf.cand_xf, atol=1e-5)
            np.testing.assert_allclose(item["step_xf"][t], sf.step_xf, atol=1e-5)

            legal = hold_state.valid_action_mask(holding, is_last_step=is_last)
            gt_c = int(codes[t])
            gt_ok = bool(legal[gt_c])
            self.assertEqual(int(item["targets"][t]), gt_c if gt_ok else -100)

            dz, hidden = mdl.forward_step(
                torch.from_numpy(sf.base_lp_topk[None, :]),
                torch.from_numpy(sf.cand_xf[None, :, :]),
                torch.from_numpy(sf.step_xf[None, :]),
                hidden=hidden,
                cand_valid_mask=torch.from_numpy(sf.cand_valid[None, :]),
            )
            step_l = (sf.base_lp_full * alpha_f).copy()
            np.add.at(step_l, sf.top_idx, dz[0].detach().numpy())
            pred_c = int(np.argmax(np.where(legal, step_l, -1e9)))
            chosen = pred_c if (bool(use_pred_ref[t]) or not gt_ok) else gt_c
            holding = hold_state.update_hold_state(holding, chosen)
            fs = hold_state.update_foot_stance_state(
                fs, chosen, float(chart.beats[t]), float(chart.times_sec[t])
            )

        # Stochastic rollout and variable-length batched fold training stay finite/deterministic.
        stoch = meta_stacker_training.build_rollout_chart_item(
            mdl,
            logits,
            chart,
            scheduled_sampling_prob=0.5,
            rng=np.random.default_rng(19),
            sample_stochastic=True,
        )
        self.assertTrue(np.all(np.isfinite(stoch["cand_xf"])))
        self.assertTrue(np.all(np.isfinite(stoch["step_xf"])))

        var_tr = [
            _make_synthetic_item(
                [128, 0, 192, 64, 16][: 4 + (i % 2)], song_key=f"vt_{i}", seed=i
            )
            for i in range(6)
        ]
        var_va = [
            _make_synthetic_item([64, 16, 4, 1], song_key="vv_0", seed=50),
            _make_synthetic_item([128, 0, 192, 64, 16, 4, 1], song_key="vv_1", seed=51),
        ]
        va_dt_only, _, _ = meta_stacker_training.train_meta_stacker_fold(
            var_tr,
            var_va,
            n_models=2,
            top_k=8,
            seq_dim=16,
            model_families=("k4_ddcl", "k4_itgpt"),
            model_backbones=("mert", "muq"),
            use_kind_calibration_features=True,
            weights=(0.5, 0.5),
            epochs=2,
            lr=2e-3,
            weight_decay=1e-2,
            dropout=0.0,
            batch_charts=2,
            seed=7,
            device=torch.device("cpu"),
            rollout_ss_prob=0.3,
            rollout_chart_frac=0.5,
            stage1_jitter_cfg=meta_stacker_training.Stage1JitterConfig(
                dt_jitter_sec=0.012
            ),
        )
        self.assertEqual(len(va_dt_only), 2)
        self.assertEqual(va_dt_only[0].shape, (4, constants.N_ARROW_CLASSES))
        self.assertEqual(va_dt_only[1].shape, (7, constants.N_ARROW_CLASSES))


if __name__ == "__main__":
    unittest.main()
