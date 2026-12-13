from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.selection import config, constants, datasets, hold_state
from stepcovnet.stacking import meta_stacker, meta_stacker_features


class MetaStackerFeaturesTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        for mod in (meta_stacker, meta_stacker_features):
            self.assertTrue(all(not sym.startswith("_") for sym in mod.__all__))
            for sym in mod.__all__:
                self.assertTrue(hasattr(mod, sym), sym)
        self.assertTrue(
            set(meta_stacker_features.__all__).issubset(set(meta_stacker.__all__))
        )

    def test_difficulty_dims_weights_and_families(self) -> None:
        self.assertEqual(meta_stacker_features.difficulty_to_index("beginner"), 0)
        self.assertEqual(meta_stacker_features.difficulty_to_index("HARD"), 3)
        self.assertEqual(meta_stacker_features.difficulty_to_index("unknown"), 3)
        self.assertEqual(meta_stacker_features.cand_feature_dim(4), 33)
        self.assertEqual(meta_stacker_features.step_feature_dim(4), 21 + 2 * 33)
        self.assertEqual(
            meta_stacker_features.cand_feature_dim(
                4, use_kind_calibration_features=True
            ),
            39,
        )
        self.assertEqual(
            meta_stacker_features.step_feature_dim(
                4, use_kind_calibration_features=True
            ),
            36 + 2 * 39,
        )

        w = meta_stacker_features.normalize_weights(3, [2.0, 1.0, 1.0])
        np.testing.assert_allclose(w, [0.5, 0.25, 0.25])
        np.testing.assert_allclose(
            meta_stacker_features.normalize_weights(2, None), [0.5, 0.5]
        )
        with self.assertRaises(ValueError):
            meta_stacker_features.normalize_weights(0, None)
        with self.assertRaises(ValueError):
            meta_stacker_features.normalize_weights(2, [1.0])
        with self.assertRaises(ValueError):
            meta_stacker_features.normalize_weights(2, [-1.0, 1.0])

        self.assertEqual(meta_stacker_features.resolve_family_groups(2, None), [])
        self.assertEqual(meta_stacker_features.resolve_family_groups(2, ["a", "a"]), [])
        self.assertEqual(
            meta_stacker_features.resolve_family_groups(3, ["a", "b", "a"]),
            [[0, 2], [1]],
        )
        with self.assertRaises(ValueError):
            meta_stacker_features.resolve_family_groups(2, ["a"])

        self.assertEqual(meta_stacker_features.resolve_backbone_groups(2, None), [])
        self.assertEqual(
            meta_stacker_features.resolve_backbone_groups(2, ["mert", "mert"]), []
        )
        bb_grps = meta_stacker_features.resolve_backbone_groups(
            3, ["muq", "mert", "muq"]
        )
        self.assertEqual(bb_grps, [[1], [0, 2]])
        self.assertEqual(
            meta_stacker_features.resolve_backbone_groups(
                3, ["dual_ssl", "muq", "mert"]
            ),
            [[2], [1], [0]],
        )
        self.assertEqual(
            meta_stacker_features.resolve_backbone_groups(2, ["dual_ssl", "mert"]),
            [[1], [0]],
        )
        self.assertEqual(
            meta_stacker_features.resolve_backbone_groups(2, ["dual_ssl", "muq"]),
            [[1], [0]],
        )
        self.assertEqual(
            meta_stacker_features.resolve_backbone_groups(2, ["dual_ssl", "dual_ssl"]),
            [],
        )
        with self.assertRaises(ValueError):
            meta_stacker_features.resolve_backbone_groups(2, ["mert"])

        bb_w = meta_stacker_features.compute_backbone_weights(
            3, np.array([0.2, 0.5, 0.3]), bb_grps
        )
        self.assertIsNotNone(bb_w)
        assert bb_w is not None
        np.testing.assert_allclose(bb_w[0], [0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(bb_w[1], [0.4, 0.0, 0.6], atol=1e-6)
        self.assertEqual(
            meta_stacker_features.infer_model_backbone("models/foo_muq/best.pt"),
            "muq",
        )
        self.assertEqual(
            meta_stacker_features.infer_model_backbone("experiments/foo_mert/best.pt"),
            "mert",
        )
        single_mert_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="mert",
                mert_file_suffix=".mert_l2_6_10_16.npy",
            ),
            model=config.SelectionModelConfig(),
            run=config.SelectionRunConfig(),
        )
        dual_ssl_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type="mert",
                mert_file_suffix=".mert_l2_6_10_16.npy",
                secondary_mert_file_suffix=".muq.npy",
            ),
            model=config.SelectionModelConfig(),
            run=config.SelectionRunConfig(),
        )
        self.assertEqual(
            meta_stacker_features.infer_model_backbone(
                "experiments/foo_mert/best.pt", single_mert_exp
            ),
            "mert",
        )
        self.assertEqual(
            meta_stacker_features.infer_model_backbone(
                "experiments/foo_mert/best.pt", dual_ssl_exp
            ),
            "dual_ssl",
        )

    def test_crossed_row_and_step_vs_chart_features_small(self) -> None:
        out_row = np.ones((constants.N_ARROW_CLASSES,), dtype=np.float32)
        meta_stacker_features.fill_step_crossed_row(out_row, None, 0.5, 0.25)
        np.testing.assert_array_equal(out_row, np.zeros_like(out_row))

        fs = hold_state.FootStanceState()
        fs_after = hold_state.update_foot_stance_state(fs, 1, 0.0, 0.0)
        meta_stacker_features.fill_step_crossed_row(out_row, fs_after, 0.5, 0.25)
        self.assertTrue(np.all((out_row == 0.0) | (out_row == 1.0)))

        n_steps, n_models = 6, 2
        rng = np.random.default_rng(5)
        scores = [
            rng.normal(size=(n_steps, constants.N_ARROW_CLASSES)).astype(np.float32)
            for _ in range(n_models)
        ]
        chart = datasets.SelectionChart(
            song_key="mini_msf",
            difficulty="challenge",
            meter=12,
            bpm=140.0,
            density=3.0,
            times_sec=np.arange(n_steps, dtype=np.float64) * 0.2,
            beats=np.arange(n_steps, dtype=np.float64) * 0.5,
            arrow_codes=np.array([64, 16, 4, 1, 64, 16], dtype=np.int64),
            delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
            audio_path="",
            panel_recency=np.ones((n_steps, constants.N_PANELS), dtype=np.float32),
        )
        t_idx, b_lp, c_xf, s_xf, c_val, full_lp = (
            meta_stacker_features.build_chart_cand_features(
                scores,
                chart,
                model_families=["f1", "f2"],
                top_k=8,
                scores_are_logits=True,
            )
        )
        self.assertEqual(t_idx.shape, (n_steps, 8))
        self.assertEqual(b_lp.shape, (n_steps, 8))
        self.assertEqual(
            c_xf.shape, (n_steps, 8, meta_stacker_features.cand_feature_dim(2))
        )
        self.assertEqual(
            s_xf.shape, (n_steps, meta_stacker_features.step_feature_dim(2))
        )
        self.assertEqual(c_val.shape, (n_steps, 8))
        self.assertEqual(full_lp.shape, (n_steps, constants.N_ARROW_CLASSES))

        step_feats = meta_stacker_features.build_step_cand_features(
            [s[0] for s in scores],
            model_families=["f1", "f2"],
            holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
            is_last_step=False,
            progress=0.0,
            delta_beat_prev=0.5,
            delta_beat_next=0.5,
            difficulty="challenge",
            foot_state=None,
            step_beat=0.0,
            step_time_sec=0.0,
            top_k=8,
            scores_are_logits=True,
        )
        np.testing.assert_array_equal(step_feats.top_idx, t_idx[0])
        np.testing.assert_allclose(step_feats.cand_xf, c_xf[0], atol=1e-6)

        t_idx_kc, _, c_xf_kc, s_xf_kc, _, _ = (
            meta_stacker_features.build_chart_cand_features(
                scores,
                chart,
                model_families=["f1", "f2"],
                model_backbones=["mert", "muq"],
                use_kind_calibration_features=True,
                top_k=8,
                scores_are_logits=True,
            )
        )
        self.assertEqual(
            c_xf_kc.shape,
            (
                n_steps,
                8,
                meta_stacker_features.cand_feature_dim(
                    2, use_kind_calibration_features=True
                ),
            ),
        )
        self.assertEqual(
            s_xf_kc.shape,
            (
                n_steps,
                meta_stacker_features.step_feature_dim(
                    2, use_kind_calibration_features=True
                ),
            ),
        )
        step_feats_kc = meta_stacker_features.build_step_cand_features(
            [s[0] for s in scores],
            model_families=["f1", "f2"],
            model_backbones=["mert", "muq"],
            use_kind_calibration_features=True,
            holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
            is_last_step=False,
            progress=0.0,
            delta_beat_prev=0.5,
            delta_beat_next=0.5,
            difficulty="challenge",
            foot_state=None,
            step_beat=0.0,
            step_time_sec=0.0,
            top_k=8,
            scores_are_logits=True,
        )
        np.testing.assert_array_equal(step_feats_kc.top_idx, t_idx_kc[0])
        np.testing.assert_allclose(step_feats_kc.cand_xf, c_xf_kc[0], atol=1e-6)
        np.testing.assert_allclose(step_feats_kc.step_xf, s_xf_kc[0], atol=1e-6)

        # 3-backbone mixed ensemble: ["dual_ssl", "muq", "mert"] must compare mert - muq.
        scores_3 = [
            rng.normal(size=(n_steps, constants.N_ARROW_CLASSES)).astype(np.float32),
            rng.normal(size=(n_steps, constants.N_ARROW_CLASSES)).astype(np.float32),
            rng.normal(size=(n_steps, constants.N_ARROW_CLASSES)).astype(np.float32),
        ]
        # Give dual_ssl (index 0) a distinct spike on jump code 65 so any accidental
        # inclusion in [0] - [1] would corrupt the mert - muq difference.
        scores_3[0][:, 65] += 8.0
        scores_3[1][:, 16] += 3.0
        scores_3[2][:, 64] += 4.0
        t_idx_3, _, c_xf_3, s_xf_3, _, _ = (
            meta_stacker_features.build_chart_cand_features(
                scores_3,
                chart,
                model_backbones=["dual_ssl", "muq", "mert"],
                use_kind_calibration_features=True,
                top_k=8,
                scores_are_logits=True,
            )
        )
        step_3 = meta_stacker_features.build_step_cand_features(
            [s[0] for s in scores_3],
            model_backbones=["dual_ssl", "muq", "mert"],
            use_kind_calibration_features=True,
            holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
            is_last_step=False,
            progress=0.0,
            delta_beat_prev=0.5,
            delta_beat_next=0.5,
            difficulty="challenge",
            foot_state=None,
            step_beat=0.0,
            step_time_sec=0.0,
            top_k=8,
            scores_are_logits=True,
        )
        np.testing.assert_array_equal(step_3.top_idx, t_idx_3[0])
        np.testing.assert_allclose(step_3.cand_xf, c_xf_3[0], atol=1e-6)
        np.testing.assert_allclose(step_3.step_xf, s_xf_3[0], atol=1e-6)

        # Verify analytic mert - muq (idx 2 minus idx 1) on cand_xf[-3:] & step_xf[30:36].
        p_3, _ = meta_stacker_features.groups.normalize_model_distributions(
            [s[0] for s in scores_3], is_logits=True
        )
        p_mert = p_3[2, step_3.top_idx]
        p_muq = p_3[1, step_3.top_idx]
        np.testing.assert_allclose(step_3.cand_xf[:, -3], p_mert - p_muq, atol=1e-6)
        np.testing.assert_allclose(
            step_3.cand_xf[:, -2],
            np.log(np.clip(p_mert, 1e-9, 1.0)) - np.log(np.clip(p_muq, 1e-9, 1.0)),
            atol=1e-6,
        )
        nk_oh = meta_stacker_features._NOTE_KIND_ONEHOT
        nk_mert_minus_muq = (p_3[2] - p_3[1]) @ nk_oh
        np.testing.assert_allclose(step_3.step_xf[30:35], nk_mert_minus_muq, atol=1e-6)
        np.testing.assert_allclose(
            step_3.step_xf[35],
            0.5 * np.sum(np.abs(nk_mert_minus_muq)),
            atol=1e-6,
        )

        # Verify GPU path in CausalEnsembleMetaStacker matches CPU mert - muq contrast.
        mdl_3 = meta_stacker.CausalEnsembleMetaStacker(
            n_models=3,
            seq_dim=16,
            dropout=0.0,
            model_backbones=("dual_ssl", "muq", "mert"),
            use_kind_calibration_features=True,
        ).eval()
        w_t, nk_oh_t, _, _ = mdl_3._ensure_gpu_meta_buffers(
            torch.device("cpu"), [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        )
        probs_t = torch.from_numpy(p_3.astype(np.float32)).unsqueeze(0)
        base_p_t = torch.einsum("m,bmc->bc", w_t, probs_t)
        base_p_t = base_p_t / base_p_t.sum(dim=-1, keepdim=True)
        top_idx_t = torch.from_numpy(step_3.top_idx).unsqueeze(0)
        base_lp_k_t = torch.log(torch.gather(base_p_t, -1, top_idx_t))
        p_mk_t = torch.gather(probs_t, -1, top_idx_t.unsqueeze(1).expand(1, 3, 8))
        gpu_cand_extra, gpu_step_extra = mdl_3._compute_kind_cal_gpu_extras(
            probs=probs_t,
            base_p=base_p_t,
            base_lp_k=base_lp_k_t,
            p_mk=p_mk_t,
            top_idx=top_idx_t,
            nk_onehot=nk_oh_t,
        )
        np.testing.assert_allclose(
            gpu_cand_extra[0].numpy(), step_3.cand_xf[:, -6:], atol=1e-6
        )
        np.testing.assert_allclose(
            gpu_step_extra[0, -6:].numpy(), step_3.step_xf[30:36], atol=1e-6
        )

        # Verify 2-backbone pairing ["dual_ssl", "mert"] works cleanly.
        _, _, c_xf_2d, s_xf_2d, _, _ = meta_stacker_features.build_chart_cand_features(
            [scores_3[2], scores_3[0]],
            chart,
            model_backbones=["mert", "dual_ssl"],
            use_kind_calibration_features=True,
            top_k=8,
            scores_are_logits=True,
        )
        self.assertEqual(
            c_xf_2d.shape,
            (
                n_steps,
                8,
                meta_stacker_features.cand_feature_dim(
                    2, use_kind_calibration_features=True
                ),
            ),
        )
        self.assertEqual(
            s_xf_2d.shape,
            (
                n_steps,
                meta_stacker_features.step_feature_dim(
                    2, use_kind_calibration_features=True
                ),
            ),
        )

    def test_fill_step_crossed_row_exact_parity(self) -> None:
        rng = np.random.default_rng(17)
        out_row = np.empty((constants.N_ARROW_CLASSES,), dtype=np.float32)
        for held_opts in (
            (),
            ((0, "L"),),
            ((3, "R"),),
            ((1, "L"), (2, "R")),
            ((2, "L"), (0, "?")),
            ((1, "R"), (3, "L")),
        ):
            for last_foot in (None, "L", "R"):
                for fl in (None, 0, 1, 2, 3):
                    for fr in (None, 0, 1, 2, 3):
                        if rng.random() > 0.35 and not held_opts:
                            continue
                        prev_p = int(rng.integers(0, 4))
                        st = hold_state.FootStanceState(
                            last_foot=last_foot,
                            foot_l_panel=fl,
                            foot_r_panel=fr,
                            held_owner=held_opts,
                            prev_panel=prev_p,
                            prev_single_beat=10.0,
                            prev_single_time=5.0,
                        )
                        for sb, st_t in ((10.2, 5.1), (11.0, 5.5), (None, 5.1)):
                            meta_stacker_features.fill_step_crossed_row(
                                out_row, st, sb, st_t
                            )
                            ref = np.zeros(
                                (constants.N_ARROW_CLASSES,), dtype=np.float32
                            )
                            for (
                                code_i
                            ) in meta_stacker_features.constants._SINGLE_PRESS_CODES:
                                nxt = hold_state.update_foot_stance_state(
                                    st, code_i, sb, st_t
                                )
                                if hold_state.is_crossed_stance(nxt):
                                    ref[code_i] = 1.0
                            np.testing.assert_array_equal(out_row, ref)

    def test_vectorized_chart_features_exact_step_parity_with_holds(self) -> None:
        codes = [128, 0, 192, 65, 32, 0, 48, 16, 4, 1]
        n_steps = len(codes)
        n_models = 3
        rng = np.random.default_rng(123)
        scores = [
            rng.normal(size=(n_steps, constants.N_ARROW_CLASSES)).astype(np.float32)
            for _ in range(n_models)
        ]
        chart = datasets.SelectionChart(
            song_key="mini_holds",
            difficulty="hard",
            meter=10,
            bpm=135.0,
            density=2.5,
            times_sec=np.arange(n_steps, dtype=np.float64) * 0.22,
            beats=np.arange(n_steps, dtype=np.float64) * 0.5,
            arrow_codes=np.asarray(codes, dtype=np.int64),
            delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
            delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
            beat_phase=np.zeros((n_steps,), dtype=np.float32),
            hold_states=np.zeros((n_steps, constants.N_PANELS), dtype=np.float32),
            audio_path="",
            panel_recency=np.ones((n_steps, constants.N_PANELS), dtype=np.float32),
        )
        t_idx, b_lp, c_xf, s_xf, c_val, full_lp = (
            meta_stacker_features.build_chart_cand_features(
                scores,
                chart,
                weights=(0.5, 0.3, 0.2),
                model_families=("ddcl", "itgpt", "gla"),
                model_backbones=("mert", "muq", "muq"),
                use_kind_calibration_features=True,
                top_k=10,
                scores_are_logits=True,
            )
        )

        holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
        fs = hold_state.FootStanceState()
        for t in range(n_steps):
            sf = meta_stacker_features.build_step_cand_features(
                [m[t] for m in scores],
                weights=(0.5, 0.3, 0.2),
                model_families=("ddcl", "itgpt", "gla"),
                model_backbones=("mert", "muq", "muq"),
                use_kind_calibration_features=True,
                holding=holding,
                is_last_step=(t == n_steps - 1),
                progress=float(t) / float(n_steps - 1),
                delta_beat_prev=float(chart.delta_beat_prev[t]),
                delta_beat_next=float(chart.delta_beat_next[t]),
                difficulty=chart.difficulty,
                foot_state=fs,
                step_beat=float(chart.beats[t]),
                step_time_sec=float(chart.times_sec[t]),
                top_k=10,
                scores_are_logits=True,
            )
            np.testing.assert_array_equal(sf.top_idx, t_idx[t])
            np.testing.assert_array_equal(sf.cand_valid, c_val[t])
            np.testing.assert_allclose(sf.base_lp_topk, b_lp[t], atol=1e-6)
            np.testing.assert_allclose(sf.base_lp_full, full_lp[t], atol=1e-6)
            np.testing.assert_allclose(sf.cand_xf, c_xf[t], atol=1e-5)
            np.testing.assert_allclose(sf.step_xf, s_xf[t], atol=1e-5)
            code = int(codes[t])
            holding = hold_state.update_hold_state(holding, code)
            fs = hold_state.update_foot_stance_state(
                fs, code, float(chart.beats[t]), float(chart.times_sec[t])
            )

        empty_chart = datasets.SelectionChart(
            song_key="empty",
            difficulty="hard",
            meter=10,
            bpm=135.0,
            density=0.0,
            times_sec=np.zeros((0,), dtype=np.float64),
            beats=np.zeros((0,), dtype=np.float64),
            arrow_codes=np.zeros((0,), dtype=np.int64),
            delta_beat_prev=np.zeros((0,), dtype=np.float32),
            delta_beat_next=np.zeros((0,), dtype=np.float32),
            beat_phase=np.zeros((0,), dtype=np.float32),
            hold_states=np.zeros((0, constants.N_PANELS), dtype=np.float32),
            audio_path="",
        )
        static_empty = meta_stacker_features.build_chart_static_features(
            [np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)],
            empty_chart,
            top_k=8,
        )
        self.assertEqual(static_empty.top_idx.shape, (0, 8))
        self.assertEqual(static_empty.top_w.shape, (0, 8))


if __name__ == "__main__":
    unittest.main()
