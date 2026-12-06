from __future__ import annotations

import dataclasses
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np
import torch

from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    models,
)
from tests.selection._selection_test_helpers import (
    _SMALL_DDCL_MERT_HIDDEN,
    _SMALL_MERT_DIM,
    _slice_selection_chart,
    _write_synthetic_selection_dataset,
)


class RsiSpeedupPr6DdclEvalAndCollationTest(unittest.TestCase):
    """Parity tests for flattened DDCL val batching, v3 cache cap, and pre-allocated collation."""

    def test_ddcl_flattened_eval_parity_and_chunk_packing(self) -> None:
        """Verify flattened DDCL val batching matches batch_size=1 within 1e-5."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            mert_ds = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            mert_mc = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=32,
                lstm_layers=1,
                lstm_dropout=0.0,
                ddcl_mert_hidden_dim=_SMALL_DDCL_MERT_HIDDEN,
                fc_dims=(32, 32),
                fc_dropout=0.0,
                use_ddcl_future_rhythm=True,
                use_ddcl_target_aux_skip=True,
                ddcl_target_aux_skip_dim=16,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=16,
                use_biaudio_encoder=True,
                biaudio_layers=1,
                mert_dim=_SMALL_MERT_DIM,
            )
            mel_ds = dataclasses.replace(
                mert_ds,
                audio_feature_type="mel",
                use_mert_accent_input=False,
                use_sustain_to_next_input=False,
            )
            mel_mc = dataclasses.replace(
                mert_mc,
                convlstm_filters=(4, 8),
                mert_dim=constants.MERT_DIM,
            )

            dev = torch.device("cpu")
            for tag, ds_cfg, mc_cfg in (
                ("mert", mert_ds, mert_mc),
                ("mel", mel_ds, mel_mc),
            ):
                with self.subTest(audio=tag):
                    exp_eval = config.SelectionExperimentConfig(
                        dataset=ds_cfg,
                        model=mc_cfg,
                        run=config.SelectionRunConfig(
                            epoch=1,
                            steps_per_epoch=2,
                            eval_every_epochs=1,
                            mixed_precision=False,
                            model_output_dir=str(root / f"ddcl_{tag}"),
                            seed=103,
                        ),
                    )
                    torch.manual_seed(103)
                    m_eval = models.build_selection_model(exp_eval)
                    m_eval.eval()
                    val_ch = datasets.load_selection_split(
                        exp_eval.dataset, split="val"
                    )[0]
                    # 141 total non-empty steps across 7 charts + 1 empty chart (> 128 CPU chunk).
                    mixed_charts = [
                        _slice_selection_chart(val_ch, 15),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 0),
                        _slice_selection_chart(val_ch, 9),
                        _slice_selection_chart(val_ch, 21),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 24),
                        _slice_selection_chart(val_ch, 24),
                    ]
                    for use_k4, corr in (
                        (False, constants.GROUNDING_NONE),
                        (True, constants.GROUNDING_NONE),
                        (False, constants.GROUNDING_SHUFFLE),
                    ):
                        rep_ref = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            audio_corruption=corr,
                            seed=77,
                            k4_tta=use_k4,
                            k4_tta_keep_step0=use_k4,
                            precision="fp32",
                            eval_chart_batch_size=1,
                        )
                        fwd_shapes: list[int] = []
                        orig_forward = m_eval.forward

                        def _spy_forward(
                            *args: Any,
                            _orig: Any = orig_forward,
                            _shapes: list[int] = fwd_shapes,
                            **kwargs: Any,
                        ) -> dict[str, torch.Tensor]:
                            _shapes.append(int(args[0].shape[0]))
                            return _orig(*args, **kwargs)

                        with mock.patch.object(
                            m_eval, "forward", side_effect=_spy_forward
                        ):
                            rep_flat = evaluation.evaluate_selection_charts(
                                m_eval,
                                mixed_charts,
                                exp_eval,
                                device=dev,
                                audio_corruption=corr,
                                seed=77,
                                k4_tta=use_k4,
                                k4_tta_keep_step0=use_k4,
                                precision="fp32",
                                eval_chart_batch_size=16,
                            )
                        expected_fwd = 5 if use_k4 else 2
                        self.assertEqual(len(fwd_shapes), expected_fwd)
                        for sec in ("micro", "macro"):
                            for key, ref_val in rep_ref[sec].items():
                                if isinstance(ref_val, int):
                                    self.assertEqual(rep_flat[sec][key], ref_val)
                                else:
                                    self.assertAlmostEqual(
                                        rep_flat[sec][key],
                                        ref_val,
                                        delta=1e-3 if key == "ppl" else 1e-5,
                                    )

                    # Also verify TPU fixed-shape (128) tail padding path produces exact parity.
                    tpu_shapes: list[int] = []
                    orig_fwd2 = m_eval.forward

                    def _spy_tpu_forward(
                        *args: Any,
                        _orig: Any = orig_fwd2,
                        _shapes: list[int] = tpu_shapes,
                        **kwargs: Any,
                    ) -> dict[str, torch.Tensor]:
                        _shapes.append(int(args[0].shape[0]))
                        return _orig(*args, **kwargs)

                    rep_ref_tpu = evaluation.evaluate_selection_charts(
                        m_eval,
                        mixed_charts,
                        exp_eval,
                        device=dev,
                        k4_tta=True,
                        k4_tta_keep_step0=True,
                        precision="fp32",
                        eval_chart_batch_size=1,
                    )
                    with (
                        mock.patch.object(
                            evaluation.runtime, "is_tpu_device", return_value=True
                        ),
                        mock.patch.object(
                            evaluation.runtime,
                            "compile_for_device",
                            side_effect=lambda mod, *_a, **_kw: mod,
                        ),
                        mock.patch.object(
                            m_eval, "forward", side_effect=_spy_tpu_forward
                        ),
                    ):
                        rep_tpu_flat = evaluation.evaluate_selection_charts(
                            m_eval,
                            mixed_charts,
                            exp_eval,
                            device=dev,
                            k4_tta=True,
                            k4_tta_keep_step0=True,
                            precision="fp32",
                            eval_chart_batch_size=16,
                        )
                    self.assertEqual(tpu_shapes, [128, 128, 128, 128, 128])
                    for sec in ("micro", "macro"):
                        for key, ref_val in rep_ref_tpu[sec].items():
                            if isinstance(ref_val, int):
                                self.assertEqual(rep_tpu_flat[sec][key], ref_val)
                            else:
                                self.assertAlmostEqual(
                                    rep_tpu_flat[sec][key],
                                    ref_val,
                                    delta=1e-3 if key == "ppl" else 1e-5,
                                )

    def test_sample_ddcl_and_sequence_batch_fixed_seed_parity_and_v3_cap(self) -> None:
        """Verify pre-allocated batch collation <=1e-6 parity and Motif-v3 prewarm cap."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_selection_dataset(
                root, with_mel=True, with_mert=True, mert_dim=_SMALL_MERT_DIM
            )
            ds_mert = config.SelectionDatasetConfig(
                training_index_path=str(idx_path),
                data_root=str(root),
                audio_feature_type="mert",
                audio_cache_dtype="float16",
                audio_radius=3,
                context_len=16,
                ddcl_audio_steps=4,
                batch_size=4,
                mirror_augment=True,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_difficulty_input=True,
                use_density_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
                use_motif_v3_prev_cont=True,
                use_motif_v3_rhythm_context=True,
                use_foot_stance_input=True,
                use_sustain_to_next_input=True,
                use_future_rhythm_lookahead=True,
            )
            ds_mel = dataclasses.replace(
                ds_mert,
                audio_feature_type="mel",
                use_mert_accent_input=False,
                use_sustain_to_next_input=False,
            )

            for tag, ds_cfg, pool_mert in (
                ("mert_pooled", ds_mert, True),
                ("mel_raw", ds_mel, False),
            ):
                with self.subTest(cfg=tag):
                    base_charts = datasets.load_selection_split(ds_cfg, split="train")
                    ch_full = base_charts[0]
                    # Mix full (>= ctx=16) and short (< ctx=16) charts to exercise
                    # both m==1 / m>1 groups and right-padding branches.
                    charts = [ch_full, _slice_selection_chart(ch_full, 9)]
                    kd_rng = np.random.default_rng(31)
                    probs_map = {}
                    for ch in charts:
                        p = kd_rng.uniform(
                            0.1, 1.0, size=(ch.n_steps, constants.N_ARROW_CLASSES)
                        ).astype(np.float32)
                        p /= p.sum(axis=-1, keepdims=True)
                        probs_map[(ch.song_key, ch.difficulty)] = (
                            datasets.TeacherChartDistribution(
                                n_steps=ch.n_steps,
                                probs=p.astype(np.float16),
                            )
                        )
                    bundle = datasets.TeacherKdBundle(
                        charts=probs_map, top_k=0, k4_tta=True
                    )

                    # 1) DDCL batch parity against explicit step-by-step reference.
                    seed = 2026
                    batch_size = 40
                    b_fast = datasets.sample_ddcl_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=batch_size,
                        include_future_rhythm=True,
                        teacher_bundle=bundle,
                        pool_ddcl_mert=pool_mert,
                    )
                    rng_ref = np.random.default_rng(seed)
                    chart_ids = rng_ref.choice(
                        len(charts), size=batch_size, replace=True
                    )
                    grouped: dict[int, list[int]] = {}
                    for cid in chart_ids:
                        cid_i = int(cid)
                        t = int(rng_ref.integers(0, charts[cid_i].n_steps))
                        grouped.setdefault(cid_i, []).append(t)
                    ref_parts = []
                    for cid_i, steps in grouped.items():
                        mode = int(rng_ref.choice(ds_cfg.mirror_modes))
                        ref_parts.append(
                            datasets.build_ddcl_step_examples(
                                charts[cid_i],
                                np.asarray(steps, dtype=np.int64),
                                ds_cfg,
                                mirror_mode=mode,
                                include_future_rhythm=True,
                                teacher_bundle=bundle,
                                pool_ddcl_mert=pool_mert,
                            )
                        )
                    b_ref = {
                        k: np.concatenate([p[k] for p in ref_parts], axis=0)
                        for k in ref_parts[0]
                    }
                    self.assertEqual(set(b_fast.keys()), set(b_ref.keys()))
                    for k, ref_arr in b_ref.items():
                        if np.issubdtype(ref_arr.dtype, np.floating):
                            np.testing.assert_allclose(
                                b_fast[k], ref_arr, atol=1e-6, rtol=1e-6
                            )
                        else:
                            np.testing.assert_array_equal(b_fast[k], ref_arr)

                    # 2) Sequence batch parity + determinism + short-chart padding sentinels.
                    seq_a = datasets.sample_sequence_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=24,
                        include_step_audio=True,
                        pool_step_mert=pool_mert,
                        teacher_bundle=bundle,
                    )
                    seq_b = datasets.sample_sequence_batch(
                        charts,
                        ds_cfg,
                        np.random.default_rng(seed),
                        batch_size=24,
                        include_step_audio=True,
                        pool_step_mert=pool_mert,
                        teacher_bundle=bundle,
                    )
                    self.assertEqual(set(seq_a.keys()), set(seq_b.keys()))
                    for k in seq_a:
                        if np.issubdtype(seq_a[k].dtype, np.floating):
                            np.testing.assert_allclose(
                                seq_a[k], seq_b[k], atol=1e-6, rtol=1e-6
                            )
                        else:
                            np.testing.assert_array_equal(seq_a[k], seq_b[k])

                    # Verify short-chart (len=9 < ctx=16) rows have exact right-padding sentinels.
                    short_rows = np.where(~seq_a["valid_mask"][:, -1])[0]
                    self.assertGreater(short_rows.size, 0)
                    r0 = int(short_rows[0])
                    self.assertTrue(
                        np.all(seq_a["prev_tokens"][r0, 9:] == constants.BLANK_TOKEN_ID)
                    )
                    self.assertTrue(np.all(seq_a["targets"][r0, 9:] == -100))
                    self.assertTrue(np.all(seq_a["aux"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["step_audio"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["teacher_probs"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["motif_cand_feats"][r0, 9:] == 0.0))
                    self.assertTrue(np.all(seq_a["motif_cand_targets"][r0, 9:] == 0))
                    self.assertTrue(np.all(~seq_a["motif_cand_valid"][r0, 9:]))

            # 3) precompute_selection_aux raises v3_cap >= 1_536 MiB when cap_bytes > 0.
            ch_cap = datasets.load_selection_split(ds_mert, split="val")[0]
            ch_cap._aux_cache.clear()
            ch_cap._motif_v3_cand_cache.clear()
            datasets.precompute_selection_aux([ch_cap], ds_mert, max_aux_cache_bytes=0)
            self.assertEqual(len(ch_cap._aux_cache), 0)
            self.assertEqual(len(ch_cap._motif_v3_cand_cache), 0)

            datasets.precompute_selection_aux(
                [ch_cap],
                ds_mert,
                max_aux_cache_bytes=512 * 1024 * 1024,
                max_v3_cache_bytes=None,
            )
            self.assertEqual(len(ch_cap._motif_v3_cand_cache), 4)
            sample_cf = next(iter(ch_cap._motif_v3_cand_cache.values()))[0]
            self.assertEqual(sample_cf.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
