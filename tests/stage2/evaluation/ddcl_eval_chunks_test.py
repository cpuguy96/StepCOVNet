from __future__ import annotations

import unittest

import numpy as np
import torch

from stepcovnet.stage2 import config, constants, datasets, models
from stepcovnet.stage2.evaluation import ddcl_eval_chunks


def _toy_chart(n_steps: int = 5) -> datasets.SelectionChart:
    return datasets.SelectionChart(
        song_key="song_ddcl",
        difficulty="Hard",
        meter=8,
        bpm=128.0,
        density=3.0,
        times_sec=np.linspace(0.0, 1.0, n_steps, dtype=np.float64),
        beats=np.linspace(0.0, 2.0, n_steps, dtype=np.float64),
        arrow_codes=np.full((n_steps,), 4, dtype=np.int64),
        delta_beat_prev=np.full((n_steps,), 0.5, dtype=np.float32),
        delta_beat_next=np.full((n_steps,), 0.5, dtype=np.float32),
        beat_phase=np.zeros((n_steps,), dtype=np.float32),
        hold_states=np.zeros((n_steps, 4), dtype=np.float32),
        audio_path="",
    )


class DdclEvalChunksTest(unittest.TestCase):
    def test_public_only_all_exports(self) -> None:
        self.assertTrue(all(not s.startswith("_") for s in ddcl_eval_chunks.__all__))
        for sym in ddcl_eval_chunks.__all__:
            self.assertTrue(hasattr(ddcl_eval_chunks, sym), sym)

    def test_target_steps_and_chunk_helpers(self) -> None:
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_target_steps=1,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        dev = torch.device("cpu")
        self.assertGreaterEqual(
            ddcl_eval_chunks.resolve_effective_ddcl_target_steps(0, exp, dev), 1
        )
        self.assertGreaterEqual(
            ddcl_eval_chunks.resolve_ddcl_unfold_anchor_batch_size(dev, 8, 1), 1
        )
        # AUDIO_TYPE_MEL hits gathered fallback (265-272) and corrupted/empty returns None (274)
        exp_mel = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_MEL,
                audio_radius=1,
                context_len=4,
                ddcl_audio_steps=2,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
            ),
            run=config.SelectionRunConfig(),
        )
        ch_mel = _toy_chart(3)
        ch_mel._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
        p_mel = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
            0,
            ch_mel,
            exp_mel,
            modes=(0,),
            device=dev,
            eval_amp=None,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            include_motif_v3=False,
            motif_v3_k=1,
        )
        assert p_mel is not None
        self.assertEqual(ddcl_eval_chunks.estimate_ddcl_payload_bytes({}), 0)
        # AUDIO_TYPE_MEL with GROUNDING_ZEROS hits all_step_audio non-None path
        self.assertIsNotNone(
            ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
                0,
                ch_mel,
                exp_mel,
                modes=(0,),
                device=dev,
                eval_amp=None,
                audio_corruption=constants.GROUNDING_ZEROS,
                seed=0,
                include_motif_v3=False,
                motif_v3_k=1,
            )
        )
        # Simulated CUDA >= 16 GiB without attention covers branch 451->453
        import types
        from unittest import mock

        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=types.SimpleNamespace(total_memory=24 * (1024**3)),
                autospec=True,
            ),
        ):
            self.assertGreaterEqual(
                ddcl_eval_chunks.resolve_ddcl_unfold_anchor_batch_size(
                    types.SimpleNamespace(type="cuda"),  # type: ignore[arg-type]
                    512,
                    1,
                    model_config=exp.model,
                ),
                1,
            )

        mdl = models.build_selection_model(exp).eval()
        ch = _toy_chart(5)
        payload = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
            0,
            ch,
            exp,
            modes=(0,),
            device=dev,
            eval_amp=None,
            audio_corruption=constants.GROUNDING_NONE,
            seed=0,
            include_motif_v3=False,
            motif_v3_k=1,
        )
        assert payload is not None
        self.assertGreater(ddcl_eval_chunks.estimate_ddcl_payload_bytes(payload), 0)

        aux_dim = datasets.build_aux_features(ch, exp.dataset).shape[1]
        prev_t = torch.zeros((2, 4), dtype=torch.long)
        aux_t = torch.zeros((2, 4, aux_dim), dtype=torch.float32)
        self.assertGreater(
            ddcl_eval_chunks.estimate_ddcl_device_batch_bytes(prev_t, aux_t, {}), 0
        )

        batch = {
            "prev_tokens": np.zeros((2, 4), dtype=np.int64),
            "aux": np.zeros((2, 4, aux_dim), dtype=np.float32),
        }
        logits = ddcl_eval_chunks.run_ddcl_step_batch(mdl, batch, dev, None)
        self.assertEqual(logits.shape, (2, constants.N_ARROW_CLASSES))

    def test_ddcl_eval_chunks_full_branch_coverage(self) -> None:
        import types
        from unittest import mock

        dev = torch.device("cpu")
        ch1 = _toy_chart(3)
        ch2 = _toy_chart(4)

        # ddcl_batch_to_device with audio, future_rhythm, motif_v3
        full_batch = {
            "prev_tokens": np.zeros((2, 4), dtype=np.int64),
            "aux": np.zeros((2, 4, 2), dtype=np.float32),
            "past_audio": np.zeros((2, 2, 3), dtype=np.float32),
            "future_audio": np.zeros((2, 2, 3), dtype=np.float32),
            "future_rhythm": np.zeros((2, 2, 3), dtype=np.float32),
            "motif_cand_feats": np.zeros((2, 2, 3), dtype=np.float32),
            "motif_cand_targets": np.zeros((2, 2, 4), dtype=np.int64),
            "motif_cand_valid": np.zeros((2, 2), dtype=bool),
        }
        pt, at, kw = ddcl_eval_chunks.ddcl_batch_to_device(full_batch, dev, None)
        self.assertIn("past_audio", kw)
        self.assertIn("future_rhythm", kw)
        self.assertIn("motif_cand_feats", kw)
        self.assertGreater(
            ddcl_eval_chunks.estimate_ddcl_device_batch_bytes(pt, at, kw), 0
        )
        # Non-tensor value in kwargs is ignored
        self.assertGreater(
            ddcl_eval_chunks.estimate_ddcl_device_batch_bytes(pt, at, {"k": 1}), 0
        )

        # record_ddcl_chunk_logits partial then complete
        active: dict[int, np.ndarray] = {}
        emitted: list[int] = []
        ddcl_eval_chunks.record_ddcl_chunk_logits(
            np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float32),
            [(0, 10, ch1, 0, 2)],
            2,
            (0,),
            active,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            on_chart_logits=lambda i, _c, _f, _m: emitted.append(i),
        )
        self.assertEqual(emitted, [])
        ddcl_eval_chunks.record_ddcl_chunk_logits(
            np.zeros((1, constants.N_ARROW_CLASSES), dtype=np.float32),
            [(0, 10, ch1, 2, 3)],
            1,
            (0,),
            active,
            k4_tta=False,
            k4_tta_blend_mode="logits",
            k4_tta_keep_step0=True,
            on_chart_logits=lambda i, _c, _f, _m: emitted.append(i),
        )
        self.assertEqual(emitted, [10])

        # iter_ddcl_eval_chunks with TPU padding and multi-mode merge
        exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_NONE,
                context_len=8,
                ddcl_audio_steps=2,
                ddcl_target_steps=4,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
                use_ddcl_future_rhythm=True,
            ),
            run=config.SelectionRunConfig(),
        )
        chunks_tpu = list(
            ddcl_eval_chunks.iter_ddcl_eval_chunks(
                [(0, ch1)],
                exp,
                modes=(0,),
                step_bs=8,
                target_rows=8,
                use_tpu=True,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                include_motif_v3=False,
                motif_v3_k=1,
            )
        )
        self.assertEqual(chunks_tpu[0][3]["prev_tokens"].shape[0], 8)
        chunks_m4 = list(
            ddcl_eval_chunks.iter_ddcl_eval_chunks(
                [(0, ch1), (1, ch2)],
                exp,
                modes=(0, 1, 2, 3),
                step_bs=5,
                target_rows=20,
                use_tpu=False,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                include_motif_v3=False,
                motif_v3_k=1,
            )
        )
        self.assertGreaterEqual(len(chunks_m4), 2)

        # build_ddcl_gpu_chart_payload with audio (k_steps=1, k_steps=2, gathered fallback, None), rhythm, motif_v3
        exp_m = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=1,
                ddcl_audio_steps=2,
                use_motif_input=True,
                motif_version=3,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
                use_ddcl_future_rhythm=True,
            ),
            run=config.SelectionRunConfig(),
        )
        ch1._song_audio_loader = lambda: np.zeros((20, 4), dtype=np.float32)
        with (
            mock.patch.object(
                datasets.SelectionChart,
                "get_ddcl_mert_pooled",
                return_value=np.zeros((3, 2, 4), dtype=np.float32),
                autospec=True,
            ),
            mock.patch.object(
                datasets.SelectionChart,
                "get_motif_v3_candidates",
                return_value=(
                    np.zeros((3, 2, 4), dtype=np.float32),
                    np.zeros((3, 2, 4), dtype=np.int64),
                    np.zeros((3, 2), dtype=bool),
                ),
                autospec=True,
            ),
        ):
            p_g = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
                0,
                ch1,
                exp_m,
                modes=(0,),
                device=dev,
                eval_amp=None,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                include_motif_v3=True,
                motif_v3_k=2,
            )
            assert p_g is not None
            self.assertGreater(ddcl_eval_chunks.estimate_ddcl_payload_bytes(p_g), 0)

        # Missing audio (load_song_audio returns None) returns None payload
        ch_no_aud = _toy_chart(3)
        with (
            mock.patch.object(
                datasets.SelectionChart,
                "get_ddcl_mert_pooled",
                side_effect=ValueError("no audio"),
                autospec=True,
            ),
            self.assertRaises(ValueError),
        ):
            ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
                0,
                ch_no_aud,
                exp_m,
                modes=(0,),
                device=dev,
                eval_amp=None,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                include_motif_v3=False,
                motif_v3_k=1,
            )

        exp_m1 = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                training_index_path="idx.json",
                audio_feature_type=constants.AUDIO_TYPE_MERT,
                context_len=4,
                ddcl_audio_steps=1,
            ),
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
                use_ddcl_future_rhythm=True,
            ),
            run=config.SelectionRunConfig(),
        )
        with mock.patch.object(
            datasets.SelectionChart,
            "get_ddcl_mert_pooled",
            return_value=np.zeros((3, 2, 4), dtype=np.float32),
            autospec=True,
        ):
            p_k1 = ddcl_eval_chunks.build_ddcl_gpu_chart_payload(
                0,
                ch1,
                exp_m1,
                modes=(0,),
                device=dev,
                eval_amp=None,
                audio_corruption=constants.GROUNDING_NONE,
                seed=0,
                include_motif_v3=False,
                motif_v3_k=1,
            )
            assert p_k1 is not None and p_k1["pad_aud_left"] is p_k1["pad_aud_right"]

        # build_unfolded_chunk_kwargs m_cnt=1 and m_cnt=4
        pa = torch.zeros((4, 2, 3))
        cf_l = [torch.zeros((4, 2, 3)) for _ in range(4)]
        ct_l = [torch.zeros((4, 2, 4), dtype=torch.long) for _ in range(4)]
        cv_l = [torch.zeros((4, 2), dtype=bool) for _ in range(4)]
        kw1 = ddcl_eval_chunks.build_unfolded_chunk_kwargs(
            idx_sel=slice(0, 2),
            batch_n=2,
            m_cnt=1,
            past_aud_all=pa,
            fut_aud_all=pa,
            fut_rhy_all=pa,
            cf_list=cf_l[:1],
            ct_list=ct_l[:1],
            cv_list=cv_l[:1],
            target_steps=2,
        )
        self.assertEqual(kw1["target_steps"], 2)
        kw4 = ddcl_eval_chunks.build_unfolded_chunk_kwargs(
            idx_sel=slice(0, 2),
            batch_n=2,
            m_cnt=4,
            past_aud_all=pa,
            fut_aud_all=pa,
            fut_rhy_all=pa,
            cf_list=cf_l,
            ct_list=ct_l,
            cv_list=cv_l,
            target_steps=None,
        )
        self.assertEqual(kw4["past_audio"].shape[0], 8)
        self.assertEqual(kw4["motif_cand_feats"].shape[0], 8)

        # resolve_effective_ddcl_target_steps & resolve_ddcl_unfold_anchor_batch_size
        self.assertEqual(
            ddcl_eval_chunks.resolve_effective_ddcl_target_steps(3, exp, dev), 3
        )
        self.assertGreaterEqual(
            ddcl_eval_chunks.resolve_effective_ddcl_target_steps(0, exp, dev), 4
        )
        exp_attn = config.SelectionExperimentConfig(
            dataset=exp.dataset,
            model=config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDCL,
                lstm_units=8,
                lstm_layers=1,
                convlstm_filters=(4, 4),
                ddcl_attn_layers=1,
            ),
            run=exp.run,
        )
        self.assertEqual(
            ddcl_eval_chunks.resolve_effective_ddcl_target_steps(0, exp_attn, dev), 4
        )
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                return_value=types.SimpleNamespace(total_memory=8 * 1024**3),
                autospec=True,
            ),
        ):
            self.assertEqual(
                ddcl_eval_chunks.resolve_ddcl_unfold_anchor_batch_size(
                    torch.device("cuda"), 512, 1, model_config=exp.model, k_eff=16
                ),
                64,
            )
        with (
            mock.patch.object(
                torch.cuda, "is_available", return_value=True, autospec=True
            ),
            mock.patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=RuntimeError("no prop"),
                autospec=True,
            ),
        ):
            self.assertGreaterEqual(
                ddcl_eval_chunks.resolve_ddcl_unfold_anchor_batch_size(
                    torch.device("cuda"), 512, 1, model_config=exp_attn.model, k_eff=8
                ),
                1,
            )


if __name__ == "__main__":
    unittest.main()
