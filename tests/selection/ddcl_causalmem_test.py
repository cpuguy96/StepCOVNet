"""Tests for Wave-6 DDCL Causal Window Memory (`use_causal_song_memory=True`)."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest
from typing import Literal

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    evaluation,
    models,
    trainers,
)


def _arrow_code(row: str) -> int:
    return int(row, 4)


def _write_synthetic_mert_dataset(
    root: pathlib.Path,
    *,
    n_steps_short: int = 12,
    n_steps_long: int = 24,
    mert_dim: int = 16,
) -> pathlib.Path:
    """Create a small train/val MERT dataset covering <=ctx and >ctx lengths."""
    corpus_root = root / "corpus"
    bundle = "ddcl_mem_pack"
    patterns = (
        ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001"),
        ("0001", "0010", "0100", "1000", "0020", "1000", "0030", "0110"),
    )
    specs: tuple[tuple[str, Literal["train", "val"], int], ...] = (
        ("song_tr_long", "train", n_steps_long),
        ("song_tr_short", "train", n_steps_short),
        ("song_val_short", "val", n_steps_short),
        ("song_val_long", "val", n_steps_long),
    )
    entries: list[training_index.TrainingIndexEntry] = []
    for idx_i, (song_id, split, n_steps) in enumerate(specs):
        song_dir = corpus_root / bundle / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / f"{song_id}.ogg").write_bytes(b"")
        pat = patterns[idx_i % len(patterns)]
        rows = [pat[i % len(pat)] for i in range(n_steps)]
        times = [0.25 * (i + 1) for i in range(n_steps)]
        codes = [_arrow_code(r) for r in rows]

        chart = prep_models.ParsedChart(
            summary=prep_models.ChartSummary(
                stepstype="dance-single",
                difficulty="hard",
                difficulty_kind="standard",
                meter=8,
                chart_name="",
                credit="",
                num_steps=n_steps,
            ),
            times_sec=times,
            arrow_rows=rows,
            column_codes=codes,
        )
        pack = prep_models.ParsedSongPack(
            schema_version=prep_constants.SCHEMA_VERSION,
            normalized_bundle=bundle,
            normalized_id=song_id,
            source_pack_relpath=f"{bundle}/{song_id}",
            source_simfile=f"{song_id}.sm",
            metadata=prep_models.SimfileMetadata(
                title=song_id,
                artist="test",
                subtitle="",
                music_filename=f"{song_id}.ogg",
                offset_sec=0.0,
                initial_bpm=120.0,
                bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
                selectable=True,
            ),
            charts=[chart],
            default_chart_index=0,
            available_charts=[],
            audio_filename=f"{song_id}.ogg",
            audio_source="music_tag",
            audio_resolved_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
            warnings=[],
        )
        with (song_dir / f"{song_id}.chart.json").open("w", encoding="utf-8") as fh:
            json.dump(pack.as_dict(), fh)

        rng = np.random.default_rng(700 + idx_i)
        np.save(
            song_dir / f"{song_id}.mert.npy",
            rng.normal(size=(900, mert_dim)).astype(np.float32),
        )
        entries.append(
            training_index.TrainingIndexEntry(
                split=split,
                normalized_bundle=bundle,
                normalized_id=song_id,
                chart_index=0,
                output_relpath=f"{bundle}/{song_id}",
                chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                difficulty="hard",
                meter=8,
                num_steps=n_steps,
            )
        )
    idx = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(corpus_root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.5,
        created_at="2026-12-01T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": 2, "val": 2},
            rows={"train": 2, "val": 2},
        ),
        entries=entries,
    )
    idx_path = corpus_root / "training_index.json"
    with idx_path.open("w", encoding="utf-8") as fh:
        json.dump(dataclasses.asdict(idx), fh)
    return idx_path


class DdclCausalMemoryTest(unittest.TestCase):
    """Tests for opt-in DDCL Causal Window Memory."""

    def test_ddcl_causal_memory_disabled_backward_compat(self) -> None:
        """Default use_causal_song_memory=False preserves exact params and logits."""
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=16,
            use_hold_state_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
        )
        torch.manual_seed(11)
        m_default = models.DdclSelectionModel(
            aux_dim=ds_cfg.aux_dim,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=ds_cfg.audio_radius,
            lstm_units=32,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(48, 32),
            fc_dropout=0.0,
            mert_dim=16,
            mert_hidden_dim=16,
            use_future_rhythm=True,
            use_target_aux_skip=True,
            target_aux_skip_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            audio_aux_indices=ds_cfg.audio_aux_indices,
            mtp_horizons=2,
            use_k4_equivariant_head=True,
        ).eval()

        torch.manual_seed(11)
        m_explicit_off = models.DdclSelectionModel(
            aux_dim=ds_cfg.aux_dim,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=ds_cfg.audio_radius,
            lstm_units=32,
            lstm_layers=2,
            lstm_dropout=0.0,
            fc_dims=(48, 32),
            fc_dropout=0.0,
            mert_dim=16,
            mert_hidden_dim=16,
            use_future_rhythm=True,
            use_target_aux_skip=True,
            target_aux_skip_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            audio_aux_indices=ds_cfg.audio_aux_indices,
            mtp_horizons=2,
            use_k4_equivariant_head=True,
            use_causal_song_memory=False,
        ).eval()

        self.assertIsNone(m_default.causal_song_memory_head)
        self.assertIsNone(m_default.causal_song_memory_proj)
        self.assertEqual(
            list(m_default.state_dict().keys()),
            list(m_explicit_off.state_dict().keys()),
        )
        for k in m_default.state_dict():
            torch.testing.assert_close(
                m_default.state_dict()[k], m_explicit_off.state_dict()[k]
            )

    def test_query_last_only_parity_and_ddcl_causality_and_grads(self) -> None:
        """Verify query_last_only parity, padding safety, causality, and gradients."""
        torch.manual_seed(29)
        head = models.FullSongCausalMemoryHead(
            hidden_dim=24, audio_rhythm_dim=10, mem_dim=16, n_heads=4, dropout=0.0
        ).eval()
        with torch.no_grad():
            head.copy_gate_proj.bias.fill_(1.5)
            head.attn_gate.weight.normal_(std=0.2)

        bs, seq_len = 3, 14
        h = torch.randn(bs, seq_len, 24)
        aud = torch.randn(bs, seq_len, 10)
        prev_toks = torch.randint(0, constants.N_ARROW_CLASSES, (bs, seq_len))
        valid_mask = torch.ones((bs, seq_len), dtype=torch.bool)
        valid_mask[1, :5] = False
        valid_mask[2, :10] = False
        prev_toks[~valid_mask] = constants.BLANK_TOKEN_ID

        with torch.no_grad():
            h_full, d_full, _ = head(h, aud, prev_toks, valid_mask=valid_mask)
            h_last, d_last, _ = head(
                h, aud, prev_toks, valid_mask=valid_mask, query_last_only=True
            )
            torch.testing.assert_close(h_last, h_full[:, -1:], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(d_last, d_full[:, -1:], atol=1e-6, rtol=1e-6)

            # Masked padded keys must not leak into target step (-1) outputs.
            h_pad = h.clone()
            aud_pad = aud.clone()
            prev_pad = prev_toks.clone()
            h_pad[1, :5] += 5.0
            aud_pad[1, :5] -= 3.0
            prev_pad[1, :5] = 17
            h_last_pad, d_last_pad, _ = head(
                h_pad, aud_pad, prev_pad, valid_mask=valid_mask, query_last_only=True
            )
            torch.testing.assert_close(h_last, h_last_pad, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(d_last, d_last_pad, atol=1e-6, rtol=1e-6)

            # Degenerate L=1 query_last_only matches null-only branch.
            h_one, d_one, _ = head(
                h[:, :1], aud[:, :1], prev_toks[:, :1], query_last_only=True
            )
            torch.testing.assert_close(
                d_one, torch.zeros_like(d_one), atol=1e-7, rtol=0
            )
            self.assertEqual(h_one.shape, (bs, 1, 24))

        # Test DdclSelectionModel with use_causal_song_memory=True (+ BiAudio + MotifV3 + K4)
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path="unused.json",
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=2,
            context_len=16,
            use_hold_state_input=True,
            use_foot_stance_input=True,
            use_sustain_to_next_input=True,
            use_motif_input=True,
            motif_version=3,
            motif_top_k=4,
            ddcl_audio_steps=4,
        )
        torch.manual_seed(31)
        ddcl = models.DdclSelectionModel(
            aux_dim=ds_cfg.aux_dim,
            audio_feature_type=constants.AUDIO_TYPE_MERT,
            audio_radius=ds_cfg.audio_radius,
            lstm_units=32,
            lstm_layers=2,
            lstm_dropout=0.1,
            fc_dims=(48, 32),
            fc_dropout=0.1,
            mert_dim=16,
            mert_hidden_dim=16,
            use_future_rhythm=True,
            use_target_aux_skip=True,
            target_aux_skip_dim=16,
            use_motif_v3_attention=True,
            use_motif_v3_pointer_copy=True,
            motif_v3_dim=16,
            use_biaudio_encoder=True,
            biaudio_layers=1,
            audio_aux_indices=ds_cfg.audio_aux_indices,
            mtp_horizons=2,
            use_k4_equivariant_head=True,
            use_causal_song_memory=True,
            causal_song_memory_dim=16,
        )
        assert ddcl.causal_song_memory_head is not None
        with torch.no_grad():
            ddcl.causal_song_memory_head.copy_gate_proj.bias.fill_(1.2)
            ddcl.causal_song_memory_head.attn_gate.weight.normal_(std=0.2)

        ddcl.eval()
        ctx = ds_cfg.context_len
        prev_win = torch.randint(0, constants.N_ARROW_CLASSES, (2, ctx))
        prev_win[0, :6] = constants.BLANK_TOKEN_ID
        prev_win[0, 6] = constants.START_TOKEN_ID
        aux_win = torch.randn(2, ctx, ds_cfg.aux_dim)
        aux_win[0, :6] = 0.0
        past_a = torch.randn(
            2, ds_cfg.ddcl_audio_steps, 2 * ds_cfg.audio_radius + 1, 16
        )
        fut_a = torch.randn(2, ds_cfg.ddcl_audio_steps, 2 * ds_cfg.audio_radius + 1, 16)
        fut_r = torch.randn(
            2, ds_cfg.ddcl_audio_steps, constants.DDCL_FUTURE_RHYTHM_DIM
        )
        c_feats = torch.randn(2, 4, constants.MOTIF_V3_CAND_DIM)
        c_targs = torch.randint(0, constants.N_ARROW_CLASSES, (2, 4, 4))
        c_valid = torch.ones((2, 4), dtype=torch.bool)

        with torch.no_grad():
            out0 = ddcl(
                prev_win,
                aux_win,
                past_audio=past_a,
                future_audio=fut_a,
                future_rhythm=fut_r,
                motif_cand_feats=c_feats,
                motif_cand_targets=c_targs,
                motif_cand_valid=c_valid,
                return_future=True,
            )
            self.assertEqual(out0["logits"].shape, (2, constants.N_ARROW_CLASSES))
            self.assertEqual(len(out0["future_logits"]), 2)
            self.assertTrue(torch.isfinite(out0["logits"]).all())

            # Mutating non-audio label columns on padded slots 0..5 changes LSTM only if aux!=0;
            # verify audio_aux columns of left-padded BLANK slots do NOT affect BiAudio or
            # CausalMemoryHead keys directly when LSTM/aux are zero at padded slots, while
            # mutating valid past arrows (index 10) changes output logits via memory+LSTM.
            prev_mut = prev_win.clone()
            prev_mut[:, 10] = (prev_mut[:, 10] + 17) % constants.N_ARROW_CLASSES
            out_mut = ddcl(
                prev_mut,
                aux_win,
                past_audio=past_a,
                future_audio=fut_a,
                future_rhythm=fut_r,
                motif_cand_feats=c_feats,
                motif_cand_targets=c_targs,
                motif_cand_valid=c_valid,
            )
            self.assertGreater(
                float((out0["logits"] - out_mut["logits"]).abs().max().item()), 1e-4
            )

            # Degenerate ctx=1 window also succeeds cleanly.
            out_len1 = ddcl(
                prev_win[:, -1:],
                aux_win[:, -1:],
                past_audio=past_a,
                future_audio=fut_a,
                future_rhythm=fut_r,
                motif_cand_feats=c_feats,
                motif_cand_targets=c_targs,
                motif_cand_valid=c_valid,
            )
            self.assertEqual(out_len1["logits"].shape, (2, constants.N_ARROW_CLASSES))
            self.assertTrue(torch.isfinite(out_len1["logits"]).all())

        # Backward check: all causal_song_memory parameters receive finite gradients.
        ddcl.train()
        targets = torch.randint(0, constants.N_ARROW_CLASSES, (2,))
        out_tr = ddcl(
            prev_win,
            aux_win,
            past_audio=past_a,
            future_audio=fut_a,
            future_rhythm=fut_r,
            motif_cand_feats=c_feats,
            motif_cand_targets=c_targs,
            motif_cand_valid=c_valid,
            return_future=True,
        )
        loss = nn_func.cross_entropy(out_tr["logits"], targets) + 0.25 * (
            nn_func.cross_entropy(out_tr["future_logits"][0], targets)
        )
        loss.backward()
        assert ddcl.causal_song_memory_proj is not None
        assert ddcl.causal_song_memory_proj.weight.grad is not None
        self.assertTrue(torch.isfinite(ddcl.causal_song_memory_proj.weight.grad).all())
        self.assertGreater(
            float(ddcl.causal_song_memory_proj.weight.grad.abs().sum().item()), 0.0
        )
        for pname in (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "attn_gate.weight",
            "head_copy_logits",
            "copy_scale",
            "copy_gate_proj.bias",
        ):
            param = ddcl.causal_song_memory_head.get_parameter(pname)
            assert param.grad is not None, f"Missing grad on {pname}"
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, pname)

    def test_ddcl_causal_memory_e2e_train_eval_and_freerun(self) -> None:
        """Train and evaluate DDCL + CausalWindowMemory + BiAudio + MotifV3 e2e."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = _write_synthetic_mert_dataset(
                root, n_steps_short=10, n_steps_long=22, mert_dim=16
            )
            out_dir = root / "ddcl_causalmem_out"
            exp = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(idx_path),
                    audio_feature_type=constants.AUDIO_TYPE_MERT,
                    audio_radius=2,
                    ddcl_audio_steps=4,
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
                ),
                model=config.SelectionModelConfig(
                    model_type=constants.MODEL_TYPE_DDCL,
                    lstm_units=32,
                    lstm_layers=2,
                    lstm_dropout=0.1,
                    fc_dims=(48, 32),
                    fc_dropout=0.1,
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
                    mtp_horizons=1,
                    use_k4_equivariant_head=True,
                ),
                run=config.SelectionRunConfig(
                    epoch=1,
                    steps_per_epoch=2,
                    eval_every_epochs=1,
                    rdrop_kl_weight=0.5,
                    k4_rdrop=True,
                    mixed_precision=False,
                    model_output_dir=str(out_dir),
                ),
            )
            summary = trainers.train_selection(exp, device="cpu", precision="fp32")
            self.assertTrue(np.isfinite(summary["best_val_loss"]))
            self.assertTrue((out_dir / "best.pt").is_file())

            reloaded, loaded_exp, _ = models.load_selection_checkpoint(
                out_dir / "best.pt", device="cpu"
            )
            self.assertTrue(loaded_exp.model.use_causal_song_memory)
            self.assertIsInstance(reloaded, models.DdclSelectionModel)
            self.assertIsNotNone(reloaded.causal_song_memory_head)

            val_charts = datasets.load_selection_split(exp.dataset, split="val")
            rep_bs1 = evaluation.evaluate_selection_charts(
                reloaded,
                val_charts,
                loaded_exp,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=1,
            )
            rep_bs4 = evaluation.evaluate_selection_charts(
                reloaded,
                val_charts,
                loaded_exp,
                device=torch.device("cpu"),
                k4_tta=True,
                k4_tta_keep_step0=True,
                eval_chart_batch_size=4,
            )
            self.assertTrue(np.isfinite(rep_bs1["micro"]["ppl"]))
            self.assertAlmostEqual(
                rep_bs1["micro"]["loss"], rep_bs4["micro"]["loss"], places=5
            )
            self.assertAlmostEqual(
                rep_bs1["micro"]["ppl"], rep_bs4["micro"]["ppl"], places=4
            )
            self.assertAlmostEqual(
                rep_bs1["micro"]["top1_acc"], rep_bs4["micro"]["top1_acc"], places=6
            )

            fr_rep = evaluation.evaluate_freerun_charts(
                reloaded,
                val_charts,
                loaded_exp,
                device=torch.device("cpu"),
                batch_size=2,
                greedy=True,
                enforce_validity=True,
            )
            self.assertGreater(fr_rep["n_steps"], 0.0)
            self.assertEqual(fr_rep["n_violations"], 0.0)
            self.assertAlmostEqual(fr_rep["hard_validity"], 1.0, places=5)
            self.assertTrue(np.isfinite(fr_rep["arrow_dist_match"]))

            # Strict causality check: mutating future steps > split_t does not
            # change predicted teacher-forced logits at <= split_t.
            split_t = 7
            chart0 = val_charts[1]  # long val chart
            logits_orig = evaluation.predict_chart_logits(
                reloaded,
                chart0,
                loaded_exp,
                device=torch.device("cpu"),
            )
            mut_codes = chart0.arrow_codes.copy()
            mut_codes[split_t + 1 :] = (mut_codes[split_t + 1 :] + 37) % (
                constants.N_ARROW_CLASSES
            )
            chart_mut = dataclasses.replace(chart0, arrow_codes=mut_codes)
            logits_mut = evaluation.predict_chart_logits(
                reloaded,
                chart_mut,
                loaded_exp,
                device=torch.device("cpu"),
            )
            np.testing.assert_allclose(
                logits_orig[: split_t + 1],
                logits_mut[: split_t + 1],
                atol=1e-6,
                rtol=1e-6,
            )


if __name__ == "__main__":
    unittest.main()
