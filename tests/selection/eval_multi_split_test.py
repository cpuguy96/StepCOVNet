"""Tests for single-pass --corpus_breakdown and --checkpoints dedup in selection.eval."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from stepcovnet.dataset_prep import constants as prep_constants
from stepcovnet.dataset_prep import models as prep_models
from stepcovnet.dataset_prep import training_index
from stepcovnet.selection import (
    config,
    constants,
    datasets,
    models,
)
from stepcovnet.selection import (
    eval as selection_eval,
)
from tests.selection.selection_test import _SMALL_MERT_DIM


def _write_corpus_dir(
    corpus_root: pathlib.Path,
    *,
    songs: list[tuple[str, str, str]],
    mert_dim: int = _SMALL_MERT_DIM,
) -> pathlib.Path:
    """Create a corpus directory with training_index.json, chart JSONs, and MERT .npy."""
    entries: list[training_index.TrainingIndexEntry] = []
    rng = np.random.default_rng(abs(hash(corpus_root.name)) % 10000 + 7)
    base_rows = ("1000", "0100", "0010", "0001", "2000", "0100", "3000", "1001")
    for song_idx, (bundle, song_id, split) in enumerate(songs):
        song_dir = corpus_root / bundle / song_id
        song_dir.mkdir(parents=True, exist_ok=True)
        audio_path = song_dir / f"{song_id}.ogg"
        audio_path.write_bytes(b"")

        rows: list[str] = list(base_rows * 2)  # 16 steps
        times = [0.5 * (i + 1) for i in range(len(rows))]
        codes = [int(r, 4) for r in rows]

        chart = prep_models.ParsedChart(
            summary=prep_models.ChartSummary(
                stepstype="dance-single",
                difficulty="hard",
                difficulty_kind="standard",
                meter=7 + song_idx,
                chart_name="",
                credit="",
                num_steps=len(rows),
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
                initial_bpm=120.0 + 10.0 * song_idx,
                bpm_segments=[
                    prep_models.BpmSegment(start_beat=0.0, bpm=120.0 + 10.0 * song_idx)
                ],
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

        n_frames = int(max(times) / constants.MEL_HOP_SEC) + 50
        mert = rng.normal(scale=0.5, size=(n_frames, mert_dim)).astype(np.float32)
        np.save(song_dir / f"{song_id}.mert.npy", mert)

        entries.append(
            training_index.TrainingIndexEntry(
                split=split,  # type: ignore[arg-type]
                normalized_bundle=bundle,
                normalized_id=song_id,
                chart_index=0,
                output_relpath=f"{bundle}/{song_id}",
                chart_relpath=f"{bundle}/{song_id}/{song_id}.chart.json",
                audio_relpath=f"{bundle}/{song_id}/{song_id}.ogg",
                difficulty="hard",
                meter=7 + song_idx,
                num_steps=len(rows),
            )
        )

    idx_path = corpus_root / "training_index.json"
    n_tr = sum(1 for _, _, s in songs if s == "train")
    n_va = sum(1 for _, _, s in songs if s == "val")
    idx_obj = training_index.TrainingIndex(
        schema_version=prep_constants.SCHEMA_VERSION,
        output_dir=str(corpus_root),
        split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
        split_seed=42,
        val_fraction=0.5,
        created_at="2026-11-28T00:00:00Z",
        counts=training_index.TrainingIndexCounts(
            songs={"train": n_tr, "val": n_va},
            rows={"train": n_tr, "val": n_va},
        ),
        entries=entries,
    )
    with idx_path.open("w", encoding="utf-8") as fh:
        json.dump(dataclasses.asdict(idx_obj), fh)
    return idx_path


class EvalMultiSplitAndCorpusBreakdownTest(unittest.TestCase):
    """Verify --corpus_breakdown parity and --checkpoints single-load + dedup."""

    def _assert_reports_close(
        self, got: dict[str, object], ref: dict[str, object]
    ) -> None:
        for sec in ("micro", "macro"):
            got_s = got[sec]
            ref_s = ref[sec]
            assert isinstance(got_s, dict) and isinstance(ref_s, dict)
            for k, ref_v in ref_s.items():
                if isinstance(ref_v, int):
                    self.assertEqual(got_s[k], ref_v)
                else:
                    tol = max(1e-5, 1e-5 * abs(float(ref_v))) if k == "ppl" else 1e-5
                    self.assertAlmostEqual(float(got_s[k]), float(ref_v), delta=tol)

    def test_corpus_breakdown_matches_separate_evals_and_dedups_checkpoints(
        self,
    ) -> None:
        """Check --corpus_breakdown parity vs standalone splits, --checkpoints single load & dedup."""
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            final_root = root / "final_data"
            frax_root = root / "literature_fraxtil_orig"
            final_idx = _write_corpus_dir(
                final_root,
                songs=[
                    ("itl_online_2026", "song_tr_a", "train"),
                    ("itl_online_2026", "song_va_f1", "val"),
                    ("vocaloid_project_pad_pack_4th", "song_va_f2", "val"),
                ],
            )
            frax_idx = _write_corpus_dir(
                frax_root,
                songs=[
                    ("fraxtil_s_arrow_arrangements", "song_tr_x", "train"),
                    ("fraxtil_s_arrow_arrangements", "song_va_x1", "val"),
                    # Bundle name does NOT start with 'fraxtil' (like tsunamix_iii).
                    ("tsunamix_iii", "song_va_x2", "val"),
                ],
            )

            ds_all = config.SelectionDatasetConfig(
                training_index_path=str(final_idx),
                data_root=str(final_root),
                extra_sources=((str(frax_idx), str(frax_root)),),
                audio_feature_type="mert",
                audio_radius=3,
                context_len=8,
                ddcl_audio_steps=4,
                batch_size=2,
                use_beat_phase=True,
                use_hold_state_input=True,
                use_panel_recency_input=True,
                use_mert_accent_input=True,
                use_motif_input=True,
                motif_version=3,
                motif_top_k=4,
                motif_min_lag_beats=1.0,
                motif_min_sim=0.0,
            )
            mc_cfg = config.SelectionModelConfig(
                model_type=constants.MODEL_TYPE_DDC,
                lstm_units=24,
                lstm_layers=1,
                lstm_dropout=0.0,
                use_ddc_step_mert=True,
                mert_dim=_SMALL_MERT_DIM,
                ddc_step_mert_bottleneck_dim=8,
                use_motif_v3_attention=True,
                use_motif_v3_pointer_copy=True,
                motif_v3_dim=12,
                use_causal_song_memory=True,
                causal_song_memory_dim=12,
            )
            exp_all = config.SelectionExperimentConfig(
                dataset=ds_all,
                model=mc_cfg,
                run=config.SelectionRunConfig(model_output_dir=str(root / "out")),
            )
            exp_final_only = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(final_idx),
                    data_root=str(final_root),
                    extra_sources=(),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=8,
                    ddcl_audio_steps=4,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    motif_top_k=4,
                    motif_min_lag_beats=1.0,
                    motif_min_sim=0.0,
                ),
                model=mc_cfg,
                run=exp_all.run,
            )
            exp_frax_only = config.SelectionExperimentConfig(
                dataset=config.SelectionDatasetConfig(
                    training_index_path=str(frax_idx),
                    data_root=str(frax_root),
                    extra_sources=(),
                    audio_feature_type="mert",
                    audio_radius=3,
                    context_len=8,
                    ddcl_audio_steps=4,
                    batch_size=2,
                    use_beat_phase=True,
                    use_hold_state_input=True,
                    use_panel_recency_input=True,
                    use_mert_accent_input=True,
                    use_motif_input=True,
                    motif_version=3,
                    motif_top_k=4,
                    motif_min_lag_beats=1.0,
                    motif_min_sim=0.0,
                ),
                model=mc_cfg,
                run=exp_all.run,
            )
            cfg_final_p = root / "cfg_final.json"
            cfg_frax_p = root / "cfg_frax.json"
            exp_final_only.to_json(cfg_final_p)
            exp_frax_only.to_json(cfg_frax_p)

            ckpt_a = root / "best.pt"
            ckpt_a_alias = root / "best_acc.pt"
            ckpt_b = root / "best_ema.pt"
            torch.manual_seed(101)
            mdl_a = models.build_selection_model(exp_all)
            models.save_selection_checkpoint(mdl_a, exp_all, ckpt_a, extra={"tag": "a"})
            models.save_selection_checkpoint(
                mdl_a, exp_all, ckpt_a_alias, extra={"tag": "a_alias"}
            )
            torch.manual_seed(202)
            mdl_b = models.build_selection_model(exp_all)
            models.save_selection_checkpoint(mdl_b, exp_all, ckpt_b, extra={"tag": "b"})

            # (a) Standalone final_data-only & fraxtil-only vs single-pass --corpus_breakdown.
            ref_final_p = root / "ref_final.json"
            ref_frax_p = root / "ref_frax.json"
            single_all_p = root / "single_all.json"
            selection_eval.main(
                [
                    "--checkpoint",
                    str(ckpt_a),
                    "--config",
                    str(cfg_final_p),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--diagnose_grounding",
                    "--diagnose_freerun",
                    "--freerun_greedy",
                    "--k4_tta",
                    "--k4_tta_keep_step0",
                    "--output_json",
                    str(ref_final_p),
                ]
            )
            selection_eval.main(
                [
                    "--checkpoint",
                    str(ckpt_a),
                    "--config",
                    str(cfg_frax_p),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--diagnose_grounding",
                    "--diagnose_freerun",
                    "--freerun_greedy",
                    "--k4_tta",
                    "--k4_tta_keep_step0",
                    "--output_json",
                    str(ref_frax_p),
                ]
            )
            selection_eval.main(
                [
                    "--checkpoint",
                    str(ckpt_a),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--diagnose_grounding",
                    "--diagnose_freerun",
                    "--freerun_greedy",
                    "--k4_tta",
                    "--k4_tta_keep_step0",
                    "--corpus_breakdown",
                    "--output_json",
                    str(single_all_p),
                ]
            )
            ref_final = json.loads(ref_final_p.read_text(encoding="utf-8"))
            ref_frax = json.loads(ref_frax_p.read_text(encoding="utf-8"))
            all_rep = json.loads(single_all_p.read_text(encoding="utf-8"))

            cb = all_rep["corpus_breakdown"]
            self.assertEqual(set(cb.keys()), {"final_data", "fraxtil"})
            for cname, ref_c in (("final_data", ref_final), ("fraxtil", ref_frax)):
                self._assert_reports_close(cb[cname]["eval"], ref_c["eval"])
                self._assert_reports_close(cb[cname]["k4_tta"], ref_c["k4_tta"])
                for mode in (constants.GROUNDING_NONE, constants.GROUNDING_ZEROS):
                    self._assert_reports_close(
                        cb[cname]["grounding"]["modes"][mode],
                        ref_c["grounding"]["modes"][mode],
                    )
                if cname == "final_data":
                    self._assert_reports_close(
                        cb[cname]["grounding"]["modes"][constants.GROUNDING_SHUFFLE],
                        ref_c["grounding"]["modes"][constants.GROUNDING_SHUFFLE],
                    )
                for fr_k in ("freerun_unconstrained", "freerun_constrained"):
                    for mk, mv in ref_c[fr_k].items():
                        self.assertAlmostEqual(cb[cname][fr_k][mk], mv, delta=1e-5)

            # (b) --checkpoints loads split once and skips identical state_dict (ckpt_a_alias).
            out_dir = root / "multi_out"
            multi_json = root / "multi_summary.json"
            orig_load = datasets.load_selection_split
            orig_eval = selection_eval.evaluation.evaluate_selection_charts_k4_and_m0
            load_cnt = 0
            eval_cnt = 0

            def _spy_load(
                *args: object, **kwargs: object
            ) -> list[datasets.SelectionChart]:
                nonlocal load_cnt
                load_cnt += 1
                return orig_load(*args, **kwargs)  # type: ignore[arg-type]

            def _spy_eval(
                *args: object, **kwargs: object
            ) -> tuple[dict[str, object], dict[str, object]]:
                nonlocal eval_cnt
                eval_cnt += 1
                return orig_eval(*args, **kwargs)  # type: ignore[arg-type]

            with (
                mock.patch.object(
                    datasets, "load_selection_split", side_effect=_spy_load
                ),
                mock.patch.object(
                    selection_eval.evaluation,
                    "evaluate_selection_charts_k4_and_m0",
                    side_effect=_spy_eval,
                ),
            ):
                rc = selection_eval.main(
                    [
                        "--checkpoints",
                        str(ckpt_a),
                        str(ckpt_a_alias),
                        str(ckpt_b),
                        "--device",
                        "cpu",
                        "--precision",
                        "fp32",
                        "--k4_tta",
                        "--corpus_breakdown",
                        "--output_dir",
                        str(out_dir),
                        "--output_json",
                        str(multi_json),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(load_cnt, 1)
            # Only ckpt_a and ckpt_b evaluated once each (combined K4+M0 pass = 2); ckpt_a_alias skipped.
            self.assertEqual(eval_cnt, 2)

            summary = json.loads(multi_json.read_text(encoding="utf-8"))
            reps = summary["reports"]
            self.assertEqual(reps[str(ckpt_a_alias)]["aliased_from"], str(ckpt_a))
            self.assertEqual(
                reps[str(ckpt_a_alias)]["checkpoint_extra"], {"tag": "a_alias"}
            )
            self._assert_reports_close(
                reps[str(ckpt_a_alias)]["eval"], reps[str(ckpt_a)]["eval"]
            )
            self.assertNotIn("aliased_from", reps[str(ckpt_b)])
            self.assertTrue((out_dir / "best.json").is_file())
            self.assertTrue((out_dir / "best_acc.json").is_file())
            self.assertTrue((out_dir / "best_ema.json").is_file())

            # (c) Single-checkpoint CLI without --corpus_breakdown stays exact.
            compat_p = root / "compat.json"
            selection_eval.main(
                [
                    "--checkpoint",
                    str(ckpt_a),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--output_json",
                    str(compat_p),
                ]
            )
            compat = json.loads(compat_p.read_text(encoding="utf-8"))
            self.assertNotIn("corpus_breakdown", compat)
            self.assertNotIn("aliased_from", compat)
            self.assertEqual(compat["eval"]["micro"]["n_charts"], 4)


if __name__ == "__main__":
    unittest.main()
