from __future__ import annotations

import os
import pathlib
import tempfile
import unittest
from unittest import mock

from stepcovnet.generator import preset_loading, presets
from tools.release import preset_staging


def _make_preset(
    *,
    name: str,
    version: str,
    s1_paths: list[str],
    s2_paths: list[str],
    threshold: float = 0.5,
    s1_extra: dict[str, object] | None = None,
    meta_stacker_path: str | None = None,
    decoding: dict[str, object] | None = None,
) -> presets.GenerationPreset:
    return presets.GenerationPreset(
        schema_version=presets.SCHEMA_VERSION,
        name=name,
        version=version,
        description=f"{name} preset",
        stage1=presets.Stage1Spec(
            models=tuple(
                presets.ModelSpec(path=p, weight=1.0 / len(s1_paths)) for p in s1_paths
            ),
            threshold=threshold,
            s1_quiet_rel_db=-18.0,
            s1_quiet_window_sec=0.25,
            extra_kwargs=dict(s1_extra or {}),
        ),
        stage2=presets.Stage2Spec(
            models=tuple(
                presets.ModelSpec(path=p, weight=1.0 / len(s2_paths)) for p in s2_paths
            ),
            blend_mode="probs",
            meta_stacker_path=meta_stacker_path,
            decoding=dict(decoding or {}),
        ),
    )


class PresetStagingTest(unittest.TestCase):
    def test_to_repo_relative_and_hash_if_requested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ckpt = root / "models" / "a.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"payload")
            ext = root.parent / "outside_ckpt.pt"

            self.assertEqual(
                preset_staging.to_repo_relative(str(ckpt), root=root), "models/a.pt"
            )
            self.assertEqual(
                preset_staging.to_repo_relative(str(ext), root=root), ext.as_posix()
            )
            self.assertEqual(
                preset_staging.hash_if_requested(
                    "models/a.pt", root=root, compute_hashes=False
                ),
                "",
            )
            self.assertEqual(
                preset_staging.hash_if_requested(
                    "models/a.pt", root=root, compute_hashes=True
                ),
                preset_loading.compute_file_sha256(ckpt),
            )

    def test_stage_release_checkpoint_branches_and_stage2a_generic_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            s1 = root / "s1.pt"
            s1.write_bytes(b"abc")
            # Generic parent "stage2a" collapses rather than nesting stage2a/stage2a.
            s2a_flat = root / "models" / "stage2a" / "best_ema.pt"
            s2a_flat.parent.mkdir(parents=True, exist_ok=True)
            s2a_flat.write_bytes(b"kp-flat")
            s2a_run = root / "runs" / "s2a_exp" / "best_ema.pt"
            s2a_run.parent.mkdir(parents=True, exist_ok=True)
            s2a_run.write_bytes(b"kp-run")

            self.assertEqual(
                preset_staging.stage_release_checkpoint(
                    str(s2a_flat), root=root, stage_subdir="stage2a"
                ),
                "models/release/stage2a/best_ema.pt",
            )
            self.assertEqual(
                preset_staging.stage_release_checkpoint(
                    str(s2a_run), root=root, stage_subdir="stage2a"
                ),
                "models/release/stage2a/s2a_exp/best_ema.pt",
            )

            # samefile idempotent, already-in-release idempotent, same-bytes, overwrite + copy2 fallback.
            rel = preset_staging.stage_release_checkpoint(
                str(s1), root=root, stage_subdir="stage1"
            )
            self.assertEqual(rel, "models/release/stage1/s1.pt")
            self.assertEqual(
                preset_staging.stage_release_checkpoint(
                    str(s1), root=root, stage_subdir="stage1"
                ),
                rel,
            )
            self.assertEqual(
                preset_staging.stage_release_checkpoint(
                    rel, root=root, stage_subdir="stage1"
                ),
                rel,
            )
            dst = root / rel
            dst.unlink()
            dst.write_bytes(b"abc")
            self.assertEqual(
                preset_staging.stage_release_checkpoint(
                    str(s1), root=root, stage_subdir="stage1"
                ),
                rel,
            )
            dst.unlink()
            dst.write_bytes(b"different")
            with mock.patch.object(
                os, "link", side_effect=OSError("EXDEV"), autospec=True
            ):
                self.assertEqual(
                    preset_staging.stage_release_checkpoint(
                        str(s1), root=root, stage_subdir="stage1"
                    ),
                    rel,
                )
            self.assertEqual(dst.read_bytes(), b"abc")
            # samefile() raising OSError falls through cleanly to sha256 match.
            with mock.patch.object(
                pathlib.Path, "samefile", side_effect=OSError("bad"), autospec=True
            ):
                self.assertEqual(
                    preset_staging.stage_release_checkpoint(
                        str(s1), root=root, stage_subdir="stage1"
                    ),
                    rel,
                )

    def test_build_model_specs_validation_and_weights(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ckpt = root / "runs" / "exp1" / "m.pt"
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            ckpt.write_bytes(b"m")

            with self.assertRaises(ValueError):
                preset_staging.build_model_specs(
                    [], weights=None, hold_weights=None, root=root, compute_hashes=False
                )
            with self.assertRaises(ValueError):
                preset_staging.build_model_specs(
                    ["a.pt"],
                    weights=[1.0, 2.0],
                    hold_weights=None,
                    root=root,
                    compute_hashes=False,
                )
            with self.assertRaises(ValueError):
                preset_staging.build_model_specs(
                    ["a.pt"],
                    weights=None,
                    hold_weights=[1.0, 2.0],
                    root=root,
                    compute_hashes=False,
                )
            with self.assertRaises(ValueError):
                preset_staging.build_model_specs(
                    ["a.pt"],
                    weights=None,
                    hold_weights=None,
                    jump_weights=[1.0, 2.0],
                    root=root,
                    compute_hashes=False,
                )

            specs = preset_staging.build_model_specs(
                [str(ckpt)],
                weights=[0.8],
                hold_weights=[0.5],
                jump_weights=[0.25],
                root=root,
                compute_hashes=False,
                stage_subdir="stage1",
                stage_release=False,
            )
            self.assertEqual(len(specs), 1)
            self.assertEqual(specs[0].path, "runs/exp1/m.pt")
            self.assertEqual(specs[0].weight, 0.8)
            self.assertEqual(specs[0].hold_weight, 0.5)
            self.assertEqual(specs[0].jump_weight, 0.25)
            self.assertEqual(specs[0].sha256, "")

    def test_audit_fast_preset_parity_detects_drifts_and_ignores_ensemble_defaults(
        self,
    ) -> None:
        champ = _make_preset(
            name="champion",
            version="2026.12.27-s2-drumsim4m",
            s1_paths=["s1_a.pt", "s1_b.pt"],
            s2_paths=["s2_a.pt", "s2_b.pt"],
            threshold=0.505,
            s1_extra={
                "s1_intro_preroll_beats": 24,
                "s1_intro_threshold": 0.65,
                "s1_gap4_nms_prob_cap": 0.85,
            },
            meta_stacker_path="models/release/meta/ms.pt",
            decoding={
                "selection_best_of_n": 8,
                "selection_kind_planner_logodds_beta": 0.15,
                "selection_kind_planner_path": "models/release/stage2a/new/best_ema.pt",
                "selection_kind_planner_jump_logodds_beta": 0.25,
                "selection_rate_control_bands": "cp0_hihold2_s2ajmp",
                "selection_drum_repeat_guard": True,
                "selection_drum_repeat_jack_bonus": 0.6,
                "selection_fast_jump_overlap_penalty": 1.5,
                "selection_crossover_penalty": 0.0,
                "s1_hold_end_alpha": 1.0,
                # Explicit falsy/zero defaults and disabled-parent sub-params on champion
                # must NOT flag when omitted on fast.
                "selection_greedy": False,
                "selection_hold_lookahead": 0,
                "selection_s1_hold_rate_control": 0.0,
                "selection_s1_jump_prior_alpha": 0.0,
                "selection_s1_jump_prior_center": 0.25,
                "selection_s1_slot_prob_gate": 0.0,
                "selection_s1_slot_prob_gate_width": 0.15,
            },
        )
        lagging_fast = _make_preset(
            name="fast",
            version="2026.12.24-jump-unlock",
            s1_paths=["s1_old.pt"],
            s2_paths=["s2_old.pt"],
            threshold=0.5,
            s1_extra={
                "s1_intro_preroll_beats": 16,
                "s1_intro_threshold": 0.7,
            },
            meta_stacker_path=None,
            decoding={
                "selection_kind_planner_path": "models/release/stage2a/old/best_ema.pt",
                "selection_kind_planner_jump_logodds_beta": 0.0,
                "selection_rate_control_bands": "cp0_hihold2",
                "selection_drum_repeat_guard": False,
                "selection_drum_repeat_jack_bonus": 0.0,
                "selection_fast_jump_overlap_penalty": 0.0,
                "selection_crossover_penalty": 0.15,
                "s1_hold_end_alpha": 0.5,
            },
        )

        drifts = preset_staging.audit_fast_preset_parity(champ, lagging_fast)
        joined = "\n".join(drifts)
        for expected in (
            "version:",
            "stage1.models:",
            "stage2.models:",
            "stage1.threshold:",
            "stage1.s1_intro_preroll_beats:",
            "stage1.s1_intro_threshold:",
            "stage1.s1_gap4_nms_prob_cap:",
            "stage2.decoding.selection_kind_planner_path:",
            "stage2.decoding.selection_kind_planner_jump_logodds_beta:",
            "stage2.decoding.selection_rate_control_bands:",
            "stage2.decoding.selection_drum_repeat_guard:",
            "stage2.decoding.selection_drum_repeat_jack_bonus:",
            "stage2.decoding.selection_fast_jump_overlap_penalty:",
            "stage2.decoding.selection_crossover_penalty:",
            "stage2.decoding.s1_hold_end_alpha:",
        ):
            self.assertIn(expected, joined)
        # Ensemble-only keys and explicit disabled defaults must NOT be flagged.
        for ignored in (
            "meta_stacker",
            "selection_best_of_n",
            "selection_kind_planner_logodds_beta",
            "selection_greedy",
            "selection_hold_lookahead",
            "selection_s1_hold_rate_control",
            "selection_s1_jump_prior_center",
            "selection_s1_slot_prob_gate_width",
        ):
            self.assertNotIn(ignored, joined)

        # Same-day companion version tag + aligned 1m+1m N=1 settings yields zero drift.
        aligned_fast = _make_preset(
            name="fast",
            version="2026.12.27-fast-drumsim",
            s1_paths=["s1_a.pt"],
            s2_paths=["s2_a.pt"],
            threshold=0.505,
            s1_extra={
                "s1_intro_preroll_beats": 24,
                "s1_intro_threshold": 0.65,
                "s1_gap4_nms_prob_cap": 0.85,
            },
            meta_stacker_path=None,
            decoding={
                "selection_best_of_n": 1,
                "selection_kind_planner_logodds_beta": 0.0,
                "selection_kind_planner_path": "models/release/stage2a/new/best_ema.pt",
                "selection_kind_planner_jump_logodds_beta": 0.25,
                "selection_rate_control_bands": "cp0_hihold2_s2ajmp",
                "selection_drum_repeat_guard": True,
                "selection_drum_repeat_jack_bonus": 0.6,
                "selection_fast_jump_overlap_penalty": 1.5,
                "selection_crossover_penalty": 0.0,
                "s1_hold_end_alpha": 1.0,
            },
        )
        self.assertEqual(
            preset_staging.audit_fast_preset_parity(champ, aligned_fast), []
        )

        # Disabled S1 extra on champion omitted on fast is also ignored, and non-date
        # versions fall back to exact equality.
        champ_non_date = _make_preset(
            name="champion",
            version="v2",
            s1_paths=["s1_a.pt"],
            s2_paths=["s2_a.pt"],
            s1_extra={"s1_gap4_nms_prob_cap": 0.0},
        )
        fast_non_date = _make_preset(
            name="fast",
            version="v1",
            s1_paths=["s1_a.pt"],
            s2_paths=["s2_a.pt"],
        )
        non_date_drifts = preset_staging.audit_fast_preset_parity(
            champ_non_date, fast_non_date
        )
        self.assertEqual(len(non_date_drifts), 1)
        self.assertIn("version:", non_date_drifts[0])

        # Champion enabling BT verifier does not trigger fast parity drift when fast is N=1.
        champ_bt = _make_preset(
            name="champion",
            version="2026.12.29-bt",
            s1_paths=["s1_a.pt"],
            s2_paths=["s2_a.pt"],
            decoding={
                "selection_best_of_n": 8,
                "selection_learned_verifier_path": "models/release/musicality/bt.pt",
                "selection_learned_verifier_mode": "uwo",
                "selection_learned_verifier_blend": 0.5,
            },
        )
        fast_no_bt = _make_preset(
            name="fast",
            version="2026.12.29-fast",
            s1_paths=["s1_a.pt"],
            s2_paths=["s2_a.pt"],
            decoding={"selection_best_of_n": 1},
        )
        self.assertEqual(
            preset_staging.audit_fast_preset_parity(champ_bt, fast_no_bt), []
        )


if __name__ == "__main__":
    unittest.main()
