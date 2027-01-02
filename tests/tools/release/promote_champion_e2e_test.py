from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from stepcovnet.generator import preset_loading
from tools.release import promote_champion, promote_champion_e2e


class PromoteChampionE2ETest(unittest.TestCase):
    def test_stage_and_hash_optional_checkpoint_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            ckpt = root / "models" / "meta.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"meta-bytes")

            self.assertEqual(
                promote_champion_e2e.stage_and_hash_optional_checkpoint(
                    None,
                    stage_subdir="meta",
                    root=root,
                    compute_hashes=True,
                    stage_release=True,
                    release_dir="models/release",
                ),
                (None, ""),
            )
            rel_raw, sha_raw = promote_champion_e2e.stage_and_hash_optional_checkpoint(
                str(ckpt),
                stage_subdir="meta",
                root=root,
                compute_hashes=False,
                stage_release=False,
                release_dir="models/release",
            )
            self.assertEqual((rel_raw, sha_raw), ("models/meta.pt", ""))

            rel_st, sha_st = promote_champion_e2e.stage_and_hash_optional_checkpoint(
                str(ckpt),
                stage_subdir="meta",
                root=root,
                compute_hashes=True,
                stage_release=True,
                release_dir="models/release",
            )
            self.assertEqual(rel_st, "models/release/meta/meta.pt")
            self.assertEqual(len(sha_st), 64)

    def test_build_preset_from_e2e_json_single_and_multi_kp_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            files = {
                "s1a": root / "models" / "s1a.pt",
                "s1b": root / "models" / "s1b.pt",
                "s2": root / "models" / "s2.pt",
                "comb": root / "models" / "comb.pt",
                "kp1": root / "models" / "kp1.pt",
                "kp2": root / "models" / "kp2.pt",
                "lv": root / "models" / "lv.pt",
            }
            for key, path in files.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(key.encode("utf-8"))

            missing_json = root / "missing.json"
            missing_json.write_text(json.dumps({"metadata": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing onset_model_paths"):
                promote_champion_e2e.build_preset_from_e2e_json(
                    missing_json, name="bad", root=root
                )

            bad_comb = root / "bad_comb.json"
            bad_comb.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "onset_model_path": "models/s1a.pt",
                            "arrow_model_path": "models/s2.pt",
                            "onset_combiner_path": "models/comb.pt",
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "at least 2 Stage-1"):
                promote_champion_e2e.build_preset_from_e2e_json(
                    bad_comb, name="bad_comb", root=root
                )

            multi_kp = root / "multi_kp.json"
            multi_kp.write_text(
                json.dumps(
                    {
                        "run_name": "run_multi",
                        "metadata": {
                            "onset_model_paths": ["models/s1a.pt", "models/s1b.pt"],
                            "arrow_model_paths": ["models/s2.pt"],
                            "onset_combiner_path": "models/comb.pt",
                        },
                        "decoding": {
                            "selection_kind_planner_paths": [
                                "models/kp1.pt",
                                "models/kp2.pt",
                            ],
                            "selection_kind_planner_weights": [0.5, 0.5],
                            "selection_learned_verifier_path": "models/lv.pt",
                        },
                    }
                ),
                encoding="utf-8",
            )
            preset = promote_champion_e2e.build_preset_from_e2e_json(
                multi_kp, name="champ", root=root
            )
            self.assertEqual(
                preset.stage1.combiner_path, "models/release/stage1_combiner/comb.pt"
            )
            self.assertEqual(len(preset.stage2.kind_planner_sha256s or []), 2)
            self.assertEqual(
                preset.stage2.decoding["selection_learned_verifier_path"],
                "models/release/musicality/lv.pt",
            )
            preset_loading.verify_preset_hashes(preset, base_dir=root)

            with self.assertRaises(SystemExit):
                promote_champion.main(
                    [
                        "--name",
                        "bad_cli_comb",
                        "--onset_model_paths",
                        str(files["s1a"]),
                        "--arrow_model_paths",
                        str(files["s2"]),
                        "--onset_combiner_path",
                        str(files["comb"]),
                    ],
                    repo_root=root,
                )


if __name__ == "__main__":
    unittest.main()
