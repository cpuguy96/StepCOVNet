from __future__ import annotations

import pathlib
import tempfile
import unittest

from stepcovnet.dataset_prep import config, preprocess_cli


class PreprocessDatasetCliTest(unittest.TestCase):
    def test_config_values_preserved_unless_explicitly_overridden(self) -> None:
        cfg = config.PrepConfig(
            input_dir="data/raw_data/custom_pack",
            output_dir="data/custom_out",
            max_steps_per_chart=1234,
            export_legacy_txt=True,
            workers=4,
            dry_run=True,
            overwrite=True,
            allow_over_cap=True,
            limit_packs=7,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = pathlib.Path(tmpdir) / "prep.json"
            config.save_prep_config_json(cfg, str(cfg_path))
            args = preprocess_cli.build_parser().parse_args(
                ["--config", str(cfg_path), "--workers", "2"]
            )
            loaded = preprocess_cli.prep_config_from_args(args)

        self.assertEqual(loaded.input_dir, "data/raw_data/custom_pack")
        self.assertEqual(loaded.output_dir, "data/custom_out")
        self.assertEqual(loaded.max_steps_per_chart, 1234)
        self.assertTrue(loaded.export_legacy_txt)
        self.assertEqual(loaded.workers, 2)
        self.assertTrue(loaded.dry_run)
        self.assertTrue(loaded.overwrite)
        self.assertTrue(loaded.allow_over_cap)
        self.assertEqual(loaded.limit_packs, 7)

    def test_defaults_used_when_no_config_given(self) -> None:
        args = preprocess_cli.build_parser().parse_args([])
        loaded = preprocess_cli.prep_config_from_args(args)
        self.assertEqual(loaded, config.default_prep_config())

    def test_all_cli_overrides_and_main_success_and_error(self) -> None:
        args = preprocess_cli.build_parser().parse_args(
            [
                "--input-dir",
                "in_d",
                "--output-dir",
                "out_d",
                "--export-mode",
                "export_all_singles",
                "--max-steps-per-chart",
                "500",
                "--export-legacy-txt",
                "--workers",
                "2",
                "--dry-run",
                "--overwrite",
                "--allow-over-cap",
                "--limit",
                "3",
            ]
        )
        cfg = preprocess_cli.prep_config_from_args(args)
        self.assertEqual(cfg.input_dir, "in_d")
        self.assertEqual(cfg.output_dir, "out_d")
        self.assertEqual(cfg.max_steps_per_chart, 500)
        self.assertTrue(cfg.export_legacy_txt)
        self.assertEqual(cfg.workers, 2)
        self.assertTrue(cfg.dry_run)
        self.assertTrue(cfg.overwrite)
        self.assertTrue(cfg.allow_over_cap)
        self.assertEqual(cfg.limit_packs, 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            self.assertEqual(
                preprocess_cli.main(["--config", str(root / "missing.json")]), 1
            )
            bundle = root / "Bundle" / "song"
            bundle.mkdir(parents=True)
            (bundle / "chart.ssc").write_text(
                "#TITLE:S;\n#OFFSET:0.0;\n#BPMS:0.0=120.0;\n"
                "#NOTEDATA:;\n#STEPSTYPE:dance-single;\n#DIFFICULTY:Hard;\n"
                "#METER:5;\n#NOTES:\n1000\n0000\n0000\n0000\n,\n;\n",
                encoding="utf-8",
            )
            (bundle / "song.ogg").write_bytes(b"a")
            rc = preprocess_cli.main(
                [
                    "--input-dir",
                    str(root / "Bundle"),
                    "--output-dir",
                    str(root / "out"),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
