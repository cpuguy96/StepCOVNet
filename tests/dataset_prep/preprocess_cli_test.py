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


if __name__ == "__main__":
    unittest.main()
