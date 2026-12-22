from __future__ import annotations

import pathlib
import tempfile
import unittest

import numpy as np

from stepcovnet.dataset_prep import feature_extract
from tools import common


class ScriptsCommonTest(unittest.TestCase):
    def test_frontmatter_roots_exclusions_json_and_burn_metric(self) -> None:
        md = "---\nname: demo\ndescription: >\n  line1\n  line2\n---\nbody\n"
        self.assertEqual(
            common.parse_frontmatter(md),
            {"name": "demo", "description": "line1 line2"},
        )
        md_skip = (
            "---\n  indented_orphan\nname: demo\ndescription: >\n  a\n\n  b\n---\n"
        )
        self.assertEqual(
            common.parse_frontmatter(md_skip),
            {"name": "demo", "description": "a b"},
        )
        self.assertEqual(common.parse_frontmatter("plain"), {})

        repo = pathlib.Path("/tmp/repo")
        abs_p = pathlib.Path("/var/data").resolve()
        self.assertEqual(
            common.resolve_repo_roots(["experiments", str(abs_p)], repo),
            [repo / "experiments", abs_p],
        )

        self.assertEqual(
            common.parse_excluded_ids(["a, b", " c ", ""]),
            {"a", "b", "c"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            good = tmp / "ok.json"
            good.write_text('{"k": 1}', encoding="utf-8")
            bad = tmp / "bad.json"
            bad.write_text("[1, 2]", encoding="utf-8")
            corrupt = tmp / "corrupt.json"
            corrupt.write_text("{bad", encoding="utf-8")
            self.assertEqual(common.read_json_dict(good), {"k": 1})
            self.assertIsNone(common.read_json_dict(bad))
            self.assertIsNone(common.read_json_dict(corrupt))
            self.assertIsNone(common.read_json_dict(tmp / "missing.json"))

            arr = np.arange(6, dtype=np.float32)
            out_npy = tmp / "nested" / "x.npy"
            feature_extract.save_npy_atomic(arr, out_npy)
            np.testing.assert_allclose(np.load(out_npy), arr)

            chart = tmp / "song.chart.json"
            chart.write_text("{}", encoding="utf-8")
            audio = tmp / "song.ogg"
            audio.write_bytes(b"ogg")
            self.assertEqual(
                feature_extract.find_sibling_audio(chart, ""),
                audio,
            )

        self.assertEqual(
            common.resolve_burn_hourly_metric(
                {"eq_per_hr": 5.0}, {}, "eq_per_hr", "eq"
            ),
            5.0,
        )
        self.assertEqual(
            common.resolve_burn_hourly_metric(
                {"eq": 3.0}, {"scale_to_hr": 2.0}, "eq_per_hr", "eq"
            ),
            6.0,
        )
        self.assertIsNone(common.resolve_burn_hourly_metric({}, {}, "eq_per_hr", "eq"))

    def test_hoisted_script_modules_expose_all_contracts(self) -> None:
        from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli
        from stepcovnet.generator import ui_runner
        from stepcovnet.stage1 import soup
        from stepcovnet.stage2 import scoreboard, teacher_bundle_io, teacher_cache

        for mod in (
            e2e_eval_cli,
            ui_runner,
            soup,
            scoreboard,
            teacher_bundle_io,
            teacher_cache,
        ):
            self.assertTrue(all(not sym.startswith("_") for sym in mod.__all__))
            for sym in mod.__all__:
                self.assertTrue(hasattr(mod, sym), msg=f"{mod.__name__}.{sym}")


if __name__ == "__main__":
    unittest.main()
