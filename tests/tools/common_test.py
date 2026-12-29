from __future__ import annotations

import json
import os
import pathlib
import tempfile
import unittest
from unittest import mock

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
            bad_utf8 = tmp / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe{}")
            self.assertEqual(common.read_json_dict(good), {"k": 1})
            self.assertIsNone(common.read_json_dict(bad))
            self.assertIsNone(common.read_json_dict(corrupt))
            self.assertIsNone(common.read_json_dict(bad_utf8))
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

    def test_colab_state_discovery_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            pers = root / "pers"
            legacy = root / "legacy"
            pers.mkdir()
            legacy.mkdir()

            # Missing roots return empty list.
            self.assertEqual(
                common.iter_colab_state_files(
                    persistent_root=root / "no_p",
                    legacy_root=root / "no_l",
                ),
                [],
            )

            # Non-file .json directory and broken symlink are skipped cleanly.
            (pers / "dir.json").mkdir()
            broken = pers / "broken.json"
            broken.symlink_to(root / "does_not_exist.json")

            # Persistent-only file (older) and legacy duplicate of same session (newer).
            p_old = pers / "exp-alpha.json"
            p_old.write_text(json.dumps({"status": "running"}), encoding="utf-8")
            os.utime(p_old, (1000, 1000))

            l_new = legacy / "colab_exp_alpha.json"
            l_new.write_text(json.dumps({"status": "stopped"}), encoding="utf-8")
            os.utime(l_new, (2000, 2000))

            # Persistent newer running overrides older legacy stopped.
            l_old = legacy / "colab_beta.json"
            l_old.write_text(json.dumps({"status": "stopped"}), encoding="utf-8")
            os.utime(l_old, (1000, 1000))

            p_new = pers / "beta.json"
            p_new.write_text(json.dumps({"status": "running"}), encoding="utf-8")
            os.utime(p_new, (3000, 3000))

            # Symlink in legacy pointing to persistent file deduplicates to persistent path.
            l_sym = legacy / "colab_beta_link.json"
            l_sym.symlink_to(p_new)

            # Two symlinks in persistent pointing to same real file pick shorter path.
            long_sym = pers / "beta_very_long_alias.json"
            long_sym.symlink_to(p_new)

            # Corrupt newer file must not mask older valid file for same key.
            p_gamma_bad = pers / "gamma.json"
            p_gamma_bad.write_text("{corrupt", encoding="utf-8")
            os.utime(p_gamma_bad, (4000, 4000))
            l_gamma_ok = legacy / "colab_gamma.json"
            l_gamma_ok.write_text(json.dumps({"status": "running"}), encoding="utf-8")
            os.utime(l_gamma_ok, (1500, 1500))

            # Equal mtime tie prefers persistent over legacy.
            p_tie = pers / "delta.json"
            p_tie.write_text(json.dumps({"status": "running"}), encoding="utf-8")
            os.utime(p_tie, (2500, 2500))
            l_tie = legacy / "colab_delta.json"
            l_tie.write_text(json.dumps({"status": "stopped"}), encoding="utf-8")
            os.utime(l_tie, (2500, 2500))

            ordered = common.iter_colab_state_files(
                persistent_root=pers, legacy_root=legacy
            )
            self.assertEqual(
                ordered,
                [p_gamma_bad, p_new, p_tie, l_tie, l_new, l_gamma_ok, p_old, l_old],
            )
            self.assertEqual(
                common.normalize_colab_session_key(l_new),
                common.normalize_colab_session_key(p_old),
            )
            self.assertEqual(
                common.list_running_colab_state_files(
                    persistent_root=pers, legacy_root=legacy
                ),
                ["beta.json", "colab_gamma.json", "delta.json"],
            )

            # Single-root invocations only scan the requested root.
            self.assertEqual(
                common.iter_colab_state_files(persistent_root=pers),
                [p_gamma_bad, p_new, p_tie, p_old],
            )
            self.assertEqual(
                common.iter_colab_state_files(legacy_root=legacy),
                [l_sym, l_tie, l_new, l_gamma_ok, l_old],
            )

            # Both None uses default_colab_state_dir() and /tmp.
            with mock.patch.object(
                common,
                "default_colab_state_dir",
                return_value=root / "missing_home",
                autospec=True,
            ):
                self.assertEqual(
                    common.default_colab_state_dir(), root / "missing_home"
                )
                res_default = common.iter_colab_state_files()
                self.assertIsInstance(res_default, list)

            # Real default_colab_state_dir derives from Path.home() when env unset/blank,
            # and honors non-empty COLAB_STATE_DIR (including ~ expansion).
            with (
                mock.patch.dict(os.environ, {"COLAB_STATE_DIR": ""}, clear=False),
                mock.patch.object(
                    pathlib.Path, "home", return_value=root, autospec=True
                ),
            ):
                self.assertEqual(
                    common.default_colab_state_dir(),
                    root / ".cache" / "stepcovnet" / "colab_sessions",
                )
            with (
                mock.patch.dict(
                    os.environ,
                    {"COLAB_STATE_DIR": "  ~/custom_colab_state  "},
                    clear=False,
                ),
                mock.patch.object(
                    pathlib.Path, "home", return_value=root, autospec=True
                ),
            ):
                self.assertEqual(
                    common.default_colab_state_dir(),
                    pathlib.Path("~/custom_colab_state").expanduser(),
                )

    def test_campaign_state_dir_fallback_and_atomic_writes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            pers = root / "pers_campaign"
            legacy = root / "legacy_tmp"
            legacy.mkdir()

            with (
                mock.patch.dict(
                    os.environ, {common.CAMPAIGN_STATE_DIR_ENV_VAR: ""}, clear=False
                ),
                mock.patch.object(
                    pathlib.Path, "home", return_value=root, autospec=True
                ),
            ):
                self.assertEqual(
                    common.default_campaign_state_dir(),
                    root / ".cache" / "stepcovnet" / "campaign",
                )
                self.assertEqual(
                    common.default_campaign_state_file(common.DEFAULT_BURN_JSON_NAME),
                    root
                    / ".cache"
                    / "stepcovnet"
                    / "campaign"
                    / common.DEFAULT_BURN_JSON_NAME,
                )

            with mock.patch.dict(
                os.environ,
                {common.CAMPAIGN_STATE_DIR_ENV_VAR: str(pers)},
                clear=False,
            ):
                # Explicit override wins over everything.
                explicit = root / "explicit.json"
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME,
                        explicit=explicit,
                        legacy_dir=legacy,
                    ),
                    explicit,
                )
                # Neither exists -> returns persistent path.
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    pers / common.DEFAULT_BURN_JSON_NAME,
                )
                # Legacy fallback when persistent absent.
                leg_burn = legacy / common.DEFAULT_BURN_JSON_NAME
                leg_burn.write_text("{}", encoding="utf-8")
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    leg_burn,
                )
                # Both exist & valid -> newer wins (persistent newer, then legacy newer).
                pers_burn = pers / common.DEFAULT_BURN_JSON_NAME
                common.atomic_write_json(pers_burn, {"totals": {"eq_per_hr": 123.0}})
                os.utime(leg_burn, (1000, 1000))
                os.utime(pers_burn, (2000, 2000))
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    pers_burn,
                )
                os.utime(leg_burn, (3000, 3000))
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    leg_burn,
                )
                # Corrupt newer legacy falls back to valid persistent.
                leg_burn.write_text("{bad", encoding="utf-8")
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    pers_burn,
                )
                # Corrupt persistent falls back to valid legacy.
                pers_burn.write_text("{bad", encoding="utf-8")
                leg_burn.write_text("{}", encoding="utf-8")
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    leg_burn,
                )
                # Both corrupt -> returns persistent path.
                leg_burn.write_text("{bad", encoding="utf-8")
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    pers_burn,
                )
                common.atomic_write_json(pers_burn, {"totals": {"eq_per_hr": 123.0}})
                leg_burn.unlink()
                self.assertEqual(
                    common.resolve_campaign_state_read_path(
                        common.DEFAULT_BURN_JSON_NAME, legacy_dir=legacy
                    ),
                    pers_burn,
                )
                self.assertEqual(
                    json.loads(pers_burn.read_text(encoding="utf-8"))["totals"][
                        "eq_per_hr"
                    ],
                    123.0,
                )
                # Atomic write failure cleans temp file.
                with (
                    mock.patch.object(
                        pathlib.Path,
                        "replace",
                        side_effect=OSError("boom"),
                        autospec=True,
                    ),
                    self.assertRaises(OSError),
                ):
                    common.atomic_write_text(pers / "fail.txt", "hello")
                self.assertEqual(list(pers.glob("*.tmp")), [])

    def test_hoisted_script_modules_expose_all_contracts(self) -> None:
        from stepcovnet.desktop import ui_runner
        from stepcovnet.e2e_eval import eval_cli as e2e_eval_cli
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
