from __future__ import annotations

import pathlib
import stat
import tempfile
import tomllib
import unittest
import zipfile

from tools.release import license_compliance

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


class LicenseComplianceTest(unittest.TestCase):
    def test_normalize_requirement_name(self) -> None:
        self.assertEqual(
            license_compliance.normalize_requirement_name("omar-rq>=0.1"), "omar-rq"
        )
        self.assertEqual(
            license_compliance.normalize_requirement_name(
                "OMAR_RQ[extra]; os_name=='nt'"
            ),
            "omar-rq",
        )
        self.assertEqual(
            license_compliance.normalize_requirement_name("Omar.Rq  # inline"),
            "omar-rq",
        )
        self.assertEqual(
            license_compliance.normalize_requirement_name("PySide6>=6.7"), "pyside6"
        )
        self.assertEqual(license_compliance.normalize_requirement_name(""), "")
        self.assertEqual(license_compliance.normalize_requirement_name("# comment"), "")
        self.assertEqual(
            license_compliance.normalize_requirement_name(
                "--extra-index-url https://x"
            ),
            "",
        )
        self.assertEqual(license_compliance.normalize_requirement_name("==invalid"), "")

    def test_validate_bundled_requirements_bypasses_and_file(self) -> None:
        cleaned = license_compliance.validate_bundled_requirements(
            ["torch", "  ", "# note", "muq>=0.1", "PySide6>=6.7"],
            source_label="test",
        )
        self.assertEqual(cleaned, ["torch", "# note", "muq>=0.1", "PySide6>=6.7"])

        disallowed_specs = (
            "omar-rq",
            "omar_rq>=0.2",
            "OMAR.RQ[gpu]; sys_platform=='linux'",
            "omar-rq @ git+https://github.com/MTG/omar-rq.git",
            "git+https://github.com/MTG/omar-rq.git",
            "git+https://github.com/MTG/repo.git#egg=omar-rq",
            "https://example.com/omar_rq-0.1.0-py3-none-any.whl",
            "./omar_rq-0.1.0-py3-none-any.whl",
            "stepcovnet[omar-rq]",
            "stepcovnet[dev,OMAR_RQ]",
        )
        for bad in disallowed_specs:
            with self.assertRaisesRegex(ValueError, "omar-rq", msg=bad):
                license_compliance.validate_bundled_requirements(
                    ["torch", bad], source_label="desktop"
                )

        nested_directives = (
            "-r extra.txt",
            "-rextra.txt",
            "--requirement=extra.txt",
            "-c constraints.txt",
            "-cconstraints.txt",
            "--constraint constraints.txt",
        )
        for directive in nested_directives:
            with self.assertRaisesRegex(ValueError, "Nested", msg=directive):
                license_compliance.validate_bundled_requirements(
                    ["torch", directive], source_label="desktop"
                )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            ok_file = tmp_p / "requirements-ok.txt"
            ok_file.write_text("torch\nlibrosa\n", encoding="utf-8")
            self.assertEqual(
                license_compliance.validate_requirements_file(ok_file),
                ["torch", "librosa"],
            )

            bad_file = tmp_p / "requirements-bad.txt"
            bad_file.write_text("torch\nomar_rq>=0.1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                license_compliance.validate_requirements_file(bad_file)

            with self.assertRaises(FileNotFoundError):
                license_compliance.validate_requirements_file(tmp_p / "missing.txt")

    def test_validate_pyproject_and_wheel_metadata(self) -> None:
        license_compliance.validate_pyproject_bundled_dependencies(
            _REPO_ROOT / "pyproject.toml"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            with self.assertRaises(FileNotFoundError):
                license_compliance.validate_pyproject_bundled_dependencies(
                    tmp_p / "missing.toml"
                )

            minimal_toml = tmp_p / "minimal.toml"
            minimal_toml.write_text('[project]\nname = "x"\n', encoding="utf-8")
            license_compliance.validate_pyproject_bundled_dependencies(minimal_toml)

            dirty_base = tmp_p / "dirty_base.toml"
            dirty_base.write_text(
                '[project]\ndependencies = ["torch", "omar-rq"]\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                license_compliance.validate_pyproject_bundled_dependencies(dirty_base)

            dirty_desktop = tmp_p / "dirty_desktop.toml"
            dirty_desktop.write_text(
                '[project]\ndependencies = ["torch"]\n'
                "[project.optional-dependencies]\n"
                'desktop = ["torch", "stepcovnet[omar-rq]"]\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                license_compliance.validate_pyproject_bundled_dependencies(
                    dirty_desktop
                )

            with self.assertRaises(FileNotFoundError):
                license_compliance.validate_wheel_metadata(tmp_p / "missing.whl")

            no_meta_whl = tmp_p / "minimal.whl"
            with zipfile.ZipFile(no_meta_whl, "w") as zf:
                zf.writestr("stepcovnet/__init__.py", "")
            license_compliance.validate_wheel_metadata(no_meta_whl)

            clean_whl = tmp_p / "clean.whl"
            with zipfile.ZipFile(clean_whl, "w") as zf:
                zf.writestr(
                    "stepcovnet-2.2.1.dist-info/METADATA",
                    "Metadata-Version: 2.4\n"
                    "Name: stepcovnet\n"
                    "Requires-Dist: torch\n"
                    'Requires-Dist: omar-rq; extra == "omar-rq"\n',
                )
            license_compliance.validate_wheel_metadata(clean_whl)

            bad_whl_uncond = tmp_p / "bad_uncond.whl"
            with zipfile.ZipFile(bad_whl_uncond, "w") as zf:
                zf.writestr(
                    "stepcovnet-2.2.1.dist-info/METADATA",
                    "Metadata-Version: 2.4\nName: stepcovnet\nRequires-Dist: omar-rq\n",
                )
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                license_compliance.validate_wheel_metadata(bad_whl_uncond)

            bad_whl_desktop = tmp_p / "bad_desktop.whl"
            with zipfile.ZipFile(bad_whl_desktop, "w") as zf:
                zf.writestr(
                    "stepcovnet-2.2.1.dist-info/METADATA",
                    "Metadata-Version: 2.4\n"
                    "Name: stepcovnet\n"
                    'Requires-Dist: omar-rq; extra == "desktop"\n',
                )
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                license_compliance.validate_wheel_metadata(bad_whl_desktop)

            bad_whl_or_bypass = tmp_p / "bad_or_bypass.whl"
            with zipfile.ZipFile(bad_whl_or_bypass, "w") as zf:
                zf.writestr(
                    "stepcovnet-2.2.1.dist-info/METADATA",
                    "Metadata-Version: 2.4\n"
                    "Name: stepcovnet\n"
                    'Requires-Dist: omar-rq; python_version >= "3.13" or extra == "omar-rq"\n',
                )
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                license_compliance.validate_wheel_metadata(bad_whl_or_bypass)

    def test_copy_license_files_and_real_repo_invariants(self) -> None:
        for name in license_compliance.BUNDLED_LICENSE_FILES:
            path = _REPO_ROOT / name
            self.assertTrue(path.is_file(), f"Missing repo legal file: {name}")
            self.assertGreater(path.stat().st_size, 0)

        license_text = (_REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertNotIn("[yyyy]", license_text)
        self.assertNotIn("[name of copyright owner]", license_text)
        self.assertIn(
            "Copyright 2019-2026 Chimezie Iwuanyanwu (cpuguy96)", license_text
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            src_exec = tmp_p / "src_exec"
            src_exec.mkdir()
            for name in license_compliance.BUNDLED_LICENSE_FILES:
                f = src_exec / name
                f.write_text(f"{name}\n", encoding="utf-8")
                f.chmod(0o755)
            dst = tmp_p / "out" / "licenses"
            copied = license_compliance.copy_license_files(src_exec, dst, strict=True)
            self.assertEqual(
                [p.name for p in copied],
                list(license_compliance.BUNDLED_LICENSE_FILES),
            )
            for p in copied:
                self.assertTrue(p.is_file())
                self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)

            # Strict mode fails if even one legal file is absent.
            partial = tmp_p / "partial"
            partial.mkdir()
            (partial / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "NOTICE"):
                license_compliance.copy_license_files(
                    partial, tmp_p / "partial_dst", strict=True
                )

            # Non-strict mode skips absent license files cleanly.
            empty_src = tmp_p / "empty"
            empty_src.mkdir()
            self.assertEqual(
                license_compliance.copy_license_files(empty_src, tmp_p / "empty_dst"),
                [],
            )

        pyproject = tomllib.loads(
            (_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        )
        project = pyproject["project"]
        self.assertEqual(project["license"], "Apache-2.0")
        for name in license_compliance.BUNDLED_LICENSE_FILES:
            self.assertIn(name, project["license-files"])

        base_names = {
            license_compliance.normalize_requirement_name(dep)
            for dep in project["dependencies"]
        }
        self.assertNotIn("omar-rq", base_names)

        opt_deps = project["optional-dependencies"]
        for group in ("desktop", "desktop-online", "dev", "ssl", "ssl-dev"):
            names = {
                license_compliance.normalize_requirement_name(dep)
                for dep in opt_deps[group]
            }
            self.assertNotIn("omar-rq", names, f"omar-rq leaked into [{group}]")
        omar_extra = {
            license_compliance.normalize_requirement_name(dep)
            for dep in opt_deps["omar-rq"]
        }
        self.assertIn("omar-rq", omar_extra)

        # Adapted Beat This! modules must preserve the upstream MIT copyright notice.
        beat_this_dir = (
            _REPO_ROOT / "src" / "stepcovnet" / "beat_tracking" / "beat_this"
        )
        for mod_name in ("model.py", "layers.py", "postproc.py"):
            header = (beat_this_dir / mod_name).read_text(encoding="utf-8")[:400]
            self.assertIn(
                "Institute of Computational Perception, JKU Linz, Austria", header
            )
            self.assertIn("MIT License", header)


if __name__ == "__main__":
    unittest.main()
