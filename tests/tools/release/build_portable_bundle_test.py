from __future__ import annotations

import hashlib
import io
import json
import pathlib
import stat
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from unittest import mock

import pytest

from tools.release import build_portable_bundle, license_compliance, portable_templates

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _make_fake_repo(root: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(
        """[project]
name = "stepcovnet"
version = "9.9.9"

[project.optional-dependencies]
desktop = ["torch", "torchaudio", "Pillow"]
""",
        encoding="utf-8",
    )
    gen_dir = root / "configs" / "generation"
    priors_dir = gen_dir / "priors"
    s1_dir = root / "configs" / "stage1"
    base_dir = root / "configs" / "baselines"
    priors_dir.mkdir(parents=True)
    s1_dir.mkdir(parents=True)
    base_dir.mkdir(parents=True)
    (gen_dir / "default.json").write_text(
        '{"schema_version": 1, "preset": "fast"}\n', encoding="utf-8"
    )
    (gen_dir / "fast.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "fast",
                "stage1": {
                    "models": [
                        {"path": "models/release/stage1/s1_run_x/best.pt"},
                        {"path": "models/release/stage1/base_run_z/best.pt"},
                    ]
                },
                "stage2": {
                    "models": [{"path": "models/release/stage2/s2_run_y/best.pt"}]
                },
            }
        ),
        encoding="utf-8",
    )
    (priors_dir / "song_density_prior.json").write_text(
        '{"diffs": {}}\n', encoding="utf-8"
    )
    (s1_dir / "s1_run_x.json").write_text(
        '{"hold_event_end_active_loss_weight": 0.25}\n', encoding="utf-8"
    )
    (base_dir / "base_run_z.json").write_text(
        '{"hold_event_end_active_loss_weight": 0.1}\n', encoding="utf-8"
    )
    res_dir = root / "resources"
    res_dir.mkdir(parents=True)
    (res_dir / "icon.ico").write_bytes(b"\x00\x00\x01\x00")
    (res_dir / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (root / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (root / "NOTICE").write_text("Copyright Notice\n", encoding="utf-8")
    (root / "LICENSE-WEIGHTS").write_text("Non-commercial weights\n", encoding="utf-8")
    (root / "THIRD_PARTY_LICENSES.md").write_text("Third-party\n", encoding="utf-8")

    wheel_path = root / "stepcovnet-9.9.9-py3-none-any.whl"
    wheel_path.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    uv_bin = root / "fake_uv_bin"
    uv_bin.write_bytes(b"#!/bin/sh\necho uv\n")
    return wheel_path, uv_bin


class MetadataAndPlatformHelpersTest(unittest.TestCase):
    def test_read_real_pyproject_desktop_metadata(self) -> None:
        version, deps = build_portable_bundle.read_pyproject_desktop_metadata(
            _REPO_ROOT / "pyproject.toml"
        )
        self.assertTrue(version)
        self.assertIn("torch", deps)
        self.assertIn("torchaudio", deps)
        self.assertIn("Pillow", deps)
        self.assertNotIn("notebook", deps)
        self.assertNotIn("tensorboard", deps)
        self.assertNotIn(
            "omar-rq",
            {license_compliance.normalize_requirement_name(d) for d in deps},
        )
        online_deps = build_portable_bundle.read_pyproject_desktop_online_requirements(
            _REPO_ROOT / "pyproject.toml"
        )
        self.assertNotIn(
            "omar-rq",
            {license_compliance.normalize_requirement_name(d) for d in online_deps},
        )

    def test_read_pyproject_metadata_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "pyproject.toml"
            p.write_text("[project]\nname = 'x'\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "version"):
                build_portable_bundle.read_pyproject_desktop_metadata(p)
            p.write_text("[project]\nversion = '1.0'\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "desktop"):
                build_portable_bundle.read_pyproject_desktop_metadata(p)
            p.write_text(
                '[project]\nversion = "1.0"\n[project.optional-dependencies]\n'
                'desktop = ["torch", "omar-rq"]\n'
                'desktop-online = ["Pillow", "omar_rq>=0.1"]\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                build_portable_bundle.read_pyproject_desktop_metadata(p)
            with self.assertRaisesRegex(ValueError, "omar-rq"):
                build_portable_bundle.read_pyproject_desktop_online_requirements(p)

    def test_collect_referenced_stage1_configs_real_and_edge_cases(self) -> None:
        cfgs = build_portable_bundle.collect_referenced_stage1_configs(_REPO_ROOT)
        self.assertTrue(cfgs)
        self.assertTrue(
            all(sub in {"stage1", "baselines"} and p.is_file() for sub, p in cfgs)
        )

        with tempfile.TemporaryDirectory() as tmp:
            empty = pathlib.Path(tmp)
            self.assertEqual(
                build_portable_bundle.collect_referenced_stage1_configs(empty), []
            )
            gen = empty / "configs" / "generation"
            gen.mkdir(parents=True)
            (gen / "broken.json").write_text("{bad", encoding="utf-8")
            (gen / "list.json").write_text("[]", encoding="utf-8")
            (gen / "weird.json").write_text(
                json.dumps(
                    {
                        "stage1": {
                            "models": ["not-a-dict", {"path": ""}, {"path": "flat.pt"}]
                        }
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                build_portable_bundle.collect_referenced_stage1_configs(empty), []
            )

    def test_detect_host_platform_variants(self) -> None:
        with (
            mock.patch.object(build_portable_bundle.sys, "platform", "win32"),
            mock.patch.object(
                build_portable_bundle.platform,
                "machine",
                return_value="AMD64",
                autospec=True,
            ),
        ):
            self.assertEqual(
                build_portable_bundle.detect_host_platform(), "windows-x64"
            )

        with (
            mock.patch.object(build_portable_bundle.sys, "platform", "darwin"),
            mock.patch.object(
                build_portable_bundle.platform,
                "machine",
                return_value="arm64",
                autospec=True,
            ),
        ):
            self.assertEqual(
                build_portable_bundle.detect_host_platform(), "macos-arm64"
            )

        with (
            mock.patch.object(build_portable_bundle.sys, "platform", "darwin"),
            mock.patch.object(
                build_portable_bundle.platform,
                "machine",
                return_value="x86_64",
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            build_portable_bundle.detect_host_platform()

        with (
            mock.patch.object(build_portable_bundle.sys, "platform", "linux"),
            mock.patch.object(
                build_portable_bundle.platform,
                "machine",
                return_value="x86_64",
                autospec=True,
            ),
        ):
            self.assertEqual(build_portable_bundle.detect_host_platform(), "linux-x64")

        with (
            mock.patch.object(build_portable_bundle.sys, "platform", "linux"),
            mock.patch.object(
                build_portable_bundle.platform,
                "machine",
                return_value="riscv64",
                autospec=True,
            ),
            self.assertRaises(RuntimeError),
        ):
            build_portable_bundle.detect_host_platform()


class UvArchiveExtractionAndDownloadTest(unittest.TestCase):
    def test_extract_uv_from_zip_targz_skips_symlinks_and_enforces_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            zip_path = root / "uv-win.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("uv.exe", b"MZ-fake-uv")
            out_win = build_portable_bundle.extract_uv_binary_from_archive(
                zip_path, binary_name="uv.exe", dest_path=root / "out" / "uv.exe"
            )
            self.assertEqual(out_win.read_bytes(), b"MZ-fake-uv")

            with self.assertRaises(FileNotFoundError):
                build_portable_bundle.extract_uv_binary_from_archive(
                    zip_path,
                    binary_name="missing.exe",
                    dest_path=root / "out" / "m.exe",
                )

            tar_path = root / "uv-linux.tar.gz"
            with tarfile.open(tar_path, "w:gz") as tf:
                sym = tarfile.TarInfo("evil/uv")
                sym.type = tarfile.SYMTYPE
                sym.linkname = "/etc/passwd"
                tf.addfile(sym)
                payload = b"ELF-fake-uv"
                ti = tarfile.TarInfo("uv-x86_64-unknown-linux-gnu/uv")
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            out_lin = build_portable_bundle.extract_uv_binary_from_archive(
                tar_path, binary_name="uv", dest_path=root / "out" / "uv"
            )
            self.assertEqual(out_lin.read_bytes(), b"ELF-fake-uv")
            self.assertTrue(bool(out_lin.stat().st_mode & stat.S_IXUSR))

            with self.assertRaises(FileNotFoundError):
                build_portable_bundle.extract_uv_binary_from_archive(
                    tar_path, binary_name="nope", dest_path=root / "out" / "nope"
                )

            with (
                mock.patch.object(
                    tarfile.TarFile, "extractfile", return_value=None, autospec=True
                ),
                self.assertRaisesRegex(FileNotFoundError, "Could not read"),
            ):
                build_portable_bundle.extract_uv_binary_from_archive(
                    tar_path, binary_name="uv", dest_path=root / "out" / "unreadable"
                )

            bad_ext = root / "uv.rar"
            bad_ext.write_bytes(b"123")
            with self.assertRaisesRegex(ValueError, "Unsupported uv archive"):
                build_portable_bundle.extract_uv_binary_from_archive(
                    bad_ext, binary_name="uv", dest_path=root / "out" / "uv2"
                )

            with self.assertRaisesRegex(ValueError, "safety limit"):
                build_portable_bundle.extract_uv_binary_from_archive(
                    zip_path,
                    binary_name="uv.exe",
                    dest_path=root / "out" / "cap.exe",
                    max_bytes=4,
                )

    def test_download_uv_binary_verifies_sha256(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("uv.exe", b"WIN-UV-BYTES")
        zip_bytes = buf.getvalue()
        expected_sha = hashlib.sha256(zip_bytes).hexdigest()

        class _FakeResp(io.BytesIO):
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_args: object) -> None:
                self.close()

        with tempfile.TemporaryDirectory() as tmp:
            dest = pathlib.Path(tmp) / "bin" / "uv.exe"
            with mock.patch.object(
                build_portable_bundle.urllib.request,
                "urlopen",
                side_effect=lambda *_a, **_kw: _FakeResp(zip_bytes),
                autospec=True,
            ):
                got = build_portable_bundle.download_uv_binary(
                    "windows-x64", dest, expected_sha256=expected_sha
                )
                self.assertEqual(got.read_bytes(), b"WIN-UV-BYTES")

                got_no_sha = build_portable_bundle.download_uv_binary(
                    "windows-x64", dest
                )
                self.assertEqual(got_no_sha.read_bytes(), b"WIN-UV-BYTES")

                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    build_portable_bundle.download_uv_binary(
                        "windows-x64", dest, expected_sha256="00" * 32
                    )

            with self.assertRaisesRegex(ValueError, "Unsupported platform"):
                build_portable_bundle.download_uv_binary("plan9-x64", dest)


@pytest.mark.parametrize(
    ("platform_id", "expected_launcher", "expected_uv"),
    [
        ("windows-x64", "Launch StepCOVNet.bat", "bin/uv.exe"),
        ("macos-arm64", "Launch StepCOVNet.command", "bin/uv"),
        ("linux-x64", "launch-stepcovnet.sh", "bin/uv"),
    ],
)
def test_build_portable_bundle_all_platforms_and_zip_modes(
    platform_id: str, expected_launcher: str, expected_uv: str
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        fake_repo = tmp_p / "repo"
        out_dir = tmp_p / "dist"
        wheel_path, uv_bin = _make_fake_repo(fake_repo)
        # Simulate WSL2/NTFS executable bit on data file; zip must still record 0o644.
        (fake_repo / "configs" / "generation" / "fast.json").chmod(0o755)

        res = build_portable_bundle.build_portable_bundle(
            repo_root=fake_repo,
            platform_id=platform_id,
            output_dir=out_dir,
            wheel_path=wheel_path,
            uv_binary=uv_bin,
            embed_uv=True,
            weights_base_url="https://weights.example.com",
            keep_staging=True,
        )
        assert res.archive_path.is_file()
        assert res.sha256_path.is_file()
        assert res.staging_dir is not None
        assert res.archive_sha256 in res.sha256_path.read_text(encoding="utf-8")

        prefix = f"StepCOVNet-Portable-9.9.9-{platform_id}"
        with zipfile.ZipFile(res.archive_path, "r") as zf:
            names = set(zf.namelist())
            assert f"{prefix}/{expected_launcher}" in names
            assert f"{prefix}/{expected_uv}" in names
            assert f"{prefix}/app/requirements-desktop.txt" in names
            assert f"{prefix}/app/bundle_manifest.json" in names
            assert f"{prefix}/app/configs/generation/fast.json" in names
            assert (
                f"{prefix}/app/configs/generation/priors/song_density_prior.json"
                in names
            )
            assert f"{prefix}/app/configs/stage1/s1_run_x.json" in names
            assert f"{prefix}/app/configs/baselines/base_run_z.json" in names
            assert f"{prefix}/resources/icon.ico" in names
            assert f"{prefix}/resources/icon.png" in names
            assert f"{prefix}/LICENSE" in names
            assert f"{prefix}/NOTICE" in names
            assert f"{prefix}/LICENSE-WEIGHTS" in names
            assert f"{prefix}/THIRD_PARTY_LICENSES.md" in names
            # Data files never inherit host 0o755 execute bits.
            fast_mode = (
                zf.getinfo(f"{prefix}/app/configs/generation/fast.json").external_attr
                >> 16
            ) & 0o777
            assert fast_mode == 0o644

            manifest = json.loads(
                zf.read(f"{prefix}/app/bundle_manifest.json").decode("utf-8")
            )
            assert manifest["platform"] == platform_id
            assert manifest["weights_base_url"] == "https://weights.example.com"
            assert manifest["uv_embedded"] is True

            if platform_id != "windows-x64":
                for exec_rel in (expected_launcher, "stepcovnet-cli.sh", expected_uv):
                    info = zf.getinfo(f"{prefix}/{exec_rel}")
                    unix_mode = (info.external_attr >> 16) & 0o777
                    assert unix_mode == 0o755
            else:
                raw_bat = zf.read(f"{prefix}/{expected_launcher}")
                assert b"\r\n" in raw_bat


class BuildPortableBundleTest(unittest.TestCase):
    def test_build_portable_bundle_no_embed_uv_download_uv_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            fake_repo = tmp_p / "repo"
            out_dir = tmp_p / "dist"
            wheel_path, _uv_bin = _make_fake_repo(fake_repo)

            res = build_portable_bundle.build_portable_bundle(
                repo_root=fake_repo,
                platform_id="windows-x64",
                output_dir=out_dir,
                wheel_path=wheel_path,
                embed_uv=False,
            )
            self.assertIsNone(res.staging_dir)
            with zipfile.ZipFile(res.archive_path, "r") as zf:
                names = set(zf.namelist())
                self.assertFalse(any("/bin/uv" in n for n in names))
                manifest = json.loads(
                    zf.read(
                        "StepCOVNet-Portable-9.9.9-windows-x64/app/bundle_manifest.json"
                    ).decode("utf-8")
                )
                self.assertFalse(manifest["uv_embedded"])

            # download_uv=True path delegates to download_uv_binary.
            def _fake_dl(_plat: str, dest: pathlib.Path, **_kw: object) -> pathlib.Path:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"UV-DL")
                return dest

            with mock.patch.object(
                build_portable_bundle,
                "download_uv_binary",
                side_effect=_fake_dl,
                autospec=True,
            ) as mock_dl:
                res_dl = build_portable_bundle.build_portable_bundle(
                    repo_root=fake_repo,
                    platform_id="windows-x64",
                    output_dir=out_dir,
                    wheel_path=wheel_path,
                    download_uv=True,
                    embed_uv=True,
                    keep_staging=True,
                )
            mock_dl.assert_called_once()
            self.assertTrue(res_dl.archive_path.is_file())
            assert res_dl.staging_dir is not None
            stale_marker = res_dl.staging_dir / "stale.tmp"
            stale_marker.write_text("stale", encoding="utf-8")

            # Rebuilding with keep_staging=True replaces an existing staging dir,
            # and wheel_path=None delegates to build_wheel().
            def _fake_build_wheel(
                _repo: pathlib.Path, dst_dir: pathlib.Path, **_kw: object
            ) -> pathlib.Path:
                dst = dst_dir / wheel_path.name
                dst.write_bytes(wheel_path.read_bytes())
                return dst

            with mock.patch.object(
                build_portable_bundle,
                "build_wheel",
                side_effect=_fake_build_wheel,
                autospec=True,
            ) as mock_bw:
                res_rebuilt = build_portable_bundle.build_portable_bundle(
                    repo_root=fake_repo,
                    platform_id="windows-x64",
                    output_dir=out_dir,
                    wheel_path=None,
                    embed_uv=False,
                    keep_staging=True,
                )
            mock_bw.assert_called_once()
            assert res_rebuilt.staging_dir is not None
            self.assertFalse((res_rebuilt.staging_dir / "stale.tmp").exists())

            # Missing configs/generation directory is handled cleanly as a no-op.
            minimal_repo = tmp_p / "minimal_repo"
            minimal_repo.mkdir()
            (minimal_repo / "pyproject.toml").write_text(
                (fake_repo / "pyproject.toml").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            for lic_name in license_compliance.BUNDLED_LICENSE_FILES:
                (minimal_repo / lic_name).write_text(f"{lic_name}\n", encoding="utf-8")
            res_min = build_portable_bundle.build_portable_bundle(
                repo_root=minimal_repo,
                platform_id="linux-x64",
                output_dir=out_dir,
                wheel_path=wheel_path,
                embed_uv=False,
            )
            self.assertTrue(res_min.archive_path.is_file())

            # Missing required license file fails strict bundling.
            (minimal_repo / "NOTICE").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "NOTICE"):
                build_portable_bundle.build_portable_bundle(
                    repo_root=minimal_repo,
                    platform_id="linux-x64",
                    output_dir=out_dir,
                    wheel_path=wheel_path,
                    embed_uv=False,
                )

            with self.assertRaisesRegex(ValueError, "https://"):
                build_portable_bundle.build_portable_bundle(
                    repo_root=fake_repo,
                    platform_id="windows-x64",
                    output_dir=out_dir,
                    wheel_path=wheel_path,
                    embed_uv=False,
                    weights_base_url="http://insecure.example/w",
                )

            with self.assertRaisesRegex(ValueError, "embed_uv=True"):
                build_portable_bundle.build_portable_bundle(
                    repo_root=fake_repo,
                    platform_id="windows-x64",
                    output_dir=out_dir,
                    wheel_path=wheel_path,
                    embed_uv=True,
                )

            with self.assertRaises(FileNotFoundError):
                build_portable_bundle.build_portable_bundle(
                    repo_root=fake_repo,
                    platform_id="windows-x64",
                    output_dir=out_dir,
                    wheel_path=tmp_p / "missing.whl",
                    embed_uv=False,
                )

            with self.assertRaises(FileNotFoundError):
                build_portable_bundle.build_portable_bundle(
                    repo_root=fake_repo,
                    platform_id="windows-x64",
                    output_dir=out_dir,
                    wheel_path=wheel_path,
                    uv_binary=tmp_p / "missing_uv.exe",
                    embed_uv=True,
                )

            with self.assertRaisesRegex(ValueError, "Unsupported platform"):
                build_portable_bundle.build_portable_bundle(
                    repo_root=fake_repo,
                    platform_id="dos-x86",
                    output_dir=out_dir,
                    wheel_path=wheel_path,
                    embed_uv=False,
                )

    def test_build_wheel_success_fallback_and_main_auto_uv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            fake_repo = tmp_p / "repo"
            out_dir = tmp_p / "dist"
            wheel_path, uv_bin = _make_fake_repo(fake_repo)

            def _fake_pip_wheel(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                w_idx = cmd.index("-w")
                w_dir = pathlib.Path(cmd[w_idx + 1])
                (w_dir / "stepcovnet-9.9.9-py3-none-any.whl").write_bytes(b"WHL")
                return subprocess.CompletedProcess(
                    args=cmd, returncode=0, stdout="ok", stderr=""
                )

            with (
                mock.patch.object(
                    build_portable_bundle.shutil,
                    "which",
                    return_value=None,
                    autospec=True,
                ),
                mock.patch.object(
                    build_portable_bundle.subprocess,
                    "run",
                    side_effect=_fake_pip_wheel,
                    autospec=True,
                ),
            ):
                built = build_portable_bundle.build_wheel(fake_repo, tmp_p / "w_out")
            self.assertEqual(built.name, "stepcovnet-9.9.9-py3-none-any.whl")

            with (
                mock.patch.object(
                    build_portable_bundle.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=0, stdout="", stderr=""
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "no .whl found"),
            ):
                build_portable_bundle.build_wheel(
                    fake_repo, tmp_p / "w_empty", uv_bin="/usr/bin/uv"
                )

            with (
                mock.patch.object(
                    build_portable_bundle.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=[], returncode=1, stdout="", stderr="boom"
                    ),
                    autospec=True,
                ),
                self.assertRaisesRegex(RuntimeError, "Wheel build failed"),
            ):
                build_portable_bundle.build_wheel(
                    fake_repo, tmp_p / "wheels", uv_bin="/usr/bin/uv"
                )

            # main() auto-detects host uv when --platform current and --uv-binary omitted.
            stdout = io.StringIO()
            with (
                mock.patch.object(
                    build_portable_bundle,
                    "detect_host_platform",
                    return_value="linux-x64",
                    autospec=True,
                ),
                mock.patch.object(
                    build_portable_bundle.shutil,
                    "which",
                    return_value=str(uv_bin),
                    autospec=True,
                ),
                mock.patch("sys.stdout", stdout),
            ):
                rc = build_portable_bundle.main(
                    [
                        "--repo-root",
                        str(fake_repo),
                        "--platform",
                        "current",
                        "--output-dir",
                        str(out_dir),
                        "--wheel",
                        str(wheel_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("StepCOVNet-Portable-9.9.9-linux-x64.zip", stdout.getvalue())

            # main() without --repo-root uses _repo_root() and --no-embed-uv skips uv lookup.
            stdout_no_uv = io.StringIO()
            with mock.patch("sys.stdout", stdout_no_uv):
                rc_no_uv = build_portable_bundle.main(
                    [
                        "--platform",
                        "linux-x64",
                        "--output-dir",
                        str(out_dir),
                        "--wheel",
                        str(wheel_path),
                        "--no-embed-uv",
                    ]
                )
            self.assertEqual(rc_no_uv, 0)
            self.assertIn("linux-x64.zip", stdout_no_uv.getvalue())

            # Cross-platform build and missing local uv both fall back to download_uv_binary.
            downloaded_platforms: list[str] = []

            def _fake_dl_main(
                plat: str, dest: pathlib.Path, **_kw: object
            ) -> pathlib.Path:
                downloaded_platforms.append(plat)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"UV")
                return dest

            with (
                mock.patch.object(
                    build_portable_bundle,
                    "detect_host_platform",
                    return_value="linux-x64",
                    autospec=True,
                ),
                mock.patch.object(
                    build_portable_bundle,
                    "download_uv_binary",
                    side_effect=_fake_dl_main,
                    autospec=True,
                ),
                mock.patch("sys.stdout", io.StringIO()),
            ):
                rc_xplat = build_portable_bundle.main(
                    [
                        "--repo-root",
                        str(fake_repo),
                        "--platform",
                        "windows-x64",
                        "--output-dir",
                        str(out_dir),
                        "--wheel",
                        str(wheel_path),
                    ]
                )
                self.assertEqual(rc_xplat, 0)

                with mock.patch.object(
                    build_portable_bundle.shutil,
                    "which",
                    return_value=None,
                    autospec=True,
                ):
                    rc_missing_uv = build_portable_bundle.main(
                        [
                            "--repo-root",
                            str(fake_repo),
                            "--platform",
                            "current",
                            "--output-dir",
                            str(out_dir),
                            "--wheel",
                            str(wheel_path),
                        ]
                    )
                self.assertEqual(rc_missing_uv, 0)
            self.assertEqual(downloaded_platforms, ["windows-x64", "linux-x64"])

    def test_validate_manifest_weights_url_accepts_off_sentinels(self) -> None:
        self.assertEqual(build_portable_bundle._validate_manifest_weights_url(""), "")
        for sentinel in ("off", "NONE", "0", "false"):
            self.assertEqual(
                build_portable_bundle._validate_manifest_weights_url(sentinel), "off"
            )
        self.assertEqual(
            build_portable_bundle._validate_manifest_weights_url(
                "https://github.com/cpuguy96/StepCOVNet/releases/download/weights"
            ),
            "https://github.com/cpuguy96/StepCOVNet/releases/download/weights",
        )
        with self.assertRaisesRegex(ValueError, "https://"):
            build_portable_bundle._validate_manifest_weights_url(
                "http://insecure.example"
            )

    def test_release_channel_manifest_and_windows_first_run_nightly_branding(
        self,
    ) -> None:
        self.assertEqual(
            portable_templates.normalize_release_channel("nightly"), "nightly"
        )
        self.assertEqual(
            portable_templates.normalize_release_channel("NIGHTLY"), "nightly"
        )
        self.assertEqual(portable_templates.normalize_release_channel("none"), "stable")
        self.assertEqual(portable_templates.normalize_release_channel(None), "stable")
        self.assertEqual(
            portable_templates.resolve_app_display_name("nightly"),
            "StepCOVNet Nightly",
        )
        self.assertEqual(
            portable_templates.resolve_app_display_name("stable"), "StepCOVNet"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            fake_repo = tmp_p / "repo"
            wheel_path, uv_exe = _make_fake_repo(fake_repo)
            out_dir = tmp_p / "out"

            res = build_portable_bundle.build_portable_bundle(
                repo_root=fake_repo,
                platform_id="windows-x64",
                output_dir=out_dir,
                wheel_path=wheel_path,
                uv_binary=uv_exe,
                release_channel="nightly",
            )
            with zipfile.ZipFile(res.archive_path) as zf:
                manifest_entry = next(
                    n for n in zf.namelist() if n.endswith("/app/bundle_manifest.json")
                )
                manifest = json.loads(zf.read(manifest_entry).decode("utf-8"))
                self.assertEqual(manifest["release_channel"], "nightly")
                ps1_entry = next(
                    n for n in zf.namelist() if n.endswith("/app/first_run_setup.ps1")
                )
                ps1 = zf.read(ps1_entry).decode("utf-8")
                self.assertIn('$form.Text = "StepCOVNet Nightly Setup"', ps1)
                self.assertIn('$titleLabel.Text = "Updating StepCOVNet Nightly"', ps1)
                self.assertIn("Waiting for StepCOVNet Nightly to close...", ps1)
