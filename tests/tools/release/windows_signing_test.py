from __future__ import annotations

import hashlib
import os
import pathlib
import stat
import struct
import subprocess
import tempfile
import unittest
from unittest import mock

from tools.release import windows_signing


def make_synthetic_pe(
    *,
    pe_magic: int = 0x10B,
    num_rvas: int = 16,
    signed: bool = False,
    oob_cert: bool = False,
) -> bytes:
    """Build a minimal valid Win32 PE32 / PE32+ byte sequence for testing."""
    buf = bytearray(0x200)
    buf[0:2] = b"MZ"
    pe_off = 0x80
    struct.pack_into("<I", buf, 0x3C, pe_off)
    buf[pe_off : pe_off + 4] = b"PE\x00\x00"
    opt_off = pe_off + 24
    struct.pack_into("<H", buf, opt_off, pe_magic)
    dd_count_off = opt_off + (92 if pe_magic == 0x10B else 108)
    struct.pack_into("<I", buf, dd_count_off, num_rvas)
    if signed or oob_cert:
        sec_dir_off = dd_count_off + 4 + 4 * 8
        cert_off = len(buf)
        cert_bytes = b"\x10\x00\x00\x00\x00\x02\x02\x00" + b"CERTDATA"
        if not oob_cert:
            buf.extend(cert_bytes)
        struct.pack_into("<II", buf, sec_dir_off, cert_off, len(cert_bytes))
    return bytes(buf)


class WindowsSigningTest(unittest.TestCase):
    def test_has_authenticode_signature_and_write_installer_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            self.assertFalse(
                windows_signing.has_authenticode_signature(tmp_p / "missing.exe")
            )
            short_f = tmp_p / "short.exe"
            short_f.write_bytes(b"MZ")
            self.assertFalse(windows_signing.has_authenticode_signature(short_f))

            bad_sig = tmp_p / "badsig.exe"
            bad_sig.write_bytes(b"MZ" + b"\x00" * 0x80)
            self.assertFalse(windows_signing.has_authenticode_signature(bad_sig))

            bad_magic = tmp_p / "badmagic.exe"
            bad_magic.write_bytes(make_synthetic_pe(pe_magic=0x999))
            self.assertFalse(windows_signing.has_authenticode_signature(bad_magic))

            trunc_dir = tmp_p / "trunc.exe"
            trunc_dir.write_bytes(make_synthetic_pe(pe_magic=0x10B)[: 0x80 + 24 + 100])
            self.assertFalse(windows_signing.has_authenticode_signature(trunc_dir))

            low_rva = tmp_p / "lowrva.exe"
            low_rva.write_bytes(make_synthetic_pe(num_rvas=4))
            self.assertFalse(windows_signing.has_authenticode_signature(low_rva))

            oob_pe = tmp_p / "oob.exe"
            oob_pe.write_bytes(make_synthetic_pe(oob_cert=True))
            self.assertFalse(windows_signing.has_authenticode_signature(oob_pe))

            unsigned_pe32 = tmp_p / "unsigned32.exe"
            unsigned_pe32.write_bytes(make_synthetic_pe(pe_magic=0x10B, signed=False))
            self.assertFalse(windows_signing.has_authenticode_signature(unsigned_pe32))

            signed_pe32 = tmp_p / "signed32.exe"
            signed_bytes = make_synthetic_pe(pe_magic=0x10B, signed=True)
            signed_pe32.write_bytes(signed_bytes)
            self.assertTrue(windows_signing.has_authenticode_signature(signed_pe32))

            signed_pe64 = tmp_p / "signed64.exe"
            signed_pe64.write_bytes(make_synthetic_pe(pe_magic=0x20B, signed=True))
            self.assertTrue(windows_signing.has_authenticode_signature(signed_pe64))

            with self.assertRaisesRegex(RuntimeError, "valid Win32 PE"):
                windows_signing.write_installer_sha256(tmp_p / "missing.exe")
            with self.assertRaisesRegex(RuntimeError, "Authenticode-signed"):
                windows_signing.write_installer_sha256(
                    unsigned_pe32, require_signed=True
                )

            sha_path, digest = windows_signing.write_installer_sha256(
                signed_pe32, require_signed=True
            )
            self.assertEqual(digest, hashlib.sha256(signed_bytes).hexdigest())
            self.assertTrue(sha_path.is_file())
            self.assertIn(digest, sha_path.read_text(encoding="utf-8"))

    def test_sign_windows_executable_osslsigncode_signtool_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = pathlib.Path(tmp)
            exe = tmp_p / "StepCOVNet.exe"
            cert = tmp_p / "cert.pfx"
            pe_bytes = make_synthetic_pe(signed=False)
            signed_bytes = make_synthetic_pe(signed=True)
            exe.write_bytes(pe_bytes)
            cert.write_bytes(b"fake-pkcs12")

            # Missing target, missing cert, invalid HTTPS URLs, missing tool
            with self.assertRaises(FileNotFoundError):
                windows_signing.sign_windows_executable(
                    tmp_p / "absent.exe", cert_path=cert, cert_password="pw"
                )
            with self.assertRaises(FileNotFoundError):
                windows_signing.sign_windows_executable(
                    exe, cert_path=tmp_p / "absent.pfx", cert_password="pw"
                )
            with self.assertRaises(ValueError):
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw",
                    timestamp_url="http://insecure.example",
                )
            with self.assertRaises(ValueError):
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw",
                    app_url="ftp://invalid.example",
                )
            with self.assertRaises(FileNotFoundError):
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw",
                    which_fn=lambda _name: None,
                )

            # osslsigncode path: 0o600 passfile, password never in argv, PE validated
            seen_cmds: list[list[str]] = []
            captured_pass_paths: list[pathlib.Path] = []

            def _fake_ossl(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(list(cmd))
                self.assertNotIn("top-secret-pw", cmd)
                pass_path = pathlib.Path(cmd[cmd.index("-readpass") + 1])
                captured_pass_paths.append(pass_path)
                self.assertEqual(pass_path.read_text(encoding="utf-8"), "top-secret-pw")
                if os.name == "posix":
                    mode = stat.S_IMODE(pass_path.stat().st_mode)
                    self.assertEqual(mode, 0o600)
                out_path = pathlib.Path(cmd[cmd.index("-out") + 1])
                out_path.write_bytes(signed_bytes)
                return subprocess.CompletedProcess(cmd, 0, "", "")

            windows_signing.sign_windows_executable(
                exe,
                cert_path=cert,
                cert_password="top-secret-pw",
                timestamp_url="  https://ts.example/rfc3161  ",
                app_name="StepCOVNet Nightly",
                app_url=" https://stepcov.net/app ",
                which_fn=lambda n: (
                    "/usr/bin/osslsigncode" if n == "osslsigncode" else None
                ),
                subprocess_run=_fake_ossl,
            )
            self.assertEqual(exe.read_bytes(), signed_bytes)
            self.assertFalse(captured_pass_paths[0].exists())
            ossl_cmd = seen_cmds[-1]
            self.assertEqual(ossl_cmd[0], "/usr/bin/osslsigncode")
            self.assertEqual(ossl_cmd[ossl_cmd.index("-h") + 1], "sha256")
            self.assertEqual(ossl_cmd[ossl_cmd.index("-n") + 1], "StepCOVNet Nightly")
            self.assertEqual(
                ossl_cmd[ossl_cmd.index("-i") + 1], "https://stepcov.net/app"
            )
            self.assertEqual(
                ossl_cmd[ossl_cmd.index("-ts") + 1], "https://ts.example/rfc3161"
            )

            # osslsigncode failure scrubs password; empty password preserves message
            with self.assertRaises(RuntimeError) as ctx_ossl:
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="top-secret-pw",
                    sign_tool_bin="/usr/bin/osslsigncode",
                    subprocess_run=lambda cmd, **_kw: subprocess.CompletedProcess(
                        cmd, 1, "bad top-secret-pw", "err top-secret-pw"
                    ),
                )
            self.assertNotIn("top-secret-pw", str(ctx_ossl.exception))
            self.assertIn("***", str(ctx_ossl.exception))

            with self.assertRaises(RuntimeError) as ctx_empty_pw:
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="",
                    sign_tool_bin="/usr/bin/osslsigncode",
                    subprocess_run=lambda cmd, **_kw: subprocess.CompletedProcess(
                        cmd, 1, "plain stdout msg", "plain stderr msg"
                    ),
                )
            self.assertIn("plain stdout msg", str(ctx_empty_pw.exception))
            self.assertIn("plain stderr msg", str(ctx_empty_pw.exception))

            with self.assertRaisesRegex(RuntimeError, "valid signed Win32 PE"):
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="",
                    sign_tool_bin="/usr/bin/osslsigncode",
                    subprocess_run=lambda cmd, **_kw: subprocess.CompletedProcess(
                        cmd, 0, "", ""
                    ),
                )

            # signtool path: with & without password, failure scrub, invalid PE check
            signtool_cmds: list[list[str]] = []

            def _fake_signtool(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                signtool_cmds.append(list(cmd))
                return subprocess.CompletedProcess(cmd, 0, "", "")

            windows_signing.sign_windows_executable(
                exe,
                cert_path=cert,
                cert_password="pw2",
                timestamp_url=" https://ts2.example/t ",
                app_name="StepCOVNet Setup",
                app_url=" https://stepcov.net/dl ",
                sign_tool_bin="C:/SDK/signtool.exe",
                subprocess_run=_fake_signtool,
            )
            st_cmd = signtool_cmds[-1]
            self.assertIn("/p", st_cmd)
            self.assertEqual(st_cmd[st_cmd.index("/fd") + 1], "SHA256")
            self.assertEqual(st_cmd[st_cmd.index("/td") + 1], "SHA256")
            self.assertEqual(st_cmd[st_cmd.index("/tr") + 1], "https://ts2.example/t")
            self.assertEqual(st_cmd[st_cmd.index("/d") + 1], "StepCOVNet Setup")
            self.assertEqual(st_cmd[st_cmd.index("/du") + 1], "https://stepcov.net/dl")

            windows_signing.sign_windows_executable(
                exe,
                cert_path=cert,
                cert_password="",
                sign_tool_bin="C:/SDK/signtool.exe",
                subprocess_run=_fake_signtool,
            )
            self.assertNotIn("/p", signtool_cmds[-1])

            with self.assertRaises(RuntimeError) as ctx_st:
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="pw2",
                    sign_tool_bin="C:/SDK/signtool.exe",
                    subprocess_run=lambda cmd, **_kw: subprocess.CompletedProcess(
                        cmd, 2, "pw2 out", "pw2 err"
                    ),
                )
            self.assertNotIn("pw2", str(ctx_st.exception))
            self.assertIn("***", str(ctx_st.exception))

            def _corrupt_target(
                cmd: list[str], **_kw: object
            ) -> subprocess.CompletedProcess[str]:
                exe.write_bytes(b"NOPE")
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with self.assertRaisesRegex(RuntimeError, "valid signed Win32 PE"):
                windows_signing.sign_windows_executable(
                    exe,
                    cert_path=cert,
                    cert_password="",
                    sign_tool_bin="C:/SDK/signtool.exe",
                    subprocess_run=_corrupt_target,
                )

            # Default subprocess_run=None and which_fn=None delegate to module globals
            exe.write_bytes(pe_bytes)
            before_count = len(signtool_cmds)
            with (
                mock.patch.object(
                    windows_signing.shutil,
                    "which",
                    side_effect=lambda n: (
                        "C:/SDK/signtool.exe" if n == "signtool" else None
                    ),
                    autospec=True,
                ) as m_which,
                mock.patch.object(
                    windows_signing.subprocess,
                    "run",
                    side_effect=_fake_signtool,
                    autospec=True,
                ) as m_run,
            ):
                windows_signing.sign_windows_executable(
                    exe, cert_path=cert, cert_password=""
                )
                m_which.assert_called()
                m_run.assert_called_once()
                self.assertEqual(len(signtool_cmds), before_count + 1)


if __name__ == "__main__":
    unittest.main()
