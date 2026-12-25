from __future__ import annotations

import hashlib
import pathlib
import struct
import tempfile
import unittest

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
