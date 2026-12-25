"""Win32 PE Authenticode inspection and SHA-256 checksum helpers."""

from __future__ import annotations

import hashlib
import pathlib
import struct

_HASH_CHUNK_BYTES: int = 1024 * 1024
PE_MAGIC: bytes = b"MZ"
_PE_SIGNATURE: bytes = b"PE\x00\x00"
_PE32_MAGIC: int = 0x10B
_PE32PLUS_MAGIC: int = 0x20B
_PE_SECURITY_DIR_INDEX: int = 4
_MIN_WIN_CERTIFICATE_BYTES: int = 8


def compute_file_sha256(path: pathlib.Path) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``path``.

    Args:
        path: File path on disk.

    Returns:
        Lowercase 64-character SHA-256 hex string.
    """
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def has_authenticode_signature(pe_path: pathlib.Path) -> bool:
    """Return ``True`` if ``pe_path`` contains a non-empty PE Authenticode table.

    Parses the Win32 PE/PE32+ header offline and checks that DataDirectory[4]
    (``IMAGE_DIRECTORY_ENTRY_SECURITY``) points to a valid certificate table
    within the file bounds.

    Args:
        pe_path: Path to a Windows PE executable (``.exe`` / ``.dll``).

    Returns:
        ``True`` if an Authenticode certificate table is present, else ``False``.
    """
    if not pe_path.is_file():
        return False
    data = pe_path.read_bytes()
    if len(data) < 0x40 or data[:2] != PE_MAGIC:
        return False
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    opt_off = pe_off + 24
    if opt_off + 2 > len(data) or data[pe_off : pe_off + 4] != _PE_SIGNATURE:
        return False
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic == _PE32_MAGIC:
        dd_count_off = opt_off + 92
    elif magic == _PE32PLUS_MAGIC:
        dd_count_off = opt_off + 108
    else:
        return False
    sec_dir_off = dd_count_off + 4 + _PE_SECURITY_DIR_INDEX * 8
    if sec_dir_off + 8 > len(data):
        return False
    num_rvas = struct.unpack_from("<I", data, dd_count_off)[0]
    if num_rvas <= _PE_SECURITY_DIR_INDEX:
        return False
    cert_offset, cert_size = struct.unpack_from("<II", data, sec_dir_off)
    return (
        cert_offset > 0
        and cert_size >= _MIN_WIN_CERTIFICATE_BYTES
        and cert_offset + cert_size <= len(data)
    )


def write_installer_sha256(
    installer_path: pathlib.Path,
    *,
    require_signed: bool = False,
) -> tuple[pathlib.Path, str]:
    """Validate a compiled Windows installer ``.exe`` and write its ``.sha256`` file.

    Args:
        installer_path: Path to ``StepCOVNet-Setup-*.exe``.
        require_signed: If ``True``, fail unless ``installer_path`` contains an
            embedded Authenticode signature table.

    Returns:
        Tuple ``(sha256_path, hex_digest)``.

    Raises:
        RuntimeError: If ``installer_path`` is not a valid PE binary or fails
            the ``require_signed`` check.
    """
    target = installer_path.resolve()
    if not target.is_file() or target.read_bytes()[:2] != PE_MAGIC:
        raise RuntimeError(f"Expected valid Win32 PE installer at {target}")
    if require_signed and not has_authenticode_signature(target):
        raise RuntimeError(f"Expected Authenticode-signed Win32 PE binary at {target}")
    digest = compute_file_sha256(target)
    sha256_path = target.with_suffix(".exe.sha256")
    sha256_path.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    return sha256_path, digest


__all__ = [
    "PE_MAGIC",
    "compute_file_sha256",
    "has_authenticode_signature",
    "write_installer_sha256",
]
