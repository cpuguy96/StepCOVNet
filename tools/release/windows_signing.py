"""Win32 PE Authenticode signing, inspection, and SHA-256 checksum helpers."""

from __future__ import annotations

import collections.abc
import hashlib
import os
import pathlib
import shutil
import struct
import subprocess
import tempfile
import typing
import urllib.parse

_HASH_CHUNK_BYTES: int = 1024 * 1024
_SIGN_TIMEOUT_SEC: float = 120.0
PE_MAGIC: bytes = b"MZ"
_PE_SIGNATURE: bytes = b"PE\x00\x00"
_PE32_MAGIC: int = 0x10B
_PE32PLUS_MAGIC: int = 0x20B
_PE_SECURITY_DIR_INDEX: int = 4
_MIN_WIN_CERTIFICATE_BYTES: int = 8
DEFAULT_TIMESTAMP_URL: str = "https://timestamp.digicert.com"
SIGN_CERT_PASSWORD_ENV_VAR: str = "STEPCOVNET_SIGN_CERT_PASSWORD"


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


def _validate_https_url(url: str, *, field_name: str) -> str:
    """Validate that ``url`` is a well-formed ``https://`` URL.

    Args:
        url: Candidate URL string.
        field_name: Parameter name included in error messages.

    Returns:
        Trimmed HTTPS URL string.

    Raises:
        ValueError: If ``url`` does not use ``https://`` with a non-empty host.
    """
    cleaned = str(url).strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"{field_name} must be a valid https:// URL, got {url!r}")
    return cleaned


def _scrub_secret(text: str, secret: str) -> str:
    """Replace literal ``secret`` occurrences in ``text`` with ``***``.

    Args:
        text: Output log text that may contain a password.
        secret: Secret string to redact when non-empty.

    Returns:
        Redacted output text.
    """
    return text.replace(secret, "***") if secret else text


def sign_windows_executable(
    exe_path: pathlib.Path,
    *,
    cert_path: pathlib.Path,
    cert_password: str,
    timestamp_url: str = DEFAULT_TIMESTAMP_URL,
    sign_tool_bin: str | None = None,
    app_name: str = "StepCOVNet",
    app_url: str = "https://stepcov.net",
    subprocess_run: collections.abc.Callable[..., typing.Any] | None = None,
    which_fn: collections.abc.Callable[[str], str | None] | None = None,
) -> None:
    """Apply an Authenticode SHA-256 signature with RFC3161 timestamp to ``exe_path``.

    Supports ``osslsigncode`` (Linux/macOS CI runners) and Windows ``signtool``.
    With ``osslsigncode``, the PKCS#12 password is written to a ``0o600``
    temporary file (``-readpass``) so it never appears in process arguments.

    Args:
        exe_path: Target Windows PE executable to sign in place.
        cert_path: Path to the PKCS#12 (``.pfx`` / ``.p12``) code-signing certificate.
        cert_password: Password protecting ``cert_path``.
        timestamp_url: HTTPS RFC3161 timestamp server URL.
        sign_tool_bin: Optional explicit path to ``osslsigncode`` or ``signtool``.
        app_name: Human-readable publisher/application description embedded in
            signature metadata.
        app_url: HTTPS informational URL embedded in signature metadata.
        subprocess_run: Optional subprocess runner override (defaults to
            :func:`subprocess.run`).
        which_fn: Optional executable lookup override (defaults to
            :func:`shutil.which`).

    Raises:
        FileNotFoundError: If ``exe_path``, ``cert_path``, or the signing tool
            is missing.
        ValueError: If ``timestamp_url`` or ``app_url`` is not ``https://``.
        RuntimeError: If signing fails or produces an invalid PE binary.
    """
    target = exe_path.resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Executable to sign not found: {target}")
    cert = cert_path.resolve()
    if not cert.is_file():
        raise FileNotFoundError(f"Code-signing certificate not found: {cert}")
    safe_ts_url = _validate_https_url(timestamp_url, field_name="timestamp_url")
    safe_app_url = _validate_https_url(app_url, field_name="app_url")

    run_cmd = subprocess.run if subprocess_run is None else subprocess_run
    lookup = shutil.which if which_fn is None else which_fn

    tool = (
        sign_tool_bin
        or lookup("osslsigncode")
        or lookup("signtool")
        or lookup("signtool.exe")
    )
    if not tool:
        raise FileNotFoundError(
            "Neither osslsigncode nor signtool found on PATH. Install osslsigncode "
            "(`apt-get install osslsigncode`) or Windows SDK signtool to sign "
            ".exe binaries."
        )

    tool_name = pathlib.Path(tool).name.lower()
    if "signtool" in tool_name:
        cmd = [
            tool,
            "sign",
            "/fd",
            "SHA256",
            "/f",
            str(cert),
        ]
        if cert_password:
            cmd.extend(["/p", cert_password])
        cmd.extend(
            [
                "/tr",
                safe_ts_url,
                "/td",
                "SHA256",
                "/d",
                app_name,
                "/du",
                safe_app_url,
                str(target),
            ]
        )
        res = run_cmd(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SIGN_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            stdout = _scrub_secret(res.stdout, cert_password)
            stderr = _scrub_secret(res.stderr, cert_password)
            raise RuntimeError(
                f"signtool failed for {target.name} (exit {res.returncode}):\n"
                f"stdout: {stdout}\nstderr: {stderr}"
            )
        if not target.is_file() or target.read_bytes()[:2] != PE_MAGIC:
            raise RuntimeError(f"Expected valid signed Win32 PE binary at {target}")
        return

    with tempfile.TemporaryDirectory(prefix="stepcovnet_sign_") as tmp:
        tmp_p = pathlib.Path(tmp)
        pass_file = tmp_p / "cert.pass"
        pass_fd = os.open(str(pass_file), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(pass_fd, "w", encoding="utf-8") as fh:
            fh.write(cert_password)
        signed_out = tmp_p / target.name
        cmd = [
            tool,
            "sign",
            "-pkcs12",
            str(cert),
            "-readpass",
            str(pass_file),
            "-h",
            "sha256",
            "-n",
            app_name,
            "-i",
            safe_app_url,
            "-ts",
            safe_ts_url,
            "-in",
            str(target),
            "-out",
            str(signed_out),
        ]
        res = run_cmd(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SIGN_TIMEOUT_SEC,
            check=False,
        )
        if res.returncode != 0:
            stdout = _scrub_secret(res.stdout, cert_password)
            stderr = _scrub_secret(res.stderr, cert_password)
            raise RuntimeError(
                f"osslsigncode failed for {target.name} (exit {res.returncode}):\n"
                f"stdout: {stdout}\nstderr: {stderr}"
            )
        if not signed_out.is_file() or signed_out.read_bytes()[:2] != PE_MAGIC:
            raise RuntimeError(f"Expected valid signed Win32 PE binary at {signed_out}")
        shutil.copy2(signed_out, target)


__all__ = [
    "DEFAULT_TIMESTAMP_URL",
    "PE_MAGIC",
    "SIGN_CERT_PASSWORD_ENV_VAR",
    "compute_file_sha256",
    "has_authenticode_signature",
    "sign_windows_executable",
    "write_installer_sha256",
]
