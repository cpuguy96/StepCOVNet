"""Upload signed Android App Bundles (``.aab``) to Google Play via Android Publisher v3.

Stdlib + ``openssl`` uploader (zero third-party pip dependencies): signs an
RS256 service-account JWT, exchanges it for a short-lived Google OAuth access
token, validates the ``.aab`` archive, creates a Play Edit, uploads the bundle,
assigns it to the target track (default ``internal``), commits the edit, and
cleans up uncommitted edits on failure.
"""

from __future__ import annotations

import argparse
import base64
import collections.abc
import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

from tools.release import ms_store_payload

DEFAULT_PACKAGE_NAME: str = "net.stepcov.app"
DEFAULT_TRACK: str = "internal"
DEFAULT_STATUS: str = "completed"
DEFAULT_LANGUAGE: str = "en-US"
DEFAULT_API_BASE: str = "https://androidpublisher.googleapis.com"
DEFAULT_TOKEN_URL: str = "https://oauth2.googleapis.com/token"
ANDROID_PUBLISHER_SCOPE: str = "https://www.googleapis.com/auth/androidpublisher"
SERVICE_ACCOUNT_ENV_VAR: str = "PLAY_SERVICE_ACCOUNT_JSON"

DEFAULT_HTTP_TIMEOUT_SEC: float = 60.0
DEFAULT_UPLOAD_TIMEOUT_SEC: float = 300.0
MAX_RELEASE_NOTES_CHARS: int = 500

ALLOWED_TRACKS: frozenset[str] = frozenset({"internal", "alpha", "beta", "production"})
ALLOWED_STATUSES: frozenset[str] = frozenset({"completed", "draft"})
_ALLOWED_TOKEN_HOSTS: frozenset[str] = frozenset(
    {"oauth2.googleapis.com", "accounts.google.com", "www.googleapis.com"}
)
_PACKAGE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+$")
_LANG_RE = re.compile(r"^[A-Za-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")


@dataclasses.dataclass(frozen=True)
class ServiceAccountCredentials:
    """Validated Google Play service-account credentials parsed from JSON.

    Attributes:
        client_email: Service account email used as JWT ``iss``.
        private_key: PEM-encoded RSA private key for RS256 signing.
        token_uri: HTTPS OAuth 2.0 token endpoint URL.
        private_key_id: Optional key ID placed in the JWT ``kid`` header.
    """

    client_email: str
    private_key: str
    token_uri: str = DEFAULT_TOKEN_URL
    private_key_id: str | None = None


@dataclasses.dataclass(frozen=True)
class PlayUploadResult:
    """Outcome summary returned by :func:`upload_aab_to_play_store`.

    Attributes:
        package_name: Android application ID (e.g. ``net.stepcov.app``).
        track: Google Play track name (``internal``, ``alpha``, ``beta``, etc.).
        status: Track release status (``completed`` or ``draft``).
        edit_id: Google Play Edit ID (``"dry-run"`` when ``dry_run=True``).
        version_code: ``versionCode`` assigned by Google Play (``0`` on dry run).
        sha256: Lowercase hex SHA-256 digest of the uploaded ``.aab``.
        release_name: Play Console release display name.
        committed: Whether the Play Edit was committed live.
    """

    package_name: str
    track: str
    status: str
    edit_id: str
    version_code: int
    sha256: str
    release_name: str
    committed: bool


def validate_package_name(package_name: str) -> str:
    """Return a validated Android application ID."""
    cleaned = str(package_name).strip()
    if not _PACKAGE_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Android package_name: {package_name!r}")
    return cleaned


def validate_track(track: str) -> str:
    """Return a validated Google Play release track name."""
    cleaned = str(track).strip().lower()
    if cleaned not in ALLOWED_TRACKS:
        allowed = ", ".join(sorted(ALLOWED_TRACKS))
        raise ValueError(
            f"Unsupported Play track {track!r}; expected one of: {allowed}"
        )
    return cleaned


def validate_status(status: str) -> str:
    """Return a validated Google Play track release status."""
    cleaned = str(status).strip()
    if cleaned not in ALLOWED_STATUSES:
        allowed = ", ".join(sorted(ALLOWED_STATUSES))
        raise ValueError(
            f"Unsupported Play release status {status!r}; expected one of: {allowed}"
        )
    return cleaned


def validate_language(language: str) -> str:
    """Return a validated BCP-47 release-notes locale code."""
    cleaned = str(language).strip()
    if not _LANG_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Play release-notes language tag: {language!r}")
    return cleaned


def validate_aab_file(aab_path: pathlib.Path) -> str:
    """Return SHA-256 hex digest after verifying ``aab_path`` is a valid ``.aab``."""
    if not aab_path.is_file():
        raise FileNotFoundError(f"AAB file not found: {aab_path}")
    if aab_path.stat().st_size <= 0:
        raise ValueError(f"AAB file is empty: {aab_path}")
    try:
        with zipfile.ZipFile(aab_path, "r") as zf:
            names = set(zf.namelist())
    except zipfile.BadZipFile as exc:
        raise ValueError(f"File is not a valid ZIP/AAB archive: {aab_path}") from exc
    if "base/manifest/AndroidManifest.xml" not in names:
        raise ValueError(
            f"Archive is missing base/manifest/AndroidManifest.xml: {aab_path}"
        )
    digest = hashlib.sha256()
    with aab_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_service_account_json(raw_json: str) -> ServiceAccountCredentials:
    """Return validated :class:`ServiceAccountCredentials` parsed from JSON text."""
    text = str(raw_json).strip()
    if not text:
        raise ValueError("Service account JSON is empty.")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Service account JSON is not valid JSON: {exc.msg}") from None
    if not isinstance(parsed, dict):
        raise ValueError("Service account JSON root must be an object.")

    client_email = str(parsed.get("client_email") or "").strip()
    if not client_email or "@" not in client_email:
        raise ValueError("Service account JSON missing valid 'client_email'.")

    private_key = str(parsed.get("private_key") or "").strip()
    if "-----BEGIN " not in private_key or "PRIVATE KEY-----" not in private_key:
        raise ValueError("Service account JSON missing valid PEM 'private_key'.")

    token_uri = ms_store_payload.validate_https_url(
        str(parsed.get("token_uri") or DEFAULT_TOKEN_URL).strip(),
        field_name="token_uri",
    )
    host = (urllib.parse.urlsplit(token_uri).hostname or "").lower()
    if host not in _ALLOWED_TOKEN_HOSTS:
        raise ValueError(f"Unsupported Google OAuth token_uri host: {host!r}")
    raw_kid = parsed.get("private_key_id")
    kid = str(raw_kid).strip() if isinstance(raw_kid, str) and raw_kid.strip() else None
    return ServiceAccountCredentials(
        client_email=client_email,
        private_key=private_key,
        token_uri=token_uri,
        private_key_id=kid,
    )


def format_release_notes(
    notes_text: str = "",
    *,
    version_name: str = "",
    max_chars: int = MAX_RELEASE_NOTES_CHARS,
) -> str:
    """Return player-facing Play Store release notes capped at ``max_chars``."""
    if max_chars < 20:
        raise ValueError(f"max_chars must be >= 20, got {max_chars}")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(notes_text or ""))
    body = "\n".join(ln.strip() for ln in cleaned.splitlines() if ln.strip()).strip()
    if not body:
        ver = str(version_name).strip().lstrip("v")
        body = (
            f"StepCOVNet {ver} update with UI polish and bug fixes."
            if ver
            else "StepCOVNet update with UI polish and bug fixes."
        )
    return body if len(body) <= max_chars else body[: max_chars - 3].rstrip() + "..."


def _b64url(data: bytes) -> str:
    """Return unpadded base64url encoding of ``data``."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _sign_rs256_with_openssl(signing_input: bytes, private_key_pem: str) -> bytes:
    """Return RSASSA-PKCS1-v1_5 SHA-256 signature bytes via ``openssl``."""
    openssl_bin = shutil.which("openssl")
    if not openssl_bin:
        raise RuntimeError(
            "openssl executable not found on PATH; cannot sign Google OAuth JWT."
        )
    with tempfile.TemporaryDirectory(prefix="stepcov_play_jwt_") as tmp_dir:
        key_path = pathlib.Path(tmp_dir) / "sa.key"
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            raise
        with fh:
            fh.write(private_key_pem)
            if not private_key_pem.endswith("\n"):
                fh.write("\n")
        proc = subprocess.run(
            [openssl_bin, "dgst", "-sha256", "-sign", str(key_path)],
            input=signing_input,
            capture_output=True,
            timeout=30.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            err = ms_store_payload.scrub_secret(
                proc.stderr.decode("utf-8", errors="replace").strip()[:300],
                private_key_pem,
            )
            raise RuntimeError(f"openssl RS256 signing failed: {err}")
        return proc.stdout


def build_signed_jwt(
    creds: ServiceAccountCredentials,
    *,
    scope: str = ANDROID_PUBLISHER_SCOPE,
    now_epoch: int | None = None,
    lifetime_sec: int = 3600,
) -> str:
    """Return an RS256-signed OAuth 2.0 JWT assertion for Google APIs."""
    if not 60 <= lifetime_sec <= 3600:
        raise ValueError(
            f"lifetime_sec must be between 60 and 3600, got {lifetime_sec}"
        )
    issued_at = int(time.time()) if now_epoch is None else int(now_epoch)
    header: dict[str, Any] = {"alg": "RS256", "typ": "JWT"}
    if creds.private_key_id:
        header["kid"] = creds.private_key_id
    claims: dict[str, Any] = {
        "iss": creds.client_email,
        "scope": scope,
        "aud": creds.token_uri,
        "iat": issued_at,
        "exp": issued_at + lifetime_sec,
    }
    enc_hdr = _b64url(
        json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    enc_claims = _b64url(
        json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    sig = _sign_rs256_with_openssl(
        f"{enc_hdr}.{enc_claims}".encode("ascii"), creds.private_key
    )
    return f"{enc_hdr}.{enc_claims}.{_b64url(sig)}"


def _scrub_secrets(text: str, secrets: collections.abc.Sequence[str]) -> str:
    """Return ``text`` with every non-empty secret string replaced."""
    out = text
    for secret in secrets:
        if secret:
            out = ms_store_payload.scrub_secret(out, secret)
    return out


def _http_request_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: Any | None = None,
    form_body: dict[str, str] | None = None,
    raw_body: bytes | None = None,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
    secrets_to_scrub: collections.abc.Sequence[str] = (),
) -> dict[str, Any]:
    """Return parsed JSON object (or ``{}``) from an HTTPS API request."""
    safe_url = ms_store_payload.validate_https_url(url, field_name="url")
    req_headers = {"User-Agent": "StepCOVNet-Play-Uploader/1.0"}
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if raw_body is not None:
        data = raw_body
        req_headers.setdefault("Content-Type", "application/octet-stream")
        req_headers["Content-Length"] = str(len(raw_body))
    elif json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    elif form_body is not None:
        data = urllib.parse.urlencode(form_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")

    req = urllib.request.Request(
        safe_url, data=data, method=method, headers=req_headers
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
    except urllib.error.HTTPError as exc:
        body = _scrub_secrets(
            exc.read().decode("utf-8", errors="replace")[:600], secrets_to_scrub
        )
        raise RuntimeError(
            f"Google Play API {method} {safe_url} failed with HTTP {exc.code}: {body}"
        ) from None
    except urllib.error.URLError as exc:
        reason = _scrub_secrets(str(exc.reason), secrets_to_scrub)
        raise RuntimeError(
            f"Google Play API {method} {safe_url} network error: {reason}"
        ) from None

    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from Google Play API {method} {safe_url}: {exc.msg}"
        ) from None
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from {method} {safe_url}, got {type(parsed).__name__}"
        )
    return parsed


def acquire_access_token(
    creds: ServiceAccountCredentials,
    *,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> str:
    """Return a short-lived Google OAuth 2.0 bearer access token."""
    jwt_assertion = build_signed_jwt(creds)
    payload = _http_request_json(
        creds.token_uri,
        method="POST",
        form_body={
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": jwt_assertion,
        },
        timeout_sec=timeout_sec,
        secrets_to_scrub=(creds.private_key, jwt_assertion),
    )
    token = str(payload.get("access_token") or "").strip()
    if not token:
        raise RuntimeError(
            "Google OAuth token response did not include 'access_token'."
        )
    return token


def upload_aab_to_play_store(
    *,
    aab_path: pathlib.Path,
    service_account_json: str,
    package_name: str = DEFAULT_PACKAGE_NAME,
    track: str = DEFAULT_TRACK,
    status: str = DEFAULT_STATUS,
    version_name: str = "",
    release_notes: str = "",
    language: str = DEFAULT_LANGUAGE,
    changes_not_sent_for_review: bool = False,
    api_base: str = DEFAULT_API_BASE,
    http_timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
    upload_timeout_sec: float = DEFAULT_UPLOAD_TIMEOUT_SEC,
    dry_run: bool = False,
) -> PlayUploadResult:
    """Return :class:`PlayUploadResult` after uploading and committing an ``.aab``."""
    clean_pkg = validate_package_name(package_name)
    clean_track = validate_track(track)
    clean_status = validate_status(status)
    clean_lang = validate_language(language)
    clean_base = ms_store_payload.validate_https_url(
        api_base, field_name="api_base"
    ).rstrip("/")
    local_sha256 = validate_aab_file(aab_path)
    creds = parse_service_account_json(service_account_json)
    formatted_notes = format_release_notes(release_notes, version_name=version_name)
    release_name = str(version_name).strip().lstrip("v") or aab_path.stem

    if dry_run:
        return PlayUploadResult(
            package_name=clean_pkg,
            track=clean_track,
            status=clean_status,
            edit_id="dry-run",
            version_code=0,
            sha256=local_sha256,
            release_name=release_name,
            committed=False,
        )

    access_token = acquire_access_token(creds, timeout_sec=http_timeout_sec)
    auth_headers = {"Authorization": f"Bearer {access_token}"}
    scrub = (creds.private_key, access_token)
    pkg_escaped = urllib.parse.quote(clean_pkg, safe="")
    edits_url = f"{clean_base}/androidpublisher/v3/applications/{pkg_escaped}/edits"

    edit_resp = _http_request_json(
        edits_url,
        method="POST",
        headers=auth_headers,
        json_body={},
        timeout_sec=http_timeout_sec,
        secrets_to_scrub=scrub,
    )
    edit_id = str(edit_resp.get("id") or "").strip()
    if not edit_id:
        raise RuntimeError("Google Play edits.insert response did not include 'id'.")

    edit_escaped = urllib.parse.quote(edit_id, safe="")
    edit_url = f"{edits_url}/{edit_escaped}"
    try:
        upload_url = (
            f"{clean_base}/upload/androidpublisher/v3/applications/{pkg_escaped}"
            f"/edits/{edit_escaped}/bundles?uploadType=media"
        )
        bundle_resp = _http_request_json(
            upload_url,
            method="POST",
            headers=auth_headers,
            raw_body=aab_path.read_bytes(),
            timeout_sec=upload_timeout_sec,
            secrets_to_scrub=scrub,
        )
        raw_vc = bundle_resp.get("versionCode")
        if isinstance(raw_vc, bool):
            raise RuntimeError(f"Invalid Play versionCode: {raw_vc!r}")
        try:
            version_code = int(raw_vc)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            raise RuntimeError(f"Invalid Play versionCode: {raw_vc!r}") from None
        if version_code <= 0:
            raise RuntimeError(f"Non-positive Play versionCode: {version_code}")
        raw_remote_sha = str(bundle_resp.get("sha256") or "").strip().lower()
        if raw_remote_sha and raw_remote_sha != local_sha256.lower():
            raise RuntimeError(
                f"Uploaded .aab SHA-256 mismatch: expected {local_sha256}, got {raw_remote_sha}"
            )
        remote_sha256 = raw_remote_sha or local_sha256

        track_url = f"{edit_url}/tracks/{urllib.parse.quote(clean_track, safe='')}"
        _http_request_json(
            track_url,
            method="PUT",
            headers=auth_headers,
            json_body={
                "track": clean_track,
                "releases": [
                    {
                        "name": release_name,
                        "versionCodes": [str(version_code)],
                        "status": clean_status,
                        "releaseNotes": [
                            {"language": clean_lang, "text": formatted_notes}
                        ],
                    }
                ],
            },
            timeout_sec=http_timeout_sec,
            secrets_to_scrub=scrub,
        )

        commit_url = f"{edit_url}:commit"
        if changes_not_sent_for_review:
            commit_url += "?changesNotSentForReview=true"
        _http_request_json(
            commit_url,
            method="POST",
            headers=auth_headers,
            json_body={},
            timeout_sec=http_timeout_sec,
            secrets_to_scrub=scrub,
        )
    except Exception:
        with contextlib.suppress(Exception):
            _http_request_json(
                edit_url,
                method="DELETE",
                headers=auth_headers,
                timeout_sec=min(15.0, http_timeout_sec),
                secrets_to_scrub=scrub,
            )
        raise

    return PlayUploadResult(
        package_name=clean_pkg,
        track=clean_track,
        status=clean_status,
        edit_id=edit_id,
        version_code=version_code,
        sha256=remote_sha256,
        release_name=release_name,
        committed=True,
    )


def _write_summary(summary_path: pathlib.Path, res: PlayUploadResult) -> None:
    """Append a concise Markdown upload receipt to ``summary_path``."""
    mode = "Committed" if res.committed else "Dry-run validated"
    text = (
        "### Google Play Upload\n\n"
        f"- **Status:** {mode}\n"
        f"- **Package:** `{res.package_name}`\n"
        f"- **Track:** `{res.track}` (`{res.status}`)\n"
        f"- **Release:** `{res.release_name}` (`versionCode={res.version_code}`)\n"
        f"- **SHA-256:** `{res.sha256}`\n\n"
    )
    with summary_path.open("a", encoding="utf-8") as fh:
        fh.write(text)


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for uploading a signed ``.aab`` to Google Play Console."""
    parser = argparse.ArgumentParser(description="Upload signed .aab to Google Play.")
    parser.add_argument("--aab", required=True, help="Signed release .aab path.")
    parser.add_argument(
        "--track", default=DEFAULT_TRACK, choices=sorted(ALLOWED_TRACKS)
    )
    parser.add_argument(
        "--status", default=DEFAULT_STATUS, choices=sorted(ALLOWED_STATUSES)
    )
    for flag, default in (
        ("--package-name", DEFAULT_PACKAGE_NAME),
        ("--version-name", ""),
        ("--release-notes", ""),
        ("--language", DEFAULT_LANGUAGE),
        ("--service-account-file", ""),
        ("--service-account-env", SERVICE_ACCOUNT_ENV_VAR),
        ("--summary-file", ""),
    ):
        parser.add_argument(flag, default=default)
    parser.add_argument("--changes-not-sent-for-review", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.service_account_file:
        sa_json = pathlib.Path(args.service_account_file).read_text(encoding="utf-8")
    else:
        sa_json = os.environ.get(args.service_account_env, "")
        if not sa_json.strip():
            print(
                f"Missing credentials in {args.service_account_env!r} (or --service-account-file).",
                file=sys.stderr,
            )
            return 2

    res = upload_aab_to_play_store(
        aab_path=pathlib.Path(args.aab),
        service_account_json=sa_json,
        package_name=args.package_name,
        track=args.track,
        status=args.status,
        version_name=args.version_name,
        release_notes=args.release_notes,
        language=args.language,
        changes_not_sent_for_review=bool(args.changes_not_sent_for_review),
        dry_run=bool(args.dry_run),
    )
    if args.summary_file:
        _write_summary(pathlib.Path(args.summary_file), res)
    state = "Committed" if res.committed else "Dry-run OK"
    print(
        f"[PLAY-UPLOAD] {state}: {res.package_name} track={res.track} status={res.status} release={res.release_name} versionCode={res.version_code} sha256={res.sha256[:12]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
