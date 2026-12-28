"""Publish Windows MSIX updates to the Microsoft Store via Submission API v1.0.

Stdlib-only publisher: acquires an Entra ID OAuth 2.0 token, verifies the app
has a published baseline submission, replaces any uncommitted draft, clones the
latest published submission, swaps in the new ``.msix``, formats release notes,
uploads the ZIP bundle to Azure Blob Storage, commits, and polls status.
"""

from __future__ import annotations

import argparse
import collections.abc
import dataclasses
import json
import os
import pathlib
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

from tools.release import ms_store_payload, windows_msix
from tools.release.ms_store_payload import (
    DEFAULT_STORE_LISTING_REL_PATH,
    MAX_RELEASE_NOTES_CHARS,
    StoreListingCopy,
    format_store_release_notes,
    load_store_listing,
    prepare_submission_payload,
    read_msix_version,
    validate_product_id,
    validate_store_public_copy,
    validate_tenant_id,
)

DEFAULT_PRODUCT_ID: str = "9PM43QZT7GFH"
DEFAULT_API_BASE: str = "https://manage.devcenter.microsoft.com"
DEFAULT_TOKEN_HOST: str = "https://login.microsoftonline.com"
DEFAULT_HTTP_TIMEOUT_SEC: float = 60.0
DEFAULT_UPLOAD_TIMEOUT_SEC: float = 300.0
DEFAULT_POLL_TIMEOUT_SEC: float = 600.0
DEFAULT_POLL_INTERVAL_SEC: float = 15.0

TENANT_ID_ENV_VAR: str = "MS_STORE_TENANT_ID"
CLIENT_ID_ENV_VAR: str = "MS_STORE_CLIENT_ID"
CLIENT_SECRET_ENV_VAR: str = "MS_STORE_CLIENT_SECRET"

_IN_PROGRESS_COMMIT_STATUSES: frozenset[str] = frozenset({"CommitStarted"})
_SUCCESS_SUBMISSION_STATUSES: frozenset[str] = frozenset(
    (
        "PreProcessing",
        "Certification",
        "Release",
        "PendingPublication",
        "Publishing",
        "Published",
    )
)
_FAILED_SUBMISSION_STATUSES: frozenset[str] = frozenset(
    (
        "CommitFailed",
        "PreProcessingFailed",
        "CertificationFailed",
        "ReleaseFailed",
        "PublishFailed",
        "Canceled",
    )
)
_EDITABLE_DRAFT_STATUSES: frozenset[str] = frozenset({"PendingCommit"})


@dataclasses.dataclass(frozen=True)
class StorePublishResult:
    """Outcome summary returned by :func:`publish_msix_to_store`."""

    product_id: str
    submission_id: str
    msix_filename: str
    status: str
    replaced_pending_id: str | None = None


def _http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: Any | None = None,
    form_body: dict[str, str] | None = None,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
    secret_to_scrub: str = "",
) -> dict[str, Any]:
    """Execute an HTTPS request expecting a JSON (or empty) response body."""
    safe_url = ms_store_payload.validate_https_url(url, field_name="url")
    req_headers = {"User-Agent": "StepCOVNet-Store-Publisher/1.0"}
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if json_body is not None:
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
        body = ms_store_payload.scrub_secret(
            exc.read().decode("utf-8", errors="replace")[:500], secret_to_scrub
        )
        raise RuntimeError(
            f"Microsoft Store API {method} {safe_url} failed with HTTP {exc.code}: {body}"
        ) from None
    except urllib.error.URLError as exc:
        reason = ms_store_payload.scrub_secret(str(exc.reason), secret_to_scrub)
        raise RuntimeError(
            f"Microsoft Store API {method} {safe_url} network error: {reason}"
        ) from None

    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError(
            f"Expected JSON object from {method} {safe_url}, got {type(parsed).__name__}"
        )
    return parsed


def acquire_entra_token(
    *,
    tenant_id: str,
    client_id: str,
    client_secret: str,
    token_host: str = DEFAULT_TOKEN_HOST,
    resource: str = DEFAULT_API_BASE,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> str:
    """Request an OAuth 2.0 client-credentials bearer token for Dev Center API."""
    clean_tenant = validate_tenant_id(tenant_id)
    clean_client = str(client_id).strip()
    clean_secret = str(client_secret).strip()
    if not clean_client or not clean_secret:
        raise ValueError("client_id and client_secret must be non-empty.")

    token_url = f"{token_host.rstrip('/')}/{clean_tenant}/oauth2/token"
    payload = _http_json(
        token_url,
        method="POST",
        form_body={
            "grant_type": "client_credentials",
            "client_id": clean_client,
            "client_secret": clean_secret,
            "resource": resource,
        },
        timeout_sec=timeout_sec,
        secret_to_scrub=clean_secret,
    )
    token = str(payload.get("access_token", "")).strip()
    if not token:
        raise RuntimeError("Entra token response did not include an access_token.")
    return token


def upload_msix_bundle_zip(
    file_upload_url: str,
    msix_path: pathlib.Path,
    *,
    timeout_sec: float = DEFAULT_UPLOAD_TIMEOUT_SEC,
) -> int:
    """Pack ``msix_path`` in a temp ZIP and PUT to Partner Center's Blob SAS URL."""
    safe_url = ms_store_payload.normalize_blob_sas_url(file_upload_url)
    src = msix_path.resolve()
    windows_msix.validate_msix_archive(src)

    with tempfile.TemporaryDirectory(prefix="stepcovnet_store_upload_") as tmp:
        zip_path = pathlib.Path(tmp) / "submission_packages.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(src, arcname=src.name)
        zip_bytes = zip_path.read_bytes()

    req = urllib.request.Request(
        safe_url,
        data=zip_bytes,
        method="PUT",
        headers={
            "x-ms-blob-type": "BlockBlob",
            "Content-Type": "application/zip",
            "Content-Length": str(len(zip_bytes)),
            "User-Agent": "StepCOVNet-Store-Publisher/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status = getattr(resp, "status", 201)
            if status not in (200, 201):
                raise RuntimeError(
                    f"Blob upload returned unexpected HTTP status {status}."
                )
    except urllib.error.HTTPError as exc:
        err_body = ms_store_payload.scrub_url_query(
            exc.read().decode("utf-8", errors="replace")[:400],
            file_upload_url,
            safe_url,
        )
        raise RuntimeError(
            f"Azure Blob Storage MSIX upload failed with HTTP {exc.code}: {err_body}"
        ) from None
    except urllib.error.URLError as exc:
        reason = ms_store_payload.scrub_url_query(
            str(exc.reason), file_upload_url, safe_url
        )
        raise RuntimeError(
            f"Azure Blob Storage MSIX upload network error: {reason}"
        ) from None
    return len(zip_bytes)


def poll_submission_status(
    *,
    product_id: str,
    submission_id: str,
    access_token: str,
    api_base: str = DEFAULT_API_BASE,
    timeout_sec: float = DEFAULT_POLL_TIMEOUT_SEC,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
) -> str:
    """Poll submission status until asynchronous commit completes or fails."""
    status_url = (
        f"{api_base.rstrip('/')}/v1.0/my/applications/{product_id}"
        f"/submissions/{submission_id}/status"
    )
    auth_headers = {"Authorization": f"Bearer {access_token}"}
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    last_status = "CommitStarted"

    while True:
        payload = _http_json(
            status_url, headers=auth_headers, secret_to_scrub=access_token
        )
        raw_status = payload.get("status")
        status = (
            str(raw_status).strip() if raw_status is not None else ""
        ) or "Unknown"
        last_status = status
        if status in _SUCCESS_SUBMISSION_STATUSES:
            return status
        if status in _FAILED_SUBMISSION_STATUSES:
            raise RuntimeError(
                f"Microsoft Store submission {submission_id} failed with status "
                f"{status}{ms_store_payload.status_error_suffix(payload)}"
            )
        if status not in _IN_PROGRESS_COMMIT_STATUSES:
            raise RuntimeError(
                f"Microsoft Store submission {submission_id} returned unexpected status "
                f"{status!r}{ms_store_payload.status_error_suffix(payload)}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for submission {submission_id} commit "
                f"(last status: {last_status})."
            )
        time.sleep(max(0.0, float(poll_interval_sec)))


def _submit_to_store(
    *,
    msix_path: pathlib.Path | None,
    product_id: str,
    tenant_id: str,
    client_id: str,
    client_secret: str,
    release_notes: str,
    listing: StoreListingCopy | None,
    replace_pending: bool,
    wait_for_commit: bool,
    api_base: str,
    token_host: str,
    poll_timeout_sec: float,
    poll_interval_sec: float,
) -> StorePublishResult:
    """Shared submission flow for MSIX updates and metadata-only listing updates."""
    clean_product = validate_product_id(product_id)
    src: pathlib.Path | None = None
    if msix_path is not None:
        src = msix_path.resolve()
        windows_msix.validate_msix_archive(src)

    token = acquire_entra_token(
        tenant_id=tenant_id,
        client_id=client_id,
        client_secret=client_secret,
        token_host=token_host,
        resource=api_base.rstrip("/"),
    )
    auth_headers = {"Authorization": f"Bearer {token}"}

    def _api(
        url: str, *, method: str = "GET", json_body: Any | None = None
    ) -> dict[str, Any]:
        return _http_json(
            url,
            method=method,
            headers=auth_headers,
            json_body=json_body,
            secret_to_scrub=token,
        )

    app_url = f"{api_base.rstrip('/')}/v1.0/my/applications/{clean_product}"
    app_info = _api(app_url)
    if not app_info.get("lastPublishedApplicationSubmission"):
        raise RuntimeError(
            f"Microsoft Store product {clean_product} has no published submission yet; "
            "complete and publish the initial submission in Partner Center first."
        )

    replaced_pending_id: str | None = None
    pending = app_info.get("pendingApplicationSubmission")
    if isinstance(pending, dict) and pending.get("id"):
        pending_id = str(pending["id"]).strip()
        pending_url = f"{app_url}/submissions/{pending_id}"
        pending_status = str(_api(pending_url).get("status", "")).strip()
        if pending_status in _EDITABLE_DRAFT_STATUSES and replace_pending:
            _api(pending_url, method="DELETE")
            replaced_pending_id = pending_id
        else:
            raise RuntimeError(
                f"Cannot create new Microsoft Store submission while existing "
                f"submission {pending_id} is in status {pending_status!r}."
            )

    submissions_url = f"{app_url}/submissions"
    created = _api(submissions_url, method="POST")
    submission_id = str(created.get("id", "")).strip()
    upload_url = str(created.get("fileUploadUrl", "")).strip()
    if not submission_id or (src is not None and not upload_url):
        raise RuntimeError(
            "Partner Center submission creation response missing 'id' or 'fileUploadUrl'."
        )

    updated_payload = prepare_submission_payload(
        created,
        msix_filename=src.name if src is not None else None,
        release_notes=release_notes,
        listing=listing,
    )
    sub_url = f"{submissions_url}/{submission_id}"
    _api(sub_url, method="PUT", json_body=updated_payload)
    if src is not None:
        upload_msix_bundle_zip(upload_url, src)
    commit_resp = _api(f"{sub_url}/commit", method="POST")
    raw_commit_status = commit_resp.get("status")
    if raw_commit_status is None:
        commit_status = "CommitStarted" if "status" not in commit_resp else "Unknown"
    else:
        commit_status = str(raw_commit_status).strip() or "CommitStarted"
    if commit_status in _FAILED_SUBMISSION_STATUSES:
        raise RuntimeError(
            f"Microsoft Store submission {submission_id} commit failed with status "
            f"{commit_status}{ms_store_payload.status_error_suffix(commit_resp)}"
        )
    if commit_status not in (
        _IN_PROGRESS_COMMIT_STATUSES | _SUCCESS_SUBMISSION_STATUSES
    ):
        raise RuntimeError(
            f"Microsoft Store submission {submission_id} commit returned unexpected "
            f"status {commit_status!r}{ms_store_payload.status_error_suffix(commit_resp)}"
        )

    if wait_for_commit:
        commit_status = poll_submission_status(
            product_id=clean_product,
            submission_id=submission_id,
            access_token=token,
            api_base=api_base,
            timeout_sec=poll_timeout_sec,
            poll_interval_sec=poll_interval_sec,
        )

    return StorePublishResult(
        product_id=clean_product,
        submission_id=submission_id,
        msix_filename=src.name if src is not None else "(metadata-only)",
        status=commit_status,
        replaced_pending_id=replaced_pending_id,
    )


def publish_msix_to_store(
    *,
    msix_path: pathlib.Path,
    product_id: str = DEFAULT_PRODUCT_ID,
    tenant_id: str,
    client_id: str,
    client_secret: str,
    release_notes: str = "",
    listing: StoreListingCopy | None = None,
    replace_pending: bool = True,
    wait_for_commit: bool = True,
    api_base: str = DEFAULT_API_BASE,
    token_host: str = DEFAULT_TOKEN_HOST,
    poll_timeout_sec: float = DEFAULT_POLL_TIMEOUT_SEC,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
) -> StorePublishResult:
    """Submit a validated ``.msix`` update (and optional Store copy) to Partner Center."""
    return _submit_to_store(
        msix_path=msix_path,
        product_id=product_id,
        tenant_id=tenant_id,
        client_id=client_id,
        client_secret=client_secret,
        release_notes=release_notes,
        listing=listing,
        replace_pending=replace_pending,
        wait_for_commit=wait_for_commit,
        api_base=api_base,
        token_host=token_host,
        poll_timeout_sec=poll_timeout_sec,
        poll_interval_sec=poll_interval_sec,
    )


def publish_listing_update_to_store(
    *,
    listing: StoreListingCopy,
    product_id: str = DEFAULT_PRODUCT_ID,
    tenant_id: str,
    client_id: str,
    client_secret: str,
    release_notes: str = "",
    replace_pending: bool = True,
    wait_for_commit: bool = True,
    api_base: str = DEFAULT_API_BASE,
    token_host: str = DEFAULT_TOKEN_HOST,
    poll_timeout_sec: float = DEFAULT_POLL_TIMEOUT_SEC,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
) -> StorePublishResult:
    """Submit a metadata-only Store listing update without re-uploading a package."""
    return _submit_to_store(
        msix_path=None,
        product_id=product_id,
        tenant_id=tenant_id,
        client_id=client_id,
        client_secret=client_secret,
        release_notes=release_notes,
        listing=listing,
        replace_pending=replace_pending,
        wait_for_commit=wait_for_commit,
        api_base=api_base,
        token_host=token_host,
        poll_timeout_sec=poll_timeout_sec,
        poll_interval_sec=poll_interval_sec,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``tools.release.ms_store_publish``."""
    p = argparse.ArgumentParser(
        description="Submit a validated Windows MSIX package or listing update to Microsoft Partner Center."
    )
    p.add_argument("--msix", default=None, help="Path to the validated .msix package.")
    p.add_argument(
        "--product-id",
        default=DEFAULT_PRODUCT_ID,
        help=f"12-character Microsoft Store Product ID (default: {DEFAULT_PRODUCT_ID}).",
    )
    p.add_argument(
        "--listing-file",
        default=None,
        help=f"Curated Store listing JSON (e.g. {DEFAULT_STORE_LISTING_REL_PATH}).",
    )
    p.add_argument(
        "--version",
        default=None,
        help="Release version key in --listing-file (auto-detected from --msix if omitted).",
    )
    p.add_argument(
        "--release-notes-file",
        default=None,
        help="Optional UTF-8 fallback file for 'What's new in this version'.",
    )
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help="Submit a metadata-only Store listing update without uploading a new .msix.",
    )
    p.add_argument(
        "--validate-listing",
        action="store_true",
        help="Validate --listing-file offline and exit.",
    )
    p.add_argument(
        "--no-replace-pending",
        action="store_true",
        help="Fail instead of deleting an uncommitted draft submission.",
    )
    p.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately after POST /commit without polling status.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs without calling Partner Center.",
    )
    return p


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """CLI entrypoint for automated Microsoft Store MSIX and listing submission."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    clean_product = validate_product_id(str(args.product_id))

    if args.validate_listing:
        listing_path = pathlib.Path(args.listing_file or DEFAULT_STORE_LISTING_REL_PATH)
        ver = str(args.version or "").strip() or None
        validated = load_store_listing(
            listing_path, version=ver, require_version_notes=bool(ver)
        )
        print(
            f"[ms_store_publish] Listing OK: {listing_path.name} "
            f"(locale={validated.locale}, features={len(validated.features)}, "
            f"notes={len(validated.release_notes)} chars)"
        )
        return 0

    msix_path: pathlib.Path | None = None
    resolved_ver = str(args.version or "").strip()
    if args.metadata_only:
        if not args.listing_file:
            raise SystemExit("--metadata-only requires --listing-file.")
    else:
        if not args.msix:
            raise SystemExit(
                "Provide --msix <path> (or --metadata-only / --validate-listing)."
            )
        msix_path = pathlib.Path(args.msix)
        windows_msix.validate_msix_archive(msix_path)
        if not resolved_ver:
            resolved_ver = read_msix_version(msix_path)

    listing = (
        load_store_listing(
            pathlib.Path(args.listing_file),
            version=resolved_ver or None,
            require_version_notes=bool(args.metadata_only and resolved_ver),
        )
        if args.listing_file
        else None
    )
    fallback_notes = (
        pathlib.Path(args.release_notes_file).read_text(encoding="utf-8")
        if args.release_notes_file
        else ""
    )
    effective_notes = (
        listing.release_notes
        if (listing is not None and listing.release_notes)
        else fallback_notes
    )
    formatted_notes = format_store_release_notes(effective_notes)
    if formatted_notes:
        validate_store_public_copy(release_notes=formatted_notes)

    if args.dry_run:
        target_label = msix_path.name if msix_path is not None else "(metadata-only)"
        print(
            f"[ms_store_publish] Dry-run OK: {target_label} -> "
            f"Store product {clean_product} (notes={len(formatted_notes)} chars)"
        )
        return 0

    tenant_id = os.environ.get(TENANT_ID_ENV_VAR, "").strip()
    client_id = os.environ.get(CLIENT_ID_ENV_VAR, "").strip()
    client_secret = os.environ.get(CLIENT_SECRET_ENV_VAR, "").strip()
    if not (tenant_id and client_id and client_secret):
        raise SystemExit(
            f"Missing Microsoft Store credentials. Set {TENANT_ID_ENV_VAR}, "
            f"{CLIENT_ID_ENV_VAR}, and {CLIENT_SECRET_ENV_VAR} in environment."
        )

    res = _submit_to_store(
        msix_path=msix_path,
        product_id=clean_product,
        tenant_id=tenant_id,
        client_id=client_id,
        client_secret=client_secret,
        release_notes=formatted_notes,
        listing=listing,
        replace_pending=not bool(args.no_replace_pending),
        wait_for_commit=not bool(args.no_wait),
        api_base=DEFAULT_API_BASE,
        token_host=DEFAULT_TOKEN_HOST,
        poll_timeout_sec=DEFAULT_POLL_TIMEOUT_SEC,
        poll_interval_sec=DEFAULT_POLL_INTERVAL_SEC,
    )
    print(
        f"[ms_store_publish] Submitted {res.msix_filename} to Store product "
        f"{res.product_id} (submission={res.submission_id}, status={res.status})"
    )
    return 0


__all__ = [
    "CLIENT_ID_ENV_VAR",
    "CLIENT_SECRET_ENV_VAR",
    "DEFAULT_API_BASE",
    "DEFAULT_PRODUCT_ID",
    "DEFAULT_STORE_LISTING_REL_PATH",
    "DEFAULT_TOKEN_HOST",
    "MAX_RELEASE_NOTES_CHARS",
    "StoreListingCopy",
    "StorePublishResult",
    "TENANT_ID_ENV_VAR",
    "acquire_entra_token",
    "build_parser",
    "format_store_release_notes",
    "load_store_listing",
    "main",
    "poll_submission_status",
    "prepare_submission_payload",
    "publish_listing_update_to_store",
    "publish_msix_to_store",
    "read_msix_version",
    "upload_msix_bundle_zip",
    "validate_product_id",
    "validate_store_public_copy",
    "validate_tenant_id",
]


if __name__ == "__main__":
    raise SystemExit(main())
