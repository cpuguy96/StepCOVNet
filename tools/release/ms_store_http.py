"""Microsoft Partner Center HTTPS transport, OAuth, Blob upload, and submission."""

from __future__ import annotations

import collections.abc
import dataclasses
import json
import pathlib
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from typing import Any

from tools.release import ms_store_payload, windows_msix

DEFAULT_API_BASE: str = "https://manage.devcenter.microsoft.com"
DEFAULT_TOKEN_HOST: str = "https://login.microsoftonline.com"
DEFAULT_HTTP_TIMEOUT_SEC: float = 60.0
DEFAULT_UPLOAD_TIMEOUT_SEC: float = 300.0
DEFAULT_POLL_TIMEOUT_SEC: float = 600.0
DEFAULT_POLL_INTERVAL_SEC: float = 15.0

IN_PROGRESS_COMMIT_STATUSES: frozenset[str] = frozenset({"CommitStarted"})
SUCCESS_SUBMISSION_STATUSES: frozenset[str] = frozenset(
    (
        "PreProcessing",
        "Certification",
        "Release",
        "PendingPublication",
        "Publishing",
        "Published",
    )
)
FAILED_SUBMISSION_STATUSES: frozenset[str] = frozenset(
    (
        "CommitFailed",
        "PreProcessingFailed",
        "CertificationFailed",
        "ReleaseFailed",
        "PublishFailed",
        "Canceled",
    )
)
EDITABLE_DRAFT_STATUSES: frozenset[str] = frozenset({"PendingCommit"})

_UrlopenFn = collections.abc.Callable[..., Any]
_SleepFn = collections.abc.Callable[[float], None]


@dataclasses.dataclass(frozen=True)
class StorePublishResult:
    """Outcome summary returned by :func:`submit_to_store`.

    Attributes:
        product_id: Microsoft Store 12-character product ID.
        submission_id: Partner Center submission identifier.
        msix_filename: Uploaded ``.msix`` filename or ``"(metadata-only)"``.
        status: Resulting Partner Center submission status.
        replaced_pending_id: Prior uncommitted draft submission ID deleted, if any.
    """

    product_id: str
    submission_id: str
    msix_filename: str
    status: str
    replaced_pending_id: str | None = None


def http_json(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: Any | None = None,
    form_body: dict[str, str] | None = None,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
    secret_to_scrub: str = "",
    urlopen_fn: _UrlopenFn | None = None,
) -> dict[str, Any]:
    """Execute an HTTPS request expecting a JSON (or empty) response body.

    Args:
        url: Target HTTPS endpoint URL.
        method: HTTP verb (default ``"GET"``).
        headers: Optional additional request headers.
        json_body: Optional JSON-serializable payload.
        form_body: Optional URL-encoded form payload.
        timeout_sec: Per-request socket timeout in seconds.
        secret_to_scrub: Credential or token redacted from error diagnostics.
        urlopen_fn: Optional ``urllib.request.urlopen`` override.

    Returns:
        Parsed JSON object dictionary, or ``{}`` for empty responses.

    Raises:
        RuntimeError: On HTTP/network errors or non-object JSON responses.
    """
    opener = urlopen_fn if urlopen_fn is not None else urllib.request.urlopen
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
        with opener(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
    except urllib.error.HTTPError as exc:
        body = ms_store_payload.scrub_secret(
            exc.read().decode("utf-8", errors="replace")[:500], secret_to_scrub
        )
        raise RuntimeError(
            f"Microsoft Store API {method} {safe_url} failed with "
            f"HTTP {exc.code}: {body}"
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
            f"Expected JSON object from {method} {safe_url}, "
            f"got {type(parsed).__name__}"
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
    urlopen_fn: _UrlopenFn | None = None,
) -> str:
    """Request an OAuth 2.0 client-credentials bearer token for Dev Center API.

    Args:
        tenant_id: Microsoft Entra directory (tenant) UUID.
        client_id: Entra application client ID.
        client_secret: Entra application client secret.
        token_host: Entra OAuth token host base URL.
        resource: Dev Center API resource identifier.
        timeout_sec: Per-request socket timeout in seconds.
        urlopen_fn: Optional ``urllib.request.urlopen`` override.

    Returns:
        Bearer access token string.

    Raises:
        ValueError: If tenant/client credentials or token host URL are invalid.
        RuntimeError: If the token endpoint fails or omits ``access_token``.
    """
    clean_tenant = ms_store_payload.validate_tenant_id(tenant_id)
    clean_client = str(client_id).strip()
    clean_secret = str(client_secret).strip()
    if not clean_client or not clean_secret:
        raise ValueError("client_id and client_secret must be non-empty.")

    token_url = f"{token_host.rstrip('/')}/{clean_tenant}/oauth2/token"
    payload = http_json(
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
        urlopen_fn=urlopen_fn,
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
    urlopen_fn: _UrlopenFn | None = None,
) -> int:
    """Pack ``msix_path`` in a temp ZIP and PUT to Partner Center's Blob SAS URL.

    Args:
        file_upload_url: Azure Blob SAS upload URL from submission creation.
        msix_path: Validated ``.msix`` package path on local disk.
        timeout_sec: Socket timeout in seconds for the upload PUT.
        urlopen_fn: Optional ``urllib.request.urlopen`` override.

    Returns:
        Number of uploaded ZIP archive bytes.

    Raises:
        RuntimeError: If Azure Blob Storage returns an error or unexpected status.
    """
    opener = urlopen_fn if urlopen_fn is not None else urllib.request.urlopen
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
        with opener(req, timeout=timeout_sec) as resp:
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
    urlopen_fn: _UrlopenFn | None = None,
    sleep_fn: _SleepFn | None = None,
) -> str:
    """Poll submission status until asynchronous commit completes or fails.

    Args:
        product_id: Microsoft Store 12-character product ID.
        submission_id: Partner Center submission ID.
        access_token: Entra OAuth bearer token.
        api_base: Dev Center API base URL.
        timeout_sec: Maximum polling window in seconds.
        poll_interval_sec: Sleep interval between status polls in seconds.
        urlopen_fn: Optional ``urllib.request.urlopen`` override.
        sleep_fn: Optional ``time.sleep`` override.

    Returns:
        Terminal success submission status string (e.g. ``"PreProcessing"``).

    Raises:
        RuntimeError: On failed, unexpected, or HTTP-error status responses.
        TimeoutError: If commit remains in progress past ``timeout_sec``.
    """
    sleeper = sleep_fn if sleep_fn is not None else time.sleep
    status_url = (
        f"{api_base.rstrip('/')}/v1.0/my/applications/{product_id}"
        f"/submissions/{submission_id}/status"
    )
    auth_headers = {"Authorization": f"Bearer {access_token}"}
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    last_status = "CommitStarted"

    while True:
        payload = http_json(
            status_url,
            headers=auth_headers,
            secret_to_scrub=access_token,
            urlopen_fn=urlopen_fn,
        )
        raw_status = payload.get("status")
        status = (
            str(raw_status).strip() if raw_status is not None else ""
        ) or "Unknown"
        last_status = status
        if status in SUCCESS_SUBMISSION_STATUSES:
            return status
        if status in FAILED_SUBMISSION_STATUSES:
            raise RuntimeError(
                f"Microsoft Store submission {submission_id} failed with status "
                f"{status}{ms_store_payload.status_error_suffix(payload)}"
            )
        if status not in IN_PROGRESS_COMMIT_STATUSES:
            raise RuntimeError(
                f"Microsoft Store submission {submission_id} returned unexpected "
                f"status {status!r}{ms_store_payload.status_error_suffix(payload)}"
            )
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for submission {submission_id} commit "
                f"(last status: {last_status})."
            )
        sleeper(max(0.0, float(poll_interval_sec)))


def submit_to_store(
    *,
    msix_path: pathlib.Path | None,
    product_id: str,
    tenant_id: str,
    client_id: str,
    client_secret: str,
    release_notes: str,
    listing: ms_store_payload.StoreListingCopy | None,
    replace_pending: bool,
    wait_for_commit: bool,
    api_base: str,
    token_host: str,
    poll_timeout_sec: float,
    poll_interval_sec: float,
    urlopen_fn: _UrlopenFn | None = None,
    sleep_fn: _SleepFn | None = None,
) -> StorePublishResult:
    """Shared submission flow for MSIX updates and metadata-only listing updates.

    Args:
        msix_path: Optional validated ``.msix`` package path (``None`` for metadata).
        product_id: Microsoft Store 12-character product ID.
        tenant_id: Microsoft Entra directory UUID.
        client_id: Entra application client ID.
        client_secret: Entra application client secret.
        release_notes: Formatted release notes string.
        listing: Optional parsed :class:`ms_store_payload.StoreListingCopy`.
        replace_pending: Delete an uncommitted draft submission if present.
        wait_for_commit: Poll submission status until commit completes.
        api_base: Dev Center API base URL.
        token_host: Entra OAuth token host base URL.
        poll_timeout_sec: Maximum polling duration in seconds.
        poll_interval_sec: Polling sleep interval in seconds.
        urlopen_fn: Optional ``urllib.request.urlopen`` override.
        sleep_fn: Optional ``time.sleep`` override.

    Returns:
        :class:`StorePublishResult` describing the submitted release.

    Raises:
        RuntimeError: On Partner Center API, draft-state, or commit errors.
    """
    clean_product = ms_store_payload.validate_product_id(product_id)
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
        urlopen_fn=urlopen_fn,
    )
    auth_headers = {"Authorization": f"Bearer {token}"}

    def _api(
        url: str, *, method: str = "GET", json_body: Any | None = None
    ) -> dict[str, Any]:
        return http_json(
            url,
            method=method,
            headers=auth_headers,
            json_body=json_body,
            secret_to_scrub=token,
            urlopen_fn=urlopen_fn,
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
        if pending_status in EDITABLE_DRAFT_STATUSES and replace_pending:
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
            "Partner Center submission creation response missing "
            "'id' or 'fileUploadUrl'."
        )

    updated_payload = ms_store_payload.prepare_submission_payload(
        created,
        msix_filename=src.name if src is not None else None,
        release_notes=release_notes,
        listing=listing,
    )
    sub_url = f"{submissions_url}/{submission_id}"
    _api(sub_url, method="PUT", json_body=updated_payload)
    if src is not None:
        upload_msix_bundle_zip(upload_url, src, urlopen_fn=urlopen_fn)
    commit_resp = _api(f"{sub_url}/commit", method="POST")
    raw_commit_status = commit_resp.get("status")
    if raw_commit_status is None:
        commit_status = "CommitStarted" if "status" not in commit_resp else "Unknown"
    else:
        commit_status = str(raw_commit_status).strip() or "CommitStarted"
    if commit_status in FAILED_SUBMISSION_STATUSES:
        raise RuntimeError(
            f"Microsoft Store submission {submission_id} commit failed with status "
            f"{commit_status}{ms_store_payload.status_error_suffix(commit_resp)}"
        )
    if commit_status not in (IN_PROGRESS_COMMIT_STATUSES | SUCCESS_SUBMISSION_STATUSES):
        raise RuntimeError(
            f"Microsoft Store submission {submission_id} commit returned unexpected "
            f"status {commit_status!r}"
            f"{ms_store_payload.status_error_suffix(commit_resp)}"
        )

    if wait_for_commit:
        commit_status = poll_submission_status(
            product_id=clean_product,
            submission_id=submission_id,
            access_token=token,
            api_base=api_base,
            timeout_sec=poll_timeout_sec,
            poll_interval_sec=poll_interval_sec,
            urlopen_fn=urlopen_fn,
            sleep_fn=sleep_fn,
        )

    return StorePublishResult(
        product_id=clean_product,
        submission_id=submission_id,
        msix_filename=src.name if src is not None else "(metadata-only)",
        status=commit_status,
        replaced_pending_id=replaced_pending_id,
    )


__all__ = [
    "DEFAULT_API_BASE",
    "DEFAULT_HTTP_TIMEOUT_SEC",
    "DEFAULT_POLL_INTERVAL_SEC",
    "DEFAULT_POLL_TIMEOUT_SEC",
    "DEFAULT_TOKEN_HOST",
    "DEFAULT_UPLOAD_TIMEOUT_SEC",
    "EDITABLE_DRAFT_STATUSES",
    "FAILED_SUBMISSION_STATUSES",
    "IN_PROGRESS_COMMIT_STATUSES",
    "SUCCESS_SUBMISSION_STATUSES",
    "StorePublishResult",
    "acquire_entra_token",
    "http_json",
    "poll_submission_status",
    "submit_to_store",
    "upload_msix_bundle_zip",
]
