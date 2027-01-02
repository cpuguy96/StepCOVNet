"""Publish Windows MSIX updates to the Microsoft Store via Submission API v1.0.

Stdlib-only publisher: acquires an Entra ID OAuth 2.0 token, verifies the app
has a published baseline submission, replaces any uncommitted draft, clones the
latest published submission, swaps in the new ``.msix``, formats release notes,
uploads the ZIP bundle to Azure Blob Storage, commits, and polls status.
"""

from __future__ import annotations

import argparse
import collections.abc
import os
import pathlib
import time
import urllib.request

from tools.release import ms_store_http, windows_msix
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

StorePublishResult = ms_store_http.StorePublishResult

DEFAULT_PRODUCT_ID: str = "9PM43QZT7GFH"
DEFAULT_API_BASE = ms_store_http.DEFAULT_API_BASE
DEFAULT_TOKEN_HOST = ms_store_http.DEFAULT_TOKEN_HOST
DEFAULT_HTTP_TIMEOUT_SEC = ms_store_http.DEFAULT_HTTP_TIMEOUT_SEC
DEFAULT_UPLOAD_TIMEOUT_SEC = ms_store_http.DEFAULT_UPLOAD_TIMEOUT_SEC
DEFAULT_POLL_TIMEOUT_SEC = ms_store_http.DEFAULT_POLL_TIMEOUT_SEC
DEFAULT_POLL_INTERVAL_SEC = ms_store_http.DEFAULT_POLL_INTERVAL_SEC

TENANT_ID_ENV_VAR: str = "MS_STORE_TENANT_ID"
CLIENT_ID_ENV_VAR: str = "MS_STORE_CLIENT_ID"
CLIENT_SECRET_ENV_VAR: str = "MS_STORE_CLIENT_SECRET"


def acquire_entra_token(
    *,
    tenant_id: str,
    client_id: str,
    client_secret: str,
    token_host: str = DEFAULT_TOKEN_HOST,
    resource: str = DEFAULT_API_BASE,
    timeout_sec: float = DEFAULT_HTTP_TIMEOUT_SEC,
) -> str:
    """Request an OAuth 2.0 client-credentials bearer token for Dev Center API.

    Args:
        tenant_id: Microsoft Entra directory (tenant) UUID.
        client_id: Entra application client ID.
        client_secret: Entra application client secret.
        token_host: Entra OAuth token host base URL.
        resource: Dev Center API resource identifier.
        timeout_sec: Per-request socket timeout in seconds.

    Returns:
        Bearer access token string.
    """
    return ms_store_http.acquire_entra_token(
        tenant_id=tenant_id,
        client_id=client_id,
        client_secret=client_secret,
        token_host=token_host,
        resource=resource,
        timeout_sec=timeout_sec,
        urlopen_fn=urllib.request.urlopen,
    )


def upload_msix_bundle_zip(
    file_upload_url: str,
    msix_path: pathlib.Path,
    *,
    timeout_sec: float = DEFAULT_UPLOAD_TIMEOUT_SEC,
) -> int:
    """Pack ``msix_path`` in a temp ZIP and PUT to Partner Center's Blob SAS URL.

    Args:
        file_upload_url: Azure Blob SAS upload URL from submission creation.
        msix_path: Validated ``.msix`` package path on local disk.
        timeout_sec: Socket timeout in seconds for the upload PUT.

    Returns:
        Number of uploaded ZIP archive bytes.
    """
    return ms_store_http.upload_msix_bundle_zip(
        file_upload_url,
        msix_path,
        timeout_sec=timeout_sec,
        urlopen_fn=urllib.request.urlopen,
    )


def poll_submission_status(
    *,
    product_id: str,
    submission_id: str,
    access_token: str,
    api_base: str = DEFAULT_API_BASE,
    timeout_sec: float = DEFAULT_POLL_TIMEOUT_SEC,
    poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
) -> str:
    """Poll submission status until asynchronous commit completes or fails.

    Args:
        product_id: Microsoft Store 12-character product ID.
        submission_id: Partner Center submission ID.
        access_token: Entra OAuth bearer token.
        api_base: Dev Center API base URL.
        timeout_sec: Maximum polling window in seconds.
        poll_interval_sec: Sleep interval between status polls in seconds.

    Returns:
        Terminal success submission status string (e.g. ``"PreProcessing"``).
    """
    return ms_store_http.poll_submission_status(
        product_id=product_id,
        submission_id=submission_id,
        access_token=access_token,
        api_base=api_base,
        timeout_sec=timeout_sec,
        poll_interval_sec=poll_interval_sec,
        urlopen_fn=urllib.request.urlopen,
        sleep_fn=time.sleep,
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
    """Submit a validated ``.msix`` update (and optional Store copy) to Partner Center.

    Args:
        msix_path: Validated ``.msix`` package path.
        product_id: Microsoft Store 12-character product ID.
        tenant_id: Microsoft Entra directory UUID.
        client_id: Entra application client ID.
        client_secret: Entra application client secret.
        release_notes: Optional release notes fallback string.
        listing: Optional parsed :class:`StoreListingCopy`.
        replace_pending: Delete an uncommitted draft submission if present.
        wait_for_commit: Poll submission status until commit completes.
        api_base: Dev Center API base URL.
        token_host: Entra OAuth token host base URL.
        poll_timeout_sec: Maximum polling duration in seconds.
        poll_interval_sec: Polling sleep interval in seconds.

    Returns:
        :class:`StorePublishResult` describing the submitted release.
    """
    return ms_store_http.submit_to_store(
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
        urlopen_fn=urllib.request.urlopen,
        sleep_fn=time.sleep,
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
    """Submit a metadata-only Store listing update without re-uploading a package.

    Args:
        listing: Parsed :class:`StoreListingCopy` to apply.
        product_id: Microsoft Store 12-character product ID.
        tenant_id: Microsoft Entra directory UUID.
        client_id: Entra application client ID.
        client_secret: Entra application client secret.
        release_notes: Optional release notes fallback string.
        replace_pending: Delete an uncommitted draft submission if present.
        wait_for_commit: Poll submission status until commit completes.
        api_base: Dev Center API base URL.
        token_host: Entra OAuth token host base URL.
        poll_timeout_sec: Maximum polling duration in seconds.
        poll_interval_sec: Polling sleep interval in seconds.

    Returns:
        :class:`StorePublishResult` describing the submitted listing update.
    """
    return ms_store_http.submit_to_store(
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
        urlopen_fn=urllib.request.urlopen,
        sleep_fn=time.sleep,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``tools.release.ms_store_publish``.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    p = argparse.ArgumentParser(
        description=(
            "Submit a validated Windows MSIX package or listing update to "
            "Microsoft Partner Center."
        )
    )
    p.add_argument("--msix", default=None, help="Path to the validated .msix package.")
    p.add_argument(
        "--product-id",
        default=DEFAULT_PRODUCT_ID,
        help=(
            f"12-character Microsoft Store Product ID (default: {DEFAULT_PRODUCT_ID})."
        ),
    )
    p.add_argument(
        "--listing-file",
        default=None,
        help=f"Curated Store listing JSON (e.g. {DEFAULT_STORE_LISTING_REL_PATH}).",
    )
    p.add_argument(
        "--version",
        default=None,
        help=(
            "Release version key in --listing-file (auto-detected from --msix "
            "if omitted)."
        ),
    )
    p.add_argument(
        "--release-notes-file",
        default=None,
        help="Optional UTF-8 fallback file for 'What's new in this version'.",
    )
    metadata_help = (
        "Submit a metadata-only Store listing update without uploading a new .msix."
    )
    p.add_argument(
        "--metadata-only",
        action="store_true",
        help=metadata_help,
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
    """CLI entrypoint for automated Microsoft Store MSIX and listing submission.

    Args:
        argv: Optional CLI argument sequence (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (``0`` on success).

    Raises:
        SystemExit: On missing required CLI options or credentials.
    """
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

    res = ms_store_http.submit_to_store(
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
        urlopen_fn=urllib.request.urlopen,
        sleep_fn=time.sleep,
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
    "DEFAULT_HTTP_TIMEOUT_SEC",
    "DEFAULT_POLL_INTERVAL_SEC",
    "DEFAULT_POLL_TIMEOUT_SEC",
    "DEFAULT_PRODUCT_ID",
    "DEFAULT_STORE_LISTING_REL_PATH",
    "DEFAULT_TOKEN_HOST",
    "DEFAULT_UPLOAD_TIMEOUT_SEC",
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
