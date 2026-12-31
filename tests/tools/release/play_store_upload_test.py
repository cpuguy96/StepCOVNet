from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from unittest import mock

import pytest
import yaml

from tools.release import play_store_upload


def _generate_test_rsa_keypair(tmp_path: pathlib.Path) -> tuple[str, pathlib.Path]:
    """Generate a real ephemeral 2048-bit RSA keypair using openssl."""
    openssl = shutil.which("openssl")
    assert openssl is not None, "openssl is required for RS256 JWT tests"
    priv_path = tmp_path / "priv.pem"
    pub_path = tmp_path / "pub.pem"
    subprocess.run(
        [
            openssl,
            "genpkey",
            "-algorithm",
            "RSA",
            "-pkeyopt",
            "rsa_keygen_bits:2048",
            "-out",
            str(priv_path),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [openssl, "pkey", "-in", str(priv_path), "-pubout", "-out", str(pub_path)],
        check=True,
        capture_output=True,
    )
    return priv_path.read_text(encoding="utf-8"), pub_path


def _make_valid_aab(
    tmp_path: pathlib.Path, name: str = "app-release.aab"
) -> pathlib.Path:
    aab = tmp_path / name
    with zipfile.ZipFile(aab, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("base/manifest/AndroidManifest.xml", b"dummy-manifest-bytes")
        zf.writestr("base/dex/classes.dex", b"dummy-dex-bytes")
    return aab


def _make_sa_json(
    private_key_pem: str,
    *,
    email: str = "play-uploader@stepcovnet.iam.gserviceaccount.com",
    token_uri: str = "https://oauth2.googleapis.com/token",
    kid: str | None = "key-id-123",
) -> str:
    payload: dict[str, object] = {
        "type": "service_account",
        "client_email": email,
        "private_key": private_key_pem,
        "token_uri": token_uri,
    }
    if kid is not None:
        payload["private_key_id"] = kid
    return json.dumps(payload)


class _FakeHttpResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + pad)


@pytest.mark.parametrize(
    ("pkg", "valid"),
    [
        ("net.stepcov.app", True),
        ("com.example.my_app2", True),
        ("invalid", False),
        ("123.bad.pkg", False),
        ("net.stepcov/../../evil", False),
    ],
)
def test_validate_package_name(pkg: str, valid: bool) -> None:
    if valid:
        assert play_store_upload.validate_package_name(pkg) == pkg
    else:
        with pytest.raises(ValueError, match="Invalid Android package_name"):
            play_store_upload.validate_package_name(pkg)


@pytest.mark.parametrize(
    ("track", "expected"),
    [
        ("internal", "internal"),
        ("ALPHA", "alpha"),
        ("beta", "beta"),
        ("production", "production"),
    ],
)
def test_validate_track_valid(track: str, expected: str) -> None:
    assert play_store_upload.validate_track(track) == expected


def test_validate_track_and_status_and_language_errors() -> None:
    with pytest.raises(ValueError, match="Unsupported Play track"):
        play_store_upload.validate_track("nightly")
    with pytest.raises(ValueError, match="Unsupported Play release status"):
        play_store_upload.validate_status("published")
    with pytest.raises(ValueError, match="Invalid Play release-notes language"):
        play_store_upload.validate_language("en_US/bad")
    assert play_store_upload.validate_status("completed") == "completed"
    assert play_store_upload.validate_language("en-US") == "en-US"


def test_validate_aab_file_errors_and_hash(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        play_store_upload.validate_aab_file(tmp_path / "missing.aab")

    empty = tmp_path / "empty.aab"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        play_store_upload.validate_aab_file(empty)

    bad_zip = tmp_path / "bad.aab"
    bad_zip.write_bytes(b"not-a-zip")
    with pytest.raises(ValueError, match="not a valid ZIP"):
        play_store_upload.validate_aab_file(bad_zip)

    no_manifest = tmp_path / "no-manifest.aab"
    with zipfile.ZipFile(no_manifest, "w") as zf:
        zf.writestr("README.txt", b"hello")
    with pytest.raises(ValueError, match="AndroidManifest.xml"):
        play_store_upload.validate_aab_file(no_manifest)

    good = _make_valid_aab(tmp_path)
    expected = hashlib.sha256(good.read_bytes()).hexdigest()
    assert play_store_upload.validate_aab_file(good) == expected


def test_parse_service_account_json_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        play_store_upload.parse_service_account_json("   ")
    with pytest.raises(ValueError, match="valid JSON"):
        play_store_upload.parse_service_account_json("{broken")
    with pytest.raises(ValueError, match="object"):
        play_store_upload.parse_service_account_json("[]")
    with pytest.raises(ValueError, match="client_email"):
        play_store_upload.parse_service_account_json(json.dumps({"private_key": "x"}))
    with pytest.raises(ValueError, match="private_key"):
        play_store_upload.parse_service_account_json(
            json.dumps({"client_email": "bot@example.com", "private_key": "secret-val"})
        )
    with pytest.raises(ValueError, match="token_uri host"):
        play_store_upload.parse_service_account_json(
            json.dumps(
                {
                    "client_email": "bot@example.com",
                    "private_key": "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
                    "token_uri": "https://evil.example.com/token",
                }
            )
        )
    with pytest.raises(ValueError, match="https"):
        play_store_upload.parse_service_account_json(
            json.dumps(
                {
                    "client_email": "bot@example.com",
                    "private_key": "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
                    "token_uri": "http://oauth2.googleapis.com/token",
                }
            )
        )
    for bad_uri in (
        "https://user@oauth2.googleapis.com/token",
        "https://user:pass@oauth2.googleapis.com/token",
        "https://oauth2.googleapis.com:8443/token",
        "https://oauth2.googleapis.com/token\\evil",
    ):
        with pytest.raises(ValueError, match="Invalid Google OAuth token_uri format"):
            play_store_upload.parse_service_account_json(
                json.dumps(
                    {
                        "client_email": "bot@example.com",
                        "private_key": "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----",
                        "token_uri": bad_uri,
                    }
                )
            )


def test_format_release_notes_defaults_and_truncation() -> None:
    assert (
        play_store_upload.format_release_notes("", version_name="v1.0.5")
        == "StepCOVNet 1.0.5 update with UI polish and bug fixes."
    )
    assert (
        play_store_upload.format_release_notes("")
        == "StepCOVNet update with UI polish and bug fixes."
    )
    long_text = "Smooth charts! " * 60
    truncated = play_store_upload.format_release_notes(long_text)
    assert len(truncated) <= play_store_upload.MAX_RELEASE_NOTES_CHARS
    assert truncated.endswith("...")
    with pytest.raises(ValueError, match="max_chars"):
        play_store_upload.format_release_notes("ok", max_chars=10)


def test_build_signed_jwt_real_rs256_verification(tmp_path: pathlib.Path) -> None:
    priv_pem, pub_path = _generate_test_rsa_keypair(tmp_path)
    creds = play_store_upload.parse_service_account_json(_make_sa_json(priv_pem))
    jwt_token = play_store_upload.build_signed_jwt(
        creds, now_epoch=1_700_000_000, lifetime_sec=1800
    )
    parts = jwt_token.split(".")
    assert len(parts) == 3

    header = json.loads(_b64url_decode(parts[0]))
    claims = json.loads(_b64url_decode(parts[1]))
    sig_bytes = _b64url_decode(parts[2])

    assert header == {"alg": "RS256", "kid": "key-id-123", "typ": "JWT"}
    assert claims == {
        "aud": "https://oauth2.googleapis.com/token",
        "exp": 1_700_001_800,
        "iat": 1_700_000_000,
        "iss": "play-uploader@stepcovnet.iam.gserviceaccount.com",
        "scope": play_store_upload.ANDROID_PUBLISHER_SCOPE,
    }

    sig_file = tmp_path / "jwt.sig"
    sig_file.write_bytes(sig_bytes)
    verify = subprocess.run(
        [
            "openssl",
            "dgst",
            "-sha256",
            "-verify",
            str(pub_path),
            "-signature",
            str(sig_file),
        ],
        input=f"{parts[0]}.{parts[1]}".encode("ascii"),
        capture_output=True,
        check=False,
    )
    assert verify.returncode == 0, verify.stderr.decode("utf-8", errors="replace")

    with pytest.raises(ValueError, match="lifetime_sec"):
        play_store_upload.build_signed_jwt(creds, lifetime_sec=10)


def test_upload_aab_to_play_store_happy_path(tmp_path: pathlib.Path) -> None:
    priv_pem, _ = _generate_test_rsa_keypair(tmp_path)
    aab = _make_valid_aab(tmp_path)
    aab_bytes = aab.read_bytes()
    expected_sha = hashlib.sha256(aab_bytes).hexdigest()
    sa_json = _make_sa_json(priv_pem)
    seen: list[tuple[str, str, dict[str, str], bytes | None]] = []

    def fake_urlopen(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _FakeHttpResponse:
        assert timeout > 0
        method = req.get_method()
        url = req.full_url
        hdrs = {k.lower(): v for k, v in req.header_items()}
        body = req.data if isinstance(req.data, bytes) else None
        seen.append((method, url, hdrs, body))
        if url == "https://oauth2.googleapis.com/token":
            assert method == "POST"
            form = urllib.parse.parse_qs((body or b"").decode("utf-8"))
            assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"]
            assert len(form["assertion"][0].split(".")) == 3
            return _FakeHttpResponse(
                json.dumps({"access_token": "tok-live-123"}).encode()
            )
        if url.endswith("/applications/net.stepcov.app/edits") and method == "POST":
            assert hdrs["authorization"] == "Bearer tok-live-123"
            return _FakeHttpResponse(json.dumps({"id": "edit-42"}).encode())
        if "/upload/androidpublisher/v3/" in url and url.endswith(
            "/edits/edit-42/bundles?uploadType=media"
        ):
            assert method == "POST"
            assert hdrs["content-type"] == "application/octet-stream"
            assert body == aab_bytes
            return _FakeHttpResponse(
                json.dumps({"versionCode": 10005, "sha256": expected_sha}).encode()
            )
        if url.endswith("/edits/edit-42/tracks/internal") and method == "PUT":
            payload = json.loads((body or b"").decode("utf-8"))
            assert payload == {
                "track": "internal",
                "releases": [
                    {
                        "name": "1.0.5",
                        "versionCodes": ["10005"],
                        "status": "completed",
                        "releaseNotes": [
                            {"language": "en-US", "text": "Cleaner results screen."}
                        ],
                    }
                ],
            }
            return _FakeHttpResponse(json.dumps(payload).encode())
        if (
            url.endswith("/edits/edit-42:commit?changesNotSentForReview=true")
            and method == "POST"
        ):
            return _FakeHttpResponse(json.dumps({"id": "edit-42"}).encode())
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    with mock.patch.object(
        urllib.request, "urlopen", side_effect=fake_urlopen, autospec=True
    ):
        res = play_store_upload.upload_aab_to_play_store(
            aab_path=aab,
            service_account_json=sa_json,
            package_name="net.stepcov.app",
            track="internal",
            status="completed",
            version_name="1.0.5",
            release_notes="Cleaner results screen.",
            changes_not_sent_for_review=True,
        )

    assert len(seen) == 5
    assert res == play_store_upload.PlayUploadResult(
        package_name="net.stepcov.app",
        track="internal",
        status="completed",
        edit_id="edit-42",
        version_code=10005,
        sha256=expected_sha,
        release_name="1.0.5",
        committed=True,
    )


def test_upload_aab_default_commit_sha_mismatch_and_edge_errors(
    tmp_path: pathlib.Path,
) -> None:
    priv_pem, _ = _generate_test_rsa_keypair(tmp_path)
    aab = _make_valid_aab(tmp_path)
    sa_json = _make_sa_json(priv_pem)
    expected_sha = hashlib.sha256(aab.read_bytes()).hexdigest()

    commit_urls: list[str] = []

    def fake_default(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _FakeHttpResponse:
        del timeout
        url, method = req.full_url, req.get_method()
        if url.endswith("/token"):
            return _FakeHttpResponse(json.dumps({"access_token": "tok"}).encode())
        if url.endswith("/edits") and method == "POST":
            return _FakeHttpResponse(json.dumps({"id": "e1"}).encode())
        if "/bundles?uploadType=media" in url:
            return _FakeHttpResponse(json.dumps({"versionCode": 10006}).encode())
        if "/tracks/internal" in url and method == "PUT":
            return _FakeHttpResponse(b"{}")
        if ":commit" in url:
            commit_urls.append(url)
            return _FakeHttpResponse(b"{}")
        raise AssertionError(url)

    with mock.patch.object(
        urllib.request, "urlopen", side_effect=fake_default, autospec=True
    ):
        res = play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )
    assert res.sha256 == expected_sha
    assert commit_urls == [
        "https://androidpublisher.googleapis.com/androidpublisher/v3/applications/net.stepcov.app/edits/e1:commit"
    ]

    deleted: list[str] = []

    def fake_mismatch(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _FakeHttpResponse:
        del timeout
        url, method = req.full_url, req.get_method()
        if url.endswith("/token"):
            return _FakeHttpResponse(json.dumps({"access_token": "tok"}).encode())
        if url.endswith("/edits") and method == "POST":
            return _FakeHttpResponse(json.dumps({"id": "e2"}).encode())
        if "/bundles?uploadType=media" in url:
            return _FakeHttpResponse(
                json.dumps({"versionCode": 10006, "sha256": "0" * 64}).encode()
            )
        if url.endswith("/edits/e2") and method == "DELETE":
            deleted.append(url)
            raise urllib.error.URLError("cleanup transient error")
        raise AssertionError(url)

    with (
        mock.patch.object(
            urllib.request, "urlopen", side_effect=fake_mismatch, autospec=True
        ),
        pytest.raises(RuntimeError, match="SHA-256 mismatch"),
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )
    assert len(deleted) == 1

    def fake_bool_vc(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _FakeHttpResponse:
        del timeout
        url, method = req.full_url, req.get_method()
        if url.endswith("/token"):
            return _FakeHttpResponse(json.dumps({"access_token": "tok"}).encode())
        if url.endswith("/edits") and method == "POST":
            return _FakeHttpResponse(json.dumps({"id": "e3"}).encode())
        if "/bundles?uploadType=media" in url:
            return _FakeHttpResponse(json.dumps({"versionCode": True}).encode())
        if url.endswith("/edits/e3") and method == "DELETE":
            return _FakeHttpResponse(b"")
        raise AssertionError(url)

    with (
        mock.patch.object(
            urllib.request, "urlopen", side_effect=fake_bool_vc, autospec=True
        ),
        pytest.raises(RuntimeError, match="Invalid Play versionCode"),
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )

    def fake_url_err(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _FakeHttpResponse:
        del timeout
        if req.full_url.endswith("/token"):
            return _FakeHttpResponse(
                json.dumps({"access_token": "tok-secret-xyz"}).encode()
            )
        raise urllib.error.URLError("network dropped tok-secret-xyz")

    with (
        mock.patch.object(
            urllib.request, "urlopen", side_effect=fake_url_err, autospec=True
        ),
        pytest.raises(RuntimeError, match="network error") as exc_net,
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )
    assert "tok-secret-xyz" not in str(exc_net.value)

    with (
        mock.patch.object(
            urllib.request,
            "urlopen",
            return_value=_FakeHttpResponse(b"[]"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="Expected JSON object"),
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )

    with (
        mock.patch.object(
            urllib.request,
            "urlopen",
            return_value=_FakeHttpResponse(b"{}"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="access_token"),
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )


def test_upload_aab_deletes_edit_and_scrubs_secrets_on_failure(
    tmp_path: pathlib.Path,
) -> None:
    priv_pem, _ = _generate_test_rsa_keypair(tmp_path)
    aab = _make_valid_aab(tmp_path)
    sa_json = _make_sa_json(priv_pem)
    deleted_edits: list[str] = []
    secret_token = "ya29.super-secret-bearer-token"

    def fake_urlopen(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _FakeHttpResponse:
        del timeout
        method = req.get_method()
        url = req.full_url
        if url == "https://oauth2.googleapis.com/token":
            return _FakeHttpResponse(
                json.dumps({"access_token": secret_token}).encode()
            )
        if url.endswith("/edits") and method == "POST":
            return _FakeHttpResponse(json.dumps({"id": "edit-99"}).encode())
        if "/bundles?uploadType=media" in url:
            err_body = f"Quota error echoing {secret_token}".encode()
            raise urllib.error.HTTPError(
                url,
                403,
                "Forbidden",
                hdrs=None,
                fp=io.BytesIO(err_body),  # type: ignore[arg-type]
            )
        if url.endswith("/edits/edit-99") and method == "DELETE":
            deleted_edits.append(url)
            return _FakeHttpResponse(b"")
        raise AssertionError(f"Unexpected HTTP call: {method} {url}")

    with (
        mock.patch.object(
            urllib.request, "urlopen", side_effect=fake_urlopen, autospec=True
        ),
        pytest.raises(RuntimeError, match="HTTP 403") as exc_info,
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab,
            service_account_json=sa_json,
        )

    assert len(deleted_edits) == 1
    assert secret_token not in str(exc_info.value)
    assert priv_pem not in str(exc_info.value)


def test_cli_dry_run_summary_and_missing_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    priv_pem, _ = _generate_test_rsa_keypair(tmp_path)
    aab = _make_valid_aab(tmp_path)
    sa_file = tmp_path / "sa.json"
    sa_file.write_text(_make_sa_json(priv_pem), encoding="utf-8")
    summary = tmp_path / "summary.md"

    rc = play_store_upload.main(
        [
            "--aab",
            str(aab),
            "--service-account-file",
            str(sa_file),
            "--version-name=1.0.5",
            "--release-notes=-Bullet note\n-Second item",
            "--dry-run",
            "--summary-file",
            str(summary),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "Dry-run OK" in out
    assert "net.stepcov.app" in summary.read_text(encoding="utf-8")
    assert "Dry-run validated" in summary.read_text(encoding="utf-8")

    monkeypatch.delenv("PLAY_SERVICE_ACCOUNT_JSON", raising=False)
    rc_missing = play_store_upload.main(["--aab", str(aab)])
    assert rc_missing == 2
    assert "PLAY_SERVICE_ACCOUNT_JSON" in capsys.readouterr().err

    monkeypatch.setenv("PLAY_SERVICE_ACCOUNT_JSON", _make_sa_json(priv_pem, kid=None))
    rc_env = play_store_upload.main(["--aab", str(aab), "--dry-run"])
    assert rc_env == 0
    assert "Dry-run OK" in capsys.readouterr().out


def test_remaining_openssl_json_and_api_error_branches(tmp_path: pathlib.Path) -> None:
    priv_pem, _ = _generate_test_rsa_keypair(tmp_path)
    aab = _make_valid_aab(tmp_path)
    creds_no_kid = play_store_upload.parse_service_account_json(
        _make_sa_json(priv_pem, kid=None)
    )
    tok = play_store_upload.build_signed_jwt(creds_no_kid, now_epoch=1_700_000_000)
    assert "kid" not in json.loads(_b64url_decode(tok.split(".")[0]))

    with (
        mock.patch.object(shutil, "which", return_value=None, autospec=True),
        pytest.raises(RuntimeError, match="openssl executable not found"),
    ):
        play_store_upload.build_signed_jwt(creds_no_kid)

    bad_key_creds = play_store_upload.parse_service_account_json(
        _make_sa_json("-----BEGIN PRIVATE KEY-----\nbad-pem\n-----END PRIVATE KEY-----")
    )
    with pytest.raises(RuntimeError, match="openssl RS256 signing failed"):
        play_store_upload.build_signed_jwt(bad_key_creds)

    sa_json = _make_sa_json(priv_pem)
    with (
        mock.patch.object(
            urllib.request,
            "urlopen",
            return_value=_FakeHttpResponse(b"{bad-json"),
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="Invalid JSON"),
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )

    def fake_no_edit_id(
        req: urllib.request.Request, timeout: float = 0.0
    ) -> _FakeHttpResponse:
        del timeout
        if req.full_url.endswith("/token"):
            return _FakeHttpResponse(json.dumps({"access_token": "tok"}).encode())
        return _FakeHttpResponse(b"{}")

    with (
        mock.patch.object(
            urllib.request, "urlopen", side_effect=fake_no_edit_id, autospec=True
        ),
        pytest.raises(RuntimeError, match="did not include 'id'"),
    ):
        play_store_upload.upload_aab_to_play_store(
            aab_path=aab, service_account_json=sa_json
        )

    for bad_vc, err_pat in (
        ("not-an-int", "Invalid Play versionCode"),
        (0, "Non-positive"),
    ):

        def fake_vc(
            req: urllib.request.Request,
            timeout: float = 0.0,
            vc: object = bad_vc,
        ) -> _FakeHttpResponse:
            del timeout
            url, method = req.full_url, req.get_method()
            if url.endswith("/token"):
                return _FakeHttpResponse(json.dumps({"access_token": "tok"}).encode())
            if url.endswith("/edits") and method == "POST":
                return _FakeHttpResponse(json.dumps({"id": "e4"}).encode())
            if "/bundles?uploadType=media" in url:
                return _FakeHttpResponse(json.dumps({"versionCode": vc}).encode())
            return _FakeHttpResponse(b"")

        with (
            mock.patch.object(
                urllib.request, "urlopen", side_effect=fake_vc, autospec=True
            ),
            pytest.raises(RuntimeError, match=err_pat),
        ):
            play_store_upload.upload_aab_to_play_store(
                aab_path=aab, service_account_json=sa_json
            )


def test_release_mobile_workflow_warns_loudly_when_play_secret_missing(
    tmp_path: pathlib.Path,
) -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    wf_data = yaml.safe_load(
        (repo_root / ".github" / "workflows" / "release-mobile.yml").read_text(
            encoding="utf-8"
        )
    )
    steps = wf_data["jobs"]["build-release-aab"]["steps"]
    upload_step = next(
        s for s in steps if s.get("name") == "Upload signed .aab to Google Play Console"
    )
    step_run = str(upload_step["run"])
    assert "::notice::PLAY_SERVICE_ACCOUNT_JSON" not in step_run
    assert "::warning title=Google Play upload skipped::" in step_run
    assert "### Google Play Upload — Skipped" in step_run

    bash_bin = shutil.which("bash")
    if sys.platform != "win32" and bash_bin:
        summary_file = tmp_path / "step_summary.md"
        proc = subprocess.run(
            [bash_bin, "-e", "-c", step_run],
            env={
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PLAY_SERVICE_ACCOUNT_JSON": "",
                "GITHUB_STEP_SUMMARY": str(summary_file),
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "::warning title=Google Play upload skipped::" in proc.stdout
        summary_text = summary_file.read_text(encoding="utf-8")
        assert "### Google Play Upload — Skipped" in summary_text
        assert "PLAY_SERVICE_ACCOUNT_JSON" in summary_text
        assert "mobile-release-aab" in summary_text
