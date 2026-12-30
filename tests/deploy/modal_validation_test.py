from __future__ import annotations

import base64
import io
import os
import pathlib
import time

import pytest
from PIL import Image

from deploy.modal import app as modal_app
from deploy.modal import sync_weights, validation
from stepcovnet.generator import sm_format


def test_detect_audio_extension_and_validate_payload() -> None:
    assert validation.detect_audio_extension(b"OggS\x00\x02\x00\x00") == ".ogg"
    assert validation.detect_audio_extension(b"fLaC\x00\x00\x00\x22") == ".flac"
    assert validation.detect_audio_extension(b"RIFF\x24\x00\x00\x00WAVEfmt ") == ".wav"
    assert validation.detect_audio_extension(b"ID3\x03\x00\x00\x00") == ".mp3"
    assert validation.detect_audio_extension(b"\xff\xfb\x90\x64") == ".mp3"
    assert validation.detect_audio_extension(b"\x00\x00\x00\x18ftypM4A ") == ".m4a"
    assert validation.detect_audio_extension(b"<html>not audio</html>") is None
    assert validation.detect_audio_extension(b"ab") is None

    assert validation.validate_audio_payload(b"OggS" + b"\x00" * 32) == ".ogg"
    with pytest.raises(ValueError, match="empty"):
        validation.validate_audio_payload(b"")
    with pytest.raises(ValueError, match="exceeds max limit"):
        validation.validate_audio_payload(b"OggS" + b"\x00" * 32, max_bytes=16)
    with pytest.raises(ValueError, match="Unsupported audio format"):
        validation.validate_audio_payload(b"PK\x03\x04not-audio-bytes")


def test_verify_bearer_header_constant_time() -> None:
    assert validation.verify_bearer_header("Bearer secret123", "secret123") is True
    assert validation.verify_bearer_header("Bearer wrong", "secret123") is False
    assert validation.verify_bearer_header("Basic secret123", "secret123") is False
    assert validation.verify_bearer_header("Bearer ", "secret123") is False
    assert validation.verify_bearer_header(None, "secret123") is False
    assert validation.verify_bearer_header("Bearer secret123", "") is False


def test_sweep_expired_temp_uploads_removes_only_old_files(
    tmp_path: pathlib.Path,
) -> None:
    old_file = tmp_path / "old_job.mp3"
    fresh_file = tmp_path / "fresh_job.mp3"
    old_file.write_bytes(b"ID3old")
    fresh_file.write_bytes(b"ID3fresh")

    now = time.time()
    os.utime(old_file, (now - 3600, now - 3600))
    os.utime(fresh_file, (now - 60, now - 60))

    removed = validation.sweep_expired_temp_uploads(
        tmp_path, max_age_seconds=1800, now_ts=now
    )
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()


def test_collect_fast_checkpoint_entries_reads_manifest() -> None:
    entries = sync_weights.collect_fast_checkpoint_entries()
    rels = [rel for _, rel, _ in entries]
    assert any("stage1" in r and r.endswith(".pt") for r in rels)
    assert any("configs/stage1/" in r and r.endswith(".json") for r in rels)
    assert any("stage2/" in r for r in rels)
    assert any("stage2a/" in r for r in rels)


def test_probe_audio_duration_reads_real_sample_audio() -> None:
    sample_mp3 = (
        pathlib.Path(__file__).resolve().parents[2]
        / "web"
        / "public"
        / "samples"
        / "cyberpunk-moonlight.mp3"
    )
    dur = validation.probe_audio_duration(sample_mp3)
    assert 40.0 < dur < 60.0


def test_export_web_payload_uses_real_generator_pack_art() -> None:
    sample_mp3 = (
        pathlib.Path(__file__).resolve().parents[2]
        / "web"
        / "public"
        / "samples"
        / "cyberpunk-moonlight.mp3"
    )
    output_data = sm_format.OutputData(
        title="Test Export",
        bpm=140,
        notes={
            "Challenge": [
                ("0.500", "1000"),
                ("1.000", "0100"),
                ("1.500", "0010"),
                ("2.000", "0001"),
            ]
        },
    )
    payload = modal_app._export_web_payload(
        output_data=output_data,
        audio_path=sample_mp3,
        song_title="Test Export",
        original_filename="test.mp3",
        duration_sec=48.0,
        preset_version="test-v1",
    )
    assert "#BANNER:banner.png;" in payload["sm_text"]
    assert "#BACKGROUND:bg.png;" in payload["sm_text"]
    assert "#JACKET:jacket.png;" in payload["sm_text"]
    assert payload["banner_b64"] is not None
    assert payload["background_b64"] is not None
    assert payload["jacket_b64"] is not None
    assert payload["jacket_filename"] == "jacket.png"
    assert base64.b64decode(payload["banner_b64"]).startswith(b"\x89PNG")
    assert base64.b64decode(payload["background_b64"]).startswith(b"\x89PNG")
    jacket_raw = base64.b64decode(payload["jacket_b64"])
    assert jacket_raw.startswith(b"\x89PNG")
    with Image.open(io.BytesIO(jacket_raw)) as jacket_img:
        assert jacket_img.size == (512, 512)


def test_probe_audio_duration_ffprobe_fallback_handles_bad_and_valid_output(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_m4a = tmp_path / "track.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x18ftypM4A not-libsndfile")

    class _Proc:
        def __init__(self, returncode: int, stdout: str) -> None:
            self.returncode = returncode
            self.stdout = stdout

    # Valid ffprobe numeric duration
    monkeypatch.setattr(
        validation.subprocess,
        "run",
        lambda *a, **kw: _Proc(0, "142.75\n"),
    )
    assert validation.probe_audio_duration(fake_m4a) == pytest.approx(142.75)

    # Corrupt / streamless "N/A" output must raise clean UserValidationError
    monkeypatch.setattr(
        validation.subprocess,
        "run",
        lambda *a, **kw: _Proc(0, "N/A\n"),
    )
    with pytest.raises(
        validation.UserValidationError, match="Unable to decode audio duration"
    ):
        validation.probe_audio_duration(fake_m4a)

    # Hung ffprobe timeout must also raise clean UserValidationError
    def _raise_timeout(*_a: object, **_kw: object) -> object:
        raise validation.subprocess.TimeoutExpired(cmd="ffprobe", timeout=15)

    monkeypatch.setattr(validation.subprocess, "run", _raise_timeout)
    with pytest.raises(
        validation.UserValidationError, match="Unable to decode audio duration"
    ):
        validation.probe_audio_duration(fake_m4a)


def test_modal_gpu_image_packages_parity_with_desktop_pyproject() -> None:
    """Mechanically prevent Modal gpu_image deps from drifting from pyproject.toml."""
    import re
    import tomllib

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text("utf-8"))
    desktop_reqs: list[str] = pyproject["project"]["optional-dependencies"]["desktop"]
    gui_only = {"pywebview", "pythonnet", "qtpy", "pyside6"}
    expected_desktop_pkgs = {
        re.split(r"[<>=!~;\s]", req, maxsplit=1)[0].strip().lower().replace("_", "-")
        for req in desktop_reqs
    } - gui_only
    modal_pip = {
        pkg.strip().lower().replace("_", "-") for pkg in modal_app.GPU_PIP_PACKAGES
    }
    missing = sorted(expected_desktop_pkgs - modal_pip)
    assert missing == [], f"Modal GPU_PIP_PACKAGES missing desktop deps: {missing}"
    assert "fla-core" in modal_pip
    assert "matplotlib" in modal_pip

    modal_apt = set(modal_app.GPU_APT_PACKAGES)
    for req_apt in (
        "ffmpeg",
        "libsndfile1",
        "fonts-dejavu-core",
        "fonts-liberation",
        "fonts-noto-cjk",
    ):
        assert req_apt in modal_apt
    assert modal_app.GPU_FALLBACK_ORDER[0] == "L4"
    assert len(modal_app.GPU_FALLBACK_ORDER) >= 2
    assert modal_app.SCALEDOWN_WINDOW_SECONDS == 60
    # Ephemeral audio uploads must stay on a separate Volume from cached weights/HF caches
    # so hf-xet/model open FDs on /weights never block per-job uploads Volume reload().
    assert modal_app.UPLOADS_VOLUME_NAME != modal_app.VOLUME_NAME
    assert modal_app.UPLOADS_MOUNT_DIR != modal_app.WEIGHTS_MOUNT_DIR
    assert modal_app.TEMP_UPLOADS_DIR.is_relative_to(modal_app.UPLOADS_MOUNT_DIR)
    assert not pathlib.Path(modal_app.GPU_ENV_VARS["HF_XET_CACHE"]).is_relative_to(
        modal_app.WEIGHTS_MOUNT_DIR
    )
    assert pathlib.Path(modal_app.GPU_ENV_VARS["TRITON_CACHE_DIR"]).is_relative_to(
        modal_app.WEIGHTS_MOUNT_DIR
    )
    assert modal_app.GPU_ENV_VARS["TRITON_DEFAULT_FP_FUSION"] == "1"
    # Fresh Modal containers mount the latest committed /weights snapshot; calling
    # weights_vol.reload() after imports triggers ConflictError on open cache FDs.
    import ast

    app_tree = ast.parse(
        (
            pathlib.Path(__file__).resolve().parents[2] / "deploy" / "modal" / "app.py"
        ).read_text(encoding="utf-8")
    )
    weights_reloads = [
        node
        for node in ast.walk(app_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "reload"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "weights_vol"
    ]
    assert weights_reloads == [], (
        "deploy/modal/app.py must not call weights_vol.reload()"
    )


def test_sync_and_load_fast_preset_ota_and_fallback(tmp_path: pathlib.Path) -> None:
    import hashlib
    import json
    from unittest import mock

    from stepcovnet.generator import preset_sync

    mirror = tmp_path / "mirror"
    bundled_dir = tmp_path / "bundled"
    weights_root = tmp_path / "weights"
    mirror.mkdir()
    bundled_dir.mkdir()
    weights_root.mkdir()

    def _ckpt(root: pathlib.Path, rel: str, data: bytes) -> str:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def _preset(
        path: pathlib.Path,
        *,
        version: str,
        s1_rel: str,
        s1_sha: str,
        s2_rel: str,
        s2_sha: str,
    ) -> str:
        payload = {
            "schema_version": 1,
            "name": "fast",
            "version": version,
            "description": version,
            "stage1": {"models": [{"path": s1_rel, "weight": 1.0, "sha256": s1_sha}]},
            "stage2": {"models": [{"path": s2_rel, "weight": 1.0, "sha256": s2_sha}]},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    old_s1 = _ckpt(weights_root, "models/old_s1.pt", b"old-s1")
    old_s2 = _ckpt(weights_root, "models/old_s2.pt", b"old-s2")
    _preset(
        bundled_dir / "fast.json",
        version="2026.12.25-old",
        s1_rel="models/old_s1.pt",
        s1_sha=old_s1,
        s2_rel="models/old_s2.pt",
        s2_sha=old_s2,
    )

    new_s1 = _ckpt(mirror, "models/new_s1.pt", b"new-s1")
    new_s2 = _ckpt(mirror, "models/new_s2.pt", b"new-s2")
    fast_asset = preset_sync.preset_release_asset_name("fast")
    fast_sha = _preset(
        mirror / fast_asset,
        version="2026.12.28-ota-fast",
        s1_rel="models/new_s1.pt",
        s1_sha=new_s1,
        s2_rel="models/new_s2.pt",
        s2_sha=new_s2,
    )
    (mirror / preset_sync.WEIGHTS_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "presets": {
                    "fast": {
                        "version": "2026.12.28-ota-fast",
                        "asset_name": fast_asset,
                        "sha256": fast_sha,
                        "required_capabilities": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    with mock.patch.dict(os.environ, {}, clear=True):
        loaded = modal_app._sync_and_load_fast_preset(
            bundled_presets_dir=bundled_dir,
            weights_root=weights_root,
            base_url=mirror.as_uri(),
        )
    assert loaded.version == "2026.12.28-ota-fast"
    assert (weights_root / "models/new_s1.pt").read_bytes() == b"new-s1"
    assert (weights_root / "models/new_s2.pt").read_bytes() == b"new-s2"

    # If a newer overlay references missing remote weights, fall back cleanly to bundled.
    broken_root = tmp_path / "broken_weights"
    _ckpt(broken_root, "models/old_s1.pt", b"old-s1")
    _ckpt(broken_root, "models/old_s2.pt", b"old-s2")
    (mirror / "models/new_s1.pt").unlink()
    with mock.patch.dict(os.environ, {}, clear=True):
        fallback = modal_app._sync_and_load_fast_preset(
            bundled_presets_dir=bundled_dir,
            weights_root=broken_root,
            base_url=mirror.as_uri(),
        )
    assert fallback.version == "2026.12.25-old"

    # Existing stale/corrupt checkpoint with matching filename is purged & re-downloaded.
    stale_root = tmp_path / "stale_weights"
    _ckpt(stale_root, "models/new_s1.pt", b"corrupt-stale-bytes")
    _ckpt(stale_root, "models/new_s2.pt", b"new-s2")
    _ckpt(mirror, "models/new_s1.pt", b"new-s1")
    with mock.patch.dict(os.environ, {}, clear=True):
        repaired = modal_app._sync_and_load_fast_preset(
            bundled_presets_dir=bundled_dir,
            weights_root=stale_root,
            base_url=mirror.as_uri(),
        )
    assert repaired.version == "2026.12.28-ota-fast"
    assert (stale_root / "models/new_s1.pt").read_bytes() == b"new-s1"

    # Transient HTTPException during overlay weight fetch falls back cleanly to bundled.
    import http.client

    from stepcovnet.generator import preset_downloads

    http_err_root = tmp_path / "http_err_weights"
    _ckpt(http_err_root, "models/old_s1.pt", b"old-s1")
    _ckpt(http_err_root, "models/old_s2.pt", b"old-s2")
    orig_ensure = preset_downloads.ensure_preset_weights
    calls = {"n": 0}

    def _flaky_ensure(*args: object, **kwargs: object) -> list[pathlib.Path]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise http.client.IncompleteRead(b"partial")
        return orig_ensure(*args, **kwargs)  # type: ignore[arg-type]

    with (
        mock.patch.dict(os.environ, {}, clear=True),
        mock.patch.object(
            preset_downloads,
            "ensure_preset_weights",
            side_effect=_flaky_ensure,
            autospec=True,
        ),
    ):
        fb_http = modal_app._sync_and_load_fast_preset(
            bundled_presets_dir=bundled_dir,
            weights_root=http_err_root,
            base_url=mirror.as_uri(),
        )
    assert fb_http.version == "2026.12.25-old"


def test_all_presets_and_valid_decoding_keys_match_generate_output_data() -> None:
    """Mechanically guarantee preset_generate_kwargs never passes unknown kwargs."""
    import inspect

    from stepcovnet.generator import pipeline, preset_loading, presets

    sig_params = set(inspect.signature(pipeline.generate_output_data).parameters)
    missing_valid = sorted(presets.VALID_DECODING_KEYS - sig_params)
    assert missing_valid == [], (
        f"VALID_DECODING_KEYS missing from generate_output_data: {missing_valid}"
    )
    for name in presets.list_presets():
        loaded = presets.load_preset(name)
        extra = sorted(set(preset_loading.preset_generate_kwargs(loaded)) - sig_params)
        assert extra == [], (
            f"Preset {name!r} emits kwargs not accepted by generate_output_data: {extra}"
        )


def test_preload_runtime_backbones_warms_required_models() -> None:
    import types
    from unittest import mock

    import torch

    from stepcovnet.beat_tracking.beat_this import model as beat_this_model
    from stepcovnet.generator import arrow_models, presets
    from stepcovnet.slot48 import stems48
    from stepcovnet.ssl import features as ssl_features
    from stepcovnet.stage2 import config as stage2_config
    from stepcovnet.stage2 import config_dataset, kind_planner

    fast_preset = presets.load_preset("fast")
    fake_onset = types.SimpleNamespace(
        mert_cache_suffix=".omar_rq.npy",
        secondary_mert_cache_suffix=".muq.npy",
        tertiary_mert_cache_suffix="",
    )
    # Use real Stage-2 wrapper + experiment config shapes (both single and ensemble).
    s2_exp_muq = stage2_config.SelectionExperimentConfig(
        dataset=config_dataset.SelectionDatasetConfig(
            training_index_path="dummy.json",
            audio_feature_type="mert",
            mert_file_suffix=".muq.npy",
            secondary_mert_file_suffix=".mert.npy",
        ),
        model=stage2_config.SelectionModelConfig(),
        run=stage2_config.SelectionRunConfig(),
    )
    real_arrow = arrow_models.SelectionArrowModelWrapper(
        model=torch.nn.Linear(2, 2),
        experiment=s2_exp_muq,
    )
    real_ens_arrow = arrow_models.SelectionEnsembleArrowModelWrapper(
        members=(real_arrow,),
        weights=(1.0,),
    )
    with (
        mock.patch.object(
            beat_this_model,
            "load_beat_this_model",
            return_value=object(),
            autospec=True,
        ) as m_bt,
        mock.patch.object(
            kind_planner, "load_kind_planner", return_value=object(), autospec=True
        ) as m_kp,
        mock.patch.object(
            kind_planner,
            "kind_planner_requires_stems48",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            stems48, "preload_hdemucs", return_value=object(), autospec=True
        ) as m_hd,
        mock.patch.object(
            ssl_features, "load_muq_model", return_value=object(), autospec=True
        ) as m_muq,
        mock.patch.object(
            ssl_features, "load_omar_rq_model", return_value=object(), autospec=True
        ) as m_omar,
        mock.patch.object(
            ssl_features, "load_mert_model", return_value=object(), autospec=True
        ) as m_mert,
    ):
        warmed = modal_app._preload_runtime_backbones(
            preset=fast_preset,
            device=torch.device("cpu"),
            onset_model=fake_onset,
            arrow_model=real_ens_arrow,
            kind_planner_path="kp.pt",
        )
    assert warmed == ["beat_this", "stage2a", "hdemucs", "muq", "omar_rq", "mert"]
    m_bt.assert_called_once_with(device=torch.device("cpu"))
    m_kp.assert_called_once_with("kp.pt", torch.device("cpu"))
    m_hd.assert_called_once_with(torch.device("cpu"))
    m_muq.assert_called_once_with(ssl_features.MUQ_MODEL_ID, "cpu")
    m_omar.assert_called_once_with(ssl_features.OMAR_RQ_MODEL_ID, "cpu")
    m_mert.assert_called_once_with(ssl_features.DEFAULT_MERT_MODEL, "cpu")


def test_modal_ingress_routes_resolve_fastapi_request_annotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Prevent `request: Any` regression that causes FastAPI HTTP 422 query errors."""
    import typing

    class _FakeRequest:
        pass

    class _FakeHTTPError(Exception):
        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    registered: dict[tuple[str, str], object] = {}

    class _FakeFastAPI:
        def __init__(self, *, title: str) -> None:
            self.title = title

        def post(self, path: str):
            def _dec(fn):
                registered[("POST", path)] = fn
                return fn

            return _dec

        def get(self, path: str):
            def _dec(fn):
                registered[("GET", path)] = fn
                return fn

            return _dec

    class _FakeFastAPIMod:
        FastAPI = _FakeFastAPI
        HTTPException = _FakeHTTPError

    monkeypatch.setattr(modal_app, "FastAPIRequest", _FakeRequest)

    async def _noop_async(*_a: object, **_kw: object) -> object:
        return None

    modal_app._build_ingress_app(
        fastapi_mod=_FakeFastAPIMod,
        commit_volume_aio=_noop_async,
        spawn_job_aio=_noop_async,
        lookup_call=lambda _id: None,
    )

    assert ("POST", "/jobs") in registered
    assert ("GET", "/jobs/{job_id}") in registered
    for key, handler in registered.items():
        hints = typing.get_type_hints(handler)  # type: ignore[arg-type]
        assert hints.get("request") is _FakeRequest, (
            f"Route {key} must resolve `request` to FastAPIRequest (got {hints.get('request')!r})"
        )


def test_modal_upload_path_containment_and_ingress_error_paths(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify path-traversal containment, job_id validation, and 503 cleanup safety."""
    import asyncio

    # 1. Path containment inside <uploads_root>/tmp_uploads
    good = modal_app._resolve_upload_audio_path(
        "tmp_uploads/abc123.mp3", uploads_root=tmp_path
    )
    assert good == (tmp_path / "tmp_uploads" / "abc123.mp3").resolve()
    for bad in (
        "/etc/passwd",
        "../outside.mp3",
        "tmp_uploads/../../escape.mp3",
        "tmp_uploads",
        "other/file.mp3",
    ):
        with pytest.raises(validation.UserValidationError):
            modal_app._resolve_upload_audio_path(bad, uploads_root=tmp_path)

    # 2. Ingress route validation & spawn cleanup error does not mask HTTP 503
    class _FakeHTTPError(Exception):
        def __init__(self, status_code: int, detail: str) -> None:
            super().__init__(detail)
            self.status_code = status_code
            self.detail = detail

    registered: dict[tuple[str, str], object] = {}

    class _FakeFastAPI:
        def __init__(self, *, title: str) -> None:
            self.title = title

        def post(self, path: str):
            def _dec(fn):
                registered[("POST", path)] = fn
                return fn

            return _dec

        def get(self, path: str):
            def _dec(fn):
                registered[("GET", path)] = fn
                return fn

            return _dec

    class _FakeFastAPIMod:
        FastAPI = _FakeFastAPI
        HTTPException = _FakeHTTPError

    commit_calls = {"n": 0}

    async def _flaky_commit() -> None:
        commit_calls["n"] += 1
        if commit_calls["n"] >= 2:
            raise OSError("cleanup commit failed")

    async def _failing_spawn(*_a: object) -> object:
        raise RuntimeError("modal scheduler down")

    monkeypatch.setenv("MODAL_API_SECRET", "test-secret")
    modal_app._build_ingress_app(
        fastapi_mod=_FakeFastAPIMod,
        commit_volume_aio=_flaky_commit,
        spawn_job_aio=_failing_spawn,
        lookup_call=lambda _id: (_ for _ in ()).throw(AssertionError("should not run")),
        uploads_root=tmp_path,
    )

    class _FakeReq:
        headers = {
            "authorization": "Bearer test-secret",
            "x-audio-filename": r"..\..\evil.ogg",
            "x-song-title": "Track",
        }

        async def stream(self):
            yield b"OggS" + b"\x00" * 32

    create_job = registered[("POST", "/jobs")]
    poll_job = registered[("GET", "/jobs/{job_id}")]

    with pytest.raises(_FakeHTTPError) as exc_503:
        asyncio.run(create_job(_FakeReq()))  # type: ignore[operator]
    assert exc_503.value.status_code == 503
    assert list((tmp_path / "tmp_uploads").glob("*")) == []

    for bad_job_id in ("../bad\nlog", "fc_valid_1234\n"):
        with pytest.raises(_FakeHTTPError) as exc_400:
            asyncio.run(poll_job(bad_job_id, _FakeReq()))  # type: ignore[operator]
        assert exc_400.value.status_code == 400


def test_classify_generation_error_and_metadata_backfill() -> None:
    import pickle
    import types

    import soundfile as sf

    # UserValidationError returns a clean picklable instance with same message.
    existing = validation.UserValidationError("Already clean")
    mapped_existing = modal_app._classify_generation_error(existing)
    assert isinstance(mapped_existing, validation.UserValidationError)
    assert str(mapped_existing) == "Already clean"

    # Third-party LibsndfileError becomes UserValidationError (no soundfile import on CPU ingress).
    sf_err = sf.LibsndfileError(1, "Error opening 'clip.m4a': Format not recognised.")
    mapped_sf = modal_app._classify_generation_error(sf_err)
    assert isinstance(mapped_sf, validation.UserValidationError)
    assert "Unable to decode" in str(mapped_sf)
    assert type(mapped_sf).__module__ == "deploy.modal.validation"
    pickle.loads(pickle.dumps(mapped_sf))

    # ffmpeg decode error & empty decoded audio map cleanly to UserValidationError.
    ff_err = modal_app._classify_generation_error(
        RuntimeError("ffmpeg failed to decode 'clip.m4a': moov atom not found")
    )
    assert isinstance(ff_err, validation.UserValidationError)
    assert "Unable to decode" in str(ff_err)

    empty_ff = modal_app._classify_generation_error(
        RuntimeError("ffmpeg produced an empty decoded audio file for 'clip.m4a'.")
    )
    assert isinstance(empty_ff, validation.UserValidationError)
    assert "no playable sound" in str(empty_ff)

    # User-actionable audio issues (too short / empty / no onsets) become UserValidationError.
    short_err = modal_app._classify_generation_error(
        ValueError("Audio is too short (0.10s) to build a beat grid.")
    )
    assert isinstance(short_err, validation.UserValidationError)
    assert "too short" in str(short_err)

    # Unrelated internal "too short" errors are NOT misclassified as audio upload errors.
    internal_err = modal_app._classify_generation_error(
        ValueError("internal tensor too short")
    )
    assert type(internal_err) is RuntimeError
    assert "ValueError: internal tensor too short" in str(internal_err)

    empty_err = modal_app._classify_generation_error(
        ValueError("Audio file is empty: 'clip.m4a'")
    )
    assert isinstance(empty_err, validation.UserValidationError)
    assert "no playable sound" in str(empty_err)

    no_onset_err = modal_app._classify_generation_error(
        ValueError("Failed to predict any onsets for the audio file.")
    )
    assert isinstance(no_onset_err, validation.UserValidationError)
    assert "rhythmic notes" in str(no_onset_err)

    # Arbitrary non-stdlib GPU exception wraps into stdlib RuntimeError for safe unpickling.
    class _CustomGpuError(Exception):
        pass

    _CustomGpuError.__module__ = "torch.cuda"
    wrapped = modal_app._classify_generation_error(_CustomGpuError("oom"))
    assert type(wrapped) is RuntimeError
    assert "_CustomGpuError: oom" in str(wrapped)
    pickle.loads(pickle.dumps(wrapped))

    # Builtin exceptions holding non-stdlib objects inside containers or custom attributes
    # are also flattened into clean stdlib RuntimeError so CPU ingress never fails unpickling.
    class _NonStdlibObj:
        pass

    _NonStdlibObj.__module__ = "torch.cuda"
    container_err = modal_app._classify_generation_error(ValueError([_NonStdlibObj()]))
    assert type(container_err) is RuntimeError
    assert container_err.__dict__ == {}
    pickle.loads(pickle.dumps(container_err))

    attr_err = ValueError("shape mismatch")
    attr_err.extra = _NonStdlibObj()  # type: ignore[attr-defined]
    flattened_attr = modal_app._classify_generation_error(attr_err)
    assert type(flattened_attr) is RuntimeError
    assert flattened_attr.__dict__ == {}
    assert "ValueError: shape mismatch" in str(flattened_attr)
    pickle.loads(pickle.dumps(flattened_attr))

    # Metadata backfill restores embedded M4A tags & jacket art lost during WAV transcoding.
    out = sm_format.OutputData(title="decoded", bpm=120, notes={})
    meta = types.SimpleNamespace(
        title="Voice Memo",
        artist="Tester",
        genre="Speech",
        cover_art_bytes=b"\x89PNGfake",
        cover_art_ext=".png",
    )
    updated = modal_app._backfill_output_metadata(out, meta, song_title="")
    assert updated.title == "Voice Memo"
    assert updated.artist == "Tester"
    assert updated.genre == "Speech"
    assert updated.cover_art_bytes == b"\x89PNGfake"
    assert updated.cover_art_ext == ".png"

    # Existing OutputData metadata and explicit song_title are preserved untouched.
    populated = sm_format.OutputData(
        title="User Title",
        bpm=120,
        notes={},
        artist="Existing Artist",
        genre="Pop",
        cover_art_bytes=b"\xff\xd8\xff",
        cover_art_ext=".jpg",
    )
    kept = modal_app._backfill_output_metadata(populated, meta, song_title="User Title")
    assert kept is populated

    # Without embedded title or explicit song_title, fallback_title avoids "decoded".
    untagged = modal_app._backfill_output_metadata(
        out, None, song_title="", fallback_title="my_voice_clip"
    )
    assert untagged.title == "my_voice_clip"
