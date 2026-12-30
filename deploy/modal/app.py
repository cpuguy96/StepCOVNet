"""Modal two-tier serverless backend for stepcov.net (CPU FastAPI ingress + GPU worker).

Architecture:
- Lightweight CPU FastAPI ingress authenticates ``Authorization: Bearer <MODAL_API_SECRET>``,
  stream-enforces ``<= 25 MB`` size, validates audio magic bytes, writes ephemeral audio
  onto the dedicated ephemeral Modal Volume under ``/uploads/tmp_uploads/<job_id><ext>``,
  spawns the GPU worker (``L4 -> A10 -> T4``) asynchronously, and returns
  ``{"job_id": ...}`` in < 2 seconds.
- Preloaded GPU worker (``ChartGenerator``) syncs compatible newer ``fast`` preset
  manifests + SHA-256-verified checkpoints into the Modal weights Volume from GitHub
  Releases (failing safe to bundled ``/app/configs/generation/fast.json``), preloads
  Stage-1, Stage-2, Stage-2A, built-in pure-PyTorch Beat This!, HDemucs, and required SSL
  backbones once per container lifecycle via ``@modal.enter()`` (committing downloaded
  caches to the volume), runs ``generate_output_data`` in-process with
  ``use_mert_cache=False``, unlinks ephemeral audio in ``finally:``, and returns the
  ``.sm`` text + pack art + timing summary.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import http.client
import importlib
import logging
import os
import pathlib
import re
import tempfile
import uuid
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from deploy.modal import validation

if TYPE_CHECKING:
    FastAPIRequest = Any
else:
    try:
        from fastapi import Request as FastAPIRequest
    except ImportError:  # pragma: no cover - optional outside Modal CPU image
        FastAPIRequest = Any

LOGGER = logging.getLogger(__name__)

WEIGHTS_MOUNT_DIR = pathlib.Path("/weights")
UPLOADS_MOUNT_DIR = pathlib.Path("/uploads")
TEMP_UPLOADS_DIR = UPLOADS_MOUNT_DIR / "tmp_uploads"
PRESET_OVERLAY_DIR = WEIGHTS_MOUNT_DIR / "presets"
VOLUME_NAME = "stepcovnet-fast-weights"
UPLOADS_VOLUME_NAME = "stepcovnet-ephemeral-uploads"
SECRET_NAME = "stepcovnet-api-secret"
PRESET_NAME = "fast"
# Ordered GPU fallback list so live uploads never stall on single-SKU shortages
# (prefers Ada L4, then Ampere A10, then Turing T4).
GPU_FALLBACK_ORDER: tuple[str, ...] = ("L4", "A10", "T4")
SCALEDOWN_WINDOW_SECONDS = 60
SAFE_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,128}$")

GPU_ENV_VARS: dict[str, str] = {
    "HF_HOME": f"{WEIGHTS_MOUNT_DIR}/hf_cache",
    # Keep hf-xet's persistent Rust log/chunk handles off the Modal weights Volume.
    "HF_XET_CACHE": "/tmp/hf_xet_cache",
    "TORCH_HOME": f"{WEIGHTS_MOUNT_DIR}/torch_cache",
    # Persist compiled Triton/fla-core DeltaNet kernels across cold starts per GPU arch.
    "TRITON_CACHE_DIR": f"{WEIGHTS_MOUNT_DIR}/triton_cache",
    "TRITON_DEFAULT_FP_FUSION": "1",
    "STEPCOVNET_MERT_CACHE_DIR": "off",
    "STEPCOVNET_PRESETS_DIR": "/app/configs/generation",
    "MPLCONFIGDIR": "/tmp/matplotlib",
}

# System packages installed in the Modal L4 GPU container (audio decoding + TrueType/CJK
# fonts for StepMania pack art rendered by ``stepcovnet.generator.pack_art``).
GPU_APT_PACKAGES: tuple[str, ...] = (
    "ffmpeg",
    "libsndfile1",
    "git",
    "fonts-dejavu-core",
    "fonts-liberation",
    "fonts-noto-cjk",
)

# Python packages installed in the Modal L4 GPU container. Mirrors all non-GUI packages in
# ``pyproject.toml [project.optional-dependencies].desktop`` plus ``fla-core`` (Triton
# DeltaNet kernels on L4), ``matplotlib``, and the optional ``omar-rq`` extractor (AGPL-3.0;
# decoupled from Apache-2.0 desktop releases and retained here only while shipped presets
# such as ``fast`` and ``champion`` still use OMAR-RQ Stage-1 checkpoints — Corresponding
# Source is publicly hosted on GitHub and linked from stepcov.net, and the service operates
# non-commercially per LICENSE-WEIGHTS). Beat This! is built directly into
# ``stepcovnet.beat_tracking.beat_this`` (pure PyTorch) and needs no extra pip package.
GPU_PIP_PACKAGES: tuple[str, ...] = (
    "torch",
    "torchaudio",
    "transformers",
    "hf-xet",
    "muq",
    "omar-rq",
    "fla-core",
    "librosa",
    "scipy",
    "soundfile",
    "soxr",
    "Pillow",
    "matplotlib",
    "gdown",
)


def _export_web_payload(
    *,
    output_data: Any,
    audio_path: pathlib.Path,
    song_title: str,
    original_filename: str,
    duration_sec: float,
    preset_version: str,
) -> dict[str, Any]:
    """Export StepMania ``.sm`` + ``pack_art`` assets via the real Python generator."""
    sm_format = importlib.import_module("stepcovnet.generator.sm_format")
    effective_title = song_title or pathlib.Path(original_filename).stem
    with tempfile.TemporaryDirectory(prefix="stepcovnet_web_") as tmp_dir:
        exported = sm_format.export_stepmania_song_folder(
            output_data,
            audio_path=audio_path,
            output_dir=tmp_dir,
            song_folder_name=effective_title,
            copy_audio=False,
            copy_media=False,
        )
        sm_text = exported.sm_path.read_text(encoding="utf-8")
        banner_b64 = (
            base64.b64encode(exported.banner_path.read_bytes()).decode("ascii")
            if exported.banner_path is not None and exported.banner_path.is_file()
            else None
        )
        background_b64 = (
            base64.b64encode(exported.background_path.read_bytes()).decode("ascii")
            if exported.background_path is not None
            and exported.background_path.is_file()
            else None
        )
        jacket_b64 = (
            base64.b64encode(exported.jacket_path.read_bytes()).decode("ascii")
            if exported.jacket_path is not None and exported.jacket_path.is_file()
            else None
        )
        jacket_filename = (
            exported.jacket_path.name
            if exported.jacket_path is not None and exported.jacket_path.is_file()
            else None
        )
    return {
        "sm_text": sm_text,
        "title": effective_title,
        "bpm": float(getattr(output_data, "bpm", 128.0)),
        "duration_sec": float(duration_sec),
        "preset_version": preset_version,
        "banner_b64": banner_b64,
        "background_b64": background_b64,
        "jacket_b64": jacket_b64,
        "jacket_filename": jacket_filename,
    }


def _load_modal_sdk() -> Any | None:
    try:
        sdk = importlib.import_module("modal")
    except ImportError:
        return None
    if not hasattr(sdk, "App"):
        return None
    return sdk


_MODAL: Any | None = _load_modal_sdk()


def _resolve_modal_secret() -> str:
    return os.environ.get("MODAL_API_SECRET", "").strip()


def _create_modal_objects() -> tuple[Any, Any, Any, Any, tuple[Any, Any]] | None:
    if _MODAL is None:
        return None

    app = _MODAL.App("stepcovnet-live-studio")
    weights_vol = _MODAL.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    uploads_vol = _MODAL.Volume.from_name(UPLOADS_VOLUME_NAME, create_if_missing=True)
    api_secret = _MODAL.Secret.from_name(SECRET_NAME)

    cpu_image = (
        _MODAL.Image.debian_slim(python_version="3.13")
        .pip_install("fastapi>=0.115", "uvicorn>=0.30")
        .add_local_python_source("deploy")
    )

    gpu_image = (
        _MODAL.Image.debian_slim(python_version="3.13")
        .apt_install(*GPU_APT_PACKAGES)
        .pip_install(*GPU_PIP_PACKAGES)
        .env(GPU_ENV_VARS)
        .add_local_python_source("stepcovnet", "deploy")
        .add_local_dir(
            "configs/generation",
            remote_path="/app/configs/generation",
        )
        .add_local_dir(
            "configs/stage1",
            remote_path="/app/configs/stage1",
        )
    )

    return app, weights_vol, uploads_vol, api_secret, (cpu_image, gpu_image)


def _ensure_verified_preset_checkpoints(
    preset_path: pathlib.Path,
    *,
    weights_root: pathlib.Path,
    base_url: str | None,
    presets_dir: pathlib.Path,
) -> Any:
    """Load ``preset_path``, purge stale/corrupt volume files, and ensure SHA-256 weights."""
    presets = importlib.import_module("stepcovnet.generator.presets")
    preset_downloads = importlib.import_module("stepcovnet.generator.preset_downloads")
    preset_loading = importlib.import_module("stepcovnet.generator.preset_loading")

    loaded = presets.load_preset(preset_path)
    root = weights_root.resolve()
    for rel, expected_sha in preset_downloads.iter_manifest_entries(loaded):
        if not expected_sha:
            continue
        dest = (root / rel).resolve()
        try:
            dest.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                f"Checkpoint destination {dest} escapes weights root {root}."
            ) from exc
        if dest.is_file():
            actual = preset_loading.compute_file_sha256(dest)
            if actual != expected_sha.strip().lower():
                LOGGER.warning(
                    "Purging stale/corrupt checkpoint %s (expected %s..., got %s...).",
                    rel,
                    expected_sha[:12],
                    actual[:12],
                )
                dest.unlink(missing_ok=True)
    preset_downloads.ensure_preset_weights(
        str(preset_path),
        app_root=root,
        base_url=base_url,
        presets_dir=presets_dir,
    )
    return loaded


def _sync_and_load_fast_preset(
    *,
    bundled_presets_dir: pathlib.Path,
    weights_root: pathlib.Path,
    base_url: str | None = None,
) -> Any:
    """Sync compatible newer ``fast`` preset + verified weights into ``weights_root``.

    Falls back cleanly to the bundled preset when remote sync or overlay weight
    downloads fail (e.g. offline or transient GitHub outage).
    """
    presets = importlib.import_module("stepcovnet.generator.presets")
    preset_sync = importlib.import_module("stepcovnet.generator.preset_sync")

    overlay_dir = weights_root / "presets"
    bundled_path = bundled_presets_dir / f"{PRESET_NAME}.json"
    overlay_path = overlay_dir / f"{PRESET_NAME}.json"

    preset_sync.sync_remote_presets(
        overlay_dir=overlay_dir,
        bundled_presets_dir=bundled_presets_dir,
        base_url=base_url,
        preset_names=(PRESET_NAME,),
    )

    if presets.is_overlay_preset_preferred(overlay_path, bundled_path):
        try:
            return _ensure_verified_preset_checkpoints(
                overlay_path,
                weights_root=weights_root,
                base_url=base_url,
                presets_dir=overlay_dir,
            )
        except (
            FileNotFoundError,
            ValueError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            LOGGER.warning(
                "Overlay preset sync/download failed (%s); falling back to bundled %s.",
                exc,
                bundled_path,
            )

    return _ensure_verified_preset_checkpoints(
        bundled_path,
        weights_root=weights_root,
        base_url=base_url,
        presets_dir=bundled_presets_dir,
    )


def _collect_required_ssl_backbones(
    *,
    onset_model: Any,
    arrow_model: Any,
    kind_planner_path: str | None,
) -> set[str]:
    """Inspect loaded Stage-1/Stage-2 models & wrappers to find required SSL backbones."""
    ssl_features = importlib.import_module("stepcovnet.ssl.features")
    backbones: set[str] = set()

    def _add_suffix(raw: Any) -> None:
        if isinstance(raw, str) and raw.strip():
            backbones.add(ssl_features.infer_ssl_backbone_from_suffix(raw.strip()))

    # Stage-1 onset model or ensemble (`.models`) exposes `mert_cache_suffix` attrs.
    if onset_model is not None:
        s1_sub = getattr(onset_model, "models", None)
        s1_members = (
            list(s1_sub) if isinstance(s1_sub, (list, tuple)) else [onset_model]
        )
        for member in s1_members:
            for attr in (
                "mert_cache_suffix",
                "secondary_mert_cache_suffix",
                "tertiary_mert_cache_suffix",
            ):
                _add_suffix(getattr(member, attr, None))

    # Stage-2 `SelectionArrowModelWrapper` / `SelectionEnsembleArrowModelWrapper`
    # (`.members`) stores SSL feature config on `member.experiment.dataset`.
    if arrow_model is not None:
        s2_sub = getattr(arrow_model, "members", None)
        s2_members = (
            list(s2_sub) if isinstance(s2_sub, (list, tuple)) else [arrow_model]
        )
        for member in s2_members:
            exp = getattr(member, "experiment", None)
            dataset_cfg = getattr(exp, "dataset", None)
            if (
                dataset_cfg is not None
                and str(getattr(dataset_cfg, "audio_feature_type", "")).strip().lower()
                == "mert"
            ):
                _add_suffix(getattr(dataset_cfg, "mert_file_suffix", None))
                _add_suffix(getattr(dataset_cfg, "secondary_mert_file_suffix", None))
            else:
                for attr in (
                    "mert_cache_suffix",
                    "secondary_mert_cache_suffix",
                    "tertiary_mert_cache_suffix",
                ):
                    _add_suffix(getattr(member, attr, None))

    if kind_planner_path:
        backbones.add(ssl_features.SSL_BACKBONE_MUQ)
    return backbones


def _preload_runtime_backbones(
    *,
    preset: Any,
    device: Any,
    onset_model: Any,
    arrow_model: Any,
    kind_planner_path: str | None = None,
) -> list[str]:
    """Preload Beat This!, Stage-2A, HDemucs, and required SSL backbones once per container."""
    beat_this_model = importlib.import_module(
        "stepcovnet.beat_tracking.beat_this.model"
    )
    presets = importlib.import_module("stepcovnet.generator.presets")
    stems48 = importlib.import_module("stepcovnet.slot48.stems48")
    audio_cache = importlib.import_module("stepcovnet.stage1.inference.audio_cache")
    kind_planner = importlib.import_module("stepcovnet.stage2.kind_planner")
    ssl_features = importlib.import_module("stepcovnet.ssl.features")

    preloaded: list[str] = []
    dev_str = str(device)

    beat_this_model.load_beat_this_model(device=device)
    preloaded.append("beat_this")

    kp_needs_stems = False
    if kind_planner_path:
        kind_planner.load_kind_planner(kind_planner_path, device)
        preloaded.append("stage2a")
        kp_needs_stems = bool(
            kind_planner.kind_planner_requires_stems48(kind_planner_path)
        )

    caps = set(presets.infer_preset_capabilities(preset))
    needs_hdemucs = (
        kp_needs_stems
        or "stems48_44k" in caps
        or "drum_local_sim" in caps
        or bool(audio_cache.needs_stems48_transient(onset_model))
        or bool(audio_cache.needs_stems48_44k_transient(onset_model))
    )
    if needs_hdemucs:
        stems48.preload_hdemucs(device)
        preloaded.append("hdemucs")

    ssl_backbones = _collect_required_ssl_backbones(
        onset_model=onset_model,
        arrow_model=arrow_model,
        kind_planner_path=kind_planner_path,
    )
    if ssl_features.SSL_BACKBONE_MUQ in ssl_backbones:
        ssl_features.load_muq_model(ssl_features.MUQ_MODEL_ID, dev_str)
        preloaded.append("muq")
    if ssl_features.SSL_BACKBONE_OMAR_RQ in ssl_backbones:
        ssl_features.load_omar_rq_model(ssl_features.OMAR_RQ_MODEL_ID, dev_str)
        preloaded.append("omar_rq")
    if ssl_features.SSL_BACKBONE_MERT in ssl_backbones:
        ssl_features.load_mert_model(ssl_features.DEFAULT_MERT_MODEL, dev_str)
        preloaded.append("mert")
    return preloaded


def _resolve_upload_audio_path(
    audio_rel_path: str,
    *,
    uploads_root: pathlib.Path = UPLOADS_MOUNT_DIR,
) -> pathlib.Path:
    """Resolve ``audio_rel_path`` strictly inside ``<uploads_root>/tmp_uploads``."""
    allowed_dir = (uploads_root / "tmp_uploads").resolve()
    raw = pathlib.Path(audio_rel_path)
    if raw.is_absolute():
        raise validation.UserValidationError("Invalid uploaded audio path.")
    resolved = (uploads_root / raw).resolve()
    if resolved == allowed_dir or not resolved.is_relative_to(allowed_dir):
        raise validation.UserValidationError("Invalid uploaded audio path.")
    return resolved


def _backfill_output_metadata(
    output_data: Any,
    meta: Any,
    *,
    song_title: str,
    fallback_title: str = "",
) -> Any:
    """Restore source tags and cover art onto ``output_data`` after WAV transcode."""
    updates: dict[str, Any] = {}
    meta_title = (
        str(getattr(meta, "title", "") or "").strip() if meta is not None else ""
    )
    if not song_title.strip():
        if meta_title:
            updates["title"] = meta_title
        elif fallback_title.strip():
            updates["title"] = fallback_title.strip()
    if meta is not None:
        for attr in ("subtitle", "artist", "genre"):
            val = str(getattr(meta, attr, "") or "").strip()
            if val and not getattr(output_data, attr, ""):
                updates[attr] = val
        cover_bytes = getattr(meta, "cover_art_bytes", None)
        cover_ext = str(getattr(meta, "cover_art_ext", "") or "").strip()
        if (
            cover_bytes
            and cover_ext
            and not getattr(output_data, "cover_art_bytes", None)
        ):
            updates["cover_art_bytes"] = cover_bytes
            updates["cover_art_ext"] = cover_ext
    if not updates:
        return output_data
    if dataclasses.is_dataclass(output_data) and not isinstance(output_data, type):
        return dataclasses.replace(output_data, **updates)
    for key, val in updates.items():
        setattr(output_data, key, val)
    return output_data


def _classify_generation_error(exc: Exception) -> Exception:
    """Map worker exceptions to picklable ``UserValidationError`` or stdlib ``RuntimeError``.

    Modal's lightweight CPU ``web_ingress`` image intentionally omits GPU/audio
    libraries such as ``soundfile`` and ``torch``, so re-raising third-party
    exception types directly across the RPC boundary triggers
    ``ModuleNotFoundError`` during unpickling. Converting here preserves clean
    user-facing validation messages and guarantees stdlib picklability.
    """
    if isinstance(exc, validation.UserValidationError):
        return validation.UserValidationError(str(exc))
    msg = str(exc)
    lower = msg.lower()
    if "audio is too short" in lower:
        return validation.UserValidationError(
            "Audio clip is too short to chart. Upload a longer audio clip."
        )
    if "audio file is empty" in lower or "empty decoded audio" in lower:
        return validation.UserValidationError(
            "Uploaded audio file contains no playable sound."
        )
    if "failed to predict any onsets" in lower:
        return validation.UserValidationError(
            "Could not detect enough rhythmic notes in this audio clip. "
            "Try a louder or longer recording."
        )
    exc_mod = type(exc).__module__.lower()
    if (
        "format not recognised" in lower
        or "unable to decode audio" in lower
        or "ffmpeg failed to decode" in lower
        or "soundfile" in exc_mod
        or "audioread" in exc_mod
    ):
        return validation.UserValidationError(
            "Unable to decode this audio file. Try converting it to MP3 or WAV "
            "and uploading again."
        )
    return RuntimeError(f"{type(exc).__name__}: {msg}")


def _count_files(root: pathlib.Path) -> int:
    if not root.is_dir():
        return 0
    return sum(1 for p in root.rglob("*") if p.is_file())


def _write_upload_file(target: pathlib.Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def _build_ingress_app(
    *,
    fastapi_mod: Any,
    commit_volume_aio: Any,
    spawn_job_aio: Any,
    lookup_call: Any,
    uploads_root: pathlib.Path = UPLOADS_MOUNT_DIR,
) -> Any:
    """Build the FastAPI CPU ingress app with real ``FastAPIRequest`` injection."""
    api = fastapi_mod.FastAPI(title="StepCOVNet Ingress")

    def _require_auth(request: FastAPIRequest) -> None:
        expected = _resolve_modal_secret()
        if not validation.verify_bearer_header(
            request.headers.get("authorization"), expected
        ):
            raise fastapi_mod.HTTPException(status_code=401, detail="Unauthorized")

    @api.post("/jobs")
    async def create_job(request: FastAPIRequest) -> dict[str, str]:
        _require_auth(request)
        chunks = bytearray()
        async for chunk in request.stream():
            if len(chunks) + len(chunk) > validation.MAX_AUDIO_BYTES:
                raise fastapi_mod.HTTPException(
                    status_code=413, detail="Audio file exceeds 25 MB limit."
                )
            chunks.extend(chunk)
        payload = bytes(chunks)

        try:
            ext = validation.validate_audio_payload(payload)
        except ValueError as exc:
            raise fastapi_mod.HTTPException(status_code=400, detail=str(exc)) from exc

        raw_header = unquote(
            request.headers.get("x-audio-filename", f"song{ext}")
        ).replace("\\", "/")
        candidate_name = pathlib.Path(raw_header).name.strip()[:120]
        raw_name = (
            candidate_name
            if candidate_name and candidate_name not in {".", ".."}
            else f"song{ext}"
        )
        safe_title = unquote(
            request.headers.get("x-song-title", pathlib.Path(raw_name).stem)
        ).strip()[:80]

        temp_name = f"{uuid.uuid4().hex}{ext}"
        rel_path = f"tmp_uploads/{temp_name}"
        target = uploads_root / rel_path
        await asyncio.to_thread(_write_upload_file, target, payload)
        try:
            await commit_volume_aio()
        except Exception as exc:
            try:
                await asyncio.to_thread(target.unlink, True)
            except Exception as cleanup_exc:
                LOGGER.warning(
                    "Failed to unlink local upload %s after commit error: %s",
                    temp_name,
                    cleanup_exc,
                )
            LOGGER.exception("Failed to commit ephemeral upload to Modal Volume")
            raise fastapi_mod.HTTPException(
                status_code=503, detail="Unable to queue generation job."
            ) from exc

        try:
            call = await spawn_job_aio(rel_path, safe_title, raw_name)
        except Exception as exc:
            try:
                await asyncio.to_thread(target.unlink, True)
                await commit_volume_aio()
            except Exception as cleanup_exc:
                LOGGER.warning(
                    "Failed to clean up ephemeral upload %s after spawn error: %s",
                    temp_name,
                    cleanup_exc,
                )
            LOGGER.exception("Failed to spawn GPU job")
            raise fastapi_mod.HTTPException(
                status_code=503, detail="Unable to queue generation job."
            ) from exc
        return {"job_id": call.object_id, "status": "queued"}

    @api.get("/jobs/{job_id}")
    async def poll_job(job_id: str, request: FastAPIRequest) -> dict[str, Any]:
        _require_auth(request)
        if not SAFE_JOB_ID_RE.fullmatch(job_id):
            raise fastapi_mod.HTTPException(status_code=400, detail="Invalid job ID.")
        try:
            call = lookup_call(job_id)
        except Exception as exc:
            raise fastapi_mod.HTTPException(
                status_code=400, detail="Invalid job ID."
            ) from exc
        try:
            result = await call.get.aio(timeout=0)
            return {"status": "completed", **result}
        except TimeoutError:
            return {"status": "running", "stage": 2}
        except validation.UserValidationError as exc:
            return {"status": "failed", "error": str(exc)}
        except Exception:
            LOGGER.exception("Chart generation job failed (job_id=%s)", job_id)
            return {
                "status": "failed",
                "error": "Chart generation failed. Please try another audio file.",
            }

    return api


_MODAL_OBJECTS = _create_modal_objects()

if _MODAL_OBJECTS is not None and _MODAL is not None:
    modal_sdk: Any = _MODAL
    app, weights_vol, uploads_vol, api_secret, (cpu_image, gpu_image) = _MODAL_OBJECTS

    @app.cls(
        image=gpu_image,
        gpu=list(GPU_FALLBACK_ORDER),
        volumes={
            str(WEIGHTS_MOUNT_DIR): weights_vol,
            str(UPLOADS_MOUNT_DIR): uploads_vol,
        },
        timeout=300,
        scaledown_window=SCALEDOWN_WINDOW_SECONDS,
        max_containers=2,
    )
    class ChartGenerator:
        """GPU worker with in-process preloaded ``fast`` preset models."""

        @modal_sdk.enter()
        def load_models(self) -> None:
            runtime = importlib.import_module("stepcovnet.runtime")
            preset_loading = importlib.import_module(
                "stepcovnet.generator.preset_loading"
            )
            presets = importlib.import_module("stepcovnet.generator.presets")

            os.chdir("/app")
            # Fresh Modal containers already mount the latest committed /weights
            # snapshot; never call weights_vol.reload() here because torch/triton/hf
            # imports may hold open descriptors under /weights and trigger ConflictError.
            self.device = runtime.resolve_device("cuda")
            self.preset = _sync_and_load_fast_preset(
                bundled_presets_dir=pathlib.Path("/app/configs/generation"),
                weights_root=WEIGHTS_MOUNT_DIR,
            )
            self.onset_model = preset_loading.load_preset_stage1_model(
                self.preset,
                device=self.device,
                base_dir=WEIGHTS_MOUNT_DIR,
                verify_sha256=True,
            )
            self.arrow_model = preset_loading.load_preset_stage2_model(
                self.preset,
                device=self.device,
                base_dir=WEIGHTS_MOUNT_DIR,
                verify_sha256=True,
            )
            # Match pipeline_pack/pipeline canonical parameter device (`cuda:0` vs
            # `cuda`) so Beat This! and HDemucs caches hit on the first request.
            arrow_models = importlib.import_module("stepcovnet.generator.arrow_models")
            preload_device = arrow_models.model_device(self.onset_model)
            self.gen_kwargs = preset_loading.preset_generate_kwargs(self.preset)
            kp_rel = self.gen_kwargs.get("selection_kind_planner_path")
            kp_resolved: str | None = None
            if kp_rel:
                kp_resolved = str(
                    presets.resolve_checkpoint_path(
                        str(kp_rel), base_dir=WEIGHTS_MOUNT_DIR
                    )
                )
                self.gen_kwargs["selection_kind_planner_path"] = kp_resolved
            _preload_runtime_backbones(
                preset=self.preset,
                device=preload_device,
                onset_model=self.onset_model,
                arrow_model=self.arrow_model,
                kind_planner_path=kp_resolved,
            )
            self._triton_cache_dir = WEIGHTS_MOUNT_DIR / "triton_cache"
            self._triton_cache_files = _count_files(self._triton_cache_dir)
            self._triton_cache_committed = False
            try:
                weights_vol.commit()
            except Exception as commit_exc:
                LOGGER.warning(
                    "Non-fatal weights volume commit error on startup: %s", commit_exc
                )

        @modal_sdk.method()
        def generate(
            self,
            audio_rel_path: str,
            song_title: str,
            original_filename: str,
        ) -> dict[str, Any]:
            audio_io = importlib.import_module("stepcovnet.core.audio_io")
            audio_metadata = importlib.import_module("stepcovnet.core.audio_metadata")
            generator = importlib.import_module("stepcovnet.generator")

            audio_path = _resolve_upload_audio_path(audio_rel_path)
            reloaded = False
            mapped_exc: Exception | None = None
            payload: dict[str, Any] | None = None
            try:
                uploads_vol.reload()
                reloaded = True
                if not audio_path.is_file():
                    raise validation.UserValidationError(
                        "Uploaded audio missing on worker."
                    )
                try:
                    duration_sec = validation.probe_audio_duration(audio_path)
                except ValueError as exc:
                    raise validation.UserValidationError(str(exc)) from None
                if duration_sec > validation.MAX_DURATION_SECONDS:
                    raise validation.UserValidationError(
                        f"Song duration ({duration_sec:.1f}s) exceeds "
                        f"{int(validation.MAX_DURATION_SECONDS)}s limit."
                    )

                with tempfile.TemporaryDirectory(
                    prefix="stepcovnet_decode_"
                ) as decode_tmp:
                    work_audio_path = audio_io.transcode_to_wav_if_needed(
                        audio_path,
                        pathlib.Path(decode_tmp) / "decoded.wav",
                    )
                    output_data = generator.generate_output_data(
                        audio_path=str(work_audio_path),
                        song_title=song_title,
                        onset_model=self.onset_model,
                        arrow_model=self.arrow_model,
                        all_difficulties=True,
                        use_mert_cache=False,
                        **self.gen_kwargs,
                    )
                    if work_audio_path != audio_path:
                        source_meta = audio_metadata.read_audio_metadata(audio_path)
                        output_data = _backfill_output_metadata(
                            output_data,
                            source_meta,
                            song_title=song_title,
                            fallback_title=pathlib.Path(original_filename).stem,
                        )
                    payload = _export_web_payload(
                        output_data=output_data,
                        audio_path=work_audio_path,
                        song_title=song_title,
                        original_filename=original_filename,
                        duration_sec=float(duration_sec),
                        preset_version=self.preset.version,
                    )
                if not self._triton_cache_committed:
                    self._triton_cache_committed = True
                    try:
                        cur_count = _count_files(self._triton_cache_dir)
                        if cur_count > self._triton_cache_files:
                            self._triton_cache_files = cur_count
                            weights_vol.commit()
                    except Exception as cache_exc:
                        LOGGER.warning(
                            "Failed to commit Triton kernel cache: %s", cache_exc
                        )
            except validation.UserValidationError as exc:
                mapped_exc = validation.UserValidationError(str(exc))
            except Exception as exc:
                LOGGER.exception("Chart generation error for %s", original_filename)
                mapped_exc = _classify_generation_error(exc)
            finally:
                if reloaded:
                    try:
                        audio_path.unlink(missing_ok=True)
                        validation.sweep_expired_temp_uploads(TEMP_UPLOADS_DIR)
                        uploads_vol.commit()
                    except Exception as cleanup_exc:
                        LOGGER.warning(
                            "Failed to clean up ephemeral upload %s: %s",
                            audio_path.name,
                            cleanup_exc,
                        )
            if mapped_exc is not None:
                mapped_exc.__cause__ = None
                mapped_exc.__context__ = None
                raise mapped_exc
            assert payload is not None
            return payload

    @app.function(
        image=cpu_image,
        volumes={str(UPLOADS_MOUNT_DIR): uploads_vol},
        secrets=[api_secret],
        timeout=60,
    )
    @modal_sdk.asgi_app()
    def web_ingress() -> Any:
        return _build_ingress_app(
            fastapi_mod=importlib.import_module("fastapi"),
            commit_volume_aio=uploads_vol.commit.aio,
            spawn_job_aio=ChartGenerator().generate.spawn.aio,
            lookup_call=modal_sdk.FunctionCall.from_id,
        )
