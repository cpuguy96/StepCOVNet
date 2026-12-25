"""Modal two-tier serverless backend for stepcov.net (CPU FastAPI ingress + L4 GPU worker).

Architecture:
- Lightweight CPU FastAPI ingress authenticates ``Authorization: Bearer <MODAL_API_SECRET>``,
  stream-enforces ``<= 25 MB`` size, validates audio magic bytes, writes ephemeral audio
  onto the mounted Modal Volume under ``/weights/tmp_uploads/<job_id><ext>``, spawns
  the L4 GPU worker asynchronously, and returns ``{"job_id": ...}`` in < 2 seconds.
- Preloaded L4 GPU worker (``ChartGenerator``) loads the ``fast`` preset Stage-1,
  Stage-2, and Stage-2a models once per container lifecycle via ``@modal.enter()`` using
  ``stepcovnet.generator.preset_loading`` (with bundled ``configs/stage1`` so
  ``hold_event_end_active_loss_weight`` stays active), runs ``generate_output_data``
  in-process with ``use_mert_cache=False``, unlinks ephemeral audio in ``finally:``,
  and returns the ``.sm`` text + timing summary.
"""

from __future__ import annotations

import base64
import importlib
import logging
import os
import pathlib
import tempfile
import uuid
from typing import Any
from urllib.parse import unquote

from deploy.modal import validation

LOGGER = logging.getLogger(__name__)

WEIGHTS_MOUNT_DIR = pathlib.Path("/weights")
TEMP_UPLOADS_DIR = WEIGHTS_MOUNT_DIR / "tmp_uploads"
VOLUME_NAME = "stepcovnet-fast-weights"
SECRET_NAME = "stepcovnet-api-secret"
PRESET_NAME = "fast"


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


def _create_modal_objects() -> tuple[Any, Any, Any, tuple[Any, Any]] | None:
    if _MODAL is None:
        return None

    app = _MODAL.App("stepcovnet-live-studio")
    weights_vol = _MODAL.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    api_secret = _MODAL.Secret.from_name(SECRET_NAME)

    cpu_image = (
        _MODAL.Image.debian_slim(python_version="3.13")
        .pip_install("fastapi>=0.115", "uvicorn>=0.30")
        .add_local_python_source("deploy")
    )

    gpu_image = (
        _MODAL.Image.debian_slim(python_version="3.13")
        .apt_install("ffmpeg", "libsndfile1", "git")
        .pip_install(
            "torch",
            "torchaudio",
            "transformers",
            "muq",
            "omar-rq",
            "fla-core",
            "librosa",
            "scipy",
            "soundfile",
            "matplotlib",
            "gdown",
        )
        .env(
            {
                "HF_HOME": f"{WEIGHTS_MOUNT_DIR}/hf_cache",
                "TORCH_HOME": f"{WEIGHTS_MOUNT_DIR}/torch_cache",
                "STEPCOVNET_MERT_CACHE_DIR": "off",
            }
        )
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

    return app, weights_vol, api_secret, (cpu_image, gpu_image)


_MODAL_OBJECTS = _create_modal_objects()

if _MODAL_OBJECTS is not None and _MODAL is not None:
    modal_sdk: Any = _MODAL
    app, weights_vol, api_secret, (cpu_image, gpu_image) = _MODAL_OBJECTS

    @app.cls(
        image=gpu_image,
        gpu="L4",
        volumes={str(WEIGHTS_MOUNT_DIR): weights_vol},
        timeout=300,
        scaledown_window=120,
        max_containers=2,
    )
    class ChartGenerator:
        """L4 GPU worker with in-process preloaded ``fast`` preset models."""

        @modal_sdk.enter()
        def load_models(self) -> None:
            runtime = importlib.import_module("stepcovnet.runtime")
            preset_loading = importlib.import_module(
                "stepcovnet.generator.preset_loading"
            )
            presets = importlib.import_module("stepcovnet.generator.presets")

            os.chdir("/app")
            self.device = runtime.resolve_device("cuda")
            self.preset = presets.load_preset(
                PRESET_NAME,
                presets_dir=pathlib.Path("/app/configs/generation"),
            )
            self.onset_model = preset_loading.load_preset_stage1_model(
                self.preset,
                device=self.device,
                base_dir=WEIGHTS_MOUNT_DIR,
            )
            self.arrow_model = preset_loading.load_preset_stage2_model(
                self.preset,
                device=self.device,
                base_dir=WEIGHTS_MOUNT_DIR,
            )
            self.gen_kwargs = preset_loading.preset_generate_kwargs(self.preset)
            kp_rel = self.gen_kwargs.get("selection_kind_planner_path")
            if kp_rel:
                self.gen_kwargs["selection_kind_planner_path"] = str(
                    presets.resolve_checkpoint_path(
                        str(kp_rel), base_dir=WEIGHTS_MOUNT_DIR
                    )
                )

        @modal_sdk.method()
        def generate(
            self,
            audio_rel_path: str,
            song_title: str,
            original_filename: str,
        ) -> dict[str, Any]:
            generator = importlib.import_module("stepcovnet.generator")

            weights_vol.reload()
            audio_path = WEIGHTS_MOUNT_DIR / audio_rel_path
            try:
                if not audio_path.is_file():
                    raise validation.UserValidationError(
                        "Uploaded audio missing on worker."
                    )
                try:
                    duration_sec = validation.probe_audio_duration(audio_path)
                except ValueError as exc:
                    raise validation.UserValidationError(str(exc)) from exc
                if duration_sec > validation.MAX_DURATION_SECONDS:
                    raise validation.UserValidationError(
                        f"Song duration ({duration_sec:.1f}s) exceeds "
                        f"{int(validation.MAX_DURATION_SECONDS)}s limit."
                    )

                output_data = generator.generate_output_data(
                    audio_path=str(audio_path),
                    song_title=song_title,
                    onset_model=self.onset_model,
                    arrow_model=self.arrow_model,
                    all_difficulties=True,
                    use_mert_cache=False,
                    **self.gen_kwargs,
                )
                return _export_web_payload(
                    output_data=output_data,
                    audio_path=audio_path,
                    song_title=song_title,
                    original_filename=original_filename,
                    duration_sec=float(duration_sec),
                    preset_version=self.preset.version,
                )
            finally:
                audio_path.unlink(missing_ok=True)
                validation.sweep_expired_temp_uploads(TEMP_UPLOADS_DIR)
                weights_vol.commit()

    @app.function(
        image=cpu_image,
        volumes={str(WEIGHTS_MOUNT_DIR): weights_vol},
        secrets=[api_secret],
        timeout=60,
    )
    @modal_sdk.asgi_app()
    def web_ingress() -> Any:
        fastapi = importlib.import_module("fastapi")
        api = fastapi.FastAPI(title="StepCOVNet Ingress")

        def _require_auth(request: Any) -> None:
            expected = _resolve_modal_secret()
            if not validation.verify_bearer_header(
                request.headers.get("authorization"), expected
            ):
                raise fastapi.HTTPException(status_code=401, detail="Unauthorized")

        @api.post("/jobs")
        async def create_job(request: Any) -> dict[str, str]:
            _require_auth(request)
            chunks = bytearray()
            async for chunk in request.stream():
                if len(chunks) + len(chunk) > validation.MAX_AUDIO_BYTES:
                    raise fastapi.HTTPException(
                        status_code=413, detail="Audio file exceeds 25 MB limit."
                    )
                chunks.extend(chunk)
            payload = bytes(chunks)

            try:
                ext = validation.validate_audio_payload(payload)
            except ValueError as exc:
                raise fastapi.HTTPException(status_code=400, detail=str(exc)) from exc

            TEMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            validation.sweep_expired_temp_uploads(TEMP_UPLOADS_DIR)

            raw_name = (
                pathlib.Path(
                    unquote(request.headers.get("x-audio-filename", f"song{ext}"))
                ).name
                or f"song{ext}"
            )
            safe_title = unquote(
                request.headers.get("x-song-title", pathlib.Path(raw_name).stem)
            ).strip()[:80]

            temp_name = f"{uuid.uuid4().hex}{ext}"
            rel_path = f"tmp_uploads/{temp_name}"
            target = WEIGHTS_MOUNT_DIR / rel_path
            target.write_bytes(payload)
            weights_vol.commit()

            try:
                call = ChartGenerator().generate.spawn(rel_path, safe_title, raw_name)
            except Exception as exc:
                target.unlink(missing_ok=True)
                weights_vol.commit()
                LOGGER.exception("Failed to spawn GPU job")
                raise fastapi.HTTPException(
                    status_code=503, detail="Unable to queue generation job."
                ) from exc
            return {"job_id": call.object_id, "status": "queued"}

        @api.get("/jobs/{job_id}")
        async def poll_job(job_id: str, request: Any) -> dict[str, Any]:
            _require_auth(request)
            try:
                call = modal_sdk.FunctionCall.from_id(job_id)
            except Exception as exc:
                raise fastapi.HTTPException(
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
