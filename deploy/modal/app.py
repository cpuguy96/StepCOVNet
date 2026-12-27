"""Modal two-tier serverless backend for stepcov.net (CPU FastAPI ingress + L4 GPU worker).

Architecture:
- Lightweight CPU FastAPI ingress authenticates ``Authorization: Bearer <MODAL_API_SECRET>``,
  stream-enforces ``<= 25 MB`` size, validates audio magic bytes, writes ephemeral audio
  onto the mounted Modal Volume under ``/weights/tmp_uploads/<job_id><ext>``, spawns
  the L4 GPU worker asynchronously, and returns ``{"job_id": ...}`` in < 2 seconds.
- Preloaded L4 GPU worker (``ChartGenerator``) syncs compatible newer ``fast`` preset
  manifests + SHA-256-verified checkpoints into the Modal Volume from GitHub Releases
  (failing safe to bundled ``/app/configs/generation/fast.json``), preloads Stage-1,
  Stage-2, Stage-2A, built-in pure-PyTorch Beat This!, HDemucs, and required SSL
  backbones once per container lifecycle via ``@modal.enter()`` (committing downloaded
  caches to the volume), runs ``generate_output_data`` in-process with
  ``use_mert_cache=False``, unlinks ephemeral audio in ``finally:``, and returns the
  ``.sm`` text + pack art + timing summary.
"""

from __future__ import annotations

import base64
import http.client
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
PRESET_OVERLAY_DIR = WEIGHTS_MOUNT_DIR / "presets"
VOLUME_NAME = "stepcovnet-fast-weights"
SECRET_NAME = "stepcovnet-api-secret"
PRESET_NAME = "fast"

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
# DeltaNet kernels on L4) and ``matplotlib``. Beat This! is built directly into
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
        .apt_install(*GPU_APT_PACKAGES)
        .pip_install(*GPU_PIP_PACKAGES)
        .env(
            {
                "HF_HOME": f"{WEIGHTS_MOUNT_DIR}/hf_cache",
                "TORCH_HOME": f"{WEIGHTS_MOUNT_DIR}/torch_cache",
                "STEPCOVNET_MERT_CACHE_DIR": "off",
                "STEPCOVNET_PRESETS_DIR": "/app/configs/generation",
                "MPLCONFIGDIR": "/tmp/matplotlib",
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
            weights_vol.reload()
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
            weights_vol.commit()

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
