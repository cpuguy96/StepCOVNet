"""Desktop Studio persisted preferences, settings schema, and defaults."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import typing

from stepcovnet.core import pretrained
from stepcovnet.desktop import accel as desktop_accel
from stepcovnet.desktop import sm as desktop_sm
from stepcovnet.generator import preset_loading, presets

PREFS_FILENAME = "desktop_prefs.json"
ALL_DIFFICULTIES: tuple[str, ...] = (
    "Beginner",
    "Easy",
    "Medium",
    "Hard",
    "Challenge",
)


def normalize_difficulties(raw: typing.Any) -> list[str]:
    """Normalize a difficulty selection into canonical order, never empty."""
    if not isinstance(raw, (list, tuple)):
        return list(ALL_DIFFICULTIES)
    wanted = {str(item).strip().lower() for item in raw if str(item).strip()}
    selected = [name for name in ALL_DIFFICULTIES if name.lower() in wanted]
    return selected if selected else list(ALL_DIFFICULTIES)


def normalize_run_mode(
    raw: typing.Any, *, offline_installed: bool | None = None
) -> str:
    """Normalize ``run_mode`` to ``"online"`` or ``"offline"``.

    When unset or invalid, defaults to ``"offline"`` if the local ML engine is
    installed and ``"online"`` in thin Online-only desktop installs.
    """
    cleaned = str(raw or "").strip().lower()
    if cleaned in {"online", "offline"}:
        return cleaned
    installed = (
        desktop_accel.is_offline_engine_installed()
        if offline_installed is None
        else bool(offline_installed)
    )
    return "offline" if installed else "online"


def select_default_preset() -> str:
    """Choose the best initial preset preferring locally ready checkpoints.

    Returns:
        ``"fast"`` if available locally, else ``"champion"`` if ready, else
        ``"default"``.
    """
    available = presets.list_presets()
    for candidate in ("fast", "champion"):
        if candidate in available and preset_loading.preset_checkpoints_available(
            candidate
        ):
            return candidate
    if "fast" in available:
        return "fast"
    return "default"


@dataclasses.dataclass
class DesktopSettings:
    """Generation settings persisted inside :class:`DesktopPrefs`.

    Attributes:
        preset: Active preset key (``"fast"``, ``"champion"``, or ``"custom"``).
        run_mode: Generation execution mode (``"online"`` or ``"offline"``).
        difficulties: Selected StepMania difficulties in canonical order.
        export_song_folder: Whether to export a playable StepMania song folder.
        force_cpu: Force CPU inference even when CUDA/MPS is present.
        onset_model_path: Optional custom onset ``.pt`` checkpoint path.
        arrow_model_path: Optional custom arrow ``.pt`` checkpoint path.
        bpm: Optional explicit BPM override.
    """

    preset: str = "fast"
    run_mode: str = dataclasses.field(default_factory=lambda: normalize_run_mode(""))
    difficulties: list[str] = dataclasses.field(
        default_factory=lambda: list(ALL_DIFFICULTIES)
    )
    export_song_folder: bool = True
    force_cpu: bool = False
    onset_model_path: str = ""
    arrow_model_path: str = ""
    bpm: int | None = None

    def to_dict(self) -> dict[str, typing.Any]:
        """Serialize settings into a JSON-compatible dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, typing.Any] | None) -> DesktopSettings:
        """Build settings from a partial mapping, clamping unknown values."""
        data = raw or {}
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        kwargs: dict[str, typing.Any] = {}
        for key in valid_fields:
            if key not in data:
                continue
            val = data[key]
            if key == "bpm":
                if val in (None, ""):
                    kwargs[key] = None
                else:
                    try:
                        parsed = int(val)
                        kwargs[key] = parsed if 1 <= parsed <= 9999 else None
                    except (TypeError, ValueError):
                        kwargs[key] = None
            elif key == "difficulties":
                kwargs[key] = normalize_difficulties(val)
            elif key == "run_mode":
                kwargs[key] = normalize_run_mode(val)
            elif key in {"export_song_folder", "force_cpu"}:
                kwargs[key] = bool(val)
            else:
                kwargs[key] = "" if val is None else str(val).strip()
        return cls(**kwargs)


@dataclasses.dataclass
class DesktopPrefs:
    """Persisted Desktop Studio preferences stored under ``<cache_dir>``.

    Attributes:
        remember_output_folder: Opt-in flag to remember the chosen output folder
            (defaults to ``False`` — output folder is never auto-guessed).
        saved_output_dir: User-chosen output directory saved only when
            ``remember_output_folder`` is ``True`` (defaults to ``""``).
        walkthrough_completed: Whether the 3-step Get Started walkthrough was
            completed or skipped.
        pending_offline_preset: Optional preset queued for automatic offline
            download after an engine install restart.
        window_width: Remembered window width in pixels.
        window_height: Remembered window height in pixels.
        window_x: Optional remembered window X coordinate.
        window_y: Optional remembered window Y coordinate.
        settings: Nested :class:`DesktopSettings` defaults.
    """

    remember_output_folder: bool = False
    saved_output_dir: str = ""
    walkthrough_completed: bool = False
    pending_offline_preset: str = ""
    window_width: int = 1240
    window_height: int = 800
    window_x: int | None = None
    window_y: int | None = None
    settings: DesktopSettings = dataclasses.field(default_factory=DesktopSettings)

    def to_dict(self) -> dict[str, typing.Any]:
        """Serialize preferences into a JSON-compatible dictionary."""
        return {
            "remember_output_folder": self.remember_output_folder,
            "saved_output_dir": (
                self.saved_output_dir if self.remember_output_folder else ""
            ),
            "walkthrough_completed": self.walkthrough_completed,
            "pending_offline_preset": self.pending_offline_preset,
            "window_width": int(self.window_width),
            "window_height": int(self.window_height),
            "window_x": self.window_x,
            "window_y": self.window_y,
            "settings": {**self.settings.to_dict(), "bpm": None},
        }

    @classmethod
    def from_dict(cls, raw: dict[str, typing.Any] | None) -> DesktopPrefs:
        """Build :class:`DesktopPrefs` safely from a JSON dictionary."""
        data = raw or {}
        remember = bool(data.get("remember_output_folder", False))
        saved_dir = str(data.get("saved_output_dir") or "").strip() if remember else ""
        walkthrough = bool(data.get("walkthrough_completed", False))
        raw_pending = str(data.get("pending_offline_preset") or "").strip().lower()
        pending_preset = raw_pending if raw_pending in {"fast", "champion"} else ""
        try:
            width = max(940, int(data.get("window_width", 1240)))
        except (TypeError, ValueError):
            width = 1240
        try:
            height = max(640, int(data.get("window_height", 800)))
        except (TypeError, ValueError):
            height = 800
        raw_x = data.get("window_x")
        raw_y = data.get("window_y")
        win_x = (
            int(raw_x)
            if isinstance(raw_x, int) and not isinstance(raw_x, bool)
            else None
        )
        win_y = (
            int(raw_y)
            if isinstance(raw_y, int) and not isinstance(raw_y, bool)
            else None
        )
        settings = DesktopSettings.from_dict(
            data.get("settings") if isinstance(data.get("settings"), dict) else None
        )
        return cls(
            remember_output_folder=remember,
            saved_output_dir=saved_dir,
            walkthrough_completed=walkthrough,
            pending_offline_preset=pending_preset,
            window_width=width,
            window_height=height,
            window_x=win_x,
            window_y=win_y,
            settings=settings,
        )


def _prefs_path(cache_dir: pathlib.Path | None = None) -> pathlib.Path:
    """Return path to ``desktop_prefs.json``."""
    base = cache_dir if cache_dir is not None else pretrained.get_default_cache_dir()
    return base / PREFS_FILENAME


def load_prefs(cache_dir: pathlib.Path | None = None) -> DesktopPrefs:
    """Load :class:`DesktopPrefs` from disk, returning safe defaults if missing.

    Args:
        cache_dir: Optional cache directory override.

    Returns:
        Loaded or default :class:`DesktopPrefs` instance.
    """
    path = _prefs_path(cache_dir)
    if not path.is_file():
        return DesktopPrefs()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DesktopPrefs()
    prefs = DesktopPrefs.from_dict(raw if isinstance(raw, dict) else None)
    # BPM override is strictly per-song and must never stick across launches.
    prefs.settings.bpm = None
    return prefs


def save_prefs(
    prefs: DesktopPrefs,
    cache_dir: pathlib.Path | None = None,
) -> pathlib.Path:
    """Persist ``prefs`` atomically to ``desktop_prefs.json``.

    Args:
        prefs: Preferences object to save.
        cache_dir: Optional cache directory override.

    Returns:
        Path to the saved JSON file.
    """
    path = _prefs_path(cache_dir)
    desktop_sm.atomic_write_text(path, json.dumps(prefs.to_dict(), indent=2) + "\n")
    return path


__all__ = [
    "ALL_DIFFICULTIES",
    "DesktopPrefs",
    "DesktopSettings",
    "PREFS_FILENAME",
    "load_prefs",
    "normalize_difficulties",
    "normalize_run_mode",
    "save_prefs",
    "select_default_preset",
]
