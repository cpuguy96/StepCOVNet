"""Tkinter UI application for generating StepMania charts from audio files."""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import multiprocessing
import os
import pathlib
import queue
import sys
import threading
import tkinter as tk
import typing
from tkinter import filedialog, messagebox

from stepcovnet import beat_tracking, generator
from stepcovnet.core import audio_metadata, pretrained
from stepcovnet.generator import preset_loading, ui_runner
from stepcovnet.generator import presets as generator_presets
from stepcovnet.stage1 import inference as stage1_inference

__all__ = [
    "AUDIO_TYPES",
    "MODEL_TYPES",
    "TXT_TYPES",
    "main",
    "select_initial_preset",
]

AUDIO_TYPES = [
    ("Audio files", "*.mp3 *.wav *.ogg *.flac"),
    ("All files", "*.*"),
]
MODEL_TYPES = [
    ("PyTorch models", "*.pt"),
    ("All files", "*.*"),
]
TXT_TYPES = [
    ("Text files", "*.txt"),
    ("StepMania simfiles", "*.sm"),
    ("All files", "*.*"),
]

_validate_inputs = ui_runner.validate_inputs
_validate_advanced_options = ui_runner.validate_advanced_options


def _run_generation(
    audio_path: str,
    song_title: str,
    bpm: int | None,
    onset_model_path: str | None,
    arrow_model_path: str | None,
    output_path: str,
    use_post_processing: bool,
    result_queue: queue.Queue,
    *,
    beat_tracker: str = beat_tracking.TRACKER_AUTO,
    snap_beats: bool = True,
    target_density: float = 2.0,
    threshold: float = 0.5,
    roll_threshold: float = 0.5,
    all_difficulties: bool = False,
    export_song_folder: bool = False,
    intro_notes: bool = False,
    intro_holds: bool = False,
    preset: str | None = None,
) -> None:
    """Load models, run generator, and write output onto ``result_queue``.

    Args:
        audio_path: Input audio file path.
        song_title: Song title metadata.
        bpm: Explicit BPM override or ``None`` for estimation.
        onset_model_path: Onset checkpoint path or ``None`` for default.
        arrow_model_path: Arrow checkpoint path or ``None`` for default.
        output_path: Destination chart file or export directory path.
        use_post_processing: Whether to enable legacy peak-picking post-processing.
        result_queue: Queue receiving ``("generation", success, value)`` status tuples.
        beat_tracker: Beat tracker backend identifier.
        snap_beats: Whether to align beats to audio transients.
        target_density: Target steps per beat for ITGPT placement.
        threshold: Onset probability cutoff.
        roll_threshold: Roll promotion probability threshold in ``[0, 1]``
            (or ``> 1`` to disable rolls).
        all_difficulties: Whether to generate a full 5-difficulty pack.
        export_song_folder: Whether to copy audio alongside a ``.sm`` folder.
        preset: Optional generation preset name or manifest JSON path.
    """
    ui_runner.run_generation(
        audio_path,
        song_title,
        bpm,
        onset_model_path,
        arrow_model_path,
        output_path,
        use_post_processing,
        result_queue,
        beat_tracker=beat_tracker,
        snap_beats=snap_beats,
        target_density=target_density,
        threshold=threshold,
        roll_threshold=roll_threshold,
        all_difficulties=all_difficulties,
        export_song_folder=export_song_folder,
        intro_notes=intro_notes,
        intro_holds=intro_holds,
        preset=preset,
        pretrained_mod=pretrained,
        beat_tracking_mod=stage1_inference,
        generator_mod=generator,
    )


def select_initial_preset(
    available_presets: list[str],
    default_preset: str,
) -> str:
    """Select the initial GUI preset preferring locally available checkpoints.

    Checks ``default_preset``, then ``"fast"`` (the standard portable desktop
    bundle), then any remaining presets before falling back to ``"custom"``.

    Args:
        available_presets: Sorted preset names discovered in ``configs/generation``.
        default_preset: Active default preset name from ``default.json``.

    Returns:
        Preset name whose checkpoints are available locally, or ``"custom"``.
    """
    candidates: list[str] = []
    for name in (default_preset, "fast", *available_presets):
        if name in available_presets and name not in candidates:
            candidates.append(name)
    for name in candidates:
        if preset_loading.preset_checkpoints_available(name):
            return name
    return generator_presets.CUSTOM_PRESET_NAME


class _GeneratorApp:
    """Application UI and callbacks for the generator window.

    Attributes:
        root: The root Tk window.
        result_queue: Queue for passing generation results back (e.g. to tests).
        audio_path_var: StringVar for the audio file path.
        song_title_var: StringVar for the song title.
        bpm_var: StringVar for BPM (optional).
        preset_var: StringVar for selected generation model preset name.
        preset_summary_var: StringVar displaying the active preset summary.
        onset_model_var: StringVar for onset model path.
        arrow_model_var: StringVar for arrow model path.
        output_path_var: StringVar for output .txt or .sm path.
        use_post_processing_var: BooleanVar for post-processing toggle.
        beat_tracker_var: StringVar for beat tracker backend (auto/beat_this/librosa).
        snap_beats_var: BooleanVar for onset-transient beat snapping toggle.
        all_difficulties_var: BooleanVar for generating a 5-difficulty pack.
        export_song_folder_var: BooleanVar for exporting a playable StepMania song folder.
        target_density_var: StringVar for ITGPT target density (steps/beat).
        threshold_var: StringVar for onset probability threshold.
        status_var: StringVar for status text.
        canvas: Canvas used for the scrollable form area.
        run_btn: Generate chart button.
        status_label: Label showing status_var.
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("StepCOVNet Generator")
        self._icon_photo: tk.PhotoImage | None = None
        self._apply_window_icon(root)
        root.minsize(400, 320)
        root.geometry("480x690")
        root.resizable(True, True)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._closing = False
        self._poll_after_id = None
        self.result_queue = queue.Queue()

        self.audio_path_var = tk.StringVar()
        self.song_title_var = tk.StringVar()
        self.bpm_var = tk.StringVar()
        available_presets = generator_presets.list_presets()
        default_preset = generator_presets.get_default_preset_name()
        initial_preset = select_initial_preset(available_presets, default_preset)
        self._preset_options = [
            generator_presets.CUSTOM_PRESET_NAME,
            *available_presets,
        ]
        self.preset_var = tk.StringVar(value=initial_preset)
        self.preset_summary_var = tk.StringVar(value="")
        self.onset_model_var = tk.StringVar()
        self.arrow_model_var = tk.StringVar()
        self.output_path_var = tk.StringVar()
        self.use_post_processing_var = tk.BooleanVar(value=False)
        self.beat_tracker_var = tk.StringVar(value=beat_tracking.TRACKER_AUTO)
        self.snap_beats_var = tk.BooleanVar(value=True)
        self.all_difficulties_var = tk.BooleanVar(value=False)
        self.export_song_folder_var = tk.BooleanVar(value=False)
        self.intro_notes_var = tk.BooleanVar(value=False)
        self.intro_holds_var = tk.BooleanVar(value=False)
        self.target_density_var = tk.StringVar(value="2.0")
        self.threshold_var = tk.StringVar(value="0.5")
        self.roll_threshold_var = tk.StringVar(value="0.5")
        self.status_var = tk.StringVar(value="")

        outer = tk.Frame(root, padx=12, pady=12)
        outer.pack(fill=tk.BOTH, expand=True)

        bottom_frame = tk.Frame(outer)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(12, 0))

        scroll_area = tk.Frame(outer)
        scroll_area.pack(fill=tk.BOTH, expand=True)
        scroll_area.rowconfigure(0, weight=1)
        scroll_area.columnconfigure(0, weight=1, minsize=80)
        scroll_area.columnconfigure(1, weight=0, minsize=16)

        self.canvas = tk.Canvas(scroll_area, highlightthickness=0)
        scrollbar = tk.Scrollbar(
            scroll_area, orient=tk.VERTICAL, command=self.canvas.yview, width=16
        )
        scrollable_frame = tk.Frame(self.canvas)
        scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self._canvas_window = self.canvas.create_window(
            (0, 0), window=scrollable_frame, anchor=tk.NW
        )
        self.canvas.configure(yscrollcommand=scrollbar.set)

        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)

        self.canvas.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 12))
        scrollbar.grid(row=0, column=1, sticky=tk.NS)

        main_frame = scrollable_frame
        self._main_frame = main_frame
        self._bottom_frame = bottom_frame
        self._row = 0

        self.run_btn = tk.Button(
            bottom_frame, text="Generate chart", command=self.run_clicked
        )
        self.status_label = tk.Label(
            bottom_frame, textvariable=self.status_var, anchor=tk.W, fg="gray"
        )

        self._add_row("Audio file:", self.audio_path_var, self.browse_audio)
        self._add_row("Song title:", self.song_title_var)
        self._add_row("BPM (optional; leave blank to detect from audio):", self.bpm_var)
        preset_row = tk.Frame(main_frame)
        preset_row.grid(row=self._row, column=0, sticky=tk.W, pady=(6, 4))
        self._row += 1
        tk.Label(preset_row, text="Model preset:", anchor=tk.W).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        tk.OptionMenu(
            preset_row,
            self.preset_var,
            *self._preset_options,
        ).pack(side=tk.LEFT)
        self.preset_var.trace_add(
            "write",
            lambda *_args: self._on_preset_changed(self.preset_var.get()),
        )
        tk.Label(
            preset_row,
            textvariable=self.preset_summary_var,
            anchor=tk.W,
            fg="gray",
        ).pack(side=tk.LEFT, padx=(8, 0))
        self._on_preset_changed(self.preset_var.get())
        self._add_row(
            "Onset model (.pt, optional):", self.onset_model_var, self.browse_onset
        )
        self._add_row(
            "Arrow model (.pt, optional):", self.arrow_model_var, self.browse_arrow
        )
        cache_row = tk.Frame(main_frame)
        cache_row.grid(row=self._row, column=0, sticky=tk.W, pady=(6, 8))
        self._row += 1
        tk.Label(cache_row, text="Model cache (for default models):", anchor=tk.W).grid(
            row=0, column=0, sticky=tk.W
        )
        cache_btns_frame = tk.Frame(cache_row)
        cache_btns_frame.grid(row=1, column=0, sticky=tk.W, pady=(4, 0))
        self.refresh_cache_btn = tk.Button(
            cache_btns_frame,
            text="Refresh cache",
            command=self.refresh_cache_clicked,
        )
        self.refresh_cache_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.clear_cache_btn = tk.Button(
            cache_btns_frame,
            text="Clear cache",
            command=self.clear_cache_clicked,
        )
        self.clear_cache_btn.pack(side=tk.LEFT)
        self._row += 1
        self._add_row(
            "Output file (.txt or .sm):", self.output_path_var, self.browse_output
        )

        tracker_row = tk.Frame(main_frame)
        tracker_row.grid(row=self._row, column=0, sticky=tk.W, pady=(4, 6))
        self._row += 1
        tk.Label(tracker_row, text="Beat tracker:", anchor=tk.W).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        tk.OptionMenu(
            tracker_row,
            self.beat_tracker_var,
            *beat_tracking.VALID_TRACKERS,
        ).pack(side=tk.LEFT)

        self._add_row(
            "Target density (steps/beat, ITGPT models; default 2.0):",
            self.target_density_var,
        )
        self._add_row(
            "Onset threshold (0–1; default 0.5):",
            self.threshold_var,
        )
        self._add_row(
            "Roll threshold (0–1, or >1 to disable; default 0.5):",
            self.roll_threshold_var,
        )

        cb_frame = tk.Frame(main_frame)
        cb_frame.grid(row=self._row, column=0, sticky=tk.W, pady=(4, 12))
        self._row += 1
        tk.Checkbutton(
            cb_frame,
            text="Generate full 5-difficulty pack (Beginner–Challenge)",
            variable=self.all_difficulties_var,
        ).pack(anchor=tk.W)
        tk.Checkbutton(
            cb_frame,
            text="Export playable StepMania song folder (copies audio + .sm)",
            variable=self.export_song_folder_var,
        ).pack(anchor=tk.W)
        tk.Checkbutton(
            cb_frame,
            text="Use post-processing (peak-picking for legacy onset timings)",
            variable=self.use_post_processing_var,
        ).pack(anchor=tk.W)
        tk.Checkbutton(
            cb_frame,
            text="Snap beats to audio transients (constant phase alignment)",
            variable=self.snap_beats_var,
        ).pack(anchor=tk.W)
        tk.Checkbutton(
            cb_frame,
            text="Step audible song intros from bar 1 (--intro_notes)",
            variable=self.intro_notes_var,
        ).pack(anchor=tk.W)
        tk.Checkbutton(
            cb_frame,
            text="Soft acoustic holds in empty audible intros (--intro_holds)",
            variable=self.intro_holds_var,
        ).pack(anchor=tk.W)

        self.run_btn.pack(side=tk.LEFT)
        self.status_label.pack(side=tk.LEFT, padx=(16, 0), fill=tk.X, expand=True)

    def _apply_window_icon(self, root: tk.Tk) -> None:
        """Apply the StepCOVNet window icon from ``resources/`` when available."""
        resources_dir = pathlib.Path(__file__).resolve().parents[3] / "resources"
        ico_path = resources_dir / "icon.ico"
        png_path = resources_dir / "icon.png"
        if sys.platform.startswith("win") and ico_path.is_file():
            with contextlib.suppress(tk.TclError, OSError):
                root.iconbitmap(default=str(ico_path))
        if png_path.is_file():
            with contextlib.suppress(tk.TclError, OSError):
                photo = tk.PhotoImage(file=str(png_path))
                root.iconphoto(True, photo)
                self._icon_photo = photo

    def _on_preset_changed(self, selected: str) -> None:
        """Refresh preset summary and widget defaults when ``preset_var`` changes."""
        if not selected or selected == generator_presets.CUSTOM_PRESET_NAME:
            self.preset_summary_var.set("Custom .pt or default cached single models")
            return
        try:
            loaded = generator_presets.load_preset(selected)
            self.preset_summary_var.set(preset_loading.format_preset_summary(loaded))
            kw = preset_loading.preset_generate_kwargs(loaded)
            self.threshold_var.set(str(kw.get("threshold", 0.5)))
            self.roll_threshold_var.set(str(kw.get("selection_roll_threshold", 0.5)))
            self.beat_tracker_var.set(
                str(kw.get("beat_tracker", beat_tracking.TRACKER_AUTO))
            )
            self.snap_beats_var.set(bool(kw.get("snap_beats", True)))
            self.intro_notes_var.set(bool(kw.get("intro_notes", False)))
            self.intro_holds_var.set(bool(kw.get("intro_holds", False)))
        except (FileNotFoundError, ValueError):
            self.preset_summary_var.set("Preset unavailable")

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self.canvas.itemconfig(self._canvas_window, width=event.width)
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_mousewheel(self, event: tk.Event) -> None:
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_close(self) -> None:
        """Stop polling, quit mainloop, and destroy root so the process exits."""
        if self._closing:
            return
        self._closing = True
        if self._poll_after_id is not None:
            with contextlib.suppress(tk.TclError):
                self.root.after_cancel(self._poll_after_id)
            self._poll_after_id = None
        self.root.quit()
        self.root.destroy()

    def _default_output_path_for_audio(self, audio_path: str) -> str:
        """Suggest output path ``stepcovnet_chart_<title>.txt`` next to ``audio_path``.

        Args:
            audio_path: Selected audio file path.

        Returns:
            Default output chart path string.
        """
        audio = pathlib.Path(audio_path)
        prefix = "stepcovnet_chart_"
        title = self.song_title_var.get().strip()
        if title:
            safe = "".join(c if c not in r'\/:*?"<>|' else "_" for c in title).strip()
            name = prefix + (safe if safe else audio.stem)
        else:
            name = prefix + audio.stem
        return str(audio.parent / f"{name}.txt")

    def browse_audio(self) -> None:
        """Prompt user to pick an audio file and populate title/output defaults."""
        path = filedialog.askopenfilename(
            filetypes=AUDIO_TYPES, title="Select audio file"
        )
        if path:
            self.audio_path_var.set(path)
            if not self.song_title_var.get().strip():
                meta = audio_metadata.read_audio_metadata(path)
                if meta.title:
                    self.song_title_var.set(meta.title)
            if not self.output_path_var.get().strip():
                self.output_path_var.set(self._default_output_path_for_audio(path))

    def browse_onset(self) -> None:
        """Prompt user to pick a custom onset checkpoint."""
        path = filedialog.askopenfilename(
            filetypes=MODEL_TYPES, title="Select onset model"
        )
        if path:
            self.onset_model_var.set(path)

    def browse_arrow(self) -> None:
        """Prompt user to pick a custom arrow checkpoint."""
        path = filedialog.askopenfilename(
            filetypes=MODEL_TYPES, title="Select arrow model"
        )
        if path:
            self.arrow_model_var.set(path)

    def browse_output(self) -> None:
        """Prompt user to pick the destination ``.txt`` or ``.sm`` path."""
        path = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=TXT_TYPES,
            title="Save stepcovnet chart as",
        )
        if path:
            self.output_path_var.set(path)

    def set_status(self, msg: str) -> None:
        """Update the bottom status label immediately.

        Args:
            msg: Status string to display.
        """
        self.status_var.set(msg)
        self.status_label.update_idletasks()

    def run_clicked(self) -> None:
        """Validate form inputs and launch background chart generation."""
        ok, result = _validate_inputs(
            self.audio_path_var.get(),
            self.song_title_var.get(),
            self.bpm_var.get(),
            self.onset_model_var.get(),
            self.arrow_model_var.get(),
            self.output_path_var.get(),
        )
        if not ok:
            assert isinstance(result, str)
            messagebox.showerror("Validation", result)
            return
        assert isinstance(result, tuple)
        audio_path, song_title, bpm_val, onset_path, arrow_path, output_path = result

        adv_ok, adv_result = _validate_advanced_options(
            self.beat_tracker_var.get(),
            self.target_density_var.get(),
            self.threshold_var.get(),
        )
        if not adv_ok:
            assert isinstance(adv_result, str)
            messagebox.showerror("Validation", adv_result)
            return
        assert isinstance(adv_result, tuple)
        beat_tracker, target_density, threshold = adv_result
        roll_ok, roll_result = ui_runner.validate_roll_threshold(
            self.roll_threshold_var.get()
        )
        if not roll_ok:
            assert isinstance(roll_result, str)
            messagebox.showerror("Validation", roll_result)
            return
        assert isinstance(roll_result, float)
        roll_threshold = roll_result
        selected_preset = self.preset_var.get().strip() or None
        snap_beats = bool(self.snap_beats_var.get())
        all_difficulties = bool(self.all_difficulties_var.get())
        export_song_folder = bool(self.export_song_folder_var.get())
        intro_notes = bool(self.intro_notes_var.get())
        intro_holds = bool(self.intro_holds_var.get())
        use_post_processing = bool(self.use_post_processing_var.get())

        self.run_btn.config(state=tk.DISABLED)
        self.set_status("Processing…")

        def worker() -> None:
            _run_generation(
                audio_path=audio_path,
                song_title=song_title,
                bpm=bpm_val,
                onset_model_path=onset_path,
                arrow_model_path=arrow_path,
                output_path=output_path,
                use_post_processing=use_post_processing,
                result_queue=self.result_queue,
                beat_tracker=beat_tracker,
                snap_beats=snap_beats,
                target_density=target_density,
                threshold=threshold,
                roll_threshold=roll_threshold,
                all_difficulties=all_difficulties,
                export_song_folder=export_song_folder,
                intro_notes=intro_notes,
                intro_holds=intro_holds,
                preset=selected_preset,
            )

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self._poll_after_id = self.root.after(100, self._poll_result)

    def _poll_result(self) -> None:
        self._poll_after_id = None
        if self._closing:
            return
        try:
            item = self.result_queue.get_nowait()
        except queue.Empty:
            if not self._closing:
                self._poll_after_id = self.root.after(100, self._poll_result)
            return
        source, success, value = item
        if source == "generation":
            self.run_btn.config(state=tk.NORMAL)
            if success:
                self.set_status(f"Saved to {value}")
                messagebox.showinfo("Success", f"Chart saved to:\n{value}")
            else:
                self.set_status("Error")
                messagebox.showerror("Generation failed", value)
        else:
            assert source == "cache"
            self.refresh_cache_btn.config(state=tk.NORMAL)
            self.clear_cache_btn.config(state=tk.NORMAL)
            if success:
                self.set_status(value)
                messagebox.showinfo("Model cache", value)
            else:
                self.set_status("Cache operation failed")
                messagebox.showerror("Model cache", value)

    def refresh_cache_clicked(self) -> None:
        """Re-download default models into the cache in a background thread."""
        self.refresh_cache_btn.config(state=tk.DISABLED)
        self.clear_cache_btn.config(state=tk.DISABLED)
        self.set_status("Refreshing model cache…")

        def worker() -> None:
            try:
                pretrained.refresh_model_cache()
                self.result_queue.put(("cache", True, "Models refreshed."))
            except Exception as e:  # noqa: BLE001
                self.result_queue.put(("cache", False, str(e)))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self._poll_after_id = self.root.after(100, self._poll_result)

    def clear_cache_clicked(self) -> None:
        """Remove cached default models in a background thread."""
        self.refresh_cache_btn.config(state=tk.DISABLED)
        self.clear_cache_btn.config(state=tk.DISABLED)
        self.set_status("Clearing cache…")

        def worker() -> None:
            try:
                pretrained.clear_model_cache()
                self.result_queue.put(("cache", True, "Cache cleared."))
            except Exception as e:  # noqa: BLE001
                self.result_queue.put(("cache", False, str(e)))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        self._poll_after_id = self.root.after(100, self._poll_result)

    def _add_row(
        self,
        label_text: str,
        entry_var: tk.StringVar,
        browse_callback: typing.Callable[[], None] | None = None,
    ) -> tk.Entry:
        lbl = tk.Label(self._main_frame, text=label_text, anchor=tk.W)
        lbl.grid(row=self._row, column=0, sticky=tk.W, pady=(6, 0))
        self._row += 1
        fr = tk.Frame(self._main_frame)
        fr.grid(row=self._row, column=0, sticky=tk.EW, pady=(0, 8))
        self._main_frame.columnconfigure(0, weight=1)
        ent = tk.Entry(
            fr,
            textvariable=entry_var,
            state="readonly" if browse_callback else tk.NORMAL,
        )
        ent.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        if browse_callback:
            tk.Button(fr, text="Browse…", command=browse_callback).pack(side=tk.RIGHT)
        self._row += 1
        return ent


_stdout_stderr_fallbacks: list = []


def _close_stdout_stderr_fallbacks() -> None:
    """Close file handles opened by ``_ensure_stdout_stderr_for_frozen``."""
    for f in _stdout_stderr_fallbacks:
        with contextlib.suppress(OSError):
            f.close()
    _stdout_stderr_fallbacks.clear()


def _ensure_stdout_stderr_for_frozen() -> None:
    """Replace ``None`` stdout/stderr in windowed frozen executables with ``os.devnull``."""
    if sys.stdout is None:
        f = pathlib.Path(os.devnull).open("w")  # noqa: SIM115
        _stdout_stderr_fallbacks.append(f)
        sys.stdout = f
    if sys.stderr is None:
        f = pathlib.Path(os.devnull).open("w")  # noqa: SIM115
        _stdout_stderr_fallbacks.append(f)
        sys.stderr = f
    if _stdout_stderr_fallbacks:
        atexit.register(_close_stdout_stderr_fallbacks)


def _try_single_instance_win32() -> bool:
    """Ensure only one instance runs when launched as a frozen Windows executable.

    Returns:
        ``True`` if this process should proceed (second instance exits with 0).
    """
    if not (getattr(sys, "frozen", False) and sys.platform == "win32"):
        return True
    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    error_already_exists = 183
    mb_ok = 0x00
    mb_icon_warning = 0x30
    mutex_name = "StepCOVNet_GenerateUI_SingleInstance"
    handle = kernel32.CreateMutexW(None, True, mutex_name)
    if handle is None:
        return True
    if kernel32.GetLastError() == error_already_exists:
        if handle:
            kernel32.CloseHandle(handle)
        user32.MessageBoxW(
            None,
            "Another instance of StepCOVNet Generator is already running.",
            "Already running",
            mb_ok | mb_icon_warning,
        )
        sys.exit(0)
    return True


def main() -> int:
    """Launch the StepCOVNet Generator Tkinter desktop GUI.

    Returns:
        Process exit code (``0`` after window closes).
    """
    if sys.stdout is None or sys.stderr is None:
        _ensure_stdout_stderr_for_frozen()
    if getattr(sys, "frozen", False) and sys.platform == "win32":
        multiprocessing.freeze_support()
        _try_single_instance_win32()
    root = tk.Tk()
    _GeneratorApp(root)
    root.mainloop()
    return 0
