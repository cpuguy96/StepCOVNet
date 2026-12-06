"""Generates step chart data from audio using PyTorch StepCOVNet models."""

from __future__ import annotations

import collections.abc
import dataclasses
import math
import pathlib
import re
import shutil
from typing import Any

import numpy as np
import torch

from stepcovnet import audio_metadata, beat_tracking
from stepcovnet.ddc import features as ddc_features
from stepcovnet.selection import config as selection_config
from stepcovnet.selection import constants as selection_constants
from stepcovnet.selection import datasets as selection_datasets
from stepcovnet.selection import evaluation as selection_eval
from stepcovnet.selection import meta_stacker as selection_meta_stacker
from stepcovnet.selection import models as selection_models

_SM_TICKS_PER_MEASURE = 192
_SM_MEASURE_DIVISORS = (4, 8, 12, 16, 24, 32, 48, 64, 192)


def _format_sm_measures(
    note_rows: list[tuple[str, str]],
    *,
    bpm: float,
    anchor_time_sec: float,
    beat_grid: beat_tracking.BeatGrid | None,
    shift_beats: float | None = None,
) -> tuple[str, float]:
    """Quantize chart notes into StepMania measure blocks and return ``(notes_body, sm_offset)``."""
    if not note_rows:
        bpm_f = max(float(bpm), 1.0)
        eff_shift = 0.0 if shift_beats is None else float(shift_beats)
        return "0000\n0000\n0000\n0000", -(anchor_time_sec - eff_shift * (60.0 / bpm_f))

    times = np.asarray([float(t) for t, _ in note_rows], dtype=np.float64)
    arrows = [str(a).zfill(4)[:4] for _, a in note_rows]
    bpm_f = max(float(bpm), 1.0)

    raw_beats = (
        beat_grid.times_to_beats(times, anchor_time_sec=anchor_time_sec)
        if beat_grid is not None
        else (times - anchor_time_sec) * (bpm_f / 60.0)
    )
    if shift_beats is None:
        min_beat = float(np.min(raw_beats))
        shift_measures = int(math.ceil(-min_beat / 4.0)) if min_beat < -1e-6 else 0
        eff_shift_beats = 4.0 * float(shift_measures)
    else:
        eff_shift_beats = float(shift_beats)
    beats = raw_beats + eff_shift_beats
    effective_anchor = anchor_time_sec - eff_shift_beats * (60.0 / bpm_f)
    sm_offset = -effective_anchor

    ticks = np.maximum(0, np.rint(beats * (_SM_TICKS_PER_MEASURE / 4.0)).astype(int))
    max_measure = int(np.max(ticks)) // _SM_TICKS_PER_MEASURE

    by_measure: dict[int, dict[int, str]] = {}
    for tick, arrow in zip(ticks, arrows, strict=True):
        m_idx = int(tick) // _SM_TICKS_PER_MEASURE
        pos = int(tick) % _SM_TICKS_PER_MEASURE
        by_measure.setdefault(m_idx, {})[pos] = arrow

    measure_blocks: list[str] = []
    for m_idx in range(max_measure + 1):
        events = by_measure.get(m_idx, {})
        chosen_div = _SM_TICKS_PER_MEASURE
        for div in _SM_MEASURE_DIVISORS:
            step = _SM_TICKS_PER_MEASURE // div
            if all(pos % step == 0 for pos in events):
                chosen_div = div
                break
        step = _SM_TICKS_PER_MEASURE // chosen_div
        rows = [events.get(r * step, "0000") for r in range(chosen_div)]
        measure_blocks.append("\n".join(rows))

    return "\n,\n".join(measure_blocks), sm_offset


def _sanitize_sm_tag(value: str) -> str:
    """Clean a metadata string so it cannot break StepMania ``#TAG:VALUE;`` syntax."""
    return value.replace("\r", " ").replace("\n", " ").replace(";", ",").strip()


@dataclasses.dataclass(frozen=True)
class OutputData:
    """Generated step chart metadata and note list for a song.

    Attributes:
        title: Song title.
        bpm: Beats per minute of the song.
        notes: Mapping from difficulty name to a list of ``(timestamp_str, arrow_str)`` tuples.
        offset: StepMania ``#OFFSET`` in seconds (``-anchor_time_sec`` where
            Measure 1 Beat 0 starts at ``anchor_time_sec``).
        beat_grid: Optional :class:`stepcovnet.beat_tracking.BeatGrid` carrying
            tracked beats and downbeats from raw audio.
        meters: Optional mapping from difficulty name to numeric StepMania meter.
        sample_start: StepMania ``#SAMPLESTART`` preview offset in seconds.
        sample_length: StepMania ``#SAMPLELENGTH`` preview duration in seconds.
        subtitle: Optional StepMania ``#SUBTITLE`` tag.
        artist: Optional StepMania ``#ARTIST`` tag.
        genre: Optional StepMania ``#GENRE`` tag.
        jacket_filename: Optional StepMania ``#JACKET`` image filename.
        cover_art_bytes: Optional raw image bytes extracted from audio tags.
        cover_art_ext: File extension (e.g. ``".jpg"``) for ``cover_art_bytes``.
    """

    title: str
    bpm: int
    notes: dict[str, list[tuple[str, str]]]
    offset: float = 0.0
    beat_grid: beat_tracking.BeatGrid | None = None
    meters: dict[str, int] | None = None
    sample_start: float = 0.0
    sample_length: float = 15.0
    subtitle: str = ""
    artist: str = ""
    genre: str = ""
    jacket_filename: str = ""
    cover_art_bytes: bytes | None = None
    cover_art_ext: str = ""

    def generate_txt_output(self) -> str:
        """Generate a formatted string representation of the step chart.

        Returns:
            Formatted plain-text chart string.
        """
        title = f"TITLE {self.title}\n"
        bpm = f"BPM {self.bpm}\n"
        notes = "NOTES\n"
        for difficulty in self.notes:
            notes += f"DIFFICULTY {difficulty}\n"
            for timing, arrow in self.notes[difficulty]:
                notes += f"{arrow} {timing}\n"
        return "".join((title, bpm, notes))

    def generate_sm_output(
        self,
        *,
        music_filename: str = "",
        meter: int = 10,
        jacket_filename: str | None = None,
    ) -> str:
        """Generate a StepMania ``.sm`` simfile aligned to tracked downbeats.

        Uses :attr:`beat_grid` (when available) to anchor Measure 1 Beat 0 on
        the detected downbeat via ``#OFFSET``, writes a single ``#BPMS`` entry
        for constant-tempo songs or smooth piecewise-constant ``#BPMS`` plateaus
        for variable-tempo songs, and quantizes notes cleanly onto the
        StepMania 192-tick measure grid.

        Args:
            music_filename: Audio filename written to ``#MUSIC``.
            meter: Default difficulty meter written to ``#NOTES`` blocks when
                :attr:`meters` does not provide a per-difficulty meter.
            jacket_filename: Optional ``#JACKET`` image filename override
                (defaults to :attr:`jacket_filename`).

        Returns:
            Formatted StepMania ``.sm`` file content.
        """
        bpm_val = max(
            float(self.beat_grid.bpm)
            if self.beat_grid is not None
            else float(self.bpm),
            1.0,
        )
        anchor_time = (
            self.beat_grid.anchor_time_sec
            if self.beat_grid is not None
            else -float(self.offset)
        )

        # Compute a shared measure shift across all difficulty charts so every
        # chart and every #BPMS segment aligns to the same Measure 1 Beat 0.
        all_rows = [row for rows in self.notes.values() for row in rows]
        if all_rows:
            all_times = np.asarray([float(t) for t, _ in all_rows], dtype=np.float64)
            all_raw_beats = (
                self.beat_grid.times_to_beats(all_times, anchor_time_sec=anchor_time)
                if self.beat_grid is not None
                else (all_times - anchor_time) * (bpm_val / 60.0)
            )
            min_beat = float(np.min(all_raw_beats))
            shift_measures = int(math.ceil(-min_beat / 4.0)) if min_beat < -1e-6 else 0
        else:
            shift_measures = 0
        shift_beats = 4.0 * float(shift_measures)

        if self.beat_grid is not None:
            bpm_segments, shared_offset = self.beat_grid.sm_bpm_segments(
                anchor_time_sec=anchor_time,
                shift_beats=shift_beats,
            )
        else:
            bpm_segments = [(0.0, bpm_val)]
            shared_offset = -(anchor_time - shift_beats * (60.0 / bpm_val))

        bpms_str = ",".join(
            f"{beat:.3f}={seg_bpm:.3f}" for beat, seg_bpm in bpm_segments
        )
        seg_bpms = [seg_bpm for _, seg_bpm in bpm_segments]
        min_seg_bpm = min(seg_bpms)
        max_seg_bpm = max(seg_bpms)
        display_bpm = (
            f"{min_seg_bpm:.3f}:{max_seg_bpm:.3f}"
            if (max_seg_bpm - min_seg_bpm) >= 0.5
            else f"{min_seg_bpm:.3f}"
        )

        sample_start = max(0.0, float(self.sample_start))
        sample_length = max(1.0, float(self.sample_length))

        title_tag = _sanitize_sm_tag(self.title)
        subtitle_tag = _sanitize_sm_tag(self.subtitle)
        artist_tag = _sanitize_sm_tag(self.artist)
        genre_tag = _sanitize_sm_tag(self.genre)
        jacket_tag = _sanitize_sm_tag(
            jacket_filename if jacket_filename is not None else self.jacket_filename
        )
        music_tag = _sanitize_sm_tag(music_filename)

        header_lines = [
            f"#TITLE:{title_tag};",
            f"#SUBTITLE:{subtitle_tag};",
            f"#ARTIST:{artist_tag};",
        ]
        if genre_tag:
            header_lines.append(f"#GENRE:{genre_tag};")
        header_lines.append("#CREDIT:StepCOVNet;")
        if jacket_tag:
            header_lines.append(f"#JACKET:{jacket_tag};")
        header_lines.extend(
            [
                f"#MUSIC:{music_tag};",
                f"#OFFSET:{shared_offset:.6f};",
                f"#SAMPLESTART:{sample_start:.3f};",
                f"#SAMPLELENGTH:{sample_length:.3f};",
                f"#DISPLAYBPM:{display_bpm};",
                "#SELECTABLE:YES;",
                f"#BPMS:{bpms_str};",
                "#STOPS:;",
            ]
        )
        header = "\n".join(header_lines) + "\n"
        note_blocks: list[str] = []
        for difficulty, rows in self.notes.items():
            chart_meter = (
                int(self.meters[difficulty])
                if self.meters is not None and difficulty in self.meters
                else int(meter)
            )
            body, _ = _format_sm_measures(
                rows,
                bpm=bpm_val,
                anchor_time_sec=anchor_time,
                beat_grid=self.beat_grid,
                shift_beats=shift_beats,
            )
            note_blocks.append(
                "\n#NOTES:\n"
                "     dance-single:\n"
                "     :\n"
                f"     {difficulty}:\n"
                f"     {chart_meter}:\n"
                "     0.000,0.000,0.000,0.000,0.000:\n"
                f"{body}\n"
                ";\n"
            )
        return header + "".join(note_blocks)


_UNSAFE_PATH_CHARS_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def sanitize_song_folder_name(title: str, *, fallback: str = "stepcovnet_song") -> str:
    """Sanitize a song title into a cross-platform safe folder/file stem.

    Args:
        title: Desired song title or folder name.
        fallback: Fallback name used when ``title`` yields an empty string.

    Returns:
        Filesystem-safe name stripped of trailing dots and whitespace.
    """
    cleaned = _UNSAFE_PATH_CHARS_RE.sub("_", (title or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned if cleaned else fallback


@dataclasses.dataclass(frozen=True)
class StepManiaFolderExport:
    """Paths written when exporting a playable StepMania song folder.

    Attributes:
        song_dir: Directory ready to drop into ``StepMania/Songs/<Pack>/``.
        sm_path: Path to the generated ``.sm`` simfile inside ``song_dir``.
        audio_path: Path to the audio file referenced by ``#MUSIC`` inside ``song_dir``.
        jacket_path: Optional path to extracted album art referenced by ``#JACKET``.
    """

    song_dir: pathlib.Path
    sm_path: pathlib.Path
    audio_path: pathlib.Path
    jacket_path: pathlib.Path | None = None


def export_stepmania_song_folder(
    output_data: OutputData,
    *,
    audio_path: str | pathlib.Path,
    output_dir: str | pathlib.Path,
    song_folder_name: str | None = None,
    meter: int = 10,
    copy_audio: bool = True,
) -> StepManiaFolderExport:
    """Export a ready-to-play StepMania song folder containing ``.sm`` + audio.

    Creates ``<output_dir>/<safe_song_name>/``, copies the source audio file
    into it (unless ``copy_audio=False`` or source and destination already point
    to the same file), extracts embedded album art into ``jacket<ext>`` when
    present, and writes ``<safe_song_name>.sm`` with ``#MUSIC`` (and ``#JACKET``)
    set to the exact filenames inside the folder.

    Args:
        output_data: Generated :class:`OutputData` chart(s).
        audio_path: Path to the source audio file.
        output_dir: Parent pack/export directory in which the song folder is created.
        song_folder_name: Optional override for the folder and ``.sm`` stem
            (defaults to sanitized :attr:`OutputData.title` or audio stem).
        meter: Fallback StepMania meter when :attr:`OutputData.meters` is unset.
        copy_audio: When True (default), copy ``audio_path`` into the song folder.

    Returns:
        :class:`StepManiaFolderExport` with paths to the created folder, ``.sm``,
        audio file, and optional extracted cover art.

    Raises:
        FileNotFoundError: If ``copy_audio`` is True and ``audio_path`` does not exist.
    """
    src_audio = pathlib.Path(audio_path)
    if copy_audio and not src_audio.is_file():
        raise FileNotFoundError(f"Source audio file not found: {src_audio}")

    raw_name = (
        song_folder_name
        if song_folder_name is not None and song_folder_name.strip()
        else (output_data.title or src_audio.stem)
    )
    safe_name = sanitize_song_folder_name(
        raw_name, fallback=sanitize_song_folder_name(src_audio.stem)
    )
    song_dir = pathlib.Path(output_dir) / safe_name
    song_dir.mkdir(parents=True, exist_ok=True)

    dest_audio = song_dir / src_audio.name
    if copy_audio and src_audio.resolve() != dest_audio.resolve():
        shutil.copy2(src_audio, dest_audio)

    jacket_path: pathlib.Path | None = None
    jacket_name = output_data.jacket_filename
    if output_data.cover_art_bytes and output_data.cover_art_ext:
        jacket_path = song_dir / f"jacket{output_data.cover_art_ext}"
        jacket_path.write_bytes(output_data.cover_art_bytes)
        jacket_name = jacket_path.name

    sm_path = song_dir / f"{safe_name}.sm"
    sm_content = output_data.generate_sm_output(
        music_filename=dest_audio.name,
        meter=meter,
        jacket_filename=jacket_name,
    )
    sm_path.write_text(sm_content, encoding="utf-8")
    return StepManiaFolderExport(
        song_dir=song_dir,
        sm_path=sm_path,
        audio_path=dest_audio,
        jacket_path=jacket_path,
    )


def _int_to_base4_string(n: int, min_digits: int = 1) -> str:
    """Convert a non-negative integer to its base-4 string representation.

    Args:
        n: Non-negative integer to convert.
        min_digits: Minimum number of output digits (left zero-padded).

    Returns:
        Base-4 string representation of ``n``.

    Raises:
        ValueError: If ``n`` is negative.
    """
    if n < 0:
        raise ValueError("Input integer must be non-negative.")
    if n == 0:
        return "0".zfill(min_digits)
    base4_digits: list[str] = []
    temp_n = int(n)
    while temp_n > 0:
        base4_digits.append(str(temp_n % 4))
        temp_n //= 4
    return "".join(reversed(base4_digits)).zfill(min_digits)


@dataclasses.dataclass(frozen=True)
class SelectionArrowModelWrapper:
    """Loaded Stage-2 selection model paired with its experiment configuration.

    Attributes:
        model: Loaded PyTorch Stage-2 selection model in eval mode.
        experiment: Matching :class:`SelectionExperimentConfig` describing
            audio representation, radius, context length, and auxiliary flags.
    """

    model: torch.nn.Module
    experiment: selection_config.SelectionExperimentConfig


@dataclasses.dataclass(frozen=True)
class SelectionEnsembleArrowModelWrapper:
    """Weighted ensemble of loaded Stage-2 selection checkpoints.

    Attributes:
        members: Tuple of loaded :class:`SelectionArrowModelWrapper` members.
        weights: Normalized positive ensemble weights summing to 1.0.
        blend_mode: Per-step combination mode (``"probs"`` or ``"logits"``).
        meta_stacker: Optional trained causal GRU meta-stacker module.
    """

    members: tuple[SelectionArrowModelWrapper, ...]
    weights: tuple[float, ...]
    blend_mode: str = "probs"
    meta_stacker: selection_meta_stacker.CausalEnsembleMetaStacker | None = None


def load_arrow_model_auto(
    path: str | pathlib.Path,
    *,
    device: str | torch.device | None = None,
) -> SelectionArrowModelWrapper:
    """Load a Stage-2 selection checkpoint into :class:`SelectionArrowModelWrapper`.

    Args:
        path: Path to a saved ``.pt`` selection checkpoint.
        device: Optional compute device override.

    Returns:
        Loaded :class:`SelectionArrowModelWrapper`.

    Raises:
        ValueError: If ``path`` is not a Stage-2 selection checkpoint.
    """
    if not selection_models.is_selection_checkpoint(path):
        raise ValueError(
            "Expected a Stage-2 selection checkpoint ('stepcovnet_selection_v1'), "
            f"got unsupported checkpoint: {path}"
        )
    target = device if device is not None else "auto"
    if isinstance(target, str):
        from stepcovnet import runtime  # noqa: PLC0415

        target = runtime.resolve_device(target)
    model, experiment, _extra = selection_models.load_selection_checkpoint(
        path, device=target
    )
    return SelectionArrowModelWrapper(model=model, experiment=experiment)


def load_arrow_models_auto(
    paths: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path],
    *,
    weights: collections.abc.Sequence[float] | None = None,
    blend_mode: str = "probs",
    meta_stacker_path: str | pathlib.Path | None = None,
    device: str | torch.device | None = None,
) -> Any:
    """Load a single arrow checkpoint or a weighted Stage-2 selection ensemble.

    Args:
        paths: Checkpoint path or sequence of checkpoint paths.
        weights: Optional non-negative ensemble weights matching ``paths``.
        blend_mode: Combination mode (``"probs"`` or ``"logits"``).
        meta_stacker_path: Optional path to a trained
            :class:`selection_meta_stacker.CausalEnsembleMetaStacker` checkpoint.
        device: Optional compute device override.

    Returns:
        Single loaded arrow/selection wrapper when ``paths`` has length 1, or
        :class:`SelectionEnsembleArrowModelWrapper` when ``len(paths) >= 2``.

    Raises:
        ValueError: If ``paths`` is empty, ``blend_mode`` is invalid, weights
            are invalid, any ensemble member is not a Stage-2 selection
            checkpoint, or ``meta_stacker_path`` disagrees with member count.
    """
    if isinstance(paths, (str, pathlib.Path)):
        if meta_stacker_path is not None:
            raise ValueError("meta_stacker_path requires >= 2 ensemble checkpoints")
        return load_arrow_model_auto(paths, device=device)
    path_list = list(paths)
    if not path_list:
        raise ValueError("Expected at least one arrow checkpoint path")
    if len(path_list) == 1:
        if meta_stacker_path is not None:
            raise ValueError("meta_stacker_path requires >= 2 ensemble checkpoints")
        return load_arrow_model_auto(path_list[0], device=device)
    if blend_mode not in selection_eval.VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {selection_eval.VALID_ENSEMBLE_BLEND_MODES}, "
            f"got {blend_mode!r}"
        )
    norm_weights = selection_eval.normalize_ensemble_weights(len(path_list), weights)
    target = device if device is not None else "auto"
    if isinstance(target, str):
        from stepcovnet import runtime  # noqa: PLC0415

        target = runtime.resolve_device(target)

    members: list[SelectionArrowModelWrapper] = []
    for ckpt_path in path_list:
        if not selection_models.is_selection_checkpoint(ckpt_path):
            raise ValueError(
                "Multi-checkpoint arrow ensembling supports only Stage-2 selection "
                f"checkpoints, got legacy/unsupported checkpoint: {ckpt_path}"
            )
        model, experiment, _extra = selection_models.load_selection_checkpoint(
            ckpt_path, device=target
        )
        members.append(SelectionArrowModelWrapper(model=model, experiment=experiment))
    meta_stacker: selection_meta_stacker.CausalEnsembleMetaStacker | None = None
    if meta_stacker_path is not None:
        meta_stacker, _ = selection_meta_stacker.load_meta_stacker_checkpoint(
            meta_stacker_path, device=target
        )
        if meta_stacker.n_models != len(members):
            raise ValueError(
                f"meta_stacker expects {meta_stacker.n_models} models, "
                f"got {len(members)}"
            )
    return SelectionEnsembleArrowModelWrapper(
        members=tuple(members),
        weights=norm_weights,
        blend_mode=blend_mode,
        meta_stacker=meta_stacker,
    )


def _unpack_selection_arrow_model(
    arrow_model: Any,
) -> tuple[torch.nn.Module, selection_config.SelectionExperimentConfig] | None:
    """Extract ``(model, selection_config)`` if ``arrow_model`` is Stage-2 selection.

    Args:
        arrow_model: Candidate arrow model, wrapper, or ``(model, config)`` pair.

    Returns:
        Tuple ``(model, selection_config)`` for Stage-2 selection models, else ``None``.
    """
    if isinstance(arrow_model, SelectionArrowModelWrapper):
        return arrow_model.model, arrow_model.experiment
    if (
        isinstance(arrow_model, tuple)
        and len(arrow_model) == 2
        and isinstance(arrow_model[0], torch.nn.Module)
        and isinstance(arrow_model[1], selection_config.SelectionExperimentConfig)
    ):
        return arrow_model[0], arrow_model[1]
    return None


def _unpack_selection_arrow_ensemble(
    arrow_model: Any,
) -> SelectionEnsembleArrowModelWrapper | None:
    """Return ``arrow_model`` when it is a :class:`SelectionEnsembleArrowModelWrapper`."""
    if isinstance(arrow_model, SelectionEnsembleArrowModelWrapper):
        return arrow_model
    return None


def _is_itgpt_placement_model(model: Any) -> bool:
    """Return True if ``model`` is a beat-slot Stage-1 placement model."""
    if isinstance(model, beat_tracking.OnsetEnsembleModelWrapper):
        return bool(model.models) and all(
            _is_itgpt_placement_model(member) for member in model.models
        )
    return (
        callable(getattr(model, "forward_logits", None))
        and hasattr(model, "audio_feature_type")
        and (
            hasattr(model, "n_enc_layers")
            or hasattr(model, "n_layers")
            or hasattr(model, "gru_layers")
        )
    )


def _model_device(model: Any) -> torch.device:
    if isinstance(model, beat_tracking.OnsetEnsembleModelWrapper):
        target_model: Any = model.models[0] if model.models else model
    else:
        sel_ens = _unpack_selection_arrow_ensemble(model)
        if sel_ens is not None and sel_ens.members:
            target_model = sel_ens.members[0].model
        else:
            sel_pair = _unpack_selection_arrow_model(model)
            target_model = sel_pair[0] if sel_pair is not None else model
    if isinstance(target_model, torch.nn.Module):
        param = next(target_model.parameters(), None)
        if param is not None:
            return param.device
    return torch.device("cpu")


def _load_selection_song_audio(
    audio_path: str,
    selection_exp: selection_config.SelectionExperimentConfig,
    *,
    device: torch.device,
    use_mert_cache: bool,
) -> np.ndarray | None:
    """Load or extract 100 Hz song audio matching ``selection_exp.dataset``.

    Args:
        audio_path: Path to the source audio file.
        selection_exp: Stage-2 selection experiment config.
        device: Target compute device for optional MERT extraction.
        use_mert_cache: Whether to read/write the shared MERT feature cache.

    Returns:
        100 Hz feature array, or ``None`` when ``audio_feature_type == 'none'``.

    Raises:
        ValueError: If ``audio_feature_type`` is unsupported.
    """
    audio_type = selection_exp.dataset.audio_feature_type
    if audio_type == selection_constants.AUDIO_TYPE_NONE:
        return None
    if audio_type == selection_constants.AUDIO_TYPE_MEL:
        cache_path = ddc_features.feature_cache_path(audio_path)
        if cache_path.is_file():
            return np.asarray(np.load(cache_path), dtype=np.float32)
        return ddc_features.load_or_compute_ddc_logmel(audio_path, cache=False)
    if audio_type == selection_constants.AUDIO_TYPE_MERT:
        suffix = (
            selection_exp.dataset.mert_file_suffix
            or beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
        )
        mert_arr = beat_tracking._load_or_extract_mert_for_audio(
            audio_path,
            mert_cache_suffix=suffix,
            device="cuda" if device.type == "cuda" else "cpu",
            use_mert_cache=use_mert_cache,
        )
        arr = np.asarray(mert_arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=1)
        return arr
    raise ValueError(f"Unsupported selection audio_feature_type: {audio_type!r}")


def _build_selection_chart_for_onsets(
    onsets: np.ndarray,
    *,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio: np.ndarray | None,
) -> selection_datasets.SelectionChart:
    """Construct a :class:`SelectionChart` from placed onset timestamps.

    Args:
        onsets: 1D array of onset timestamps in seconds.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        difficulty: Lowercase difficulty label.
        meter: StepMania numeric chart meter.
        target_density: Fallback chart density when ``onsets`` is empty.
        song_audio: Optional preloaded 100 Hz song audio feature array.

    Returns:
        Populated :class:`selection_datasets.SelectionChart` ready for decoding.
    """
    times_sec = np.sort(np.asarray(onsets, dtype=np.float64).reshape(-1))
    n = int(times_sec.shape[0])
    bpm_f = max(float(beat_grid.bpm) if beat_grid is not None else float(bpm), 1.0)
    beats = (
        beat_grid.times_to_beats(times_sec)
        if beat_grid is not None
        else times_sec * (bpm_f / 60.0)
    )
    delta_prev = np.zeros((n,), dtype=np.float32)
    delta_next = np.zeros((n,), dtype=np.float32)
    if n > 1:
        diffs = np.clip(
            np.diff(beats), 0.0, selection_constants.MAX_DELTA_BEATS
        ).astype(np.float32)
        delta_prev[1:] = diffs
        delta_next[:-1] = diffs
    beat_phase = np.mod(beats, 1.0).astype(np.float32)
    span_beats = max(1.0, float(beats[-1] - beats[0])) if n > 1 else 1.0
    chart_density = float(n) / span_beats if n > 0 else float(target_density)
    return selection_datasets.SelectionChart(
        song_key=pathlib.Path(audio_path).stem or "generated",
        difficulty=str(difficulty).strip().lower(),
        meter=int(meter),
        bpm=bpm_f,
        density=chart_density,
        times_sec=times_sec,
        beats=beats,
        arrow_codes=np.zeros((n,), dtype=np.int64),
        delta_beat_prev=delta_prev,
        delta_beat_next=delta_next,
        beat_phase=beat_phase,
        hold_states=np.zeros((n, selection_constants.N_PANELS), dtype=np.float32),
        audio_path=str(audio_path),
        panel_recency=np.ones((n, selection_constants.N_PANELS), dtype=np.float32),
        _song_audio_loader=(lambda: song_audio) if song_audio is not None else None,
    )


def _selection_audio_cache_key(
    selection_exp: selection_config.SelectionExperimentConfig,
) -> tuple[str, str]:
    """Return cache key ``(audio_feature_type, mert_file_suffix)`` for ``selection_exp``."""
    suffix = (
        selection_exp.dataset.mert_file_suffix
        or beat_tracking.DEFAULT_MERT_CACHE_SUFFIX
    )
    return (selection_exp.dataset.audio_feature_type, suffix)


def _load_selection_song_audio_map(
    audio_path: str,
    experiments: collections.abc.Sequence[selection_config.SelectionExperimentConfig],
    *,
    device: torch.device,
    use_mert_cache: bool,
) -> dict[tuple[str, str], np.ndarray | None]:
    """Load and deduplicate song-level audio features across Stage-2 checkpoints."""
    audio_map: dict[tuple[str, str], np.ndarray | None] = {}
    for exp in experiments:
        key = _selection_audio_cache_key(exp)
        if key not in audio_map:
            audio_map[key] = _load_selection_song_audio(
                audio_path,
                exp,
                device=device,
                use_mert_cache=use_mert_cache,
            )
    return audio_map


@dataclasses.dataclass(frozen=True)
class PreloadedSelectionAudio:
    """Preloaded Stage-2 song audio features shared across chart difficulties.

    Attributes:
        sel_pair: Unpacked ``(model, config)`` pair for single-model Stage-2.
        sel_ens: Unpacked :class:`SelectionEnsembleArrowModelWrapper` for ensembles.
        song_audio: Preloaded 100 Hz song audio array for single-model Stage-2.
        song_audio_map: Deduplicated audio feature cache map for Stage-2 ensembles.
    """

    sel_pair: tuple[torch.nn.Module, selection_config.SelectionExperimentConfig] | None
    sel_ens: SelectionEnsembleArrowModelWrapper | None
    song_audio: np.ndarray | None
    song_audio_map: dict[tuple[str, str], np.ndarray | None] | None


def preload_selection_audio_for_song(
    audio_path: str,
    arrow_model: Any,
    *,
    use_mert_cache: bool = True,
) -> PreloadedSelectionAudio:
    """Unpack a Stage-2 arrow model and preload its song-level audio features.

    Args:
        audio_path: Path to the source audio file.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)`` pair,
            or :class:`SelectionEnsembleArrowModelWrapper`.
        use_mert_cache: Whether to read/write the shared MERT disk cache.

    Returns:
        :class:`PreloadedSelectionAudio` reusable across difficulties of ``audio_path``.

    Raises:
        ValueError: If ``arrow_model`` is not a supported Stage-2 selection object.
    """
    sel_ens = _unpack_selection_arrow_ensemble(arrow_model)
    sel_pair = (
        None if sel_ens is not None else _unpack_selection_arrow_model(arrow_model)
    )
    if sel_ens is None and sel_pair is None:
        raise ValueError(
            "Expected a Stage-2 selection wrapper, (model, config) pair, or "
            f"ensemble, got {type(arrow_model).__name__}"
        )
    song_audio = (
        _load_selection_song_audio(
            audio_path,
            sel_pair[1],
            device=_model_device(sel_pair[0]),
            use_mert_cache=use_mert_cache,
        )
        if sel_pair is not None
        else None
    )
    song_audio_map = (
        _load_selection_song_audio_map(
            audio_path,
            [m.experiment for m in sel_ens.members],
            device=_model_device(sel_ens),
            use_mert_cache=use_mert_cache,
        )
        if sel_ens is not None
        else None
    )
    return PreloadedSelectionAudio(
        sel_pair=sel_pair,
        sel_ens=sel_ens,
        song_audio=song_audio,
        song_audio_map=song_audio_map,
    )


def _filter_nonzero_arrow_codes(
    times_sec: np.ndarray,
    codes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter out blank (``0``) arrow codes while preserving timestamp alignment.

    Args:
        times_sec: 1D float array of step timestamps in seconds.
        codes: 1D integer array of predicted arrow codes in ``0..255``.

    Returns:
        Tuple ``(filtered_times_sec, filtered_codes)`` as ``float64`` and ``int64``.
    """
    t_arr = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    c_arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    mask = c_arr != 0
    return t_arr[mask], c_arr[mask]


def _codes_to_note_rows(
    times_sec: np.ndarray,
    codes: np.ndarray,
) -> list[tuple[str, str]]:
    """Convert predicted arrow codes to ``(timestamp_str, base4_arrow_str)`` rows."""
    filt_times, filt_codes = _filter_nonzero_arrow_codes(times_sec, codes)
    return [
        (str(float(onset)), _int_to_base4_string(int(code_i), min_digits=4))
        for onset, code_i in zip(filt_times, filt_codes, strict=True)
    ]


def _predict_selection_arrow_codes_for_onsets(
    onsets: np.ndarray,
    *,
    selection_model: torch.nn.Module,
    selection_exp: selection_config.SelectionExperimentConfig,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio: np.ndarray | None,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    repetition_penalty_base: float,
    note_kind_rate_control: bool,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run constrained Stage-2 decoding and return ``(times_sec, codes)``."""
    del compile_selection_step
    chart = _build_selection_chart_for_onsets(
        onsets,
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=song_audio,
    )
    sel_dev = _model_device(selection_model)
    eff_precision, _ = _resolve_selection_precision_and_compile(
        sel_dev, selection_precision, None
    )
    codes = selection_eval.generate_chart_autoregressive(
        selection_model,
        chart,
        selection_exp,
        device=sel_dev,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        hold_start_bias=hold_start_bias,
        enforce_validity=True,
        repetition_penalty_base=repetition_penalty_base,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        note_kind_rate_control=note_kind_rate_control,
        precision=eff_precision,
        seed=seed,
    )
    return _filter_nonzero_arrow_codes(chart.times_sec, codes)


def _resolve_selection_precision_and_compile(
    device: torch.device,
    selection_precision: str | None,
    compile_selection_step: bool | None,
) -> tuple[str | None, bool]:
    """Resolve Stage-2 AMP precision and step-compilation defaults for ``device``."""
    eff_precision = (
        ("auto" if device.type == "cuda" else None)
        if selection_precision == "auto"
        else selection_precision
    )
    eff_compile = (
        (device.type == "cuda")
        if compile_selection_step is None
        else bool(compile_selection_step)
    )
    return eff_precision, eff_compile


def _predict_selection_arrows_for_onsets(
    onsets: np.ndarray,
    *,
    selection_model: torch.nn.Module,
    selection_exp: selection_config.SelectionExperimentConfig,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio: np.ndarray | None,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    repetition_penalty_base: float,
    note_kind_rate_control: bool,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int,
) -> list[tuple[str, str]]:
    """Run constrained Stage-2 autoregressive decoding and format note rows.

    Args:
        onsets: 1D array of onset timestamps in seconds.
        selection_model: Loaded Stage-2 selection model.
        selection_exp: Matching :class:`SelectionExperimentConfig`.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        difficulty: Difficulty label for chart conditioning.
        meter: Numeric StepMania chart meter.
        target_density: Target steps per beat.
        song_audio: Optional preloaded 100 Hz song audio feature array.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to legal hold-start classes.
        repetition_penalty_base: N-gram repetition penalty base.
        note_kind_rate_control: Apply bounded hold/jump rate control when True.
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps.
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps.
        seed: Sampling RNG seed.

    Returns:
        List of ``(timestamp_str, base4_arrow_str)`` note tuples.
    """
    times_sec, codes = _predict_selection_arrow_codes_for_onsets(
        onsets,
        selection_model=selection_model,
        selection_exp=selection_exp,
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=song_audio,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        hold_start_bias=hold_start_bias,
        repetition_penalty_base=repetition_penalty_base,
        note_kind_rate_control=note_kind_rate_control,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        seed=seed,
    )
    return _codes_to_note_rows(times_sec, codes)


def _predict_selection_ensemble_arrow_codes_for_onsets(
    onsets: np.ndarray,
    *,
    ensemble: SelectionEnsembleArrowModelWrapper,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio_map: dict[tuple[str, str], np.ndarray | None],
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    repetition_penalty_base: float,
    note_kind_rate_control: bool,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run constrained Stage-2 ensemble decoding and return ``(times_sec, codes)``."""
    charts = [
        _build_selection_chart_for_onsets(
            onsets,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio=song_audio_map[_selection_audio_cache_key(member.experiment)],
        )
        for member in ensemble.members
    ]
    loaded_pairs = [(m.model, m.experiment) for m in ensemble.members]
    ens_dev = _model_device(ensemble)
    eff_precision, eff_compile = _resolve_selection_precision_and_compile(
        ens_dev, selection_precision, compile_selection_step
    )
    codes = selection_eval.generate_chart_ensemble_autoregressive(
        loaded_pairs,
        charts,
        ensemble.weights,
        blend_mode=ensemble.blend_mode,
        device=ens_dev,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        hold_start_bias=hold_start_bias,
        enforce_validity=True,
        repetition_penalty_base=repetition_penalty_base,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        note_kind_rate_control=note_kind_rate_control,
        meta_stacker=ensemble.meta_stacker,
        precision=eff_precision,
        compile_step=eff_compile,
        seed=seed,
    )
    return _filter_nonzero_arrow_codes(charts[0].times_sec, codes)


def _predict_selection_ensemble_arrows_for_onsets(
    onsets: np.ndarray,
    *,
    ensemble: SelectionEnsembleArrowModelWrapper,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    song_audio_map: dict[tuple[str, str], np.ndarray | None],
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    repetition_penalty_base: float,
    note_kind_rate_control: bool,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int,
) -> list[tuple[str, str]]:
    """Run constrained Stage-2 ensemble autoregressive decoding and format note rows."""
    times_sec, codes = _predict_selection_ensemble_arrow_codes_for_onsets(
        onsets,
        ensemble=ensemble,
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio_map=song_audio_map,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        hold_start_bias=hold_start_bias,
        repetition_penalty_base=repetition_penalty_base,
        note_kind_rate_control=note_kind_rate_control,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        seed=seed,
    )
    return _codes_to_note_rows(times_sec, codes)


def decode_arrows_for_onsets(
    onsets: np.ndarray,
    *,
    arrow_model: Any,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    preloaded_audio: PreloadedSelectionAudio | None = None,
    use_mert_cache: bool = True,
    selection_greedy: bool = False,
    selection_temperature: float = 1.0,
    selection_top_p: float = 0.95,
    selection_kind_preserving_top_p: bool = True,
    selection_hold_bias: float = 0.0,
    selection_rep_penalty: float = 1.07,
    selection_rate_control: bool = True,
    selection_crossover_penalty: float = 1.0,
    selection_doublestep_penalty: float = 3.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode arrow codes for placed onset timestamps using Stage-2 selection.

    Args:
        onsets: 1D array of onset timestamps in seconds.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)`` pair,
            or :class:`SelectionEnsembleArrowModelWrapper`.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        difficulty: Difficulty label for chart conditioning.
        meter: Numeric StepMania chart meter.
        target_density: Target steps per beat.
        preloaded_audio: Optional :class:`PreloadedSelectionAudio` cached per song.
        audio_paths: Optional per-chart audio paths aligned with ``chart_specs``
            for cross-song super-batching (overrides ``audio_path``).
        preloaded_audios: Optional per-chart :class:`PreloadedSelectionAudio`
            sequence aligned with ``chart_specs`` (overrides ``preloaded_audio``).
        use_mert_cache: Whether to read/write the shared MERT disk cache when
            ``preloaded_audio`` is ``None``.
        selection_greedy: Use greedy argmax instead of nucleus sampling.
        selection_temperature: Softmax temperature when ``selection_greedy=False``.
        selection_top_p: Nucleus threshold when ``selection_greedy=False``.
        selection_kind_preserving_top_p: Preserve unclipped note-kind marginals
            before within-kind ``top_p`` truncation.
        selection_hold_bias: Additive logit bias applied to legal hold-start classes.
        selection_rep_penalty: N-gram repetition penalty base (``1.0`` disables).
        selection_rate_control: Apply bounded hold/jump rate control when True.
        selection_crossover_penalty: Additive logit penalty on crossover-completing
            single steps.
        selection_doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps.
        selection_precision: Inference autocast precision (``"auto"``,
            ``"fp16"``, ``"bf16"``, or ``None``).
        compile_selection_step: Enable compiled stepping during Stage-2 decoding.
        seed: Sampling RNG seed.

    Returns:
        Tuple ``(pred_times_sec, pred_codes)`` containing non-zero arrow codes
        with matching ``float64`` timestamps and ``int64`` codes.
    """
    onset_arr = np.sort(np.asarray(onsets, dtype=np.float64).reshape(-1))
    if onset_arr.size == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    loaded = (
        preloaded_audio
        if preloaded_audio is not None
        else preload_selection_audio_for_song(
            audio_path,
            arrow_model,
            use_mert_cache=use_mert_cache,
        )
    )
    if loaded.sel_ens is not None:
        assert loaded.song_audio_map is not None
        return _predict_selection_ensemble_arrow_codes_for_onsets(
            onset_arr,
            ensemble=loaded.sel_ens,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio_map=loaded.song_audio_map,
            greedy=selection_greedy,
            temperature=selection_temperature,
            top_p=selection_top_p,
            kind_preserving_top_p=selection_kind_preserving_top_p,
            hold_start_bias=selection_hold_bias,
            repetition_penalty_base=selection_rep_penalty,
            note_kind_rate_control=selection_rate_control,
            crossover_penalty=selection_crossover_penalty,
            doublestep_penalty=selection_doublestep_penalty,
            selection_precision=selection_precision,
            compile_selection_step=compile_selection_step,
            seed=seed,
        )
    assert loaded.sel_pair is not None
    return _predict_selection_arrow_codes_for_onsets(
        onset_arr,
        selection_model=loaded.sel_pair[0],
        selection_exp=loaded.sel_pair[1],
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=loaded.song_audio,
        greedy=selection_greedy,
        temperature=selection_temperature,
        top_p=selection_top_p,
        kind_preserving_top_p=selection_kind_preserving_top_p,
        hold_start_bias=selection_hold_bias,
        repetition_penalty_base=selection_rep_penalty,
        note_kind_rate_control=selection_rate_control,
        crossover_penalty=selection_crossover_penalty,
        doublestep_penalty=selection_doublestep_penalty,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        seed=seed,
    )


def decode_pack_arrows_for_onsets(
    chart_specs: collections.abc.Sequence[tuple[np.ndarray, str, int, float]],
    *,
    arrow_model: Any,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    beat_grids: collections.abc.Sequence[beat_tracking.BeatGrid | None] | None = None,
    preloaded_audio: PreloadedSelectionAudio | None = None,
    audio_paths: collections.abc.Sequence[str] | None = None,
    preloaded_audios: collections.abc.Sequence[PreloadedSelectionAudio] | None = None,
    use_mert_cache: bool = True,
    selection_greedy: bool = False,
    selection_temperature: float = 1.0,
    selection_top_p: float = 0.95,
    selection_kind_preserving_top_p: bool = True,
    selection_hold_bias: float = 0.0,
    selection_rep_penalty: float = 1.07,
    selection_rate_control: bool = True,
    selection_crossover_penalty: float = 1.0,
    selection_doublestep_penalty: float = 3.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    compile_step_inductor: bool = False,
    seeds: collections.abc.Sequence[int] | None = None,
    seed: int = 42,
    max_batch_size: int = 16,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Batch-decode arrow codes for a pack of difficulty charts sharing one song.

    Matches :func:`decode_arrows_for_onsets` with ``seed + idx`` (or explicit
    ``seeds[idx]``) per chart while reusing
    :func:`selection_eval.generate_charts_autoregressive_batched` and
    :func:`selection_eval.generate_charts_ensemble_autoregressive_batched`.

    Args:
        chart_specs: Sequence of ``(onsets, difficulty, meter, target_density)``
            entries for each chart in the pack.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)`` pair,
            or :class:`SelectionEnsembleArrowModelWrapper`.
        audio_path: Path to the source audio file.
        bpm: Fallback song BPM when ``beat_grid`` is ``None``.
        beat_grid: Optional tracked :class:`beat_tracking.BeatGrid`.
        beat_grids: Optional per-chart :class:`beat_tracking.BeatGrid` sequence
            aligned with ``chart_specs`` (overrides ``beat_grid`` / ``bpm``).
        preloaded_audio: Optional :class:`PreloadedSelectionAudio` cached per song.
        audio_paths: Optional per-chart audio paths aligned with ``chart_specs``
            for cross-song super-batching (overrides ``audio_path``).
        preloaded_audios: Optional per-chart :class:`PreloadedSelectionAudio`
            sequence aligned with ``chart_specs`` (overrides ``preloaded_audio``).
        use_mert_cache: Whether to read/write the shared MERT disk cache when
            ``preloaded_audio`` is ``None``.
        selection_greedy: Use greedy argmax instead of nucleus sampling.
        selection_temperature: Softmax temperature when ``selection_greedy=False``.
        selection_top_p: Nucleus threshold when ``selection_greedy=False``.
        selection_kind_preserving_top_p: Preserve unclipped note-kind marginals
            before within-kind ``top_p`` truncation.
        selection_hold_bias: Additive logit bias applied to legal hold-start classes.
        selection_rep_penalty: N-gram repetition penalty base (``1.0`` disables).
        selection_rate_control: Apply bounded hold/jump rate control when True.
        selection_crossover_penalty: Additive logit penalty on crossover-completing
            single steps.
        selection_doublestep_penalty: Additive logit penalty on hold-coincident
            doublestep single steps (default ``3.0``; ``0.0`` disables).
        selection_precision: Inference autocast precision (``"auto"``,
            ``"fp16"``, ``"bf16"``, or ``None``).
        compile_selection_step: Enable compiled stepping during Stage-2 decoding.
        compile_step_inductor: Inductor-compile ensemble members and combiner
            inside the fused CUDAGraph when amortized over ``>= 8`` batches.
        seeds: Optional explicit per-chart RNG seeds aligned with ``chart_specs``.
        seed: Base sampling RNG seed (chart ``i`` uses ``seed + i`` when
            ``seeds`` is ``None``).
        max_batch_size: Maximum charts decoded in one GPU batch chunk.

    Returns:
        List of ``(pred_times_sec, pred_codes)`` tuples aligned with
        ``chart_specs``.
    """
    norm_specs: list[tuple[np.ndarray, str, int, float]] = [
        (
            np.sort(np.asarray(onsets, dtype=np.float64).reshape(-1)),
            difficulty,
            int(meter),
            float(target_density),
        )
        for onsets, difficulty, meter, target_density in chart_specs
    ]
    if beat_grids is not None and len(beat_grids) != len(norm_specs):
        raise ValueError(
            f"beat_grids length ({len(beat_grids)}) must match chart_specs ({len(norm_specs)})"
        )
    if seeds is not None and len(seeds) != len(norm_specs):
        raise ValueError(
            f"seeds length ({len(seeds)}) must match chart_specs ({len(norm_specs)})"
        )
    if audio_paths is not None and len(audio_paths) != len(norm_specs):
        raise ValueError(
            f"audio_paths length ({len(audio_paths)}) must match chart_specs ({len(norm_specs)})"
        )
    if preloaded_audios is not None and len(preloaded_audios) != len(norm_specs):
        raise ValueError(
            f"preloaded_audios length ({len(preloaded_audios)}) must match chart_specs ({len(norm_specs)})"
        )

    grid_per_idx: list[beat_tracking.BeatGrid | None] = [
        beat_grids[i] if beat_grids is not None else beat_grid
        for i in range(len(norm_specs))
    ]
    bpm_per_idx: list[int] = [
        (
            max(1, min(9999, int(round(grid_per_idx[i].bpm))))  # type: ignore[union-attr]
            if (beat_grids is not None and grid_per_idx[i] is not None)
            else bpm
        )
        for i in range(len(norm_specs))
    ]
    seed_per_idx: list[int] = [
        int(seeds[i]) if seeds is not None else (int(seed) + i)
        for i in range(len(norm_specs))
    ]

    results: list[tuple[np.ndarray, np.ndarray]] = [
        (np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.int64))
        for _ in norm_specs
    ]
    non_empty_indices = [i for i, spec in enumerate(norm_specs) if spec[0].size > 0]
    if not non_empty_indices:
        return results

    loaded = (
        preloaded_audios[non_empty_indices[0]]
        if preloaded_audios is not None
        else (
            preloaded_audio
            if preloaded_audio is not None
            else preload_selection_audio_for_song(
                audio_paths[non_empty_indices[0]]
                if audio_paths is not None
                else audio_path,
                arrow_model,
                use_mert_cache=use_mert_cache,
            )
        )
    )
    eff_chunk_size = max(1, int(max_batch_size))

    if loaded.sel_ens is not None:
        sel_ens = loaded.sel_ens
        ens_dev = _model_device(sel_ens)
        eff_precision, eff_compile = _resolve_selection_precision_and_compile(
            ens_dev, selection_precision, compile_selection_step
        )
        loaded_pairs = [(m.model, m.experiment) for m in sel_ens.members]
        for start in range(0, len(non_empty_indices), eff_chunk_size):
            chunk_indices = non_empty_indices[start : start + eff_chunk_size]
            chart_variants_per_chart = []
            for orig_idx in chunk_indices:
                item_loaded = (
                    preloaded_audios[orig_idx]
                    if preloaded_audios is not None
                    else loaded
                )
                assert item_loaded.song_audio_map is not None
                item_audio_path = (
                    audio_paths[orig_idx] if audio_paths is not None else audio_path
                )
                chart_variants_per_chart.append(
                    [
                        _build_selection_chart_for_onsets(
                            norm_specs[orig_idx][0],
                            audio_path=item_audio_path,
                            bpm=bpm_per_idx[orig_idx],
                            beat_grid=grid_per_idx[orig_idx],
                            difficulty=norm_specs[orig_idx][1],
                            meter=norm_specs[orig_idx][2],
                            target_density=norm_specs[orig_idx][3],
                            song_audio=item_loaded.song_audio_map[
                                _selection_audio_cache_key(member.experiment)
                            ],
                        )
                        for member in sel_ens.members
                    ]
                )
            codes_list = selection_eval.generate_charts_ensemble_autoregressive_batched(
                loaded_pairs,
                chart_variants_per_chart,
                sel_ens.weights,
                blend_mode=sel_ens.blend_mode,
                device=ens_dev,
                greedy=selection_greedy,
                temperature=selection_temperature,
                top_p=selection_top_p,
                kind_preserving_top_p=selection_kind_preserving_top_p,
                hold_start_bias=selection_hold_bias,
                enforce_validity=True,
                repetition_penalty_base=selection_rep_penalty,
                crossover_penalty=selection_crossover_penalty,
                doublestep_penalty=selection_doublestep_penalty,
                note_kind_rate_control=selection_rate_control,
                meta_stacker=sel_ens.meta_stacker,
                precision=eff_precision,
                compile_step=eff_compile,
                compile_step_inductor=compile_step_inductor,
                seeds=[seed_per_idx[orig_idx] for orig_idx in chunk_indices],
            )
            for k, orig_idx in enumerate(chunk_indices):
                results[orig_idx] = _filter_nonzero_arrow_codes(
                    chart_variants_per_chart[k][0].times_sec, codes_list[k]
                )
        return results

    assert loaded.sel_pair is not None
    sel_model, sel_exp = loaded.sel_pair
    sel_dev = _model_device(sel_model)
    eff_precision, _ = _resolve_selection_precision_and_compile(
        sel_dev, selection_precision, compile_selection_step
    )
    for start in range(0, len(non_empty_indices), eff_chunk_size):
        chunk_indices = non_empty_indices[start : start + eff_chunk_size]
        charts = [
            _build_selection_chart_for_onsets(
                norm_specs[orig_idx][0],
                audio_path=(
                    audio_paths[orig_idx] if audio_paths is not None else audio_path
                ),
                bpm=bpm_per_idx[orig_idx],
                beat_grid=grid_per_idx[orig_idx],
                difficulty=norm_specs[orig_idx][1],
                meter=norm_specs[orig_idx][2],
                target_density=norm_specs[orig_idx][3],
                song_audio=(
                    preloaded_audios[orig_idx].song_audio
                    if preloaded_audios is not None
                    else loaded.song_audio
                ),
            )
            for orig_idx in chunk_indices
        ]
        codes_list = selection_eval.generate_charts_autoregressive_batched(
            sel_model,
            charts,
            sel_exp,
            device=sel_dev,
            batch_size=len(charts),
            greedy=selection_greedy,
            temperature=selection_temperature,
            top_p=selection_top_p,
            kind_preserving_top_p=selection_kind_preserving_top_p,
            hold_start_bias=selection_hold_bias,
            enforce_validity=True,
            repetition_penalty_base=selection_rep_penalty,
            crossover_penalty=selection_crossover_penalty,
            doublestep_penalty=selection_doublestep_penalty,
            note_kind_rate_control=selection_rate_control,
            precision=eff_precision,
            seeds=[seed_per_idx[orig_idx] for orig_idx in chunk_indices],
        )
        for k, orig_idx in enumerate(chunk_indices):
            results[orig_idx] = _filter_nonzero_arrow_codes(
                charts[k].times_sec, codes_list[k]
            )
    return results


def _safe_estimate_sample_preview(
    audio_path: str,
    beat_grid: beat_tracking.BeatGrid | None,
) -> tuple[float, float]:
    """Compute ``(sample_start, sample_length)`` when ``audio_path`` exists on disk."""
    if not audio_path or not pathlib.Path(audio_path).is_file():
        return 0.0, 15.0
    try:
        return beat_tracking.estimate_sample_preview(audio_path, beat_grid=beat_grid)
    except Exception:  # noqa: BLE001
        return 0.0, 15.0


def _predict_notes_for_onsets(
    onsets: np.ndarray,
    *,
    sel_pair: tuple[torch.nn.Module, selection_config.SelectionExperimentConfig] | None,
    sel_ens: SelectionEnsembleArrowModelWrapper | None,
    selection_song_audio: np.ndarray | None,
    selection_song_audio_map: dict[tuple[str, str], np.ndarray | None] | None,
    audio_path: str,
    bpm: int,
    beat_grid: beat_tracking.BeatGrid | None,
    difficulty: str,
    meter: int,
    target_density: float,
    selection_greedy: bool,
    selection_temperature: float,
    selection_top_p: float,
    selection_kind_preserving_top_p: bool,
    selection_hold_bias: float,
    selection_rep_penalty: float,
    selection_rate_control: bool,
    selection_crossover_penalty: float = 0.0,
    selection_doublestep_penalty: float = 0.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int,
) -> list[tuple[str, str]]:
    """Dispatch arrow decoding for one difficulty across Stage-2 ensemble or solo."""
    if sel_ens is not None:
        assert selection_song_audio_map is not None
        return _predict_selection_ensemble_arrows_for_onsets(
            onsets,
            ensemble=sel_ens,
            audio_path=audio_path,
            bpm=bpm,
            beat_grid=beat_grid,
            difficulty=difficulty,
            meter=meter,
            target_density=target_density,
            song_audio_map=selection_song_audio_map,
            greedy=selection_greedy,
            temperature=selection_temperature,
            top_p=selection_top_p,
            kind_preserving_top_p=selection_kind_preserving_top_p,
            hold_start_bias=selection_hold_bias,
            repetition_penalty_base=selection_rep_penalty,
            note_kind_rate_control=selection_rate_control,
            crossover_penalty=selection_crossover_penalty,
            doublestep_penalty=selection_doublestep_penalty,
            selection_precision=selection_precision,
            compile_selection_step=compile_selection_step,
            seed=seed,
        )
    assert sel_pair is not None
    return _predict_selection_arrows_for_onsets(
        onsets,
        selection_model=sel_pair[0],
        selection_exp=sel_pair[1],
        audio_path=audio_path,
        bpm=bpm,
        beat_grid=beat_grid,
        difficulty=difficulty,
        meter=meter,
        target_density=target_density,
        song_audio=selection_song_audio,
        greedy=selection_greedy,
        temperature=selection_temperature,
        top_p=selection_top_p,
        kind_preserving_top_p=selection_kind_preserving_top_p,
        hold_start_bias=selection_hold_bias,
        repetition_penalty_base=selection_rep_penalty,
        note_kind_rate_control=selection_rate_control,
        crossover_penalty=selection_crossover_penalty,
        doublestep_penalty=selection_doublestep_penalty,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        seed=seed,
    )


def generate_output_data(
    *,
    audio_path: str,
    song_title: str = "",
    bpm: int | None = None,
    onset_model: Any,
    arrow_model: Any,
    use_post_processing: bool = False,
    beat_tracker: str = beat_tracking.TRACKER_AUTO,
    snap_beats: bool = False,
    target_density: float = 2.0,
    meter: int = 10,
    threshold: float = 0.5,
    all_difficulties: bool = False,
    difficulties: collections.abc.Sequence[beat_tracking.DifficultyPreset]
    | None = None,
    use_mert_cache: bool = True,
    selection_greedy: bool = False,
    selection_temperature: float = 1.0,
    selection_top_p: float = 0.95,
    selection_kind_preserving_top_p: bool = True,
    selection_hold_bias: float = 0.0,
    selection_rep_penalty: float = 1.07,
    selection_rate_control: bool = True,
    selection_crossover_penalty: float = 1.0,
    selection_doublestep_penalty: float = 3.0,
    selection_precision: str | None = "auto",
    compile_selection_step: bool | None = None,
    seed: int = 42,
) -> OutputData:
    """Generate step chart data for an audio file using ITGPT placement + Stage-2 selection.

    Uses a beat-slot ITGPT-MERT placement model (with the built-in ``beat_this``
    tracker by default, or ``librosa`` fallback) to place step onsets, then
    decodes arrow patterns via a Stage-2 selection checkpoint or ensemble.

    Args:
        audio_path: Path to the input audio file.
        song_title: Song title written into the output header. Optional; when
            empty, uses the embedded audio title tag or audio filename stem.
        bpm: Optional song BPM; derived from the tracked beat grid when omitted.
        onset_model: Trained PyTorch ITGPT placement model or
            :class:`stepcovnet.beat_tracking.OnsetEnsembleModelWrapper`.
        arrow_model: Loaded Stage-2 selection wrapper, ``(model, config)``
            pair, or :class:`SelectionEnsembleArrowModelWrapper`.
        use_post_processing: Deprecated legacy parameter retained for CLI
            compatibility (unused by ITGPT placement models).
        beat_tracker: Beat tracker backend (``"auto"``, ``"beat_this"``, ``"librosa"``).
        snap_beats: Align estimated beats to audio onset-strength peaks via a
            constant song-level phase offset.
        target_density: Target steps per beat for density-conditioned ITGPT models.
        meter: Difficulty meter for meter-conditioned ITGPT models.
        threshold: Onset probability threshold.
        all_difficulties: When True, generate a full 5-difficulty pack
            (``Beginner`` through ``Challenge``) in a single beat-tracking and
            MERT pass.
        difficulties: Optional custom sequence of
            :class:`stepcovnet.beat_tracking.DifficultyPreset` overrides (implies
            multi-difficulty pack generation).
        use_mert_cache: Cache extracted MERT audio features by audio SHA-256 hash
            so subsequent runs on the same song skip MERT inference.
        selection_greedy: Use greedy argmax instead of nucleus sampling for
            Stage-2 selection models.
        selection_temperature: Softmax temperature for Stage-2 selection
            sampling when ``selection_greedy=False``.
        selection_top_p: Nucleus probability threshold for Stage-2 selection
            sampling when ``selection_greedy=False``.
        selection_kind_preserving_top_p: Preserve unclipped note-kind marginals
            before applying ``selection_top_p`` within each note kind.
        selection_hold_bias: Additive logit bias applied to legal hold-start
            classes during Stage-2 selection decoding.
        selection_rep_penalty: N-gram repetition penalty base for Stage-2
            selection decoding (``1.0`` disables).
        selection_rate_control: When True and ``selection_greedy=False``, apply
            bounded difficulty-conditioned proportional control over hold-start
            and jump rates to avoid zero-hold/zero-jump style lock-in.
        selection_crossover_penalty: Additive logit penalty on
            crossover-completing single steps during Stage-2 decoding
            (default ``1.0`` for balanced pad flow; ``0.0`` keeps unrestricted
            ITG-tech footwork).
        selection_doublestep_penalty: Additive logit penalty on
            hold-coincident doublestep single steps during Stage-2 decoding
            (default ``3.0``; ``0.0`` disables).
        selection_precision: Inference autocast precision for Stage-2 selection
            (``"auto"`` uses mixed precision on CUDA and fp32 on CPU).
        compile_selection_step: Enable static-bucket CUDA Graph / compiled
            stepping during Stage-2 decoding (defaults to True on CUDA).
        seed: Sampling seed for Stage-2 selection decoding.

    Returns:
        Populated :class:`OutputData`.

    Raises:
        ValueError: If ``onset_model`` or ``arrow_model`` is unsupported,
            ``difficulties`` is empty, or no onsets are predicted.
    """
    del use_post_processing
    if not _is_itgpt_placement_model(onset_model):
        raise ValueError(
            "Expected a beat-slot ITGPT placement onset model, got "
            f"{type(onset_model).__name__}"
        )
    sel_ens = _unpack_selection_arrow_ensemble(arrow_model)
    sel_pair = (
        None if sel_ens is not None else _unpack_selection_arrow_model(arrow_model)
    )
    if sel_ens is None and sel_pair is None:
        raise ValueError(
            "Expected a Stage-2 selection wrapper, (model, config) pair, or "
            f"ensemble, got {type(arrow_model).__name__}"
        )

    pack_mode = bool(all_difficulties or difficulties is not None)
    meta = audio_metadata.read_audio_metadata(audio_path)
    resolved_title = (
        song_title.strip() or meta.title or pathlib.Path(audio_path).stem or "Untitled"
    )

    if pack_mode:
        presets = (
            tuple(difficulties)
            if difficulties is not None
            else beat_tracking.DEFAULT_DIFFICULTY_PACK
        )
        if not presets:
            raise ValueError("difficulties must contain at least one DifficultyPreset")

        onsets_by_diff, beat_grid = beat_tracking.predict_itgpt_pack_from_audio(
            audio_path,
            onset_model,
            difficulties=presets,
            beat_tracker=beat_tracker,
            snap_beats=snap_beats,
            threshold=threshold,
            use_mert_cache=use_mert_cache,
            device=_model_device(onset_model),
        )
        if bpm is None:
            bpm = max(1, min(9999, int(round(beat_grid.bpm))))

        selection_song_audio = (
            _load_selection_song_audio(
                audio_path,
                sel_pair[1],
                device=_model_device(sel_pair[0]),
                use_mert_cache=use_mert_cache,
            )
            if sel_pair is not None
            else None
        )
        selection_song_audio_map = (
            _load_selection_song_audio_map(
                audio_path,
                [m.experiment for m in sel_ens.members],
                device=_model_device(sel_ens),
                use_mert_cache=use_mert_cache,
            )
            if sel_ens is not None
            else None
        )
        notes_by_diff: dict[str, list[tuple[str, str]]] = {}
        for preset in presets:
            if not onsets_by_diff[preset.name].shape[0]:
                raise ValueError("Failed to predict any onsets for the audio file.")
        if sel_ens is not None:
            assert selection_song_audio_map is not None
            chart_variants_per_preset = [
                [
                    _build_selection_chart_for_onsets(
                        onsets_by_diff[preset.name],
                        audio_path=audio_path,
                        bpm=int(bpm),
                        beat_grid=beat_grid,
                        difficulty=preset.name,
                        meter=int(preset.meter),
                        target_density=preset.resolve_target_density(float(bpm)),
                        song_audio=selection_song_audio_map[
                            _selection_audio_cache_key(member.experiment)
                        ],
                    )
                    for member in sel_ens.members
                ]
                for preset in presets
            ]
            ens_dev = _model_device(sel_ens)
            eff_precision, eff_compile = _resolve_selection_precision_and_compile(
                ens_dev, selection_precision, compile_selection_step
            )
            loaded_pairs = [(m.model, m.experiment) for m in sel_ens.members]
            codes_list = selection_eval.generate_charts_ensemble_autoregressive_batched(
                loaded_pairs,
                chart_variants_per_preset,
                sel_ens.weights,
                blend_mode=sel_ens.blend_mode,
                device=ens_dev,
                greedy=selection_greedy,
                temperature=selection_temperature,
                top_p=selection_top_p,
                kind_preserving_top_p=selection_kind_preserving_top_p,
                hold_start_bias=selection_hold_bias,
                enforce_validity=True,
                repetition_penalty_base=selection_rep_penalty,
                crossover_penalty=selection_crossover_penalty,
                doublestep_penalty=selection_doublestep_penalty,
                note_kind_rate_control=selection_rate_control,
                meta_stacker=sel_ens.meta_stacker,
                precision=eff_precision,
                compile_step=eff_compile,
                seeds=[int(seed) + p_idx for p_idx in range(len(presets))],
            )
            for p_idx, preset in enumerate(presets):
                notes_by_diff[preset.name] = _codes_to_note_rows(
                    chart_variants_per_preset[p_idx][0].times_sec, codes_list[p_idx]
                )
        else:
            assert sel_pair is not None
            charts = [
                _build_selection_chart_for_onsets(
                    onsets_by_diff[preset.name],
                    audio_path=audio_path,
                    bpm=int(bpm),
                    beat_grid=beat_grid,
                    difficulty=preset.name,
                    meter=int(preset.meter),
                    target_density=preset.resolve_target_density(float(bpm)),
                    song_audio=selection_song_audio,
                )
                for preset in presets
            ]
            sel_dev = _model_device(sel_pair[0])
            eff_precision, _ = _resolve_selection_precision_and_compile(
                sel_dev, selection_precision, compile_selection_step
            )
            codes_list = selection_eval.generate_charts_autoregressive_batched(
                sel_pair[0],
                charts,
                sel_pair[1],
                device=sel_dev,
                batch_size=len(charts),
                greedy=selection_greedy,
                temperature=selection_temperature,
                top_p=selection_top_p,
                kind_preserving_top_p=selection_kind_preserving_top_p,
                hold_start_bias=selection_hold_bias,
                enforce_validity=True,
                repetition_penalty_base=selection_rep_penalty,
                crossover_penalty=selection_crossover_penalty,
                doublestep_penalty=selection_doublestep_penalty,
                note_kind_rate_control=selection_rate_control,
                precision=eff_precision,
                seed=int(seed),
            )
            for p_idx, preset in enumerate(presets):
                notes_by_diff[preset.name] = _codes_to_note_rows(
                    charts[p_idx].times_sec, codes_list[p_idx]
                )

        sample_start, sample_length = _safe_estimate_sample_preview(
            audio_path, beat_grid
        )
        return OutputData(
            title=resolved_title,
            bpm=int(bpm),
            notes=notes_by_diff,
            offset=beat_grid.sm_offset_sec,
            beat_grid=beat_grid,
            meters={preset.name: int(preset.meter) for preset in presets},
            sample_start=sample_start,
            sample_length=sample_length,
            subtitle=meta.subtitle,
            artist=meta.artist,
            genre=meta.genre,
            cover_art_bytes=meta.cover_art_bytes,
            cover_art_ext=meta.cover_art_ext,
        )

    onsets, beat_grid = beat_tracking.predict_itgpt_onsets_from_audio(
        audio_path,
        onset_model,
        beat_tracker=beat_tracker,
        snap_beats=snap_beats,
        target_density=target_density,
        meter=meter,
        threshold=threshold,
        use_mert_cache=use_mert_cache,
        device=_model_device(onset_model),
    )
    if bpm is None:
        bpm = max(1, min(9999, int(round(beat_grid.bpm))))

    if not onsets.shape[0]:
        raise ValueError("Failed to predict any onsets for the audio file.")

    selection_song_audio = (
        _load_selection_song_audio(
            audio_path,
            sel_pair[1],
            device=_model_device(sel_pair[0]),
            use_mert_cache=use_mert_cache,
        )
        if sel_pair is not None
        else None
    )
    selection_song_audio_map = (
        _load_selection_song_audio_map(
            audio_path,
            [m.experiment for m in sel_ens.members],
            device=_model_device(sel_ens),
            use_mert_cache=use_mert_cache,
        )
        if sel_ens is not None
        else None
    )
    challenge_notes = _predict_notes_for_onsets(
        onsets,
        sel_pair=sel_pair,
        sel_ens=sel_ens,
        selection_song_audio=selection_song_audio,
        selection_song_audio_map=selection_song_audio_map,
        audio_path=audio_path,
        bpm=int(bpm),
        beat_grid=beat_grid,
        difficulty="challenge",
        meter=int(meter),
        target_density=float(target_density),
        selection_greedy=selection_greedy,
        selection_temperature=selection_temperature,
        selection_top_p=selection_top_p,
        selection_kind_preserving_top_p=selection_kind_preserving_top_p,
        selection_hold_bias=selection_hold_bias,
        selection_rep_penalty=selection_rep_penalty,
        selection_rate_control=selection_rate_control,
        selection_crossover_penalty=selection_crossover_penalty,
        selection_doublestep_penalty=selection_doublestep_penalty,
        selection_precision=selection_precision,
        compile_selection_step=compile_selection_step,
        seed=int(seed),
    )

    sample_start, sample_length = _safe_estimate_sample_preview(audio_path, beat_grid)
    return OutputData(
        title=resolved_title,
        bpm=int(bpm),
        notes={"Challenge": challenge_notes},
        offset=beat_grid.sm_offset_sec,
        beat_grid=beat_grid,
        sample_start=sample_start,
        sample_length=sample_length,
        subtitle=meta.subtitle,
        artist=meta.artist,
        genre=meta.genre,
        cover_art_bytes=meta.cover_art_bytes,
        cover_art_ext=meta.cover_art_ext,
    )


__all__ = [
    "OutputData",
    "PreloadedSelectionAudio",
    "SelectionArrowModelWrapper",
    "SelectionEnsembleArrowModelWrapper",
    "StepManiaFolderExport",
    "_int_to_base4_string",
    "decode_arrows_for_onsets",
    "decode_pack_arrows_for_onsets",
    "export_stepmania_song_folder",
    "generate_output_data",
    "load_arrow_model_auto",
    "load_arrow_models_auto",
    "preload_selection_audio_for_song",
    "sanitize_song_folder_name",
]
