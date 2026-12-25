from __future__ import annotations

import pathlib
import tempfile
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import numpy as np

from tools.research import visualize_arrow_plots


def test_all_arrow_plot_functions_empty_save_and_show() -> None:
    empty_agg = {
        "all_note_kinds": np.array([0], dtype=np.int64),
        "all_arrow_codes": np.array([0], dtype=np.int64),
        "column_activity": np.zeros(4, dtype=np.int64),
        "valid_charts": 0,
        "invalid_charts": 0,
        "steps_per_chart": np.array([1], dtype=np.int64),
        "all_chord_sizes": np.array([], dtype=np.int64),
        "bpms": np.array([], dtype=np.float64),
        "chart_durations": np.array([], dtype=np.float64),
        "inter_step_intervals": np.array([], dtype=np.float64),
        "steps_per_second": np.array([], dtype=np.float64),
        "per_step_time_norm": np.array([], dtype=np.float64),
        "per_step_note_kind": np.array([], dtype=np.int64),
        "per_step_interval": np.array([], dtype=np.float64),
        "per_step_chord_size": np.array([], dtype=np.int64),
    }
    full_agg = {
        "all_note_kinds": np.array([0, 1, 2, 3, 4, 5], dtype=np.int64),
        "all_arrow_codes": np.array([0, 1, 4, 16, 64, 65], dtype=np.int64),
        "column_activity": np.array([1, 2, 3, 4], dtype=np.int64),
        "valid_charts": 2,
        "invalid_charts": 1,
        "steps_per_chart": np.array([4, 8], dtype=np.int64),
        "all_chord_sizes": np.array([1, 2, 3], dtype=np.int64),
        "bpms": np.array([120.0, 150.0], dtype=np.float64),
        "chart_durations": np.array([30.0, 60.0], dtype=np.float64),
        "inter_step_intervals": np.array([0.2, 0.5, 1.2], dtype=np.float64),
        "steps_per_second": np.array([2.0, 4.0], dtype=np.float64),
        "per_step_time_norm": np.array([0.05, 0.25, 0.5, 0.95], dtype=np.float64),
        "per_step_note_kind": np.array([1, 2, 3, 4], dtype=np.int64),
        "per_step_interval": np.array([0.1, np.nan, 0.4, 2.0], dtype=np.float64),
        "per_step_chord_size": np.array([0, 1, 2, 3], dtype=np.int64),
    }

    plot_fns = (
        visualize_arrow_plots.plot_note_kind,
        visualize_arrow_plots.plot_per_column_activity,
        visualize_arrow_plots.plot_chart_validity,
        visualize_arrow_plots.plot_steps_per_chart,
        visualize_arrow_plots.plot_chord_size,
        visualize_arrow_plots.plot_bpm,
        visualize_arrow_plots.plot_chart_duration,
        visualize_arrow_plots.plot_inter_step_interval,
        visualize_arrow_plots.plot_steps_per_second,
        visualize_arrow_plots.plot_time_bin_vs_note_kind,
        visualize_arrow_plots.plot_interval_vs_note_kind,
        visualize_arrow_plots.plot_time_bin_vs_chord_size,
        visualize_arrow_plots.plot_interval_vs_chord_size,
        visualize_arrow_plots.plot_time_vs_note_kind_strip,
    )
    with (
        tempfile.TemporaryDirectory() as tmp,
        mock.patch.object(
            visualize_arrow_plots.plt, "show", autospec=True
        ) as mock_show,
    ):
        out_dir = pathlib.Path(tmp)
        visualize_arrow_plots.plot_top_arrow_types(empty_agg, 2, None, False)
        visualize_arrow_plots.plot_top_arrow_types(full_agg, 2, str(out_dir), True)
        visualize_arrow_plots.plot_top_arrow_types(full_agg, 10, None, False)
        for fn in plot_fns:
            fn(empty_agg, None, False)
            fn(full_agg, str(out_dir), True)
            fn(full_agg, None, False)
        assert mock_show.call_count == len(plot_fns) + 1
        assert len(list(out_dir.glob("*.png"))) == len(plot_fns) + 1
