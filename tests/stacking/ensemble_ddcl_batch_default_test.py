from __future__ import annotations

import inspect

from stepcovnet.stacking.ensemble import cache, cli, runner


def test_ensemble_cli_ddcl_batch_size_defaults_to_none_for_vram_autoresolve() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["--checkpoints", "a.pt", "b.pt"])
    assert args.ddcl_batch_size is None


def test_ensemble_helpers_default_ddcl_batch_size_to_none() -> None:
    for fn in (
        cache.collect_single_model_chart_logits,
        cache.collect_ensemble_chart_logits,
        runner.evaluate_teacher_forced_ensemble,
        runner.evaluate_selection_ensemble,
    ):
        sig = inspect.signature(fn)
        assert sig.parameters["ddcl_batch_size"].default is None
