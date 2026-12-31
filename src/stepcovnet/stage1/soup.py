"""Weight souping helpers for same-trajectory Stage-1 ITGPT placement checkpoints."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.dataset_prep import training_index
from stepcovnet.stage1 import (
    config,
    constants,
    datasets,
    diagnostics,
    evaluation,
    trainers,
)
from stepcovnet.stage1.models import families as arch_families
from stepcovnet.stage1.models.baselines import itgpt as models

_SKIP_EXTRA_KEYS = frozenset(
    {
        "model_config",
        "state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "scaler_state_dict",
    }
)


def _normalize_model_config(raw_cfg: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    cfg = dict(raw_cfg)
    for retired_key in trainers._RETIRED_MODEL_CONFIG_KEYS:
        if bool(cfg.pop(retired_key, False)):
            raise ValueError(
                f"Checkpoint uses retired ablation flag {retired_key}=True "
                "which is no longer supported"
            )
    arch = str(cfg.pop("arch", constants.MODEL_ARCH_ITGPT))
    return arch, cfg


def _build_model_from_normalized(
    arch: str,
    model_kwargs: Mapping[str, Any],
) -> nn.Module:
    if arch == constants.MODEL_ARCH_ITGPT:
        return models.build_itgpt_placement_model(**model_kwargs)
    return arch_families.build_arch_model(arch, **model_kwargs)


def load_raw_itgpt_payload(
    path: pathlib.Path,
) -> tuple[str, dict[str, Any], dict[str, torch.Tensor], dict[str, Any]]:
    """Load and validate a Stage-1 placement checkpoint payload on CPU."""
    payload = trainers.pc.load_state_payload(path)
    if (
        not isinstance(payload, dict)
        or "model_config" not in payload
        or not isinstance(payload["model_config"], Mapping)
        or "state_dict" not in payload
        or not isinstance(payload["state_dict"], Mapping)
        or not payload["state_dict"]
    ):
        raise ValueError(
            f"Checkpoint {path} is not a valid Stage-1 placement checkpoint "
            "(expected non-empty 'model_config' and 'state_dict')"
        )
    arch, model_kwargs = _normalize_model_config(payload["model_config"])
    state_dict = {
        str(k): v
        for k, v in payload["state_dict"].items()
        if isinstance(v, torch.Tensor)
    }
    if len(state_dict) != len(payload["state_dict"]):
        raise ValueError(f"Checkpoint {path} contains non-tensor entries in state_dict")
    extra_meta = {
        str(k): v for k, v in payload.items() if str(k) not in _SKIP_EXTRA_KEYS
    }
    return arch, model_kwargs, state_dict, extra_meta


def validate_soup_compatibility(
    ref_arch: str,
    ref_kwargs: Mapping[str, Any],
    ref_state: Mapping[str, torch.Tensor],
    other_arch: str,
    other_kwargs: Mapping[str, Any],
    other_state: Mapping[str, torch.Tensor],
    *,
    ref_path: pathlib.Path,
    other_path: pathlib.Path,
) -> None:
    """Validate strict architecture, config, key, dtype-kind, and shape match."""
    if ref_arch != other_arch:
        raise ValueError(
            f"model_arch mismatch between {ref_path} ({ref_arch!r}) and "
            f"{other_path} ({other_arch!r})"
        )
    if dict(ref_kwargs) != dict(other_kwargs):
        raise ValueError(
            f"model_config mismatch between {ref_path} and {other_path} "
            f"for model_arch={ref_arch!r}: {dict(ref_kwargs)!r} vs {dict(other_kwargs)!r}"
        )
    ref_keys = list(ref_state.keys())
    other_keys = list(other_state.keys())
    if ref_keys != other_keys:
        raise ValueError(f"state_dict keys differ between {ref_path} and {other_path}")
    for key in ref_keys:
        ref_t = ref_state[key]
        other_t = other_state[key]
        if ref_t.shape != other_t.shape:
            raise ValueError(
                f"Tensor shape mismatch on {key!r} between {ref_path} and "
                f"{other_path}: {tuple(ref_t.shape)} vs {tuple(other_t.shape)}"
            )
        if ref_t.is_floating_point() != other_t.is_floating_point():
            raise ValueError(
                f"Tensor floating/non-floating mismatch on {key!r} between "
                f"{ref_path} and {other_path}: {ref_t.dtype} vs {other_t.dtype}"
            )
        if not ref_t.is_floating_point() and ref_t.dtype != other_t.dtype:
            raise ValueError(
                f"Non-floating tensor dtype mismatch on {key!r} between "
                f"{ref_path} and {other_path}: {ref_t.dtype} vs {other_t.dtype}"
            )


def resolve_soup_weights(
    n_checkpoints: int,
    raw_weights: Sequence[float] | None,
) -> list[float]:
    """Validate and normalize non-negative checkpoint soup weights to sum to 1."""
    if n_checkpoints < 1:
        raise ValueError(f"n_checkpoints must be >= 1, got {n_checkpoints}")
    if raw_weights is None:
        return [1.0 / float(n_checkpoints)] * n_checkpoints
    weights = [float(w) for w in raw_weights]
    if len(weights) != n_checkpoints:
        raise ValueError(
            f"--weights count ({len(weights)}) must match --checkpoints "
            f"({n_checkpoints})"
        )
    if any(w < 0.0 or not np.isfinite(w) for w in weights):
        raise ValueError(f"Weights must be finite and non-negative, got {weights}")
    total = float(sum(weights))
    if total <= 0.0:
        raise ValueError(f"Weight sum must be positive, got {total}")
    return [w / total for w in weights]


def average_state_dicts(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    weights: Sequence[float] | None = None,
) -> dict[str, torch.Tensor]:
    """Compute weighted average of compatible PyTorch ``state_dict`` mappings."""
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    norm_w = resolve_soup_weights(len(state_dicts), weights)
    ref = state_dicts[0]
    ref_keys = list(ref.keys())
    for idx, sd in enumerate(state_dicts[1:], start=1):
        if list(sd.keys()) != ref_keys:
            raise ValueError(f"state_dict[{idx}] keys differ from state_dict[0]")
        for key in ref_keys:
            ref_t = ref[key]
            cur_t = sd[key]
            if cur_t.shape != ref_t.shape:
                raise ValueError(
                    f"Tensor shape mismatch on {key!r} at index {idx}: "
                    f"{tuple(cur_t.shape)} vs {tuple(ref_t.shape)}"
                )
            if cur_t.is_floating_point() != ref_t.is_floating_point():
                raise ValueError(
                    f"Tensor floating/non-floating mismatch on {key!r} at index "
                    f"{idx}: {cur_t.dtype} vs {ref_t.dtype}"
                )

    out: dict[str, torch.Tensor] = {}
    for key, ref_t in ref.items():
        if ref_t.is_floating_point():
            acc = torch.zeros(ref_t.shape, dtype=torch.float32)
            for w, sd in zip(norm_w, state_dicts, strict=True):
                if w > 0.0:
                    acc.add_(sd[key].detach().cpu().to(torch.float32), alpha=float(w))
            out[key] = acc.to(dtype=ref_t.dtype)
        else:
            out[key] = ref_t.detach().cpu().clone()
    return out


def soup_itgpt_checkpoints(
    checkpoint_paths: Sequence[str | pathlib.Path],
    output_path: str | pathlib.Path,
    *,
    config_path: str | pathlib.Path | None = None,
    weights: Sequence[float] | None = None,
    run_eval: bool = False,
    split: str = training_index.SPLIT_VAL,
    diagnose_grounding: bool = False,
    error_breakdown: bool = False,
    save_val_probs: str | pathlib.Path | None = None,
    threshold: float = constants.THRESHOLD_05,
    device: str = "auto",
    batch_size: int = 4,
    report_json: str | pathlib.Path | None = None,
    self_cond_passes: int = 1,
    self_cond_mask_ratio: float = 0.0,
    self_cond_blend: float = 1.0,
    datasets_mod: Any = None,
) -> dict[str, Any]:
    """Average 2+ compatible Stage-1 checkpoints and optionally evaluate the soup."""
    if len(checkpoint_paths) < 2:
        raise ValueError(
            f"--checkpoints requires at least 2 paths, got {len(checkpoint_paths)}"
        )
    need_eval = bool(
        run_eval or diagnose_grounding or error_breakdown or bool(save_val_probs)
    )
    cfg_str = str(config_path).strip() if config_path is not None else ""
    if need_eval and not cfg_str:
        raise ValueError(
            "--config is required when --eval, --diagnose_grounding, "
            "--error_breakdown, or --save_val_probs is enabled"
        )

    paths = [pathlib.Path(p) for p in checkpoint_paths]
    ref_arch, ref_kwargs, ref_state, ref_extra = load_raw_itgpt_payload(paths[0])
    loaded_states: list[dict[str, torch.Tensor]] = [ref_state]
    source_extras: list[dict[str, Any]] = [ref_extra]
    for path_i in paths[1:]:
        arch_i, kwargs_i, state_i, extra_i = load_raw_itgpt_payload(path_i)
        validate_soup_compatibility(
            ref_arch,
            ref_kwargs,
            ref_state,
            arch_i,
            kwargs_i,
            state_i,
            ref_path=paths[0],
            other_path=path_i,
        )
        loaded_states.append(state_i)
        source_extras.append(extra_i)

    experiment: config.ItgptExperimentConfig | None = None
    if cfg_str:
        experiment = config.ItgptExperimentConfig.from_json(cfg_str)
        if experiment.model.model_arch != ref_arch:
            raise ValueError(
                f"Config model_arch {experiment.model.model_arch!r} does not match "
                f"checkpoint model_arch {ref_arch!r}"
            )

    soup_weights = resolve_soup_weights(len(loaded_states), weights)
    soup_mode = "weighted" if weights is not None else "uniform"
    soup_sources = [str(p) for p in paths]
    soup_state = average_state_dicts(loaded_states, soup_weights)

    soup_model = _build_model_from_normalized(ref_arch, ref_kwargs)
    soup_model.load_state_dict(soup_state, strict=True)
    soup_model.eval()

    extra_meta: dict[str, Any] = dict(ref_extra)
    if "beat_hmm_params" not in extra_meta:
        for extra_i in source_extras:
            cand_hmm = trainers.deserialize_beat_hmm_params(
                extra_i.get("beat_hmm_params")
            )
            if cand_hmm is not None:
                extra_meta["beat_hmm_params"] = trainers.serialize_beat_hmm_params(
                    cand_hmm
                )
                break
    if "epoch" in ref_extra:
        extra_meta["ref_epoch"] = ref_extra["epoch"]
    source_epochs = [extra_i.get("epoch") for extra_i in source_extras]
    if any(ep is not None for ep in source_extras if "epoch" in ep):
        extra_meta["source_epochs"] = source_epochs
    extra_meta.update(
        {
            "soup_sources": soup_sources,
            "soup_weights": soup_weights,
            "soup_mode": soup_mode,
            "soup_arch": ref_arch,
        }
    )

    out_pt = pathlib.Path(output_path)
    trainers.save_checkpoint(soup_model, out_pt, extra=extra_meta)

    summary: dict[str, Any] = {
        "output_path": str(out_pt),
        "model_arch": ref_arch,
        "model_config": soup_model.model_config()  # type: ignore[operator]
        if hasattr(soup_model, "model_config")
        else {"arch": ref_arch, **ref_kwargs},
        "soup_sources": soup_sources,
        "soup_weights": soup_weights,
        "soup_mode": soup_mode,
    }
    if "extra_state" in extra_meta:
        summary["preserved_extra_state"] = True
    if "source_epochs" in extra_meta:
        summary["source_epochs"] = extra_meta["source_epochs"]

    if need_eval:
        assert experiment is not None
        ds_mod = datasets if datasets_mod is None else datasets_mod
        target_device = runtime.resolve_device(device)
        soup_model.to(target_device)
        charts = ds_mod.load_split_charts(experiment.dataset, split)
        eval_batch_size = max(1, int(batch_size))
        save_probs_str = (
            str(save_val_probs).strip() if save_val_probs is not None else ""
        )
        none_preds, hs_preds, he_preds = evaluation.predict_charts_slots_and_holds(
            soup_model,
            charts,
            max_beats=experiment.dataset.max_beats,
            batch_size=eval_batch_size,
            include_hold_probs=bool(save_probs_str),
            self_cond_passes=int(self_cond_passes),
            self_cond_mask_ratio=float(self_cond_mask_ratio),
            self_cond_blend=float(self_cond_blend),
        )
        if save_probs_str:
            npz_path = evaluation.save_val_probs_npz(
                save_probs_str,
                charts,
                none_preds,
                hold_start_probs=hs_preds,
                hold_end_probs=he_preds,
            )
            summary["val_probs_path"] = str(npz_path)

        slot_report = evaluation.evaluate_slot48(
            soup_model,
            charts,
            seed=experiment.run.seed,
            max_beats=experiment.dataset.max_beats,
            none_predictions=none_preds,
            batch_size=eval_batch_size,
        )
        summary["eval"] = evaluation.report_as_dict(slot_report, weights="soup")

        if diagnose_grounding:
            grounding_report = evaluation.evaluate_audio_grounding(
                soup_model,
                charts,
                threshold=threshold,
                max_beats=experiment.dataset.max_beats,
                seed=experiment.run.seed,
                batch_size=eval_batch_size,
                none_predictions=none_preds,
                self_cond_passes=int(self_cond_passes),
                self_cond_mask_ratio=float(self_cond_mask_ratio),
                self_cond_blend=float(self_cond_blend),
            )
            summary["grounding"] = grounding_report.as_dict()

        if error_breakdown:
            breakdown_report = diagnostics.error_breakdown_from_predictions(
                charts,
                none_preds,
                threshold=threshold,
            )
            summary["error_breakdown"] = breakdown_report.as_dict()

    if report_json is not None and str(report_json).strip():
        report_path = pathlib.Path(report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


__all__ = [
    "average_state_dicts",
    "load_raw_itgpt_payload",
    "resolve_soup_weights",
    "soup_itgpt_checkpoints",
    "validate_soup_compatibility",
]
