"""Selection model builder and checkpoint save/load helpers."""

from __future__ import annotations

import os
import pathlib
import threading
from typing import Any

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.models.baselines import ddc, ddcl, itgpt


def is_attention_seq_model(model: nn.Module) -> bool:
    """Return True if ``model`` is an ITGPT, GLA-hybrid, K4-GLA, or K4-ITGPT model."""
    from stepcovnet.stage2.models.families import gla as gla_model  # noqa: PLC0415
    from stepcovnet.stage2.models.families import k4_itgpt_model  # noqa: PLC0415

    raw = getattr(model, "_orig_mod", model)
    return isinstance(
        raw,
        (
            itgpt.ItgptSelectionModel,
            gla_model.GlaHybridSelectionModel,
            gla_model.K4StreamGlaSelectionModel,
            k4_itgpt_model.K4StreamItgptSelectionModel,
        ),
    )


def build_selection_model(
    experiment: config.SelectionExperimentConfig,
) -> nn.Module:
    """Instantiate the configured DDC, DDCL, or ITGPT step selection model.

    Args:
        experiment: Full selection experiment configuration.

    Returns:
        Initialized PyTorch ``nn.Module``.

    Raises:
        ValueError: If ``model_type`` is unrecognized or Motif v3 flags lack
            ``dataset.use_motif_input=True``.
    """
    ds = experiment.dataset
    mc = experiment.model
    if (mc.use_motif_v3_attention or mc.use_motif_v3_pointer_copy) and not (
        ds.use_motif_input
    ):
        raise ValueError(
            "use_motif_v3_attention and use_motif_v3_pointer_copy require "
            "dataset.use_motif_input=True"
        )
    if mc.use_ddc_step_mert and ds.audio_feature_type != constants.AUDIO_TYPE_MERT:
        raise ValueError(
            "use_ddc_step_mert=True requires dataset.audio_feature_type == 'mert'"
        )
    v3_attn = bool(
        mc.use_motif_v3_attention or (ds.use_motif_input and ds.motif_version >= 3)
    )
    v3_ptr = bool(mc.use_motif_v3_pointer_copy and ds.use_motif_input)
    v3_cand_dim = config.effective_motif_v3_cand_dim(ds, mc)
    if mc.model_type == constants.MODEL_TYPE_DDC:
        return ddc.DdcSelectionModel(
            aux_dim=ds.aux_dim,
            lstm_units=mc.lstm_units,
            lstm_layers=mc.lstm_layers,
            dropout_rate=mc.dropout_rate,
            use_bag_of_arrows=mc.use_bag_of_arrows,
            use_aux_head_skip=mc.use_ddc_aux_head_skip,
            aux_head_skip_dim=mc.ddc_aux_head_skip_dim,
            use_motif_v3_attention=v3_attn,
            use_motif_v3_pointer_copy=v3_ptr,
            motif_v3_dim=mc.motif_v3_dim,
            motif_v3_cand_dim=v3_cand_dim,
            use_biaudio_encoder=mc.use_biaudio_encoder,
            biaudio_layers=mc.biaudio_layers,
            biaudio_dim=mc.biaudio_dim,
            audio_aux_indices=ds.audio_aux_indices,
            use_ddc_step_mert=mc.use_ddc_step_mert,
            mert_dim=mc.mert_dim,
            ddc_step_mert_dim=mc.ddc_step_mert_dim,
            ddc_step_mert_bottleneck_dim=mc.ddc_step_mert_bottleneck_dim,
            ddc_step_mert_dropout=mc.ddc_step_mert_dropout,
            use_causal_song_memory=mc.use_causal_song_memory,
            causal_song_memory_dim=mc.causal_song_memory_dim,
            mtp_horizons=mc.mtp_horizons,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    if mc.model_type in constants.DDCL_MODEL_TYPES:
        shared_ddcl_kw: dict[str, Any] = {
            "aux_dim": ds.aux_dim,
            "audio_feature_type": ds.audio_feature_type,
            "audio_radius": ds.audio_radius,
            "lstm_units": mc.lstm_units,
            "lstm_layers": mc.lstm_layers,
            "lstm_dropout": mc.lstm_dropout,
            "convlstm_filters": mc.convlstm_filters,
            "fc_dims": mc.fc_dims,
            "fc_dropout": mc.fc_dropout,
            "use_bag_of_arrows": mc.use_bag_of_arrows,
            "use_cnn_audio": mc.use_cnn_audio,
            "use_future_rhythm": mc.use_ddcl_future_rhythm,
            "use_target_aux_skip": mc.use_ddcl_target_aux_skip,
            "target_aux_skip_dim": mc.ddcl_target_aux_skip_dim,
            "mert_dim": mc.mert_dim,
            "mert_hidden_dim": mc.ddcl_mert_hidden_dim,
            "use_motif_v3_attention": v3_attn,
            "use_motif_v3_pointer_copy": v3_ptr,
            "motif_v3_dim": mc.motif_v3_dim,
            "motif_v3_cand_dim": v3_cand_dim,
            "use_biaudio_encoder": mc.use_biaudio_encoder,
            "biaudio_layers": mc.biaudio_layers,
            "audio_aux_indices": ds.audio_aux_indices,
            "mtp_horizons": mc.mtp_horizons,
            "use_causal_song_memory": mc.use_causal_song_memory,
            "causal_song_memory_dim": mc.causal_song_memory_dim,
        }
        if mc.model_type == constants.MODEL_TYPE_K4_DDCL:
            from stepcovnet.stage2.models.families import k4_ddcl_model  # noqa: PLC0415

            return k4_ddcl_model.K4StreamDdclSelectionModel(
                **shared_ddcl_kw,
                hold_state_slice=ds.hold_state_slice,
                panel_recency_slice=ds.panel_recency_slice,
                motif_slice=ds.motif_slice,
                foot_stance_slice=ds.foot_stance_slice,
                ddcl_attn_layers=mc.ddcl_attn_layers,
                ddcl_attn_heads=mc.ddcl_attn_heads,
            )
        return ddcl.DdclSelectionModel(
            **shared_ddcl_kw,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    if mc.model_type == constants.MODEL_TYPE_ITGPT:
        return itgpt.ItgptSelectionModel(
            aux_dim=ds.aux_dim,
            audio_feature_type=ds.audio_feature_type,
            context_len=ds.context_len,
            audio_radius=ds.audio_radius,
            d_model=mc.d_model,
            n_heads=mc.n_heads,
            n_audio_layers=mc.n_audio_layers,
            n_pre_cross_layers=mc.n_pre_cross_layers,
            n_cross_layers=mc.n_cross_layers,
            n_post_cross_layers=mc.n_post_cross_layers,
            cnn_hidden=mc.cnn_hidden,
            dropout=mc.dropout_rate,
            audio_dropout=mc.audio_dropout,
            use_rvq=mc.use_rvq,
            rvq_num_quantizers=mc.rvq_num_quantizers,
            rvq_codebook_size=mc.rvq_codebook_size,
            rvq_commitment_weight=mc.rvq_commitment_weight,
            use_small_audio_encoder=mc.use_small_audio_encoder,
            use_mert_attack_sustain=mc.use_mert_attack_sustain,
            use_abs_pos=mc.use_abs_pos,
            use_aligned_audio_fusion=mc.use_aligned_audio_fusion,
            use_factored_step_input=mc.use_factored_step_input,
            use_aux_head_skip=mc.use_itgpt_aux_head_skip,
            aux_head_skip_dim=mc.itgpt_aux_head_skip_dim,
            audio_aux_indices=ds.audio_aux_indices,
            prophetnet_horizons=mc.prophetnet_horizons,
            mert_dim=mc.mert_dim,
            use_motif_v3_attention=v3_attn,
            use_motif_v3_pointer_copy=v3_ptr,
            motif_v3_dim=mc.motif_v3_dim,
            motif_v3_cand_dim=v3_cand_dim,
            use_biaudio_encoder=mc.use_biaudio_encoder,
            biaudio_layers=mc.biaudio_layers,
            use_causal_song_memory=mc.use_causal_song_memory,
            causal_song_memory_dim=mc.causal_song_memory_dim,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    if mc.model_type == constants.MODEL_TYPE_K4_ITGPT:
        from stepcovnet.stage2.models.families import k4_itgpt_model  # noqa: PLC0415

        return k4_itgpt_model.K4StreamItgptSelectionModel(
            aux_dim=ds.aux_dim,
            audio_feature_type=ds.audio_feature_type,
            context_len=ds.context_len,
            audio_radius=ds.audio_radius,
            d_model=mc.d_model,
            n_heads=mc.n_heads,
            n_audio_layers=mc.n_audio_layers,
            n_pre_cross_layers=mc.n_pre_cross_layers,
            n_cross_layers=mc.n_cross_layers,
            n_post_cross_layers=mc.n_post_cross_layers,
            cnn_hidden=mc.cnn_hidden,
            dropout=mc.dropout_rate,
            audio_dropout=mc.audio_dropout,
            use_rvq=mc.use_rvq,
            rvq_num_quantizers=mc.rvq_num_quantizers,
            rvq_codebook_size=mc.rvq_codebook_size,
            rvq_commitment_weight=mc.rvq_commitment_weight,
            use_small_audio_encoder=mc.use_small_audio_encoder,
            use_mert_attack_sustain=mc.use_mert_attack_sustain,
            use_abs_pos=mc.use_abs_pos,
            use_aligned_audio_fusion=mc.use_aligned_audio_fusion,
            use_factored_step_input=mc.use_factored_step_input,
            use_aux_head_skip=mc.use_itgpt_aux_head_skip,
            aux_head_skip_dim=mc.itgpt_aux_head_skip_dim,
            audio_aux_indices=ds.audio_aux_indices,
            hold_state_slice=ds.hold_state_slice,
            panel_recency_slice=ds.panel_recency_slice,
            motif_slice=ds.motif_slice,
            foot_stance_slice=ds.foot_stance_slice,
            prophetnet_horizons=mc.prophetnet_horizons,
            mert_dim=mc.mert_dim,
            use_motif_v3_attention=v3_attn,
            use_motif_v3_pointer_copy=v3_ptr,
            motif_v3_dim=mc.motif_v3_dim,
            motif_v3_cand_dim=v3_cand_dim,
            use_biaudio_encoder=mc.use_biaudio_encoder,
            biaudio_layers=mc.biaudio_layers,
            use_causal_song_memory=mc.use_causal_song_memory,
            causal_song_memory_dim=mc.causal_song_memory_dim,
            use_hold_duration_head=mc.use_hold_duration_head,
            use_roll_head=mc.use_roll_head,
        )
    if mc.model_type in (
        constants.MODEL_TYPE_GLA,
        constants.MODEL_TYPE_K4_GLA,
        constants.MODEL_TYPE_K4_DELTANET,
    ):
        from stepcovnet.stage2.models.families import gla as gla_model  # noqa: PLC0415

        shared_gla_kw: dict[str, Any] = {
            "aux_dim": ds.aux_dim,
            "audio_feature_type": ds.audio_feature_type,
            "context_len": ds.context_len,
            "audio_radius": ds.audio_radius,
            "d_model": mc.d_model,
            "n_heads": mc.n_heads,
            "n_layers": mc.n_layers,
            "n_audio_layers": mc.n_audio_layers,
            "window_size": mc.gla_local_window,
            "gla_chunk_size": mc.gla_chunk_size,
            "local_every": mc.gla_local_every,
            "cnn_hidden": mc.cnn_hidden,
            "dropout": mc.dropout_rate,
            "audio_dropout": mc.audio_dropout,
            "use_rvq": mc.use_rvq,
            "rvq_num_quantizers": mc.rvq_num_quantizers,
            "rvq_codebook_size": mc.rvq_codebook_size,
            "rvq_commitment_weight": mc.rvq_commitment_weight,
            "use_small_audio_encoder": mc.use_small_audio_encoder,
            "use_mert_attack_sustain": mc.use_mert_attack_sustain,
            "use_abs_pos": mc.use_abs_pos,
            "use_aligned_audio_fusion": mc.use_aligned_audio_fusion,
            "use_factored_step_input": mc.use_factored_step_input,
            "use_aux_head_skip": mc.use_itgpt_aux_head_skip,
            "aux_head_skip_dim": mc.itgpt_aux_head_skip_dim,
            "audio_aux_indices": ds.audio_aux_indices,
            "prophetnet_horizons": mc.prophetnet_horizons,
            "mert_dim": mc.mert_dim,
            "use_motif_v3_attention": v3_attn,
            "use_motif_v3_pointer_copy": v3_ptr,
            "motif_v3_dim": mc.motif_v3_dim,
            "motif_v3_cand_dim": v3_cand_dim,
            "use_biaudio_encoder": mc.use_biaudio_encoder,
            "biaudio_layers": mc.biaudio_layers,
            "use_causal_song_memory": mc.use_causal_song_memory,
            "causal_song_memory_dim": mc.causal_song_memory_dim,
        }
        if mc.model_type in (
            constants.MODEL_TYPE_K4_GLA,
            constants.MODEL_TYPE_K4_DELTANET,
        ):
            return gla_model.K4StreamGlaSelectionModel(
                **shared_gla_kw,
                hold_state_slice=ds.hold_state_slice,
                panel_recency_slice=ds.panel_recency_slice,
                motif_slice=ds.motif_slice,
                foot_stance_slice=ds.foot_stance_slice,
                k4_gla_cross_every=mc.k4_gla_cross_every,
                use_deltanet=(mc.model_type == constants.MODEL_TYPE_K4_DELTANET),
                use_roll_head=mc.use_roll_head,
            )
        return gla_model.GlaHybridSelectionModel(
            **shared_gla_kw,
            use_k4_equivariant_head=mc.use_k4_equivariant_head,
        )
    raise ValueError(f"Unsupported selection model_type: {mc.model_type!r}")


def atomic_torch_save(payload: Any, path: str | pathlib.Path) -> None:
    """Atomically save a PyTorch payload via same-directory temp file + ``os.replace``.

    Args:
        payload: Object accepted by ``torch.save``.
        path: Destination checkpoint path.
    """
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_selection_checkpoint(
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    path: str | pathlib.Path,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save a selection model checkpoint with embedded experiment config.

    Args:
        model: Trained selection model.
        experiment: Experiment config for self-describing reload.
        path: Output ``.pt`` file path.
        extra: Optional metadata dict (epoch, val metrics, etc.).
    """
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    payload: dict[str, Any] = {
        "format": "stepcovnet_selection_v1",
        "experiment": experiment.as_dict(),
        "state_dict": runtime.to_cpu_state(raw_model.state_dict()),
    }
    if extra:
        payload["extra"] = dict(extra)
    atomic_torch_save(payload, out)


def is_selection_checkpoint(path: str | pathlib.Path) -> bool:
    """Check whether ``path`` holds a saved ``stepcovnet_selection_v1`` checkpoint.

    Args:
        path: Path to a ``.pt`` checkpoint file.

    Returns:
        True when the checkpoint payload uses ``stepcovnet_selection_v1``.
    """
    try:
        payload = torch.load(pathlib.Path(path), map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False
    return (
        isinstance(payload, dict) and payload.get("format") == "stepcovnet_selection_v1"
    )


def load_selection_checkpoint(
    path: str | pathlib.Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, config.SelectionExperimentConfig, dict[str, Any]]:
    """Load a saved selection checkpoint and reconstruct its model.

    Args:
        path: Path to a ``.pt`` selection checkpoint.
        device: Target device for loaded weights.

    Returns:
        Tuple ``(model, experiment_config, extra)``.

    Raises:
        ValueError: If the checkpoint format is invalid.
    """
    payload = torch.load(pathlib.Path(path), map_location="cpu", weights_only=False)
    if (
        not isinstance(payload, dict)
        or payload.get("format") != "stepcovnet_selection_v1"
    ):
        raise ValueError(f"Not a valid stepcovnet selection checkpoint: {path}")
    experiment = config.SelectionExperimentConfig.from_dict(payload["experiment"])
    model = build_selection_model(experiment)
    model.load_state_dict(payload["state_dict"], strict=True)
    target_device = runtime.resolve_device(device)
    runtime.prepare_model_for_tpu(model, target_device)
    model.to(target_device)
    model.eval()
    return model, experiment, dict(payload.get("extra", {}))
