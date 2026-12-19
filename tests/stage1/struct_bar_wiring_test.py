from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import dataset_cache
from stepcovnet.stage1 import config, constants
from stepcovnet.stage1.datasets import packing
from stepcovnet.stage1.models.families import base_model, conformer_families
from stepcovnet.stage1.trainers import checkpoints, model_builder, tempo_octave_aug

_CANARY_CONFIG = pathlib.Path(
    "configs/stage1/s1_conformer_trissl_192d6l_44k_abp015_oct25_mcd25_struct14_multigenre_l4.json"
)
_NEW_STRUCT14_CONFIGS = (
    (
        pathlib.Path(
            "configs/stage1/s1_unet_deltanet_trissl_256d8l_44k_abp015_oct25_mcd25_sc_holdact_struct14_multigenre_l4.json"
        ),
        "unet_deltanet",
        "s1_unet_deltanet_trissl_256d8l_44k_abp015_oct25_mcd25_sc_holdact_struct14_multigenre_l4",
    ),
    (
        pathlib.Path(
            "configs/stage1/s1_axial2d_trissl_192d6l_44k_abp015_oct25_mcd25_sc_struct14_multigenre_l4.json"
        ),
        "stage1_axial_2d",
        "s1_axial2d_trissl_192d6l_44k_abp015_oct25_mcd25_sc_struct14_multigenre_l4",
    ),
)
_ALL_FAMILY_ARCHES = (
    constants.MODEL_ARCH_ITGPT_V2,
    constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU,
    constants.MODEL_ARCH_CONFORMER,
    constants.MODEL_ARCH_BIGLA_CONFORMER,
    constants.MODEL_ARCH_DELTANET_CONFORMER,
    constants.MODEL_ARCH_UNET_BIGLA,
    constants.MODEL_ARCH_UNET_DELTANET,
    constants.MODEL_ARCH_STAGE1_AXIAL_2D,
    constants.MODEL_ARCH_STAGE1_SELECTIVE_SSM,
)


def _make_dummy_chart(
    n_beats: int = 8,
    *,
    struct_bar: np.ndarray | None = None,
) -> dataset_cache.DdclChart:
    return dataset_cache.DdclChart(
        song_key="song_a",
        difficulty="challenge",
        meter=10,
        beat_audio=np.ones((n_beats, 48, 8), dtype=np.float32),
        stream=np.full((n_beats, 2), 140.0, dtype=np.float32),
        slots=np.zeros((n_beats, 48), dtype=np.float32),
        memlen=0,
        struct_bar=struct_bar,
    )


def _build_tiny_conformer(
    *, use_struct_bar: bool
) -> conformer_families.Stage1Conformer:
    torch.manual_seed(7)
    return conformer_families.Stage1Conformer(
        d_model=16,
        n_heads=2,
        n_layers=2,
        cnn_hidden=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        cond_dim=8,
        d_skip=8,
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat=48,
        feature_dim=8,
        use_audio_context=False,
        use_subbeat_skip=True,
        use_struct_bar=use_struct_bar,
    )


def test_config_defaults_and_canary_loads() -> None:
    d_cfg = config.ItgptDatasetConfig(training_index_path="dummy.json")
    m_cfg = config.ItgptModelConfig()
    assert d_cfg.use_struct_bar is False
    assert d_cfg.struct_bar_cache_suffix == ".struct_bar.npy"
    assert m_cfg.use_struct_bar is False

    with pytest.raises(ValueError, match="struct_bar_cache_suffix"):
        config.ItgptDatasetConfig(
            training_index_path="dummy.json", struct_bar_cache_suffix=".bad"
        )

    canary = config.ItgptExperimentConfig.from_json(_CANARY_CONFIG)
    assert canary.dataset.use_struct_bar is True
    assert canary.dataset.struct_bar_cache_suffix == ".struct_bar.npy"
    assert canary.model.use_struct_bar is True


def test_packing_omits_struct_bar_when_absent_and_pads_when_present() -> None:
    c_none = _make_dummy_chart(6, struct_bar=None)
    inputs_none, _, _ = packing.pack_charts_numpy(
        [c_none], max_beats=16, padded_beats=8, difficulty_source="density"
    )
    assert "struct_bar" not in inputs_none

    sb = np.arange(6 * 14, dtype=np.float16).reshape(6, 14) / 100.0
    c_with = _make_dummy_chart(6, struct_bar=sb)
    inputs_with, _, mask = packing.pack_charts_numpy(
        [c_with], max_beats=16, padded_beats=8, difficulty_source="density"
    )
    assert "struct_bar" in inputs_with
    packed_sb = inputs_with["struct_bar"]
    assert packed_sb.shape == (1, 8, 14)
    assert packed_sb.dtype == np.float32
    np.testing.assert_allclose(packed_sb[0, :6], sb.astype(np.float32), atol=1e-6)
    assert np.all(packed_sb[0, 6:] == 0.0)
    assert float(mask[0, 6:].sum()) == 0.0


def test_conformer_zero_init_backward_compat_and_gradient_flow() -> None:
    m_off = _build_tiny_conformer(use_struct_bar=False)
    m_on = _build_tiny_conformer(use_struct_bar=True)
    m_off.eval()
    m_on.eval()
    assert m_off.struct_bar_proj is None
    assert "use_struct_bar" not in m_off.model_config()
    assert m_on.struct_bar_proj is not None
    assert m_on.model_config()["use_struct_bar"] is True

    # Copy all shared weights so initialization matches HEAD bit-for-bit.
    missing, unexpected = m_on.load_state_dict(m_off.state_dict(), strict=False)
    assert set(missing) == {"struct_bar_proj.weight", "struct_bar_proj.bias"}
    assert not unexpected

    torch.manual_seed(11)
    audio = torch.randn(2, 8, 48, 8)
    mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32
    )
    bpm = torch.full((2, 1), 140.0)
    diff = torch.full((2, 1), 1.5)
    sb = torch.randn(2, 8, 14) * mask.unsqueeze(-1)
    inputs_base = {"audio": audio, "bpm": bpm, "difficulty": diff, "beat_mask": mask}
    inputs_sb = {**inputs_base, "struct_bar": sb}

    with torch.no_grad():
        logits_off = m_off(inputs_base)
        logits_on_zero = m_on(inputs_sb)
    assert torch.equal(logits_off, logits_on_zero)

    # Enabling non-zero projection weights must change logits and backprop cleanly.
    m_on.train()
    assert m_on.struct_bar_proj is not None
    with torch.no_grad():
        m_on.struct_bar_proj.weight.fill_(0.25)
    logits_a = m_on(inputs_sb)
    logits_b = m_on({**inputs_base, "struct_bar": sb * 2.0 + 0.5})
    assert not torch.allclose(logits_a[:, :4], logits_b[:, :4])

    loss = logits_a.square().mean()
    loss.backward()
    assert m_on.struct_bar_proj.weight.grad is not None
    assert float(m_on.struct_bar_proj.weight.grad.abs().sum().item()) > 0.0


def test_tempo_octave_aug_handles_struct_bar() -> None:
    torch.manual_seed(3)
    b, t = 2, 8
    inputs = {
        "audio": torch.randn(b, t, 48, 4),
        "bpm": torch.tensor([[160.0], [90.0]]),
        "difficulty": torch.tensor([[1.0], [1.0]]),
        "beat_mask": torch.ones(b, t),
        "struct_bar": torch.arange(b * t * 14, dtype=torch.float32).reshape(b, t, 14),
    }
    slots = torch.zeros(b, t, 48)
    mask = torch.ones(b, t)
    aug_inputs, _, aug_mask, *_ = tempo_octave_aug.apply_tempo_octave_aug(
        inputs,
        slots,
        mask,
        prob=1.0,
        half_min_bpm=120.0,
        double_max_bpm=115.0,
        training=True,
    )
    assert aug_inputs["struct_bar"].shape == (b, t, 14)
    # Row 0 (160 BPM) halved to 4 valid beats; row 1 (90 BPM) doubled to 8 valid beats.
    assert int(aug_mask[0].sum().item()) == 4
    expected_half = inputs["struct_bar"][0, :8].reshape(4, 2, 14).mean(dim=1)
    assert torch.allclose(aug_inputs["struct_bar"][0, :4], expected_half)
    assert torch.equal(
        aug_inputs["struct_bar"][1, :8],
        inputs["struct_bar"][1, :4].repeat_interleave(2, dim=0),
    )


def test_model_builder_rejects_struct_bar_on_unsupported_arch() -> None:
    d_cfg = config.ItgptDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat=48,
        use_struct_bar=True,
    )
    m_cfg = config.ItgptModelConfig(
        model_arch="itgpt",
        d_model=16,
        n_heads=2,
        n_enc_layers=1,
        use_struct_bar=True,
    )
    exp = config.ItgptExperimentConfig(
        dataset=d_cfg, model=m_cfg, run=config.ItgptRunConfig()
    )
    with pytest.raises(ValueError, match="use_struct_bar"):
        model_builder.build_model(exp, feature_dim=8)


def _build_tiny_family(
    arch: str, *, use_struct_bar: bool
) -> base_model.BaseStage1PlacementModel:
    torch.manual_seed(7)
    d_cfg = config.ItgptDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat=48,
        max_beats=64,
        use_struct_bar=use_struct_bar,
    )
    m_cfg = config.ItgptModelConfig(
        model_arch=arch,
        d_model=16,
        n_heads=2,
        n_enc_layers=2,
        gru_hidden=8,
        n_bigru_layers=1,
        cnn_hidden=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        subbeat_skip_dim=8,
        use_subbeat_skip=True,
        use_audio_context=False,
        gla_chunk_size=4,
        conformer_interval=2,
        ssm_d_state=4,
        ssm_expand=2,
        ssm_chunk_size=4,
        use_struct_bar=use_struct_bar,
    )
    exp = config.ItgptExperimentConfig(
        dataset=d_cfg, model=m_cfg, run=config.ItgptRunConfig()
    )
    if arch in (
        constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU,
        constants.MODEL_ARCH_UNET_BIGLA,
        constants.MODEL_ARCH_UNET_DELTANET,
    ):
        from stepcovnet.stage1.models import families as arch_families

        extra: dict[str, object] = (
            {"gru_layers": 1}
            if arch == constants.MODEL_ARCH_SUBBEAT_UNET_BIGRU
            else {
                "n_heads": 2,
                "n_layers": 2,
                "drop_path_rate": 0.0,
                "conformer_interval": 2,
                "gla_chunk_size": 4,
            }
        )
        return arch_families.build_arch_model(
            arch,
            d_sub24=16,
            d_sub6=16,
            d_beat=16,
            cnn_hidden=8,
            dropout_rate=0.0,
            cond_dim=8,
            audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
            n_frames_per_beat=48,
            feature_dim=8,
            use_audio_context=False,
            use_struct_bar=use_struct_bar,
            **extra,
        )
    return model_builder.build_model(exp, feature_dim=8)


def test_new_struct14_l4_configs_load() -> None:
    for cfg_path, expected_arch, expected_name in _NEW_STRUCT14_CONFIGS:
        exp = config.ItgptExperimentConfig.from_json(cfg_path)
        assert exp.model.model_arch == expected_arch
        assert exp.dataset.use_struct_bar is True
        assert exp.dataset.struct_bar_cache_suffix == ".struct_bar.npy"
        assert exp.model.use_struct_bar is True
        assert exp.run.model_name == expected_name
        assert exp.run.model_output_dir == f"experiments/colab/{expected_name}"


@pytest.mark.parametrize("arch", _ALL_FAMILY_ARCHES)
def test_all_families_struct_bar_parity_grad_and_checkpoint_roundtrip(
    arch: str, tmp_path: pathlib.Path
) -> None:
    m_off = _build_tiny_family(arch, use_struct_bar=False)
    m_on = _build_tiny_family(arch, use_struct_bar=True)
    m_off.eval()
    m_on.eval()

    assert m_off.struct_bar_proj is None
    assert "use_struct_bar" not in m_off.model_config()
    assert m_on.struct_bar_proj is not None
    assert m_on.model_config()["use_struct_bar"] is True

    missing, unexpected = m_on.load_state_dict(m_off.state_dict(), strict=False)
    assert set(missing) == {"struct_bar_proj.weight", "struct_bar_proj.bias"}
    assert not unexpected

    torch.manual_seed(17)
    audio = torch.randn(2, 8, 48, 8)
    mask = torch.tensor(
        [[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]], dtype=torch.float32
    )
    bpm = torch.full((2, 1), 140.0)
    diff = torch.full((2, 1), 1.5)
    sb = torch.randn(2, 8, 14) * mask.unsqueeze(-1)
    inputs_base = {"audio": audio, "bpm": bpm, "difficulty": diff, "beat_mask": mask}
    inputs_sb = {**inputs_base, "struct_bar": sb}

    with torch.no_grad():
        logits_off = m_off(inputs_base)
        logits_on_zero = m_on(inputs_sb)
    assert torch.equal(logits_off, logits_on_zero)

    m_on.train()
    proj = m_on.struct_bar_proj
    assert isinstance(proj, torch.nn.Linear)
    with torch.no_grad():
        proj.weight.fill_(0.25)
    logits_a = m_on(inputs_sb)
    logits_b = m_on({**inputs_base, "struct_bar": sb * 2.0 + 0.5})
    assert not torch.allclose(logits_a[:, :4], logits_b[:, :4])

    logits_a.square().mean().backward()
    assert proj.weight.grad is not None
    assert float(proj.weight.grad.abs().sum().item()) > 0.0

    m_on.eval()
    ckpt_path = tmp_path / f"{arch}_struct14.pt"
    checkpoints.save_checkpoint(m_on, ckpt_path)
    loaded = checkpoints.load_placement_model(ckpt_path, device="cpu")
    assert loaded.use_struct_bar is True
    assert loaded.struct_bar_proj is not None
    with torch.no_grad():
        ref_logits = m_on(inputs_sb)
        loaded_logits = loaded(inputs_sb)
    assert torch.equal(ref_logits, loaded_logits)


@pytest.mark.parametrize(
    "arch",
    (
        constants.MODEL_ARCH_UNET_DELTANET,
        constants.MODEL_ARCH_STAGE1_AXIAL_2D,
    ),
)
def test_struct_bar_model_builder_and_compile_fullgraph(arch: str) -> None:
    d_cfg = config.ItgptDatasetConfig(
        training_index_path="dummy.json",
        audio_feature_type=ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat=48,
        max_beats=64,
        use_struct_bar=True,
    )
    m_cfg = config.ItgptModelConfig(
        model_arch=arch,
        d_model=16,
        n_heads=2,
        n_enc_layers=2,
        cnn_hidden=8,
        dropout_rate=0.0,
        drop_path_rate=0.0,
        subbeat_skip_dim=8,
        use_subbeat_skip=True,
        use_audio_context=False,
        gla_chunk_size=4,
        conformer_interval=2,
        use_struct_bar=True,
    )
    exp = config.ItgptExperimentConfig(
        dataset=d_cfg, model=m_cfg, run=config.ItgptRunConfig()
    )
    model = model_builder.build_model(exp, feature_dim=8)
    assert model.use_struct_bar is True
    assert model.struct_bar_proj is not None
    model.eval()
    with torch.no_grad():
        model.struct_bar_proj.weight.fill_(0.15)

    torch.manual_seed(23)
    inputs = {
        "audio": torch.randn(2, 8, 48, 8),
        "bpm": torch.full((2, 1), 140.0),
        "difficulty": torch.full((2, 1), 1.5),
        "beat_mask": torch.ones(2, 8, dtype=torch.float32),
        "struct_bar": torch.randn(2, 8, 14),
    }
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    try:
        with torch.no_grad():
            eager_out = model(inputs)
            compiled_out = compiled(inputs)
        assert torch.allclose(eager_out, compiled_out, atol=1e-5, rtol=1e-5)
    finally:
        torch.compiler.reset()
