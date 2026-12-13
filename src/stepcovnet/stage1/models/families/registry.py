"""Stage-1 architecture registry and factory entrypoint."""

from __future__ import annotations

from stepcovnet.stage1.models.families import (
    axial2d,
    base_model,
    common,
    conformer_families,
    itgpt_v2,
    selective_ssm,
    unet_bigru,
    unet_hybrid,
)

ARCH_REGISTRY: dict[str, type[base_model.BaseStage1PlacementModel]] = {
    common.ARCH_ITGPT_V2: itgpt_v2.ItgptPlacementV2,
    common.ARCH_SUBBEAT_UNET_BIGRU: unet_bigru.Stage1SubBeatUNetBiGRU,
    common.ARCH_CONFORMER: conformer_families.Stage1Conformer,
    common.ARCH_BIGLA_CONFORMER: conformer_families.Stage1BiGLAConformer,
    common.ARCH_DELTANET_CONFORMER: conformer_families.Stage1DeltaConformer,
    common.ARCH_UNET_BIGLA: unet_hybrid.Stage1HybridUNetBiGLA,
    common.ARCH_UNET_DELTANET: unet_hybrid.Stage1HybridUNetDeltaNet,
    common.ARCH_STAGE1_AXIAL_2D: axial2d.Stage1Axial2DNet,
    common.ARCH_STAGE1_SELECTIVE_SSM: selective_ssm.Stage1SelectiveSSM,
}


STAGE1_ARCH_FAMILIES = ARCH_REGISTRY


def build_arch_model(
    arch: str, **kwargs: object
) -> base_model.BaseStage1PlacementModel:
    """Instantiate one of the Stage-1 architecture families by name.

    Args:
        arch: Architecture name from :data:`SUPPORTED_ARCHES`.
        **kwargs: Constructor keyword arguments forwarded to the model class.

    Returns:
        Instantiated model sharing the Stage-1 placement contract.

    Raises:
        ValueError: If ``arch`` is not in :data:`SUPPORTED_ARCHES`.
    """
    cls = ARCH_REGISTRY.get(str(arch))
    if cls is None:
        raise ValueError(
            f"Unsupported Stage-1 arch {arch!r}; expected one of {common.SUPPORTED_ARCHES}"
        )
    return cls(**kwargs)  # type: ignore[arg-type]


__all__ = [
    "ARCH_REGISTRY",
    "STAGE1_ARCH_FAMILIES",
    "build_arch_model",
]
