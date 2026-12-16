from __future__ import annotations

import pathlib

from tools import audit_config_vs_champion

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_old_bugged_stage1_and_stage2_configs_fail_audit() -> None:
    # Old jit=2 + dropped self_cond + holdact-on-onset-specialist fails cleanly.
    old_s1 = (
        _REPO_ROOT
        / "configs/stage1/s1_unet_deltanet_trissl_256d8l_44k_octave_multigenre_l4.json"
    )
    rc = audit_config_vs_champion.main([str(old_s1)])
    assert rc == 1

    # Old Stage-2 KD + tempo_octave_aug_prob=0.35 fails cleanly.
    old_s2 = (
        _REPO_ROOT
        / "configs/stage2/k4_deltanet_muq_512d12l_hdur_kd_octave_multigenre_l4.json"
    )
    rc_s2 = audit_config_vs_champion.main([str(old_s2)])
    assert rc_s2 == 1


def test_new_crisp_jit0_stage1_onset_and_holdact_configs_pass_audit() -> None:
    clean_configs = [
        "configs/stage1/s1_conformer_trissl_192d6l_44k_octave_jit0_multigenre_l4.json",
        "configs/stage1/s1_conformer_omar_muq_192d6l_44k_octave_jit0_multigenre_l4.json",
        "configs/stage1/s1_unet_deltanet_trissl_256d8l_44k_octave_jit0_sc_multigenre_l4.json",
        "configs/stage1/s1_axial2d_omar_muq_192d6l_44k_octave_jit0_sc_multigenre_l4.json",
        "configs/stage1/s1_axial2d_omar_muq_192d6l_44k_octave_jit0_sc_holdact_multigenre_l4.json",
        "configs/stage1/s1_unet_deltanet_omar_muq_256d8l_44k_octave_jit0_sc_holdact_multigenre_l4.json",
    ]
    for rel in clean_configs:
        assert audit_config_vs_champion.main([str(_REPO_ROOT / rel)]) == 0, rel
