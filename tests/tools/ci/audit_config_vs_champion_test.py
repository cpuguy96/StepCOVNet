from __future__ import annotations

import pathlib

from tools.ci import audit_config_vs_champion

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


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


def test_audit_config_vs_champion_edge_cases() -> None:
    import json
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        missing = root / "missing.json"
        assert audit_config_vs_champion.main([str(missing)]) == 2

        non_train = root / "other.json"
        non_train.write_text(json.dumps({"model": {}}), encoding="utf-8")
        assert audit_config_vs_champion.main([str(non_train)]) == 0

        not_dict = root / "notdict.json"
        not_dict.write_text(json.dumps({"model": "bad"}), encoding="utf-8")
        assert audit_config_vs_champion.main([str(not_dict)]) == 0

        # Missing champion file + stage1 with override.
        s1_bad = root / "s1_bad.json"
        s1_bad.write_text(
            json.dumps(
                {
                    "model": {
                        "model_arch": "unet_deltanet",
                        "beat_grid_jitter_max_frames": 2,
                        "hold_active_head": True,
                    },
                    "run": {
                        "hold_active_loss_weight": 0.0,
                        "hold_end_slot_pos_weight": 1.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        assert (
            audit_config_vs_champion.main(
                [
                    str(s1_bad),
                    "--champion",
                    str(root / "no_champ.json"),
                    "--allow-config-drift",
                    "intentional test",
                ]
            )
            == 0
        )

        # Synthetic champion with blank path, missing ref config, mismatched arch, and matched stage2 under-stepped.
        cfgs = root / "configs"
        cfgs.mkdir()
        (cfgs / "s2_ref.json").write_text(
            json.dumps(
                {
                    "model": {"model_type": "deltanet"},
                    "run": {"kd_kl_weight": 0.5, "steps_per_epoch": 100},
                }
            ),
            encoding="utf-8",
        )
        (cfgs / "other_arch.json").write_text(
            json.dumps({"model": {"model_type": "conformer"}}), encoding="utf-8"
        )
        champ = root / "gen" / "champion.json"
        champ.parent.mkdir(parents=True)
        champ.write_text(
            json.dumps(
                {
                    "stage2": {
                        "models": [
                            {"path": ""},
                            {"path": "models/missing_ref/best.pt"},
                            {"path": "models/other_arch/best.pt"},
                            {"path": "models/s2_ref/best.pt"},
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )
        s2_under = root / "s2_under.json"
        s2_under.write_text(
            json.dumps(
                {
                    "model": {"model_type": "deltanet"},
                    "dataset": {"tempo_octave_aug_prob": 0.5},
                    "run": {"kd_kl_weight": 0.5, "steps_per_epoch": 50},
                }
            ),
            encoding="utf-8",
        )
        errs, diffs, ref_name = audit_config_vs_champion.audit_config_dict(
            json.loads(s2_under.read_text(encoding="utf-8")),
            config_name="s2_under",
            champion_path=champ,
            configs_root=cfgs,
        )
        assert ref_name == "s2_ref"
        assert diffs
        assert any("STAGE2_UNDER_STEPPED" in e for e in errs)
        assert any("STAGE2_KD_OCTAVE_MISMATCH" in e for e in errs)

        # Stage2 with no matching ref config.
        errs2, diffs2, ref2 = audit_config_vs_champion.audit_config_dict(
            {"model": {"model_type": "unmatched"}},
            config_name="unmatched",
            champion_path=champ,
            configs_root=cfgs,
        )
        assert errs2 == []
        assert diffs2 == []
        assert ref2 is None

        # Stage1 hold_active_head diff check with matched ref.
        (cfgs / "s1_ref.json").write_text(
            json.dumps(
                {
                    "model": {"model_arch": "conformer", "hold_active_head": True},
                    "run": {"kd_loss_weight": 0.0, "seed": 1},
                }
            ),
            encoding="utf-8",
        )
        champ_s1 = root / "gen" / "champ_s1.json"
        champ_s1.write_text(
            json.dumps({"stage1": {"models": [{"path": "m/s1_ref/b.pt"}]}}),
            encoding="utf-8",
        )
        _, diffs_s1, ref_s1 = audit_config_vs_champion.audit_config_dict(
            {
                "model": {"model_arch": "conformer", "hold_active_head": False},
                "run": {"kd_loss_weight": 1.0, "seed": 2},
            },
            config_name="s1_cand",
            champion_path=champ_s1,
            configs_root=cfgs,
        )
        assert ref_s1 == "s1_ref"
        assert not any("seed" in d for d in diffs_s1)

        # Stage2 itgpt train_ss_prob > 0.12 falsified knob ratchet.
        errs_ss_bad, _, _ = audit_config_vs_champion.audit_config_dict(
            {
                "model": {"model_type": "itgpt"},
                "run": {"train_ss_prob": 0.18},
            },
            config_name="k4_itgpt_high_ss",
            champion_path=champ,
            configs_root=cfgs,
        )
        assert any("STAGE2_FALSIFIED_ITGPT_SS" in e for e in errs_ss_bad)
        errs_ss_ok, _, _ = audit_config_vs_champion.audit_config_dict(
            {
                "model": {"model_type": "itgpt"},
                "run": {"train_ss_prob": 0.12},
            },
            config_name="k4_itgpt_ok_ss",
            champion_path=champ,
            configs_root=cfgs,
        )
        assert not any("STAGE2_FALSIFIED_ITGPT_SS" in e for e in errs_ss_ok)
