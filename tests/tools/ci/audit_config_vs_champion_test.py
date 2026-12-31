from __future__ import annotations

import pathlib

import pytest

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


def test_audit_stage2a_config_vs_champion(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json
    import tempfile

    # Shipped s42 and true unconfounded mv2_s42 exact twin both pass and match
    # on every key except base_config.
    shipped_p = (
        _REPO_ROOT / "configs/stage2a/stage2a_bi_conformer_muq_stems48_s1grid_s42.json"
    )
    twin_p = (
        _REPO_ROOT
        / "configs/stage2a/stage2a_bi_conformer_muq_stems48_s1grid_mv2_s42.json"
    )
    shipped_cfg = json.loads(shipped_p.read_text(encoding="utf-8"))
    twin_cfg = json.loads(twin_p.read_text(encoding="utf-8"))
    assert {k: v for k, v in shipped_cfg.items() if k != "base_config"} == {
        k: v for k, v in twin_cfg.items() if k != "base_config"
    }
    assert audit_config_vs_champion.main([str(shipped_p)]) == 0
    assert audit_config_vs_champion.main([str(twin_p)]) == 0

    # Confounded hpss88 config fails loudly on all 3 cut jump weights.
    hpss = (
        _REPO_ROOT
        / "configs/stage2a/stage2a_bi_conformer_muq_stems48_hpss88_s1grid_mv2_s42.json"
    )
    assert audit_config_vs_champion.main([str(hpss)]) == 1
    captured = capsys.readouterr()
    assert "STAGE2A_JUMP_WEIGHT_REGRESSION" in captured.err
    for key in ("jump_weight", "stream_entry_jump_weight", "downbeat_jump_weight"):
        assert key in captured.err

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        cfgs = root / "configs"
        cfgs.mkdir()
        champ_dir = root / "gen"
        champ_dir.mkdir(parents=True)

        # Non-dict stage2 / decoding and blank kind planner path do not crash.
        for name, payload in (
            ("champ_null_s2.json", {"stage2": None}),
            ("champ_null_dec.json", {"stage2": {"decoding": None}}),
            (
                "champ_blank.json",
                {"stage2": {"decoding": {"selection_kind_planner_path": ""}}},
            ),
            (
                "champ_missing.json",
                {
                    "stage2": {
                        "decoding": {
                            "selection_kind_planner_path": "models/s2a_missing/best.pt"
                        }
                    }
                },
            ),
        ):
            cp = champ_dir / name
            cp.write_text(json.dumps(payload), encoding="utf-8")
            errs, diffs, ref_name = audit_config_vs_champion.audit_config_dict(
                {"base_config": "x.json"},
                config_name="s2a_no_stems_key",
                champion_path=cp,
                configs_root=cfgs,
            )
            assert errs == []
            assert diffs == []
            assert ref_name is None

        (cfgs / "s2a_ref.json").write_text(
            json.dumps(
                {
                    "base_config": "ref.json",
                    "use_stems48": True,
                    "jump_weight": 0.35,
                    "stream_entry_jump_weight": 0.75,
                    "downbeat_jump_weight": 0.0,
                    "epochs": 12,
                    "seed": 42,
                }
            ),
            encoding="utf-8",
        )
        champ_ref = champ_dir / "champ_ref.json"
        champ_ref.write_text(
            json.dumps(
                {
                    "stage2": {
                        "decoding": {
                            "selection_kind_planner_path": "models/s2a_ref/best.pt"
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        # Missing jump_weight uses train_cli default 0.2 (< 0.8 * 0.35 = 0.28),
        # exact 80% boundary 0.60 vs 0.75 passes without IEEE-754 false positive,
        # and omitted use_stems48 is still audited.
        errs_cut, diffs_cut, ref_name = audit_config_vs_champion.audit_config_dict(
            {
                "base_config": "cand.json",
                "stream_entry_jump_weight": 0.60,
                "downbeat_jump_weight": 0.0,
                "epochs": 20,
                "seed": 99,
            },
            config_name="s2a_boundary",
            champion_path=champ_ref,
            configs_root=cfgs,
        )
        assert ref_name == "s2a_ref"
        assert any("epochs" in d for d in diffs_cut)
        assert any("base_config" in d for d in diffs_cut)
        assert not any("seed" in d for d in diffs_cut)
        assert len(errs_cut) == 1
        assert "jump_weight=0.2" in errs_cut[0]

        # Non-numeric, bool, null, NaN, and negative weights fail with STAGE2A_INVALID_WEIGHT.
        errs_inv, _, _ = audit_config_vs_champion.audit_config_dict(
            {
                "base_config": "cand.json",
                "jump_weight": True,
                "stream_entry_jump_weight": float("nan"),
                "downbeat_jump_weight": -0.5,
            },
            config_name="s2a_invalid",
            champion_path=champ_ref,
            configs_root=cfgs,
        )
        assert len(errs_inv) == 3
        assert all("STAGE2A_INVALID_WEIGHT" in e for e in errs_inv)
        errs_null, _, _ = audit_config_vs_champion.audit_config_dict(
            {
                "base_config": "cand.json",
                "jump_weight": None,
                "stream_entry_jump_weight": 0.75,
                "downbeat_jump_weight": 0.0,
            },
            config_name="s2a_null_weight",
            champion_path=champ_ref,
            configs_root=cfgs,
        )
        assert len(errs_null) == 1
        assert "STAGE2A_INVALID_WEIGHT" in errs_null[0]

        # Invalid ref weight is ignored cleanly rather than crashing.
        (cfgs / "s2a_badref.json").write_text(
            json.dumps({"base_config": "ref.json", "jump_weight": "bad"}),
            encoding="utf-8",
        )
        champ_badref = champ_dir / "champ_badref.json"
        champ_badref.write_text(
            json.dumps(
                {
                    "stage2": {
                        "decoding": {
                            "selection_kind_planner_path": "models/s2a_badref/best.pt"
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        errs_br, _, _ = audit_config_vs_champion.audit_config_dict(
            {"base_config": "cand.json", "jump_weight": 0.2},
            config_name="s2a_vs_badref",
            champion_path=champ_badref,
            configs_root=cfgs,
        )
        assert errs_br == []

        # Multi-model selection_kind_planner_paths resolves first existing ref,
        # skipping blank and missing entries cleanly.
        champ_multi = champ_dir / "champ_multi.json"
        champ_multi.write_text(
            json.dumps(
                {
                    "stage2": {
                        "decoding": {
                            "selection_kind_planner_paths": [
                                "",
                                "models/s2a_missing/best.pt",
                                "models/s2a_ref/best.pt",
                            ]
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        errs_multi, _, ref_multi = audit_config_vs_champion.audit_config_dict(
            {
                "base_config": "cand.json",
                "jump_weight": 0.35,
                "stream_entry_jump_weight": 0.75,
                "downbeat_jump_weight": 0.0,
            },
            config_name="s2a_vs_multi",
            champion_path=champ_multi,
            configs_root=cfgs,
        )
        assert ref_multi == "s2a_ref"
        assert errs_multi == []

        champ_multi_miss = champ_dir / "champ_multi_miss.json"
        champ_multi_miss.write_text(
            json.dumps(
                {
                    "stage2": {
                        "decoding": {
                            "selection_kind_planner_paths": [
                                "models/s2a_missing/best.pt",
                            ]
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        errs_mm, diffs_mm, ref_mm = audit_config_vs_champion.audit_config_dict(
            {"base_config": "cand.json"},
            config_name="s2a_vs_multi_miss",
            champion_path=champ_multi_miss,
            configs_root=cfgs,
        )
        assert errs_mm == []
        assert diffs_mm == []
        assert ref_mm is None
