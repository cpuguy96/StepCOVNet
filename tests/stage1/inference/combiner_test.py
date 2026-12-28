from __future__ import annotations

import argparse
import json
import pathlib
import sys
from unittest import mock

import numpy as np
import pytest
import torch

from stepcovnet.desktop import models as desktop_models
from stepcovnet.desktop import updates as desktop_updates
from stepcovnet.e2e_eval import eval_cli_helpers, multi_suite, types
from stepcovnet.e2e_eval.sweeps import s1_cpu_sweep_cli, s1_cpu_sweep_io
from stepcovnet.generator import preset_downloads, preset_loading, presets
from stepcovnet.stage1.inference import combiner as s1_combiner
from stepcovnet.stage1.inference import loaders


def _make_trained_combiner(
    n_members: int = 4,
    *,
    include_nbr: bool = True,
    include_b2: bool = True,
    seed: int = 7,
) -> s1_combiner.Stage1EnsembleCombiner:
    """Build a non-trivial deterministic 2-fold combiner with random weights."""
    torch.manual_seed(seed)
    ctx_dim = (
        11 + (10 if include_nbr else 0) + (4 if (include_nbr and include_b2) else 0)
    )
    models = []
    for f in range(2):
        torch.manual_seed(seed + f)
        m = s1_combiner.PowerMonotoneCombiner(
            n_members, ctx_dim, hidden=16, dropout=0.0
        )
        with torch.no_grad():
            m.log_slope_m.normal_(0.0, 0.3)
            m.bias_m.normal_(0.0, 0.2)
            m.w_logits.normal_(0.0, 0.3)
            m.mix_logits.copy_(torch.tensor([0.2, 0.4, 0.1]))
            m.raw_gam_hi.fill_(0.5)
            m.raw_gam_lo.fill_(-0.3)
            m.out_bias.fill_(-0.1)
            for p in m.ctx_net.parameters():
                p.normal_(0.0, 0.25)
        m.eval()
        models.append(m)
    bw = tuple(1.0 / n_members for _ in range(n_members))
    return s1_combiner.Stage1EnsembleCombiner(
        models=tuple(models),
        n_members=n_members,
        include_nbr=include_nbr,
        include_b2=include_b2,
        base_weights=bw,
    )


def test_power_monotone_combiner_is_strictly_monotone_in_every_member() -> None:
    """Increasing any single member probability must never decrease output logit."""
    torch.manual_seed(11)
    comb = _make_trained_combiner(n_members=6, include_nbr=False, include_b2=False)
    model = comb.models[0]
    n_samples = 64
    mp = torch.rand(n_samples, 6) * 0.85 + 0.05
    ctx = torch.randn(n_samples, 11)
    bw = torch.full((6,), 1.0 / 6.0)
    gate = torch.ones(n_samples)
    base_p = (mp * bw[None, :]).sum(dim=-1).clamp(1e-4, 1.0 - 1e-4)
    base_z = torch.log(base_p / (1.0 - base_p))

    with torch.inference_mode():
        y0 = model(mp, ctx, bw, base_z, gate)
        for m_idx in range(6):
            mp_up = mp.clone()
            mp_up[:, m_idx] = (mp_up[:, m_idx] + 0.08).clamp(0.0, 0.999)
            bp_up = (mp_up * bw[None, :]).sum(dim=-1).clamp(1e-4, 1.0 - 1e-4)
            bz_up = torch.log(bp_up / (1.0 - bp_up))
            y1 = model(mp_up, ctx, bw, bz_up, gate)
            assert torch.all(y1 > y0), f"Strict monotonicity violated on member {m_idx}"


def test_combiner_zero_audio_and_audio_nonzero_silence_gate() -> None:
    """Zero-audio inputs and audio_nonzero=False beats must preserve p_lin bit-identically."""
    comb = _make_trained_combiner(n_members=4, include_nbr=True, include_b2=True)
    # Case 1: exact 0.0 and sub-floor silent audio preserve p_lin bit-identically
    zero_mp = np.zeros((4, 12, 48), dtype=np.float32)
    out_zero = comb.combine_probs(
        zero_mp,
        allowed_slots=loaders.SLOTS_16TH_24TH,
        target_density=2.0,
        bpm=140.0,
    )
    assert float(out_zero.max()) == 0.0
    sil_mp = np.full((4, 12, 48), 1e-4, dtype=np.float32)
    out_sil = comb.combine_probs(
        sil_mp,
        allowed_slots=loaders.SLOTS_16TH_24TH,
        target_density=2.0,
        bpm=140.0,
    )
    assert out_sil.shape == (12, 48)
    assert float(out_sil.max()) < 0.001
    np.testing.assert_allclose(out_sil, sil_mp.mean(axis=0), atol=1e-6)

    # Case 2: explicit audio_nonzero=False forces gate=0 even on high synthetic probs
    loud_mp = np.full((4, 8, 48), 0.70, dtype=np.float32)
    nz = np.array([False, False, True, True, True, True, False, False], dtype=bool)
    out_nz = comb.combine_probs(
        loud_mp,
        allowed_slots=loaders.SLOTS_16TH_24TH,
        target_density=2.0,
        bpm=140.0,
        audio_nonzero=nz,
    )
    np.testing.assert_allclose(out_nz[~nz], loud_mp.mean(axis=0)[~nz], atol=1e-5)


def test_combiner_handles_empty_nans_and_member_mismatch(
    tmp_path: pathlib.Path,
) -> None:
    """Edge inputs (empty beats, NaNs/Infs, wrong member count, corrupt ckpt) behave safely."""
    comb = _make_trained_combiner(n_members=4)
    empty = comb.combine_probs(np.zeros((4, 0, 48), dtype=np.float32))
    assert empty.shape == (0, 48)

    bad = np.full((4, 4, 48), np.nan, dtype=np.float32)
    bad[:, 0, 0] = np.inf
    out = comb.combine_probs(bad, bpm=float("nan"), target_density=float("nan"))
    assert np.all(np.isfinite(out))
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    with pytest.raises(ValueError, match="expects 4 members"):
        comb.combine_probs(np.zeros((3, 4, 48), dtype=np.float32))

    # Save/load round-trip parity
    ckpt_path = tmp_path / "stage1_combiner.pt"
    s1_combiner.save_stage1_combiner(
        ckpt_path,
        fold_states=[m.state_dict() for m in comb.models],
        n_members=4,
        ctx_dim=25,
        hidden=16,
        dropout=0.0,
        include_nbr=True,
        include_b2=True,
        base_weights=[0.25, 0.25, 0.25, 0.25],
        metadata={"note": "unit_test"},
    )
    loaded = s1_combiner.load_stage1_combiner(ckpt_path, device="cpu")
    sample = (
        np.random.default_rng(0).uniform(0.0, 0.9, size=(4, 6, 48)).astype(np.float32)
    )
    np.testing.assert_allclose(
        comb.combine_probs(sample, allowed_slots=loaders.SLOTS_16TH_24TH),
        loaded.combine_probs(sample, allowed_slots=loaders.SLOTS_16TH_24TH),
        atol=1e-6,
    )

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"format": "wrong_v0"}, bad_ckpt)
    with pytest.raises(ValueError, match="Invalid Stage-1 combiner"):
        s1_combiner.load_stage1_combiner(bad_ckpt, device="cpu")

    with pytest.raises(ValueError, match="requires >= 2"):
        loaders.load_onset_models_auto(str(ckpt_path), combiner_path=ckpt_path)
    with pytest.raises(ValueError, match="requires >= 2"):
        loaders.load_onset_models_auto([str(ckpt_path)], combiner_path=ckpt_path)

    # Extra combiner.py validation & feature branch coverage (100% branch coverage)
    with pytest.raises(ValueError, match="length"):
        s1_combiner.build_combiner_features(
            np.zeros((4, 2, 48), dtype=np.float32),
            np.array([0.5, 0.5]),
            allowed_slots=None,
            target_density=1.0,
            bpm=120.0,
        )
    with pytest.raises(ValueError, match="finite"):
        s1_combiner.build_combiner_features(
            np.zeros((2, 2, 48), dtype=np.float32),
            np.array([float("nan"), 1.0]),
            allowed_slots=None,
            target_density=1.0,
            bpm=120.0,
        )
    with pytest.raises(ValueError, match="positive finite sum"):
        s1_combiner.build_combiner_features(
            np.zeros((2, 2, 48), dtype=np.float32),
            np.array([0.0, 0.0]),
            allowed_slots=None,
            target_density=1.0,
            bpm=120.0,
        )
    with pytest.raises(ValueError, match="n_members must be >= 2"):
        s1_combiner.PowerMonotoneCombiner(1, 11)
    with pytest.raises(ValueError, match="ctx_dim must be >= 1"):
        s1_combiner.PowerMonotoneCombiner(2, 0)
    with pytest.raises(ValueError, match="3-D member_probs"):
        s1_combiner.build_combiner_features(
            np.zeros((4, 48), dtype=np.float32),
            np.array([0.25] * 4),
            allowed_slots=None,
            target_density=1.0,
            bpm=120.0,
        )
    with pytest.raises(ValueError, match="Expected member_probs shape"):
        comb.combine_probs(np.zeros((4, 48), dtype=np.float32))
    with pytest.raises(ValueError, match="audio_nonzero length"):
        comb.combine_probs(
            np.zeros((4, 4, 48), dtype=np.float32),
            audio_nonzero=np.ones(2, dtype=bool),
        )
    with pytest.raises(ValueError, match="expects 4 members"):
        s1_combiner.validate_combiner_for_member_count(comb, 3)
    with pytest.raises(ValueError, match="fold_states must be non-empty"):
        s1_combiner.save_stage1_combiner(
            tmp_path / "empty_folds.pt",
            fold_states=[],
            n_members=2,
            ctx_dim=11,
            base_weights=[0.5, 0.5],
        )
    with pytest.raises(FileNotFoundError, match="not found"):
        s1_combiner.load_stage1_combiner(tmp_path / "missing.pt", device="cpu")
    empty_fs_ckpt = tmp_path / "empty_fs.pt"
    torch.save(
        {
            "format": s1_combiner.CHECKPOINT_FORMAT,
            "n_members": 2,
            "ctx_dim": 25,
            "fold_states": [],
            "base_weights": [0.5, 0.5],
        },
        empty_fs_ckpt,
    )
    with pytest.raises(ValueError, match="empty fold_states"):
        s1_combiner.load_stage1_combiner(empty_fs_ckpt, device="cpu")
    bad_bw_ckpt = tmp_path / "bad_bw.pt"
    torch.save(
        {
            "format": s1_combiner.CHECKPOINT_FORMAT,
            "n_members": 2,
            "ctx_dim": 25,
            "fold_states": [comb.models[0].state_dict()],
            "base_weights": "not-a-list",
        },
        bad_bw_ckpt,
    )
    with pytest.raises(ValueError, match="invalid base_weights"):
        s1_combiner.load_stage1_combiner(bad_bw_ckpt, device="cpu")

    # Out-of-range allowed_slots, intro_b0 >= n_beats (empty coords), include_nbr/b2 toggles
    out_b0 = comb.combine_probs(
        np.full((4, 3, 48), 0.3, dtype=np.float32),
        allowed_slots=(-1, 0, 99),
        intro_b0=5,
    )
    assert out_b0.shape == (3, 48)
    comb_no_nbr = _make_trained_combiner(
        n_members=4, include_nbr=False, include_b2=False
    )
    comb_no_b2 = _make_trained_combiner(n_members=4, include_nbr=True, include_b2=False)
    sample_2b = np.full((4, 3, 48), 0.4, dtype=np.float32)
    assert comb_no_nbr.combine_probs(
        sample_2b, allowed_slots=(-1, 0, 24, 99)
    ).shape == (3, 48)
    assert comb_no_b2.combine_probs(sample_2b, allowed_slots=(0, 24)).shape == (3, 48)

    # load_onset_models_auto attaches combiner for >= 2 checkpoints
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    p1.write_bytes(b"m1")
    p2.write_bytes(b"m2")
    comb2 = _make_trained_combiner(n_members=2)
    ckpt2 = tmp_path / "comb2.pt"
    s1_combiner.save_stage1_combiner(
        ckpt2,
        fold_states=[m.state_dict() for m in comb2.models],
        n_members=2,
        ctx_dim=25,
        hidden=16,
        dropout=0.0,
        base_weights=[0.5, 0.5],
    )
    with mock.patch.object(
        loaders,
        "load_onset_model_auto",
        side_effect=lambda _p, device=None: torch.nn.Linear(2, 2),
        autospec=True,
    ):
        ens_loaded = loaders.load_onset_models_auto(
            [p1, p2], weights=[0.5, 0.5], combiner_path=ckpt2, device="cpu"
        )
    assert isinstance(ens_loaded, loaders.OnsetEnsembleModelWrapper)
    assert ens_loaded.combiner is not None and ens_loaded.combiner.n_members == 2


def test_preset_combiner_schema_capabilities_and_fingerprint(
    tmp_path: pathlib.Path,
) -> None:
    """Preset manifest, capabilities, downloads, and E2E fingerprint handle stage1.combiner_path."""
    comb_file = tmp_path / "models/release/stage1_combiner/comb.pt"
    comb_file.parent.mkdir(parents=True, exist_ok=True)
    comb_file.write_bytes(b"dummy-combiner-bytes")
    s1_a = tmp_path / "models/release/stage1/a.pt"
    s1_b = tmp_path / "models/release/stage1/b.pt"
    s2_a = tmp_path / "models/release/stage2/a.pt"
    for p in (s1_a, s1_b, s2_a):
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({}, p)
    comb_sha = preset_loading.compute_file_sha256(comb_file)

    preset = presets.GenerationPreset(
        schema_version=presets.SCHEMA_VERSION,
        name="test_comb",
        version="2026.12.28-test",
        description="test stage1 combiner",
        stage1=presets.Stage1Spec(
            models=(
                presets.ModelSpec(path="models/release/stage1/a.pt", weight=0.5),
                presets.ModelSpec(path="models/release/stage1/b.pt", weight=0.5),
            ),
            threshold=0.46,
            combiner_path="models/release/stage1_combiner/comb.pt",
            combiner_sha256=comb_sha,
        ),
        stage2=presets.Stage2Spec(
            models=(presets.ModelSpec(path="models/release/stage2/a.pt", weight=1.0),)
        ),
    )
    out_json = presets.save_preset(preset, tmp_path / "test_comb.json")
    reloaded = presets.load_preset(out_json)
    assert reloaded.stage1.combiner_path == "models/release/stage1_combiner/comb.pt"
    assert reloaded.stage1.combiner_sha256 == comb_sha
    assert "stage1_combiner" in presets.infer_preset_capabilities(reloaded)
    assert "stage1_combiner" in presets.RUNTIME_PRESET_CAPABILITIES
    assert "+comb" in preset_loading.format_preset_summary(reloaded)

    entries = dict(preset_downloads.iter_manifest_entries(reloaded))
    assert entries["models/release/stage1_combiner/comb.pt"] == comb_sha
    preset_loading.verify_preset_hashes(reloaded, base_dir=tmp_path)
    assert preset_loading.preset_checkpoints_available(out_json, base_dir=tmp_path)

    fp_without = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(s1_a), str(s1_b)],
        onset_weights=[0.5, 0.5],
        threshold=0.46,
        beat_tracker="auto",
        snap_beats=True,
    )
    fp_with = eval_cli_helpers.compute_onset_fingerprint(
        onset_paths=[str(s1_a), str(s1_b)],
        onset_weights=[0.5, 0.5],
        onset_combiner_path=str(comb_file),
        threshold=0.46,
        beat_tracker="auto",
        snap_beats=True,
    )
    assert fp_with != fp_without

    raw_fp_without = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=[str(s1_a), str(s1_b)],
        onset_weights=[0.5, 0.5],
        beat_tracker="auto",
        snap_beats=True,
        mode="e2e",
        struct_bar_flags=[False, False],
    )
    raw_fp_with = s1_cpu_sweep_io.compute_raw_s1_fingerprint(
        onset_paths=[str(s1_a), str(s1_b)],
        onset_weights=[0.5, 0.5],
        beat_tracker="auto",
        snap_beats=True,
        mode="e2e",
        onset_combiner_path=str(comb_file),
        struct_bar_flags=[False, False],
    )
    assert raw_fp_with != raw_fp_without

    suite_spec = multi_suite.SuiteSpec(
        name="allpad",
        training_index_paths=("data/a.json",),
    )
    dec_cfg = types.E2eDecodingConfig(threshold=0.46)
    ms_kw: dict[str, object] = {
        "suite": suite_spec,
        "split": "val",
        "exclude_normalized_ids": (),
        "exclude_bundles": (),
        "exclude_difficulties": (),
        "max_songs": 0,
        "difficulties": None,
        "modes": ("e2e",),
        "seeds": (42,),
        "check_silence_fp": True,
        "onset_paths": (str(s1_a), str(s1_b)),
        "onset_weights": (0.5, 0.5),
        "onset_hold_weights": None,
        "onset_jump_weights": None,
        "onset_intro_weights": None,
        "arrow_paths": (str(s2_a),),
        "arrow_weights": (1.0,),
        "arrow_blend_mode": "probs",
        "arrow_meta_stacker_path": None,
        "selection_weight_int8": False,
        "decoding": dec_cfg,
        "sweep_cfgs": None,
        "run_name": "test",
    }
    assert multi_suite.compute_suite_run_signature(
        onset_combiner_path=str(comb_file), **ms_kw
    ) != multi_suite.compute_suite_run_signature(onset_combiner_path=None, **ms_kw)

    # Desktop file stats + release pruning protect stage1.combiner_path
    cfg_dir = tmp_path / "configs" / "generation"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    presets.save_preset(preset, cfg_dir / "test_comb.json")
    stats = desktop_models._preset_file_stats("test_comb", app_root=tmp_path)  # noqa: SLF001
    assert stats[0] is True and stats[2] == 4
    assert comb_file.resolve() in {p for p, _ in stats[7]}
    desktop_updates.prune_superseded_release_checkpoints(
        tmp_path, only_if_portable=False
    )
    assert comb_file.is_file()
    resolved_paths = desktop_models._preset_resolved_paths(  # noqa: SLF001
        "test_comb", app_root=tmp_path
    )
    assert comb_file in resolved_paths
    sha_map, _name_map = desktop_models._collect_known_manifest_targets(  # noqa: SLF001
        app_root=tmp_path
    )
    assert sha_map.get(comb_sha) == "models/release/stage1_combiner/comb.pt"


def test_combiner_global_only_zero_weight_smooth_gate_and_validation(
    tmp_path: pathlib.Path,
) -> None:
    """Cover hidden=0 global-only mode, smoothstep gate, 1e-12 power clamp, zero weights, and strict validation."""
    # Global-only (hidden=0): zero ctx_net, strict monotonicity, save/load round-trip
    m = s1_combiner.PowerMonotoneCombiner(4, 25, hidden=0, dropout=0.0)
    assert m.ctx_net is None
    with torch.no_grad():
        m.raw_gam_hi.fill_(10.0)  # gam_hi -> ~3.0
        m.mix_logits.copy_(torch.tensor([-10.0, 10.0, -10.0]))  # pure p_hi
    ckpt = tmp_path / "global_only.pt"
    s1_combiner.save_stage1_combiner(
        ckpt,
        fold_states=[m.state_dict()],
        n_members=4,
        ctx_dim=25,
        hidden=0,
        dropout=0.0,
        include_nbr=True,
        include_b2=True,
        base_weights=[0.5, 0.5, 0.0, 0.0],
    )
    loaded = s1_combiner.load_stage1_combiner(ckpt, device="cpu")
    # Small probs with gam_hi=3.0 + zero-weighted member spikes must NOT open gate or change output!
    low_mp = np.full((4, 2, 48), 0.01, dtype=np.float32)
    low_mp[2:, :, :] = (
        0.99  # zero-weighted members must NOT affect output OR open silence gate!
    )
    low_mp_b = low_mp.copy()
    low_mp_b[2:, :, :] = 0.001
    out_a = loaded.combine_probs(low_mp, weights=[0.5, 0.5, 0.0, 0.0])
    out_b = loaded.combine_probs(low_mp_b, weights=[0.5, 0.5, 0.0, 0.0])
    np.testing.assert_allclose(out_a, out_b, atol=1e-6)
    np.testing.assert_allclose(out_a, 0.01, atol=1e-6)
    # Active-region invariance when zero-weighted member varies
    act_a = np.full((4, 2, 48), 0.25, dtype=np.float32)
    act_a[2:] = 0.95
    act_b = act_a.copy()
    act_b[2:] = 0.001
    np.testing.assert_allclose(
        loaded.combine_probs(act_a, weights=[0.5, 0.5, 0.0, 0.0]),
        loaded.combine_probs(act_b, weights=[0.5, 0.5, 0.0, 0.0]),
        atol=1e-6,
    )

    # Smoothstep gate continuity at SILENCE_GATE_HARD_FLOOR=0.02
    mp_floor = np.full((4, 1, 48), 0.02, dtype=np.float32)
    mp_eps = np.full((4, 1, 48), 0.0202, dtype=np.float32)
    _, _, _, g_floor, _, _ = s1_combiner.build_combiner_features(
        mp_floor,
        np.array([0.25] * 4),
        allowed_slots=None,
        target_density=1.0,
        bpm=120.0,
    )
    _, _, _, g_eps, _, _ = s1_combiner.build_combiner_features(
        mp_eps, np.array([0.25] * 4), allowed_slots=None, target_density=1.0, bpm=120.0
    )
    assert float(g_floor.max()) == 0.0
    assert float(g_eps.max()) < 1e-3

    # Strict input validation errors
    with pytest.raises(ValueError, match="non-negative"):
        s1_combiner.build_combiner_features(
            mp_floor,
            np.array([0.5, 0.5, -0.1, 0.1]),
            allowed_slots=None,
            target_density=1.0,
            bpm=120.0,
        )
    with pytest.raises(ValueError, match="audio_nonzero length"):
        s1_combiner.build_combiner_features(
            np.zeros((4, 5, 48), dtype=np.float32),
            np.array([0.25] * 4),
            allowed_slots=None,
            target_density=1.0,
            bpm=120.0,
            audio_nonzero=np.ones(3, dtype=bool),
        )

    # Non-positive c_sd, NaN c_mu, invalid dropout/hidden, and empty-beat bad weights rejected
    bad_sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    bad_sd["fold_states"][0]["c_sd"] = torch.zeros(25)
    bad_sd_path = tmp_path / "bad_sd.pt"
    torch.save(bad_sd, bad_sd_path)
    with pytest.raises(ValueError, match="c_sd"):
        s1_combiner.load_stage1_combiner(bad_sd_path, device="cpu")
    bad_mu = torch.load(ckpt, map_location="cpu", weights_only=True)
    bad_mu["fold_states"][0]["c_mu"] = torch.full((25,), float("nan"))
    bad_mu_path = tmp_path / "bad_mu.pt"
    torch.save(bad_mu, bad_mu_path)
    with pytest.raises(ValueError, match="non-finite"):
        s1_combiner.load_stage1_combiner(bad_mu_path, device="cpu")
    with pytest.raises(ValueError, match="dropout"):
        s1_combiner.PowerMonotoneCombiner(4, 25, hidden=8, dropout=1.0)
    with pytest.raises(ValueError, match="hidden"):
        s1_combiner.PowerMonotoneCombiner(4, 25, hidden=2)
    with pytest.raises(ValueError, match="non-negative"):
        loaded.combine_probs(
            np.zeros((4, 0, 48), dtype=np.float32),
            weights=[0.5, 0.5, -0.1, 0.1],
        )


def test_combiner_audit_integrations_sweep_colab_promote_and_orphan_sha(
    tmp_path: pathlib.Path,
) -> None:
    """Verify Audit Fixes #1, #2, #11 across s1_cpu_sweep, colab_e2e_eval_job, promote_champion, and presets."""
    # Orphaned combiner_sha256 rejected by load_preset
    bad_preset_path = tmp_path / "orphan.json"
    bad_preset_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "orphan",
                "version": "1",
                "description": "d",
                "stage1": {
                    "models": [
                        {"path": "a.pt", "weight": 0.5},
                        {"path": "b.pt", "weight": 0.5},
                    ],
                    "combiner_sha256": "abc123",
                },
                "stage2": {"models": [{"path": "s2.pt", "weight": 1.0}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="combiner_sha256 without"):
        presets.load_preset(bad_preset_path)

    # Single-model preset with combiner_path rejected by preset_loading
    (tmp_path / "a.pt").write_bytes(b"a")
    (tmp_path / "s2.pt").write_bytes(b"s2")
    single_bad = presets.GenerationPreset(
        schema_version=1,
        name="bad_single",
        version="1",
        description="d",
        stage1=presets.Stage1Spec(
            models=(presets.ModelSpec(path="a.pt", weight=1.0),),
            combiner_path="comb.pt",
        ),
        stage2=presets.Stage2Spec(
            models=(presets.ModelSpec(path="s2.pt", weight=1.0),)
        ),
    )
    with pytest.raises(ValueError, match="fewer than 2"):
        preset_loading.preset_cli_defaults(single_bad, base_dir=tmp_path)
    with pytest.raises(ValueError, match="fewer than 2"):
        preset_loading.load_preset_stage1_model(
            single_bad, device="cpu", base_dir=tmp_path
        )

    # s1_cpu_sweep_cli rejects --onset_combiner_path with <2 models
    bad_ns = argparse.Namespace(
        onset_model_path="a.pt",
        onset_model_paths=None,
        onset_weights=None,
        onset_combiner_path="comb.pt",
        s1_beat_vocab_blend_weight=0.0,
        s1_beat_hmm_alpha=0.0,
        s1_intro_preroll_beats=0,
        s1_beat_card_weight=0.0,
    )
    with pytest.raises(ValueError, match="--onset_combiner_path"):
        s1_cpu_sweep_cli.validate_sweep_cli_args(bad_ns)

    # colab_e2e_eval_job forwards stage1.combiner_path
    repo_root = pathlib.Path(__file__).resolve().parents[3]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.release import preset_staging, promote_champion  # noqa: PLC0415
    from tools.research import colab_e2e_eval_job  # noqa: PLC0415

    cmd = colab_e2e_eval_job.build_eval_cmd(
        preset={
            "stage1": {
                "models": [
                    {"path": "a.pt", "weight": 0.5},
                    {"path": "b.pt", "weight": 0.5},
                ],
                "combiner_path": "models/release/stage1_combiner/c.pt",
            },
            "stage2": {"models": [{"path": "s2.pt", "weight": 1.0}]},
        },
        suite={
            "name": "allpad",
            "training_index_paths": ["data/a.json"],
            "modes": ["e2e"],
        },
        output_path=tmp_path / "out.json",
        device="cpu",
    )
    assert "--onset_combiner_path" in cmd
    idx_c = cmd.index("--onset_combiner_path")
    assert cmd[idx_c + 1] == "models/release/stage1_combiner/c.pt"

    # preset_staging places stage1_combiner flat under models/release/stage1_combiner/<name>.pt
    src_comb = tmp_path / "experiments" / "stage1_combiner" / "my_comb.pt"
    src_comb.parent.mkdir(parents=True, exist_ok=True)
    src_comb.write_bytes(b"weights")
    rel = preset_staging.stage_release_checkpoint(
        str(src_comb),
        root=tmp_path,
        stage_subdir="stage1_combiner",
    )
    assert rel == "models/release/stage1_combiner/my_comb.pt"
    assert (tmp_path / rel).is_file()

    # promote_champion rejects combiner with <2 models in build_preset_from_e2e_json
    e2e_json = tmp_path / "e2e.json"
    s1_only = tmp_path / "s1.pt"
    s2_only = tmp_path / "s2.pt"
    s1_only.write_bytes(b"s1")
    s2_only.write_bytes(b"s2")
    e2e_json.write_text(
        json.dumps(
            {
                "metadata": {
                    "onset_model_paths": [str(s1_only)],
                    "onset_weights": [1.0],
                    "onset_combiner_path": str(src_comb),
                    "arrow_model_paths": [str(s2_only)],
                    "arrow_weights": [1.0],
                },
                "decoding": {"threshold": 0.46},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="at least 2"):
        promote_champion.build_preset_from_e2e_json(
            e2e_json,
            name="bad",
            version="v1",
            description="d",
            root=tmp_path,
            compute_hashes=False,
            stage_release=False,
        )
