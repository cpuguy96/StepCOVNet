from __future__ import annotations

import ast
import json
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

from stepcovnet.stage2 import (
    aleatoric_kd,
    aleatoric_kd_cache,
    constants,
    teacher_bundle_io,
    teacher_cache,
)

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CACHE_SCRIPT = _REPO_ROOT / "scripts" / "cache_phase3_distill_targets.py"
_MODULE_PATH = _REPO_ROOT / "src" / "stepcovnet" / "stage2" / "aleatoric_kd.py"


def _make_one_hot(indices: list[int], n_classes: int = 8) -> np.ndarray:
    arr = np.zeros((len(indices), n_classes), dtype=np.float32)
    for row, cls in enumerate(indices):
        arr[row, cls] = 1.0
    return arr


@pytest.mark.parametrize("n_teachers", [1, 2, 4, 8])
def test_jsd_bounds_identical_and_disjoint(n_teachers: int) -> None:
    n_classes = 8
    base = np.full((3, n_classes), 1.0 / n_classes, dtype=np.float32)
    identical = np.stack([base for _ in range(n_teachers)], axis=0)
    p_ens, jsd, ent = aleatoric_kd.compute_jsd_uncertainty_np(identical)
    assert np.allclose(p_ens, base, atol=1e-5)
    assert np.allclose(jsd, 0.0, atol=1e-5)
    assert np.allclose(ent, math.log(n_classes), atol=1e-4)

    disjoint = np.stack(
        [
            _make_one_hot([m % n_classes, (m + 1) % n_classes], n_classes)
            for m in range(n_teachers)
        ],
        axis=0,
    )
    _, jsd_d, _ = aleatoric_kd.compute_jsd_uncertainty_np(disjoint)
    expected = math.log(n_teachers) if n_teachers > 1 else 0.0
    assert np.all(jsd_d >= 0.0)
    assert np.all(jsd_d <= expected + 1e-5)
    assert np.allclose(jsd_d, expected, atol=1e-4)

    p_t, j_t, e_t = aleatoric_kd.compute_jsd_uncertainty_torch(
        torch.from_numpy(disjoint)
    )
    assert np.allclose(j_t.numpy(), jsd_d, atol=1e-5)
    assert np.allclose(e_t.numpy(), expected, atol=1e-4)
    assert p_t.shape == (2, n_classes)


def test_jsd_weighted_mixture_and_validation() -> None:
    m0 = _make_one_hot([0, 1], 4)
    m1 = _make_one_hot([2, 1], 4)
    members = np.stack([m0, m1], axis=0)
    p_ens, jsd, _ = aleatoric_kd.compute_jsd_uncertainty_np(
        members, weights=[0.75, 0.25]
    )
    assert math.isclose(float(p_ens[0, 0]), 0.75, rel_tol=1e-5)
    assert math.isclose(float(p_ens[0, 2]), 0.25, rel_tol=1e-5)
    expected_jsd_0 = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    assert math.isclose(float(jsd[0]), expected_jsd_0, abs_tol=1e-4)
    assert math.isclose(float(jsd[1]), 0.0, abs_tol=1e-5)

    with pytest.raises(ValueError, match="Invalid teacher weights"):
        aleatoric_kd.compute_jsd_uncertainty_np(members, weights=[-1.0, 2.0])
    with pytest.raises(ValueError, match="rank must be in"):
        aleatoric_kd.compute_jsd_uncertainty_torch(torch.ones((2,)))
    with pytest.raises(ValueError, match="weights length"):
        aleatoric_kd.compute_jsd_uncertainty_torch(torch.ones((2, 3, 4)), weights=[1.0])


def test_aleatoric_weight_mapping_and_bounds() -> None:
    n_teachers, n_classes = 8, constants.N_ARROW_CLASSES
    max_jsd = math.log(n_teachers)
    max_ent = math.log(n_classes)

    jsd = np.array([0.0, 0.0, max_jsd, max_jsd], dtype=np.float32)
    ent = np.array([0.0, max_ent, 0.0, max_ent], dtype=np.float32)
    w_kd, w_tot, t_kd = aleatoric_kd.compute_aleatoric_kd_weights_np(
        jsd, ent, n_teachers=n_teachers, n_classes=n_classes
    )
    # Crisp consensus: w_kd=0.65, w_tot=1.0, T=1.5
    assert math.isclose(float(w_kd[0]), 0.65, abs_tol=1e-5)
    assert math.isclose(float(w_tot[0]), 1.0, abs_tol=1e-5)
    assert math.isclose(float(t_kd[0]), 1.5, abs_tol=1e-5)
    # High-aleatoric consensus: w_kd=0.80, w_tot=1.0, T=2.0
    assert math.isclose(float(w_kd[1]), 0.80, abs_tol=1e-5)
    assert math.isclose(float(w_tot[1]), 1.0, abs_tol=1e-5)
    assert math.isclose(float(t_kd[1]), 2.0, abs_tol=1e-5)
    # High-epistemic disagreement: floor w_kd=0.35, attenuated w_tot=0.65
    assert math.isclose(float(w_kd[2]), 0.35, abs_tol=1e-5)
    assert math.isclose(float(w_tot[2]), 0.65, abs_tol=1e-5)
    assert math.isclose(float(w_kd[3]), 0.35, abs_tol=1e-5)
    assert math.isclose(float(w_tot[3]), 0.65, abs_tol=1e-5)

    # Grid sweep across extremes (including out-of-scale values)
    grid_j = torch.linspace(-1.0, max_jsd * 2.0, 25)
    grid_e = torch.linspace(-1.0, max_ent * 2.0, 25)
    jj, ee = torch.meshgrid(grid_j, grid_e, indexing="ij")
    wk, wt, tk = aleatoric_kd.compute_aleatoric_kd_weights_torch(
        jj, ee, n_teachers=n_teachers, n_classes=n_classes
    )
    assert torch.all((wk >= 0.35 - 1e-6) & (wk <= 0.80 + 1e-6))
    assert torch.all((wt >= 0.65 - 1e-6) & (wt <= 1.0 + 1e-6))
    assert torch.all((tk >= 1.5 - 1e-6) & (tk <= 2.0 + 1e-6))

    with pytest.raises(ValueError, match="w_kd_min"):
        aleatoric_kd.AleatoricKdConfig(w_kd_min=0.9, w_kd_base=0.65, w_kd_max=0.8)
    with pytest.raises(ValueError, match="gt_anchor_min"):
        aleatoric_kd.AleatoricKdConfig(gt_anchor_min=1.0)
    with pytest.raises(ValueError, match="t_kd_min"):
        aleatoric_kd.AleatoricKdConfig(t_kd_min=2.5, t_kd_max=1.5)


def test_sparse_top16_pack_unpack_and_k4_equivariance() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.5, size=(2, 6, constants.N_ARROW_CLASSES)).astype(
        np.float32
    )
    probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)

    top_idx, top_probs = aleatoric_kd.pack_sparse_teacher_probs(probs, top_k=16)
    assert top_idx.shape == (2, 6, 16)
    assert top_probs.shape == (2, 6, 16)
    assert top_idx.dtype == np.uint8
    assert top_probs.dtype == np.float16
    assert np.all(np.diff(top_probs.astype(np.float32), axis=-1) <= 1e-4)

    unpacked = aleatoric_kd.unpack_sparse_teacher_probs(top_idx, top_probs)
    assert unpacked.shape == probs.shape
    assert np.allclose(unpacked.sum(axis=-1), 1.0, atol=1e-4)
    # Top-16 entries match original within float16 quantization tolerance.
    gathered_orig = np.take_along_axis(probs, top_idx.astype(np.int64), axis=-1)
    gathered_rt = np.take_along_axis(unpacked, top_idx.astype(np.int64), axis=-1)
    assert np.allclose(gathered_orig, gathered_rt, atol=2e-3)

    # K4 equivariance across all 4 modes + involution check.
    for mode in constants.MIRROR_MODES:
        mirrored_dense = probs[..., constants.MIRROR_TABLES[mode]]
        idx_m, pr_m = aleatoric_kd.pack_sparse_teacher_probs(mirrored_dense, top_k=16)
        rt_from_mirrored = aleatoric_kd.unpack_sparse_teacher_probs(
            idx_m, pr_m, mirror_mode=0
        )
        rt_mirrored_sparse = aleatoric_kd.unpack_sparse_teacher_probs(
            top_idx, top_probs, mirror_mode=mode
        )
        assert np.allclose(rt_from_mirrored, rt_mirrored_sparse, atol=1e-5)

        idx_twice = aleatoric_kd.apply_k4_mirror_sparse_indices_np(
            aleatoric_kd.apply_k4_mirror_sparse_indices_np(top_idx, mode), mode
        )
        assert np.array_equal(idx_twice, top_idx)

    # Torch batched per-example mirror mode parity.
    mode_t = torch.tensor([0, 3], dtype=torch.long)
    torch_unpacked = aleatoric_kd.unpack_sparse_teacher_probs_torch(
        torch.from_numpy(top_idx),
        torch.from_numpy(top_probs),
        mirror_mode=mode_t.unsqueeze(-1).expand(2, 6),
    )
    ref_b0 = aleatoric_kd.unpack_sparse_teacher_probs(
        top_idx[0], top_probs[0], mirror_mode=0
    )
    ref_b1 = aleatoric_kd.unpack_sparse_teacher_probs(
        top_idx[1], top_probs[1], mirror_mode=3
    )
    assert np.allclose(torch_unpacked[0].numpy(), ref_b0, atol=1e-5)
    assert np.allclose(torch_unpacked[1].numpy(), ref_b1, atol=1e-5)

    with pytest.raises(ValueError, match="mirror_mode"):
        aleatoric_kd.apply_k4_mirror_sparse_indices_np(top_idx, 99)


def test_aleatoric_kd_loss_gradients_anchor_and_knob_sensitivity() -> None:
    torch.manual_seed(11)
    bsz, seq, n_cls = 2, 5, 16
    logits = torch.randn(bsz, seq, n_cls, requires_grad=True)
    teacher_probs = torch.softmax(torch.randn(bsz, seq, n_cls), dim=-1)
    targets = torch.randint(0, n_cls, (bsz, seq))
    targets[1, -2:] = -100

    jsd_low = torch.zeros(bsz, seq)
    jsd_high = torch.full((bsz, seq), math.log(8.0))
    ent_low = torch.zeros(bsz, seq)
    ent_high = torch.full((bsz, seq), math.log(n_cls))

    out_crisp = aleatoric_kd.aleatoric_kd_loss(
        logits, teacher_probs, targets, jsd=jsd_low, teacher_entropy=ent_low
    )
    out_ale = aleatoric_kd.aleatoric_kd_loss(
        logits, teacher_probs, targets, jsd=jsd_low, teacher_entropy=ent_high
    )
    out_epi = aleatoric_kd.aleatoric_kd_loss(
        logits, teacher_probs, targets, jsd=jsd_high, teacher_entropy=ent_low
    )

    assert torch.isfinite(out_crisp["loss"])
    assert float(out_crisp["mean_w_gt"]) >= 0.50
    assert float(out_ale["mean_w_gt"]) >= 0.50
    assert float(out_epi["mean_w_gt"]) >= 0.50
    # Monotonic w_kd across regimes without saturating GT anchor!
    assert (
        float(out_epi["mean_w_kd"])
        < float(out_crisp["mean_w_kd"])
        < float(out_ale["mean_w_kd"])
    )
    assert (
        float(out_epi["mean_w_gt"])
        > float(out_crisp["mean_w_gt"])
        > float(out_ale["mean_w_gt"])
    )
    assert not torch.isclose(out_crisp["loss"], out_epi["loss"])
    assert not torch.isclose(out_crisp["loss"], out_ale["loss"])

    out_crisp["loss"].backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    # Masked padding positions must receive exact zero gradient.
    assert torch.allclose(logits.grad[1, -2:], torch.zeros_like(logits.grad[1, -2:]))

    # gt_anchor_min=0.0 recovers exact unconstrained (1 - w_kd) * L_gt + w_kd * T^2 * KL.
    out_raw = aleatoric_kd.aleatoric_kd_loss(
        logits.detach(),
        teacher_probs,
        targets,
        jsd=jsd_low,
        teacher_entropy=ent_low,
        config=aleatoric_kd.AleatoricKdConfig(gt_anchor_min=0.0),
    )
    expected_raw = out_raw["mean_w_tot"] * (
        (1.0 - out_raw["mean_w_kd"]) * out_raw["gt_loss"]
        + out_raw["mean_w_kd"] * out_raw["kl_loss"]
    )
    assert torch.isclose(out_raw["loss"], expected_raw, atol=1e-5)

    # Varying polyloss_eps changes loss value.
    out_ce = aleatoric_kd.aleatoric_kd_loss(
        logits.detach(),
        teacher_probs,
        targets,
        jsd=jsd_low,
        teacher_entropy=ent_low,
        config=aleatoric_kd.AleatoricKdConfig(polyloss_eps=0.0),
    )
    assert not torch.isclose(out_ce["gt_loss"], out_crisp["gt_loss"])


def test_aleatoric_kd_module_is_tpu_xla_safe() -> None:
    source = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_MODULE_PATH))
    forbidden_attrs = {"einsum", "einops"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
            pytest.fail(f"Found XLA-unsafe {node.attr} at line {node.lineno}")
    for func in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        if func.name == "load_phase3_distill_bundle":
            continue
        for node in ast.walk(func):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "item"
            ):
                pytest.fail(f"Found .item() in {func.name} at line {node.lineno}")


def test_phase3_bundle_roundtrip_and_cache_cli_ood_firewall() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        bundle_p = tmp_p / "p3.npz"
        rng = np.random.default_rng(3)
        p_raw = np.exp(
            rng.normal(size=(5, constants.N_ARROW_CLASSES)).astype(np.float32)
        )
        p_raw /= p_raw.sum(axis=-1, keepdims=True)
        idx_u8, pr_f16 = aleatoric_kd.pack_sparse_teacher_probs(p_raw, top_k=16)
        jsd_f16 = np.full((5,), 0.25, dtype=np.float16)
        ent_f16 = np.full((5,), 1.1, dtype=np.float16)
        aleatoric_kd.write_phase3_distill_bundle(
            bundle_p,
            [("final_data/song_a", "Hard", idx_u8, pr_f16, jsd_f16, ent_f16)],
            top_k=16,
            n_teachers=2,
            jsd_p95=0.4,
            entropy_p95=1.5,
            source_manifests=("data/final_data/training_index_clean.json",),
            weights=(0.6, 0.4),
        )
        loaded = aleatoric_kd.load_phase3_distill_bundle(bundle_p)
        assert loaded.top_k == 16
        assert loaded.n_teachers == 2
        entry = loaded.get("final_data/song_a", "hard")
        assert entry is not None and entry.n_steps == 5
        assert np.array_equal(entry.top_k_indices, idx_u8)
        assert np.array_equal(entry.top_k_probs, pr_f16)

        # Build two valid ID shard bundles and run cache_phase3_distill_targets.py.
        p1 = np.full((5, constants.N_ARROW_CLASSES), 0.0, dtype=np.float32)
        p1[:, 0] = 0.8
        p1[:, 1] = 0.2
        p2 = np.full((5, constants.N_ARROW_CLASSES), 0.0, dtype=np.float32)
        p2[:, 0] = 0.2
        p2[:, 2] = 0.8
        s0 = tmp_p / "id_shard_0.npz"
        s1 = tmp_p / "id_shard_1.npz"
        teacher_bundle_io.write_teacher_bundle(
            s0,
            [("final_data/song_a", "hard", None, p1.astype(np.float16))],
            top_k=256,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
        )
        teacher_bundle_io.write_teacher_bundle(
            s1,
            [("final_data/song_a", "hard", None, p2.astype(np.float16))],
            top_k=256,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
        )
        out_p = tmp_p / "phase3_out.npz"
        out_json = tmp_p / "phase3_summary.json"
        res = subprocess.run(
            [
                sys.executable,
                str(_CACHE_SCRIPT),
                "--shard_bundles",
                str(s0),
                str(s1),
                "--weights",
                "0.5",
                "0.5",
                "--manifests",
                "data/final_data/training_index_clean.json",
                "--top_k",
                "16",
                "--output",
                str(out_p),
                "--output_json",
                str(out_json),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        assert summary["format"] == aleatoric_kd.PHASE3_CACHE_FORMAT
        assert summary["top_k"] == 16
        assert summary["n_teachers"] == 2
        assert summary["jsd_p95"] > 0.0
        cached = aleatoric_kd.load_phase3_distill_bundle(out_p)
        e0 = cached.get("final_data/song_a", "hard")
        assert e0 is not None
        assert e0.top_k_indices.dtype == np.uint8
        assert e0.top_k_probs.dtype == np.float16
        assert e0.jsd.dtype == np.float16

        # Blind OOD firewall rejections via CLI subprocess.
        bad_cfg = tmp_p / "id_wrapper.json"
        bad_cfg.write_text(
            json.dumps(
                {
                    "dataset": {
                        "training_index_path": "data/final_data/training_index_clean.json",
                        "extra_sources": [
                            ["data/ood_multigenre/training_index_clean.json", ""]
                        ],
                    }
                }
            ),
            encoding="utf-8",
        )
        for bad_args in (
            ["--shard_bundles", str(s0), "--manifests", "data/cute/index.json"],
            ["--shard_bundles", str(s0), "--dataset_config", str(bad_cfg)],
            ["--shard_bundles", str(tmp_p / "blind_mg_shard.npz")],
            [
                "--shard_bundles",
                str(s0),
                "--meta_stacker",
                str(tmp_p / "ood_multigenre_stacker.pt"),
                "--dataset_config",
                str(tmp_p / "id_dummy.json"),
            ],
            [
                "--shard_bundles",
                str(s0),
                "--dataset_config",
                "configs/sweet3_eval.json",
            ],
        ):
            bad_res = subprocess.run(
                [
                    sys.executable,
                    str(_CACHE_SCRIPT),
                    *bad_args,
                    "--output",
                    str(tmp_p / "nope.npz"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert bad_res.returncode != 0
            assert (
                "BlindOODFirewallError" in bad_res.stderr
                or "Blind OOD firewall" in bad_res.stderr
            )


def test_phase3_shard_dir_resume_and_background_aux_prefetch() -> None:
    from unittest import mock

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        c0 = tmp_p / "m_muq_a" / "best_ema.pt"
        c1 = tmp_p / "m_muq_b" / "best_ema.pt"
        c2 = tmp_p / "m_mert_c" / "best_ema.pt"
        for p, body in ((c0, b"a" * 32), (c1, b"b" * 32), (c2, b"c" * 32)):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(body)
        shard_dir = tmp_p / "shards"
        cached_calls: list[str] = []
        prefetched: list[str] = []

        def _fake_cache(
            ckpts: list[str],
            out_p: pathlib.Path,
            shard_output_paths: list[pathlib.Path] | None = None,
            **_: object,
        ) -> None:
            targets = list(shard_output_paths) if shard_output_paths else [out_p]
            cached_calls.append(",".join(str(c) for c in ckpts))
            p_dummy = np.full((2, constants.N_ARROW_CLASSES), 0.0, dtype=np.float16)
            p_dummy[:, 0] = 1.0
            for tp in targets:
                teacher_bundle_io.write_teacher_bundle(
                    pathlib.Path(tp),
                    [("final_data/song_a", "hard", None, p_dummy)],
                    top_k=constants.N_ARROW_CLASSES,
                    temperature=1.0,
                    k4_tta=False,
                    blend_mode="probs",
                    source_manifests=["data/final_data/training_index_clean.json"],
                )

        def _fake_peek(
            ckpt: str | pathlib.Path,
        ) -> tuple[str, str, int, str, str, int]:
            return (
                (".mert_l2_6_10_16.npy", "", 5, "mert", "", 3)
                if "m_mert" in str(ckpt)
                else (".muq.npy", "", 5, "mert", "", 3)
            )

        def _fake_prefetch(ckpt: str | pathlib.Path, **_: object) -> bool:
            prefetched.append(str(ckpt))
            return True

        with (
            mock.patch.object(
                teacher_cache,
                "cache_selection_teacher_logits",
                side_effect=_fake_cache,
                autospec=True,
            ),
            mock.patch.object(
                aleatoric_kd_cache,
                "_peek_teacher_aux_sig",
                side_effect=_fake_peek,
                autospec=True,
            ),
            mock.patch.object(
                aleatoric_kd_cache,
                "_prefetch_selection_aux_disk_cache",
                side_effect=_fake_prefetch,
                autospec=True,
            ),
            mock.patch.object(
                teacher_cache, "is_low_ram_host", return_value=False, autospec=True
            ),
        ):
            s1 = aleatoric_kd_cache._cache_or_reuse_teacher_shards(
                [str(c0), str(c1), str(c2)],
                shard_dir=shard_dir,
                split="train",
                k4_tta=False,
                dataset_config_path="",
                device="cpu",
                max_charts=4,
                batch_size=4,
                prefetch_next_aux=True,
                persistent=True,
            )
            assert len(s1) == 3 and all(p.is_file() for p in s1)
            # Sorted & grouped by 6-tuple aux_sig: (.mert...) then (.muq...) grouped.
            assert cached_calls == [str(c2), f"{c0},{c1}"]
            # Only group[0] (.mert) -> group[1] (.muq) triggers prefetch for c0.
            assert prefetched == [str(c0)]

            # Second run hits all 3 persistent shards with zero GPU/prefetch work.
            cached_calls.clear()
            prefetched.clear()
            s2 = aleatoric_kd_cache._cache_or_reuse_teacher_shards(
                [str(c0), str(c1), str(c2)],
                shard_dir=shard_dir,
                split="train",
                k4_tta=False,
                dataset_config_path="",
                device="cpu",
                max_charts=4,
                batch_size=4,
                prefetch_next_aux=True,
                persistent=True,
            )
            assert s2 == s1
            assert cached_calls == []
            assert prefetched == []

            # Updating c2 invalidates only c2's shard.
            c2.write_bytes(b"c_updated" * 16)
            s3 = aleatoric_kd_cache._cache_or_reuse_teacher_shards(
                [str(c0), str(c1), str(c2)],
                shard_dir=shard_dir,
                split="train",
                k4_tta=False,
                dataset_config_path="",
                device="cpu",
                max_charts=4,
                batch_size=4,
                prefetch_next_aux=True,
                persistent=True,
            )
            assert s3[:2] == s1[:2] and s3[2] != s1[2]
            assert cached_calls == [str(c2)]

            # Corrupted (non-zip) shard is re-cached instead of hitting.
            cached_calls.clear()
            s3[0].write_bytes(b"not_a_zip_file")
            s4 = aleatoric_kd_cache._cache_or_reuse_teacher_shards(
                [str(c0), str(c1), str(c2)],
                shard_dir=shard_dir,
                split="train",
                k4_tta=False,
                dataset_config_path="",
                device="cpu",
                max_charts=4,
                batch_size=4,
                prefetch_next_aux=True,
                persistent=True,
            )
            assert s4 == s3
            assert cached_calls == [str(c0)]

            # Readable zip missing __meta__ must NOT be treated as a shard hit.
            cached_calls.clear()
            np.savez(s4[1], ok=np.array([1], dtype=np.int8))
            s5 = aleatoric_kd_cache._cache_or_reuse_teacher_shards(
                [str(c0), str(c1), str(c2)],
                shard_dir=shard_dir,
                split="train",
                k4_tta=False,
                dataset_config_path="",
                device="cpu",
                max_charts=4,
                batch_size=4,
                prefetch_next_aux=True,
                persistent=True,
            )
            assert s5 == s4
            assert cached_calls == [str(c1)]

            # Referenced manifest change invalidates shard hash.
            idx_p = tmp_p / "training_index_clean.json"
            idx_p.write_text('{"songs": ["a"]}', encoding="utf-8")
            ds_cfg_p = tmp_p / "ds.json"
            ds_cfg_p.write_text(
                json.dumps({"dataset": {"training_index_path": str(idx_p)}}),
                encoding="utf-8",
            )
            h1 = aleatoric_kd_cache.resolve_teacher_shard_path(
                shard_dir, c0, split="train", k4_tta=False, dataset_config_path=ds_cfg_p
            )
            idx_p.write_text('{"songs": ["a", "b"]}', encoding="utf-8")
            h2 = aleatoric_kd_cache.resolve_teacher_shard_path(
                shard_dir, c0, split="train", k4_tta=False, dataset_config_path=ds_cfg_p
            )
            assert h1 != h2

        # Failure during shard write cleans up the temporary .tmp.npz file.
        c3 = tmp_p / "m_mert_fail" / "best_ema.pt"
        c3.parent.mkdir(parents=True, exist_ok=True)
        c3.write_bytes(b"fail" * 8)
        with (
            mock.patch.object(
                teacher_cache,
                "cache_selection_teacher_logits",
                side_effect=RuntimeError("boom"),
                autospec=True,
            ),
            mock.patch.object(
                teacher_cache, "is_low_ram_host", return_value=False, autospec=True
            ),
            pytest.raises(RuntimeError, match="boom"),
        ):
            aleatoric_kd_cache._cache_or_reuse_teacher_shards(
                [str(c3)],
                shard_dir=shard_dir,
                split="train",
                k4_tta=False,
                dataset_config_path="",
                device="cpu",
                max_charts=2,
                batch_size=2,
                prefetch_next_aux=False,
                persistent=True,
            )
        assert list(shard_dir.glob("*.tmp.npz")) == []


def test_prefetch_selection_aux_writes_real_disk_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest import mock

    from stepcovnet.stage2 import models
    from stepcovnet.stage2.datasets import aux_disk_cache
    from tests.stage2._cache_teacher_helpers import _make_experiment
    from tests.stage2.selection_test import (
        _SMALL_MERT_DIM,
        _write_synthetic_selection_dataset,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp) / "data"
        cache_dir = pathlib.Path(tmp) / "aux_cache"
        root.mkdir(parents=True, exist_ok=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        idx_path = _write_synthetic_selection_dataset(
            root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
        )
        exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDCL, ctx=8)
        mdl = models.build_selection_model(exp)
        ckpt_p = pathlib.Path(tmp) / "ddcl_ckpt.pt"
        models.save_selection_checkpoint(mdl, exp, ckpt_p, extra={"epoch": 1})
        monkeypatch.setenv(aux_disk_cache.AUX_CACHE_ENV_VAR, str(cache_dir))

        # Low-RAM host skips prefetch completely (no cache files written).
        with mock.patch.object(
            teacher_cache, "is_low_ram_host", return_value=True, autospec=True
        ):
            assert not aleatoric_kd_cache._prefetch_selection_aux_disk_cache(
                ckpt_p, split="train"
            )
        assert list(cache_dir.rglob("*")) == []

        # Normal host runs real precompute_selection_aux and writes disk cache files.
        with mock.patch.object(
            teacher_cache, "is_low_ram_host", return_value=False, autospec=True
        ):
            assert aleatoric_kd_cache._prefetch_selection_aux_disk_cache(
                ckpt_p, split="train"
            )
        written = [
            p for p in cache_dir.rglob("*") if p.is_file() and p.stat().st_size > 0
        ]
        assert written, (
            "Expected _prefetch_selection_aux_disk_cache to write cache files"
        )


def test_ood_firewall_checkpoints_source_manifests_and_full_song_key() -> None:
    from stepcovnet.e2e_eval import ood_firewall
    from stepcovnet.stage2 import config, models, trainers_setup
    from tests.stage2._cache_teacher_helpers import _make_experiment
    from tests.stage2.selection_test import (
        _SMALL_MERT_DIM,
        _write_synthetic_selection_dataset,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        root = tmp_p / "data"
        root.mkdir(parents=True, exist_ok=True)
        idx_path = _write_synthetic_selection_dataset(
            root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
        )
        base_exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDCL, ctx=8)
        mdl = models.build_selection_model(base_exp)

        # 1) --checkpoints WITHOUT --dataset_config carrying OOD training_index_path / extra_sources.
        bad_idx_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                **{
                    **base_exp.dataset.as_dict(),
                    "training_index_path": "data/ood_multigenre/training_index_clean.json",
                }
            ),
            model=base_exp.model,
            run=base_exp.run,
        )
        bad_idx_ckpt = tmp_p / "teacher_id_name_a.pt"
        models.save_selection_checkpoint(mdl, bad_idx_exp, bad_idx_ckpt)

        bad_extra_exp = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                **{
                    **base_exp.dataset.as_dict(),
                    "extra_sources": [["data/cute/training_index.json", "data/cute"]],
                }
            ),
            model=base_exp.model,
            run=base_exp.run,
        )
        bad_extra_ckpt = tmp_p / "teacher_id_name_b.pt"
        models.save_selection_checkpoint(mdl, bad_extra_exp, bad_extra_ckpt)

        for ckpt in (bad_idx_ckpt, bad_extra_ckpt):
            with pytest.raises(ood_firewall.BlindOODFirewallError):
                aleatoric_kd_cache.validate_checkpoint_eff_ds(ckpt)
            res = subprocess.run(
                [
                    sys.executable,
                    str(_CACHE_SCRIPT),
                    "--checkpoints",
                    str(ckpt),
                    "--device",
                    "cpu",
                    "--output",
                    str(tmp_p / "blocked.npz"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode != 0
            assert "BlindOODFirewallError" in res.stderr

        # 2) source_manifests round-trip in write_teacher_bundle (.npz and .pt).
        p_ok = np.full((4, constants.N_ARROW_CLASSES), 0.0, dtype=np.float16)
        p_ok[:, 0] = 1.0
        manifests = ["data/final_data/training_index_clean.json"]
        b_npz = tmp_p / "bundle_rt.npz"
        b_pt = tmp_p / "bundle_rt.pt"
        teacher_bundle_io.write_teacher_bundle(
            b_npz,
            [("final_data/song_a", "hard", None, p_ok)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
            source_manifests=manifests,
        )
        teacher_bundle_io.write_teacher_bundle(
            b_pt,
            [("final_data/song_a", "hard", None, p_ok)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
            source_manifests=manifests,
        )
        with np.load(b_npz, allow_pickle=False) as arc:
            meta_npz = json.loads(str(arc["__meta__"].item()))
        assert meta_npz["source_manifests"] == manifests
        pt_payload = torch.load(b_pt, weights_only=False)
        assert pt_payload["source_manifests"] == manifests

        # 3) Full song_key OOD token inside an ID-named bundle prefix.
        ood_song_shard = tmp_p / "id_shard_ood_song.npz"
        teacher_bundle_io.write_teacher_bundle(
            ood_song_shard,
            [("final_data/cute_remix_song", "hard", None, p_ok)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            aleatoric_kd_cache.build_phase3_bundle_from_shards(
                [ood_song_shard], tmp_p / "blocked_p3.npz"
            )
        p3_ood_song = tmp_p / "p3_ood_song.npz"
        idx_u8, pr_f16 = aleatoric_kd.pack_sparse_teacher_probs(
            p_ok.astype(np.float32), top_k=16
        )
        zeros_f16 = np.zeros((4,), dtype=np.float16)
        aleatoric_kd.write_phase3_distill_bundle(
            p3_ood_song,
            [("final_data/sweet3_track", "hard", idx_u8, pr_f16, zeros_f16, zeros_f16)],
            top_k=16,
            n_teachers=1,
        )
        run_cfg = config.SelectionRunConfig(
            use_aleatoric_kd=True, kd_teacher_logits_path=str(p3_ood_song)
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            trainers_setup.load_validated_phase3_bundle([], run_cfg)

        # 4) Mismatched shard metadata raises ValueError instead of silent all(...).
        s_base = tmp_p / "s_base.npz"
        teacher_bundle_io.write_teacher_bundle(
            s_base,
            [("final_data/song_a", "hard", None, p_ok)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
        )
        for name, kw in (
            ("temp", {"temperature": 2.0, "k4_tta": True, "blend_mode": "probs"}),
            ("k4", {"temperature": 1.0, "k4_tta": False, "blend_mode": "probs"}),
            ("blend", {"temperature": 1.0, "k4_tta": True, "blend_mode": "logits"}),
        ):
            s_bad = tmp_p / f"s_bad_{name}.npz"
            teacher_bundle_io.write_teacher_bundle(
                s_bad,
                [("final_data/song_a", "hard", None, p_ok)],
                top_k=constants.N_ARROW_CLASSES,
                **kw,
            )
            with pytest.raises(ValueError, match="mismatch"):
                aleatoric_kd_cache.build_phase3_bundle_from_shards(
                    [s_base, s_bad], tmp_p / f"out_{name}.npz"
                )
        s_bad_topk = tmp_p / "s_bad_topk.npz"
        teacher_bundle_io.write_teacher_bundle(
            s_bad_topk,
            [
                (
                    "final_data/song_a",
                    "hard",
                    idx_u8.astype(np.uint8),
                    pr_f16.astype(np.float16),
                )
            ],
            top_k=16,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
        )
        with pytest.raises(ValueError, match="top_k mismatch"):
            aleatoric_kd_cache.build_phase3_bundle_from_shards(
                [s_base, s_bad_topk], tmp_p / "out_topk.npz"
            )

        # 5) _peek_teacher_aux_sig exposes full 6-tuple metadata.
        exp_m = config.SelectionExperimentConfig(
            dataset=config.SelectionDatasetConfig(
                **{
                    **base_exp.dataset.as_dict(),
                    "secondary_mert_file_suffix": ".mert.npy",
                    "mert_features_dir": "feats_alt",
                    "motif_version": 2,
                }
            ),
            model=base_exp.model,
            run=base_exp.run,
        )
        ckpt_m = tmp_p / "teacher_full_sig.pt"
        models.save_selection_checkpoint(mdl, exp_m, ckpt_m)
        sig = aleatoric_kd_cache._peek_teacher_aux_sig(ckpt_m)
        assert sig == (
            exp_m.dataset.mert_file_suffix,
            ".mert.npy",
            int(exp_m.dataset.audio_radius),
            exp_m.dataset.audio_feature_type,
            "feats_alt",
            2,
        )

        # 6) collect_ds_source_manifests includes data_root and extra_sources[i][1].
        from unittest import mock

        ds_roots = config.SelectionDatasetConfig(
            **{
                **base_exp.dataset.as_dict(),
                "training_index_path": "data/final_data/training_index_clean.json",
                "data_root": "data/ood_multigenre",
                "extra_sources": [
                    ["data/final_data/other.json", "data/cute_root"],
                ],
                "include_bundles": ["final_data"],
            }
        )
        collected = teacher_bundle_io.collect_ds_source_manifests(ds_roots)
        assert "data/ood_multigenre" in collected
        assert "data/cute_root" in collected
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            aleatoric_kd_cache.validate_distill_inputs(collected)

        # 7) Low-RAM host disables multi-model shard_output_paths grouping.
        low_ram_calls: list[str] = []
        p_a = tmp_p / "lr_a.pt"
        p_b = tmp_p / "lr_b.pt"
        models.save_selection_checkpoint(mdl, base_exp, p_a)
        models.save_selection_checkpoint(mdl, base_exp, p_b)
        with (
            mock.patch.object(
                teacher_cache, "is_low_ram_host", return_value=True, autospec=True
            ),
            mock.patch.object(
                teacher_cache,
                "cache_selection_teacher_logits",
                side_effect=lambda ckpts, out_p, **_: (
                    low_ram_calls.append(",".join(str(c) for c in ckpts)),
                    teacher_bundle_io.write_teacher_bundle(
                        pathlib.Path(out_p),
                        [("final_data/song_a", "hard", None, p_ok)],
                        top_k=constants.N_ARROW_CLASSES,
                        temperature=1.0,
                        k4_tta=False,
                        blend_mode="probs",
                    ),
                ),
                autospec=True,
            ),
        ):
            aleatoric_kd_cache._cache_or_reuse_teacher_shards(
                [str(p_a), str(p_b)],
                shard_dir=tmp_p / "lr_shards",
                split="train",
                k4_tta=False,
                dataset_config_path="",
                device="cpu",
                max_charts=2,
                batch_size=2,
                prefetch_next_aux=False,
                persistent=True,
            )
        assert low_ram_calls == [str(p_a), str(p_b)]


def test_audit_regressions_merge_guards_shard_idx_and_stage2_firewall() -> None:
    from unittest import mock

    from stepcovnet.e2e_eval import ood_firewall
    from stepcovnet.stage2 import (
        aleatoric_kd_cache_guards,
        datasets,
        models,
    )
    from stepcovnet.stage2.evaluation import static_runners
    from tests.stage2._cache_teacher_helpers import _make_experiment
    from tests.stage2.selection_test import (
        _SMALL_MERT_DIM,
        _write_synthetic_selection_dataset,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        p_ok = np.full((3, constants.N_ARROW_CLASSES), 0.0, dtype=np.float16)
        p_ok[:, 0] = 1.0
        idx_u8, pr_f16 = aleatoric_kd.pack_sparse_teacher_probs(
            p_ok.astype(np.float32), top_k=16
        )

        s0 = tmp_p / "id_s0.npz"
        s1 = tmp_p / "id_s1.npz"
        teacher_bundle_io.write_teacher_bundle(
            s0,
            [("final_data/song_a", "hard", None, p_ok)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
            source_manifests=["data/final_data/training_index_clean.json"],
        )
        # Different valid top_k is allowed when merging bundles.
        teacher_bundle_io.write_teacher_bundle(
            s1,
            [("final_data/song_a", "hard", idx_u8, pr_f16)],
            top_k=16,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
            source_manifests=["data/final_data/training_index_clean.json"],
        )
        merged_ok = tmp_p / "merged_ok.npz"
        rep = teacher_bundle_io.merge_teacher_bundles([s0, s1], merged_ok, top_k=16)
        assert rep["n_charts"] == 1 and merged_ok.is_file()

        # merge_teacher_bundles rejects OOD source_manifests, config, and song_key.
        s_ood_m = tmp_p / "id_sm.npz"
        teacher_bundle_io.write_teacher_bundle(
            s_ood_m,
            [("final_data/song_a", "hard", None, p_ok)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
            source_manifests=["data/ood_multigenre/training_index_clean.json"],
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            teacher_bundle_io.merge_teacher_bundles([s_ood_m], tmp_p / "no1.npz")
        s_ood_k = tmp_p / "id_sk.npz"
        teacher_bundle_io.write_teacher_bundle(
            s_ood_k,
            [("final_data/cute_song", "hard", None, p_ok)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=True,
            blend_mode="probs",
        )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            teacher_bundle_io.merge_teacher_bundles([s_ood_k], tmp_p / "no2.npz")
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            teacher_bundle_io.merge_teacher_bundles(
                [s0], tmp_p / "no3.npz", dataset_config_path="configs/sweet3_eval.json"
            )

        # merge_teacher_bundles rejects format / temperature / blend_mode / k4_tta mismatch.
        for name, kw in (
            ("temp", {"temperature": 2.0, "k4_tta": True, "blend_mode": "probs"}),
            ("blend", {"temperature": 1.0, "k4_tta": True, "blend_mode": "logits"}),
            ("k4", {"temperature": 1.0, "k4_tta": False, "blend_mode": "probs"}),
        ):
            sb = tmp_p / f"bad_{name}.npz"
            teacher_bundle_io.write_teacher_bundle(
                sb,
                [("final_data/song_a", "hard", None, p_ok)],
                top_k=constants.N_ARROW_CLASSES,
                **kw,
            )
            with pytest.raises(ValueError, match="mismatch"):
                teacher_bundle_io.merge_teacher_bundles(
                    [s0, sb], tmp_p / f"m_{name}.npz"
                )
        s_bad_fmt = tmp_p / "bad_fmt.npz"
        np.savez(
            s_bad_fmt,
            __meta__=np.array(
                json.dumps(
                    {
                        "format": "wrong_fmt",
                        "top_k": constants.N_ARROW_CLASSES,
                        "keys": [["final_data/song_a", "hard"]],
                    }
                )
            ),
            prob_0=p_ok,
        )
        with pytest.raises(ValueError, match="format"):
            teacher_bundle_io.merge_teacher_bundles([s_bad_fmt], tmp_p / "m_fmt.npz")

        # _is_valid_teacher_shard rejects sparse shard missing idx_0.npy.
        assert aleatoric_kd_cache_guards._is_valid_teacher_shard(s1) is True
        s_missing_idx = tmp_p / "sparse_no_idx.npz"
        np.savez(
            s_missing_idx,
            __meta__=np.array(
                json.dumps(
                    {
                        "format": aleatoric_kd_cache_guards.TEACHER_KD_FORMAT,
                        "top_k": 16,
                        "n_classes": constants.N_ARROW_CLASSES,
                        "keys": [["final_data/song_a", "hard"]],
                    }
                )
            ),
            prob_0=pr_f16,
        )
        assert aleatoric_kd_cache_guards._is_valid_teacher_shard(s_missing_idx) is False
        with (
            np.load(s_missing_idx, allow_pickle=False) as arc_bad,
            pytest.raises(ValueError, match="expected 256"),
        ):
            teacher_bundle_io._reconstruct_chart_probs(arc_bad, 0)

        # build_phase3_bundle_from_shards rejects OOD meta_stacker_path.
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            aleatoric_kd_cache.build_phase3_bundle_from_shards(
                [s0],
                tmp_p / "blocked_ms.npz",
                meta_stacker_path=tmp_p / "ood_multigenre_stacker.pt",
            )

        # _validate_shard_metas checks data_root, extra_sources, eval_suites, manifest.
        base_meta = {
            "format": aleatoric_kd_cache_guards.TEACHER_KD_FORMAT,
            "top_k": 256,
            "keys": [["final_data/song_a", "hard"]],
        }
        for key, val in (
            ("data_root", "data/ood_multigenre"),
            ("extra_sources", [["data/final_data/a.json", "data/cute_root"]]),
            ("eval_suites", ["sweet3"]),
            ("manifest", "data/blind_mg/index.json"),
        ):
            with pytest.raises(ood_firewall.BlindOODFirewallError):
                aleatoric_kd_cache_guards._validate_shard_metas(
                    [{**base_meta, key: val}]
                )

        # Stage-2 teacher_cache validates ckpt_path and loaded chart.song_key before scoring.
        root = tmp_p / "s2_data"
        root.mkdir(parents=True, exist_ok=True)
        idx_path = _write_synthetic_selection_dataset(
            root, with_mel=False, with_mert=True, mert_dim=_SMALL_MERT_DIM
        )
        exp = _make_experiment(idx_path, root, constants.MODEL_TYPE_DDC, ctx=8)
        mdl = models.build_selection_model(exp)
        id_ckpt = tmp_p / "id_teacher.pt"
        models.save_selection_checkpoint(mdl, exp, id_ckpt)
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            teacher_cache.cache_selection_teacher_logits(
                [tmp_p / "cute_teacher.pt"], tmp_p / "blocked_ckpt.npz", device="cpu"
            )
        with pytest.raises(ood_firewall.BlindOODFirewallError):
            teacher_cache.cache_selection_teacher_logits(
                [id_ckpt],
                tmp_p / "blocked_ds_cfg.npz",
                dataset_config_path=str(tmp_p / "ood_multigenre_cfg.json"),
                device="cpu",
            )
        import dataclasses

        real_charts = datasets.load_selection_split(exp.dataset, split="val")
        ood_chart = dataclasses.replace(
            real_charts[0], song_key="final_data/cute_secret_song"
        )
        out_blocked = tmp_p / "blocked_song.npz"
        with (
            mock.patch.object(
                datasets,
                "load_selection_split",
                autospec=True,
                return_value=[ood_chart],
            ),
            pytest.raises(ood_firewall.BlindOODFirewallError),
        ):
            teacher_cache.cache_selection_teacher_logits(
                [id_ckpt], out_blocked, split="val", device="cpu", use_amp=False
            )
        assert not out_blocked.exists()

        # evict_stale_fused_runners counts only entries where pop() returned non-None.
        class _PhantomCache(dict[tuple[object, ...], object]):
            def keys(self):  # type: ignore[override]
                return [("phantom", 1)]

        orig_evictions = static_runners.STATIC_STEP_RUNNER_STATS["evictions"]
        with mock.patch.object(
            static_runners,
            "FUSED_ENSEMBLE_RUNNER_CACHE",
            _PhantomCache(),
        ):
            assert (
                static_runners.evict_stale_fused_runners(
                    None, [], device=torch.device("cpu")
                )
                == 0
            )
        assert static_runners.STATIC_STEP_RUNNER_STATS["evictions"] == orig_evictions

        # prefetch respects max_charts <= 0 as unlimited (no empty slice).
        with (
            mock.patch.object(
                teacher_cache, "is_low_ram_host", return_value=False, autospec=True
            ),
            mock.patch.object(
                datasets, "precompute_selection_aux", autospec=True
            ) as spy_pre,
        ):
            assert aleatoric_kd_cache._prefetch_selection_aux_disk_cache(
                id_ckpt, split="val", max_charts=0
            )
        assert spy_pre.call_count == 1
        assert len(spy_pre.call_args.args[0]) == len(real_charts)

        # aux_disk_cache closes ._mmap before unlinking stale .pooled.npy and checks free_bytes.
        from stepcovnet.stage2.datasets import aux_disk_cache

        aux_dir = tmp_p / "aux_mmap"
        aux_dir.mkdir()
        pooled_p = aux_dir / "stale.pooled.npy"
        np.save(pooled_p, np.zeros((2, 2, 4), dtype=np.float32))
        assert not aux_disk_cache._load_pooled_bundle(
            pooled_p, real_charts, exp.dataset, force_mmap=True
        )
        assert not pooled_p.exists()

        # Re-create stale file and simulate low disk space: stale file must NOT be unlinked.
        np.save(pooled_p, np.zeros((1, 1, 1), dtype=np.float32))
        for ch in real_charts:
            ch._ddcl_mert_pooled_cache = (
                int(exp.dataset.audio_radius),
                np.zeros((ch.n_steps, 2, 4), dtype=np.float32),
            )
        import shutil
        from collections import namedtuple

        usage = namedtuple("usage", ["total", "used", "free"])
        with mock.patch.object(
            shutil, "disk_usage", return_value=usage(10, 9, 1), autospec=True
        ):
            aux_disk_cache.save_cached_aux(
                aux_dir, "stale", real_charts, exp.dataset, motif_k=4, need_pooled=True
            )
        assert pooled_p.is_file()


@pytest.mark.parametrize("use_kind_cal", [False, True])
def test_meta_stacker_refiner_matches_step_by_step_reference(
    use_kind_cal: bool,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import dataclasses

    from stepcovnet.dataset_prep import constants as prep_constants
    from stepcovnet.dataset_prep import models as prep_models
    from stepcovnet.dataset_prep import training_index
    from stepcovnet.stacking import meta_stacker as ms_pkg
    from stepcovnet.stage2 import config, datasets, hold_state

    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    n_models = 3
    weights = [0.5, 0.3, 0.2]
    # Rich pattern covering taps, holds, double-holds, releases, jacks, jumps, crossovers.
    rows = [
        "1000",
        "0100",
        "0010",
        "0001",
        "0010",
        "0010",
        "0100",
        "1001",
        "2000",
        "0010",
        "0100",
        "3000",
        "0020",
        "2000",
        "0100",
        "3030",
        "0110",
        "1000",
        "0001",
        "0100",
        "0010",
        "0001",
        "1000",
        "0100",
        "0200",
        "0010",
        "0001",
        "0300",
        "1000",
        "0010",
        "0100",
        "0001",
    ]
    # Variable beat gaps: 16ths, 8ths, quarters, and a long pause (120 BPM => 0.5s/beat).
    beat_gaps = [
        0.5,
        0.25,
        0.25,
        0.5,
        0.125,
        0.125,
        0.5,
        1.0,
        0.5,
        0.5,
        0.25,
        0.5,
        0.5,
        0.25,
        0.5,
        1.0,
        0.5,
        0.25,
        0.25,
        0.25,
        0.5,
        0.5,
        0.75,
        0.5,
        0.5,
        0.25,
        0.25,
        0.5,
        0.5,
        0.25,
        0.25,
    ]
    beats = np.concatenate([[0.0], np.cumsum(beat_gaps)]).astype(np.float64)
    times = (0.5 * beats).tolist()
    codes = [int(r, 4) for r in rows]
    n_steps = len(codes)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        root = tmp_p / "data"
        idx_entries: list[training_index.TrainingIndexEntry] = []
        song_diffs = [("song_h", "hard"), ("song_c", "challenge")]
        for song_id, diff in song_diffs:
            song_dir = root / "final_data" / song_id
            song_dir.mkdir(parents=True, exist_ok=True)
            (song_dir / f"{song_id}.ogg").write_bytes(b"")
            p_chart = prep_models.ParsedChart(
                summary=prep_models.ChartSummary(
                    stepstype="dance-single",
                    difficulty=diff,
                    difficulty_kind="standard",
                    meter=10 if diff == "hard" else 14,
                    chart_name="",
                    credit="",
                    num_steps=n_steps,
                ),
                times_sec=times,
                arrow_rows=rows,
                column_codes=codes,
            )
            pack = prep_models.ParsedSongPack(
                schema_version=prep_constants.SCHEMA_VERSION,
                normalized_bundle="final_data",
                normalized_id=song_id,
                source_pack_relpath=f"final_data/{song_id}",
                source_simfile=f"{song_id}.sm",
                metadata=prep_models.SimfileMetadata(
                    title=song_id,
                    artist="test",
                    subtitle="",
                    music_filename=f"{song_id}.ogg",
                    offset_sec=0.0,
                    initial_bpm=120.0,
                    bpm_segments=[prep_models.BpmSegment(start_beat=0.0, bpm=120.0)],
                    selectable=True,
                ),
                charts=[p_chart],
                default_chart_index=0,
                available_charts=[],
                audio_filename=f"{song_id}.ogg",
                audio_source="music_tag",
                audio_resolved_relpath=f"final_data/{song_id}/{song_id}.ogg",
                warnings=[],
            )
            chart_rel = f"final_data/{song_id}/{song_id}.chart.json"
            (root / chart_rel).write_text(json.dumps(pack.as_dict()), encoding="utf-8")
            idx_entries.append(
                training_index.TrainingIndexEntry(
                    split="train",
                    normalized_bundle="final_data",
                    normalized_id=song_id,
                    chart_index=0,
                    output_relpath=f"final_data/{song_id}",
                    chart_relpath=chart_rel,
                    audio_relpath=f"final_data/{song_id}/{song_id}.ogg",
                    difficulty=diff,
                    meter=p_chart.summary.meter,
                    num_steps=n_steps,
                )
            )
        idx = training_index.TrainingIndex(
            schema_version=prep_constants.SCHEMA_VERSION,
            output_dir=str(root),
            split_policy=training_index.SPLIT_POLICY_STRATIFIED_SONG_V1,
            split_seed=0,
            val_fraction=0.0,
            created_at="2026-12-19T00:00:00Z",
            counts=training_index.TrainingIndexCounts(
                songs={"train": len(idx_entries)},
                rows={"train": len(idx_entries)},
            ),
            entries=idx_entries,
        )
        idx_path = root / "training_index_clean.json"
        idx_path.write_text(json.dumps(dataclasses.asdict(idx)), encoding="utf-8")
        ds_cfg = config.SelectionDatasetConfig(
            training_index_path=str(idx_path),
            data_root=str(root),
            audio_feature_type=constants.AUDIO_TYPE_NONE,
        )
        ds_cfg_p = tmp_p / "ds_cfg.json"
        ds_cfg_p.write_text(json.dumps({"dataset": ds_cfg.as_dict()}), encoding="utf-8")

        # Build a non-trivial MetaStacker with non-zero head, norm stats, and alpha != 1.
        stacker = ms_pkg.CausalEnsembleMetaStacker(
            n_models=n_models,
            top_k=12,
            seq_dim=24,
            model_families=("ddcl", "itgpt", "ddcl"),
            model_backbones=("mert", "muq", "mert"),
            use_kind_calibration_features=use_kind_cal,
            weights=weights,
            dropout=0.2,
        )
        with torch.no_grad():
            last_lin = stacker.head[-1]
            assert isinstance(last_lin, torch.nn.Linear)
            last_lin.weight.copy_(torch.randn_like(last_lin.weight) * 0.2)
            last_lin.bias.copy_(torch.randn_like(last_lin.bias) * 0.1)
            stacker.alpha.fill_(1.15)
        stacker.set_normalization(
            mu_xf=rng.normal(0.0, 0.3, size=(stacker.n_cand_feats,)).astype(np.float32),
            sd_xf=rng.uniform(0.5, 2.0, size=(stacker.n_cand_feats,)).astype(
                np.float32
            ),
            mu_sc=rng.normal(0.0, 0.3, size=(stacker.n_step_feats,)).astype(np.float32),
            sd_sc=rng.uniform(0.5, 2.0, size=(stacker.n_step_feats,)).astype(
                np.float32
            ),
        )
        stacker_p = tmp_p / "meta_stacker_id.pt"
        ms_pkg.save_meta_stacker_checkpoint(stacker_p, stacker)

        refiner = aleatoric_kd_cache._build_meta_stacker_refiner(
            stacker_p,
            dataset_config_path=ds_cfg_p,
            split="train",
            weights=weights,
            device="cpu",
        )
        loaded_stacker, _ = ms_pkg.load_meta_stacker_checkpoint(stacker_p, device="cpu")
        loaded_stacker.eval()
        chart_map = {
            (ch.song_key, ch.difficulty.strip().lower()): ch
            for ch in datasets.load_selection_split(ds_cfg, split="train")
        }

        m_logits = rng.normal(
            0.0, 2.0, size=(n_models, n_steps, constants.N_ARROW_CLASSES)
        ).astype(np.float32)
        m_probs = np.exp(m_logits - m_logits.max(axis=-1, keepdims=True))
        m_probs /= m_probs.sum(axis=-1, keepdims=True)
        # Include exact zeros on tail classes to verify clip parity with log(clip(p, 1e-12)).
        m_probs[:, :, 200:] = 0.0
        m_probs /= m_probs.sum(axis=-1, keepdims=True)
        p_ens = np.tensordot(
            np.asarray(weights, dtype=np.float32), m_probs, axes=(0, 0)
        )

        for song_id, diff in song_diffs:
            sk = f"final_data/{song_id}"
            vec_out = refiner(sk, diff, m_probs, p_ens)

            # Step-by-step reference using refine_step_logits.
            ch = chart_map[(sk, diff)]
            ref_logits = np.log(np.clip(m_probs, 1e-12, None)).astype(np.float32)
            ch_beats = np.asarray(ch.beats, dtype=np.float32)
            holding = np.zeros(constants.N_PANELS, dtype=np.int64)
            foot, hidden = hold_state.FootStanceState(), None
            ref_out = np.empty((n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
            for t in range(n_steps):
                sb = float(ch_beats[t]) if t < ch_beats.shape[0] else None
                rl, hidden = loaded_stacker.refine_step_logits(
                    ref_logits[:, t, :],
                    weights=weights,
                    holding=holding,
                    is_last_step=(t == n_steps - 1),
                    progress=float(t) / float(max(1, n_steps - 1)),
                    delta_beat_prev=float(ch_beats[t] - ch_beats[t - 1])
                    if t > 0
                    else 0.0,
                    delta_beat_next=float(ch_beats[t + 1] - ch_beats[t])
                    if t + 1 < n_steps
                    else 0.0,
                    difficulty=diff,
                    foot_state=foot,
                    step_beat=sb,
                    hidden=hidden,
                )
                ref_out[t] = teacher_bundle_io.logits_to_probs(rl[None, :])[0]
                code = int(ch.arrow_codes[t])
                holding = hold_state.update_hold_state(holding, code)
                foot = hold_state.update_foot_stance_state(foot, code, step_beat=sb)

            assert vec_out.shape == ref_out.shape
            assert vec_out.dtype == np.float32
            assert np.allclose(vec_out.sum(axis=-1), 1.0, atol=1e-5)
            max_abs_diff = float(np.max(np.abs(vec_out - ref_out)))
            assert max_abs_diff < 1e-4, f"max_abs_diff={max_abs_diff}"
            # Ensure the residual head genuinely altered the ensemble distribution.
            assert float(np.max(np.abs(vec_out - p_ens))) > 1e-3

        # Wrong model count raises ValueError with clear message.
        with pytest.raises(ValueError, match="expects 3 models"):
            refiner("final_data/song_h", "hard", m_probs[:2], p_ens)

        # End-to-end build_phase3_bundle_from_shards with meta_stacker_path + progress log.
        shard_paths: list[pathlib.Path] = []
        for m_idx in range(n_models):
            sp = tmp_p / f"id_shard_{m_idx}.npz"
            teacher_bundle_io.write_teacher_bundle(
                sp,
                [
                    (f"final_data/{sid}", diff, None, m_probs[m_idx].astype(np.float16))
                    for sid, diff in song_diffs
                ],
                top_k=constants.N_ARROW_CLASSES,
                temperature=1.0,
                k4_tta=False,
                blend_mode="probs",
            )
            shard_paths.append(sp)
        report = aleatoric_kd_cache.build_phase3_bundle_from_shards(
            shard_paths,
            tmp_p / "p3_ms_out.npz",
            weights=weights,
            meta_stacker_path=stacker_p,
            dataset_config_path=ds_cfg_p,
            split="train",
            device="cpu",
        )
        assert report["meta_stacker_used"] is True
        assert report["n_charts"] == 2
        captured = capsys.readouterr().out
        assert "[cache phase3 KD] blend 2/2 charts" in captured


def test_build_phase3_bundle_logs_progress_every_500_charts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        n_charts = 501
        p_one = np.zeros((2, constants.N_ARROW_CLASSES), dtype=np.float16)
        p_one[:, 0] = 1.0
        shard_p = tmp_p / "id_many.npz"
        teacher_bundle_io.write_teacher_bundle(
            shard_p,
            [(f"final_data/song_{i}", "hard", None, p_one) for i in range(n_charts)],
            top_k=constants.N_ARROW_CLASSES,
            temperature=1.0,
            k4_tta=False,
            blend_mode="probs",
        )
        report = aleatoric_kd_cache.build_phase3_bundle_from_shards(
            [shard_p],
            tmp_p / "p3_many.npz",
        )
        assert report["n_charts"] == n_charts
        out = capsys.readouterr().out
        assert "[cache phase3 KD] blend 500/501 charts" in out
        assert "[cache phase3 KD] blend 501/501 charts" in out
