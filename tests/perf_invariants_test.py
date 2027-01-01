from __future__ import annotations

import importlib
import inspect
import json
import os
import pathlib
import shutil
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from stepcovnet.slot48 import dataset_cache, datasets
from stepcovnet.stacking.ensemble import cache as ens_cache
from stepcovnet.stacking.ensemble import cli as ens_cli
from stepcovnet.stacking.ensemble import runner as ens_runner
from stepcovnet.stage1.datasets import prefetch
from stepcovnet.stage1.evaluation import predict
from stepcovnet.stage2.evaluation import chart_eval

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class PerfInvariantsTest(unittest.TestCase):
    """Cross-module regression guards preventing recurring perf/config bugs."""

    def test_eval_page_cache_policy_matches_single_source_val_cap(self) -> None:
        for ram_gib in (24.0, 32.0, 40.0, 44.0, 48.0, 53.0, 64.0):
            cap = dataset_cache.val_lazy_cache_cap(ram_gib)
            self.assertFalse(
                predict.should_drop_eval_page_cache("cuda", cap, ram_gib),
                f"Eval evicted page cache at n_unique_songs==val_lazy_cache_cap={cap} on {ram_gib} GiB",
            )
            self.assertTrue(
                predict.should_drop_eval_page_cache("cuda", cap + 1, ram_gib),
                f"Eval failed to evict page cache at cap+1={cap + 1} on {ram_gib} GiB",
            )
        # High-RAM SSD-backed memmap val caches retain expanded val_v2 (>=294 songs)
        # in Linux's reclaimable clean OS page cache without POSIX_FADV_DONTNEED thrash.
        cap_ssd_53 = dataset_cache.val_lazy_cache_cap(53.0, has_ssd_cache=True)
        self.assertGreaterEqual(cap_ssd_53, 294)
        self.assertFalse(
            predict.should_drop_eval_page_cache("cuda", 294, 53.0, has_ssd_cache=True)
        )
        self.assertFalse(
            predict.should_drop_eval_page_cache(
                "cuda", 294, 53.0, lazy_cache_max_songs=cap_ssd_53
            )
        )
        self.assertTrue(
            predict.should_drop_eval_page_cache(
                "cuda", cap_ssd_53 + 1, 53.0, has_ssd_cache=True
            )
        )

    def test_evict_beat_cache_for_space_removes_oldest_stale_files_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            old_a = root / "old_a.npy"
            old_b = root / "old_b.npy"
            fresh = root / "fresh.npy"
            for p in (old_a, old_b, fresh):
                p.write_bytes(b"x" * 1024)
            now = time.time()
            os.utime(old_a, (now - 300, now - 300))
            os.utime(old_b, (now - 120, now - 120))
            os.utime(fresh, (now - 5, now - 5))

            usage_seq = [
                shutil._ntuple_diskusage(100, 95, 5),
                shutil._ntuple_diskusage(100, 80, 20),
            ]
            with mock.patch.object(
                dataset_cache.shutil,
                "disk_usage",
                side_effect=usage_seq,
                autospec=True,
            ):
                evicted = dataset_cache.evict_beat_cache_for_space(
                    root, needed_bytes=5, min_free_bytes=10, min_age_seconds=60.0
                )
            self.assertEqual(evicted, 1)
            self.assertFalse(old_a.exists())
            self.assertTrue(old_b.exists())
            self.assertTrue(fresh.exists())

            # Protected open mmap files must never be unlinked, and stalled
            # disk-free readings must abort after 2 unlinks (no cache wipe).
            old_c = root / "old_c.npy"
            old_d = root / "old_d.npy"
            old_e = root / "old_e.npy"
            for idx, p in enumerate((old_c, old_d, old_e), start=1):
                p.write_bytes(b"x" * 1024)
                os.utime(p, (now - 200 + idx, now - 200 + idx))
            with mock.patch.object(
                dataset_cache.shutil,
                "disk_usage",
                return_value=shutil._ntuple_diskusage(100, 95, 5),
                autospec=True,
            ):
                evicted2 = dataset_cache.evict_beat_cache_for_space(
                    root,
                    needed_bytes=5,
                    min_free_bytes=10,
                    min_age_seconds=60.0,
                    protected_filenames=[str(old_b)],
                )
            self.assertEqual(evicted2, 2)
            self.assertTrue(old_b.exists())
            self.assertTrue(old_e.exists())

    def test_hot_song_loaders_never_evict_rewrite_ssd_cache_below_disk_floor(
        self,
    ) -> None:
        # Calling evict_beat_cache_for_space inside hot per-song loaders causes
        # 100% write-amplification thrash on tight cloud disks (crashing PD read
        # bandwidth). Verify neither single-SSL nor multi-SSL loader calls it.
        from stepcovnet.stage1.datasets import ssl_loading

        single_src = inspect.getsource(dataset_cache.make_lazy_song_loader)
        dual_src = inspect.getsource(ssl_loading._make_lazy_dual_ssl_loader)
        self.assertNotIn("evict_beat_cache_for_space", single_src)
        self.assertNotIn("evict_beat_cache_for_space", dual_src)

    def test_stage2_eval_entrypoints_default_ddcl_batch_size_to_none(self) -> None:
        checked = 0
        for mod in (ens_cache, ens_runner, chart_eval):
            for name, fn in inspect.getmembers(mod, inspect.isfunction):
                if fn.__module__ != mod.__name__:
                    continue
                sig = inspect.signature(fn)
                if "ddcl_batch_size" in sig.parameters:
                    checked += 1
                    self.assertIsNone(
                        sig.parameters["ddcl_batch_size"].default,
                        f"{mod.__name__}.{name} hardcoded ddcl_batch_size instead of None auto-cap",
                    )
        self.assertGreaterEqual(checked, 6)
        parser = ens_cli.build_parser()
        self.assertIsNone(parser.get_default("ddcl_batch_size"))

    def test_hold_active_head_configs_always_supervise_hold_active_loss(self) -> None:
        violations: list[str] = []
        for path in sorted((_REPO_ROOT / "configs" / "stage1").glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            model_cfg = data.get("model", {})
            run_cfg = data.get("run", {})
            if (
                model_cfg.get("hold_active_head")
                and float(run_cfg.get("hold_active_loss_weight", 0.0)) <= 0.0
            ):
                violations.append(path.name)
        self.assertEqual(
            violations,
            [],
            f"Configs enable hold_active_head=True without hold_active_loss_weight > 0: {violations}",
        )

    def test_multigenre_gpu_configs_enable_compilation(self) -> None:
        violations: list[str] = []
        for rel_dir, key in (
            ("configs/stage1", "jit_compile"),
            ("configs/stage2", "compile_model"),
        ):
            for path in sorted((_REPO_ROOT / rel_dir).glob("*multigenre*.json")):
                data = json.loads(path.read_text(encoding="utf-8"))
                run_cfg = data.get("run", {})
                if key in run_cfg and run_cfg[key] is not True:
                    violations.append(f"{rel_dir}/{path.name}:{key}={run_cfg[key]}")
        self.assertEqual(violations, [])

    def test_acoustic_balance_extracts_real_bpm_from_chart_stream(self) -> None:
        tr = np.ones((8, 48, 84), dtype=np.float32)
        slow_stream = np.column_stack(
            [np.full(8, 10.0, dtype=np.float32), np.full(8, 75.0, dtype=np.float32)]
        )
        fast_stream = np.column_stack(
            [np.full(8, 10.0, dtype=np.float32), np.full(8, 185.0, dtype=np.float32)]
        )
        charts = [
            datasets.DdclChart(
                song_key=f"fast_{i}",
                difficulty="hard",
                meter=10,
                beat_audio=np.empty((0, 48, 4), dtype=np.float16),
                stream=fast_stream,
                slots=np.zeros((8, 48), dtype=np.float32),
                memlen=0,
                transient_features=tr,
                _beat_audio_loader=lambda: np.zeros((8, 48, 4), dtype=np.float16),
            )
            for i in range(6)
        ] + [
            datasets.DdclChart(
                song_key="slow_0",
                difficulty="hard",
                meter=10,
                beat_audio=np.empty((0, 48, 4), dtype=np.float16),
                stream=slow_stream,
                slots=np.zeros((8, 48), dtype=np.float32),
                memlen=0,
                transient_features=tr,
                _beat_audio_loader=lambda: np.zeros((8, 48, 4), dtype=np.float16),
            )
        ]
        weights = prefetch.compute_acoustic_balanced_chart_weights(
            charts, power=0.5, temperature=0.5, max_weight_ratio=4.0
        )
        # All charts share identical transient_features, so ONLY real BPM
        # extraction from chart.stream[:, 1] can upweight the rare 75 BPM song.
        self.assertGreater(float(weights[-1]), float(weights[0]) * 1.15)

    def test_colab_run_remote_never_passes_lsjson_in_argv_and_preserves_unarchived_vm(
        self,
    ) -> None:
        """Drive runs/ lsjson exceeds Linux MAX_ARG_STRLEN; must use file and never wipe unarchived weights."""
        script = (_REPO_ROOT / "scripts" / "colab_run_remote.sh").read_text(
            encoding="utf-8"
        )
        self.assertNotIn(
            'RUNS_JSON="$("$RCLONE" lsjson',
            script,
            msg="rclone lsjson output must be written to a temp file, never passed via argv (E2BIG).",
        )
        self.assertNotIn(
            'DRIVE_JSON="$(cat "$LSJSON_OUT")"',
            script,
            msg="data_archives lsjson must be read from file path, never passed via argv (E2BIG).",
        )
        self.assertIn('RUNS_JSON_FILE="$TMPD/runs_lsjson.json"', script)
        self.assertIn('ARCHIVE_DONE="0"', script)
        self.assertIn('ARCHIVE_DONE="1"', script)
        self.assertIn(
            'if [[ "$TRAIN_RC" == "0" && "$ARCHIVE_MODELS" != "none" && "$ARCHIVE_DONE" == "0" ]]',
            script,
            msg="cleanup() must preserve VM if archiving fails after successful training.",
        )

    def test_disk_caches_enforce_bounded_size_caps_and_pytest_isolates_xdg_cache(
        self,
    ) -> None:
        """All persistent StepCOVNet SSD caches must enforce max-size caps via disk_cache."""
        from stepcovnet.stage1.datasets import ssl_loading
        from stepcovnet.stage2.datasets import aux_disk_cache, aux_pooled_budget

        for fn in (
            dataset_cache.make_lazy_song_loader,
            ssl_loading._make_lazy_dual_ssl_loader,
            aux_pooled_budget.check_pooled_write_budget,
        ):
            src = inspect.getsource(fn)
            self.assertIn(
                "can_write_to_cache",
                src,
                msg=f"{fn.__module__}.{fn.__name__} must bound disk writes via core.disk_cache",
            )
        self.assertIn(
            "check_pooled_write_budget",
            inspect.getsource(aux_disk_cache.save_cached_aux),
        )
        self.assertIn(
            "enforce_disk_cache_budget",
            inspect.getsource(dataset_cache.resolve_beat_mert_cache_dir),
        )
        self.assertIn(
            "enforce_disk_cache_budget",
            inspect.getsource(aux_disk_cache.save_cached_aux),
        )
        # Pytest conftest must isolate XDG_CACHE_HOME away from ~/.cache.
        xdg = pathlib.Path(os.environ.get("XDG_CACHE_HOME", "")).resolve(strict=False)
        self.assertNotEqual(
            xdg,
            (pathlib.Path.home() / ".cache").resolve(strict=False),
            msg="tests/conftest.py must isolate XDG_CACHE_HOME so pytest never pollutes ~/.cache/stepcovnet",
        )
        # Pytest conftest must also isolate NUMBA_CACHE_DIR per process/xdist worker
        # so parallel workers never race writing/loading .nbc/.nbi files in shared
        # site-packages/librosa/**/__pycache__/.
        numba_cache = os.environ.get("NUMBA_CACHE_DIR", "").strip()
        self.assertTrue(
            bool(numba_cache),
            msg="tests/conftest.py must set NUMBA_CACHE_DIR to prevent xdist Numba cache races",
        )
        numba_cache_path = pathlib.Path(numba_cache).resolve(strict=False)
        self.assertTrue(
            numba_cache_path.is_dir(),
            msg=f"NUMBA_CACHE_DIR must exist as a directory, got {numba_cache_path}",
        )
        self.assertTrue(
            not ({"site-packages", "dist-packages"} & set(numba_cache_path.parts)),
            msg="NUMBA_CACHE_DIR must not point inside shared site-packages/dist-packages",
        )
        if os.environ.get("PYTEST_XDIST_WORKER"):
            self.assertTrue(
                numba_cache_path.is_relative_to(xdg),
                msg="Under pytest-xdist, NUMBA_CACHE_DIR must live inside the worker-isolated XDG_CACHE_HOME",
            )
        numba_cfg = importlib.import_module("numba.core.config")
        self.assertEqual(
            pathlib.Path(str(numba_cfg.CACHE_DIR)).resolve(strict=False),
            numba_cache_path,
            msg="numba.core.config.CACHE_DIR must pick up conftest.py's isolated NUMBA_CACHE_DIR",
        )

    def test_meta_stacker_stage1_aux_cpu_gpu_share_named_constants(self) -> None:
        """CPU and GPU meta-stacker feature extractors must share named constants."""
        import ast

        from stepcovnet.stacking.meta_stacker import gpu_refine
        from stepcovnet.stacking.meta_stacker_features import (
            chart_features,
            groups,
            stage1_aux,
            step_features,
        )
        from stepcovnet.stacking.meta_stacker_features import (
            constants as feat_const,
        )

        # Verify direct binding equality between GPU refine and single-source constants.
        self.assertEqual(gpu_refine.AUX_PROB_EPS, feat_const.AUX_PROB_EPS)
        self.assertEqual(gpu_refine.AUX_LOGIT_SCALE, feat_const.AUX_LOGIT_SCALE)
        self.assertEqual(gpu_refine.STAGE2A_LOGP_MIN, feat_const.STAGE2A_LOGP_MIN)
        self.assertEqual(gpu_refine.STAGE2A_LOGIT_MAX, feat_const.STAGE2A_LOGIT_MAX)
        self.assertEqual(gpu_refine.META_PROB_EPS, feat_const.META_PROB_EPS)
        self.assertEqual(gpu_refine.META_NORM_EPS, feat_const.META_NORM_EPS)
        self.assertEqual(gpu_refine.META_VAR_EPS, feat_const.META_VAR_EPS)
        self.assertEqual(
            gpu_refine._LOG_N_ACTIVE_NOTE_KINDS, feat_const._LOG_N_ACTIVE_NOTE_KINDS
        )

        # Verify no duplicated raw numeric eps/clamp/scale literals via AST inspection.
        def _float_literals(mod: object) -> set[float]:
            tree = ast.parse(inspect.getsource(mod))
            return {
                float(node.value)
                for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, float)
            }

        banned_aux_values = {12.0, 6.0, 1e-5, 1e-9, 1e-12, 1e-6}
        for mod in (gpu_refine, stage1_aux):
            found = _float_literals(mod) & banned_aux_values
            self.assertEqual(
                found,
                set(),
                msg=f"{mod.__name__} duplicated raw literal(s) {sorted(found)!r} instead of meta_stacker_features.constants",
            )
        banned_eps_values = {1e-9, 1e-12, 1e-6}
        for mod in (chart_features, step_features, groups):
            found = _float_literals(mod) & banned_eps_values
            self.assertEqual(
                found,
                set(),
                msg=f"{mod.__name__} duplicated raw literal(s) {sorted(found)!r} instead of meta_stacker_features.constants",
            )

    def test_axial2d_phase_pool_avoids_slow_conv1d_and_compiles_bcast(self) -> None:
        """Axial2D must use weighted-sum pooling (no conv1D_NCHW_wgrad_general) and compile step-4 broadcast."""
        from stepcovnet.stage1.models.families import (
            axial2d,
            common,
            conformer_families,
            selective_ssm,
        )
        from stepcovnet.stage1.trainers import model_builder

        fwd_src = inspect.getsource(axial2d.Axial2DBlock.forward)
        pool_src = inspect.getsource(axial2d.Axial2DBlock._pool_subbeat_to_beat)
        helper_src = inspect.getsource(common.pool_subbeat_conv1d)
        self.assertNotIn("self.phase_pool_dw(", fwd_src)
        self.assertNotIn("self.phase_pool_dw(", pool_src)
        self.assertIn("pool_subbeat_conv1d", pool_src)
        self.assertIn("conv.weight", helper_src)
        import ast

        helper_tree = ast.parse(helper_src)
        direct_conv_calls = [
            node
            for node in ast.walk(helper_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "conv"
        ]
        self.assertEqual(direct_conv_calls, [])
        for cls in (
            axial2d.Stage1Axial2DNet,
            conformer_families.BaseConformerFamily,
            selective_ssm.Stage1SelectiveSSM,
        ):
            src = inspect.getsource(cls)
            self.assertNotIn("self.pool24(", src)
            self.assertIn("pool_subbeat_conv1d", src)

        compile_src = inspect.getsource(model_builder.compile_placement_blocks)
        self.assertIn("_compiled_subbeat_axial_and_pool", compile_src)
        self.assertIn("_compiled_subbeat_bcast", compile_src)

        # Sweep all registered Stage-1 families (including Axial2D at 48f) so no
        # depthwise Conv1d(kernel_size >= 16, groups=C) is invoked directly in
        # forward() (triggers slow conv1D_NCHW_wgrad_general backward fallback).
        import torch

        from stepcovnet.stage1 import config as s1_config

        for arch_name in (
            "stage1_axial_2d",
            "unet_deltanet",
            "conformer",
            "deltanet_conformer",
            "bigla_conformer",
            "stage1_selective_ssm",
        ):
            cfg = s1_config.ItgptExperimentConfig(
                dataset=s1_config.ItgptDatasetConfig(
                    training_index_path="dummy.json",
                    audio_feature_type="mert",
                    n_frames_per_beat=48,
                ),
                model=s1_config.ItgptModelConfig(
                    model_arch=arch_name,
                    d_model=16,
                    n_heads=2,
                    n_enc_layers=1,
                    cnn_hidden=4,
                    dropout_rate=0.0,
                    drop_path_rate=0.0,
                    gla_chunk_size=2,
                ),
                run=s1_config.ItgptRunConfig(epoch=1),
            )
            mdl = model_builder.build_model(cfg, feature_dim=16)
            conv_calls: list[str] = []
            handles = []
            for name, mod in mdl.named_modules():
                if (
                    isinstance(mod, torch.nn.Conv1d)
                    and mod.groups == mod.in_channels
                    and int(mod.kernel_size[0]) >= 16
                ):
                    handles.append(
                        mod.register_forward_hook(
                            lambda _m, _inp, _out, n=name, calls=conv_calls: (
                                calls.append(n)
                            )
                        )
                    )
            try:
                with torch.no_grad():
                    mdl.forward_with_aux(
                        {
                            "audio": torch.randn(1, 4, 48, 16),
                            "bpm": torch.tensor([140.0]),
                            "difficulty": torch.tensor([0.5]),
                            "beat_mask": torch.ones(1, 4, dtype=torch.bool),
                        }
                    )
            finally:
                for h in handles:
                    h.remove()
            self.assertEqual(
                conv_calls,
                [],
                msg=f"{arch_name} invoked large depthwise Conv1d(k>=16, groups=C): {conv_calls}",
            )

    def test_motif_v3_avoids_mxu_padded_1xd_matmul_and_uses_dtype_bmm_scatter(
        self,
    ) -> None:
        """MotifV3CandidateHead must avoid 1xD@DxK matmul and run single bf16 bmm on TPU."""
        from unittest import mock

        import torch

        from stepcovnet.stage2.models import motif_v3_head

        head = motif_v3_head.MotifV3CandidateHead(
            hidden_dim=16,
            cand_dim=10,
            v3_dim=16,
            n_heads=2,
            dropout=0.0,
            use_attention=True,
            use_pointer_copy=True,
        ).to(dtype=torch.bfloat16)
        head.eval()
        h = torch.randn(4, 16, 16, dtype=torch.bfloat16)
        cf = torch.randn(4, 16, 6, 10, dtype=torch.bfloat16)
        ct = torch.randint(0, 256, (4, 16, 6, 4))
        cv = torch.ones(4, 16, 6, dtype=torch.bool)

        matmul_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        bmm_dtypes: list[torch.dtype] = []
        orig_matmul = torch.matmul
        orig_bmm = torch.bmm

        def _spy_matmul(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
            matmul_calls.append((tuple(a.shape), tuple(b.shape)))
            return orig_matmul(a, b, *args, **kwargs)

        def _spy_bmm(a: torch.Tensor, b: torch.Tensor, *args, **kwargs):
            bmm_dtypes.append(a.dtype)
            return orig_bmm(a, b, *args, **kwargs)

        with (
            mock.patch.object(
                motif_v3_head.runtime, "is_tpu_device", return_value=True, autospec=True
            ),
            mock.patch.object(torch, "matmul", side_effect=_spy_matmul, autospec=True),
            mock.patch.object(torch, "bmm", side_effect=_spy_bmm, autospec=True),
        ):
            _, ptr_logits = head(h, cf, ct, cv)
        self.assertEqual(ptr_logits.dtype, torch.float32)
        self.assertEqual(matmul_calls, [])
        self.assertEqual(bmm_dtypes, [torch.bfloat16])
        mv3_fwd = inspect.getsource(motif_v3_head.MotifV3CandidateHead.forward)
        self.assertNotIn("tpu_chunk = 8192", mv3_fwd)
        self.assertIn("tpu_chunk = 1024", mv3_fwd)

    def test_k4_fwht_gla_kogge_stone_and_unet_fused_ops_invariants(self) -> None:
        """Guard against regressing FWHT K4Linear, Kogge-Stone GLA, and UNet matmul helpers."""
        from stepcovnet.nn import gla as nn_gla
        from stepcovnet.stage1.models.families import unet_bigru
        from stepcovnet.stage2.models.families.gla import layers as gla_layers

        k4_src = inspect.getsource(gla_layers.K4EquivariantLinear.forward)
        self.assertIn("_apply_fwht_linear", k4_src)
        self.assertNotIn("torch.matmul(x_flat, w_mat)", k4_src)

        gla_src = inspect.getsource(nn_gla._chunked_gla_scan)
        self.assertNotIn("decay_mat", gla_src)
        self.assertNotIn("permute(0, 1, 3, 2, 4)", gla_src)

        unet_enc = inspect.getsource(
            unet_bigru.BaseSubBeatUNetFamily._encode_subbeat_unet_audio_prefix
        )
        unet_dec = inspect.getsource(
            unet_bigru.BaseSubBeatUNetFamily._decode_subbeat_unet
        )
        self.assertIn("pool_subbeat_conv1d", unet_enc)
        self.assertNotIn("self.down24_to_6(", unet_enc)
        self.assertNotIn("self.down6_to_1(", unet_enc)
        self.assertIn("unpool_subbeat_conv_transpose1d", unet_dec)
        self.assertIn("fused_cat_linear", unet_dec)
        self.assertNotIn("self.up1_to_6(", unet_dec)
        self.assertNotIn("self.up6_to_24(", unet_dec)
        self.assertNotIn("self.fuse6(torch.cat", unet_dec)
        self.assertNotIn("self.fuse24(torch.cat", unet_dec)

    def test_stage2a_kind_planner_train_cli_perf_invariants(self) -> None:
        """Guard Stage-2A micro-batching, fp16 H2D, IID song sharding, and eval batching."""
        from stepcovnet.stage2.kind_planner import train_cli as s2a_cli

        loss_src = inspect.getsource(s2a_cli._compute_batch_loss)
        self.assertIn(
            "feat_dtype = amp_dtype if rhythm.is_cuda else rhythm.dtype", loss_src
        )
        self.assertNotIn('batch["muq"].to(device, dtype=rhythm.dtype', loss_src)

        muq_src = inspect.getsource(s2a_cli._read_muq_slice)
        self.assertIn("copy=True", muq_src)

        eval_src = inspect.getsource(s2a_cli.evaluate_pool)
        self.assertIn("eval_batch_size", eval_src)
        self.assertIn("_build_eval_groups", eval_src)
        self.assertIn("_read_muq_slice", eval_src)
        self.assertIn(
            "feat_dtype = amp_dtype if rhythm.is_cuda else rhythm.dtype", eval_src
        )
        self.assertIn(
            "_resolve_eval_chunk_bs", inspect.getsource(s2a_cli._build_eval_groups)
        )

        main_src = inspect.getsource(s2a_cli.main)
        self.assertIn("_resolve_length_aware_micro_bs", main_src)
        self.assertIn("max_shard_bytes", main_src)
        self.assertIn("compile_threads", main_src)

    def test_stage1_l4_roofline_custom_op_zero_sync_and_val_cache_isolation(
        self,
    ) -> None:
        """Guard whole-block fla custom_op compile, zero-sync step/EMA, and val SSD isolation."""
        from stepcovnet.nn import deltanet
        from stepcovnet.runtime import ema
        from stepcovnet.slot48 import dataset_charts
        from stepcovnet.stage1.datasets import ssl_loading
        from stepcovnet.stage1.trainers import model_builder, step_exec

        # 1. BiDelta whole-block compile via fla custom_op (1 graph vs 6 subgraphs).
        self.assertIn(
            "can_compile_bidelta_block_with_fla",
            inspect.getsource(model_builder.compile_placement_blocks),
        )
        self.assertIn(
            "stepcovnet::fla_gated_delta_rule_fwd",
            inspect.getsource(deltanet._get_fla_custom_op),
        )

        # 2. Zero-sync CUDA non-finite skipping via fused Adam found_inf + list-scalar lerp.
        step_src = inspect.getsource(step_exec.run_train_epoch)
        self.assertIn("supports_zero_sync_cuda_nonfinite_step", step_src)
        self.assertIn("opt_any.found_inf", step_src)
        self.assertIn("step_finite=step_finite", step_src)

        ema_src = inspect.getsource(ema.ModelEMA.update)
        self.assertIn(
            "foreach_lerp(shadows, srcs, [eff_alpha] * len(shadows))", ema_src
        )

        # 3. Val SSD beat cache isolation so large train corpora cannot starve val hits.
        self.assertIn(
            "resolve_split_beat_cache_dir",
            inspect.getsource(dataset_charts.load_split_charts),
        )
        self.assertIn(
            "resolve_split_beat_cache_dir",
            inspect.getsource(ssl_loading.load_split_charts),
        )
        colab_sh = (_REPO_ROOT / "scripts" / "colab_run_remote.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("STEPCOVNET_BEAT_MERT_CACHE_MAX_GIB", colab_sh)
        self.assertIn("STEPCOVNET_VAL_BEAT_MERT_CACHE_MAX_GIB", colab_sh)

        # 4. Eval prefetch warms full lazy block (no hardcoded +4 truncation) & sorts blocks.
        from stepcovnet.stage1.evaluation import shared_prefix as s1_shared_prefix
        from stepcovnet.stage1.evaluation import slot48 as s1_slot48

        prefetch_src = inspect.getsource(s1_shared_prefix.select_eval_prefetch_charts)
        self.assertNotIn("len(curr_keys) + 4", prefetch_src)
        predict_src = inspect.getsource(predict.predict_charts_slots_and_holds)
        self.assertIn("song_lists = sorted(", predict_src)
        self.assertIn(
            "_AUROC_SORT_LARGE_MIN_MINORITY",
            inspect.getsource(s1_slot48._binary_auroc),
        )
