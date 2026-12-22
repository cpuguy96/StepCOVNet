"""Train & evaluate Stage-2A Bidirectional Full-Song Note-Kind Planner (Option 1 + Option 2)."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import dataclasses
import json
import math
import pathlib
import random
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn

from stepcovnet.stage2 import config as s2_cfg
from stepcovnet.stage2 import kind_planner as kp
from stepcovnet.stage2 import kind_planner_features as kpf
from stepcovnet.stage2.datasets import loader as s2_loader

DEFAULT_BASE_CONFIG = "configs/stage2/k4_deltanet_muq_512d12l_hdur_phase3_aleatoric_kd_jumpdrop_multigenre_l4.json"


def _collate_charts(
    pool: kpf.Stage2AChartPool,
    indices: list[int],
    *,
    use_stems48: bool,
    max_len: int = 2048,
    training: bool = False,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    lengths = [min(pool.charts[i].length, max_len) for i in indices]
    bsz = len(indices)
    # Snap to fixed buckets so torch.compile avoids shape-guard recompilations
    raw_max = max(lengths)
    t_pad = max_len
    for bucket in (128, 256, 384, 512, 768, 1024, 1536, 2048):
        if raw_max <= bucket:
            t_pad = bucket
            break

    rhythm = np.zeros((bsz, t_pad, kpf.RHYTHM_FEATURE_DIM), dtype=np.float32)
    muq = np.zeros((bsz, t_pad, kpf.MUQ_POOLED_DIM), dtype=np.float16)
    stems = (
        np.zeros((bsz, t_pad, kpf.STEMS_POOLED_DIM), dtype=np.float16)
        if use_stems48
        else None
    )
    kind = np.full((bsz, t_pad), -100, dtype=np.int64)
    hact = np.zeros((bsz, t_pad), dtype=np.float32)
    is_jmp = np.zeros((bsz, t_pad), dtype=np.float32)
    valid = np.zeros((bsz, t_pad), dtype=np.bool_)

    for row_i, idx in enumerate(indices):
        meta = pool.charts[idx]
        n = meta.length
        if n > max_len:
            start_rel = (
                int(rng.integers(0, n - max_len + 1))
                if (training and rng is not None)
                else 0
            )
            ln = max_len
        else:
            start_rel = 0
            ln = n
        s = meta.offset + start_rel
        e = s + ln
        rhythm[row_i, :ln] = pool.rhythm[s:e]
        m_rows = pool.muq_row_idx[s:e]
        muq[row_i, :ln] = pool.muq_unique[m_rows]
        if stems is not None:
            stems[row_i, :ln] = pool.stems[s:e]
        kind[row_i, :ln] = pool.kind[s:e]
        hact[row_i, :ln] = pool.hold_active[s:e]
        is_jmp[row_i, :ln] = pool.is_jump[s:e]
        valid[row_i, :ln] = True

    out = {
        "rhythm": torch.from_numpy(rhythm),
        "muq": torch.from_numpy(muq),
        "kind": torch.from_numpy(kind),
        "hold_active": torch.from_numpy(hact),
        "is_jump": torch.from_numpy(is_jmp),
        "valid_mask": torch.from_numpy(valid),
    }
    if stems is not None:
        out["stems"] = torch.from_numpy(stems)
    return out


@torch.no_grad()
def evaluate_pool(
    model: nn.Module,
    pool: kpf.Stage2AChartPool,
    *,
    device: torch.device,
    use_stems48: bool,
    amp_dtype: torch.dtype,
    w_hold_active: float = 0.5,
    hold_start_bias: float = 0.0,
    jump_bias: float = 0.0,
) -> dict[str, dict[str, float]]:
    """Evaluate full-song raw argmax and Viterbi-legal decoded predictions by suite."""
    model.eval()
    by_suite: dict[str, dict[str, list[np.ndarray]]] = {}
    nll_sum = {"all": 0.0, "allpad": 0.0, "id_mg": 0.0}
    n_tok = {"all": 0, "allpad": 0, "id_mg": 0}

    for meta in pool.charts:
        n = meta.length
        off = meta.offset
        rhythm = torch.from_numpy(np.array(pool.rhythm[off : off + n], copy=True))[
            None
        ].to(device)
        m_rows = pool.muq_row_idx[off : off + n]
        muq = torch.from_numpy(np.array(pool.muq_unique[m_rows], copy=True))[None].to(
            device
        )
        stems = (
            torch.from_numpy(np.array(pool.stems[off : off + n], copy=True))[None].to(
                device
            )
            if use_stems48
            else None
        )
        valid = torch.ones((1, n), dtype=torch.bool, device=device)

        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            out = model(
                rhythm,
                muq.to(rhythm.dtype),
                valid_mask=valid,
                stems=stems.to(rhythm.dtype) if stems is not None else None,
            )
        k_logits = out["kind_logits"][0].float().cpu().numpy()
        ha_logits = out["hold_active_logits"][0].float().cpu().numpy()
        gt_k = np.array(pool.kind[off : off + n], dtype=np.int64, copy=True)
        gt_jmp = np.array(pool.is_jump[off : off + n], dtype=bool, copy=True)

        ce = float(
            fn.cross_entropy(
                torch.from_numpy(k_logits),
                torch.from_numpy(gt_k),
                ignore_index=-100,
                reduction="sum",
            ).item()
        )
        n_valid_k = int(np.sum(gt_k >= 0))
        for sk in ("all", meta.suite):
            nll_sum[sk] = nll_sum.get(sk, 0.0) + ce
            n_tok[sk] = n_tok.get(sk, 0) + n_valid_k
            bucket = by_suite.setdefault(
                sk,
                {
                    "raw": [],
                    "vit": [],
                    "gt": [],
                    "gt_jmp": [],
                    "k_logits": [],
                    "ha_logits": [],
                },
            )
            bucket["raw"].append(np.argmax(k_logits, axis=-1))
            bucket["vit"].append(
                kp.viterbi_decode_note_kinds(
                    k_logits,
                    ha_logits,
                    w_hold_active=w_hold_active,
                    hold_start_bias=hold_start_bias,
                    jump_bias=jump_bias,
                )
            )
            bucket["gt"].append(gt_k)
            bucket["gt_jmp"].append(gt_jmp)

    results: dict[str, dict[str, float]] = {}
    for sk, b in by_suite.items():
        m_vit = kp.evaluate_note_kind_predictions(
            b["vit"], b["gt"], gt_is_jump_list=b["gt_jmp"]
        )
        m_raw = kp.evaluate_note_kind_predictions(
            b["raw"], b["gt"], gt_is_jump_list=b["gt_jmp"]
        )
        m_vit["nll"] = nll_sum[sk] / max(n_tok[sk], 1)
        m_vit["raw_kind_acc"] = m_raw["kind_acc"]
        m_vit["raw_hold_f1"] = m_raw["hold_start_f1"]
        m_vit["raw_illegal_he"] = m_raw["illegal_he"]
        results[sk] = m_vit
    return results


def _build_length_sorted_batches(
    pool: kpf.Stage2AChartPool,
    batch_size: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    """Bucket charts by length with jitter so padding overhead stays < 5%."""
    n = len(pool)
    keys = np.array(
        [pool.charts[i].length + float(rng.uniform(-64.0, 64.0)) for i in range(n)],
        dtype=np.float64,
    )
    order = np.argsort(keys).tolist()
    batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
    rng.shuffle(batches)
    return batches


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Stage-2A Bidirectional Note-Kind Planner."
    )
    parser.add_argument(
        "--config",
        default="",
        help="Stage-2 dataset config JSON (sets --base_config) or planner JSON.",
    )
    parser.add_argument("--base_config", default=DEFAULT_BASE_CONFIG)
    parser.add_argument(
        "--pool_dir",
        default=str(pathlib.Path.home() / ".cache/stepcovnet/stage2a_pool"),
    )
    parser.add_argument(
        "--output_dir", "--model_output_dir", dest="output_dir", required=True
    )
    parser.add_argument("--use_stems48", action="store_true")
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--audio_dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--rdrop_weight", type=float, default=0.3)
    parser.add_argument("--hact_weight", type=float, default=0.4)
    parser.add_argument("--jump_weight", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    if args.config:
        cfg_blob = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
        if "dataset" in cfg_blob and "model" in cfg_blob:
            args.base_config = args.config
        else:
            for k, v in cfg_blob.items():
                if hasattr(args, k):
                    setattr(args, k, v)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cc_major = torch.cuda.get_device_capability(0)[0] if device.type == "cuda" else 0
    amp_dtype = (
        torch.bfloat16 if (device.type == "cuda" and cc_major >= 8) else torch.float16
    )

    exp_cfg = s2_cfg.SelectionExperimentConfig.from_dict(
        json.loads(pathlib.Path(args.base_config).read_text(encoding="utf-8"))
    )
    t0 = time.perf_counter()
    train_charts = s2_loader.load_selection_split(exp_cfg.dataset, split="train")
    val_charts = s2_loader.load_selection_split(exp_cfg.dataset, split="val")
    # Also load full AllPAD 40/104 (without Vocaloid exclusions) for exact e2e_eval oracle parity
    full_ap_ds = copy.deepcopy(exp_cfg.dataset)
    full_ap_ds.extra_sources = (
        (
            "data/literature_fraxtil_orig/training_index_standard.json",
            "data/literature_fraxtil_orig",
        ),
    )
    full_ap_ds.exclude_normalized_ids = ()
    val_allpad_104 = s2_loader.load_selection_split(full_ap_ds, split="val")

    train_pool = kpf.build_or_load_chart_pool(
        train_charts, cache_root=args.pool_dir, split_tag="train_mg_clean"
    )
    # Preload compact pool arrays into host RAM when abundant RAM is available (e.g. Colab 53 GiB)
    try:
        mem_avail_gb = 0.0
        with pathlib.Path("/proc/meminfo").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    mem_avail_gb = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
        if mem_avail_gb >= 20.0:
            t_ram = time.perf_counter()
            train_pool.rhythm = np.array(train_pool.rhythm, copy=True)
            train_pool.muq_unique = np.array(train_pool.muq_unique, copy=True)
            train_pool.muq_row_idx = np.array(train_pool.muq_row_idx, copy=True)
            if args.use_stems48:
                train_pool.stems = np.array(train_pool.stems, copy=True)
            print(
                f"[stage2a] preloaded train pool into RAM ({mem_avail_gb:.1f} GiB avail, "
                f"{time.perf_counter() - t_ram:.1f}s)",
                flush=True,
            )
    except OSError:
        pass
    val_pool = kpf.build_or_load_chart_pool(
        val_charts, cache_root=args.pool_dir, split_tag="val_228v"
    )
    val_ap104_pool = kpf.build_or_load_chart_pool(
        val_allpad_104, cache_root=args.pool_dir, split_tag="val_allpad_104"
    )
    print(
        f"[stage2a] pools ready in {time.perf_counter() - t0:.1f}s: "
        f"train={len(train_pool)} val_228v={len(val_pool)} val_allpad104={len(val_ap104_pool)}",
        flush=True,
    )

    model_cfg = kp.KindPlannerConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        audio_dropout=args.audio_dropout,
        use_stems48=bool(args.use_stems48),
        causal=bool(args.causal),
    )
    model = kp.BidirectionalNoteKindPlanner(model_cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    n_params = sum(p.numel() for p in model.parameters())
    gpu_name = (
        torch.cuda.get_device_name(0).replace(" ", "_")
        if device.type == "cuda"
        else "cpu"
    )
    arch_tag = "causal_conformer" if args.causal else "bi_conformer"
    print(
        f"[stage2a] model={arch_tag} stems48={args.use_stems48} params={n_params:,} "
        f"d={args.d_model} L={args.n_layers} device={device} amp={amp_dtype}",
        flush=True,
    )
    train_step_model: Any = (
        torch.compile(model, dynamic=True)
        if (args.compile and device.type == "cuda")
        else model
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
    )
    scaler = torch.amp.GradScaler(
        device.type, enabled=(device.type == "cuda" and amp_dtype == torch.float16)
    )

    out_dir = pathlib.Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(
        json.dumps(
            {"args": vars(args), "model_cfg": dataclasses.asdict(model_cfg)}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )

    rng = np.random.default_rng(args.seed)
    steps_per_ep = math.ceil(len(train_pool) / args.batch_size)
    total_steps = steps_per_ep * args.epochs
    warmup_steps = steps_per_ep * args.warmup_epochs
    global_step = 0
    best_val_nll = float("inf")
    best_val_kind = 0.0
    history: list[dict[str, object]] = []

    print(
        f"[perf-meta] stage=stage2a device={device.type} gpu_name={gpu_name} "
        f"amp={'bf16' if amp_dtype == torch.bfloat16 else 'fp16'} "
        f"compile={str(bool(args.compile)).lower()} batch_size={args.batch_size} "
        f"steps_per_epoch={steps_per_ep} params={n_params}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        batches = _build_length_sorted_batches(train_pool, args.batch_size, rng)
        model.train()
        data_s = 0.0
        loss_sum_t = torch.zeros((), device=device, dtype=torch.float32)
        n_batches = 0

        def _fetch_batch(b_idx: list[int], seed_i: int) -> dict[str, torch.Tensor]:
            out_b = _collate_charts(
                train_pool,
                b_idx,
                use_stems48=bool(args.use_stems48),
                training=True,
                rng=np.random.default_rng(seed_i),
            )
            if device.type == "cuda":
                out_b = {k: v.pin_memory() for k, v in out_b.items()}
            return out_b

        batch_seeds = rng.integers(0, 2**31 - 1, size=len(batches)).tolist()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as prefetch_ex:
            fut_queue = [
                prefetch_ex.submit(_fetch_batch, batches[i], batch_seeds[i])
                for i in range(min(6, len(batches)))
            ]
            next_submit = len(fut_queue)
            for _ in range(len(batches)):
                t_d0 = time.perf_counter()
                batch = fut_queue.pop(0).result()
                if next_submit < len(batches):
                    fut_queue.append(
                        prefetch_ex.submit(
                            _fetch_batch, batches[next_submit], batch_seeds[next_submit]
                        )
                    )
                    next_submit += 1
                data_s += time.perf_counter() - t_d0
                rhythm = batch["rhythm"].to(device, non_blocking=True)
                muq = batch["muq"].to(device, non_blocking=True)
                stems = (
                    batch["stems"].to(device, non_blocking=True)
                    if args.use_stems48
                    else None
                )
                kind = batch["kind"].to(device, non_blocking=True)
                hact = batch["hold_active"].to(device, non_blocking=True)
                is_jmp = batch["is_jump"].to(device, non_blocking=True)
                valid = batch["valid_mask"].to(device, non_blocking=True)

                global_step += 1
                if global_step <= warmup_steps:
                    lr_now = args.lr * (global_step / max(warmup_steps, 1))
                else:
                    prog = (global_step - warmup_steps) / max(
                        total_steps - warmup_steps, 1
                    )
                    lr_now = 5e-6 + 0.5 * (args.lr - 5e-6) * (
                        1.0 + math.cos(math.pi * prog)
                    )
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=device.type == "cuda",
                ):
                    if args.rdrop_weight > 0.0:
                        r2 = torch.cat([rhythm, rhythm], dim=0)
                        m2 = torch.cat([muq, muq], dim=0)
                        s2 = (
                            torch.cat([stems, stems], dim=0)
                            if stems is not None
                            else None
                        )
                        v2 = torch.cat([valid, valid], dim=0)
                        out2 = train_step_model(r2, m2, valid_mask=v2, stems=s2)
                        k1, k2 = out2["kind_logits"].chunk(2, dim=0)
                        h1, h2 = out2["hold_active_logits"].chunk(2, dim=0)
                        j1, j2 = out2["is_jump_logits"].chunk(2, dim=0)
                        ce1 = fn.cross_entropy(
                            k1.reshape(-1, 4), kind.reshape(-1), ignore_index=-100
                        )
                        ce2 = fn.cross_entropy(
                            k2.reshape(-1, 4), kind.reshape(-1), ignore_index=-100
                        )
                        ce = 0.5 * (ce1 + ce2)
                        lp1 = fn.log_softmax(k1.float(), dim=-1)
                        lp2 = fn.log_softmax(k2.float(), dim=-1)
                        kl = 0.5 * (
                            fn.kl_div(lp1, lp2.exp(), reduction="none").sum(dim=-1)
                            + fn.kl_div(lp2, lp1.exp(), reduction="none").sum(dim=-1)
                        )
                        kl_loss = kl[valid].mean()
                        ha_loss = 0.5 * (
                            fn.binary_cross_entropy_with_logits(h1[valid], hact[valid])
                            + fn.binary_cross_entropy_with_logits(
                                h2[valid], hact[valid]
                            )
                        )
                        jmp_loss = 0.5 * (
                            fn.binary_cross_entropy_with_logits(
                                j1[valid], is_jmp[valid]
                            )
                            + fn.binary_cross_entropy_with_logits(
                                j2[valid], is_jmp[valid]
                            )
                        )
                        loss = (
                            ce
                            + args.rdrop_weight * kl_loss
                            + args.hact_weight * ha_loss
                            + args.jump_weight * jmp_loss
                        )
                    else:
                        out = train_step_model(
                            rhythm, muq, valid_mask=valid, stems=stems
                        )
                        ce = fn.cross_entropy(
                            out["kind_logits"].reshape(-1, 4),
                            kind.reshape(-1),
                            ignore_index=-100,
                        )
                        ha_loss = fn.binary_cross_entropy_with_logits(
                            out["hold_active_logits"][valid], hact[valid]
                        )
                        jmp_loss = fn.binary_cross_entropy_with_logits(
                            out["is_jump_logits"][valid], is_jmp[valid]
                        )
                        loss = (
                            ce
                            + args.hact_weight * ha_loss
                            + args.jump_weight * jmp_loss
                        )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                ema_decay = 0.992
                with torch.no_grad():
                    for p_ema, p_cur in zip(
                        ema_model.parameters(), model.parameters(), strict=True
                    ):
                        p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

                loss_sum_t.add_(ce.detach())
                n_batches += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_s = max(0.0, (time.perf_counter() - ep_t0) - data_s)
        loss_sum = float(loss_sum_t.item())

        t_v0 = time.perf_counter()
        val_m = evaluate_pool(
            ema_model,
            val_pool,
            device=device,
            use_stems48=bool(args.use_stems48),
            amp_dtype=amp_dtype,
        )
        val_s = time.perf_counter() - t_v0
        ep_s = time.perf_counter() - ep_t0

        v_all = val_m["all"]
        v_ap = val_m["allpad"]
        v_mg = val_m["id_mg"]
        print(
            f"[ep {ep:03d}/{args.epochs:03d}] tr_ce={loss_sum / max(n_batches, 1):.4f} "
            f"val_nll={v_all['nll']:.4f} kind={v_all['kind_acc']:.4f} "
            f"ap_kind={v_ap['kind_acc']:.4f} ap_hf1={v_ap['hold_start_f1']:.4f} ap_jf1={v_ap['jump_f1']:.4f} "
            f"mg_kind={v_mg['kind_acc']:.4f} mg_hf1={v_mg['hold_start_f1']:.4f} mg_jf1={v_mg['jump_f1']:.4f} "
            f"lr={lr_now:.2e} ({ep_s:.1f}s data={data_s:.1f}s gpu={gpu_s:.1f}s val={val_s:.1f}s)",
            flush=True,
        )
        if ep == 2:
            print(
                f"[perf-steady] ep=2 gpu_s={gpu_s:.2f} steps={n_batches} "
                f"ms_per_step={1000.0 * gpu_s / max(n_batches, 1):.1f} "
                f"samples_per_s={len(train_pool) / max(gpu_s, 1e-6):.1f}",
                flush=True,
            )

        history.append(
            {"epoch": ep, "tr_ce": loss_sum / max(n_batches, 1), "val_228v": val_m}
        )
        if v_all["nll"] < best_val_nll:
            best_val_nll = v_all["nll"]
            torch.save(
                {
                    "model_state_dict": ema_model.state_dict(),
                    "model_cfg": dataclasses.asdict(model_cfg),
                    "epoch": ep,
                },
                out_dir / "best_ema.pt",
            )
        if v_all["kind_acc"] > best_val_kind:
            best_val_kind = v_all["kind_acc"]
            torch.save(
                {
                    "model_state_dict": ema_model.state_dict(),
                    "model_cfg": dataclasses.asdict(model_cfg),
                    "epoch": ep,
                },
                out_dir / "best_kind_ema.pt",
            )

    # Final apples-to-apples evaluation of best_ema.pt on 228v AND exact AllPAD 40/104 + ID MG 29/134
    ckpt = torch.load(out_dir / "best_ema.pt", map_location=device, weights_only=True)
    ema_model.load_state_dict(ckpt["model_state_dict"])
    final_228v = evaluate_pool(
        ema_model,
        val_pool,
        device=device,
        use_stems48=bool(args.use_stems48),
        amp_dtype=amp_dtype,
    )
    final_ap104 = evaluate_pool(
        ema_model,
        val_ap104_pool,
        device=device,
        use_stems48=bool(args.use_stems48),
        amp_dtype=amp_dtype,
    )
    summary = {
        "best_epoch": int(ckpt["epoch"]),
        "best_val_nll": best_val_nll,
        "best_val_kind": best_val_kind,
        "final_228v": final_228v,
        "final_allpad_104": final_ap104["all"],
        "final_id_mg_134": final_228v["id_mg"],
    }
    (out_dir / "val_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[stage2a DONE] best_ep={ckpt['epoch']} | "
        f"AllPAD(40/104): Kind={final_ap104['all']['kind_acc']:.4f} HF1={final_ap104['all']['hold_start_f1']:.4f} "
        f"HEF1={final_ap104['all']['hold_end_f1']:.4f} JF1={final_ap104['all']['jump_f1']:.4f} "
        f"HS%={final_ap104['all']['pred_hs_rate'] * 100:.2f}/{final_ap104['all']['gt_hs_rate'] * 100:.2f} "
        f"JMP%={final_ap104['all']['pred_jmp_rate'] * 100:.2f}/{final_ap104['all']['gt_jmp_rate'] * 100:.2f} "
        f"illHE={int(final_ap104['all']['illegal_he'])} dang={int(final_ap104['all']['dangling_holds'])} | "
        f"ID_MG(29/134): Kind={final_228v['id_mg']['kind_acc']:.4f} HF1={final_228v['id_mg']['hold_start_f1']:.4f} "
        f"HEF1={final_228v['id_mg']['hold_end_f1']:.4f} JF1={final_228v['id_mg']['jump_f1']:.4f} "
        f"HS%={final_228v['id_mg']['pred_hs_rate'] * 100:.2f}/{final_228v['id_mg']['gt_hs_rate'] * 100:.2f} "
        f"JMP%={final_228v['id_mg']['pred_jmp_rate'] * 100:.2f}/{final_228v['id_mg']['gt_jmp_rate'] * 100:.2f} "
        f"illHE={int(final_228v['id_mg']['illegal_he'])} dang={int(final_228v['id_mg']['dangling_holds'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
