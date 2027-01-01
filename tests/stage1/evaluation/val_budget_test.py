from __future__ import annotations

import contextlib
import pathlib
import types
from typing import Any
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import config, constants
from stepcovnet.stage1.evaluation import predict, shared_prefix
from stepcovnet.stage1.trainers import cuda_prefetch, loop


def _make_chart(song_key: str, n_beats: int, *, lazy: bool = False, diff: str = "e"):
    arr = np.zeros((n_beats, 4, 2), dtype=np.float16)
    kwargs: dict[str, Any] = {}
    if lazy:
        kwargs["_beat_audio_loader"] = lambda _a=arr: _a
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty=diff,
        meter=5,
        beat_audio=np.empty((0, 4, 2), dtype=np.float16) if lazy else arr,
        stream=np.full((n_beats, 2), 120.0, dtype=np.float32),
        slots=np.zeros((n_beats, 48), dtype=np.float32),
        memlen=0,
        **kwargs,
    )


def _run_mocked_loop(
    tmp_path: pathlib.Path,
    *,
    vram_gib: float,
    model_arch: str = "itgpt",
    secondary_suffix: str = "",
    eval_every: int = 1,
    epoch: int = 2,
    start_epoch: int = 0,
    events: list[str] | None = None,
) -> list[int]:
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path=str(tmp_path / "idx.json"),
            data_root=str(tmp_path),
            batch_size=2,
            max_beats=64,
            audio_feature_type="mert",
            n_frames_per_beat=48,
            mert_cache_suffix=".omar_rq.npy",
            secondary_mert_cache_suffix=secondary_suffix,
            lazy_mert_cache_size=16,
        ),
        model=config.ItgptModelConfig(
            model_arch=model_arch,
            d_model=16,
            n_heads=2,
            n_enc_layers=1,
            gla_chunk_size=4,
        ),
        run=config.ItgptRunConfig(
            epoch=epoch,
            steps_per_epoch=1,
            validation_steps=1,
            eval_slot_f1_every=eval_every,
            backup_every_epochs=1 if start_epoch > 0 else 0,
            resume=start_epoch > 0,
            use_ema=False,
            model_output_dir=str(tmp_path / "out"),
            model_name="m",
        ),
    )
    ch = ddcl_datasets.DdclChart(
        song_key="p/s",
        difficulty="easy",
        meter=5,
        beat_audio=np.zeros((8, 48, 8), dtype=np.float16),
        stream=np.full((8, 2), 120.0, dtype=np.float32),
        slots=np.zeros((8, 48), dtype=np.float32),
        memlen=0,
    )
    if secondary_suffix:
        ch._secondary_feature_dim = 4  # type: ignore[attr-defined]
        ch._primary_n_mert_layers = 1  # type: ignore[attr-defined]
        ch._ssl_feature_dim = 8  # type: ignore[attr-defined]
    seen_bs: list[int] = []

    class _M(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def forward_logits(self, inp: dict[str, torch.Tensor]) -> torch.Tensor:
            return torch.zeros((inp["audio"].shape[0], inp["audio"].shape[1], 48))

        def forward_with_aux(self, inp: dict[str, torch.Tensor]):
            return self.forward_logits(inp), None

    fake_batch = (
        {"audio": torch.zeros((1, 8, 48, 8), dtype=torch.float16)},
        torch.zeros((1, 8, 48), dtype=torch.float32),
        torch.ones((1, 8), dtype=torch.float32),
    )
    ev = events if events is not None else []
    patches = [
        mock.patch.object(
            loop.pc, "load_train_val_splits", return_value=([ch], [ch]), autospec=True
        ),
        mock.patch.object(
            loop.pc, "open_summary_writer", return_value=None, autospec=True
        ),
        mock.patch.object(
            loop.datasets, "build_dataloader", return_value=[fake_batch], autospec=True
        ),
        mock.patch(
            "stepcovnet.stage1.trainers.build_model",
            return_value=_M(),
            autospec=True,
        ),
        mock.patch(
            "stepcovnet.stage1.trainers.build_optimizer",
            side_effect=lambda m, r: torch.optim.SGD(m.parameters(), lr=1e-3),
            autospec=True,
        ),
        mock.patch.object(
            loop.step_exec,
            "run_train_epoch",
            return_value=(0.1, 1, 0.0, 0.1, None, None),
            autospec=True,
        ),
        mock.patch.object(
            loop.eval_hooks, "run_val_loss_pass", return_value=0.1, autospec=True
        ),
        mock.patch.object(
            loop.eval_hooks,
            "save_epoch_loss_checkpoints",
            return_value=0.1,
            autospec=True,
        ),
        mock.patch.object(
            loop.eval_hooks,
            "evaluate_and_save_slot_f1",
            side_effect=lambda **kw: (
                seen_bs.append(int(kw["val_eval_batch_size"])) or ("", 0.5, 1, 0, False)
            ),
            autospec=True,
        ),
        mock.patch.object(loop.eval_hooks, "evaluate_final_checkpoints", autospec=True),
        mock.patch.object(
            loop.eval_hooks,
            "log_epoch_diagnostics",
            side_effect=lambda **kw: ev.append(f"diag:{kw['epoch_num']}"),
            autospec=True,
        ),
        mock.patch.object(loop.checkpoints, "save_checkpoint", autospec=True),
        mock.patch.object(
            loop.runtime,
            "resolve_device",
            return_value=torch.device("cuda"),
            autospec=True,
        ),
        mock.patch.object(
            loop.runtime,
            "configure_cuda_performance",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(
            loop.runtime, "resolve_amp_dtype", return_value=None, autospec=True
        ),
        mock.patch.object(
            cuda_prefetch,
            "should_use_cuda_async_prefetch",
            return_value=False,
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(
                total_memory=int(vram_gib * 1024**3), major=8, minor=9
            ),
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(int(vram_gib * 0.8 * 1024**3), int(vram_gib * 1024**3)),
            autospec=True,
        ),
        mock.patch.object(torch.cuda, "memory_reserved", return_value=0, autospec=True),
        mock.patch.object(
            torch.cuda,
            "empty_cache",
            side_effect=lambda: ev.append("empty"),
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda,
            "reset_peak_memory_stats",
            side_effect=lambda dev: ev.append(f"reset:{dev}"),
            autospec=True,
        ),
        mock.patch.object(
            torch.nn.Module,
            "to",
            side_effect=lambda self_m, *a, **kw: self_m,
            autospec=True,
        ),
        mock.patch.object(loop.runtime, "prepare_model_for_tpu", autospec=True),
        mock.patch.object(
            loop.model_builder,
            "resolve_train_num_workers",
            return_value=0,
            autospec=True,
        ),
        mock.patch.object(
            loop.model_builder,
            "resolve_train_pin_memory",
            return_value=False,
            autospec=True,
        ),
    ]
    if start_epoch > 0:
        backup_dir = tmp_path / "out" / loop.common.BACKUP_DIRNAME
        backup_dir.mkdir(parents=True, exist_ok=True)
        (backup_dir / loop.common.BACKUP_FILENAME).write_bytes(b"fake")
        tiny_m = _M()
        tiny_opt = torch.optim.SGD(tiny_m.parameters(), lr=1e-3)
        patches.append(
            mock.patch.object(
                loop.pc,
                "load_state_payload",
                return_value={
                    "state_dict": tiny_m.state_dict(),
                    "optimizer_state_dict": tiny_opt.state_dict(),
                    "completed_epoch": start_epoch,
                    "global_step": 1,
                },
                autospec=True,
            )
        )
    with contextlib.ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        loop.train_placement(exp)
    return seen_bs


def test_four_tier_cuda_val_budgets_and_loop_reset_order(
    tmp_path: pathlib.Path,
) -> None:
    assert predict._resolve_cuda_val_budgets(torch.device("cpu")) == (1024, 2560)
    for vram, expected in (
        (8.0, (1024, 2560)),
        (14.56, (1536, 3072)),
        (22.03, (2048, 4096)),
        (40.0, (4096, 8192)),
    ):
        assert (
            predict._resolve_cuda_val_budgets(
                torch.device("cuda", 0), cuda_total_vram_gib=vram
            )
            == expected
        )
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            side_effect=RuntimeError("no gpu"),
            autospec=True,
        ),
    ):
        assert predict._resolve_cuda_val_budgets(torch.device("cuda", 0)) == (
            1024,
            2560,
        )

    # Fresh Ep 1: empty_cache -> diag:1 -> reset:cuda; Ep 2: empty_cache -> diag:2 (no second reset).
    ev_fresh: list[str] = []
    assert _run_mocked_loop(tmp_path / "f1", vram_gib=40.0, events=ev_fresh) == [8, 8]
    assert ev_fresh == ["empty", "diag:1", "reset:cuda", "empty", "diag:2"]

    # Resumed start_epoch=1: ep 2 runs empty_cache -> diag:2 -> reset:cuda.
    ev_res: list[str] = []
    assert (
        _run_mocked_loop(
            tmp_path / "f2",
            vram_gib=22.03,
            eval_every=0,
            epoch=3,
            start_epoch=1,
            events=ev_res,
        )
        == []
    )
    assert ev_res == ["empty", "diag:2", "reset:cuda", "diag:3"]

    # L4 22 GiB tiers: wide_ssl=5, axial2d=5 (5 standard diffs), plain itgpt=6; T4=4; RTX=2.
    assert _run_mocked_loop(
        tmp_path / "l4_w", vram_gib=22.03, secondary_suffix=".muq.npy"
    ) == [5, 5]
    assert _run_mocked_loop(
        tmp_path / "l4_ax",
        vram_gib=22.03,
        model_arch=constants.MODEL_ARCH_STAGE1_AXIAL_2D,
    ) == [5, 5]
    assert _run_mocked_loop(tmp_path / "l4_p", vram_gib=22.03) == [6, 6]
    assert _run_mocked_loop(tmp_path / "t4_p", vram_gib=14.56) == [4, 4]
    assert _run_mocked_loop(tmp_path / "rtx", vram_gib=8.0) == [2, 2]


@pytest.mark.parametrize(
    ("vram_gib", "padded_len", "exp_chunk_bs", "exp_suffix_bs"),
    [
        (8.0, 512, 2, 5),
        (8.0, 1024, 1, 2),
        (14.56, 512, 3, 6),
        (14.56, 1024, 1, 3),
        (22.03, 448, 4, 8),
        (22.03, 512, 4, 8),
        (22.03, 1024, 2, 4),
        (40.0, 512, 8, 8),
        (40.0, 1024, 4, 8),
    ],
)
def test_predict_applies_four_tier_chunk_and_suffix_bs(
    vram_gib: float, padded_len: int, exp_chunk_bs: int, exp_suffix_bs: int
) -> None:
    class _PrefixStub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.zeros(1))

        def encode_audio_prefix(self, inp: dict[str, torch.Tensor]):
            return inp

        def forward_from_audio_prefix(self, prefix, **kw):
            return prefix, None

    mdl = _PrefixStub()
    unshared = [_make_chart(f"u/{i}", padded_len) for i in range(8)]
    shared_audio = np.zeros((padded_len, 4, 2), dtype=np.float16)
    shared = [
        ddcl_datasets.DdclChart(
            song_key="s/same",
            difficulty=f"d{i}",
            meter=4 + i,
            beat_audio=shared_audio,
            stream=np.full((padded_len, 2), 120.0, dtype=np.float32),
            slots=np.zeros((padded_len, 48), dtype=np.float32),
            memlen=0,
        )
        for i in range(8)
    ]
    seen_chunks: list[int] = []
    seen_suffix: list[int] = []

    def _fake_score_chunk(_m, chunk_charts, **kw):
        seen_chunks.append(len(chunk_charts))
        n = len(chunk_charts)
        t = kw["padded_len"]
        return (
            torch.ones((n, t)),
            np.zeros((n, t, 48), dtype=np.float32),
            None,
            None,
            None,
            None,
            None,
            None,
        )

    def _fake_score_prefix(_m, sub_charts, **kw):
        seen_suffix.append(int(kw["suffix_chunk_bs"]))
        n = len(sub_charts)
        t = kw["padded_len"]
        yield (
            0,
            n,
            torch.ones((n, t)),
            np.zeros((n, t, 48), dtype=np.float32),
            None,
            None,
            None,
            None,
            None,
            None,
        )

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(
                total_memory=int(vram_gib * 1024**3), major=8, minor=9
            ),
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(int(vram_gib * 0.8 * 1024**3), int(vram_gib * 1024**3)),
            autospec=True,
        ),
        mock.patch.object(
            predict.runtime,
            "resolve_device",
            return_value=torch.device("cuda", 0),
            autospec=True,
        ),
        mock.patch.object(
            predict.runtime, "get_system_ram_gib", return_value=48.0, autospec=True
        ),
        mock.patch.object(
            shared_prefix,
            "score_bucket_chunk",
            side_effect=_fake_score_chunk,
            autospec=True,
        ),
        mock.patch.object(
            shared_prefix,
            "score_shared_prefix_charts",
            side_effect=_fake_score_prefix,
            autospec=True,
        ),
    ):
        predict.predict_charts_slots_and_holds(
            mdl, unshared, max_beats=1024, device=torch.device("cuda", 0), batch_size=8
        )
        predict.predict_charts_slots_and_holds(
            mdl, shared, max_beats=1024, device=torch.device("cuda", 0), batch_size=8
        )
    assert max(seen_chunks) == exp_chunk_bs
    assert seen_suffix == [exp_suffix_bs]


@pytest.mark.parametrize(
    ("host_ram_gib", "vram_gib", "batch_size", "expected_first_block"),
    [
        (None, 14.56, 4, 2),
        (15.0, 22.03, 4, 2),
        (48.0, 14.56, 4, 4),
        (48.0, 14.56, 2, 2),
        (48.0, 22.03, 4, 8),
        (48.0, 22.03, 10, 10),
    ],
)
def test_predict_cuda_lazy_block_songs_respects_host_ram(
    host_ram_gib: float | None,
    vram_gib: float,
    batch_size: int,
    expected_first_block: int,
) -> None:
    mdl = nn.Linear(2, 48)
    charts = [_make_chart(f"s/{i}", 8, lazy=True) for i in range(12)]
    block_sizes: list[int] = []

    def _fake_chunk(_m, chunk_charts, **kw):
        block_sizes.append(len(chunk_charts))
        n = len(chunk_charts)
        t = kw["padded_len"]
        return (
            torch.ones((n, t)),
            np.zeros((n, t, 48), dtype=np.float32),
            None,
            None,
            None,
            None,
            None,
            None,
        )

    seen_block_lens: list[int] = []
    orig_cache_cls = shared_prefix.SongEvalTensorCache

    class _SpySongCache(orig_cache_cls):
        def __init__(self, block_charts, **kw):
            seen_block_lens.append(len(block_charts))
            super().__init__(block_charts, **kw)

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True, autospec=True),
        mock.patch.object(
            torch.cuda,
            "get_device_properties",
            return_value=types.SimpleNamespace(
                total_memory=int(vram_gib * 1024**3), major=8, minor=9
            ),
            autospec=True,
        ),
        mock.patch.object(
            torch.cuda,
            "mem_get_info",
            return_value=(int(vram_gib * 0.8 * 1024**3), int(vram_gib * 1024**3)),
            autospec=True,
        ),
        mock.patch.object(
            predict.runtime,
            "resolve_device",
            return_value=torch.device("cuda", 0),
            autospec=True,
        ),
        mock.patch.object(
            predict.runtime,
            "get_system_ram_gib",
            return_value=host_ram_gib,
            autospec=True,
        ),
        mock.patch.object(shared_prefix, "SongEvalTensorCache", _SpySongCache),
        mock.patch.object(
            shared_prefix, "score_bucket_chunk", side_effect=_fake_chunk, autospec=True
        ),
    ):
        predict.predict_charts_slots_and_holds(
            mdl,
            charts,
            max_beats=64,
            device=torch.device("cuda", 0),
            batch_size=batch_size,
        )
    assert seen_block_lens[0] == expected_first_block
    assert sum(seen_block_lens) == len(charts)
    assert sum(block_sizes) == len(charts)


def test_loop_vram_tier_20g_vs_22g_and_compiled_eval_scope_wiring(
    tmp_path: pathlib.Path,
) -> None:
    """16.5-22 GiB keeps val_eval_batch_size=4, >=22 GiB uses 5, and only BiGLA forces eager eval."""
    assert _run_mocked_loop(
        tmp_path / "g20",
        vram_gib=20.0,
        model_arch=constants.MODEL_ARCH_STAGE1_AXIAL_2D,
        epoch=1,
    ) == [4]
    assert _run_mocked_loop(
        tmp_path / "g22",
        vram_gib=22.5,
        model_arch=constants.MODEL_ARCH_STAGE1_AXIAL_2D,
        epoch=1,
    ) == [5]

    for arch, expected_eager in (
        (constants.MODEL_ARCH_STAGE1_AXIAL_2D, False),
        (constants.MODEL_ARCH_BIGLA_CONFORMER, True),
    ):
        seen_eager_flags: list[bool] = []
        seen_amp_dtypes: list[object] = []

        def _spy_eager(
            *,
            enabled: bool = True,
            _out: list[bool] = seen_eager_flags,
        ) -> contextlib.AbstractContextManager[None]:
            _out.append(bool(enabled))
            return contextlib.nullcontext()

        def _spy_compile(
            model: nn.Module,
            *,
            amp_dtype: object = None,
            _out: list[object] = seen_amp_dtypes,
        ) -> None:
            del model
            _out.append(amp_dtype)

        with (
            mock.patch.object(
                loop.runtime,
                "eager_compile_scope",
                side_effect=_spy_eager,
                autospec=True,
            ),
            mock.patch(
                "stepcovnet.stage1.trainers.compile_placement_blocks",
                side_effect=_spy_compile,
                autospec=True,
            ),
            mock.patch.object(
                config.ItgptRunConfig,
                "jit_compile",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
        ):
            _run_mocked_loop(
                tmp_path / f"comp_{arch}",
                vram_gib=22.5,
                model_arch=arch,
                epoch=1,
            )
        assert seen_amp_dtypes == [None]
        assert seen_eager_flags and all(
            flag is expected_eager for flag in seen_eager_flags
        )
