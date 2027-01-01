"""Shared synthetic audio and mock generator helpers for desktop jobs tests."""

from __future__ import annotations

import pathlib
import threading
import types
import wave
from typing import TYPE_CHECKING
from unittest import mock

if TYPE_CHECKING:
    from stepcovnet.desktop import jobs_queue


def wait_until_queue_stopped(
    qm: jobs_queue.QueueManager, *, require_idle: bool = False, max_steps: int = 100
) -> None:
    """Poll ``qm.is_running()`` briefly until the queue worker exits."""
    deadline = threading.Event()
    for _ in range(max_steps):
        if not qm.is_running() and (
            not require_idle or qm.snapshot()["status"] == "idle"
        ):
            return
        deadline.wait(0.05)


def write_wav(path: pathlib.Path) -> None:
    """Write a short mono 8 kHz silent WAV fixture at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 1600)


class FakeOutputData:
    """Minimal OutputData stub used across desktop job tests."""

    def __init__(self, title: str, bpm: int = 128) -> None:
        self.title = title
        self.bpm = bpm
        self.offset = -0.1
        self.beat_grid = types.SimpleNamespace(bpm=float(bpm))

    def generate_sm_output(self, *, music_filename: str = "") -> str:
        """Render a minimal single-chart ``.sm`` document."""
        return (
            f"#TITLE:{self.title};\n#MUSIC:{music_filename};\n"
            "#OFFSET:-0.100000;\n#BPMS:0.000=128.000;\n"
            "#NOTES:\n dance-single:\n StepCOVNet:\n Hard:\n 8:\n 0,0,0,0,0:\n"
            "1000\n0100\n0010\n0001\n;\n"
        )

    def generate_txt_output(self) -> str:
        """Render a minimal text summary."""
        return f"TITLE {self.title}\nBPM {self.bpm}\nNOTES\n"


def make_fake_generator(
    output_dir_holder: list[pathlib.Path] | None = None,
) -> mock.Mock:
    """Build a specced fake generator module writing minimal StepMania folders."""
    gen = mock.Mock(
        spec=[
            "load_arrow_model_auto",
            "generate_output_data",
            "export_stepmania_song_folder",
        ]
    )
    gen.load_arrow_model_auto.return_value = "arrow_model"
    gen.generate_output_data.side_effect = lambda **kw: FakeOutputData(kw["song_title"])

    def _export(
        output_data: FakeOutputData, *, audio_path: str, output_dir: pathlib.Path
    ) -> types.SimpleNamespace:
        song_dir = pathlib.Path(output_dir) / output_data.title
        song_dir.mkdir(parents=True, exist_ok=True)
        sm_p = song_dir / f"{output_data.title}.sm"
        sm_p.write_text(
            output_data.generate_sm_output(
                music_filename=pathlib.Path(audio_path).name
            ),
            encoding="utf-8",
        )
        dst_audio = song_dir / pathlib.Path(audio_path).name
        dst_audio.write_bytes(pathlib.Path(audio_path).read_bytes())
        if output_dir_holder is not None:
            output_dir_holder.append(song_dir)
        return types.SimpleNamespace(
            song_dir=song_dir,
            sm_path=sm_p,
            audio_path=dst_audio,
            jacket_path=None,
            banner_path=None,
            background_path=None,
        )

    gen.export_stepmania_song_folder.side_effect = _export
    return gen


def make_fake_deps() -> tuple[mock.Mock, mock.Mock, mock.Mock]:
    """Return specced ``(pretrained_stub, bt_stub, gen_stub)`` mocks."""
    pretrained_stub = mock.Mock(
        spec=["resolve_onset_model_path", "resolve_arrow_model_path"]
    )
    pretrained_stub.resolve_onset_model_path.return_value = "o.pt"
    pretrained_stub.resolve_arrow_model_path.return_value = "a.pt"
    bt_stub = mock.Mock(spec=["load_onset_model_auto"])
    bt_stub.load_onset_model_auto.return_value = "onset_model"
    gen_stub = make_fake_generator()
    return pretrained_stub, bt_stub, gen_stub
