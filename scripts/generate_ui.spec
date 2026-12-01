# PyInstaller spec for StepCOVNet Generator UI.
# Run from project root: pyinstaller scripts/generate_ui.spec
# Requires stepcovnet installed (e.g. pip install -e ".[build,ssl]") and PyInstaller.
# Note: PyInstaller exec()s this file without __file__; we use getcwd() which is project root.

import os

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)


def _safe_collect_submodules(pkg: str) -> list[str]:
    try:
        return collect_submodules(pkg)
    except Exception:
        return []


def _safe_collect_data_files(pkg: str) -> list[tuple[str, str]]:
    try:
        return collect_data_files(pkg)
    except Exception:
        return []


def _safe_collect_dynamic_libs(pkg: str) -> list[tuple[str, str]]:
    try:
        return collect_dynamic_libs(pkg)
    except Exception:
        return []


def _safe_copy_metadata(pkg: str) -> list[tuple[str, str]]:
    try:
        return copy_metadata(pkg)
    except Exception:
        return []


project_root = os.path.abspath(os.getcwd())
src_path = os.path.join(project_root, "src")

datas = []
datas.extend(_safe_collect_data_files("librosa"))
datas.extend(_safe_collect_data_files("soundfile"))
for _dist in (
    "torch",
    "transformers",
    "huggingface-hub",
    "safetensors",
    "tqdm",
    "requests",
    "packaging",
    "filelock",
    "numpy",
    "scipy",
    "librosa",
    "soundfile",
    "gdown",
    "tokenizers",
):
    datas.extend(_safe_copy_metadata(_dist))

binaries = []
binaries.extend(_safe_collect_dynamic_libs("soundfile"))

a = Analysis(
    [os.path.join(project_root, "scripts", "generate_ui.py")],
    pathex=[project_root, src_path],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "stepcovnet",
        *_safe_collect_submodules("stepcovnet"),
        "tkinter.filedialog",
        "tkinter.messagebox",
        "transformers",
        "transformers.modeling_outputs",
        "transformers.modeling_utils",
        "transformers.configuration_utils",
        "transformers.dynamic_module_utils",
        "transformers.utils",
        *_safe_collect_submodules("transformers.models.auto"),
        *_safe_collect_submodules("transformers.models.hubert"),
        *_safe_collect_submodules("transformers.models.wav2vec2"),
        "huggingface_hub",
        "safetensors",
        "safetensors.torch",
        "soundfile",
        "soxr",
    ],
    excludes=[
        "tensorflow",
        "keras",
        "tensorboard",
        "notebook",
        "jupyter",
        "jupyterlab",
        "IPython",
        "pytest",
        "matplotlib",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name="generate_ui",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    onefile=True,
)
