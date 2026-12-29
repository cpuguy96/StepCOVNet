# Third-Party Licenses & Notices

StepCOVNet source code is licensed under the [Apache License, Version 2.0](LICENSE) (see also [NOTICE](NOTICE)). Pretrained model weights and upstream audio backbones are governed separately by [LICENSE-WEIGHTS](LICENSE-WEIGHTS).

This file lists third-party code adapted inside this repository, third-party software bundled in binary releases, and optional external packages with distinct license terms.

---

## 1. Adapted Source Code Included in This Repository

### Beat This! (`CPJKU/beat_this`)

- **Files:** `src/stepcovnet/beat_tracking/beat_this/model.py`, `src/stepcovnet/beat_tracking/beat_this/layers.py`, `src/stepcovnet/beat_tracking/beat_this/postproc.py`
- **Upstream:** <https://github.com/CPJKU/beat_this> (Foscarin, Schlüter, & Widmer, ISMIR 2024)
- **License:** MIT License

```text
MIT License

Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Bundled Binaries & Runtime Dependencies in Desktop Releases

### Astral `uv` (Bundled in Portable ZIPs, Windows Setup/MSIX, macOS DMG, Linux AppImage)

- **Upstream:** <https://github.com/astral-sh/uv>
- **License:** Dual-licensed under Apache-2.0 OR MIT (used under Apache-2.0, whose full text is bundled in `LICENSE`; MIT notice reproduced below for completeness)

```text
MIT License

Copyright (c) 2024 Astral Software Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### LGPL Components Bundled in Self-Contained Linux AppImage

The self-contained Linux `.AppImage` bundles a standalone Python environment containing the following LGPL-licensed dynamic libraries:

| Component | Upstream | License |
| :--- | :--- | :--- |
| **PySide6 / Qt 6 (QtWebEngine, QtWidgets, QtCore, etc.)** | The Qt Company (<https://www.qt.io/>) | **LGPL-3.0-only** |
| **libsndfile** (bundled by `soundfile`) | <https://github.com/libsndfile/libsndfile> | **LGPL-2.1-or-later** |
| **libsoxr** (bundled by `soxr`) | <https://sourceforge.net/projects/soxr/> | **LGPL-2.1-or-later** |

**LGPL Compliance & Relinking Notice:**
- Each LGPL component above is dynamically linked as shared libraries (`.so`) inside the AppImage SquashFS tree (`usr/python/lib/python*/site-packages/` and `usr/lib/`).
- Users may inspect, extract, replace, or relink any LGPL shared library with a compatible modified version by running `./StepCOVNet-*.AppImage --appimage-extract`, replacing the target library under `squashfs-root/`, and launching `./squashfs-root/AppRun` (or repacking with `appimagetool`).
- Full texts of the GNU Lesser General Public License v3.0 (<https://www.gnu.org/licenses/lgpl-3.0.txt>) and v2.1 (<https://www.gnu.org/licenses/old-licenses/lgpl-2.1.txt>) and corresponding upstream source code are available from the upstream project repositories listed above; wheel-bundled package license metadata under `usr/python/lib/python*/site-packages/*.dist-info/` is also preserved inside the AppImage.

### Permissive Python Runtime Dependencies

| Component | License |
| :--- | :--- |
| **CPython** (python-build-standalone) | PSF-2.0 |
| **PyTorch** (`torch`) | BSD-3-Clause |
| **TorchAudio** (`torchaudio`) | BSD-2-Clause |
| **Hugging Face `transformers` & `hf-xet`** | Apache-2.0 |
| **MuQ** (`muq` Python package) | MIT (pretrained weights CC BY-NC 4.0; see `LICENSE-WEIGHTS`) |
| **librosa** | ISC |
| **SciPy / NumPy** | BSD-3-Clause |
| **Pillow** | MIT-CMU |
| **pywebview** | BSD-3-Clause |
| **pythonnet** (Windows) | MIT |
| **QtPy** (Linux) | MIT |
| **gdown** | MIT |

### Web, Desktop UI, and Mobile App Runtime Dependencies

| Component | License |
| :--- | :--- |
| **React / React DOM** | MIT |
| **JSZip** | Dual `MIT OR GPL-3.0-or-later` (used under **MIT**) |
| **Tailwind CSS** | MIT |
| **Capacitor (`@capacitor/*`, `@capacitor-community/keep-awake`, `@capawesome/capacitor-file-picker`)** | MIT |

*(Build-time web tooling such as `@img/sharp-libvips` [LGPL-3.0-or-later] and `lightningcss` [MPL-2.0] run only during static site builds and are not shipped in runtime client bundles.)*

---

## 3. Optional Unbundled Third-Party Packages (Not Shipped in Apache-2.0 Releases)

### OMAR-RQ (`MTG/omar-rq`)

- **Upstream:** <https://github.com/MTG/omar-rq> (Music Technology Group, Universitat Pompeu Fabra)
- **Code License:** **GNU Affero General Public License v3.0 (AGPL-3.0)**
- **Model Weights License:** **CC BY-NC-SA 4.0** (Non-Commercial, ShareAlike)
- **Bundling Policy:** `omar-rq` is intentionally excluded from StepCOVNet's default Python dependencies (`[project].dependencies`) and from all Apache-2.0 desktop binary releases (`[desktop]`, portable ZIPs, Windows Setup/MSIX, macOS DMG, and Linux AppImage). Users who choose to run checkpoints requiring OMAR-RQ audio features (including the current `champion` and `fast` presets until OMAR-free Stage-1 checkpoints are promoted) may install it separately (`pip install "stepcovnet[omar-rq]"`) subject to AGPL-3.0 and CC BY-NC-SA 4.0.
- **Hosted Web Service (`stepcov.net`):** While the hosted non-commercial `stepcov.net` backend temporarily uses `omar-rq` for the `fast` preset, the complete Corresponding Source for StepCOVNet (<https://github.com/cpuguy96/StepCOVNet>) and upstream `MTG/omar-rq` (<https://github.com/MTG/omar-rq>) is publicly available.

---

## 4. Historical Inspiration & Academic Baselines

- **DDC / DDCL / ITGPT:** Clean-room PyTorch reimplementations based on published papers (*Dance Dance Convolution*, Donahue et al. 2017; *DDCL*, O'Malley et al. 2025; *ITGPT*, O'Malley et al. 2026).
- **Early 2019 Prototype:** The original 2019 Keras prototype was inspired by `ronggong/musical-onset-efficient`; all code from that prototype has been removed and none is retained in the current codebase.
