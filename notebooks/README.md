# Notebooks (`notebooks/`)

Interactive Jupyter notebooks for zero-install chart generation, two-stage pipeline walkthroughs, and dataset inspection.

| Notebook | Purpose |
| --- | --- |
| [`generate_charts_colab.ipynb`](generate_charts_colab.ipynb) | One-click free cloud GPU chart generator on Google Colab — upload any MP3/WAV/OGG/FLAC and download a ready-to-play 5-difficulty StepMania song folder ZIP. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cpuguy96/StepCOVNet/blob/master/notebooks/generate_charts_colab.ipynb) |
| [`train_generate_demo.ipynb`](train_generate_demo.ipynb) | End-to-end two-stage PyTorch pipeline demo walking through dataset preparation, training, and chart generation |
| [`visualize_arrow_data.ipynb`](visualize_arrow_data.ipynb) | Exploratory visualization of arrow types, note densities, and timing distributions across prepared charts |

## Running Locally & CI Validation

```bash
pip install ".[dev]"
jupyter notebook notebooks/

# Smoke-test notebooks non-interactively (same check used in pre_submit.py)
pytest --nbmake --no-cov notebooks/train_generate_demo.ipynb notebooks/visualize_arrow_data.ipynb
```
