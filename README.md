# activity_detection

Human activity recognition from MetaWear IMU sensor data (accelerometer, gyroscope,
magnetometer, barometric pressure) recorded by 15 users (Users 13–27) performing 9 daily
activities. Sensor streams are segmented into sliding windows, summarised with statistical
features, and classified with classical ML models and a small neural network.

Originally developed as two-phase Google Colab project (MSCS 1st semester); this repo now
contains a single **locally runnable** end-to-end pipeline.

## Contents

| File | Description |
|---|---|
| `activity_detection_e2e.ipynb` | Combined end-to-end pipeline: data loading → PDF label extraction → EDA → windowed feature extraction (cached) → model training/evaluation |
| `activity_detection_improved.ipynb` | Improved-scoring experiments: corrected/richer features v2, pipeline-wrapped classical suite, stacking ensemble, 1D-CNN on raw windows |
| `har_common.py` | Shared library used by the improved notebook: loading, PDF labels, windowing, feature extraction v2, raw tensors |
| `aryala6_ML_project.ipynb` | Original Phase 1 Colab notebook (reference only) |
| `aryala6_ML_project_final.ipynb` | Original Phase 2 Colab notebook (reference only) |
| `requirements.txt` | Python dependencies for the local environment |

The dataset itself (`DataSet2/`, ~613 MB) is **not** tracked in git — raw sensor CSVs per
user plus `Data collection sheet 2.pdf`. Place it next to the notebooks.

## Setup

Requires [conda](https://docs.conda.io/) (or miniforge). TensorFlow needs Python ≤3.12,
hence the pinned 3.11:

```bash
conda create -y -n activity python=3.11
conda run -n activity pip install -r requirements.txt
conda run -n activity python -m ipykernel install --user --name activity --display-name "Python (activity)"
```

macOS note: XGBoost requires the OpenMP runtime — `brew install libomp`.

Optional GPU acceleration for the ANN section on Apple Silicon (M-series): uncomment
`tensorflow-metal` in `requirements.txt` before installing. The rest of the pipeline is
scikit-learn/XGBoost based and CPU-only regardless of platform.

## Run

```bash
conda run -n activity jupyter lab activity_detection_e2e.ipynb
```

Select the **Python (activity)** kernel if prompted, then *Restart & Run All*.

## Key configuration (first cell of the notebook)

| Flag | Default | Meaning |
|---|---|---|
| `WINDOW_SIZE` | `500` | window length in samples (100 Hz → 5 s) |
| `OVERLAP` | `0.25` | overlap fraction between consecutive windows |
| `FORCE_REEXTRACT` | `False` | rebuild feature CSVs from raw data instead of reusing the cache |
| `RUN_FULL` | `False` | `False`: reduced hyperparameter search spaces (minutes). `True`: original exhaustive grids from the report (hours on CPU) |

Feature matrices are written to `DataSet2/outputs_e2e/W{size}_{overlap%}_Features.csv`.
If present, the legacy pre-computed files in `DataSet2/outputs_2/` are reused first, so the
default run reproduces the submitted results without touching the raw data.

## Improved experiments (`activity_detection_improved.ipynb`)

Tests what actually raises accuracy on the same 15-class task, using one shared stratified
split and `Pipeline`-wrapped scaling everywhere:

- **Features v2** (`har_common.py`): fixes the legacy z-axis duplication bug; adds signal
  magnitudes, axis correlations, jerk, FFT dominant frequency/spectral energy, and
  time-aligned pressure + magnetometer statistics (56 features vs 18 before).
- Classical suite + light randomized tuning, a stacking ensemble, and a fixed-config
  1D-CNN trained on raw `(500 x 8)` windows.

Headline results (test accuracy, random split — mildly optimistic by design):

| model | submitted | improved |
|---|---|---|
| XGBoost (tuned) | 0.637 | **0.901** |
| Stacking ensemble | – | 0.887 |
| Random Forest (tuned) | 0.657 | 0.837 |
| 1D-CNN (raw) | – | 0.755 |

Run it with the same kernel; first execution builds the feature cache (~1–2 min), later runs
load it instantly. The full leaderboard is written to
`DataSet2/outputs_e2e/improved_leaderboard.csv`.
