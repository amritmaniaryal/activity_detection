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
