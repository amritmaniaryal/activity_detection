"""Shared helpers for the activity-detection project.

Used by activity_detection_improved.ipynb (and kept independent from the frozen
activity_detection_e2e.ipynb so the reproduction pipeline stays untouched).

Pipeline: load MetaWear sensor CSVs -> extract activity labels from the data
collection PDF -> slide labelled windows over each recording -> emit
(a) a hand-crafted feature table (v2, ~56 columns) and (b) raw window tensors
for deep learning.
"""

import os
import re

import numpy as np
import pandas as pd

AXES = ["x", "y", "z"]
ACC_COLS = ["x-axis (g)", "y-axis (g)", "z-axis (g)"]
GYRO_COLS = ["x-axis (deg/s)", "y-axis (deg/s)", "z-axis (deg/s)"]
STATS = ("mean", "var", "std", "min", "max")
RAW_CHANNELS = ["acc_x", "acc_y", "acc_z", "acc_mag", "gyro_x", "gyro_y", "gyro_z", "gyro_mag"]


def _feature_columns():
    cols = []
    for prefix in ("acc", "gyro"):
        cols += [f"{prefix}_{ax}_{s}" for s in STATS for ax in AXES]
        cols += [f"{prefix}_mag_{s}" for s in ("mean", "std", "min", "max")]
        cols += [f"{prefix}_corr_{p}" for p in ("xy", "xz", "yz")]
        cols += [f"{prefix}_jerk_std"] if prefix == "acc" else []
        cols += [f"{prefix}_dom_freq", f"{prefix}_spec_energy"]
    cols += ["pressure_mean", "pressure_std", "pressure_delta", "mag_mag_mean", "mag_mag_std"]
    return cols


FEATURE_COLUMNS = _feature_columns()


# --------------------------------------------------------------------------- loading

def load_sensor_data(data_dir, users=None):
    """Read every UserXX/<exp>_*_<Sensor>_*.csv into one combined dataframe per sensor.

    Returns a dict like {"Accelerometer_combined_df": ..., "Gyroscope_combined_df": ...}.
    Each frame carries UserNo, ExpNo and SensorType columns; the leading number of the
    file name is the experiment number (ExpNo), not the activity label.
    """
    frames = {}
    n_files = 0
    for folder_name in sorted(os.listdir(data_dir)):
        if not folder_name.startswith("User") or (users and folder_name not in users):
            continue
        folder_path = os.path.join(data_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        for file_name in sorted(os.listdir(folder_path)):
            if not file_name.endswith(".csv"):
                continue
            file_path = os.path.join(folder_path, file_name)
            try:
                df = pd.read_csv(file_path)
            except pd.errors.EmptyDataError:
                print(f"Skipping empty file: {file_path}")
                continue
            exp_match = re.match(r"^(\d+)", file_name)
            sensor_match = re.search(r"_([^_]+)_[^_]+_[^_]+$", file_name)
            df["UserNumber"] = folder_name
            df["ExpNo"] = exp_match.group(1) if exp_match else None
            df["SensorType"] = sensor_match.group(1) if sensor_match else None
            df["UserNo"] = int(folder_name.replace("User", ""))
            key = f"{sensor_match.group(1)}_combined_df" if sensor_match else None
            if key:
                frames.setdefault(key, []).append(df)
                n_files += 1

    combined = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    print(f"Loaded {n_files} CSV files into: {sorted(combined)}")
    return combined


def load_activity_labels(data_dir):
    """Extract the experiment -> activity mapping from the data collection sheet PDF."""
    import pdfplumber

    pdf_path = os.path.join(data_dir, "Data collection sheet 2.pdf")
    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    if len(row) >= 5:
                        rows.append({
                            "Activity": row[2].strip() if row[2] else "",
                            "Details": row[3].strip() if row[3] else "",
                            "Activity_No": row[4].strip() if row[4] else "",
                            "ExpNo": row[5].strip() if row[5] else "",
                        })
    pdf_df = pd.DataFrame(rows).drop(index=0)
    # Sheet cells can contain notes, e.g. "171(pressure missing)" — keep the leading number.
    pdf_df["ExpNo"] = pdf_df["ExpNo"].astype(str).str.extract(r"^(\d+)", expand=False)
    return pdf_df


def attach_labels(combined_dataframes, pdf_df):
    """Left-join Activity_No onto every combined sensor frame (keeps ExpNo)."""
    label_map = pdf_df.dropna(subset=["ExpNo"]).set_index("ExpNo")["Activity_No"]
    out = {}
    for key, df in combined_dataframes.items():
        df = df.copy()
        df["Activity_No"] = df["ExpNo"].map(label_map)
        out[key] = df
    return out


# --------------------------------------------------------------------------- windowing

def _axis_stats(frame, cols, prefix, row):
    for stat in STATS:
        for axis, col in zip(AXES, cols):
            row[f"{prefix}_{axis}_{stat}"] = getattr(frame[col], stat)()
    mag = np.sqrt((frame[cols] ** 2).sum(axis=1))
    row[f"{prefix}_mag_mean"] = mag.mean()
    row[f"{prefix}_mag_std"] = mag.std()
    row[f"{prefix}_mag_min"] = mag.min()
    row[f"{prefix}_mag_max"] = mag.max()

    x, y, z = frame[cols[0]].to_numpy(), frame[cols[1]].to_numpy(), frame[cols[2]].to_numpy()
    for names, pair in ((("x", "y"), (x, y)), (("x", "z"), (x, z)), (("y", "z"), (y, z))):
        corr = 0.0 if pair[0].std() < 1e-12 or pair[1].std() < 1e-12 else float(np.corrcoef(pair)[0, 1])
        row[f"{prefix}_corr_{names[0]}{names[1]}"] = corr
    return mag


def _spectral(mag):
    centered = mag - mag.mean()
    spectrum = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(mag), d=0.01)  # 100 Hz sampling
    dom = float(freqs[1:][np.argmax(spectrum[1:])]) if len(spectrum) > 1 else 0.0
    energy = float((spectrum ** 2).sum() / len(mag))
    return dom, energy


def _time_aligned_stats(sensor_epoch, sensor_values, t0, t1, kind):
    """Stats of a low-rate sensor inside the window's time span. kind: 'pressure'|'mag'."""
    lo = np.searchsorted(sensor_epoch, t0, side="left")
    hi = np.searchsorted(sensor_epoch, t1, side="right")
    vals = sensor_values[lo:hi]
    if kind == "pressure":
        if len(vals) == 0:
            return {"pressure_mean": np.nan, "pressure_std": np.nan, "pressure_delta": np.nan}
        return {"pressure_mean": float(vals.mean()), "pressure_std": float(vals.std()),
                "pressure_delta": float(vals.max() - vals.min())}
    if len(vals) == 0:
        return {"mag_mag_mean": np.nan, "mag_mag_std": np.nan}
    return {"mag_mag_mean": float(np.sqrt((vals ** 2).sum(axis=1)).mean()),
            "mag_mag_std": float(np.sqrt((vals ** 2).sum(axis=1)).std())}


def build_window_dataset(combined_dataframes, window_size=500, overlap=0.25, verbose=True):
    """Slide windows over each (UserNo, ExpNo) recording.

    Returns (features_df, X_raw, y):
      features_df : DataFrame with FEATURE_COLUMNS + labels, one row per window
      X_raw       : float32 tensor (n_windows, window_size, len(RAW_CHANNELS))
      y           : int array of activity labels aligned with both outputs
    """
    step = max(1, int(window_size * (1 - overlap)))

    def by_recording(key):
        out = {}
        for (user, exp), group in combined_dataframes[key].groupby(["UserNo", "ExpNo"]):
            g = group.sort_values("epoch (ms)").reset_index(drop=True)
            out[(user, exp)] = g
        return out

    acc_recs = by_recording("Accelerometer_combined_df")
    gyro_recs = by_recording("Gyroscope_combined_df")

    def low_rate(key, value_cols):
        out = {}
        for (user, exp), group in combined_dataframes.get(key, pd.DataFrame(columns=["UserNo", "ExpNo"])).groupby(["UserNo", "ExpNo"]):
            g = group.sort_values("epoch (ms)")
            epoch = g["epoch (ms)"].to_numpy(dtype=np.int64)
            values = g[value_cols].to_numpy(dtype=np.float64)
            out[(user, exp)] = (epoch, values)
        return out

    pressure_recs = low_rate("Pressure_combined_df", ["pressure (Pa)"])
    mag_recs = low_rate("Magnetometer_combined_df", ["x-axis (T)", "y-axis (T)", "z-axis (T)"])

    rate_mismatch = sorted(
        k for k in set(acc_recs) & set(gyro_recs)
        if not 0.5 <= len(gyro_recs[k]) / max(len(acc_recs[k]), 1) <= 2.0
    )
    if verbose and rate_mismatch:
        print(f"NOTE: acc/gyro sample-count mismatch for {rate_mismatch}; "
              f"windows limited to the shorter stream.")

    feat_rows, raw_rows, labels, skipped = [], [], [], []
    for key in sorted(set(acc_recs) & set(gyro_recs)):
        acc, gyro = acc_recs[key], gyro_recs[key]
        if acc["Activity_No"].isna().any():
            skipped.append(key)
            continue
        label = int(acc["Activity_No"].iloc[0])
        user_no = int(acc["UserNo"].iloc[0])
        p_epoch, p_vals = pressure_recs.get(key, (np.array([], dtype=np.int64),
                                                  np.empty((0, 1), dtype=np.float64)))
        m_epoch, m_vals = mag_recs.get(key, (np.array([], dtype=np.int64),
                                             np.empty((0, 3), dtype=np.float64)))
        epochs = acc["epoch (ms)"].to_numpy(dtype=np.int64)

        n = min(len(acc), len(gyro))
        for start in range(0, n - window_size + 1, step):
            wa = acc.iloc[start:start + window_size]
            wg = gyro.iloc[start:start + window_size]
            row = {"UserNo": user_no, "Activity_No": label}

            acc_mag = _axis_stats(wa, ACC_COLS, "acc", row)
            gyro_mag = _axis_stats(wg, GYRO_COLS, "gyro", row)

            acc_dom, acc_energy = _spectral(acc_mag.to_numpy())
            gyro_dom, gyro_energy = _spectral(gyro_mag.to_numpy())
            row["acc_jerk_std"] = float(np.std(np.diff(acc_mag.to_numpy())))
            row["acc_dom_freq"], row["acc_spec_energy"] = acc_dom, acc_energy
            row["gyro_dom_freq"], row["gyro_spec_energy"] = gyro_dom, gyro_energy

            t0, t1 = epochs[start], epochs[start + window_size - 1]
            row.update(_time_aligned_stats(p_epoch, p_vals, t0, t1, "pressure"))
            row.update(_time_aligned_stats(m_epoch, m_vals, t0, t1, "mag"))

            feat_rows.append(row)
            aw, gw = wa[ACC_COLS].to_numpy(np.float32), wg[GYRO_COLS].to_numpy(np.float32)
            chans = np.column_stack([
                aw[:, 0], aw[:, 1], aw[:, 2], acc_mag.to_numpy(np.float32),
                gw[:, 0], gw[:, 1], gw[:, 2], gyro_mag.to_numpy(np.float32),
            ])
            raw_rows.append(chans.astype(np.float32))
            labels.append(label)

    if verbose and skipped:
        print(f"Skipped recordings without labels: {skipped}")

    features_df = pd.DataFrame(feat_rows, columns=["UserNo", "Activity_No"] + FEATURE_COLUMNS)
    X_raw = np.stack(raw_rows) if raw_rows else np.empty((0, window_size, len(RAW_CHANNELS)), np.float32)
    y = np.asarray(labels, dtype=np.int64)
    return features_df, X_raw, y


# --------------------------------------------------------------------------- caching

def dataset_paths(output_dir, window_size, overlap):
    tag = f"W{window_size}_{int(overlap * 100)}"
    os.makedirs(output_dir, exist_ok=True)
    return (os.path.join(output_dir, f"{tag}_FeaturesV2.csv"),
            os.path.join(output_dir, f"{tag}_Raw.npy"),
            os.path.join(output_dir, f"{tag}_Labels.npy"))


def load_or_build(data_dir, output_dir, window_size=500, overlap=0.25, force=False, users=None):
    """Load cached features/tensors or build them from raw recordings."""
    f_path, r_path, l_path = dataset_paths(output_dir, window_size, overlap)
    if not force and all(os.path.exists(p) for p in (f_path, r_path, l_path)):
        print(f"Using cached dataset: {f_path}")
        features = pd.read_csv(f_path)
        X_raw = np.load(r_path)
        y = np.load(l_path)
        return features, X_raw, y

    combined = load_sensor_data(data_dir, users=users)
    combined = attach_labels(combined, load_activity_labels(data_dir))
    features, X_raw, y = build_window_dataset(combined, window_size, overlap)
    features.to_csv(f_path, index=False)
    np.save(r_path, X_raw)
    np.save(l_path, y)
    print(f"Cached dataset to {output_dir}")
    return features, X_raw, y
