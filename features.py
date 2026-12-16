"""Turn raw Apple Watch signals into one feature row per 30-second epoch.

Input: PhysioNet "Motion and heart rate from a wrist-worn wearable and labeled
sleep from polysomnography" (Walch et al., 2019), files in data_raw/.
Output: data/epochs.csv (one row per scored epoch, all 31 subjects).

Every feature is computable from the watch alone after the night ends, so the
same code would run in a nightly batch job on a real device fleet.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "data_raw"
OUT = "data"
EPOCH = 30
STAGE = {0: "wake", 1: "nrem", 2: "nrem", 3: "nrem", 4: "nrem", 5: "rem"}


def motion_features(path, n_epochs):
    m = pd.read_csv(path, sep=" ", header=None, names=["t", "x", "y", "z"])
    m = m[(m.t >= 0) & (m.t < n_epochs * EPOCH)]
    mag = np.sqrt(m.x ** 2 + m.y ** 2 + m.z ** 2)
    # arm angle (van Hees style): z-angle averaged over 5 s, change between windows
    angle = np.degrees(np.arctan(m.z / np.sqrt(m.x ** 2 + m.y ** 2).clip(1e-6)))
    df = pd.DataFrame({"t": m.t.values, "mag": mag.values, "angle": angle.values})
    # Sample rate differs by subject (10 Hz vs 50 Hz), so aggregate to 1-second
    # bins first: per-second spread of magnitude is roughly rate-independent.
    df["sec"] = df.t.astype(int)
    s = df.groupby("sec").agg(mag_sd=("mag", "std"), mag=("mag", "mean"), angle=("angle", "mean"))
    s["mag_sd"] = s.mag_sd.fillna(0)
    s["win5"] = s.index // 5
    w = s.groupby("win5").agg(angle=("angle", "mean"))
    w["dangle"] = w.angle.diff().abs()
    w["epoch"] = (w.index * 5 // EPOCH).astype(int)
    s["epoch"] = (s.index // EPOCH).astype(int)
    s["dmag"] = s.mag.diff().abs()
    e = s.groupby("epoch").agg(act=("mag_sd", "sum"), mag_sd=("dmag", "sum"), n=("mag", "size"))
    e["dangle"] = w.groupby("epoch").dangle.sum()
    e = e.reindex(range(n_epochs))
    e["motion_coverage"] = (e.n.fillna(0) / EPOCH).clip(0, 1)
    # no data at all -> leave motion features missing (NaN), don't pretend stillness
    e.loc[e.motion_coverage == 0, ["act", "mag_sd", "dangle"]] = np.nan
    return e.drop(columns="n")


def hr_features(path, n_epochs):
    h = pd.read_csv(path, header=None, names=["t", "hr"])
    h = h[(h.t >= -600) & (h.t < n_epochs * EPOCH + 600)].sort_values("t")
    grid = np.arange(0, n_epochs * EPOCH, 1.0)
    if len(h) < 10:
        return pd.DataFrame(index=range(n_epochs), data={"hr": np.nan})
    hr = np.interp(grid, h.t.values, h.hr.values)
    # distance to nearest real sample: flags long gaps
    idx = np.searchsorted(h.t.values, grid).clip(1, len(h) - 1)
    gap = np.minimum(np.abs(grid - h.t.values[idx - 1]), np.abs(h.t.values[idx] - grid))
    e = pd.DataFrame({"epoch": (grid // EPOCH).astype(int), "hr": hr, "gap": gap}).groupby("epoch").agg(
        hr=("hr", "mean"), hr_sd=("hr", "std"), hr_gap=("gap", "max"))
    return e.reindex(range(n_epochs))


def smooth(s, minutes):
    w = int(minutes * 60 / EPOCH) * 2 + 1
    return s.rolling(w, center=True, min_periods=1).mean()


def build_subject(sid):
    lab = pd.read_csv(f"{RAW}/labels/{sid}_labeled_sleep.txt", sep=" ", header=None, names=["t", "stage"])
    lab["epoch"] = (lab.t // EPOCH).astype(int)
    n = lab.epoch.max() + 1
    e = motion_features(f"{RAW}/motion/{sid}_acceleration.txt", n).join(
        hr_features(f"{RAW}/heart_rate/{sid}_heartrate.txt", n))
    e = e.reset_index().rename(columns={"index": "epoch"})
    e = e.merge(lab[["epoch", "stage"]], on="epoch", how="left")
    e["subject"] = sid
    # within-night normalization: people differ, nights differ
    for c in ["act", "dangle", "mag_sd"]:
        e[c] = np.log1p(e[c])
    hr_med, hr_iqr = e.hr.median(), (e.hr.quantile(0.75) - e.hr.quantile(0.25)) or 1.0
    e["hr_z"] = (e.hr - hr_med) / hr_iqr
    e["hr_sd"] = e.hr_sd.fillna(0)
    for mins in (2.5, 5, 10):
        for c in ["act", "dangle", "hr_z"]:
            e[f"{c}_{mins}m"] = smooth(e[c], mins)
    e["hr_trend_10m"] = e.hr_z_10m.diff(20).fillna(0)
    e["hr_rel_night_min"] = e.hr_z_10m - e.hr_z_10m.min()
    e["night_frac"] = e.epoch / n
    e["night_cos"] = np.cos(np.pi * e.night_frac)
    # time since last big movement (minutes): long stillness = likely sleep
    big = (e.act.fillna(0) > e.act.quantile(0.9)).astype(int)
    grp = big.cumsum()
    e["min_since_move"] = (e.groupby(grp).cumcount() * EPOCH / 60).clip(upper=60)
    e = e[e.stage.isin(STAGE)].copy()
    e["label3"] = e.stage.map(STAGE)
    e["asleep"] = (e.label3 != "wake").astype(int)
    return e


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    sids = sorted(os.path.basename(p).split("_")[0] for p in glob.glob(f"{RAW}/labels/*.txt"))
    frames = []
    for s in sids:
        f = build_subject(s)
        frames.append(f)
        print(s, len(f), f"wake={1 - f.asleep.mean():.2f}", f"motion_cov={f.motion_coverage.mean():.2f}",
              f"hr_nan={f.hr.isna().mean():.2f}", flush=True)
    d = pd.concat(frames)
    d.to_csv(f"{OUT}/epochs.csv", index=False)
    print("epochs", len(d), "subjects", d.subject.nunique())
