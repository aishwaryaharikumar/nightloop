"""Evaluate sleep/wake and wake/NREM/REM models against polysomnography (PSG).

Protocol: leave-one-subject-out. Every number reported for a person comes from
a model that never saw that person. Decision thresholds are tuned with an inner
5-fold group split on the training subjects only (no peeking at the test person).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = "results"
os.makedirs(OUT, exist_ok=True)
d = pd.read_csv("data/epochs.csv")
d["subject"] = d.subject.astype(str)
subjects = sorted(d.subject.unique())

MOTION = ["act", "dangle", "mag_sd", "act_2.5m", "act_5m", "act_10m", "dangle_2.5m", "dangle_5m",
          "dangle_10m", "min_since_move", "motion_coverage"]
HR = ["hr_z", "hr_sd", "hr_z_2.5m", "hr_z_5m", "hr_z_10m", "hr_trend_10m", "hr_rel_night_min"]
TIME = ["night_frac", "night_cos"]
FEATURE_SETS = {"Motion only": MOTION, "Motion + heart rate": MOTION + HR,
                "Motion + heart rate + time of night": MOTION + HR + TIME}


def make_model(kind):
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def best_threshold(y, p_wake):
    grid = np.linspace(0.05, 0.95, 37)
    k = [cohen_kappa_score(y, (p_wake >= t).astype(int)) for t in grid]
    return grid[int(np.argmax(k))]


def fold(test_sid, feats, kind):
    tr, te = d[d.subject != test_sid], d[d.subject == test_sid]
    ytr = 1 - tr.asleep.values  # 1 = wake
    # inner split on training subjects to choose the wake threshold
    inner = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, ytr, tr.subject):
        m = make_model(kind).fit(tr.iloc[a][feats], ytr[a])
        inner[b] = m.predict_proba(tr.iloc[b][feats])[:, 1]
    thr = best_threshold(ytr, inner)
    m = make_model(kind).fit(tr[feats], ytr)
    p = m.predict_proba(te[feats])[:, 1]
    return pd.DataFrame({"subject": test_sid, "epoch": te.epoch.values, "p_wake": p,
                         "pred_wake": (p >= thr).astype(int), "thr": thr})


def run(feats, kind):
    parts = Parallel(n_jobs=4)(delayed(fold)(s, feats, kind) for s in subjects)
    return pd.concat(parts)


def sw_metrics(y_wake, pred, p):
    tn, fp, fn, tp = confusion_matrix(y_wake, pred, labels=[0, 1]).ravel()
    return {"accuracy": (tp + tn) / len(y_wake), "kappa": cohen_kappa_score(y_wake, pred),
            "wake_recall": tp / (tp + fn), "sleep_recall": tn / (tn + fp),
            "auc": roc_auc_score(y_wake, p) if p is not None else float("nan")}


# ------------------------------------------------------------ 1 sleep vs wake
y = 1 - d.asleep.values
rows = {"Always say 'asleep' (baseline)": sw_metrics(y, np.zeros_like(y), None)}
preds = {}
for name, feats in FEATURE_SETS.items():
    for kind in ("logistic", "boosted trees"):
        r = run(feats, "logistic" if kind == "logistic" else "hgb")
        r = d[["subject", "epoch"]].merge(r, on=["subject", "epoch"])
        rows[f"{name} | {kind}"] = sw_metrics(y, r.pred_wake.values, r.p_wake.values)
        preds[(name, kind)] = r
        print(f"{name} | {kind}", {k: round(v, 3) for k, v in rows[f'{name} | {kind}'].items()}, flush=True)
sw = pd.DataFrame(rows).T.round(3)
sw.to_csv(f"{OUT}/sleep_wake_metrics.csv")
best_key = max(preds, key=lambda k: rows[f"{k[0]} | {k[1]}"]["kappa"])
best = preds[best_key]
best = best.merge(d, on=["subject", "epoch"])
print("best:", best_key)

# per-subject (per-night) agreement
per_sub = best.groupby("subject").apply(lambda g: pd.Series({
    "kappa": cohen_kappa_score(1 - g.asleep, g.pred_wake) if g.pred_wake.nunique() > 1 or (1 - g.asleep).nunique() > 1 else np.nan,
    "accuracy": ((1 - g.asleep) == g.pred_wake).mean()}), include_groups=False)

# ------------------------------------------------------------ 2 night-level metrics
def night(stage_wake):
    """stage_wake: array of 1 (wake) / 0 (sleep) per 30 s epoch for the night."""
    w = np.asarray(stage_wake)
    asleep = np.where(w == 0)[0]
    n = len(w)
    if len(asleep) == 0:
        return dict(tst=0.0, se=0.0, sol=n / 2, waso=0.0)
    onset, end = asleep[0], asleep[-1]
    return dict(tst=(w == 0).sum() / 2, se=100 * (w == 0).mean(), sol=onset / 2,
                waso=(w[onset:end + 1] == 1).sum() / 2)


nights = []
for s, g in best.sort_values("epoch").groupby("subject"):
    psg, mdl = night(1 - g.asleep.values), night(g.pred_wake.values)
    unc = float(np.mean(4 * g.p_wake * (1 - g.p_wake)))  # 0 = certain, 1 = coin flip
    nights.append({"subject": s, **{f"psg_{k}": v for k, v in psg.items()}, **{f"model_{k}": v for k, v in mdl.items()},
                   "uncertainty": unc, "motion_coverage": g.motion_coverage.mean(),
                   "kappa": per_sub.loc[s, "kappa"], "hours": len(g) / 120})
nights = pd.DataFrame(nights)
for k in ("tst", "se", "sol", "waso"):
    nights[f"err_{k}"] = nights[f"model_{k}"] - nights[f"psg_{k}"]
nights.round(3).to_csv(f"{OUT}/night_level.csv", index=False)


def agreement(k):
    e = nights[f"err_{k}"]
    return {"bias": e.mean(), "mae": e.abs().mean(), "loa_low": e.mean() - 1.96 * e.std(),
            "loa_high": e.mean() + 1.96 * e.std(),
            "spearman_r": spearmanr(nights[f"psg_{k}"], nights[f"model_{k}"]).correlation}


night_agree = {k: {kk: round(float(vv), 2) for kk, vv in agreement(k).items()} for k in ("tst", "se", "sol", "waso")}

# ------------------------------------------------------------ 3 failure analysis
wake_ep = best[best.asleep == 0]
missed = wake_ep[wake_ep.pred_wake == 0]
still_thr = d.act_5m.median()
quiet_share_missed = float((missed.act_5m <= still_thr).mean())
quiet_share_caught = float((wake_ep[wake_ep.pred_wake == 1].act_5m <= still_thr).mean())
r_se_err = spearmanr(nights.psg_se, nights.err_tst).correlation
poor = nights[nights.psg_se < nights.psg_se.median()]
good = nights[nights.psg_se >= nights.psg_se.median()]

# confidence gate: hide precise numbers on the most uncertain nights
r_unc = spearmanr(nights.uncertainty, nights.err_tst.abs()).correlation
gate = nights.uncertainty.quantile(0.8)
shown, held = nights[nights.uncertainty < gate], nights[nights.uncertainty >= gate]

# ------------------------------------------------------------ 4 three-class staging
best_feats = FEATURE_SETS[best_key[0]]
lab = d.label3.values
p3 = np.zeros(len(d), dtype=object)


def fold3(s):
    tr, te = d[d.subject != s], d[d.subject == s]
    m = make_model("hgb").fit(tr[best_feats], tr.label3)
    return te.index.values, m.predict(te[best_feats])


for idx, pr in Parallel(n_jobs=4)(delayed(fold3)(s) for s in subjects):
    p3[d.index.get_indexer(idx)] = pr
classes = ["wake", "nrem", "rem"]
cm3 = confusion_matrix(lab, p3, labels=classes)
stage3 = {"kappa": cohen_kappa_score(lab, p3), "accuracy": float((lab == p3).mean()),
          **{f"{c}_recall": cm3[i, i] / cm3[i].sum() for i, c in enumerate(classes)}}
base3 = {"kappa": 0.0, "accuracy": float((lab == "nrem").mean())}
d["pred3"] = p3

# ------------------------------------------------------------ 5 save
summary = {
    "dataset": {"subjects": len(subjects), "epochs": len(d), "hours": round(len(d) / 120, 1),
                "wake_share": round(float(1 - d.asleep.mean()), 3)},
    "sleep_wake": sw.to_dict(orient="index"), "best_model": " | ".join(best_key),
    "night_agreement": night_agree,
    "per_night_kappa": {"median": round(float(per_sub.kappa.median()), 3),
                        "worst": round(float(per_sub.kappa.min()), 3), "best": round(float(per_sub.kappa.max()), 3)},
    "failure": {"missed_wake_that_was_still": round(quiet_share_missed, 3),
                "caught_wake_that_was_still": round(quiet_share_caught, 3),
                "spearman_psg_se_vs_tst_error": round(float(r_se_err), 3),
                "tst_bias_poor_sleepers_min": round(float(poor.err_tst.mean()), 1),
                "tst_bias_good_sleepers_min": round(float(good.err_tst.mean()), 1),
                "data_dropout_subjects": nights[nights.motion_coverage < 0.5].subject.tolist()},
    "confidence_gate": {"spearman_uncertainty_vs_abs_tst_error": round(float(r_unc), 3),
                        "gate_quantile": 0.8, "mae_tst_shown_min": round(float(shown.err_tst.abs().mean()), 1),
                        "mae_tst_held_min": round(float(held.err_tst.abs().mean()), 1),
                        "mae_tst_all_min": round(float(nights.err_tst.abs().mean()), 1)},
    "three_class": {k: round(float(v), 3) for k, v in stage3.items()},
    "three_class_baseline_always_nrem": base3,
    "three_class_confusion": {"labels": classes, "matrix": cm3.tolist()},
}
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2, default=float)
best[["subject", "epoch", "stage", "label3", "asleep", "p_wake", "pred_wake", "hr", "act_5m", "motion_coverage"]].merge(
    d[["subject", "epoch", "pred3"]], on=["subject", "epoch"]).to_csv(f"{OUT}/epoch_predictions.csv", index=False)
print(json.dumps({k: summary[k] for k in ("best_model", "night_agreement", "per_night_kappa", "failure",
                                          "confidence_gate", "three_class")}, indent=1, default=float))
