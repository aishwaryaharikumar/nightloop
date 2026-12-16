"""Which signal, available WITHOUT the sleep lab, tells us a night's numbers are unreliable?

All candidate signals are listed up front and every one is reported, so nothing
is cherry-picked. Target: absolute total-sleep-time error vs PSG (minutes).
With 31 nights this is exploratory; treat it as a hypothesis for a larger test.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

e = pd.read_csv("results/epoch_predictions.csv")
n = pd.read_csv("results/night_level.csv")
e["subject"] = e.subject.astype(str); n["subject"] = n.subject.astype(str)
g = e.groupby("subject")
cand = pd.DataFrame({
    "mean_uncertainty": g.p_wake.apply(lambda p: np.mean(4 * p * (1 - p))),
    "share_borderline_epochs": g.p_wake.apply(lambda p: np.mean((p > 0.3) & (p < 0.7))),
    "expected_minus_predicted_wake": g.apply(lambda x: x.p_wake.mean() - x.pred_wake.mean(), include_groups=False),
    "model_sleep_efficiency_low": -n.set_index("subject").model_se,
    "model_waso": n.set_index("subject").model_waso,
    "motion_coverage_low": -g.motion_coverage.mean(),
})
target = n.set_index("subject").err_tst.abs()
rows = []
for c in cand:
    r = spearmanr(cand[c], target).correlation
    flag = cand[c] >= cand[c].quantile(0.8)
    rows.append({"signal": c, "spearman_with_abs_tst_error": round(r, 3),
                 "mae_flagged_top20pct": round(target[flag].mean(), 1),
                 "mae_unflagged": round(target[~flag].mean(), 1)})
out = pd.DataFrame(rows).sort_values("spearman_with_abs_tst_error", ascending=False)
out.to_csv("results/trust_signals.csv", index=False)
print(out.to_string(index=False))
json.dump(out.to_dict(orient="records"), open("results/trust_signals.json", "w"), indent=1)
