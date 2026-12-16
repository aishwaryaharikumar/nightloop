"""Static figures for the README (light mode, PNG)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150})

s = json.load(open("results/summary.json"))
sw = pd.read_csv("results/sleep_wake_metrics.csv", index_col=0)
nights = pd.read_csv("results/night_level.csv")
ep = pd.read_csv("results/epoch_predictions.csv")

# ---------------------------------------------------------------- 1 accuracy trap
labels = [i.replace(" | ", "\n") for i in sw.index]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
y = np.arange(len(sw))[::-1]
for a, col, title in ((ax[0], "accuracy", "Accuracy: everyone looks great"),
                      (ax[1], "wake_recall", "Wake actually caught: the real gap")):
    colors = [GRAY if "baseline" in i else BLUE for i in sw.index]
    a.barh(y, sw[col], color=colors, height=0.62)
    for yi, v in zip(y, sw[col]):
        a.text(v + 0.01, yi, f"{v:.0%}", va="center", color=INK, fontsize=9)
    a.set_xlim(0, 1.12); a.set_title(title, loc="left", color=INK, fontsize=11)
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    a.grid(axis="x", color=GRID, lw=0.8); a.set_axisbelow(True)
ax[0].set_yticks(y); ax[0].set_yticklabels(labels, fontsize=8.5)
fig.suptitle("A model that always says 'asleep' scores 91% accuracy and catches 0% of wake",
             x=0.01, ha="left", color=INK, fontsize=12, weight="bold")
fig.text(0.01, 0.005, "31 adults, 26,773 thirty-second epochs, leave-one-person-out. Source: PhysioNet sleep-accel (Walch et al., 2019).",
         color=INK2, fontsize=8)
plt.tight_layout(rect=(0, 0.03, 1, 0.94)); plt.savefig("results/fig_accuracy_trap.png"); plt.close()

# ---------------------------------------------------------------- 2 poor sleepers flattered
fig, ax = plt.subplots(figsize=(7.5, 4.6))
drop = nights.motion_coverage < 0.5
ax.axhline(0, color=INK2, lw=1)
ax.scatter(nights.psg_se[~drop], nights.err_tst[~drop], s=60, color=BLUE, edgecolor="white", lw=2, zorder=3)
ax.scatter(nights.psg_se[drop], nights.err_tst[drop], s=60, color=ORANGE, edgecolor="white", lw=2, zorder=3)
for _, r in nights[drop].iterrows():
    ax.annotate("watch lost 7 h of motion data", (r.psg_se, r.err_tst), xytext=(10, -22), textcoords="offset points",
                color=INK, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlabel("Sleep efficiency measured in the sleep lab (%)")
ax.set_ylabel("Watch minus lab total sleep (minutes)")
ax.text(0.99, 0.97, "above the line: watch says you slept more", transform=ax.transAxes, ha="right", va="top", color=INK2, fontsize=8.5)
ax.text(0.01, 0.03, "below the line: watch says you slept less", transform=ax.transAxes, ha="left", va="bottom", color=INK2, fontsize=8.5)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.set_title(f"The worse the real night, the more the watch flatters it (Spearman r = {s['failure']['spearman_psg_se_vs_tst_error']})",
             loc="left", color=INK, fontsize=10.5)
plt.tight_layout(); plt.savefig("results/fig_poor_sleepers.png"); plt.close()

# ---------------------------------------------------------------- 3 hypnograms
ep["subject"] = ep.subject.astype(str); nights["subject"] = nights.subject.astype(str)
order = nights.sort_values("kappa")
picks = [("Hardest night", order.iloc[0].subject), ("Typical night", order.iloc[len(order) // 2].subject),
         ("Best night", order.iloc[-1].subject)]
lvl = {"wake": 2, "rem": 1, "nrem": 0}
fig, axes = plt.subplots(6, 1, figsize=(11, 7.2), sharex=True)
for i, (name, sid) in enumerate(picks):
    g = ep[ep.subject == sid].sort_values("epoch")
    hrs = g.epoch / 120
    shown = np.where(g.pred_wake == 1, "wake", np.where(g.pred3 == "rem", "rem", "nrem"))
    k = nights.set_index("subject").loc[sid, "kappa"]
    for j, (lab, series, color) in enumerate((("Sleep lab", g.label3, INK), ("Watch model", shown, BLUE))):
        a = axes[2 * i + j]
        a.step(hrs, [lvl[v] for v in series], where="post", color=color, lw=1.2)
        a.set_yticks([0, 1, 2]); a.set_yticklabels(["NREM", "REM", "Wake"], fontsize=7.5)
        a.set_ylim(-0.4, 2.4); a.grid(axis="y", color=GRID, lw=0.6)
        a.text(1.0, 0.5, lab, transform=a.transAxes, ha="left", va="center", color=color, fontsize=8.5)
        if j == 0:
            a.set_title(f"{name} (sleep/wake agreement, Cohen's kappa = {k:.2f})", loc="left", fontsize=9.5, color=INK)
axes[-1].set_xlabel("Hours since lights out")
plt.tight_layout(); plt.subplots_adjust(right=0.9); plt.savefig("results/fig_hypnograms.png"); plt.close()
print("figures written")
