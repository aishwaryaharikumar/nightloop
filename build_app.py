"""Build the static web app (docs/index.html) from evaluation outputs.

Everything shown in the app comes from leave-one-person-out predictions, so a
member's report is produced by a model that never saw that member.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ep = pd.read_csv("results/epoch_predictions.csv")
nights = pd.read_csv("results/night_level.csv")
summary = json.load(open("results/summary.json"))
trust = json.load(open("results/trust_signals.json"))
sw = pd.read_csv("results/sleep_wake_metrics.csv", index_col=0)
ep["subject"] = ep.subject.astype(str)
nights["subject"] = nights.subject.astype(str)

CODE = {"nrem": 0, "rem": 1, "wake": 2}
ep["shown"] = np.where(ep.pred_wake == 1, "wake", np.where(ep.pred3 == "rem", "rem", "nrem"))
shown_kappa = cohen_kappa_score(ep.label3, ep.shown)
shown_rem_recall = float(((ep.label3 == "rem") & (ep.shown == "rem")).sum() / (ep.label3 == "rem").sum())

q10, q90 = np.percentile(nights.err_tst, [10, 90])
waso_t1, waso_t2 = np.percentile(nights.model_waso, [33, 67])


def hm(minutes):
    minutes = int(round(minutes))
    return f"{minutes // 60} h {minutes % 60:02d} m"


def hr_dip(g):
    asleep = g[g.pred_wake == 0]
    if len(asleep) < 120:
        return None
    hr = asleep.hr.rolling(60, min_periods=30).mean()
    base = asleep.hr.iloc[:120].mean()
    low = hr.min()
    return round(100 * (base - low) / base, 1)


members = []
for i, (sid, g) in enumerate(ep.sort_values("epoch").groupby("subject")):
    n = nights.set_index("subject").loc[sid]
    cov = float(g.motion_coverage.mean())
    dip = hr_dip(g)
    lo, hi = n.model_tst - q90, n.model_tst - q10
    onset = "quickly" if n.model_sol < 15 else ("within about half an hour" if n.model_sol <= 30 else "slowly")
    hours = len(g) / 120
    rest = "settled" if n.model_waso < waso_t1 else ("some wake-ups" if n.model_waso < waso_t2 else "restless")
    flags, note, action, priority = [], [], "Send weekly summary", 5
    if cov < 0.5:
        flags.append("Data gap")
        action, priority = "Device check: charging and fit", 1
        note.append(f"Your watch only recorded motion for {cov:.0%} of the night, so we're not showing a sleep score "
                    "for this night. Check that it's charged and snug on your wrist before bed.")
    else:
        if hours < 6:
            flags.append(f"Partial night ({hours:.1f} h)")
            action, priority = "Data check: recording ended early", 1
            note.append(f"We only have {hours:.1f} hours of this night, so treat these numbers as partial.")
        note.append(f"You slept about {hm(n.model_tst)} (likely between {hm(lo)} and {hm(hi)}).")
        note.append(f"You fell asleep {onset}, and your night looked {rest}.")
        if dip is not None:
            note.append(f"Your heart rate settled {dip:.0f}% below where it started, a sign your body wound down.")
        if priority == 1:
            pass
        elif hi < 6 * 60:
            flags.append("Short sleep")
            action, priority = "Coach outreach: sleep window", 2
            note.append("Coach tip: let's look at your bedtime window together this week.")
        elif n.model_sol > 30:
            flags.append("Slow to fall asleep")
            action, priority = "Coach tip: wind-down routine", 3
            note.append("Coach tip: try a 30-minute screen-free wind-down tonight.")
        elif rest == "restless":
            flags.append("Restless night")
            action, priority = "Coach tip: room and caffeine check", 3
            note.append("Coach tip: a cooler room and no caffeine after 2 pm often help.")
        if dip is not None and dip < 5 and priority > 1:
            flags.append("Small HR dip")
            priority = min(priority, 4)
            if action == "Send weekly summary":
                action = "Review in weekly clinician huddle"
    members.append({
        "id": f"M{i + 1:02d}", "source_id": sid, "hours": round(len(g) / 120, 1), "coverage": round(cov, 2),
        "tst": round(float(n.model_tst)), "tst_lo": round(float(lo)), "tst_hi": round(float(hi)),
        "sol": round(float(n.model_sol)), "onset": onset, "rest": rest, "hr_dip": dip, "flags": flags, "action": action,
        "priority": priority, "note": " ".join(note),
        "lab": {"tst": round(float(n.psg_tst)), "sol": round(float(n.psg_sol)), "waso": round(float(n.psg_waso)),
                "se": round(float(n.psg_se), 1)},
        "kappa": None if pd.isna(n.kappa) else round(float(n.kappa), 2),
        "psg": "".join(str(CODE[v]) for v in g.label3), "mdl": "".join(str(CODE[v]) for v in g.shown),
        "hr": [None if pd.isna(v) else int(round(v)) for v in g.hr.iloc[::4]],
    })

app = {
    "members": members,
    "model": {
        "scoreboard": [{"name": k, **{c: round(float(v), 3) for c, v in r.items() if not pd.isna(v)}} for k, r in sw.iterrows()],
        "night": summary["night_agreement"], "failure": summary["failure"], "trust": trust,
        "shown_kappa": round(float(shown_kappa), 3), "shown_rem_recall": round(shown_rem_recall, 3),
        "per_night_kappa": summary["per_night_kappa"], "dataset": summary["dataset"],
        "range_q": [round(float(q10), 1), round(float(q90), 1)],
    },
}
summary["shown_staging"] = {"kappa": app["model"]["shown_kappa"], "rem_recall": app["model"]["shown_rem_recall"]}
json.dump(summary, open("results/summary.json", "w"), indent=2, default=float)
tpl = open("app/template.html").read()
open("docs/index.html", "w").write(tpl.replace("/*__DATA__*/null", json.dumps(app, separators=(",", ":"))))
pr = pd.DataFrame(members)
print(pr.groupby("action").size().sort_values(ascending=False))
print("shown 3-class kappa", round(shown_kappa, 3), "rem recall", round(shown_rem_recall, 3), "range q", q10, q90)
