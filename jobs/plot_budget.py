"""Budget curves: one figure per attribute, one panel per model (stage 08 plus 5 epochs from stage 06).

    python3 jobs/plot_budget.py        -> results/figures/budget_<label>.png

x: student epochs (log scale). y: attack strength (Gini) on unseen households.
Lines: student from the shared start for both student learning rates, with 95% CI over runs;
teacher (mean over all runs of the panel); controls (student with a different start, student of a
shuffled-label teacher) as grey lines.
"""
import glob
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)
INK, SOFT, BG = "#14213D", "#5B6577", "#FBFAF7"
TEACHER, CONTROL = "#2B6CB0", "#A0A8B5"
LR_COL = {"3e-4": "#E07A1F", "1e-3": "#8C3B0A"}
MODELS = [("mlp", "MLP"), ("wang", "CNN (dropout 0.5)"), ("wang_do0", "CNN (no dropout)"),
          ("daypatch", "Transformer")]
LABEL = {"Single": "Lives alone", "Retired": "Retired", "Employment_Status": "Employed",
         "Electric_Cooking": "Electric cooking"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG})


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


rows = []
files = (glob.glob("results/08_student_budget/cer2011/*/*/runs.csv")
         + glob.glob("results/06_headline/cer2011/*/*_public_load/runs.csv"))
for f in files:
    label, run = f.split("/")[-3:-1]
    m = re.fullmatch(r"(.+)_public_load(?:_slr([0-9e.-]+)_e(\d+))?", run)
    if not m or label not in LABEL:
        continue
    r = pd.read_csv(f)
    r = r[r.readout == "heldout_household"]
    p = r.pivot_table(index="seed", columns="model", values="gini")
    for model in ["teacher", "student_same_aux", "student_diff_aux", "student_same_shuffled"]:
        rows.append({"cfg": m.group(1), "label": label, "slr": m.group(2) or "3e-4", "epochs": int(m.group(3) or 5),
                     "model": model, "mean": p[model].mean(), "ci": ci95(p[model]), "n": len(p)})
d = pd.DataFrame(rows)
d.to_csv("results/08_student_budget/budget_curve_long.csv", index=False)

for label, title in LABEL.items():
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
    for ax, (cfg, name) in zip(axes, MODELS):
        g = d[(d.cfg == cfg) & (d.label == label)]
        t = g[g.model == "teacher"]["mean"].mean()
        ax.axhline(t, color=TEACHER, lw=2.5, label="Teacher")
        ax.axhline(0, color=SOFT, lw=0.6)
        for ctrl, ls, lab in [("student_diff_aux", "--", "Control: different start"),
                              ("student_same_shuffled", ":", "Control: shuffled labels")]:
            c = g[(g.model == ctrl) & (g.slr == "3e-4")].sort_values("epochs")
            ax.plot(c.epochs, c["mean"], color=CONTROL, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
        for slr, col in LR_COL.items():
            s = g[(g.model == "student_same_aux") & (g.slr == slr)].sort_values("epochs")
            ax.errorbar(s.epochs, s["mean"], yerr=s["ci"], color=col, lw=2.2, marker="o", ms=6, capsize=3,
                        label=f"Student, learning rate {slr}")
        ax.set_xscale("log")
        ax.set_xticks([5, 20, 50, 100])
        ax.set_xticklabels(["5", "20", "50", "100"])
        ax.minorticks_off()
        ax.set_title(name, loc="left", weight="bold")
        ax.set_xlabel("Student epochs")
        ax.set_ylim(-0.3, 0.85)
    axes[0].set_ylabel("Attack strength on unseen households (Gini)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.13))
    fig.suptitle(f"{title}: leak against the student's training time (real public load as input)",
                 x=0.05, ha="left", fontsize=15, weight="bold", y=1.02)
    fig.savefig(OUT / f"budget_{label}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"budget_{label}.png")
