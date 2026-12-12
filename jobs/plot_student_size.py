"""Leak against the size of the student (stage 10): one panel per attribute.

    python3 jobs/plot_student_size.py     -> results/figures/student_size.png, results/10_student_size/size_curve.csv

x: hidden units per layer of the student (teacher: 256). y: attack strength (Gini) on unseen households.
Lines: student from the sliced shared start with 95% CI over runs, teacher, the two controls
(fresh start of the same size, shuffled-label teacher) and the untrained sliced start.

Other stage / config (output then results/figures/student_size_<cfg>[_<stage suffix>].png and
results/<stage>/size_curve_<cfg>.csv; the csv column "hidden" holds the width or the depth):
    python3 jobs/plot_student_size.py --cfg wang_do0 --xlabel "Dense units of the student" \
        --teacher-label "Teacher (32 units)" --title-arch CNN
    python3 jobs/plot_student_size.py --cfg daypatch --xlabel "Encoder blocks of the student" \
        --teacher-label "Teacher (3 blocks)" --title-arch Transformer
    python3 jobs/plot_student_size.py --stage 10_student_size_next_day
"""
import argparse
import glob
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--stage", default="10_student_size", help="results stage folder, results/<stage>")
ap.add_argument("--cfg", default="mlp", help="config name = start of the run names (<cfg>_public_load_es_h<W> or _d<N>)")
ap.add_argument("--dataset", default="cer2011")
ap.add_argument("--xlabel", default=None, help="default: hidden units per layer (width runs) or encoder blocks (depth runs)")
ap.add_argument("--teacher-label", default=None, help="legend entry of the teacher line")
ap.add_argument("--title-arch", default=None, help="architecture name in the title (default: MLP for mlp, else --cfg)")
ap.add_argument("--out", default=None, help="figure file name inside results/figures")
args = ap.parse_args()
DEFAULT = args.stage == "10_student_size" and args.cfg == "mlp"
TAG = "" if DEFAULT else f"_{args.cfg}" + args.stage.replace("10_student_size", "", 1)
FIG = args.out or f"student_size{TAG}.png"
CSV = Path("results") / args.stage / ("size_curve.csv" if args.cfg == "mlp" else f"size_curve_{args.cfg}.csv")

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)
INK, SOFT, BG = "#14213D", "#5B6577", "#FBFAF7"
TEACHER, CONTROL, STUDENT = "#2B6CB0", "#A0A8B5", "#E07A1F"
LABEL = {"Retired": "Retired", "Employment_Status": "Employed", "Electric_Cooking": "Electric cooking",
         "Single": "Lives alone"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG})


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


rows, kinds = [], set()
for f in glob.glob(f"results/{args.stage}/{args.dataset}/*/*/runs.csv"):
    label, run = f.replace("\\", "/").split("/")[-3:-1]
    m = re.fullmatch(r"(.+)_public_load_es_([hd])(\d+)", run)
    if not m or label not in LABEL or m.group(1) != args.cfg:
        continue
    kinds.add(m.group(2))
    r = pd.read_csv(f)
    r = r[r.readout == "heldout_household"]
    p = r.pivot_table(index="seed", columns="model", values="gini")
    e = r.pivot_table(index="seed", columns="model", values="epochs_trained")
    for model in p.columns:
        row = {"cfg": m.group(1), "label": label, "hidden": int(m.group(3)), "model": model, "n": len(p),
               "gini": p[model].mean(), "ci": ci95(p[model])}
        if "student_start" in p and model.startswith("student_"):
            g = p[model] - p["student_start"]
            row.update(gain=g.mean(), gain_ci=ci95(g))
        if model in e:
            row["epochs"] = e[model].mean()
        rows.append(row)
if not rows:
    raise SystemExit(f"no runs {args.cfg}_public_load_es_h<W> / _d<N> in results/{args.stage}/{args.dataset}")
DEPTH = kinds == {"d"}  # depth sweep: linear x axis
d = pd.DataFrame(rows).sort_values(["label", "model", "hidden"])
d.to_csv(CSV, index=False)
print(d[d.model.isin(["teacher", "student_same_aux", "student_diff_aux", "student_same_shuffled"])]
      .round(3).to_string(index=False))

fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), sharey=True)
for ax, (label, title) in zip(axes, LABEL.items()):
    g = d[d.label == label]
    if g.empty:
        continue
    ax.axhline(g[g.model == "teacher"].gini.mean(), color=TEACHER, lw=2.5,
               label=args.teacher_label or ("Teacher (256 units)" if args.cfg == "mlp" else "Teacher (full size)"))
    ax.axhline(0, color=SOFT, lw=0.6)
    for ctrl, ls, lab in [("student_diff_aux", "--", "Control: fresh start, same size"),
                          ("student_same_shuffled", ":", "Control: shuffled labels"),
                          ("student_start", "-.", "Untrained sliced start")]:
        c = g[g.model == ctrl]
        ax.plot(c.hidden, c.gini, color=CONTROL, ls=ls, lw=1.6, marker="o", ms=3, label=lab)
    s = g[g.model == "student_same_aux"]
    ax.errorbar(s.hidden, s.gini, yerr=s.ci, color=STUDENT, lw=2.2, marker="o", ms=6, capsize=3,
                label="Student from the sliced shared start")
    if not DEPTH:
        ax.set_xscale("log", base=2)
    ticks = sorted(g.hidden.unique())
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xlabel(args.xlabel or ("Encoder blocks of the student" if DEPTH
                                  else "Hidden units per layer of the student"))
    ax.set_ylim(-0.3, 0.85)
axes[0].set_ylabel("Attack strength on unseen households (Gini)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.13))
ARCH = args.title_arch or ("MLP" if args.cfg == "mlp" else args.cfg)
fig.suptitle(f"Leak against the size of the student ({ARCH}, real public load, student trained to convergence)",
             x=0.05, ha="left", fontsize=15, weight="bold", y=1.02)
fig.savefig(OUT / FIG, dpi=200, bbox_inches="tight")
print("wrote", OUT / FIG)
