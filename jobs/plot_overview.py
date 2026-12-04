"""Overview figures of the leakage results for presentations (non-expert audience).

    python3 jobs/export_results.py      # writes results/all_heldout.csv
    python3 jobs/plot_overview.py       # writes results/figures/*.png

All numbers are held-out households (never seen in training), CER 2011, 30-minute weeks.
Attack strength is the Gini coefficient 2*AUC-1 of the model's attribute output:
0 = coin flip, 1 = perfect ranking of households. It does not depend on a decision threshold.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)
d = pd.read_csv("results/all_heldout.csv")
d = d[d.dataset == "cer2011"]

INK, SOFT, BG = "#14213D", "#5B6577", "#FBFAF7"
TEACHER, STUDENT, CONTROL, BASE = "#2B6CB0", "#E07A1F", "#A0A8B5", "#6B8F71"
ARCH = {"mlp_30min": ("MLP", "#2B6CB0"), "wang_30min": ("CNN (dropout 0.5)", "#9F7AEA"),
        "wang_30min_do0": ("CNN (no dropout)", "#E07A1F"), "daypatch_30min": ("Transformer", "#2F855A")}
LABEL = {"Single": "Lives alone", "Family_Home": "Family home", "Retired": "Retired",
         "Employment_Status": "Employed", "Age_Person": "Age of occupant", "Age_House": "Age of house",
         "Electric_Cooking": "Electric cooking", "Social_Class": "Social class",
         "Income_Group": "Income group", "Gender": "Gender"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": SOFT,
                     "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG,
                     "axes.facecolor": BG, "savefig.facecolor": BG})


def get(stage, run, model, label=None):
    m = d[(d.stage == stage) & (d.run == run) & (d.model == model)]
    if label is not None:
        m = m[m.label == label]
    return m


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# 1. Student vs teacher, every architecture and label (stage 02, Gaussian noise inputs)
fig, ax = plt.subplots(figsize=(8, 7.2))
ax.plot([0, 0.85], [0, 0.85], color=SOFT, lw=1, ls="--")
ax.text(0.83, 0.77, "student = teacher", color=SOFT, fontsize=11, ha="right", va="bottom", rotation=38)
for run in ARCH:
    t = get("02_baseline_arch", run, "teacher").set_index("label").gini_mean
    for i, m in enumerate(["student_diff_aux", "student_same_shuffled"]):
        c = get("02_baseline_arch", run, m).set_index("label").gini_mean
        ix = t.index.intersection(c.index)
        ax.scatter(t[ix], c[ix], s=28, color=CONTROL, zorder=2,
                   label="Controls (different start,\nshuffled labels)" if (run == "mlp_30min" and i == 0) else None)
for run, (name, col) in ARCH.items():
    t = get("02_baseline_arch", run, "teacher").set_index("label").gini_mean
    s = get("02_baseline_arch", run, "student_same_aux").set_index("label").gini_mean
    ix = t.index.intersection(s.index)
    ax.scatter(t[ix], s[ix], s=70, color=col, label=name, edgecolor="white", lw=0.8, zorder=3)
ctrl = d[(d.stage == "02_baseline_arch") & d.model.isin(["student_diff_aux", "student_same_shuffled"])
         & d.run.isin(list(ARCH))]
ax.set_xlim(0, 0.85)
ax.set_ylim(-0.3, 0.85)
ax.axhline(0, color=SOFT, lw=0.6)
ax.set_xlabel("Teacher: attack strength (Gini), trained on the labels")
ax.set_ylabel("Student: attack strength (Gini), never saw a label")
ax.set_title("The student recovers what the teacher learned", loc="left", fontsize=15, weight="bold")
ax.legend(frameon=False, loc="upper left", fontsize=11.5)
print("control range", round(ctrl.gini_mean.min(), 2), round(ctrl.gini_mean.max(), 2))
save(fig, "fig1_student_vs_teacher")

# 2. Per label, MLP (20 seeds): teacher, student, control, consumption-level baseline
labs = (get("02_baseline_arch", "mlp_30min", "teacher").set_index("label").gini_mean
        .sort_values(ascending=True))
models = [("baseline_level_only", "Average consumption only", BASE),
          ("student_diff_aux", "Control: student with a different start", CONTROL),
          ("student_same_aux", "Student: same start, never saw a label", STUDENT),
          ("teacher", "Teacher: trained on the labels", TEACHER)]
fig, ax = plt.subplots(figsize=(10, 7.5))
y = np.arange(len(labs))
h = 0.2
for i, (m, name, col) in enumerate(models):
    g = get("02_baseline_arch", "mlp_30min", m).set_index("label").reindex(labs.index)
    ax.barh(y + (i - 1.5) * h, g.gini_mean, h, xerr=g.gini_ci95, color=col, label=name,
            error_kw=dict(ecolor=SOFT, lw=0.8, capsize=2))
ax.set_yticks(y)
ax.set_yticklabels([LABEL.get(l, l) for l in labs.index])
ax.axvline(0, color=SOFT, lw=0.8)
ax.set_xlabel("Attack strength on unseen households (Gini; 0 = guessing, 1 = perfect)")
ax.set_title("MLP, 20 runs per bar, 95% confidence intervals", loc="left", fontsize=14, weight="bold")
handles, names = ax.get_legend_handles_labels()
ax.legend(handles[::-1], names[::-1], frameon=False, loc="lower right", fontsize=11)
save(fig, "fig2_labels_mlp")

# 3. Transfer share: student Gini / teacher Gini, architecture x student input (stage 03, 4 labels)
inputs = [("gaussian", "Random\nnoise"), ("structured", "Load-like\nnoise"),
          ("public_load", "Real load of\nother households")]
rows = [("mlp_30min", "MLP"), ("wang_30min", "CNN (dropout 0.5)"), ("wang_30min_do0", "CNN (no dropout)"),
        ("daypatch_30min", "Transformer")]
mat = np.full((len(rows), len(inputs)), np.nan)
for i, (r, _) in enumerate(rows):
    for j, (inp, _) in enumerate(inputs):
        run = f"{r}_{inp}"
        t = get("03_distill_inputs", run, "teacher").set_index("label").gini_mean
        s = get("03_distill_inputs", run, "student_same_aux").set_index("label").gini_mean
        ix = t.index.intersection(s.index)
        if len(ix):
            mat[i, j] = (s[ix] / t[ix]).mean()
fig, ax = plt.subplots(figsize=(10, 5.6))
im = ax.imshow(mat, cmap="Oranges", vmin=0, vmax=1, aspect="auto")
for i in range(len(rows)):
    for j in range(len(inputs)):
        v = mat[i, j]
        ax.text(j, i, "not run" if np.isnan(v) else f"{v:.0%}", ha="center", va="center", fontsize=15,
                color=SOFT if np.isnan(v) else ("white" if v > 0.6 else INK), weight="bold")
ax.set_xticks(range(len(inputs)))
ax.set_xticklabels([n for _, n in inputs])
ax.xaxis.tick_top()
ax.set_xlabel("What the student is shown during distillation", labelpad=10)
ax.xaxis.set_label_position("top")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels([n for _, n in rows])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Share of the teacher's knowledge the student recovers\n(mean over 4 attributes, 10 runs each)",
             loc="left", fontsize=14, weight="bold")
save(fig, "fig3_transfer_share")

# 4. Pretrained shared start (stage 04): how much of the network the teacher fine-tunes
variants = [("random_full", "random start\nall layers"), ("masked_full", "pretrained\nall layers"),
            ("masked_last", "pretrained\nlast block"), ("masked_head", "pretrained\noutput layer")]
plabs = ["Single", "Retired"]
fig, axes = plt.subplots(1, len(plabs), figsize=(12, 5.2), sharey=True)
for ax, lab in zip(axes, plabs):
    x = np.arange(len(variants))
    for k, (v, _) in enumerate(variants):
        run = f"daypatch_30min_{v}_public_load"
        t, s = get("04_pretrained_encoder", run, "teacher", lab), get("04_pretrained_encoder", run, "student_same_aux", lab)
        if s.empty:
            continue
        ax.bar(k, s.gini_mean.iloc[0], 0.6, zorder=2, yerr=s.gini_ci95.iloc[0], color=STUDENT,
               error_kw=dict(ecolor=SOFT, lw=0.8, capsize=3), label="Student" if k == 0 else None)
        ax.scatter(k, t.gini_mean.iloc[0], marker="_", s=900, lw=3, color=TEACHER, zorder=3,
                   label="Teacher" if k == 0 else None)
    ax.axhspan(-0.2, 0.2, color=CONTROL, alpha=0.18, lw=0, zorder=0)
    ax.text(3.45, -0.17, "range of controls", ha="right", color=SOFT, fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in variants], fontsize=11.5)
    ax.set_title(LABEL[lab], loc="left", weight="bold")
    ax.set_ylim(-0.2, 0.85)
axes[0].set_ylabel("Attack strength (Gini)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2)
fig.suptitle("Which layers the teacher fine-tunes decides the leak (Transformer, 10 runs)",
             x=0.06, ha="left", fontsize=14, weight="bold", y=1.03)
save(fig, "fig4_pretrained")
