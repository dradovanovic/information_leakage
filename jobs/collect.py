"""Collect all summary.csv of one stage into results/<stage>/overview.csv (held-out households).

    python3 jobs/collect.py 01_label_screening
"""
import sys
from pathlib import Path

import pandas as pd

stage = Path("results") / sys.argv[1]
rows = []
for f in sorted(stage.glob("*/*/*/summary.csv")):
    if not f.is_file():
        continue
    dataset, label, run = f.parts[-4:-1]
    s = pd.read_csv(f)
    s = s[s.readout == "heldout_household"]
    row = {"dataset": dataset, "label": label, "run": run, "n_runs": int(s.n_runs.max())}
    for model in ["baseline_level_only", "baseline_linear", "teacher", "student_same_aux",
                  "student_diff_aux", "student_diff_pretrain", "student_same_shuffled"]:
        m = s[s.model == model]
        if len(m):
            row[f"{model}_leakage"] = round(float(m.leakage_mean.iloc[0]), 3)
            row[f"{model}_gini"] = round(float(m.gini_mean.iloc[0]), 3)
            for extra in ["nmi", "nmi_binned"]:
                if f"{extra}_mean" in m:
                    row[f"{model}_{extra}"] = round(float(m[f"{extra}_mean"].iloc[0]), 3)
            if model == "teacher":
                row["teacher_leakage_ci95"] = round(float(m.leakage_ci95.iloc[0]), 3)
                row["teacher_mcc"] = round(float(m.mcc_mean.iloc[0]), 3)
    rows.append(row)
out = pd.DataFrame(rows)
if out.empty:
    sys.exit(f"no finished runs in {stage}")
out.to_csv(stage / "overview.csv", index=False)
cols = ["dataset", "label", "n_runs", "baseline_level_only_leakage", "baseline_linear_leakage",
        "teacher_leakage", "teacher_leakage_ci95", "teacher_gini", "student_same_aux_leakage",
        "student_same_aux_gini", "student_same_aux_nmi_binned", "student_diff_aux_leakage"]
print(out[["run"] + [c for c in cols if c in out.columns]].sort_values(["run", "teacher_leakage"], ascending=[True, False]).to_string(index=False))
