"""Export every finished run's held-out-household summary into one long table.

    python3 jobs/export_results.py            -> results/all_heldout.csv
One row per stage / dataset / label / run / model with mean and 95% CI of leakage, gini and nmi_binned.
"""
from pathlib import Path

import pandas as pd

rows = []
for f in sorted(Path("results").glob("*/*/*/*/summary.csv")):
    stage, dataset, label, run = f.parts[-5:-1]
    s = pd.read_csv(f)
    s = s[s.readout == "heldout_household"]
    for _, r in s.iterrows():
        row = {"stage": stage, "dataset": dataset, "label": label, "run": run, "model": r.model,
               "n_runs": int(r.n_runs)}
        for m in ["leakage", "gini", "nmi_binned", "val_loss", "epochs_trained"]:
            for suf in ["mean", "ci95"]:
                if f"{m}_{suf}" in s:
                    row[f"{m}_{suf}"] = r[f"{m}_{suf}"]
        rows.append(row)
out = pd.DataFrame(rows)
out.to_csv("results/all_heldout.csv", index=False)
print(f"{len(out)} rows, stages: {sorted(out.stage.unique())}")
