"""Pick teacher lr and batch size per architecture from stage 05_teacher_grid.

Rule: lowest teacher validation loss, averaged over seeds and labels (each label weighted equally).
Writes results/<stage>/selection.csv and results/<stage>/<arch>.json (copy the json into configs/).

    python3 jobs/select_teacher_config.py 05_teacher_grid
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

stage = Path("results") / (sys.argv[1] if len(sys.argv) > 1 else "05_teacher_grid")
rows = []
for f in sorted(stage.glob("*/*/*/summary.csv")):
    dataset, label, run = f.parts[-4:-1]
    m = re.fullmatch(r"(.+)_lr([0-9.e-]+)_bs(\d+)", run)
    if not m:
        continue
    s = pd.read_csv(f)
    t = s[(s.model == "teacher") & (s.readout == "heldout_household")]
    if t.empty or "val_loss_mean" not in t:
        continue
    t = t.iloc[0]
    rows.append({"dataset": dataset, "arch": m.group(1), "lr": float(m.group(2)), "batch_size": int(m.group(3)),
                 "label": label, "val_loss": t.val_loss_mean, "epochs": t.get("epochs_trained_mean"),
                 "n_runs": int(t.n_runs)})
df = pd.DataFrame(rows)
if df.empty:
    sys.exit(f"no finished grid runs in {stage}")
grid = (df.groupby(["dataset", "arch", "lr", "batch_size"])
          .agg(val_loss=("val_loss", "mean"), epochs=("epochs", "mean"), labels=("label", "nunique"))
          .reset_index())
grid["chosen"] = False
for (ds, arch), g in grid.groupby(["dataset", "arch"]):
    full = g[g.labels == g.labels.max()]
    best = full.val_loss.idxmin()
    grid.loc[best, "chosen"] = True
    cfg = {"lr": float(grid.loc[best, "lr"]), "batch_size": int(grid.loc[best, "batch_size"])}
    (stage / f"{arch}.json").write_text(json.dumps(cfg, indent=2) + "\n")
grid.to_csv(stage / "selection.csv", index=False)
df.to_csv(stage / "grid_per_label.csv", index=False)
print(grid.sort_values(["arch", "val_loss"]).to_string(index=False))
