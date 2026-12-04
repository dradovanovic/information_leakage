# Cluster jobs (watson)

The code runs on watson in the conda env `py-3.11` through Slurm. Docker is used only on the
office PC for development. The project folder on watson is `~/Projects/information_leakage`.
It is a plain copy of this repo plus `data/`, not a git checkout.

## Workflow

1. Change code here, test locally (Docker).
2. `bash jobs/sync_to_watson.sh` copies all tracked files and `jobs/` to watson and writes
   `VERSION` (commit hash, `+local` if there are uncommitted changes, timestamp). It never touches
   `data/`, `results/` or `logs/` on the cluster.
3. On watson, from the project folder: `sbatch jobs/<NN>_<stage>.sh` (options via
   `--export=ALL,VAR=value`, see each script's header).
4. `python3 jobs/collect.py <stage>` writes `results/<stage>/overview.csv` (every job also does
   this when it finishes).

## Folder structure on watson

```
information_leakage/
  VERSION                         code version that was synced last
  data/                           input data (never written by jobs)
  jobs/
    _common.sh                    shared setup, dataset names, run_one helper
    00_smoke.sh                   synthetic smoke test, all architectures
    01_label_screening.sh         which labels can a teacher learn at all
    02_baseline_arch.sh           random shared init, one architecture per job, 20 seeds
    03_distill_inputs.sh          student inputs: gaussian, structured noise, real public load
    04_pretrained_encoder.sh      masked-pretrained shared start vs random start, teacher variants
    collect.py                    per-stage overview table
    archive/                      old scripts kept for reference
  logs/<stage>/<jobname>_<jobid>.out|.err
  results/
    index.csv                     one line per finished run: time, stage, dataset, label, run, job id, code version
    <stage>/
      overview.csv                one row per dataset/label/run (held-out households)
      <dataset>/<label>/<run>/    config.json, runs.csv, summary.csv, plots
```

- **Stage** = one experiment of the plan, numbered in the order it was run: `00_smoke`,
  `01_label_screening`, `02_baseline_arch`, `03_distill_inputs`, `04_pretrained_encoder`, ...
- **Dataset** = `cer2011`, `at2011`, `at2018` (mapping to the data files in `jobs/_common.sh`).
- **Run** = model and setting, e.g. `mlp_30min`, `wang_30min_do0`, `transformer_30min_nolevel`.
- A run whose `summary.csv` exists is skipped, so a job can be resubmitted after a crash.
  To redo a run, delete its folder first.
- Each run's `config.json` holds every argument, `index.csv` links it to the job and code version.
