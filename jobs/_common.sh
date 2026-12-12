# Shared setup for all Slurm jobs. Source it from a job script:  source jobs/_common.sh <stage>
# Layout (all relative to the project folder on watson):
#   jobs/                                   job scripts, one per experiment stage
#   logs/<stage>/<jobname>_<jobid>.out|err  Slurm output
#   results/<stage>/<dataset>/<label>/<run>/  config.json, runs.csv, summary.csv, plots
#   results/index.csv                       one line per finished run (stage, dataset, label, run, job, code version)
set -euo pipefail
STAGE="$1"
source /home2/dradovanovic/miniconda3/bin/activate py-3.11
cd "${SLURM_SUBMIT_DIR:-$PWD}"
CODE_VERSION="$(cat VERSION 2>/dev/null || echo unknown)"
mkdir -p "results/$STAGE"
[ -f results/index.csv ] || echo "finished,stage,dataset,label,run,slurm_job,code_version" > results/index.csv
echo "Stage $STAGE | job ${SLURM_JOB_ID:-local} | code $CODE_VERSION | $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# dataset name -> load file and label file inside data/
dataset_files() {
    case "$1" in
        cer2011) LOAD=cer_weekly_structure_2011.h5; CAT=cer_filtered_categorical_2011.h5 ;;
        at2011)  LOAD=weekly_structure_2011.h5;     CAT=filtered_categorical_2011.h5 ;;
        at2018)  LOAD=weekly_structure_2018.h5;     CAT=filtered_categorical_2018.h5 ;;
        *) echo "unknown dataset $1" >&2; return 1 ;;
    esac
}

# run_one <dataset> <label> <run-name> [extra run_leakage.py arguments...]
# Skips a run whose summary.csv already exists, so a job can be resubmitted safely.
# Optional environment: EXTRA_ARGS (appended to the arguments) and RUN_SUFFIX (appended to the run name).
run_one() {
    local dataset="$1" label="$2" run="$3${RUN_SUFFIX:-}"; shift 3
    local out="results/$STAGE/$dataset/$label"
    if [ -f "$out/$run/summary.csv" ]; then echo "skip $out/$run (done)"; return 0; fi
    dataset_files "$dataset"
    echo "=== $out/$run"
    python3 run_leakage.py --load-data "$LOAD" --categorical "$CAT" --label "$label" \
        --device cuda --out "$out" --name "$run" "$@" ${EXTRA_ARGS:-}
    echo "$(date +%F_%T),$STAGE,$dataset,$label,$run,${SLURM_JOB_ID:-local},$CODE_VERSION" >> results/index.csv
}
