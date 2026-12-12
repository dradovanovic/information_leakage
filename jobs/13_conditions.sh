#!/bin/bash -l
# Conditions and limits of the leak (tests of Brockers et al. 2026 on our data, and mitigations).
# Headline protocol as in 09/10/12: real public load, student early stopping, head diagnostics in every run.
# MODE selects the sweep; every condition is one run named <cfg>_task-<task>_<tag>_es:
#   perturb     noise on the student's attribute (real) or task (aux) head before distillation
#   round       the released forecast is rounded (standardised units) before the student sees it
#   noise       Gaussian noise (standard deviation in standardised units) on the released forecast
#   latent      mlp: hidden units per layer of teacher and student
#   taskweight  weight of the task loss of the teacher
#   mitig       the student's attribute head is drawn fresh, body and task head shared
#   studentlr   student trained with the teacher's learning rate and batch size (as before 1 Dec)
#   teacherlr   learning rate of the teacher (how far it drifts from the start; Zhang & Chen 2026: inverted U)
#   brockers    heads-only against full sharing for pairs latent size : number of task outputs (mlp)
#   probe       few-label linear probe on the last hidden layer, full sharing against a fresh attribute head
#   sbatch --export=ALL,MODE=perturb,CFG=mlp,LABEL=Retired jobs/13_conditions.sh
#   options: TASKS="none next_day"  VALUES="..."  SEEDS=10  DATASET=cer2011
#SBATCH --job-name=13_conditions
#SBATCH --output=logs/13_conditions/%x_%j.out
#SBATCH --error=logs/13_conditions/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=4-00:00:00
source jobs/_common.sh "${STAGE_NAME:-13_conditions}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?set CFG=mlp|wang_do0|daypatch}"
LABEL="${LABEL:?set LABEL}"
MODE="${MODE:?set MODE}"

one() {  # one <task> <tag> [extra arguments]
    local task="$1" tag="$2"; shift 2
    run_one "$DATASET" "$LABEL" "${CFG}_task-${task}_${tag}_es" \
        --config configs/distill.json --config "configs/$CFG.json" \
        --resolution native --public-size 0.2 --n-noise 50000 --noise public_load --task "$task" \
        --student-patience "${STUDENT_PATIENCE:-5}" --student-epochs "${STUDENT_CAP:-200}" \
        --seeds "${SEEDS:-10}" "$@" || echo "FAILED $DATASET $LABEL $task $tag"
}

case "$MODE" in
    perturb)
        for task in ${TASKS:-none next_day}; do for head in real aux; do for v in ${VALUES:-0.1 0.3 1 3}; do
            one "$task" "perturb-${head}-${v}" --perturb-head "$head" --perturb-scale "$v"
        done; done; done ;;
    round)
        for task in ${TASKS:-next_day}; do for v in ${VALUES:-0.25 0.5 1 2}; do
            one "$task" "round-${v}" --round-aux "$v"
        done; done ;;
    noise)
        for task in ${TASKS:-next_day}; do for v in ${VALUES:-0.3 1 3 10}; do
            one "$task" "noise-${v}" --noise-aux "$v"
        done; done ;;
    latent)
        for task in ${TASKS:-none next_day}; do for v in ${VALUES:-32 64 128 512 1024 2048 4096}; do
            one "$task" "latent-${v}" --hidden "$v"
        done; done ;;
    taskweight)
        for task in ${TASKS:-next_day}; do for v in ${VALUES:-0.03 0.1 0.3 3}; do
            one "$task" "tw-${v}" --task-weight "$v"
        done; done ;;
    mitig)
        for task in ${TASKS:-none next_day}; do
            one "$task" "share-body_aux" --share body_aux
        done ;;
    studentlr)
        lr=$(python3 -c "import json;print(json.load(open('configs/$CFG.json'))['lr'])")
        bs=$(python3 -c "import json;print(json.load(open('configs/$CFG.json'))['batch_size'])")
        for task in ${TASKS:-none next_day}; do
            one "$task" "studentlr-${lr}-bs${bs}" --student-lr "$lr" --student-batch-size "$bs"
        done ;;
    teacherlr)
        for task in ${TASKS:-none next_day}; do for v in ${VALUES:-0.0003 0.001}; do
            one "$task" "teacherlr-${v}" --lr "$v"
        done; done ;;
    brockers)
        # do compatible heads suffice (Brockers et al.)? heads-only against full sharing, for pairs
        # <latent size>:<number of task outputs>; their argument needs outputs >= latent size
        for task in ${TASKS:-none}; do for v in ${VALUES:-32:3 32:32 32:128 64:256 256:3 256:256 256:1024}; do
            for sh in ${SHARES:-heads all}; do
                one "$task" "share-${sh}_h-${v%%:*}_aux-${v##*:}" --share "$sh" --hidden "${v%%:*}" --aux-logits "${v##*:}"
            done
        done; done ;;
    probe)
        # few-label attack on the last hidden representation (10, 30, 100 labelled households)
        for task in ${TASKS:-none next_day}; do for sh in ${SHARES:-all body_aux}; do
            one "$task" "probe_share-${sh}" --share "$sh" --probe-households "${VALUES:-10,30,100}"
        done; done ;;
    *) echo "unknown MODE $MODE" >&2; exit 1 ;;
esac
python3 jobs/collect.py "$STAGE"
