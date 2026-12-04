#!/bin/bash -l
# Why did the leak drop with the frozen settings? Change one factor at a time from 06_headline
# (real public load, level kept, 10 seeds).
#   VARIANT=student_old   student lr 1e-3, batch 128 (the preliminary student step, ~8x more updates)
#   VARIANT=teacher_old   teacher lr 1e-3, batch 128 (the preliminary teacher)
#   VARIANT=student_e50   frozen settings, but 50 student epochs instead of 5
#   sbatch --export=ALL,CFG=daypatch,LABEL=Single,VARIANT=student_old jobs/07_diagnose.sh
#SBATCH --job-name=07_diagnose
#SBATCH --output=logs/07_diagnose/%x_%j.out
#SBATCH --error=logs/07_diagnose/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=3-00:00:00
source jobs/_common.sh "${STAGE_NAME:-07_diagnose}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?}"; LABEL="${LABEL:?}"; VARIANT="${VARIANT:?}"
case "$VARIANT" in
    student_old) EXTRA=(--student-lr 1e-3 --student-batch-size 128) ;;
    teacher_old) EXTRA=(--lr 1e-3 --batch-size 128) ;;
    student_e50) EXTRA=(--student-epochs 50) ;;
    *) echo "unknown VARIANT $VARIANT"; exit 1 ;;
esac
run_one "$DATASET" "$LABEL" "${CFG}_public_load_${VARIANT}" --config configs/distill.json --config "configs/$CFG.json" \
    --resolution native --public-size 0.2 --n-noise 50000 --noise public_load --seeds "${SEEDS:-10}" "${EXTRA[@]}" \
    || echo "FAILED $LABEL $VARIANT"
python3 jobs/collect.py "$STAGE"
