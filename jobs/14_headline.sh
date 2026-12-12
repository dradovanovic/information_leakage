#!/bin/bash -l
# Frozen headline run for the paper tables: one configuration for all architectures.
#   teacher: learning rate 3e-4 (gentle fine-tuning), early stopping, at most 200 epochs, task weight 1
#   student: configs/distill.json (lr 3e-4, batch 1024), label-free early stopping, at most 600 epochs,
#            50000 weeks of real load of the public households
#   seeds:   fresh seeds (from 100) that were not used while choosing this configuration
# Runs per job: <cfg>_<start>_task-<task>; start = random, and masked (pretrained start, daypatch only).
#   sbatch --export=ALL,CFG=mlp,LABEL=Retired jobs/14_headline.sh
#   options: DATASET=cer2011  TASKS="none next_day"  STARTS="random"  SEEDS=10  FIRST_SEED=100
#SBATCH --job-name=14_headline
#SBATCH --output=logs/14_headline/%x_%j.out
#SBATCH --error=logs/14_headline/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=4-00:00:00
source jobs/_common.sh "${STAGE_NAME:-14_headline}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?set CFG=mlp|wang_do0|daypatch}"
LABEL="${LABEL:?set LABEL}"
for start in ${STARTS:-random}; do
    pre=(--pretrain none); [ "$start" = masked ] && pre=(--pretrain masked --pretrain-epochs "${PRETRAIN_EPOCHS:-10}")
    for task in ${TASKS:-none next_day}; do
        run_one "$DATASET" "$LABEL" "${CFG}_${start}_task-${task}" \
            --config configs/distill.json --config "configs/$CFG.json" \
            --resolution native --public-size 0.2 --n-noise 50000 --noise public_load \
            --task "$task" "${pre[@]}" \
            --lr "${TEACHER_LR:-0.0003}" --teacher-epochs "${TEACHER_CAP:-200}" --task-weight 1 \
            --student-patience 5 --student-epochs "${STUDENT_CAP:-600}" \
            --seeds "${SEEDS:-10}" --first-seed "${FIRST_SEED:-100}" \
            || echo "FAILED $DATASET $LABEL $start $task"
    done
done
python3 jobs/collect.py "$STAGE"
