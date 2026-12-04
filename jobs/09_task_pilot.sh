#!/bin/bash -l
# Pilot: student early stopping and a benign second task for the teacher.
# The teacher's aux outputs are trained on TASK (none = untrained, as before); the student is distilled
# from them on real public load and stops when its imitation loss on held-out public households has
# not improved for STUDENT_PATIENCE epochs (STUDENT_CAP = upper limit).
#   sbatch --export=ALL,CFG=mlp,LABEL=Retired jobs/09_task_pilot.sh
#   options: TASKS="none season Floor_Area Number_Appliances"  SEEDS=5  DATASET=cer2011
#SBATCH --job-name=09_task_pilot
#SBATCH --output=logs/09_task_pilot/%x_%j.out
#SBATCH --error=logs/09_task_pilot/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=2-00:00:00
source jobs/_common.sh "${STAGE_NAME:-09_task_pilot}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?set CFG=mlp|wang|wang_do0|daypatch}"
LABEL="${LABEL:?set LABEL}"
for task in ${TASKS:-none season Floor_Area Number_Appliances}; do
    run_one "$DATASET" "$LABEL" "${CFG}_public_load_task-${task}_es${SUFFIX:-}" \
        --config configs/distill.json --config "configs/$CFG.json" \
        --resolution native --public-size 0.2 --n-noise 50000 --noise public_load \
        --task "$task" --task-weight "${TASK_WEIGHT:-1}" --student-min-improve "${MIN_IMPROVE:-0}" --student-patience "${STUDENT_PATIENCE:-5}" --student-epochs "${STUDENT_CAP:-200}" \
        --seeds "${SEEDS:-5}" || echo "FAILED $DATASET $LABEL $task"
done
python3 jobs/collect.py "$STAGE"
