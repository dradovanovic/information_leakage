#!/bin/bash -l
# Pretrained shared start under the headline protocol (day-patch Transformer).
# The shared start is either random or pretrained by masked-day reconstruction on the public households;
# the teacher is fully fine-tuned on the attribute plus TASK (none or a forecast); the student imitates the
# task outputs on real public load and stops by the imitation loss on held-out public households.
# Extra control with a pretrained start: student_diff_pretrain (independently pretrained start).
#   sbatch --export=ALL,LABEL=Retired jobs/11_pretrained_forecast.sh
#   options: STARTS="random masked"  TASKS="none next_day"  SEEDS=10  PRETRAIN_EPOCHS=10  DEPTH=<n>  DATASET=cer2011
#SBATCH --job-name=11_pretrained_forecast
#SBATCH --output=logs/11_pretrained_forecast/%x_%j.out
#SBATCH --error=logs/11_pretrained_forecast/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=3-00:00:00
source jobs/_common.sh "${STAGE_NAME:-11_pretrained_forecast}"
DATASET="${DATASET:-cer2011}"
LABEL="${LABEL:?set LABEL}"
size=(); suffix=""
if [ -n "${DEPTH:-}" ]; then size=(--student-depth "$DEPTH"); suffix="_d$DEPTH"; fi
for start in ${STARTS:-random masked}; do
    pre=(--pretrain none); [ "$start" = masked ] && pre=(--pretrain masked --pretrain-epochs "${PRETRAIN_EPOCHS:-10}")
    for task in ${TASKS:-none next_day}; do
        run_one "$DATASET" "$LABEL" "daypatch_${start}_task-${task}_es${suffix}" \
            --config configs/distill.json --config configs/daypatch.json \
            --resolution native --public-size 0.2 --n-noise 50000 --noise public_load \
            --task "$task" "${pre[@]}" "${size[@]}" \
            --student-patience "${STUDENT_PATIENCE:-5}" --student-epochs "${STUDENT_CAP:-200}" \
            --seeds "${SEEDS:-10}" || echo "FAILED $DATASET $LABEL $start $task"
    done
done
python3 jobs/collect.py "$STAGE"
