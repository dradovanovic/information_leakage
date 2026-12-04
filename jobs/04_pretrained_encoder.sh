#!/bin/bash -l
# Shared pretrained start vs random start (day-patch Transformer).
# 20% of households form the public group: the shared start is pretrained on their weeks by
# masked-day reconstruction (no labels), and the student distils on their weeks as well.
# Conditions (run names):
#   random_full   random shared start, teacher fully fine-tuned (reference point)
#   masked_full   pretrained shared start, teacher fully fine-tuned
#   masked_last   pretrained shared start, only the last encoder block + attribute head trained
#   masked_head   pretrained shared start, frozen encoder, only the attribute head trained
# Extra control with pretraining: student_diff_pretrain (independently pretrained start).
#   sbatch --export=ALL,LABELS=Single jobs/04_pretrained_encoder.sh
#   options: CONDITIONS="random_full masked_full masked_last masked_head"  INPUT=public_load
#            LEVELS="level"  SEEDS=10  PRETRAIN_EPOCHS=10
#SBATCH --job-name=04_pretrained_encoder
#SBATCH --output=logs/04_pretrained_encoder/%x_%j.out
#SBATCH --error=logs/04_pretrained_encoder/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti
#SBATCH --time=5-00:00:00
source jobs/_common.sh "${STAGE_NAME:-04_pretrained_encoder}"
DATASET="${DATASET:-cer2011}"
LABELS="${LABELS:-Single Retired Employment_Status Electric_Cooking}"
INPUT="${INPUT:-public_load}"
for label in $LABELS; do
    for cond in ${CONDITIONS:-random_full masked_full masked_last masked_head}; do
        start="${cond%_*}"; train="${cond#*_}"
        pre=(--pretrain none); [ "$start" = masked ] && pre=(--pretrain masked --pretrain-epochs "${PRETRAIN_EPOCHS:-10}")
        for level in ${LEVELS:-level}; do
            name="daypatch_30min_${cond}_${INPUT}"; lv=()
            if [ "$level" = nolevel ]; then name="${name}_nolevel"; lv=(--remove-level); fi
            run_one "$DATASET" "$label" "$name" --arch daypatch --resolution native --seeds "${SEEDS:-10}" \
                --public-size 0.2 --n-noise 50000 --noise "$INPUT" --teacher-train "$train" "${pre[@]}" "${lv[@]}" \
                || echo "FAILED $DATASET $label $name"
        done
    done
done
python3 jobs/collect.py "$STAGE"
