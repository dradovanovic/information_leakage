#!/bin/bash -l
# Teacher hyperparameter grid, teachers only: learning rate x batch size per architecture.
# Selection rule (fixed before looking at any result): lowest mean teacher validation loss over
# seeds and labels; no student and no test households are used. See configs/README.md.
#   sbatch --export=ALL,ARCH=mlp jobs/05_teacher_grid.sh
#   sbatch --export=ALL,ARCH=wang,DROPOUT=0 jobs/05_teacher_grid.sh
#   options: LABELS="Single Retired"  SEEDS=3  LRS="3e-4 1e-3 3e-3"  BATCHES="128 1024"  DATASET=cer2011
#SBATCH --job-name=05_teacher_grid
#SBATCH --output=logs/05_teacher_grid/%x_%j.out
#SBATCH --error=logs/05_teacher_grid/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p a6000
#SBATCH --time=2-00:00:00
source jobs/_common.sh "${STAGE_NAME:-05_teacher_grid}"
DATASET="${DATASET:-cer2011}"
ARCH="${ARCH:?set ARCH=mlp|wang|daypatch}"
RUN="${ARCH}_30min"; EXTRA=()
if [ -n "${DROPOUT:-}" ]; then RUN="${RUN}_do${DROPOUT}"; EXTRA+=(--dropout "$DROPOUT"); fi
for label in ${LABELS:-Single Retired}; do
    for lr in ${LRS:-3e-4 1e-3 3e-3}; do
        for bs in ${BATCHES:-128 1024}; do
            run_one "$DATASET" "$label" "${RUN}_lr${lr}_bs${bs}" --arch "$ARCH" --resolution native \
                --seeds "${SEEDS:-3}" --lr "$lr" --batch-size "$bs" --teacher-only "${EXTRA[@]}" \
                || echo "FAILED $DATASET $label ${RUN}_lr${lr}_bs${bs}"
        done
    done
done
python3 jobs/select_teacher_config.py "$STAGE"
