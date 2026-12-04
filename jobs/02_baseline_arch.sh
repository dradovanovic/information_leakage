#!/bin/bash -l
# Baseline: random shared initialisation, supervised teacher, student on Gaussian noise.
# One architecture per job, all labels, with and without consumption level, 20 seeds.
#   sbatch --export=ALL,ARCH=mlp jobs/02_baseline_arch.sh
#   sbatch --export=ALL,ARCH=wang,DROPOUT=0 jobs/02_baseline_arch.sh
#   options: LABELS="Single Retired"  SEEDS=20  LEVELS="level nolevel"  MAX_WEEKS=  DATASET=cer2011
#SBATCH --job-name=02_baseline_arch
#SBATCH --output=logs/02_baseline_arch/%x_%j.out
#SBATCH --error=logs/02_baseline_arch/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti
#SBATCH --time=5-00:00:00
source jobs/_common.sh "${STAGE_NAME:-02_baseline_arch}"
DATASET="${DATASET:-cer2011}"
ARCH="${ARCH:?set ARCH=mlp|wang|transformer|gru}"
LABELS="${LABELS:-Single Family_Home Retired Employment_Status Age_Person Age_House Electric_Cooking Social_Class Income_Group Gender}"
RUN="${ARCH}_30min"; EXTRA=()
if [ -n "${DROPOUT:-}" ]; then RUN="${RUN}_do${DROPOUT}"; EXTRA+=(--dropout "$DROPOUT"); fi
if [ -n "${MAX_WEEKS:-}" ]; then RUN="${RUN}_w${MAX_WEEKS}"; EXTRA+=(--max-weeks "$MAX_WEEKS"); fi
for label in $LABELS; do
    for level in ${LEVELS:-level nolevel}; do
        name="$RUN"; lv=()
        if [ "$level" = nolevel ]; then name="${RUN}_nolevel"; lv=(--remove-level); fi
        run_one "$DATASET" "$label" "$name" --arch "$ARCH" --resolution native --seeds "${SEEDS:-20}" \
            "${EXTRA[@]}" "${lv[@]}" || echo "FAILED $DATASET $label $name"
    done
done
python3 jobs/collect.py "$STAGE"
