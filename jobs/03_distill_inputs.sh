#!/bin/bash -l
# Which student inputs carry the leak? Same split for all inputs: 20% of households are set aside
# as an unlabelled public group (--public-size 0.2), and every student sees 50,000 inputs.
#   gaussian    : N(0, 1) noise (the baseline input)
#   structured  : load-like synthetic noise (AR(1) over the week + a random daily profile), no data
#   public_load : real weeks of the public households, without labels
#   sbatch --export=ALL,ARCH=wang,LABELS=Single jobs/03_distill_inputs.sh
#   options: INPUTS="gaussian structured public_load"  LEVELS="level nolevel"  SEEDS=10  DROPOUT=
#SBATCH --job-name=03_distill_inputs
#SBATCH --output=logs/03_distill_inputs/%x_%j.out
#SBATCH --error=logs/03_distill_inputs/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti
#SBATCH --time=5-00:00:00
source jobs/_common.sh "${STAGE_NAME:-03_distill_inputs}"
DATASET="${DATASET:-cer2011}"
ARCH="${ARCH:?set ARCH}"
LABELS="${LABELS:-Single Retired Employment_Status Electric_Cooking}"
RUN="${ARCH}_30min"; EXTRA=()
if [ -n "${DROPOUT:-}" ]; then RUN="${RUN}_do${DROPOUT}"; EXTRA+=(--dropout "$DROPOUT"); fi
for label in $LABELS; do
    for input in ${INPUTS:-gaussian structured public_load}; do
        for level in ${LEVELS:-level nolevel}; do
            name="${RUN}_${input}"; lv=()
            if [ "$level" = nolevel ]; then name="${name}_nolevel"; lv=(--remove-level); fi
            run_one "$DATASET" "$label" "$name" --arch "$ARCH" --resolution native --seeds "${SEEDS:-10}" \
                --public-size 0.2 --n-noise 50000 --noise "$input" "${EXTRA[@]}" "${lv[@]}" \
                || echo "FAILED $DATASET $label $name"
        done
    done
done
python3 jobs/collect.py "$STAGE"
