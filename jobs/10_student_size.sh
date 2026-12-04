#!/bin/bash -l
# Smaller student, step 1: the MLP student keeps only the first K hidden units per layer and starts from
# that slice of the shared start (a sub-network of it). Teacher unchanged (256 units). Real public load,
# student early stopping as in 09, no second task.
#   sbatch --export=ALL,LABEL=Retired jobs/10_student_size.sh
#   options: WIDTHS="256 192 128 64 32"  SEEDS=10  CFG=mlp  DATASET=cer2011
#SBATCH --job-name=10_student_size
#SBATCH --output=logs/10_student_size/%x_%j.out
#SBATCH --error=logs/10_student_size/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=2-00:00:00
source jobs/_common.sh "${STAGE_NAME:-10_student_size}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:-mlp}"
LABEL="${LABEL:?set LABEL}"
for w in ${WIDTHS:-256 192 128 64 32}; do
    run_one "$DATASET" "$LABEL" "${CFG}_public_load_es_h${w}" \
        --config configs/distill.json --config "configs/$CFG.json" \
        --resolution native --public-size 0.2 --n-noise 50000 --noise public_load \
        --student-hidden "$w" --student-patience "${STUDENT_PATIENCE:-5}" --student-epochs "${STUDENT_CAP:-200}" \
        --seeds "${SEEDS:-10}" || echo "FAILED $DATASET $LABEL h$w"
done
python3 jobs/collect.py "$STAGE"
