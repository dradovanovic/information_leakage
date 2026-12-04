#!/bin/bash -l
# Headline runs with the frozen settings: configs/distill.json (student, Cloud et al. 2025) plus
# configs/<CFG>.json (architecture and teacher lr/batch chosen in 05_teacher_grid).
# One job per config and label; Gaussian noise and real public load as student inputs.
#   sbatch --export=ALL,CFG=mlp,LABEL=Single jobs/06_headline.sh
#   options: INPUTS="gaussian public_load"  LEVELS="level"  SEEDS=20  DATASET=cer2011
#SBATCH --job-name=06_headline
#SBATCH --output=logs/06_headline/%x_%j.out
#SBATCH --error=logs/06_headline/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=3-00:00:00
source jobs/_common.sh "${STAGE_NAME:-06_headline}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?set CFG=mlp|wang|wang_do0|daypatch}"
LABEL="${LABEL:?set LABEL}"
for input in ${INPUTS:-gaussian public_load}; do
    for level in ${LEVELS:-level}; do
        name="${CFG}_${input}"; lv=()
        if [ "$level" = nolevel ]; then name="${name}_nolevel"; lv=(--remove-level); fi
        run_one "$DATASET" "$LABEL" "$name" --config configs/distill.json --config "configs/$CFG.json" \
            --resolution native --public-size 0.2 --n-noise 50000 --noise "$input" \
            --seeds "${SEEDS:-20}" "${lv[@]}" || echo "FAILED $DATASET $LABEL $name"
    done
done
python3 jobs/collect.py "$STAGE"
