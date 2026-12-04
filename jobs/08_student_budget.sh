#!/bin/bash -l
# Leak as a function of the student's imitation budget: student epochs x student learning rate,
# frozen teachers (configs/<CFG>.json), real public load, level kept, 10 seeds.
# 5 epochs at 3e-4 (Cloud et al.) is already in 06_headline (20 seeds).
#   sbatch --export=ALL,CFG=daypatch,LABEL=Retired jobs/08_student_budget.sh
#   options: EPOCHS="5 20 50 100"  SLRS="3e-4 1e-3"  SEEDS=10
#SBATCH --job-name=08_student_budget
#SBATCH --output=logs/08_student_budget/%x_%j.out
#SBATCH --error=logs/08_student_budget/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=3-00:00:00
source jobs/_common.sh "${STAGE_NAME:-08_student_budget}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?}"; LABEL="${LABEL:?}"
for slr in ${SLRS:-3e-4 1e-3}; do
    for ep in ${EPOCHS:-5 20 50 100}; do
        if [ "$slr" = 3e-4 ] && [ "$ep" = 5 ]; then continue; fi
        run_one "$DATASET" "$LABEL" "${CFG}_public_load_slr${slr}_e${ep}" --config configs/distill.json \
            --config "configs/$CFG.json" --resolution native --public-size 0.2 --n-noise 50000 \
            --noise public_load --student-lr "$slr" --student-epochs "$ep" --seeds "${SEEDS:-10}" \
            || echo "FAILED $LABEL slr$slr e$ep"
    done
done
python3 jobs/collect.py "$STAGE"
