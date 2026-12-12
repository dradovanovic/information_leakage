#!/bin/bash -l
# Which parts of the start must teacher and student share? (layerwise sharing after Brockers et al. 2026)
# The student shares only SHARE with the teacher's start, the rest is drawn fresh:
#   all | heads (attribute + task head) | body | real_head | aux_head
# Every run also writes head diagnostics (drift of the teacher's heads, head similarity, update alignment).
# Headline protocol as in 09/10: real public load, student early stopping.
#   sbatch --export=ALL,CFG=mlp,LABEL=Retired jobs/12_share_parts.sh
#   options: SHARES="all heads body real_head aux_head"  TASKS="none next_day"  SEEDS=10  DATASET=cer2011
#SBATCH --job-name=12_share_parts
#SBATCH --output=logs/12_share_parts/%x_%j.out
#SBATCH --error=logs/12_share_parts/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=4-00:00:00
source jobs/_common.sh "${STAGE_NAME:-12_share_parts}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:?set CFG=mlp|wang_do0|daypatch}"
LABEL="${LABEL:?set LABEL}"
for task in ${TASKS:-none next_day}; do
    for share in ${SHARES:-all heads body real_head aux_head}; do
        run_one "$DATASET" "$LABEL" "${CFG}_task-${task}_share-${share}_es" \
            --config configs/distill.json --config "configs/$CFG.json" \
            --resolution native --public-size 0.2 --n-noise 50000 --noise public_load \
            --task "$task" --share "$share" \
            --student-patience "${STUDENT_PATIENCE:-5}" --student-epochs "${STUDENT_CAP:-200}" \
            --seeds "${SEEDS:-10}" || echo "FAILED $DATASET $LABEL $task $share"
    done
done
python3 jobs/collect.py "$STAGE"
