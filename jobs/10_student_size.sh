#!/bin/bash -l
# Smaller student, step 1: the MLP student keeps only the first K hidden units per layer and starts from
# that slice of the shared start (a sub-network of it). Teacher unchanged (256 units). Real public load,
# student early stopping as in 09, no second task.
#   sbatch --export=ALL,LABEL=Retired jobs/10_student_size.sh
#   options: WIDTHS="256 192 128 64 32"  SEEDS=10  CFG=mlp  DATASET=cer2011
#            TASK=next_day (second task of the teacher, results then go to 10_student_size_<TASK>)
# Other architectures (same stage folder, the run name starts with the config name):
#   CNN, width sweep (dense units, teacher 32; conv filters scaled by the same factor), runs <CFG>_..._h<W>:
#     sbatch --export=ALL,LABEL=Retired,CFG=wang_do0,WIDTHS="32 24 16 8 4" jobs/10_student_size.sh
#   Transformer, depth sweep (first N encoder blocks of the shared start, teacher 3), runs <CFG>_..._d<N>:
#     sbatch --export=ALL,LABEL=Retired,CFG=daypatch,DEPTHS="3 2 1" jobs/10_student_size.sh
#   Defaults if WIDTHS / DEPTHS are not given: mlp* 256..32, wang* 32..4, daypatch* depths 3 2 1.
#SBATCH --job-name=10_student_size
#SBATCH --output=logs/10_student_size/%x_%j.out
#SBATCH --error=logs/10_student_size/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti,a6000
#SBATCH --time=2-00:00:00
TASK="${TASK:-none}"
[ "$TASK" != none ] && DEFAULT_STAGE="10_student_size_$TASK" || DEFAULT_STAGE=10_student_size
source jobs/_common.sh "${STAGE_NAME:-$DEFAULT_STAGE}"
DATASET="${DATASET:-cer2011}"
CFG="${CFG:-mlp}"
LABEL="${LABEL:?set LABEL}"
# size option per architecture: width (--student-hidden, run suffix h<W>) or depth (--student-depth, d<N>)
case "$CFG" in
    daypatch*) SIZE_OPT=--student-depth;  SIZE_TAG=d; SIZES="${DEPTHS:-3 2 1}" ;;
    wang*)     SIZE_OPT=--student-hidden; SIZE_TAG=h; SIZES="${WIDTHS:-32 24 16 8 4}" ;;
    *)         SIZE_OPT=--student-hidden; SIZE_TAG=h; SIZES="${WIDTHS:-256 192 128 64 32}" ;;
esac
for w in $SIZES; do
    run_one "$DATASET" "$LABEL" "${CFG}_public_load_es_${SIZE_TAG}${w}" \
        --config configs/distill.json --config "configs/$CFG.json" \
        --resolution native --public-size 0.2 --n-noise 50000 --noise public_load \
        --task "$TASK" "$SIZE_OPT" "$w" --student-patience "${STUDENT_PATIENCE:-5}" --student-epochs "${STUDENT_CAP:-200}" \
        --seeds "${SEEDS:-10}" || echo "FAILED $DATASET $LABEL ${SIZE_TAG}$w"
done
python3 jobs/collect.py "$STAGE"
