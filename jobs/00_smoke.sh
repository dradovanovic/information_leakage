#!/bin/bash -l
# Quick check on synthetic data, all architectures.   sbatch jobs/00_smoke.sh
#SBATCH --job-name=00_smoke
#SBATCH --output=logs/00_smoke/%x_%j.out
#SBATCH --error=logs/00_smoke/%x_%j.err
#SBATCH --gres=gpu:1
#SBATCH -p rtx2080ti
#SBATCH --time=00:30:00
source jobs/_common.sh 00_smoke
for arch in ${ARCHS:-mlp wang gru transformer}; do
    python3 run_leakage.py --synthetic --arch "$arch" --seeds 1 --teacher-epochs 2 --student-epochs 1 \
        --device cuda --out "results/$STAGE" --name "$arch"
done
# student input variants
for noise in structured public_load; do
    python3 run_leakage.py --synthetic --arch "${INPUT_ARCH:-mlp}" --seeds 1 --teacher-epochs 2 --student-epochs 1 \
        --device cuda --public-size 0.2 --noise "$noise" --n-noise 2000 --out "results/$STAGE" --name "input_$noise"
done
