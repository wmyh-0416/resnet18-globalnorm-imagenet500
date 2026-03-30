#!/bin/bash
#SBATCH --job-name=vision-a2-part-a
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=artifacts/resnet18_standard/slurm-%j.out
#SBATCH --error=artifacts/resnet18_standard/slurm-%j.err

set -euo pipefail

mkdir -p artifacts/resnet18_standard

python3 resnet18_standard.py \
  --experiment-name resnet18_standard \
  --output-root artifacts \
  --epochs 10 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --optimizer adamw \
  --workers 12 \
  > artifacts/resnet18_standard/train.out \
  2> artifacts/resnet18_standard/train.err
