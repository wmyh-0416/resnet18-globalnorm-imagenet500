#!/bin/bash
#SBATCH --job-name=vision-a2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=artifacts/slurm/%x-%j.out
#SBATCH --error=artifacts/slurm/%x-%j.err

set -euo pipefail

mkdir -p artifacts/slurm
mkdir -p artifacts/resnet18_standard
mkdir -p artifacts/resnet18_globalnorm

python3 resnet18_standard.py \
  --epochs 10 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --optimizer adamw \
  --workers 12 \
  > artifacts/resnet18_standard/train.out \
  2> artifacts/resnet18_standard/train.err

python3 resnet18_globalnorm.py \
  --epochs 10 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --optimizer adamw \
  --workers 12 \
  > artifacts/resnet18_globalnorm/train.out \
  2> artifacts/resnet18_globalnorm/train.err

python3 generate_report.py \
  --standard-dir artifacts/resnet18_standard \
  --globalnorm-dir artifacts/resnet18_globalnorm \
  --report-dir artifacts/report
cd artifacts/report
pdflatex -interaction=nonstopmode assignment2_report.tex
pdflatex -interaction=nonstopmode assignment2_report.tex
cd ../..

python3 assemble_submission.py
