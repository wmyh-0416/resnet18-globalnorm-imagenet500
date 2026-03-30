#!/bin/bash
set -euo pipefail

mkdir -p artifacts/resnet18_standard artifacts/resnet18_globalnorm artifacts/report

./gpu_keepalive.sh stop >/dev/null 2>&1 || true

python3 resnet18_standard.py \
  --epochs 10 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --optimizer adamw \
  --workers 12 \
  --experiment-name resnet18_standard \
  --output-root artifacts \
  > artifacts/resnet18_standard/train.out \
  2> artifacts/resnet18_standard/train.err

python3 resnet18_globalnorm.py \
  --epochs 10 \
  --batch-size 256 \
  --learning-rate 0.001 \
  --optimizer adamw \
  --workers 12 \
  --experiment-name resnet18_globalnorm \
  --output-root artifacts \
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
