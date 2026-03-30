<p align="center">
  <img src="docs/figures/project_banner.svg" alt="ResNet-18 vs GlobalNorm project banner" width="100%">
</p>

<p align="center">
  <a href="docs/assignment2_report.pdf"><img alt="Report" src="https://img.shields.io/badge/Report-PDF-0f172a"></a>
  <img alt="Framework" src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c">
  <img alt="Hardware" src="https://img.shields.io/badge/Hardware-NVIDIA%20A100-76b900">
  <img alt="Scheduler" src="https://img.shields.io/badge/LR%20Schedule-Cosine%20Warmup-2563eb">
  <img alt="Precision" src="https://img.shields.io/badge/Mixed%20Precision-bfloat16-7c3aed">
  <img alt="Cluster" src="https://img.shields.io/badge/Cluster-Slurm-0ea5e9">
</p>

<p align="center">
  Controlled ResNet-18 experiment on a 500-class ImageNet subset with reusable training code, report generation, Slurm launch scripts, and submission-ready packaging.
</p>

## Project Snapshot

This repository compares two architectures under the same training budget:

- `Part A`: standard ResNet-18 trained from scratch
- `Part B`: ResNet-18 with a parameter-free `GlobalNorm` layer inserted after every required ReLU

The project goes beyond a one-off assignment solution. It includes a shared training library, deterministic dataset manifests, experiment summaries, automated report generation, and GitHub-friendly documentation assets.

### Quick Links

- Final report: [docs/assignment2_report.pdf](docs/assignment2_report.pdf)
- Standard model entrypoint: [resnet18_standard.py](resnet18_standard.py)
- GlobalNorm model entrypoint: [resnet18_globalnorm.py](resnet18_globalnorm.py)
- Shared training stack: [vision_a2_trainlib.py](vision_a2_trainlib.py)
- Report generator: [generate_report.py](generate_report.py)

## Why This Project Is Interesting

- It isolates the effect of a custom normalization layer while keeping the optimizer, learning rate schedule, augmentation, seed, and training budget fixed.
- It treats experiment engineering seriously: mixed precision, channels-last tensors, wall-clock accounting, threshold-based convergence analysis, and automatic artifact export.
- It documents a negative result cleanly. GlobalNorm does train under the final setup, but it converges much more slowly and underperforms the baseline by a large margin.

## Results At A Glance

| Model | Val Top-1 | Val Top-5 | Params | Time To 10% Top-1 | Final Wall Clock |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 67.40 | 88.49 | 11,433,012 | Epoch 1 | 1h 31m 57s |
| ResNet-18 + GlobalNorm | 11.81 | 34.93 | 11,433,012 | Epoch 7 | 1h 30m 10s |

### Interpretation

- The baseline reached strong accuracy quickly and crossed `40%` validation top-1 by epoch 3.
- The GlobalNorm variant remained parameter-free and configuration-matched, but only crossed `10%` top-1 at epoch 7.
- The conclusion is not that GlobalNorm is universally bad, but that under this controlled setup it noticeably slowed optimization and reduced final accuracy.

## Technical Highlights

| Area | What Is Implemented |
| --- | --- |
| Training pipeline | Shared PyTorch training loop with configurable optimizers, cosine warmup schedule, checkpointing, summaries, and CSV metrics |
| Data handling | Manifest-based dataset indexing, deterministic class ordering, corrupt-image skipping, and reproducible worker seeding |
| Modeling | Standard ResNet-18 baseline plus a custom GlobalNorm ResNet-18 that preserves BatchNorm and inserts GlobalNorm in the required locations |
| Performance | `bfloat16` mixed precision, TF32 matmul, channels-last tensors, multi-worker dataloaders |
| Analysis | Auto-generated plots, efficiency accounting tables, threshold-crossing analysis, smoothness metric, LaTeX report |
| Delivery | Slurm scripts, local run script, packaging script, execution screenshots, and a submission zip |

## Visual Summary

### Accuracy Curves

![Accuracy curves](docs/figures/accuracy_curves.png)

### Loss Curves

![Loss curves](docs/figures/loss_curves.png)

## Repository Layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── Makefile
├── resnet18_standard.py
├── resnet18_globalnorm.py
├── vision_a2_trainlib.py
├── generate_report.py
├── assemble_submission.py
├── run_local_experiments.sh
├── run_part_a_standard.sbatch
├── run_part_b_globalnorm.sbatch
├── run_assignment2.sbatch
├── docs/
│   ├── assignment2_report.pdf
│   └── figures/
├── artifacts/
│   ├── resnet18_standard/
│   ├── resnet18_globalnorm/
│   ├── report/
│   └── screenshots/
└── submission_package/
```

## Core Components

- `resnet18_standard.py`: CLI entrypoint for the standard ResNet-18 experiment.
- `resnet18_globalnorm.py`: CLI entrypoint for the GlobalNorm experiment.
- `vision_a2_trainlib.py`: reusable dataset, model, scheduler, metrics, checkpoint, and summary utilities.
- `generate_report.py`: converts experiment outputs into plots, tables, and a final LaTeX report.
- `assemble_submission.py`: bundles the report, logs, screenshots, and source files into a submission-ready zip.

## GlobalNorm Design

The `GlobalNorm` layer is implemented exactly as a parameter-free per-sample normalization over `C x H x W`:

- Input shape: `N x C x H x W`
- Operation: divide each sample by its `L2` norm over all channels and spatial locations
- Placement:
  - after the stem ReLU
  - after the first ReLU in every residual block
  - after the post-residual ReLU in every residual block

This preserves the original BatchNorm layers while changing the activation scaling behavior before subsequent convolutions.

## Reproducibility

### Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

System dependencies:

- `pdflatex` for building the PDF report
- CUDA-enabled PyTorch if you want GPU training

### Dataset Layout

The repository expects the extracted dataset in this layout:

```text
data/
└── imagenet500/
    ├── train/
    │   └── <class_name>/*.JPEG
    └── val/
        └── <class_name>/*.JPEG
```

The dataset itself is not included in this repository.

### Run Locally

```bash
./run_local_experiments.sh
```

Or with `make`:

```bash
make local
```

This sequence trains both models, generates plots, compiles the PDF report, and rebuilds the submission package.

### Run On Slurm

Run the full pipeline:

```bash
sbatch run_assignment2.sbatch
```

Or launch each part separately:

```bash
sbatch run_part_a_standard.sbatch
sbatch run_part_b_globalnorm.sbatch
```

### Useful Make Targets

```bash
make setup
make train-standard
make train-globalnorm
make report
make package
make docs
```

## Engineering Notes

- Dataset enumeration is manifest-based to make class ordering and file discovery stable.
- Corrupt images are skipped and recorded instead of aborting a long run.
- The training loop exports `metrics.csv`, `summary.json`, and `experiment_config.json` for downstream analysis.
- The report generator computes threshold epochs, threshold wall-clock times, and a simple validation-loss smoothness metric.
- Packaging includes both raw `.sbatch/.out/.err` files and screenshot-style PNG renderings of those files.

## Portfolio Context

This project is a good example of how I approach practical ML experimentation:

- start with a clear controlled comparison
- build the experiment so it is rerunnable
- keep the analysis traceable to raw artifacts
- package the result in a form that is easy for other people to inspect

If you are browsing this repository as a hiring signal, the main things to look at are:

- the shared training code in [vision_a2_trainlib.py](vision_a2_trainlib.py)
- the report generator in [generate_report.py](generate_report.py)
- the final write-up in [docs/assignment2_report.pdf](docs/assignment2_report.pdf)

## Academic Context

This repository reflects my own implementation, experimentation, and write-up work for a graduate-level computer vision assignment. If you are currently taking a similar course, do not reuse this repository as a direct submission.

## License

Unless otherwise noted, the source code authored in this repository is released under the MIT License. The original assignment handout PDF is included only for context and is not covered by the repository license.
