Submission package contents

Files:
- resnet18_standard.py: Part A training entrypoint.
- resnet18_globalnorm.py: Part B training entrypoint.
- vision_a2_trainlib.py: Shared training/model/report utilities.
- run_part_a_standard.sbatch: SBATCH script for Part A.
- run_part_b_globalnorm.sbatch: SBATCH script for Part B.
- run_assignment2.sbatch: Single SBATCH wrapper that launches both parts sequentially.
- generate_report.py: Generates the final TeX report and plots from experiment artifacts.
- assignment2_report.tex / assignment2_report.pdf: Final written report.
- train.out / train.err / slurm-*.out / slurm-*.err: Execution logs for each part. In this workspace, `train.out` and `train.err` are the primary runtime logs; `slurm-*.out/.err` are copied when runs are executed on a Slurm system.
- screenshots/*.png: Screenshot-style renderings of the submitted `.sbatch`, `.out`, and `.err` files for both parts.
- metrics.csv / summary.json / experiment_config.json / classes.json: Raw metrics, configuration, and class metadata exported from training.

Local reproduction:
- Run ./run_local_experiments.sh after the dataset is available under data/imagenet500/{train,val}.

Cluster reproduction:
- Submit run_part_a_standard.sbatch and run_part_b_globalnorm.sbatch, then run generate_report.py.
