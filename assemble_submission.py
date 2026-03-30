from __future__ import annotations

import shutil
from pathlib import Path


ROOT = Path(".").resolve()
ARTIFACTS = ROOT / "artifacts"
REPORT_DIR = ARTIFACTS / "report"
SCREENSHOTS_DIR = ARTIFACTS / "screenshots"
SUBMISSION_DIR = ROOT / "submission_package"


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> None:
    if SUBMISSION_DIR.exists():
        shutil.rmtree(SUBMISSION_DIR)
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    copy_file(ROOT / "resnet18_standard.py", SUBMISSION_DIR / "resnet18_standard.py")
    copy_file(ROOT / "resnet18_globalnorm.py", SUBMISSION_DIR / "resnet18_globalnorm.py")
    copy_file(ROOT / "vision_a2_trainlib.py", SUBMISSION_DIR / "vision_a2_trainlib.py")
    copy_file(ROOT / "generate_report.py", SUBMISSION_DIR / "generate_report.py")
    copy_file(ROOT / "submission_README.txt", SUBMISSION_DIR / "README.txt")
    copy_file(ROOT / "run_assignment2.sbatch", SUBMISSION_DIR / "run_assignment2.sbatch")
    copy_file(ROOT / "run_part_a_standard.sbatch", SUBMISSION_DIR / "run_part_a_standard.sbatch")
    copy_file(ROOT / "run_part_b_globalnorm.sbatch", SUBMISSION_DIR / "run_part_b_globalnorm.sbatch")
    copy_file(ROOT / "run_local_experiments.sh", SUBMISSION_DIR / "run_local_experiments.sh")

    for rel_path in [
        Path("resnet18_standard/train.out"),
        Path("resnet18_standard/train.err"),
        Path("resnet18_globalnorm/train.out"),
        Path("resnet18_globalnorm/train.err"),
        Path("report/assignment2_report.log"),
    ]:
        src = ARTIFACTS / rel_path
        if src.exists():
            copy_file(src, SUBMISSION_DIR / rel_path)

    for rel_path in [
        Path("resnet18_standard/metrics.csv"),
        Path("resnet18_standard/summary.json"),
        Path("resnet18_standard/experiment_config.json"),
        Path("resnet18_standard/classes.json"),
        Path("resnet18_globalnorm/metrics.csv"),
        Path("resnet18_globalnorm/summary.json"),
        Path("resnet18_globalnorm/experiment_config.json"),
        Path("resnet18_globalnorm/classes.json"),
    ]:
        src = ARTIFACTS / rel_path
        if src.exists():
            copy_file(src, SUBMISSION_DIR / rel_path)

    for rel_path in [
        Path("report/assignment2_report.tex"),
        Path("report/assignment2_report.pdf"),
        Path("report/loss_curves.png"),
        Path("report/accuracy_curves.png"),
    ]:
        src = ARTIFACTS / rel_path
        if src.exists():
            copy_file(src, SUBMISSION_DIR / src.name)

    if SCREENSHOTS_DIR.exists():
        for src in sorted(SCREENSHOTS_DIR.glob("*.png")):
            copy_file(src, SUBMISSION_DIR / "screenshots" / src.name)

    for run_dir_name in ["resnet18_standard", "resnet18_globalnorm"]:
        run_dir = ARTIFACTS / run_dir_name
        if not run_dir.exists():
            continue
        for src in sorted(run_dir.glob("slurm-*.out")) + sorted(run_dir.glob("slurm-*.err")):
            copy_file(src, SUBMISSION_DIR / run_dir_name / src.name)

    archive_base = ROOT / "vision_a2_submission"
    archive_path = archive_base.with_suffix(".zip")
    if archive_path.exists():
        archive_path.unlink()
    shutil.make_archive(str(archive_base), "zip", root_dir=ROOT, base_dir=SUBMISSION_DIR.name)
    print(SUBMISSION_DIR)
    print(archive_path)


if __name__ == "__main__":
    main()
