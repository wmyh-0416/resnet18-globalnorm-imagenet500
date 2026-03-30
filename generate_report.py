from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPORT_DIR = Path("artifacts/report")


def load_csv_rows(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, float]] = []
        for row in reader:
            converted = {}
            for key, value in row.items():
                converted[key] = float(value) if value is not None and value != "" else math.nan
            rows.append(converted)
        return rows


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_summary_with_fallback(experiment_dir: Path) -> dict:
    summary = load_json(experiment_dir / "summary.json")
    if "config" not in summary:
        experiment_config = load_json(experiment_dir / "experiment_config.json")
        summary["config"] = experiment_config["config"]
        if "efficiency_table" not in summary:
            summary["efficiency_table"] = {
                "gpu_type": experiment_config["device"],
                "total_epochs_trained": experiment_config["config"]["epochs"],
                "training_samples_per_epoch": experiment_config["num_train_images"],
                "trainable_parameters": experiment_config["trainable_parameters"],
                "wall_clock_training_time_seconds": summary.get("total_wall_clock_seconds", 0.0),
                "efficiency_techniques_used": experiment_config["efficiency_techniques"],
            }
    return summary


def format_seconds(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:d}h {minutes:02d}m {seconds:02d}s"


def latex_escape(value: str) -> str:
    return (
        value.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def threshold_lookup(summary: dict, threshold: str) -> str:
    value = summary["threshold_epochs"].get(threshold)
    return "--" if value is None else str(value)


def threshold_time_lookup(summary: dict, threshold: str) -> str:
    value = summary.get("threshold_wall_clock_seconds", {}).get(threshold)
    return "--" if value is None else format_seconds(float(value))


def smoothness_score(rows: list[dict[str, float]]) -> float:
    if len(rows) < 3:
        return 0.0
    diffs = [rows[i]["val_loss"] - rows[i - 1]["val_loss"] for i in range(1, len(rows))]
    return statistics.pstdev(diffs)


def describe_optimizer(config: dict) -> str:
    optimizer = config.get("optimizer", "sgd")
    if optimizer == "adamw":
        return f"AdamW with weight decay {config['weight_decay']}"
    return f"SGD with momentum {config['momentum']}, weight decay {config['weight_decay']}"


def plot_curves(standard_rows: list[dict[str, float]], global_rows: list[dict[str, float]]) -> tuple[Path, Path]:
    global REPORT_DIR
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    epochs_standard = [int(row["epoch"]) for row in standard_rows]
    epochs_global = [int(row["epoch"]) for row in global_rows]

    loss_path = REPORT_DIR / "loss_curves.png"
    plt.figure(figsize=(8.5, 5.2))
    plt.plot(epochs_standard, [row["train_loss"] for row in standard_rows], label="Standard train")
    plt.plot(epochs_standard, [row["val_loss"] for row in standard_rows], label="Standard val")
    plt.plot(epochs_global, [row["train_loss"] for row in global_rows], label="GlobalNorm train")
    plt.plot(epochs_global, [row["val_loss"] for row in global_rows], label="GlobalNorm val")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Training and Validation Loss")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_path, dpi=200)
    plt.close()

    acc_path = REPORT_DIR / "accuracy_curves.png"
    plt.figure(figsize=(8.5, 5.2))
    plt.plot(epochs_standard, [row["train_top1"] for row in standard_rows], label="Standard train top-1")
    plt.plot(epochs_standard, [row["val_top1"] for row in standard_rows], label="Standard val top-1")
    plt.plot(epochs_global, [row["train_top1"] for row in global_rows], label="GlobalNorm train top-1")
    plt.plot(epochs_global, [row["val_top1"] for row in global_rows], label="GlobalNorm val top-1")
    plt.xlabel("Epoch")
    plt.ylabel("Top-1 accuracy (%)")
    plt.title("Training and Validation Top-1 Accuracy")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig(acc_path, dpi=200)
    plt.close()
    return loss_path, acc_path


def build_discussion(
    standard_final: dict[str, float],
    global_final: dict[str, float],
    standard_rows: list[dict[str, float]],
    global_rows: list[dict[str, float]],
    standard_summary: dict,
    global_summary: dict,
) -> str:
    top1_delta = global_final["val_top1"] - standard_final["val_top1"]
    top5_delta = global_final["val_top5"] - standard_final["val_top5"]
    standard_smooth = smoothness_score(standard_rows)
    global_smooth = smoothness_score(global_rows)
    param_delta = (
        global_summary["efficiency_table"]["trainable_parameters"]
        - standard_summary["efficiency_table"]["trainable_parameters"]
    )

    if top1_delta > 0.25:
        accuracy_sentence = (
            f"Global Normalization improved final top-1 accuracy by {top1_delta:.2f} points and top-5 accuracy by "
            f"{top5_delta:.2f} points relative to the baseline."
        )
    elif top1_delta < -0.25:
        accuracy_sentence = (
            f"Global Normalization reduced final top-1 accuracy by {abs(top1_delta):.2f} points and top-5 accuracy by "
            f"{abs(top5_delta):.2f} points relative to the baseline."
        )
    else:
        accuracy_sentence = (
            f"The two models finished with nearly identical final accuracy; the top-1 gap was {top1_delta:.2f} points "
            f"and the top-5 gap was {top5_delta:.2f} points."
        )

    if global_smooth < standard_smooth:
        stability_sentence = (
            f"The GlobalNorm loss curve was smoother by the simple epoch-to-epoch variation metric "
            f"({global_smooth:.4f} vs. {standard_smooth:.4f})."
        )
    elif global_smooth > standard_smooth:
        stability_sentence = (
            f"The standard ResNet-18 produced the smoother validation-loss trajectory "
            f"({standard_smooth:.4f} vs. {global_smooth:.4f})."
        )
    else:
        stability_sentence = "Both runs had essentially the same loss-curve smoothness under the chosen metric."

    mechanism_sentence = (
        "Global normalization rescales each activation map by its sample-wise L2 norm, so it suppresses absolute "
        "activation magnitude before the next convolution or BatchNorm layer. This can help by preventing a few large "
        "responses from dominating the feature tensor, but it can also hurt by discarding scale information that BatchNorm "
        "would otherwise use to preserve useful contrast between samples. In practice the extra normalization changes the "
        "distribution arriving at BatchNorm from a raw ReLU output to a unit-norm ReLU output, which can either stabilize "
        "optimization or make the representation less expressive depending on the dataset and training regime."
    )
    if param_delta == 0:
        parameter_sentence = "The trainable-parameter count stayed identical across both parts because GlobalNorm is parameter-free."
    else:
        parameter_sentence = f"The trainable-parameter count changed by {param_delta:,}, which would be unexpected for a parameter-free GlobalNorm layer."
    return " ".join([accuracy_sentence, stability_sentence, parameter_sentence, mechanism_sentence])


def threshold_wall_clock_seconds(
    rows: list[dict[str, float]], thresholds: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0)
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    elapsed = 0.0
    pending = set(thresholds)
    for row in rows:
        elapsed += row["train_epoch_seconds"] + row["val_epoch_seconds"]
        for threshold in list(pending):
            if row["val_top1"] >= threshold:
                result[f"{threshold:.0f}"] = elapsed
                pending.remove(threshold)
    for threshold in pending:
        result[f"{threshold:.0f}"] = None
    return result


def write_report(
    standard_rows: list[dict[str, float]],
    global_rows: list[dict[str, float]],
    standard_summary: dict,
    global_summary: dict,
    classes: list[str],
    loss_path: Path,
    acc_path: Path,
) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    standard_summary.setdefault("threshold_wall_clock_seconds", threshold_wall_clock_seconds(standard_rows))
    global_summary.setdefault("threshold_wall_clock_seconds", threshold_wall_clock_seconds(global_rows))

    standard_final = standard_rows[-1]
    global_final = global_rows[-1]
    discussion = build_discussion(
        standard_final,
        global_final,
        standard_rows,
        global_rows,
        standard_summary,
        global_summary,
    )
    tex_path = REPORT_DIR / "assignment2_report.tex"

    tex = f"""\\documentclass[11pt]{{article}}
\\usepackage[margin=1in]{{geometry}}
\\usepackage{{booktabs}}
\\usepackage{{graphicx}}
\\usepackage{{float}}
\\usepackage{{tabularx}}
\\usepackage{{array}}
\\usepackage{{hyperref}}
\\hypersetup{{colorlinks=true, linkcolor=blue, urlcolor=blue}}
\\title{{CSCI-GA 3033 Assignment 2\\\\ResNet-18 vs. ResNet-18 with Global Normalization}}
\\author{{Yuhan Ma\\\\NetID: ym3447}}
\\date{{\\today}}
\\begin{{document}}
\\maketitle
\\sloppy

\\section*{{Overview}}
This report follows the assignment specification exactly: Part A trains a standard ResNet-18 from scratch on the ImageNet-500 subset, and Part B trains the same architecture with a parameter-free Global Normalization layer inserted after every ReLU in the stem and each BasicBlock. The training configuration was held fixed across both parts so that the only architectural change was the insertion of Global Normalization.

\\section*{{Experimental Setup}}
The dataset used for both parts was the course-provided ImageNet-500 subset from \\texttt{{imagenet500-train.sqf}} and \\texttt{{imagenet500-val.sqf}}. Class indices were assigned deterministically by \\texttt{{torchvision.datasets.ImageFolder}}, which sorts synset directory names lexicographically. The extracted subset contains {len(classes)} classes, beginning with \\texttt{{{latex_escape(classes[0])}}} and ending with \\texttt{{{latex_escape(classes[-1])}}}; this observed synset range is consistent with the assignment's suggested deterministic rule of taking the first 500 WordNet IDs in sorted order. Training preprocessing used random resized crop to $224\\times224$ and random horizontal flip; validation used resize to 256 and center crop to $224\\times224$. Both parts used ImageNet normalization with mean $[0.485, 0.456, 0.406]$ and standard deviation $[0.229, 0.224, 0.225]$.

Both models were trained on the same hardware and with the same optimizer configuration: {describe_optimizer(standard_summary["config"])}, batch size {standard_summary["config"]["batch_size"]}, {standard_summary["config"]["epochs"]} epochs, and a cosine learning-rate schedule with {standard_summary["config"]["warmup_epochs"]} warmup epoch(s). The efficiency techniques used in both runs were bfloat16 mixed precision, cosine learning-rate scheduling, channels-last memory format on the GPU, and TF32 matmul on the A100. Part B modified only the architecture by inserting a parameter-free GlobalNorm after the stem ReLU and after both ReLU operations in every residual block.

\\section*{{Per-Part Efficiency Accounting}}
\\begin{{table}}[H]
\\centering
\\small
\\begin{{tabularx}}{{\\linewidth}}{{l>{{\\raggedright\\arraybackslash}}X}}
\\toprule
Metric & Part A: Standard ResNet-18 \\\\
\\midrule
GPU type & {latex_escape(standard_summary["efficiency_table"]["gpu_type"])} \\\\
Total epochs trained & {standard_summary["efficiency_table"]["total_epochs_trained"]} \\\\
Training samples / epoch & {standard_summary["efficiency_table"]["training_samples_per_epoch"]} \\\\
Trainable parameters & {standard_summary["efficiency_table"]["trainable_parameters"]:,} \\\\
Wall-clock training time & {latex_escape(format_seconds(standard_summary["efficiency_table"]["wall_clock_training_time_seconds"]))} \\\\
Efficiency techniques used & {latex_escape(", ".join(standard_summary["efficiency_table"]["efficiency_techniques_used"]))} \\\\
\\bottomrule
\\end{{tabularx}}
\\caption{{Efficiency accounting for Part A.}}
\\end{{table}}

\\begin{{table}}[H]
\\centering
\\small
\\begin{{tabularx}}{{\\linewidth}}{{l>{{\\raggedright\\arraybackslash}}X}}
\\toprule
Metric & Part B: ResNet-18 + GlobalNorm \\\\
\\midrule
GPU type & {latex_escape(global_summary["efficiency_table"]["gpu_type"])} \\\\
Total epochs trained & {global_summary["efficiency_table"]["total_epochs_trained"]} \\\\
Training samples / epoch & {global_summary["efficiency_table"]["training_samples_per_epoch"]} \\\\
Trainable parameters & {global_summary["efficiency_table"]["trainable_parameters"]:,} \\\\
Wall-clock training time & {latex_escape(format_seconds(global_summary["efficiency_table"]["wall_clock_training_time_seconds"]))} \\\\
Efficiency techniques used & {latex_escape(", ".join(global_summary["efficiency_table"]["efficiency_techniques_used"]))} \\\\
\\bottomrule
\\end{{tabularx}}
\\caption{{Efficiency accounting for Part B.}}
\\end{{table}}

\\section*{{Curves}}
\\begin{{figure}}[H]
\\centering
\\includegraphics[width=0.9\\linewidth]{{{loss_path.name}}}
\\caption{{Training and validation loss for both models.}}
\\end{{figure}}

\\begin{{figure}}[H]
\\centering
\\includegraphics[width=0.9\\linewidth]{{{acc_path.name}}}
\\caption{{Training and validation top-1 accuracy for both models.}}
\\end{{figure}}

\\section*{{Final Metrics}}
\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lcc}}
\\toprule
Model & Final val top-1 (\\%) & Final val top-5 (\\%) \\\\
\\midrule
Standard ResNet-18 & {standard_final["val_top1"]:.2f} & {standard_final["val_top5"]:.2f} \\\\
ResNet-18 + GlobalNorm & {global_final["val_top1"]:.2f} & {global_final["val_top5"]:.2f} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Final validation metrics after the last epoch.}}
\\end{{table}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lcccc}}
\\toprule
Model & 10\\% & 20\\% & 30\\% & 40\\% \\\\
\\midrule
Standard ResNet-18 & {threshold_lookup(standard_summary, "10")} & {threshold_lookup(standard_summary, "20")} & {threshold_lookup(standard_summary, "30")} & {threshold_lookup(standard_summary, "40")} \\\\
ResNet-18 + GlobalNorm & {threshold_lookup(global_summary, "10")} & {threshold_lookup(global_summary, "20")} & {threshold_lookup(global_summary, "30")} & {threshold_lookup(global_summary, "40")} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Epoch at which each model first reached the requested top-1 thresholds. A dash indicates that the threshold was not reached.}}
\\end{{table}}

\\begin{{table}}[H]
\\centering
\\begin{{tabular}}{{lcccc}}
\\toprule
Model & 10\\% & 20\\% & 30\\% & 40\\% \\\\
\\midrule
Standard ResNet-18 & {threshold_time_lookup(standard_summary, "10")} & {threshold_time_lookup(standard_summary, "20")} & {threshold_time_lookup(standard_summary, "30")} & {threshold_time_lookup(standard_summary, "40")} \\\\
ResNet-18 + GlobalNorm & {threshold_time_lookup(global_summary, "10")} & {threshold_time_lookup(global_summary, "20")} & {threshold_time_lookup(global_summary, "30")} & {threshold_time_lookup(global_summary, "40")} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Wall-clock time to the same validation top-1 thresholds.}}
\\end{{table}}

\\section*{{Comparative Analysis}}
\\textbf{{Accuracy.}} The standard model ended at {standard_final["val_top1"]:.2f}\\% top-1 / {standard_final["val_top5"]:.2f}\\% top-5, while the GlobalNorm model ended at {global_final["val_top1"]:.2f}\\% top-1 / {global_final["val_top5"]:.2f}\\% top-5.

\\textbf{{Convergence speed.}} The epoch-to-threshold and wall-clock tables above show which model first crossed 10\\%, 20\\%, 30\\%, and 40\\% validation top-1 accuracy under the same optimizer, batch size, and data pipeline.

\\textbf{{Training stability.}} Using the standard deviation of successive validation-loss changes as a simple smoothness metric, the baseline scored {smoothness_score(standard_rows):.4f} and the GlobalNorm model scored {smoothness_score(global_rows):.4f}. Lower is smoother.

\\textbf{{Discussion.}} {discussion}

\\section*{{Files Produced}}
The accompanying codebase contains \\texttt{{resnet18\\_standard.py}} for Part A, \\texttt{{resnet18\\_globalnorm.py}} for Part B, the shared training library \\texttt{{vision\\_a2\\_trainlib.py}}, this report in \\texttt{{assignment2\\_report.tex}}, and the generated PDF.

\\end{{document}}
"""
    tex_path.write_text(tex, encoding="utf-8")
    return tex_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the Assignment 2 TeX report from experiment artifacts.")
    parser.add_argument("--standard-dir", type=Path, default=Path("artifacts/resnet18_standard"))
    parser.add_argument("--globalnorm-dir", type=Path, default=Path("artifacts/resnet18_globalnorm"))
    parser.add_argument("--report-dir", type=Path, default=Path("artifacts/report"))
    args = parser.parse_args()

    global REPORT_DIR
    REPORT_DIR = args.report_dir

    standard_rows = load_csv_rows(args.standard_dir / "metrics.csv")
    global_rows = load_csv_rows(args.globalnorm_dir / "metrics.csv")
    standard_summary = load_summary_with_fallback(args.standard_dir)
    global_summary = load_summary_with_fallback(args.globalnorm_dir)
    classes = load_json(args.standard_dir / "classes.json")

    loss_path, acc_path = plot_curves(standard_rows, global_rows)
    tex_path = write_report(
        standard_rows=standard_rows,
        global_rows=global_rows,
        standard_summary=standard_summary,
        global_summary=global_summary,
        classes=classes,
        loss_path=loss_path,
        acc_path=acc_path,
    )
    print(tex_path)


if __name__ == "__main__":
    main()
