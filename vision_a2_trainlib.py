from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shlex
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from PIL import ImageFile, UnidentifiedImageError
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets.folder import default_loader
from torchvision.models import resnet18
from torchvision.models.resnet import BasicBlock, ResNet


DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_THRESHOLDS = (10.0, 20.0, 30.0, 40.0)
ImageFile.LOAD_TRUNCATED_IMAGES = True


class ManifestImageDataset(Dataset):
    def __init__(self, root: str, transform: Callable | None = None) -> None:
        self.root = Path(root).resolve()
        self.transform = transform
        self.loader = default_loader
        self.classes = sorted(entry.name for entry in self.root.iterdir() if entry.is_dir())
        self.class_to_idx = {class_name: index for index, class_name in enumerate(self.classes)}
        self.manifest_path = self.root.parent / f"{self.root.name}_manifest.tsv"
        self.bad_files_path = self.root.parent / f"{self.root.name}_bad_files.txt"
        self.known_bad_files = self._load_bad_files()
        self.samples = self._load_or_build_manifest()
        self.targets = [target for _, target in self.samples]

    def _load_bad_files(self) -> set[str]:
        if not self.bad_files_path.exists():
            return set()
        with self.bad_files_path.open("r", encoding="utf-8") as handle:
            return {line.strip() for line in handle if line.strip()}

    def _load_or_build_manifest(self) -> list[tuple[str, int]]:
        if not self.manifest_path.exists():
            self._build_manifest()

        samples: list[tuple[str, int]] = []
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                relative_path = line.strip()
                if not relative_path or relative_path in self.known_bad_files:
                    continue
                class_name = relative_path.split("/", 1)[0]
                class_index = self.class_to_idx.get(class_name)
                if class_index is None:
                    continue
                samples.append((str(self.root / relative_path), class_index))
        return samples

    def _build_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        command = (
            f"cd {shlex.quote(str(self.root))} && "
            "find . -mindepth 2 -maxdepth 2 -type f -printf '%P\\n' | LC_ALL=C sort"
        )
        result = subprocess.run(
            ["bash", "-lc", command],
            check=True,
            capture_output=True,
            text=True,
        )
        temp_path = self.manifest_path.with_suffix(".tmp")
        temp_path.write_text(result.stdout, encoding="utf-8")
        temp_path.replace(self.manifest_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        max_attempts = min(16, len(self.samples))
        for _ in range(max_attempts):
            path, target = self.samples[index]
            relative_path = str(Path(path).relative_to(self.root))
            if relative_path in self.known_bad_files:
                index = (index + 1) % len(self.samples)
                continue
            try:
                sample = self.loader(path)
                if self.transform is not None:
                    sample = self.transform(sample)
                return sample, target
            except (UnidentifiedImageError, OSError) as exc:
                self.known_bad_files.add(relative_path)
                with self.bad_files_path.open("a", encoding="utf-8") as handle:
                    handle.write(f"{relative_path}\n")
                print(f"skipping_corrupt_image path={relative_path} error={exc}", file=sys.stderr, flush=True)
                index = (index + 1) % len(self.samples)

        raise RuntimeError(f"Unable to load a valid image after {max_attempts} attempts starting at index {index}.")


@dataclass
class ExperimentConfig:
    experiment_name: str
    output_root: str = "artifacts"
    train_dir: str = "data/imagenet500/train"
    val_dir: str = "data/imagenet500/val"
    epochs: int = 15
    batch_size: int = 512
    learning_rate: float = 0.2
    min_learning_rate: float = 1e-4
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 1e-4
    workers: int = 16
    seed: int = 42
    image_size: int = 224
    warmup_epochs: int = 1
    label_smoothing: float = 0.0
    use_amp: bool = True
    use_channels_last: bool = True
    print_frequency: int = 50
    max_train_batches: int | None = None
    max_val_batches: int | None = None
    resume: str | None = None

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_name


class GlobalNorm(nn.Module):
    def __init__(self, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The assignment-defined GlobalNorm rescales each sample by the L2 norm over CxHxW.
        denom = torch.linalg.vector_norm(x.float(), ord=2, dim=(1, 2, 3), keepdim=True).clamp_min(self.eps)
        return x / denom.to(dtype=x.dtype)


class GlobalNormBasicBlock(BasicBlock):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.global_norm1 = GlobalNorm()
        self.global_norm2 = GlobalNorm()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.global_norm1(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        out = self.global_norm2(out)
        return out


class GlobalNormResNet18(ResNet):
    def __init__(self, num_classes: int) -> None:
        super().__init__(GlobalNormBasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        self.stem_global_norm = GlobalNorm()

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        # The PDF requires inserting GlobalNorm after every ReLU, including the stem.
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.stem_global_norm(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def build_standard_resnet18(num_classes: int) -> nn.Module:
    return resnet18(weights=None, num_classes=num_classes)


def build_globalnorm_resnet18(num_classes: int) -> nn.Module:
    return GlobalNormResNet18(num_classes=num_classes)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)


def accuracy_at_k(logits: torch.Tensor, targets: torch.Tensor, topk: tuple[int, ...]) -> list[torch.Tensor]:
    max_k = max(topk)
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1))
    return [correct[:k].any(dim=0).float().sum() for k in topk]


def cosine_warmup_lr(config: ExperimentConfig, epoch_index: int) -> float:
    if config.epochs <= 1:
        return config.learning_rate
    if epoch_index < config.warmup_epochs:
        return config.learning_rate * float(epoch_index + 1) / float(max(1, config.warmup_epochs))
    cosine_progress = (epoch_index - config.warmup_epochs) / float(max(1, config.epochs - config.warmup_epochs - 1))
    cosine_value = 0.5 * (1.0 + math.cos(math.pi * cosine_progress))
    return config.min_learning_rate + cosine_value * (config.learning_rate - config.min_learning_rate)


def save_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(DEFAULT_IMAGENET_MEAN, DEFAULT_IMAGENET_STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(DEFAULT_IMAGENET_MEAN, DEFAULT_IMAGENET_STD),
        ]
    )
    return train_transform, val_transform


def create_dataloaders(config: ExperimentConfig) -> tuple[DataLoader, DataLoader, list[str]]:
    train_transform, val_transform = build_transforms(config.image_size)
    train_dataset = ManifestImageDataset(config.train_dir, transform=train_transform)
    val_dataset = ManifestImageDataset(config.val_dir, transform=val_transform)
    if train_dataset.classes != val_dataset.classes:
        raise ValueError("Train and validation class lists do not match.")

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    common_loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": config.workers > 0,
        "worker_init_fn": seed_worker,
        "prefetch_factor": 4 if config.workers > 0 else None,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common_loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **common_loader_kwargs,
    )
    return train_loader, val_loader, train_dataset.classes


def maybe_channels_last(x: torch.Tensor, enabled: bool) -> torch.Tensor:
    if enabled and x.ndim == 4:
        return x.contiguous(memory_format=torch.channels_last)
    return x


def maybe_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_optimizer(config: ExperimentConfig, model: nn.Module) -> torch.optim.Optimizer:
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    raise ValueError(f"Unsupported optimizer: {config.optimizer}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    amp_dtype: torch.dtype | None,
    use_channels_last: bool,
    print_frequency: int,
    max_batches: int | None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_examples = 0

    start_time = time.perf_counter()
    for batch_index, (images, targets) in enumerate(loader, start=1):
        if max_batches is not None and batch_index > max_batches:
            break

        images = maybe_channels_last(images.to(device, non_blocking=True), use_channels_last)
        targets = targets.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=amp_dtype is not None,
            dtype=amp_dtype if amp_dtype is not None else torch.float32,
        ):
            logits = model(images)
            loss = criterion(logits, targets)

        if training:
            loss.backward()
            optimizer.step()

        top1, top5 = accuracy_at_k(logits, targets, topk=(1, 5))
        batch_size = targets.size(0)
        total_examples += batch_size
        total_loss += loss.item() * batch_size
        total_top1 += float(top1.item())
        total_top5 += float(top5.item())

        if batch_index % print_frequency == 0:
            elapsed = time.perf_counter() - start_time
            samples_per_second = total_examples / max(elapsed, 1e-6)
            mode_name = "train" if training else "eval"
            print(
                f"[{mode_name}] batch={batch_index:04d} "
                f"loss={total_loss / total_examples:.4f} "
                f"top1={100.0 * total_top1 / total_examples:.2f} "
                f"top5={100.0 * total_top5 / total_examples:.2f} "
                f"samples_per_s={samples_per_second:.1f}",
                flush=True,
            )

    maybe_sync()
    elapsed = time.perf_counter() - start_time
    return {
        "loss": total_loss / max(total_examples, 1),
        "top1": 100.0 * total_top1 / max(total_examples, 1),
        "top5": 100.0 * total_top5 / max(total_examples, 1),
        "num_examples": float(total_examples),
        "epoch_seconds": elapsed,
        "samples_per_second": total_examples / max(elapsed, 1e-6),
    }


def threshold_epochs(metrics: list[dict[str, float]], thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS) -> dict[str, int | None]:
    result: dict[str, int | None] = {}
    for threshold in thresholds:
        reached_epoch = next((int(row["epoch"]) for row in metrics if row["val_top1"] >= threshold), None)
        result[f"{threshold:.0f}"] = reached_epoch
    return result


def threshold_wall_clock_seconds(
    metrics: list[dict[str, float]], thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    elapsed = 0.0
    pending = set(thresholds)
    for row in metrics:
        elapsed += row["train_epoch_seconds"] + row["val_epoch_seconds"]
        for threshold in list(pending):
            if row["val_top1"] >= threshold:
                result[f"{threshold:.0f}"] = elapsed
                pending.remove(threshold)
    for threshold in pending:
        result[f"{threshold:.0f}"] = None
    return result


def save_metrics_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_metrics_csv(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, float]] = []
        for row in reader:
            rows.append({key: float(value) for key, value in row.items()})
        return rows


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    epoch: int,
    best_val_top1: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "best_val_top1": best_val_top1,
        },
        path,
    )


def run_experiment(config: ExperimentConfig, model_builder: Callable[[int], nn.Module]) -> Path:
    set_seed(config.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, class_names = create_dataloaders(config)
    num_classes = len(class_names)
    if num_classes != 500:
        raise ValueError(f"Expected 500 classes, found {num_classes}.")
    save_json(output_dir / "classes.json", class_names)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (config.use_amp and device.type == "cuda") else None

    model = model_builder(num_classes)
    if config.use_channels_last:
        model = model.to(memory_format=torch.channels_last)
    model = model.to(device)

    optimizer = build_optimizer(config, model)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    metrics_path = output_dir / "metrics.csv"
    rows: list[dict[str, float]] = []
    best_val_top1 = -1.0
    start_epoch_index = 0

    if config.resume is not None:
        checkpoint = torch.load(config.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_val_top1 = float(checkpoint.get("best_val_top1", -1.0))
        start_epoch_index = int(checkpoint["epoch"])
        if metrics_path.exists():
            rows = load_metrics_csv(metrics_path)
        print(f"resuming_from={config.resume} start_epoch={start_epoch_index + 1}", flush=True)

    summary = {
        "experiment_name": config.experiment_name,
        "train_dir": config.train_dir,
        "val_dir": config.val_dir,
        "device": str(device),
        "amp_dtype": None if amp_dtype is None else str(amp_dtype).split(".")[-1],
        "num_classes": num_classes,
        "num_train_images": len(train_loader.dataset),
        "num_val_images": len(val_loader.dataset),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "efficiency_techniques": [
            "mixed_precision_bfloat16" if amp_dtype is not None else "none",
            "cosine_learning_rate_schedule",
            "channels_last_memory_format" if config.use_channels_last else "contiguous_memory_format",
            "tf32_matmul_on_ampere",
        ],
        "config": asdict(config),
    }
    save_json(output_dir / "experiment_config.json", summary)

    started_at = time.perf_counter()
    for epoch_index in range(start_epoch_index, config.epochs):
        epoch_number = epoch_index + 1
        lr = cosine_warmup_lr(config, epoch_index)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        print(f"epoch={epoch_number}/{config.epochs} lr={lr:.6f}", flush=True)
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            amp_dtype=amp_dtype,
            use_channels_last=config.use_channels_last,
            print_frequency=config.print_frequency,
            max_batches=config.max_train_batches,
        )
        with torch.no_grad():
            val_metrics = run_epoch(
                model=model,
                loader=val_loader,
                device=device,
                criterion=criterion,
                optimizer=None,
                amp_dtype=amp_dtype,
                use_channels_last=config.use_channels_last,
                print_frequency=config.print_frequency,
                max_batches=config.max_val_batches,
            )

        row = {
            "epoch": float(epoch_number),
            "learning_rate": lr,
            "train_loss": train_metrics["loss"],
            "train_top1": train_metrics["top1"],
            "train_top5": train_metrics["top5"],
            "train_epoch_seconds": train_metrics["epoch_seconds"],
            "val_loss": val_metrics["loss"],
            "val_top1": val_metrics["top1"],
            "val_top5": val_metrics["top5"],
            "val_epoch_seconds": val_metrics["epoch_seconds"],
        }
        rows.append(row)
        save_metrics_csv(metrics_path, rows)
        improved = val_metrics["top1"] > best_val_top1
        if improved:
            best_val_top1 = val_metrics["top1"]
        save_checkpoint(output_dir / "checkpoint_last.pt", model, optimizer, config, epoch_number, best_val_top1)

        if improved:
            save_checkpoint(output_dir / "checkpoint_best.pt", model, optimizer, config, epoch_number, best_val_top1)

        print(
            f"epoch={epoch_number} "
            f"train_loss={train_metrics['loss']:.4f} train_top1={train_metrics['top1']:.2f} "
            f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1']:.2f} val_top5={val_metrics['top5']:.2f}",
            flush=True,
        )

    maybe_sync()
    finished_at = time.perf_counter()
    final_report = {
        "experiment_name": config.experiment_name,
        "config": asdict(config),
        "device": str(device),
        "amp_dtype": None if amp_dtype is None else str(amp_dtype).split(".")[-1],
        "best_val_top1": best_val_top1,
        "final_epoch": rows[-1] if rows else {},
        "threshold_epochs": threshold_epochs(rows),
        "threshold_wall_clock_seconds": threshold_wall_clock_seconds(rows),
        "total_wall_clock_seconds": finished_at - started_at,
        "efficiency_table": {
            "gpu_type": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "total_epochs_trained": config.epochs,
            "training_samples_per_epoch": len(train_loader.dataset),
            "trainable_parameters": summary["trainable_parameters"],
            "wall_clock_training_time_seconds": finished_at - started_at,
            "efficiency_techniques_used": summary["efficiency_techniques"],
        },
    }
    save_json(output_dir / "summary.json", final_report)
    return output_dir


def add_common_args(parser: argparse.ArgumentParser, default_experiment_name: str) -> None:
    parser.add_argument("--experiment-name", type=str, default=default_experiment_name)
    parser.add_argument("--output-root", type=str, default="artifacts")
    parser.add_argument("--train-dir", type=str, default="data/imagenet500/train")
    parser.add_argument("--val-dir", type=str, default="data/imagenet500/val")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.2)
    parser.add_argument("--min-learning-rate", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--disable-amp", action="store_true")
    parser.add_argument("--disable-channels-last", action="store_true")
    parser.add_argument("--print-frequency", type=int, default=50)
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)


def config_from_args(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name=args.experiment_name,
        output_root=args.output_root,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        min_learning_rate=args.min_learning_rate,
        optimizer=args.optimizer,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        workers=args.workers,
        seed=args.seed,
        image_size=args.image_size,
        warmup_epochs=args.warmup_epochs,
        label_smoothing=args.label_smoothing,
        use_amp=not args.disable_amp,
        use_channels_last=not args.disable_channels_last,
        print_frequency=args.print_frequency,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
        resume=args.resume,
    )
