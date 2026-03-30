from __future__ import annotations

import argparse

from vision_a2_trainlib import add_common_args, build_globalnorm_resnet18, config_from_args, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a GlobalNorm ResNet-18 from scratch on ImageNet-500.")
    add_common_args(parser, default_experiment_name="resnet18_globalnorm")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = config_from_args(args)
    run_experiment(config, model_builder=build_globalnorm_resnet18)


if __name__ == "__main__":
    main()
