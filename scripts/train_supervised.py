#!/usr/bin/env python3
"""Entry point for supervised training (Phase 1).

Usage:
    python scripts/train_supervised.py
    python scripts/train_supervised.py --config configs/supervised.yaml
    python scripts/train_supervised.py --data-dir data/processed --epochs 5
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config import Config
from src.training.supervised import train_supervised


def main():
    parser = argparse.ArgumentParser(description="Supervised training")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML file")
    parser.add_argument("--data-dir", type=str, help="Override data directory")
    parser.add_argument("--epochs", type=int, help="Override number of epochs")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--lr", type=float, help="Override learning rate")
    parser.add_argument("--device", type=str, help="Override device (cuda/cpu)")
    parser.add_argument("--checkpoint-dir", type=str, help="Override checkpoint dir")
    parser.add_argument("--num-workers", type=int, help="Override dataloader workers")
    args = parser.parse_args()

    config = Config.from_yaml(args.config)

    # Apply overrides
    overrides = {}
    if args.data_dir:
        overrides["data_dir"] = args.data_dir
    if args.epochs:
        overrides["supervised_epochs"] = args.epochs
    if args.batch_size:
        overrides["supervised_batch_size"] = args.batch_size
    if args.lr:
        overrides["supervised_lr"] = args.lr
    if args.device:
        overrides["device"] = args.device
    if args.checkpoint_dir:
        overrides["checkpoint_dir"] = args.checkpoint_dir
    if args.num_workers:
        overrides["num_workers"] = args.num_workers
    config.update(overrides)

    train_supervised(config)


if __name__ == "__main__":
    main()
