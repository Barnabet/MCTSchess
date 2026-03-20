#!/usr/bin/env python3
"""Entry point for self-play training (Phase 2).

Usage:
    python scripts/train_selfplay.py
    python scripts/train_selfplay.py --pretrained checkpoints/supervised_final.pt
    python scripts/train_selfplay.py --config configs/selfplay.yaml --pretrained checkpoints/supervised_final.pt
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.config import Config
from src.training.reinforcement import train_reinforcement


def main():
    parser = argparse.ArgumentParser(description="Self-play training")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML file")
    parser.add_argument("--pretrained", type=str, default=None, help="Path to pretrained checkpoint")
    parser.add_argument("--device", type=str, help="Override device")
    parser.add_argument("--num-simulations", type=int, help="Override MCTS simulations")
    parser.add_argument("--games-per-iter", type=int, help="Override games per iteration")
    parser.add_argument("--num-games-parallel", type=int, help="Parallel games for batched MCTS")
    parser.add_argument("--arena-games", type=int, help="Override arena games per iteration")
    parser.add_argument("--arena-every", type=int, help="Run arena every N iterations (default: 5)")
    parser.add_argument("--sims-per-batch", type=int, help="Leaves to select per game per GPU call (virtual loss, default: 8)")
    args = parser.parse_args()

    config = Config.from_yaml(args.config)

    overrides = {}
    if args.device:
        overrides["device"] = args.device
    if args.num_simulations:
        overrides["num_simulations"] = args.num_simulations
    if args.games_per_iter:
        overrides["selfplay_games_per_iteration"] = args.games_per_iter
    if args.num_games_parallel:
        overrides["num_games_parallel"] = args.num_games_parallel
    if args.arena_games:
        overrides["arena_games"] = args.arena_games
    if args.arena_every:
        overrides["arena_every_n_iters"] = args.arena_every
    if args.sims_per_batch:
        overrides["sims_per_batch"] = args.sims_per_batch
    config.update(overrides)

    train_reinforcement(config, pretrained_path=args.pretrained)


if __name__ == "__main__":
    main()
