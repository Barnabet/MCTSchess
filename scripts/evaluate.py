#!/usr/bin/env python3
"""Evaluate two models against each other in an arena.

Usage:
    python scripts/evaluate.py --model1 checkpoints/supervised_final.pt --model2 checkpoints/selfplay_best_iter_10.pt
    python scripts/evaluate.py --model1 checkpoints/model_a.pt --model2 checkpoints/model_b.pt --games 200
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.model.network import ChessNet
from src.evaluation.arena import Arena
from src.utils.config import Config


def load_model(checkpoint_path, config, device):
    model = ChessNet(
        input_planes=config.input_planes,
        num_blocks=config.num_blocks,
        channels=config.channels,
        policy_planes=config.policy_planes,
    )
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description="Arena evaluation")
    parser.add_argument("--model1", required=True, help="First model checkpoint")
    parser.add_argument("--model2", required=True, help="Second model checkpoint")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file")
    parser.add_argument("--games", type=int, default=100, help="Number of games")
    parser.add_argument("--simulations", type=int, default=400, help="MCTS simulations")
    parser.add_argument("--device", default="cuda", help="Device")
    args = parser.parse_args()

    config = Config.from_yaml(args.config)

    print(f"Loading model 1: {args.model1}")
    model1 = load_model(args.model1, config, args.device)
    print(f"Loading model 2: {args.model2}")
    model2 = load_model(args.model2, config, args.device)

    arena = Arena(
        model1=model1,
        model2=model2,
        num_simulations=args.simulations,
        c_puct=config.c_puct,
        device=args.device,
    )

    print(f"\nPlaying {args.games} games...")
    wins, losses, draws = arena.play_matches(args.games)
    total = wins + losses + draws
    win_rate = (wins + 0.5 * draws) / total

    print(f"\nResults (Model 1 vs Model 2):")
    print(f"  Wins:   {wins}")
    print(f"  Losses: {losses}")
    print(f"  Draws:  {draws}")
    print(f"  Win rate: {win_rate:.3f}")


if __name__ == "__main__":
    main()
