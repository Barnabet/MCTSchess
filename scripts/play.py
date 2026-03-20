#!/usr/bin/env python3
"""Play interactively against the engine.

Usage:
    python scripts/play.py --checkpoint checkpoints/supervised_final.pt
    python scripts/play.py --checkpoint checkpoints/selfplay_best_iter_10.pt --no-mcts
    python scripts/play.py --checkpoint checkpoints/supervised_final.pt --color black
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import torch

from src.model.network import ChessNet
from src.utils.config import Config
from src.evaluation.play import interactive_play


def main():
    parser = argparse.ArgumentParser(description="Play against the chess engine")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    parser.add_argument("--config", default="configs/default.yaml", help="Config file")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--no-mcts", action="store_true", help="Use raw network output (faster but weaker)")
    parser.add_argument("--simulations", type=int, default=400, help="MCTS simulations per move")
    parser.add_argument("--color", choices=["white", "black"], default="white", help="Your color")
    args = parser.parse_args()

    config = Config.from_yaml(args.config)

    model = ChessNet(
        input_planes=config.input_planes,
        num_blocks=config.num_blocks,
        channels=config.channels,
        policy_planes=config.policy_planes,
    )

    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model = model.to(args.device)
    model.eval()

    human_color = chess.WHITE if args.color == "white" else chess.BLACK

    interactive_play(
        model=model,
        device=args.device,
        use_mcts=not args.no_mcts,
        num_simulations=args.simulations,
        human_color=human_color,
    )


if __name__ == "__main__":
    main()
