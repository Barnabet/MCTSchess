"""Phase 2: Self-play reinforcement learning (AlphaZero-style)."""

import torch
import numpy as np
from collections import deque
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.model.network import ChessNet
from src.model.losses import ChessLoss
from src.data.dataset import SelfPlayDataset
from src.mcts.search import MCTS
from src.mcts.selfplay import generate_selfplay_games
from src.mcts.batched_selfplay import BatchedMCTS
from src.training.trainer import Trainer
from src.evaluation.arena import Arena
from src.utils.config import Config


def selfplay_loss_fn(model, batch, device):
    """Compute loss for a self-play training batch."""
    boards, target_policies, target_values = batch
    boards = boards.to(device)
    target_policies = target_policies.to(device)
    target_values = target_values.to(device)

    policy_logits, value = model(boards)

    loss_fn = ChessLoss(value_weight=1.0)
    return loss_fn(policy_logits, value, target_policies, target_values)


def train_reinforcement(config: Config, pretrained_path: str = None):
    """Run AlphaZero-style self-play training.

    Args:
        config: training configuration
        pretrained_path: optional path to supervised pretrained checkpoint
    """
    # Initialize model
    model = ChessNet(
        input_planes=config.input_planes,
        num_blocks=config.num_blocks,
        channels=config.channels,
        policy_planes=config.policy_planes,
    )

    # Load pretrained weights if available
    if pretrained_path:
        state = torch.load(pretrained_path, map_location=config.device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        print(f"Loaded pretrained model from {pretrained_path}")

    model = model.to(config.device)

    # Optimizer
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config.selfplay_lr,
        momentum=config.supervised_momentum,
        weight_decay=config.supervised_weight_decay,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=config.device,
        use_amp=config.use_amp,
        grad_clip_norm=config.grad_clip_norm,
        checkpoint_dir=config.checkpoint_dir,
        log_dir=config.log_dir,
        run_name="selfplay",
    )

    # Keep best model for arena comparison
    best_model = ChessNet(
        input_planes=config.input_planes,
        num_blocks=config.num_blocks,
        channels=config.channels,
        policy_planes=config.policy_planes,
    ).to(config.device)
    best_model.load_state_dict(model.state_dict())
    best_model.eval()

    # Replay buffer
    replay_buffer = deque(maxlen=config.replay_buffer_size)

    iteration = 0
    while True:
        iteration += 1
        print(f"\n{'='*60}")
        print(f"Self-play iteration {iteration}")
        print(f"{'='*60}")

        # Phase 1: Generate self-play games (batched for GPU efficiency)
        print(f"Generating {config.selfplay_games_per_iteration} self-play games...")
        model.eval()
        batched_mcts = BatchedMCTS(
            network=model,
            num_games_parallel=config.num_games_parallel,
            num_simulations=config.num_simulations,
            c_puct=config.c_puct,
            dirichlet_alpha=config.dirichlet_alpha,
            dirichlet_epsilon=config.dirichlet_epsilon,
            temperature_threshold=config.temperature_threshold,
            device=config.device,
            sims_per_batch=config.sims_per_batch,
            virtual_loss_c=config.virtual_loss_c,
        )
        new_data = batched_mcts.generate_games(config.selfplay_games_per_iteration)
        replay_buffer.extend(new_data)
        print(f"Generated {len(new_data)} positions, buffer size: {len(replay_buffer)}")

        # Phase 2: Train on replay buffer
        print("Training on replay buffer...")
        dataset = SelfPlayDataset(list(replay_buffer))
        loader = DataLoader(
            dataset,
            batch_size=config.selfplay_batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=True,
            drop_last=True,
        )

        model.train()
        for epoch in range(config.selfplay_training_epochs):
            epoch_loss = 0
            num_batches = 0
            for batch in loader:
                losses = trainer.train_step(batch, selfplay_loss_fn)
                epoch_loss += losses["total"]
                num_batches += 1
            avg_loss = epoch_loss / max(num_batches, 1)
            print(f"  Epoch {epoch+1}/{config.selfplay_training_epochs}: loss={avg_loss:.4f}")
            trainer.log_metrics({"loss": avg_loss}, prefix=f"selfplay_epoch")

        # Phase 3: Arena evaluation (every N iterations)
        if iteration % config.arena_every_n_iters == 0:
            print(f"Arena evaluation ({config.arena_games} games)...")
            model.eval()
            arena = Arena(
                model1=model,
                model2=best_model,
                num_simulations=max(config.num_simulations // 2, 100),
                c_puct=config.c_puct,
                device=config.device,
            )
            wins, losses, draws = arena.play_matches(config.arena_games)
            total_games = wins + losses + draws
            win_rate = (wins + 0.5 * draws) / total_games if total_games > 0 else 0.5

            print(f"  New model: {wins}W / {losses}L / {draws}D (win_rate={win_rate:.3f})")
            trainer.log_metrics({
                "win_rate": win_rate,
                "wins": wins,
                "losses": losses,
                "draws": draws,
            }, prefix="arena")

            # Accept or reject new model
            if win_rate >= config.acceptance_threshold:
                print(f"  Accepted! New model becomes best (win_rate={win_rate:.3f} >= {config.acceptance_threshold})")
                best_model.load_state_dict(model.state_dict())
                trainer.save_checkpoint(f"selfplay_best_iter_{iteration}")
            else:
                print(f"  Rejected. Keeping previous best (win_rate={win_rate:.3f} < {config.acceptance_threshold})")
                model.load_state_dict(best_model.state_dict())
        else:
            # No arena — keep training. Do NOT update best_model here;
            # best_model must only change when the arena accepts the new model.
            print(f"  Skipping arena (runs every {config.arena_every_n_iters} iters)")

        trainer.save_checkpoint(f"selfplay_iter_{iteration}")
