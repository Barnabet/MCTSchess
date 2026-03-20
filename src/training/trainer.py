"""Shared training utilities: checkpointing, logging, AMP."""

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from typing import Optional
import time


class Trainer:
    """Base trainer with checkpointing, logging, and mixed precision."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = "cuda",
        use_amp: bool = True,
        grad_clip_norm: float = 1.0,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "logs",
        run_name: Optional[str] = None,
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.device = device
        self.grad_clip_norm = grad_clip_norm

        # Mixed precision
        self.use_amp = use_amp and device == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None

        # Paths
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Tensorboard
        if run_name is None:
            run_name = f"run_{int(time.time())}"
        self.writer = SummaryWriter(log_dir=str(Path(log_dir) / run_name))
        self.global_step = 0

    def train_step(self, batch, loss_fn) -> dict:
        """Execute a single training step.

        Args:
            batch: tuple of tensors from the dataloader
            loss_fn: callable that takes model outputs and batch, returns loss dict

        Returns:
            dict of loss values (detached)
        """
        self.model.train()
        self.optimizer.zero_grad()

        if self.use_amp:
            with torch.amp.autocast("cuda"):
                losses = loss_fn(self.model, batch, self.device)
            self.scaler.scale(losses["total"]).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            losses = loss_fn(self.model, batch, self.device)
            losses["total"].backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()

        self.global_step += 1
        return {k: v.item() if hasattr(v, "item") else v for k, v in losses.items()}

    def log_metrics(self, metrics: dict, prefix: str = "train"):
        """Log metrics to tensorboard."""
        for k, v in metrics.items():
            self.writer.add_scalar(f"{prefix}/{k}", v, self.global_step)

    def save_checkpoint(self, name: str, extra: dict = None):
        """Save model checkpoint."""
        state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
        }
        if self.scaler:
            state["scaler_state_dict"] = self.scaler.state_dict()
        if extra:
            state.update(extra)

        path = self.checkpoint_dir / f"{name}.pt"
        torch.save(state, path)
        return path

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.global_step = state.get("global_step", 0)
        if self.scaler and "scaler_state_dict" in state:
            self.scaler.load_state_dict(state["scaler_state_dict"])
        return state
