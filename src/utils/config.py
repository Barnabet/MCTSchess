"""Configuration management using dataclasses and YAML."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class Config:
    # Model architecture
    input_planes: int = 21
    num_blocks: int = 12
    channels: int = 192
    policy_planes: int = 73
    policy_size: int = 4672  # 73 * 64

    # Supervised training
    supervised_lr: float = 0.1
    supervised_batch_size: int = 1024
    supervised_epochs: int = 10
    supervised_weight_decay: float = 1e-4
    supervised_momentum: float = 0.9
    supervised_lr_milestones: list = field(default_factory=lambda: [3, 6, 8])
    supervised_lr_gamma: float = 0.1
    value_loss_weight: float = 1.0

    # MCTS
    num_simulations: int = 800
    c_puct: float = 2.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    temperature_threshold: int = 30

    # Self-play
    selfplay_games_per_iteration: int = 100
    selfplay_training_epochs: int = 5
    selfplay_lr: float = 0.001
    selfplay_batch_size: int = 512
    replay_buffer_size: int = 500_000
    arena_games: int = 100
    acceptance_threshold: float = 0.55
    num_games_parallel: int = 64
    arena_every_n_iters: int = 5
    sims_per_batch: int = 8
    virtual_loss_c: float = 3.0

    # Hardware
    device: str = "cuda"
    num_workers: int = 4
    use_amp: bool = True
    grad_clip_norm: float = 1.0

    # Paths
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save_yaml(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.dump(asdict(self), f, default_flow_style=False)

    def update(self, overrides: dict) -> "Config":
        for k, v in overrides.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self
