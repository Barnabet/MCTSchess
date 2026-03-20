"""
Dual-head ResNet for chess: policy head + value head.

Architecture:
  - Input conv: input_planes -> channels
  - N residual blocks
  - Policy head: 1x1 conv -> 73 planes -> flatten to 4672 logits
  - Value head: 1x1 conv -> 32 -> flatten -> FC -> 256 -> FC -> 1 -> tanh
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.residual_block import ResidualBlock


class ChessNet(nn.Module):

    def __init__(
        self,
        input_planes: int = 21,
        num_blocks: int = 12,
        channels: int = 192,
        policy_planes: int = 73,
    ):
        super().__init__()
        self.policy_planes = policy_planes
        self.channels = channels

        # Input block
        self.input_conv = nn.Conv2d(input_planes, channels, 3, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(channels)

        # Residual tower
        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(channels) for _ in range(num_blocks)]
        )

        # Policy head
        self.policy_conv = nn.Conv2d(channels, policy_planes, 1, bias=True)

        # Value head
        self.value_conv = nn.Conv2d(channels, 32, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(32)
        self.value_fc1 = nn.Linear(32 * 64, 256)
        self.value_fc2 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (batch, input_planes, 8, 8) board tensor

        Returns:
            policy_logits: (batch, 4672) raw logits for move probabilities
            value: (batch,) position evaluation in [-1, 1]
        """
        # Shared trunk
        out = torch.relu(self.input_bn(self.input_conv(x)))
        out = self.residual_blocks(out)

        # Policy head
        policy = self.policy_conv(out)  # (batch, 73, 8, 8)
        policy = policy.view(-1, self.policy_planes * 64)  # (batch, 4672)

        # Value head
        value = torch.relu(self.value_bn(self.value_conv(out)))  # (batch, 32, 8, 8)
        value = value.view(-1, 32 * 64)  # (batch, 2048)
        value = torch.relu(self.value_fc1(value))  # (batch, 256)
        value = torch.tanh(self.value_fc2(value))  # (batch, 1)
        value = value.squeeze(-1)  # (batch,)

        return policy, value

    def predict(self, x: torch.Tensor, legal_mask: torch.Tensor = None):
        """Run inference with optional legal move masking.

        Args:
            x: (batch, input_planes, 8, 8)
            legal_mask: (batch, 4672) binary mask, 1 for legal moves

        Returns:
            policy_probs: (batch, 4672) softmax probabilities (masked)
            value: (batch,) in [-1, 1]
        """
        policy_logits, value = self.forward(x)

        if legal_mask is not None:
            # Set illegal moves to -inf before softmax
            policy_logits = policy_logits.masked_fill(legal_mask == 0, float("-inf"))

        policy_probs = F.softmax(policy_logits, dim=-1)
        return policy_probs, value

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
