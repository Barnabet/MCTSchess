"""Loss functions for chess network training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChessLoss(nn.Module):
    """Combined policy + value loss.

    L = cross_entropy(masked_policy, target_move) + value_weight * MSE(value, target_value)
    """

    def __init__(self, value_weight: float = 1.0):
        super().__init__()
        self.value_weight = value_weight

    def forward(
        self,
        policy_logits: torch.Tensor,
        value: torch.Tensor,
        target_policy: torch.Tensor,
        target_value: torch.Tensor,
        legal_mask: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            policy_logits: (batch, 4672) raw logits
            value: (batch,) predicted values
            target_policy: (batch,) move indices for supervised, or (batch, 4672) distributions for self-play
            target_value: (batch,) target values in [-1, 1]
            legal_mask: (batch, 4672) optional mask for illegal moves

        Returns:
            dict with 'total', 'policy', 'value' losses
        """
        # Mask illegal moves
        if legal_mask is not None:
            policy_logits = policy_logits.masked_fill(legal_mask == 0, float("-inf"))

        # Policy loss
        if target_policy.dim() == 1:
            # Supervised: target is move index
            policy_loss = F.cross_entropy(policy_logits, target_policy.long())
        else:
            # Self-play: target is probability distribution
            log_probs = F.log_softmax(policy_logits, dim=-1)
            policy_loss = -torch.sum(target_policy * log_probs, dim=-1).mean()

        # Value loss
        value_loss = F.mse_loss(value, target_value)

        total_loss = policy_loss + self.value_weight * value_loss

        return {
            "total": total_loss,
            "policy": policy_loss.detach(),
            "value": value_loss.detach(),
        }
