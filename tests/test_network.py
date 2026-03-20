"""Tests for the neural network."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.model.network import ChessNet
from src.model.losses import ChessLoss


def test_forward_shape():
    model = ChessNet(input_planes=21, num_blocks=2, channels=64)
    x = torch.randn(4, 21, 8, 8)
    policy, value = model(x)
    assert policy.shape == (4, 4672), f"Policy shape: {policy.shape}"
    assert value.shape == (4,), f"Value shape: {value.shape}"


def test_value_range():
    model = ChessNet(input_planes=21, num_blocks=2, channels=64)
    x = torch.randn(8, 21, 8, 8)
    _, value = model(x)
    assert (value >= -1).all() and (value <= 1).all(), "Value should be in [-1, 1]"


def test_predict_with_mask():
    model = ChessNet(input_planes=21, num_blocks=2, channels=64)
    model.eval()
    x = torch.randn(2, 21, 8, 8)
    mask = torch.zeros(2, 4672)
    mask[0, :20] = 1  # Only 20 legal moves for batch item 0
    mask[1, :30] = 1  # 30 for batch item 1

    with torch.no_grad():
        probs, value = model.predict(x, mask)

    assert probs.shape == (2, 4672)
    # Probabilities for illegal moves should be ~0
    assert probs[0, 20:].sum() < 1e-5
    assert probs[1, 30:].sum() < 1e-5
    # Sum of legal move probs should be ~1
    assert abs(probs[0, :20].sum() - 1.0) < 1e-4
    assert abs(probs[1, :30].sum() - 1.0) < 1e-4


def test_loss_supervised():
    model = ChessNet(input_planes=21, num_blocks=2, channels=64)
    x = torch.randn(4, 21, 8, 8)
    policy, value = model(x)

    target_moves = torch.randint(0, 4672, (4,))
    target_values = torch.randn(4).clamp(-1, 1)

    loss_fn = ChessLoss(value_weight=1.0)
    losses = loss_fn(policy, value, target_moves, target_values)

    assert "total" in losses
    assert "policy" in losses
    assert "value" in losses
    assert losses["total"].requires_grad


def test_loss_selfplay():
    model = ChessNet(input_planes=21, num_blocks=2, channels=64)
    x = torch.randn(4, 21, 8, 8)
    policy, value = model(x)

    # Self-play target: distribution
    target_policy = torch.softmax(torch.randn(4, 4672), dim=-1)
    target_values = torch.randn(4).clamp(-1, 1)

    loss_fn = ChessLoss()
    losses = loss_fn(policy, value, target_policy, target_values)
    assert losses["total"].requires_grad


def test_gradient_flow():
    model = ChessNet(input_planes=21, num_blocks=2, channels=64)
    x = torch.randn(2, 21, 8, 8)
    policy, value = model(x)

    target_moves = torch.randint(0, 4672, (2,))
    target_values = torch.tensor([1.0, -1.0])

    loss_fn = ChessLoss()
    losses = loss_fn(policy, value, target_moves, target_values)
    losses["total"].backward()

    # Check gradients exist for key layers
    assert model.input_conv.weight.grad is not None
    assert model.value_fc2.weight.grad is not None
    assert model.policy_conv.weight.grad is not None


def test_parameter_count():
    model = ChessNet(input_planes=21, num_blocks=12, channels=192)
    params = model.count_parameters()
    print(f"Full model parameters: {params:,}")
    # Should be roughly 12M
    assert 5_000_000 < params < 15_000_000, f"Unexpected param count: {params}"


if __name__ == "__main__":
    test_forward_shape()
    test_value_range()
    test_predict_with_mask()
    test_loss_supervised()
    test_loss_selfplay()
    test_gradient_flow()
    test_parameter_count()
    print("All network tests passed!")
