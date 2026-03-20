"""Tests for MCTS components."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import torch
import numpy as np

from src.mcts.node import MCTSNode
from src.mcts.search import MCTS
from src.model.network import ChessNet


def test_node_basics():
    root = MCTSNode()
    assert root.is_root()
    assert root.is_leaf()
    assert root.q_value == 0.0
    assert root.visit_count == 0


def test_node_expand():
    root = MCTSNode()
    priors = {chess.Move.from_uci("e2e4"): 0.3, chess.Move.from_uci("d2d4"): 0.7}
    root.expand(priors)
    assert not root.is_leaf()
    assert len(root.children) == 2
    assert root.children[chess.Move.from_uci("e2e4")].prior == 0.3


def test_node_backup():
    root = MCTSNode()
    child = MCTSNode(parent=root, move=chess.Move.from_uci("e2e4"), prior=0.5)
    root.children[chess.Move.from_uci("e2e4")] = child

    # Backup value 0.6 from child's perspective
    child.backup(0.6)

    assert child.visit_count == 1
    assert child.total_value == 0.6
    assert root.visit_count == 1
    assert root.total_value == -0.6  # Negated for parent


def test_puct_selection():
    root = MCTSNode()
    root.visit_count = 10

    child1 = MCTSNode(parent=root, move=chess.Move.from_uci("e2e4"), prior=0.5)
    child1.visit_count = 5
    child1.total_value = 2.0  # Q = 0.4

    child2 = MCTSNode(parent=root, move=chess.Move.from_uci("d2d4"), prior=0.5)
    child2.visit_count = 1
    child2.total_value = 0.8  # Q = 0.8

    root.children = {
        chess.Move.from_uci("e2e4"): child1,
        chess.Move.from_uci("d2d4"): child2,
    }

    # With c_puct=2.5, child2 should have higher PUCT due to fewer visits
    selected = root.select_child(c_puct=2.5)
    assert selected == child2, "Should select less-visited node with high Q"


def test_mcts_search_runs():
    """Smoke test: MCTS should run without crashing."""
    model = ChessNet(input_planes=21, num_blocks=2, channels=32)
    model.eval()

    mcts = MCTS(
        network=model,
        c_puct=2.5,
        num_simulations=10,  # Very few for testing
        device="cpu",
    )

    board = chess.Board()
    visit_counts = mcts.search(board, add_noise=True)
    assert visit_counts.shape == (4672,)
    assert visit_counts.sum() > 0


def test_mcts_action_probs():
    model = ChessNet(input_planes=21, num_blocks=2, channels=32)
    model.eval()

    mcts = MCTS(
        network=model,
        c_puct=2.5,
        num_simulations=20,
        device="cpu",
    )

    board = chess.Board()
    action_probs, visit_counts = mcts.get_action_probs(board, temperature=1.0)
    assert action_probs.shape == (4672,)
    assert abs(action_probs.sum() - 1.0) < 1e-4, f"Probs sum to {action_probs.sum()}"

    # Greedy
    action_probs_greedy, _ = mcts.get_action_probs(board, temperature=0.001)
    assert action_probs_greedy.max() == 1.0  # One-hot


if __name__ == "__main__":
    test_node_basics()
    test_node_expand()
    test_node_backup()
    test_puct_selection()
    test_mcts_search_runs()
    test_mcts_action_probs()
    print("All MCTS tests passed!")
