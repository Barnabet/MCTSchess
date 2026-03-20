"""
Monte Carlo Tree Search (MCTS) with neural network guidance.

Implements the AlphaZero-style MCTS:
1. Select: traverse tree using PUCT until reaching a leaf
2. Expand & evaluate: use neural network to get policy + value at leaf
3. Backup: propagate value up the tree
"""

import chess
import numpy as np
import torch
from typing import Tuple, Optional

from src.mcts.node import MCTSNode
from src.chess_env.board_representation import board_to_tensor
from src.chess_env.move_encoding import move_to_index, get_legal_move_mask, POLICY_SIZE


class MCTS:
    """AlphaZero-style MCTS."""

    def __init__(
        self,
        network,
        c_puct: float = 2.5,
        num_simulations: int = 800,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        device: str = "cuda",
    ):
        self.network = network
        self.c_puct = c_puct
        self.num_simulations = num_simulations
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.device = device

    @torch.no_grad()
    def _evaluate(self, board: chess.Board) -> Tuple[dict, float]:
        """Evaluate a position with the neural network.

        Returns:
            priors: dict mapping legal moves to prior probabilities
            value: position evaluation from current player's perspective
        """
        # Encode board
        tensor = board_to_tensor(board)
        legal_mask = get_legal_move_mask(board)

        x = torch.from_numpy(tensor).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(legal_mask).unsqueeze(0).to(self.device)

        policy_probs, value = self.network.predict(x, mask)
        policy_probs = policy_probs.squeeze(0).cpu().numpy()
        value = value.item()

        # Map policy probabilities to legal moves
        priors = {}
        for move in board.legal_moves:
            try:
                idx = move_to_index(move, board.turn)
                priors[move] = float(policy_probs[idx])
            except ValueError:
                continue

        # Normalize priors
        total = sum(priors.values())
        if total > 0:
            priors = {m: p / total for m, p in priors.items()}
        else:
            # Uniform over legal moves
            n = len(priors)
            priors = {m: 1.0 / n for m in priors}

        return priors, value

    def search(self, board: chess.Board, add_noise: bool = True) -> np.ndarray:
        """Run MCTS from the given position.

        Args:
            board: current position
            add_noise: whether to add Dirichlet noise at root

        Returns:
            visit_counts: numpy array of shape (4672,) with visit counts per move
        """
        root = MCTSNode()
        root.board = board.copy()

        # Expand root
        priors, value = self._evaluate(board)
        root.expand(priors)
        root.visit_count = 1

        # Add Dirichlet noise to root priors for exploration
        if add_noise and root.children:
            noise = np.random.dirichlet(
                [self.dirichlet_alpha] * len(root.children)
            )
            for i, child in enumerate(root.children.values()):
                child.prior = (
                    (1 - self.dirichlet_epsilon) * child.prior
                    + self.dirichlet_epsilon * noise[i]
                )

        # Run simulations
        for _ in range(self.num_simulations):
            node = root
            scratch_board = board.copy()

            # Select
            while not node.is_leaf() and not scratch_board.is_game_over():
                node = node.select_child(self.c_puct)
                scratch_board.push(node.move)

            # Evaluate
            if scratch_board.is_game_over():
                # Terminal node - use actual result
                result = scratch_board.result()
                if result == "1-0":
                    # Value from perspective of side to move at this node
                    value = 1.0 if scratch_board.turn == chess.WHITE else -1.0
                elif result == "0-1":
                    value = -1.0 if scratch_board.turn == chess.WHITE else 1.0
                else:
                    value = 0.0
                # Actually we need value from the perspective of the player who
                # just moved TO this node (the parent's opponent)
                # scratch_board.turn is the side that would move next
                # The terminal result is from the perspective of the player to move
                # If it's a loss for the side to move, that's actually what we want
                # Let's recalculate properly
                r = scratch_board.result()
                if r == "1-0":
                    value = 1.0 if scratch_board.turn == chess.WHITE else -1.0
                elif r == "0-1":
                    value = -1.0 if scratch_board.turn == chess.WHITE else 1.0
                else:
                    value = 0.0
                # This value is from the perspective of the side to move.
                # But this side has no moves (game is over), so we negate to get
                # value for the side that moved last (which is what backup expects
                # at the leaf).
                value = -value
            else:
                # Non-terminal leaf - expand with network
                priors, value = self._evaluate(scratch_board)
                node.expand(priors)

            # Backup
            node.backup(value)

        # Build visit count distribution
        visit_counts = np.zeros(POLICY_SIZE, dtype=np.float32)
        for move, child in root.children.items():
            try:
                idx = move_to_index(move, board.turn)
                visit_counts[idx] = child.visit_count
            except ValueError:
                continue

        return visit_counts

    def get_action_probs(
        self,
        board: chess.Board,
        temperature: float = 1.0,
        add_noise: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run MCTS and return action probabilities.

        Args:
            board: current position
            temperature: temperature for action selection.
                         1.0 = proportional to visit count
                         ~0 = select most visited
            add_noise: whether to add Dirichlet noise at root

        Returns:
            action_probs: (4672,) probability distribution over moves
            visit_counts: (4672,) raw visit counts
        """
        visit_counts = self.search(board, add_noise=add_noise)

        if temperature < 0.01:
            # Greedy: pick the most visited action
            action_probs = np.zeros_like(visit_counts)
            best = np.argmax(visit_counts)
            action_probs[best] = 1.0
        else:
            # Proportional to visit count raised to 1/temperature
            # Use log-space to avoid overflow
            nonzero = visit_counts > 0
            if nonzero.any():
                log_counts = np.full_like(visit_counts, -np.inf)
                log_counts[nonzero] = np.log(visit_counts[nonzero]) / temperature
                # Subtract max for numerical stability
                log_counts[nonzero] -= log_counts[nonzero].max()
                action_probs = np.zeros_like(visit_counts)
                action_probs[nonzero] = np.exp(log_counts[nonzero])
                total = action_probs.sum()
                if total > 0:
                    action_probs /= total
            else:
                action_probs = np.zeros_like(visit_counts)
        return action_probs, visit_counts
