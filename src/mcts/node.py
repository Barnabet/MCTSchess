"""MCTS tree node."""

import math
import chess
import numpy as np
from typing import Dict, Optional


class MCTSNode:
    """A node in the MCTS search tree."""

    __slots__ = [
        "parent", "move", "prior", "visit_count", "total_value",
        "children", "is_expanded", "board",
    ]

    def __init__(
        self,
        parent: Optional["MCTSNode"] = None,
        move: Optional[chess.Move] = None,
        prior: float = 0.0,
    ):
        self.parent = parent
        self.move = move  # The move that led to this node
        self.prior = prior  # P(s, a) from the network
        self.visit_count = 0  # N(s, a)
        self.total_value = 0.0  # W(s, a)
        self.children: Dict[chess.Move, "MCTSNode"] = {}
        self.is_expanded = False
        self.board: Optional[chess.Board] = None

    @property
    def q_value(self) -> float:
        """Mean action value Q(s,a) = W(s,a) / N(s,a)."""
        if self.visit_count == 0:
            return 0.0
        return self.total_value / self.visit_count

    def select_child(self, c_puct: float) -> "MCTSNode":
        """Select child with highest PUCT score.

        PUCT = Q(s,a) + c_puct * P(s,a) * sqrt(N_parent) / (1 + N(s,a))
        """
        best_score = float("-inf")
        best_child = None
        sqrt_parent = math.sqrt(self.visit_count)

        for child in self.children.values():
            vc = child.visit_count
            q = child.total_value / vc if vc > 0 else 0.0
            puct = q + c_puct * child.prior * sqrt_parent / (1 + vc)
            if puct > best_score:
                best_score = puct
                best_child = child

        return best_child

    def apply_virtual_loss(self, vl: float = 1.0) -> None:
        """Apply virtual loss from this node up to root.

        Equivalent to a fake backup with value=-vl, making this path
        look worse so parallel selections explore different branches.
        """
        node = self
        v = -vl
        while node is not None:
            node.visit_count += 1
            node.total_value += v
            v = -v
            node = node.parent

    def revert_virtual_loss(self, vl: float = 1.0) -> None:
        """Revert virtual loss previously applied from this node up to root."""
        node = self
        v = vl
        while node is not None:
            node.visit_count -= 1
            node.total_value += v
            v = -v
            node = node.parent

    def expand(self, priors: Dict[chess.Move, float]) -> None:
        """Expand node by creating children with given priors."""
        for move, prior in priors.items():
            if move not in self.children:
                self.children[move] = MCTSNode(parent=self, move=move, prior=prior)
        self.is_expanded = True

    def backup(self, value: float) -> None:
        """Backpropagate a value up the tree.

        Value is negated at each level because the evaluation
        alternates between players.
        """
        node = self
        while node is not None:
            node.visit_count += 1
            node.total_value += value
            value = -value  # Flip for opponent
            node = node.parent

    def is_leaf(self) -> bool:
        return not self.is_expanded

    def is_root(self) -> bool:
        return self.parent is None
