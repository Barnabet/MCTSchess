"""
Game wrapper that manages a chess game with board history tracking.
"""

import chess
import numpy as np
from typing import List, Tuple, Optional

from src.chess_env.board_representation import board_to_tensor
from src.chess_env.move_encoding import move_to_index, get_legal_move_mask, POLICY_SIZE


class Game:
    """Wraps a chess.Board with tensor conversion and history."""

    def __init__(self, fen: Optional[str] = None):
        if fen:
            self.board = chess.Board(fen)
        else:
            self.board = chess.Board()
        self.history: List[chess.Move] = []

    def get_state(self) -> np.ndarray:
        """Get current board state as tensor."""
        return board_to_tensor(self.board)

    def get_legal_move_mask(self) -> np.ndarray:
        """Get mask of legal moves."""
        return get_legal_move_mask(self.board)

    def make_move(self, move: chess.Move) -> None:
        """Make a move on the board."""
        self.history.append(move)
        self.board.push(move)

    def make_move_from_index(self, index: int) -> chess.Move:
        """Make a move from a policy index. Returns the move made."""
        from src.chess_env.move_encoding import index_to_move
        move = index_to_move(index, self.board)
        if move is None:
            raise ValueError(f"Index {index} does not correspond to a legal move")
        self.make_move(move)
        return move

    def is_game_over(self) -> bool:
        return self.board.is_game_over()

    def result(self) -> Optional[float]:
        """Return game result from white's perspective: 1.0, 0.0, -1.0, or None if not over."""
        if not self.board.is_game_over():
            return None
        result = self.board.result()
        if result == "1-0":
            return 1.0
        elif result == "0-1":
            return -1.0
        else:
            return 0.0

    def result_for_current_player(self) -> Optional[float]:
        """Return game result from current player's perspective."""
        r = self.result()
        if r is None:
            return None
        if self.board.turn == chess.BLACK:
            return -r
        return r

    def clone(self) -> "Game":
        """Create a deep copy of the game."""
        game = Game()
        game.board = self.board.copy()
        game.history = list(self.history)
        return game

    @property
    def turn(self) -> chess.Color:
        return self.board.turn

    @property
    def fen(self) -> str:
        return self.board.fen()

    def __repr__(self) -> str:
        return f"Game(fen='{self.fen}', moves={len(self.history)})"
