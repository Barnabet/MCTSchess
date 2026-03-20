"""Tests for board representation."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import numpy as np
from src.chess_env.board_representation import board_to_tensor, NUM_PLANES


def test_output_shape():
    board = chess.Board()
    tensor = board_to_tensor(board)
    assert tensor.shape == (NUM_PLANES, 8, 8), f"Expected (21, 8, 8), got {tensor.shape}"
    assert tensor.dtype == np.float32


def test_starting_position_white():
    board = chess.Board()
    tensor = board_to_tensor(board)

    # White pawns should be on rank 1 (row 1)
    pawn_plane = tensor[0]  # Own pawns
    assert pawn_plane[1, :].sum() == 8, "White pawns should be on rank 1"
    assert pawn_plane[0, :].sum() == 0
    assert pawn_plane[2, :].sum() == 0

    # White knights on b1, g1 -> row 0, cols 1 and 6
    knight_plane = tensor[1]
    assert knight_plane[0, 1] == 1.0
    assert knight_plane[0, 6] == 1.0
    assert knight_plane.sum() == 2

    # Black pawns (opponent) on rank 6 (row 6)
    opp_pawn_plane = tensor[6]
    assert opp_pawn_plane[6, :].sum() == 8

    # Castling rights - all should be set
    assert tensor[14, 0, 0] == 1.0  # Own kingside
    assert tensor[15, 0, 0] == 1.0  # Own queenside
    assert tensor[16, 0, 0] == 1.0  # Opponent kingside
    assert tensor[17, 0, 0] == 1.0  # Opponent queenside

    # Color plane (white = 1)
    assert tensor[20, 0, 0] == 1.0

    # Halfmove clock = 0
    assert tensor[19, 0, 0] == 0.0


def test_black_perspective():
    """After 1.e4, it's black to move. Board should be flipped."""
    board = chess.Board()
    board.push_san("e4")
    tensor = board_to_tensor(board)

    # Now "own" pieces are black, "opponent" are white
    # Black pawns (own) from black's perspective should be on row 1
    own_pawns = tensor[0]
    assert own_pawns[1, :].sum() == 8, "Black pawns should be on row 1 from black's perspective"

    # White pawns (opponent) - e4 pawn should be at the flipped position
    opp_pawns = tensor[6]
    # e4 is file 4, rank 3 from white's view. Flipped: rank 7-3=4, so row 4
    assert opp_pawns[4, 4] == 1.0, "e4 pawn should be at row 4, col 4 from black's perspective"
    assert opp_pawns.sum() == 8  # Still 8 white pawns

    # Color plane (black = 0)
    assert tensor[20, 0, 0] == 0.0

    # En passant - e3 square from white's view = e6 from black's view
    # Actually ep square after e4 is e3 (square index for e3)
    ep_plane = tensor[18]
    # e3 = file 4, rank 2. Flipped for black: rank 7-2=5. So ep at row 5, col 4
    assert ep_plane[5, 4] == 1.0, "En passant square should be marked"


def test_en_passant():
    board = chess.Board("rnbqkbnr/pppppppp/8/4Pp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3")
    tensor = board_to_tensor(board)
    ep_plane = tensor[18]
    # f6 = file 5, rank 5. White's perspective: row 5, col 5
    assert ep_plane[5, 5] == 1.0


def test_no_castling():
    board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1")
    tensor = board_to_tensor(board)
    assert tensor[14, 0, 0] == 0.0
    assert tensor[15, 0, 0] == 0.0
    assert tensor[16, 0, 0] == 0.0
    assert tensor[17, 0, 0] == 0.0


def test_halfmove_clock():
    board = chess.Board()
    board.halfmove_clock = 50
    tensor = board_to_tensor(board)
    assert abs(tensor[19, 0, 0] - 0.5) < 1e-6


if __name__ == "__main__":
    test_output_shape()
    test_starting_position_white()
    test_black_perspective()
    test_en_passant()
    test_no_castling()
    test_halfmove_clock()
    print("All board representation tests passed!")
