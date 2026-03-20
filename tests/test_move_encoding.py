"""Tests for move encoding."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
from src.chess_env.move_encoding import (
    move_to_index, index_to_move, get_legal_move_mask, POLICY_SIZE
)


def test_basic_pawn_push():
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    idx = move_to_index(move, chess.WHITE)
    assert 0 <= idx < POLICY_SIZE
    # Recover it
    recovered = index_to_move(idx, board)
    assert recovered == move, f"Expected {move}, got {recovered}"


def test_knight_move():
    board = chess.Board()
    move = chess.Move.from_uci("g1f3")
    idx = move_to_index(move, chess.WHITE)
    assert 0 <= idx < POLICY_SIZE
    recovered = index_to_move(idx, board)
    assert recovered == move


def test_queen_promotion():
    board = chess.Board("8/P7/8/8/8/8/8/4K2k w - - 0 1")
    move = chess.Move.from_uci("a7a8q")
    idx = move_to_index(move, chess.WHITE)
    recovered = index_to_move(idx, board)
    assert recovered is not None
    assert recovered.promotion == chess.QUEEN


def test_knight_promotion():
    board = chess.Board("8/P7/8/8/8/8/8/4K2k w - - 0 1")
    move = chess.Move.from_uci("a7a8n")
    idx = move_to_index(move, chess.WHITE)
    recovered = index_to_move(idx, board)
    assert recovered is not None
    assert recovered.promotion == chess.KNIGHT


def test_black_pawn_push():
    """Test that black moves are encoded correctly with board flipping."""
    board = chess.Board()
    board.push_san("e4")
    # Now it's black's turn
    move = chess.Move.from_uci("e7e5")
    idx = move_to_index(move, chess.BLACK)
    assert 0 <= idx < POLICY_SIZE
    recovered = index_to_move(idx, board)
    assert recovered == move, f"Expected {move}, got {recovered}"


def test_all_starting_moves_roundtrip():
    """Every legal move from the starting position should roundtrip."""
    board = chess.Board()
    for move in board.legal_moves:
        idx = move_to_index(move, chess.WHITE)
        recovered = index_to_move(idx, board)
        assert recovered == move, f"Failed roundtrip for {move}: got {recovered}"


def test_legal_mask_starting_position():
    board = chess.Board()
    mask = get_legal_move_mask(board)
    assert mask.shape == (POLICY_SIZE,)
    assert mask.sum() == 20  # 20 legal moves in starting position


def test_complex_position_roundtrip():
    """Test roundtrip in a middlegame position with various piece types."""
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    for move in board.legal_moves:
        idx = move_to_index(move, board.turn)
        recovered = index_to_move(idx, board)
        assert recovered == move, f"Failed roundtrip for {move}: got {recovered}"

    # Also test from black's perspective after a move
    board.push_san("O-O")
    for move in board.legal_moves:
        idx = move_to_index(move, board.turn)
        recovered = index_to_move(idx, board)
        assert recovered == move, f"Failed roundtrip for {move} (black): got {recovered}"


def test_castling():
    board = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    # Kingside castling
    move = chess.Move.from_uci("e1g1")
    idx = move_to_index(move, chess.WHITE)
    recovered = index_to_move(idx, board)
    assert recovered == move

    # Queenside castling
    move = chess.Move.from_uci("e1c1")
    idx = move_to_index(move, chess.WHITE)
    recovered = index_to_move(idx, board)
    assert recovered == move


if __name__ == "__main__":
    test_basic_pawn_push()
    test_knight_move()
    test_queen_promotion()
    test_knight_promotion()
    test_black_pawn_push()
    test_all_starting_moves_roundtrip()
    test_legal_mask_starting_position()
    test_complex_position_roundtrip()
    test_castling()
    print("All move encoding tests passed!")
