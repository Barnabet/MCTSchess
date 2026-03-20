"""
Board representation as a tensor of 21 planes of 8x8.

All positions are encoded from the perspective of the side to move.
For black, the board is flipped vertically and piece colors are swapped.

Planes:
  0-5:   Own pieces (P, N, B, R, Q, K)
  6-11:  Opponent pieces (P, N, B, R, Q, K)
  12:    Repetition count == 1
  13:    Repetition count >= 2
  14:    Own kingside castling right
  15:    Own queenside castling right
  16:    Opponent kingside castling right
  17:    Opponent queenside castling right
  18:    En passant target square
  19:    Halfmove clock (normalized: value / 100.0)
  20:    Color (1 if white to move, 0 if black)
"""

import chess
import numpy as np

NUM_PLANES = 21

# Piece type ordering: P=1, N=2, B=3, R=4, Q=5, K=6 in python-chess
PIECE_TYPES = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """Convert a chess.Board to a (21, 8, 8) float32 numpy array.

    Encoded from the perspective of the side to move.
    """
    tensor = np.zeros((NUM_PLANES, 8, 8), dtype=np.float32)
    turn = board.turn
    opponent = not turn

    # Piece planes (0-11)
    for i, piece_type in enumerate(PIECE_TYPES):
        # Own pieces
        for sq in board.pieces(piece_type, turn):
            rank, file = _square_to_row_col(sq, turn)
            tensor[i, rank, file] = 1.0
        # Opponent pieces
        for sq in board.pieces(piece_type, opponent):
            rank, file = _square_to_row_col(sq, turn)
            tensor[6 + i, rank, file] = 1.0

    # Repetition planes (12-13)
    # python-chess tracks repetitions via board.is_repetition()
    # We check if current position has been seen 1 or 2+ times before
    if board.is_repetition(2):
        tensor[12, :, :] = 1.0
    if board.is_repetition(3):
        tensor[13, :, :] = 1.0

    # Castling rights (14-17)
    if turn == chess.WHITE:
        if board.has_kingside_castling_rights(chess.WHITE):
            tensor[14, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            tensor[15, :, :] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            tensor[16, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            tensor[17, :, :] = 1.0
    else:
        if board.has_kingside_castling_rights(chess.BLACK):
            tensor[14, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            tensor[15, :, :] = 1.0
        if board.has_kingside_castling_rights(chess.WHITE):
            tensor[16, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            tensor[17, :, :] = 1.0

    # En passant (18)
    ep_square = board.ep_square
    if ep_square is not None:
        rank, file = _square_to_row_col(ep_square, turn)
        tensor[18, rank, file] = 1.0

    # Halfmove clock (19)
    tensor[19, :, :] = board.halfmove_clock / 100.0

    # Color (20)
    if turn == chess.WHITE:
        tensor[20, :, :] = 1.0

    return tensor


def _square_to_row_col(square: int, perspective: chess.Color) -> tuple:
    """Convert a chess square index to (row, col) from the given perspective.

    Row 0 is the back rank of the perspective player.
    For white: rank 0 (a1-h1) -> row 0. For black: rank 7 (a8-h8) -> row 0.

    Actually, for neural network input, we want row 0 to be the player's
    first rank and row 7 to be the opponent's first rank. This means:
    - White perspective: row = rank (rank 0 = row 0)
    - Black perspective: row = 7 - rank (rank 7 = row 0)
    """
    rank = chess.square_rank(square)
    file = chess.square_file(square)

    if perspective == chess.BLACK:
        rank = 7 - rank

    return (rank, file)
