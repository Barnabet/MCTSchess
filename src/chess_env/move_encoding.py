"""
Move encoding for AlphaZero-style policy output.

The policy head outputs 4672 logits = 73 planes x 64 squares.
Each move is encoded as (plane_index, square_index) where square_index
is the source square of the move (from the perspective of the side to move).

73 planes:
  - Planes 0-55 (56): "Queen moves" = 8 directions x 7 distances
    Covers rook/bishop/queen sliding, king steps, and pawn pushes/captures.
    Directions: N, NE, E, SE, S, SW, W, NW
  - Planes 56-63 (8): Knight moves = 8 possible L-shaped jumps
  - Planes 64-72 (9): Underpromotions = 3 directions x 3 piece types
    Directions: forward, forward-left capture, forward-right capture
    Pieces: knight, bishop, rook
    (Queen promotion is encoded as a normal queen-type move forward by 1)

All encoding is from the current player's perspective. For black,
the board is flipped so pawns always advance "north" (increasing rank).
"""

import chess
import numpy as np
from typing import Optional

NUM_PLANES = 73
BOARD_SIZE = 64
POLICY_SIZE = NUM_PLANES * BOARD_SIZE  # 4672

# Direction vectors (file_delta, rank_delta) from white's perspective
# Pawns advance in the N direction (rank increases)
QUEEN_DIRECTIONS = [
    (0, 1),   # N
    (1, 1),   # NE
    (1, 0),   # E
    (1, -1),  # SE
    (0, -1),  # S
    (-1, -1), # SW
    (-1, 0),  # W
    (-1, 1),  # NW
]

KNIGHT_MOVES = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
]

# Underpromotion directions (file_delta from source): forward, capture-right, capture-left
UNDERPROMO_DIRECTIONS = [
    0,   # straight forward
    1,   # capture right (from white's perspective)
    -1,  # capture left
]

# Underpromotion piece types (excluding queen, which is default)
UNDERPROMO_PIECES = [
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
]


def _flip_square(square: int) -> int:
    """Flip a square vertically (for black's perspective)."""
    rank = chess.square_rank(square)
    file = chess.square_file(square)
    return chess.square(file, 7 - rank)


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Convert a chess.Move to a flat policy index in [0, 4672).

    The move is encoded from the perspective of the side to move.
    For black, squares are flipped vertically.
    """
    from_sq = move.from_square
    to_sq = move.to_square

    # Flip for black's perspective
    if turn == chess.BLACK:
        from_sq = _flip_square(from_sq)
        to_sq = _flip_square(to_sq)

    from_file = chess.square_file(from_sq)
    from_rank = chess.square_rank(from_sq)
    to_file = chess.square_file(to_sq)
    to_rank = chess.square_rank(to_sq)

    delta_file = to_file - from_file
    delta_rank = to_rank - from_rank

    # Check for underpromotion
    if move.promotion is not None and move.promotion != chess.QUEEN:
        piece_idx = UNDERPROMO_PIECES.index(move.promotion)
        if delta_file == 0:
            dir_idx = 0
        elif delta_file == 1:
            dir_idx = 1
        elif delta_file == -1:
            dir_idx = 2
        else:
            raise ValueError(f"Invalid promotion file delta: {delta_file}")
        plane = 64 + dir_idx * 3 + piece_idx
        return plane * BOARD_SIZE + from_sq

    # Check for knight move
    knight_delta = (delta_file, delta_rank)
    if knight_delta in KNIGHT_MOVES:
        knight_idx = KNIGHT_MOVES.index(knight_delta)
        plane = 56 + knight_idx
        return plane * BOARD_SIZE + from_sq

    # Queen-type move (includes queen promotions, pawn pushes, king moves)
    # Find direction and distance
    if delta_file == 0 and delta_rank == 0:
        raise ValueError("Null move")

    # Normalize to unit direction
    if delta_file != 0:
        sign_file = 1 if delta_file > 0 else -1
    else:
        sign_file = 0
    if delta_rank != 0:
        sign_rank = 1 if delta_rank > 0 else -1
    else:
        sign_rank = 0

    direction = (sign_file, sign_rank)
    if direction not in QUEEN_DIRECTIONS:
        raise ValueError(f"Invalid direction: {direction} from delta ({delta_file}, {delta_rank})")

    dir_idx = QUEEN_DIRECTIONS.index(direction)
    distance = max(abs(delta_file), abs(delta_rank))

    if distance < 1 or distance > 7:
        raise ValueError(f"Invalid distance: {distance}")

    plane = dir_idx * 7 + (distance - 1)
    return plane * BOARD_SIZE + from_sq


def index_to_move(index: int, board: chess.Board) -> Optional[chess.Move]:
    """Convert a flat policy index back to a chess.Move.

    Returns None if the index doesn't correspond to a legal move.
    """
    plane = index // BOARD_SIZE
    from_sq = index % BOARD_SIZE
    turn = board.turn

    # Un-flip the source square for black
    if turn == chess.BLACK:
        from_sq_real = _flip_square(from_sq)
    else:
        from_sq_real = from_sq

    # Decode the plane to get the target square
    if plane < 56:
        # Queen-type move
        dir_idx = plane // 7
        distance = (plane % 7) + 1
        delta_file, delta_rank = QUEEN_DIRECTIONS[dir_idx]
        delta_file *= distance
        delta_rank *= distance
    elif plane < 64:
        # Knight move
        knight_idx = plane - 56
        delta_file, delta_rank = KNIGHT_MOVES[knight_idx]
    else:
        # Underpromotion
        promo_idx = plane - 64
        dir_idx = promo_idx // 3
        piece_idx = promo_idx % 3
        delta_file = UNDERPROMO_DIRECTIONS[dir_idx]
        delta_rank = 1  # Always forward one rank (from current player's perspective)

    # Compute target square in flipped coordinates
    from_file = chess.square_file(from_sq)
    from_rank = chess.square_rank(from_sq)
    to_file = from_file + delta_file
    to_rank = from_rank + delta_rank

    if not (0 <= to_file < 8 and 0 <= to_rank < 8):
        return None

    to_sq = chess.square(to_file, to_rank)

    # Un-flip target square for black
    if turn == chess.BLACK:
        to_sq_real = _flip_square(to_sq)
    else:
        to_sq_real = to_sq

    # Determine promotion
    promotion = None
    if plane >= 64:
        # Underpromotion
        promo_idx = plane - 64
        piece_idx = promo_idx % 3
        promotion = UNDERPROMO_PIECES[piece_idx]
    else:
        # Check if this is a pawn moving to the back rank (queen promotion)
        piece = board.piece_at(from_sq_real)
        if piece and piece.piece_type == chess.PAWN:
            to_rank_real = chess.square_rank(to_sq_real)
            if (turn == chess.WHITE and to_rank_real == 7) or \
               (turn == chess.BLACK and to_rank_real == 0):
                promotion = chess.QUEEN

    move = chess.Move(from_sq_real, to_sq_real, promotion=promotion)

    if move in board.legal_moves:
        return move
    return None


def get_legal_move_mask(board: chess.Board) -> np.ndarray:
    """Return a binary mask of shape (4672,) for legal moves."""
    mask = np.zeros(POLICY_SIZE, dtype=np.float32)
    for move in board.legal_moves:
        try:
            idx = move_to_index(move, board.turn)
            mask[idx] = 1.0
        except ValueError:
            # Should not happen for standard chess moves
            pass
    return mask


# Build reverse lookup table at import time for fast index_to_move
def _build_move_lookup():
    """Pre-build mapping from (plane, from_sq_flipped) -> (delta_file, delta_rank, promotion)."""
    lookup = {}
    for plane in range(NUM_PLANES):
        if plane < 56:
            dir_idx = plane // 7
            distance = (plane % 7) + 1
            df, dr = QUEEN_DIRECTIONS[dir_idx]
            lookup[plane] = (df * distance, dr * distance, None)
        elif plane < 64:
            knight_idx = plane - 56
            df, dr = KNIGHT_MOVES[knight_idx]
            lookup[plane] = (df, dr, None)
        else:
            promo_idx = plane - 64
            dir_idx = promo_idx // 3
            piece_idx = promo_idx % 3
            df = UNDERPROMO_DIRECTIONS[dir_idx]
            lookup[plane] = (df, 1, UNDERPROMO_PIECES[piece_idx])
    return lookup

_PLANE_LOOKUP = _build_move_lookup()
