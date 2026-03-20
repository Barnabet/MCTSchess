"""Self-play game generation using MCTS."""

import chess
import numpy as np
from typing import List, Tuple
from tqdm import tqdm

from src.chess_env.board_representation import board_to_tensor
from src.chess_env.move_encoding import index_to_move, POLICY_SIZE
from src.mcts.search import MCTS


def play_game(
    mcts: MCTS,
    temperature_threshold: int = 30,
    max_moves: int = 512,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """Play a single self-play game.

    Returns:
        List of (board_tensor, mcts_policy, result_for_current_player) tuples.
    """
    board = chess.Board()
    game_data = []  # (tensor, policy, turn)

    move_num = 0
    while not board.is_game_over() and move_num < max_moves:
        # Set temperature
        if move_num < temperature_threshold:
            temperature = 1.0
        else:
            temperature = 0.1  # Nearly greedy

        # Run MCTS
        action_probs, _ = mcts.get_action_probs(
            board,
            temperature=temperature,
            add_noise=True,
        )

        # Store training data
        tensor = board_to_tensor(board)
        game_data.append((tensor, action_probs, board.turn))

        # Sample move from distribution
        nonzero = np.nonzero(action_probs)[0]
        if len(nonzero) == 0:
            break
        probs = action_probs[nonzero]
        probs = probs / probs.sum()
        chosen_idx = np.random.choice(nonzero, p=probs)

        move = index_to_move(chosen_idx, board)
        if move is None:
            # Fallback: pick a random legal move
            legal = list(board.legal_moves)
            if not legal:
                break
            move = np.random.choice(legal)

        board.push(move)
        move_num += 1

    # Determine game result
    if board.is_game_over():
        result = board.result()
        if result == "1-0":
            white_result = 1.0
        elif result == "0-1":
            white_result = -1.0
        else:
            white_result = 0.0
    else:
        white_result = 0.0  # Draw by max moves

    # Convert to training triples with result from each position's perspective
    training_data = []
    for tensor, policy, turn in game_data:
        if turn == chess.WHITE:
            value = white_result
        else:
            value = -white_result
        training_data.append((tensor, policy, value))

    return training_data


def generate_selfplay_games(
    mcts: MCTS,
    num_games: int,
    temperature_threshold: int = 30,
    max_moves: int = 512,
) -> List[Tuple[np.ndarray, np.ndarray, float]]:
    """Generate multiple self-play games.

    Returns:
        List of all (board_tensor, mcts_policy, result) tuples from all games.
    """
    all_data = []
    for _ in tqdm(range(num_games), desc="Self-play"):
        game_data = play_game(mcts, temperature_threshold, max_moves)
        all_data.extend(game_data)
    return all_data
