"""Interactive play and basic UCI-like interface."""

import chess
import torch
import numpy as np

from src.chess_env.board_representation import board_to_tensor
from src.chess_env.move_encoding import index_to_move, move_to_index, get_legal_move_mask
from src.mcts.search import MCTS
from src.model.network import ChessNet


def get_engine_move(
    board: chess.Board,
    model: ChessNet,
    device: str = "cuda",
    use_mcts: bool = True,
    num_simulations: int = 800,
    c_puct: float = 2.5,
) -> chess.Move:
    """Get the engine's best move for a position.

    Args:
        board: current position
        model: neural network
        device: computation device
        use_mcts: if True, use MCTS search; if False, use raw network output

    Returns:
        best move
    """
    model.eval()

    if use_mcts:
        mcts = MCTS(
            network=model,
            c_puct=c_puct,
            num_simulations=num_simulations,
            device=device,
        )
        action_probs, _ = mcts.get_action_probs(
            board, temperature=0.1, add_noise=False
        )
        best_idx = np.argmax(action_probs)
        move = index_to_move(best_idx, board)
        if move is not None:
            return move

    # Raw network inference (fast but weaker)
    with torch.no_grad():
        tensor = board_to_tensor(board)
        legal_mask = get_legal_move_mask(board)

        x = torch.from_numpy(tensor).unsqueeze(0).to(device)
        mask = torch.from_numpy(legal_mask).unsqueeze(0).to(device)

        policy_probs, value = model.predict(x, mask)
        policy_probs = policy_probs.squeeze(0).cpu().numpy()

    best_idx = np.argmax(policy_probs)
    move = index_to_move(best_idx, board)

    if move is None:
        # Fallback to random legal move
        return list(board.legal_moves)[0]

    return move


def interactive_play(
    model: ChessNet,
    device: str = "cuda",
    use_mcts: bool = True,
    num_simulations: int = 400,
    human_color: chess.Color = chess.WHITE,
):
    """Play an interactive game against the engine."""
    board = chess.Board()

    print("Chess Engine - Interactive Play")
    print("Enter moves in UCI format (e.g., e2e4, g1f3)")
    print("Type 'quit' to exit, 'undo' to take back a move")
    print()

    while not board.is_game_over():
        print(board)
        print()

        if board.turn == human_color:
            # Human move
            while True:
                user_input = input("Your move: ").strip()
                if user_input == "quit":
                    return
                if user_input == "undo":
                    if len(board.move_stack) >= 2:
                        board.pop()
                        board.pop()
                    break
                try:
                    move = chess.Move.from_uci(user_input)
                    if move in board.legal_moves:
                        board.push(move)
                        break
                    else:
                        print(f"Illegal move: {user_input}")
                        print(f"Legal moves: {', '.join(m.uci() for m in board.legal_moves)}")
                except ValueError:
                    print(f"Invalid UCI format: {user_input}")
        else:
            # Engine move
            print("Engine thinking...")
            move = get_engine_move(
                board, model, device,
                use_mcts=use_mcts,
                num_simulations=num_simulations,
            )
            print(f"Engine plays: {move.uci()}")
            board.push(move)

    print(board)
    print(f"\nGame over: {board.result()}")
