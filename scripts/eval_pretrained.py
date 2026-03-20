#!/usr/bin/env python3
"""Comprehensive evaluation of supervised pretrained model."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chess
import numpy as np
import torch
import time

from src.model.network import ChessNet
from src.chess_env.board_representation import board_to_tensor
from src.chess_env.move_encoding import (
    move_to_index, index_to_move, get_legal_move_mask, POLICY_SIZE
)
from src.data.dataset import ChessDataset
from src.utils.config import Config
from src.mcts.search import MCTS


def load_model(checkpoint_path, config, device="cuda"):
    model = ChessNet(
        input_planes=config.input_planes,
        num_blocks=config.num_blocks,
        channels=config.channels,
        policy_planes=config.policy_planes,
    )
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def get_network_move(board, model, device):
    with torch.no_grad():
        tensor = board_to_tensor(board)
        legal_mask = get_legal_move_mask(board)
        x = torch.from_numpy(tensor).unsqueeze(0).to(device)
        mask = torch.from_numpy(legal_mask).unsqueeze(0).to(device)
        policy_probs, value = model.predict(x, mask)
        policy_probs = policy_probs.squeeze(0).cpu().numpy()
        value = value.item()
    best_idx = np.argmax(policy_probs)
    move = index_to_move(best_idx, board)
    if move is None:
        move = list(board.legal_moves)[0]
    return move, value, policy_probs


def eval_on_dataset(model, device, data_dir, num_samples=50000):
    print("=" * 70)
    print("TEST 1/2/3: Policy Accuracy, Value Calibration, Policy Entropy")
    print("=" * 70)
    dataset = ChessDataset(data_dir)
    rng = np.random.RandomState(42)
    indices = rng.choice(len(dataset), size=min(num_samples, len(dataset)), replace=False)
    top1 = top3 = top5 = 0
    value_se = 0.0
    value_correct_sign = 0
    value_by_result = {1.0: [], -1.0: [], 0.0: []}
    entropies = []
    n = 0
    batch_size = 512
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start:start + batch_size]
        boards_list, targets_list, values_list = [], [], []
        for idx in batch_idx:
            board, target_move, target_value = dataset[int(idx)]
            boards_list.append(board)
            targets_list.append(target_move.item())
            values_list.append(target_value.item())
        boards_t = torch.stack(boards_list).to(device)
        with torch.no_grad():
            policy_logits, pred_values = model(boards_t)
            policy_probs = torch.softmax(policy_logits, dim=-1)
        policy_np = policy_probs.cpu().numpy()
        pred_val_np = pred_values.cpu().numpy()
        for i in range(len(batch_idx)):
            target = targets_list[i]
            target_v = values_list[i]
            probs = policy_np[i]
            pred_v = pred_val_np[i]
            top_idx = np.argsort(probs)[::-1]
            if target == top_idx[0]:
                top1 += 1
            if target in top_idx[:3]:
                top3 += 1
            if target in top_idx[:5]:
                top5 += 1
            value_se += (pred_v - target_v) ** 2
            if ((pred_v > 0 and target_v > 0)
                    or (pred_v < 0 and target_v < 0)
                    or (abs(pred_v) < 0.1 and target_v == 0)):
                value_correct_sign += 1
            key = float(target_v)
            if key in value_by_result:
                value_by_result[key].append(pred_v)
            probs_nz = probs[probs > 1e-8]
            entropy = -np.sum(probs_nz * np.log(probs_nz))
            entropies.append(entropy)
            n += 1
    print(f"  Evaluated on {n:,} positions")
    print(f"\n  --- Policy Accuracy ---")
    print(f"  Top-1: {top1/n*100:.1f}%")
    print(f"  Top-3: {top3/n*100:.1f}%")
    print(f"  Top-5: {top5/n*100:.1f}%")
    print(f"\n  --- Value Head ---")
    print(f"  MSE: {value_se/n:.4f}")
    print(f"  Directional accuracy: {value_correct_sign/n*100:.1f}%")
    for label, key in [("White wins", 1.0), ("Black wins", -1.0), ("Draw", 0.0)]:
        arr = value_by_result[key]
        if arr:
            arr = np.array(arr)
            print(f"  {label}: mean_pred={arr.mean():.3f}, std={arr.std():.3f} (n={len(arr)})")
    ent = np.array(entropies)
    print(f"\n  --- Policy Entropy ---")
    print(f"  Mean: {ent.mean():.2f} (max possible: {np.log(POLICY_SIZE):.2f})")
    print(f"  Effective move candidates: mean={np.exp(ent).mean():.1f}, "
          f"median={np.exp(np.median(ent)):.1f}")
    return top1 / n, value_se / n


def play_vs_random(model, device, num_games, use_mcts=False, mcts_sims=0):
    mcts_obj = None
    if use_mcts:
        mcts_obj = MCTS(
            network=model, c_puct=2.5,
            num_simulations=mcts_sims, device=device,
        )
    wins = losses = draws = 0
    total_moves = 0
    for gi in range(num_games):
        board = chess.Board()
        model_white = (gi % 2 == 0)
        mc = 0
        while not board.is_game_over() and mc < 300:
            if (board.turn == chess.WHITE) == model_white:
                if use_mcts:
                    ap, _ = mcts_obj.get_action_probs(
                        board, temperature=0.1, add_noise=False,
                    )
                    best = np.argmax(ap)
                    move = index_to_move(best, board)
                    if move is None:
                        move = list(board.legal_moves)[0]
                else:
                    move, _, _ = get_network_move(board, model, device)
            else:
                legal = list(board.legal_moves)
                move = legal[np.random.randint(len(legal))]
            board.push(move)
            mc += 1
            total_moves += 1
        if not board.is_game_over():
            draws += 1
        else:
            r = board.result()
            if r == "1-0":
                if model_white:
                    wins += 1
                else:
                    losses += 1
            elif r == "0-1":
                if model_white:
                    losses += 1
                else:
                    wins += 1
            else:
                draws += 1
        if (gi + 1) % 25 == 0:
            print(f"  {gi+1}/{num_games}: W={wins} L={losses} D={draws}",
                  flush=True)
    wr = (wins + 0.5 * draws) / num_games
    print(f"\n  Results: {wins}W / {losses}L / {draws}D")
    print(f"  Win rate: {wr:.1%}")
    print(f"  Avg game length: {total_moves / num_games:.0f} moves")
    return wr


def eval_openings(model, device):
    print("=" * 70)
    print("TEST 6: Opening Knowledge")
    print("=" * 70)
    tests = [
        ("Starting position", chess.Board(),
         ["e2e4", "d2d4", "c2c4", "g1f3"]),
        ("After 1.e4",
         chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
         ["e7e5", "c7c5", "e7e6", "c7c6", "d7d5", "g8f6"]),
        ("After 1.d4",
         chess.Board("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1"),
         ["d7d5", "g8f6", "e7e6", "f7f5"]),
        ("After 1.e4 e5",
         chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2"),
         ["g1f3", "f1c4", "b1c3", "f2f4"]),
        ("QGD: 1.d4 d5 2.c4",
         chess.Board("rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2"),
         ["e7e6", "c7c6", "d5c4"]),
        ("Italian: after 3.Bc4",
         chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
         ["f8c5", "g8f6", "f7f5"]),
    ]
    passed = 0
    for name, board, good_moves in tests:
        move, value, probs = get_network_move(board, model, device)
        uci = move.uci()
        ok = uci in good_moves
        top_indices = np.argsort(probs)[::-1][:3]
        top_moves = []
        for idx in top_indices:
            m = index_to_move(idx, board)
            if m:
                top_moves.append(f"{m.uci()}({probs[idx]:.3f})")
        if ok:
            passed += 1
        status = "PASS" if ok else "MISS"
        print(f"  [{status}] {name}: {uci} (good: {good_moves})")
        print(f"         Top3: {', '.join(top_moves)}, val={value:.3f}")
    print(f"\n  Opening knowledge: {passed}/{len(tests)}")
    return passed / len(tests)


def eval_tactics(model, device):
    print("=" * 70)
    print("TEST 7: Simple Tactical Puzzles")
    print("=" * 70)
    puzzles = [
        ("Back rank mate",
         "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1", "e1e8"),
        ("Scholars mate",
         "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
         "h5f7"),
        ("Promotion",
         "8/5P1k/8/8/8/8/6K1/8 w - - 0 1", "f7f8q"),
        ("Capture free pawn",
         "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2",
         "e4d5"),
        ("Block check",
         "rnbqkbnr/ppppp1pp/8/5p1Q/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2",
         "g7g6"),
        ("Smothered mate",
         "r1b1kb1r/ppppq1pp/2n2n2/4Np2/2B5/8/PPPP1PPP/RNBQK2R w KQkq - 0 1",
         "e5f7"),
    ]
    passed = 0
    for name, fen, correct in puzzles:
        board = chess.Board(fen)
        move, value, probs = get_network_move(board, model, device)
        uci = move.uci()
        ok = (uci == correct
              or (correct == "f7f8q" and uci in ["f7f8q", "f7f8r"]))
        if ok:
            passed += 1
        status = "PASS" if ok else "MISS"
        print(f"  [{status}] {name}: {uci} (expected {correct}) val={value:.3f}")
    print(f"\n  Tactics: {passed}/{len(puzzles)}")
    return passed / len(puzzles)


def eval_value_sanity(model, device):
    print("=" * 70)
    print("TEST 8: Value Head Sanity")
    print("=" * 70)
    positions = [
        ("Starting position (equal)",
         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
         "near_zero"),
        ("White up a queen",
         "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
         "positive"),
        ("Black up a queen",
         "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
         "negative"),
        ("White up a rook",
         "rnbqkbn1/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQq - 0 1",
         "positive"),
        ("White about to promote",
         "8/4P1k1/8/8/8/8/6K1/8 w - - 0 1",
         "positive"),
        ("KQ vs K (white winning)",
         "8/8/8/8/8/5k2/8/4KQ2 w - - 0 1",
         "positive"),
        ("K vs KQ (white losing)",
         "8/8/8/8/8/5K2/8/4kq2 w - - 0 1",
         "negative"),
        ("Symmetric (equal)",
         "r1bqkb1r/pppppppp/2n2n2/8/8/2N2N2/PPPPPPPP/R1BQKB1R w KQkq - 0 1",
         "near_zero"),
    ]
    correct = 0
    for name, fen, expected in positions:
        board = chess.Board(fen)
        with torch.no_grad():
            tensor = board_to_tensor(board)
            x = torch.from_numpy(tensor).unsqueeze(0).to(device)
            _, value = model(x)
            v = value.item()
        if expected == "positive":
            ok = v > 0.05
        elif expected == "negative":
            ok = v < -0.05
        else:
            ok = abs(v) < 0.4
        if ok:
            correct += 1
        status = "PASS" if ok else "MISS"
        print(f"  [{status}] {name}: value={v:+.3f} (expected {expected})")
    print(f"\n  Value sanity: {correct}/{len(positions)}")
    return correct / len(positions)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = Config.from_yaml("configs/default.yaml")
    checkpoint = "checkpoints/supervised_final.pt"
    print("=" * 70)
    print("COMPREHENSIVE PRETRAINED MODEL EVALUATION")
    print("=" * 70)
    print(f"Checkpoint: {checkpoint}")
    print(f"Device: {device}")
    model = load_model(checkpoint, config, device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print()

    results = {}

    top1, val_mse = eval_on_dataset(
        model, device, config.data_dir, num_samples=50000,
    )
    results["top1_accuracy"] = top1
    results["value_mse"] = val_mse
    print()

    print("=" * 70)
    print("TEST 4: Raw Network vs Random (100 games)")
    print("=" * 70)
    raw_wr = play_vs_random(model, device, num_games=100, use_mcts=False)
    results["raw_vs_random"] = raw_wr
    print()

    print("=" * 70)
    print("TEST 5: MCTS (100 sims) vs Random (50 games)")
    print("=" * 70)
    mcts_wr = play_vs_random(
        model, device, num_games=50, use_mcts=True, mcts_sims=100,
    )
    results["mcts100_vs_random"] = mcts_wr
    print()

    opening_score = eval_openings(model, device)
    results["opening_knowledge"] = opening_score
    print()

    tactic_score = eval_tactics(model, device)
    results["tactics"] = tactic_score
    print()

    value_score = eval_value_sanity(model, device)
    results["value_sanity"] = value_score
    print()

    # SUMMARY
    print("=" * 70)
    print("SUMMARY - MCTS RL READINESS")
    print("=" * 70)
    checks = [
        ("Policy top-1 accuracy >= 45%",
         results["top1_accuracy"] >= 0.45),
        ("Value MSE < 0.70",
         results["value_mse"] < 0.70),
        ("Raw network beats random >= 90%",
         results["raw_vs_random"] >= 0.90),
        ("MCTS+network beats random >= 95%",
         results["mcts100_vs_random"] >= 0.95),
        ("Opening knowledge >= 4/6",
         results["opening_knowledge"] >= 4 / 6),
        ("Tactics >= 3/6",
         results["tactics"] >= 3 / 6),
        ("Value sanity >= 5/8",
         results["value_sanity"] >= 5 / 8),
    ]
    all_pass = True
    for desc, passed in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {desc}")
    print()
    if all_pass:
        print("  >>> VERDICT: READY for MCTS self-play RL <<<")
    else:
        fails = sum(1 for _, p in checks if not p)
        if fails <= 2:
            print("  >>> VERDICT: MARGINAL - likely okay, monitor early self-play <<<")
        else:
            print("  >>> VERDICT: NOT READY - needs more supervised training <<<")
    print()
    print("Raw scores:")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
