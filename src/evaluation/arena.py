"""Fast arena for pitting two models against each other using C++ chess backend.

Uses batched MCTS with virtual loss to evaluate multiple games in parallel,
matching the self-play infrastructure for speed.
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from tqdm import tqdm

import fast_chess
from src.mcts.node import MCTSNode


class ArenaGameState:
    """Tracks one arena game in progress."""

    __slots__ = [
        "board", "move_count", "model1_white",
    ]

    def __init__(self, model1_white: bool):
        self.board = fast_chess.FastBoard()
        self.move_count = 0
        self.model1_white = model1_white


class Arena:
    """Play matches between two models using batched MCTS with C++ backend."""

    def __init__(
        self,
        model1,
        model2,
        num_simulations: int = 400,
        c_puct: float = 2.5,
        device: str = "cuda",
        max_moves: int = 512,
        games_parallel: int = 32,
        sims_per_batch: int = 8,
        virtual_loss_c: float = 3.0,
    ):
        self.model1 = model1
        self.model2 = model2
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.device = device
        self.max_moves = max_moves
        self.games_parallel = games_parallel
        self.sims_per_batch = sims_per_batch
        self.virtual_loss_c = virtual_loss_c

    @torch.inference_mode()
    def _batch_evaluate(self, boards: List[fast_chess.FastBoard], model) -> Tuple[np.ndarray, np.ndarray]:
        """Batch evaluate positions with a model."""
        tensors = np.stack([b.to_tensor() for b in boards])
        x = torch.from_numpy(tensors).to(self.device)
        with torch.amp.autocast("cuda"):
            policy_logits, values = model(x)
        return policy_logits.float().cpu().numpy(), values.float().cpu().numpy()

    def _expand_root(self, board: fast_chess.FastBoard, logits: np.ndarray) -> MCTSNode:
        """Create and expand a root node from network output."""
        root = MCTSNode()
        legal = board.legal_moves()
        if not legal:
            return root

        moves, move_logits = [], []
        for fm in legal:
            idx = board.move_to_index(fm)
            moves.append(fm)
            move_logits.append(logits[idx])

        ml = np.array(move_logits, dtype=np.float32)
        ml -= ml.max()
        exp_ml = np.exp(ml)
        total = exp_ml.sum()
        priors = {m: float(e / total) for m, e in zip(moves, exp_ml)}

        root.expand(priors)
        root.visit_count = 1

        # Dirichlet noise for variety
        if root.children:
            noise = np.random.dirichlet([0.3] * len(root.children))
            for i, child in enumerate(root.children.values()):
                child.prior = 0.75 * child.prior + 0.25 * noise[i]

        return root

    @torch.inference_mode()
    def _run_mcts_batched(
        self,
        boards: List[fast_chess.FastBoard],
        roots: List[MCTSNode],
        model,
    ) -> None:
        """Run MCTS simulations for multiple positions using batched eval + virtual loss."""
        vl = self.virtual_loss_c
        n = len(boards)
        sims_done = [0] * n

        while True:
            leaf_infos = []

            for i in range(n):
                remaining = self.num_simulations - sims_done[i]
                if remaining <= 0:
                    continue
                n_select = min(self.sims_per_batch, remaining)
                for _ in range(n_select):
                    node = roots[i]
                    path_moves = []

                    while not node.is_leaf():
                        child = node.select_child(self.c_puct)
                        boards[i].make_move(child.move)
                        path_moves.append(child.move)

                        over, result = boards[i].is_game_over()
                        if over:
                            tv = -float(result) if result != 0 else 0.0
                            for m in reversed(path_moves):
                                boards[i].unmake_move(m)
                            child.apply_virtual_loss(vl)
                            leaf_infos.append((i, child, True, tv, None, None, None))
                            node = None
                            break
                        node = child

                    if node is None:
                        continue

                    tensor = boards[i].to_tensor()
                    legal = boards[i].legal_moves()
                    legal_moves = list(legal) if legal else None
                    legal_indices = [boards[i].move_to_index(fm) for fm in legal] if legal else None

                    for m in reversed(path_moves):
                        boards[i].unmake_move(m)
                    node.apply_virtual_loss(vl)
                    leaf_infos.append((i, node, False, 0.0, tensor, legal_moves, legal_indices))

                sims_done[i] += n_select

            if not leaf_infos:
                break

            nn_leaves = []
            for info in leaf_infos:
                _, leaf_node, is_terminal, tv, _, _, _ = info
                if is_terminal:
                    leaf_node.revert_virtual_loss(vl)
                    leaf_node.backup(tv)
                else:
                    nn_leaves.append(info)

            if nn_leaves:
                tensors = np.stack([info[4] for info in nn_leaves])
                x = torch.from_numpy(tensors).to(self.device)
                with torch.amp.autocast("cuda"):
                    policy_logits, values = model(x)
                logits_np = policy_logits.float().cpu().numpy()
                values_np = values.float().cpu().numpy()

                for j, info in enumerate(nn_leaves):
                    _, leaf_node, _, _, _, legal_moves, legal_indices = info
                    logits = logits_np[j]
                    value = float(values_np[j])

                    leaf_node.revert_virtual_loss(vl)

                    if legal_moves:
                        ml = np.array([logits[idx] for idx in legal_indices], dtype=np.float32)
                        ml -= ml.max()
                        exp_ml = np.exp(ml)
                        total = exp_ml.sum()
                        priors = {m: float(e / total) for m, e in zip(legal_moves, exp_ml)}
                        leaf_node.expand(priors)

                    leaf_node.backup(value)

            if all(s >= self.num_simulations for s in sims_done):
                break

    def _pick_best_move(self, root: MCTSNode) -> Optional[fast_chess.FastMove]:
        """Pick the most visited child's move."""
        best_move = None
        best_visits = -1
        for move, child in root.children.items():
            if child.visit_count > best_visits:
                best_visits = child.visit_count
                best_move = move
        return best_move

    def play_matches(self, num_games: int) -> Tuple[int, int, int]:
        """Play multiple games, alternating colors. Returns (wins, losses, draws) for model1."""
        wins = losses = draws = 0
        games_completed = 0

        pbar = tqdm(total=num_games, desc="Arena")

        while games_completed < num_games:
            batch_size = min(self.games_parallel, num_games - games_completed)
            active = []
            for i in range(batch_size):
                game_idx = games_completed + i
                active.append(ArenaGameState(model1_white=(game_idx % 2 == 0)))

            # Play all games in this batch to completion
            while active:
                # Group positions by which model should move
                model1_positions = []
                model2_positions = []

                for i, gs in enumerate(active):
                    is_white_turn = gs.board.side_to_move() == 0
                    if (is_white_turn and gs.model1_white) or (not is_white_turn and not gs.model1_white):
                        model1_positions.append(i)
                    else:
                        model2_positions.append(i)

                # Process each model group with batched MCTS
                moves_for_game = [None] * len(active)

                for model, positions in [
                    (self.model1, model1_positions),
                    (self.model2, model2_positions),
                ]:
                    if not positions:
                        continue

                    boards = [active[i].board for i in positions]

                    # Batch expand roots
                    logits_batch, _ = self._batch_evaluate(boards, model)
                    roots = []
                    for j in range(len(positions)):
                        roots.append(self._expand_root(boards[j], logits_batch[j]))

                    # Batched MCTS with virtual loss
                    self._run_mcts_batched(boards, roots, model)

                    # Pick best moves
                    for j, idx in enumerate(positions):
                        moves_for_game[idx] = self._pick_best_move(roots[j])

                # Apply all moves and check for finished games
                finished = []
                for i, gs in enumerate(active):
                    move = moves_for_game[i]
                    if move is None:
                        finished.append(i)
                        continue

                    gs.board.make_move(move)
                    gs.move_count += 1

                    over, _ = gs.board.is_game_over()
                    if over or gs.move_count >= self.max_moves:
                        finished.append(i)

                # Score finished games (reverse order to preserve indices during pop)
                for i in sorted(finished, reverse=True):
                    gs = active[i]
                    over, result = gs.board.is_game_over()
                    if over and result != 0:
                        stm = gs.board.side_to_move()
                        white_result = -float(result) if stm == 0 else float(result)
                        m1_result = white_result if gs.model1_white else -white_result
                    else:
                        m1_result = 0.0

                    if m1_result > 0:
                        wins += 1
                    elif m1_result < 0:
                        losses += 1
                    else:
                        draws += 1

                    pbar.update(1)
                    active.pop(i)

            games_completed += batch_size

        pbar.close()
        return wins, losses, draws
