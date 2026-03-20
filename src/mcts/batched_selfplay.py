"""Batched parallel self-play using C++ chess engine for speed.

Runs N games in parallel, batches GPU evaluations, and uses
Disservin's C++ chess library via fast_chess extension for
make/unmake moves (eliminates board.copy() bottleneck).

Key optimization: virtual loss allows selecting multiple leaves per game
per iteration, dramatically increasing GPU batch sizes and reducing the
number of sequential GPU calls from num_simulations to
num_simulations / sims_per_batch.
"""

import numpy as np
import torch
from typing import List, Tuple, Optional
from tqdm import tqdm

import fast_chess
from src.mcts.node import MCTSNode
from src.chess_env.move_encoding import POLICY_SIZE


class GameState:
    """Tracks one in-progress self-play game."""

    __slots__ = [
        "board", "root", "move_num", "game_data", "sim_count",
        "needs_root_expansion",
    ]

    def __init__(self):
        self.board = fast_chess.FastBoard()
        self.root = MCTSNode()
        self.move_num = 0
        self.game_data: list = []
        self.sim_count = 0
        self.needs_root_expansion = True


class LeafInfo:
    """Captures everything needed to evaluate and expand a leaf node."""

    __slots__ = [
        "gs", "leaf_node", "is_terminal", "terminal_value",
        "board_tensor", "legal_moves", "legal_indices",
    ]

    def __init__(self):
        self.gs: Optional[GameState] = None
        self.leaf_node: Optional[MCTSNode] = None
        self.is_terminal = False
        self.terminal_value = 0.0
        self.board_tensor: Optional[np.ndarray] = None
        self.legal_moves: Optional[list] = None
        self.legal_indices: Optional[list] = None


class BatchedMCTS:
    """Orchestrates parallel MCTS across multiple games with batched GPU eval.

    Uses virtual loss to select multiple leaves per game per iteration,
    increasing the GPU batch size from num_games_parallel to
    num_games_parallel * sims_per_batch.
    """

    def __init__(
        self,
        network,
        num_games_parallel: int = 64,
        num_simulations: int = 800,
        c_puct: float = 2.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_epsilon: float = 0.25,
        temperature_threshold: int = 30,
        max_moves: int = 512,
        device: str = "cuda",
        sims_per_batch: int = 8,
        virtual_loss_c: float = 3.0,
    ):
        self.network = network
        self.num_games_parallel = num_games_parallel
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_epsilon = dirichlet_epsilon
        self.temperature_threshold = temperature_threshold
        self.max_moves = max_moves
        self.device = device
        self.sims_per_batch = sims_per_batch
        self.virtual_loss_c = virtual_loss_c

    def generate_games(
        self, num_games_total: int,
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """Generate self-play games using batched evaluation with virtual loss."""
        all_training_data: list = []
        games_completed = 0
        n_parallel = min(self.num_games_parallel, num_games_total)

        active: List[GameState] = [GameState() for _ in range(n_parallel)]
        self._batch_expand_roots(active)

        pbar = tqdm(total=num_games_total, desc="Batched self-play")

        while games_completed < num_games_total and active:
            # Step 1: Multi-select leaves across all games using virtual loss.
            # Each game contributes up to sims_per_batch leaves per iteration,
            # so the GPU batch is up to num_games * sims_per_batch.
            all_leaves: List[LeafInfo] = []
            for gs in active:
                remaining = self.num_simulations - gs.sim_count
                n_select = min(self.sims_per_batch, remaining)
                for _ in range(n_select):
                    leaf = self._select_leaf_vl(gs)
                    all_leaves.append(leaf)
                gs.sim_count += n_select

            # Step 2: One batched GPU call for ALL leaves across ALL games
            self._batch_evaluate_leaves(all_leaves)

            # Step 3: Check which games finished their sims / game
            to_replace: List[int] = []
            for i, gs in enumerate(active):
                if gs.sim_count < self.num_simulations:
                    continue

                self._finish_move(gs)
                gs.sim_count = 0

                over, _ = gs.board.is_game_over()
                if over or gs.move_num >= self.max_moves:
                    all_training_data.extend(self._finalize_game(gs))
                    games_completed += 1
                    pbar.update(1)
                    if games_completed < num_games_total:
                        to_replace.append(i)
                    else:
                        active[i] = None
                else:
                    gs.root = MCTSNode()
                    gs.needs_root_expansion = True

            for idx in to_replace:
                active[idx] = GameState()
                active[idx].needs_root_expansion = True

            needs_exp = [gs for gs in active
                         if gs is not None and gs.needs_root_expansion]
            if needs_exp:
                self._batch_expand_roots(needs_exp)

            active = [gs for gs in active if gs is not None]

        pbar.close()
        return all_training_data

    def _select_leaf_vl(self, gs: GameState) -> LeafInfo:
        """Select a leaf using PUCT, capture its state, unmake moves, apply virtual loss.

        The board is returned to the root position after each selection,
        enabling multiple selections from the same tree.
        """
        node = gs.root
        path_moves: List[fast_chess.FastMove] = []
        leaf = LeafInfo()
        leaf.gs = gs

        while not node.is_leaf():
            child_node = node.select_child(self.c_puct)
            fm = child_node.move
            gs.board.make_move(fm)
            path_moves.append(fm)

            over, result = gs.board.is_game_over()
            if over:
                leaf.leaf_node = child_node
                leaf.is_terminal = True
                leaf.terminal_value = -float(result) if result != 0 else 0.0
                # Unmake moves back to root
                for m in reversed(path_moves):
                    gs.board.unmake_move(m)
                # Apply virtual loss so next selection avoids this path
                child_node.apply_virtual_loss(self.virtual_loss_c)
                return leaf

            node = child_node

        # Non-terminal leaf — capture tensor and legal moves before unmake
        leaf.leaf_node = node
        leaf.board_tensor = gs.board.to_tensor()
        legal = gs.board.legal_moves()
        if legal:
            leaf.legal_moves = list(legal)
            leaf.legal_indices = [gs.board.move_to_index(fm) for fm in legal]

        # Unmake moves back to root
        for m in reversed(path_moves):
            gs.board.unmake_move(m)

        # Apply virtual loss
        node.apply_virtual_loss(self.virtual_loss_c)
        return leaf

    @torch.inference_mode()
    def _batch_evaluate_leaves(self, leaves: List[LeafInfo]) -> None:
        """Batch-evaluate all leaves, revert virtual loss, expand, and backup."""
        vl = self.virtual_loss_c

        # Separate terminal vs needs-NN
        nn_leaves: List[LeafInfo] = []
        for leaf in leaves:
            if leaf.is_terminal:
                leaf.leaf_node.revert_virtual_loss(vl)
                leaf.leaf_node.backup(leaf.terminal_value)
            else:
                nn_leaves.append(leaf)

        if not nn_leaves:
            return

        # Build batch tensor
        tensors = np.stack([lf.board_tensor for lf in nn_leaves])
        x = torch.from_numpy(tensors).to(self.device)

        # Forward pass with AMP for faster inference
        with torch.amp.autocast("cuda"):
            policy_logits, value_batch = self.network(x)

        logits_np = policy_logits.float().cpu().numpy()
        values_np = value_batch.float().cpu().numpy()

        for j, leaf in enumerate(nn_leaves):
            logits = logits_np[j]
            value = float(values_np[j])

            # Revert virtual loss before real backup
            leaf.leaf_node.revert_virtual_loss(vl)

            if not leaf.legal_moves:
                leaf.leaf_node.backup(value)
                continue

            # Softmax over legal moves only using pre-captured indices
            ml = np.array([logits[idx] for idx in leaf.legal_indices],
                          dtype=np.float32)
            ml -= ml.max()
            exp_ml = np.exp(ml)
            total = exp_ml.sum()
            priors = {m: float(e / total)
                      for m, e in zip(leaf.legal_moves, exp_ml)}

            leaf.leaf_node.expand(priors)
            leaf.leaf_node.backup(value)

    @torch.inference_mode()
    def _batch_expand_roots(self, games: List[GameState]) -> None:
        """Batch-evaluate and expand root nodes, add Dirichlet noise."""
        tensors = np.stack([gs.board.to_tensor() for gs in games])
        x = torch.from_numpy(tensors).to(self.device)

        with torch.amp.autocast("cuda"):
            policy_logits, value_batch = self.network(x)

        logits_np = policy_logits.float().cpu().numpy()

        for j, gs in enumerate(games):
            logits = logits_np[j]

            legal = gs.board.legal_moves()
            moves = []
            move_logits = []
            for fm in legal:
                idx = gs.board.move_to_index(fm)
                moves.append(fm)
                move_logits.append(logits[idx])

            if moves:
                ml = np.array(move_logits, dtype=np.float32)
                ml -= ml.max()
                exp_ml = np.exp(ml)
                total = exp_ml.sum()
                priors = {m: float(e / total) for m, e in zip(moves, exp_ml)}
            else:
                priors = {}

            gs.root.expand(priors)
            gs.root.visit_count = 1

            if gs.root.children:
                noise = np.random.dirichlet(
                    [self.dirichlet_alpha] * len(gs.root.children)
                )
                for i, child in enumerate(gs.root.children.values()):
                    child.prior = (
                        (1 - self.dirichlet_epsilon) * child.prior
                        + self.dirichlet_epsilon * noise[i]
                    )

            gs.needs_root_expansion = False

    def _finish_move(self, gs: GameState) -> None:
        """Extract MCTS policy, sample a move, advance the game."""
        root = gs.root

        visit_counts = np.zeros(POLICY_SIZE, dtype=np.float32)
        for move, child in root.children.items():
            idx = gs.board.move_to_index(move)
            visit_counts[idx] = child.visit_count

        temp = 1.0 if gs.move_num < self.temperature_threshold else 0.1

        if temp < 0.01:
            action_probs = np.zeros_like(visit_counts)
            action_probs[np.argmax(visit_counts)] = 1.0
        else:
            nonzero = visit_counts > 0
            if nonzero.any():
                log_c = np.full_like(visit_counts, -np.inf)
                log_c[nonzero] = np.log(visit_counts[nonzero]) / temp
                log_c[nonzero] -= log_c[nonzero].max()
                action_probs = np.zeros_like(visit_counts)
                action_probs[nonzero] = np.exp(log_c[nonzero])
                s = action_probs.sum()
                if s > 0:
                    action_probs /= s
            else:
                action_probs = np.zeros_like(visit_counts)

        # Store training data
        tensor = gs.board.to_tensor()
        gs.game_data.append((tensor, action_probs, gs.board.side_to_move()))

        # Sample move
        nz = np.nonzero(action_probs)[0]
        if len(nz) == 0:
            gs.move_num = self.max_moves
            return

        probs = action_probs[nz]
        probs = probs / probs.sum()
        chosen = np.random.choice(nz, p=probs)

        # Find the FastMove matching this index
        chosen_move = None
        for move, child in root.children.items():
            idx = gs.board.move_to_index(move)
            if idx == chosen:
                chosen_move = move
                break

        if chosen_move is None:
            legal = gs.board.legal_moves()
            if not legal:
                gs.move_num = self.max_moves
                return
            chosen_move = legal[np.random.randint(len(legal))]

        gs.board.make_move(chosen_move)
        gs.move_num += 1

    def _finalize_game(
        self, gs: GameState,
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """Convert game data to training triples with result perspective."""
        over, result = gs.board.is_game_over()
        if over:
            if result == 1:
                stm = gs.board.side_to_move()
                white_result = float(result) if stm == 0 else -float(result)
            elif result == -1:
                stm = gs.board.side_to_move()
                white_result = float(result) if stm == 0 else -float(result)
            else:
                white_result = 0.0
        else:
            white_result = 0.0

        training_data = []
        for tensor, policy, stm in gs.game_data:
            value = white_result if stm == 0 else -white_result
            training_data.append((tensor, policy, value))
        return training_data
