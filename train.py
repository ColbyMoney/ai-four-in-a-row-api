"""
Monte Carlo Tree Search (MCTS) + self-play training loop.
Optimised for GPU parallelism: all MCTS leaf evaluations within a simulation
step are batched into a single GPU forward pass across PARALLEL_GAMES games.

Run offline to produce a trained model:
    python train.py

A snapshot is saved after every iteration:
    models/ai-four-in-a-row-model-iteration-{total_games}.pt
"""

import math
import os
import random
import time
from collections import deque
from datetime import datetime
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

from game import Connect4, COLS
from model import build_model, FourInARowNet

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
DEVICE             = "cuda" if torch.cuda.is_available() else "cpu"
NUM_ITERATIONS     = 100
GAMES_PER_ITER     = 1000
MCTS_SIMS          = 250
PARALLEL_GAMES     = 200 # games evaluated simultaneously; sets GPU batch size
REPLAY_BUFFER_SIZE = 50_000
BATCH_SIZE         = 512
EPOCHS_PER_ITER    = 5
LR                 = 1e-3
L2_REG             = 1e-4
C_PUCT             = 1.5
TEMPERATURE_MOVES  = 20
CHECKPOINT_DIR     = "models"
CHECKPOINT_PATH    = os.path.join(CHECKPOINT_DIR, "ai-four-in-a-row-model-iteration-current.pt")

# GPU performance flags (no-op on CPU)
if DEVICE == "cuda":
    torch.backends.cudnn.benchmark        = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True


def ts() -> str:
    """Timestamp prefix for log lines."""
    return datetime.now().strftime("[%H:%M:%S]")


# ---------------------------------------------------------------------------
# MCTS
# ---------------------------------------------------------------------------
class MCTSNode:
    __slots__ = ("game", "parent", "move", "children", "visit_count",
                 "value_sum", "prior", "is_expanded")

    def __init__(self, game: Connect4, parent=None, move=None, prior: float = 0.0):
        self.game        = game
        self.parent      = parent
        self.move        = move
        self.children: dict[int, "MCTSNode"] = {}
        self.visit_count = 0
        self.value_sum   = 0.0
        self.prior       = prior
        self.is_expanded = False

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def ucb_score(self, parent_visits: int) -> float:
        u = C_PUCT * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)
        return self.q_value + u


def _backpropagate(node: MCTSNode, value: float) -> None:
    while node is not None:
        node.visit_count += 1
        node.value_sum   += value
        value             = -value
        node              = node.parent


def _select_leaf(root: MCTSNode) -> MCTSNode:
    node = root
    while node.is_expanded and not node.game.is_terminal():
        best_move = max(
            node.children,
            key=lambda m: node.children[m].ucb_score(node.visit_count),
        )
        node = node.children[best_move]
    return node


def _expand_node(node: MCTSNode, policy_logits: torch.Tensor, value: float) -> None:
    """Expand a leaf using pre-computed network outputs."""
    valid_moves = node.game.get_valid_moves()
    mask        = torch.full((COLS,), float("-inf"), device=policy_logits.device)
    for m in valid_moves:
        mask[m] = 0.0
    priors = F.softmax(policy_logits + mask, dim=-1).cpu().numpy()
    for move in valid_moves:
        child_game = node.game.copy()
        child_game.make_move(move)
        node.children[move] = MCTSNode(
            child_game, parent=node, move=move, prior=float(priors[move])
        )
    node.is_expanded = True


def batched_mcts(
    net: FourInARowNet, games: List[Connect4], num_sims: int
) -> List[np.ndarray]:
    """
    Run MCTS for multiple games simultaneously.

    All leaf nodes that need neural-network evaluation within a single
    simulation step are stacked into one GPU forward pass (batch size up to
    PARALLEL_GAMES), replacing the original batch-size-1 approach.
    """
    roots = [MCTSNode(g.copy()) for g in games]

    for _ in range(num_sims):
        to_expand: List[MCTSNode] = []

        for root in roots:
            leaf = _select_leaf(root)
            if leaf.game.is_terminal():
                value = leaf.game.get_outcome(leaf.game.current_player)
                _backpropagate(leaf, -value)
            else:
                to_expand.append(leaf)

        if not to_expand:
            continue

        # Single batched forward pass for all leaves this simulation step
        boards   = np.stack([n.game.get_board_tensor() for n in to_expand])
        boards_t = torch.tensor(boards, dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            policy_logits_batch, values_batch = net(boards_t)

        for idx, node in enumerate(to_expand):
            val = values_batch[idx].item()
            _expand_node(node, policy_logits_batch[idx], val)
            _backpropagate(node, -val)

    policies = []
    for root in roots:
        policy = np.zeros(COLS, dtype=np.float32)
        for move, child in root.children.items():
            policy[move] = child.visit_count
        if policy.sum() > 0:
            policy /= policy.sum()
        policies.append(policy)
    return policies


# ---------------------------------------------------------------------------
# Self-play
# ---------------------------------------------------------------------------
Experience = Tuple[np.ndarray, np.ndarray, float]


def self_play_batch(net: FourInARowNet, num_games: int) -> List[Experience]:
    """
    Run num_games self-play games using batched MCTS.
    Up to PARALLEL_GAMES games share each GPU evaluation round.
    """
    all_experiences: List[Experience] = []
    games_completed = 0

    while games_completed < num_games:
        batch_size  = min(PARALLEL_GAMES, num_games - games_completed)
        games       = [Connect4() for _ in range(batch_size)]
        histories: List[List[Tuple]] = [[] for _ in range(batch_size)]
        move_counts = [0] * batch_size
        active      = list(range(batch_size))

        while active:
            policies = batched_mcts(net, [games[i] for i in active], MCTS_SIMS)

            still_active = []
            for local_idx, game_idx in enumerate(active):
                game = games[game_idx]
                pi   = policies[local_idx]
                histories[game_idx].append(
                    (game.get_board_tensor(), pi, game.current_player)
                )

                if move_counts[game_idx] < TEMPERATURE_MOVES:
                    valid  = game.get_valid_moves()
                    probs  = np.array([pi[m] for m in valid], dtype=np.float64)
                    probs /= probs.sum()
                    move   = random.choices(valid, weights=probs)[0]
                else:
                    move = int(np.argmax(pi))

                game.make_move(move)
                move_counts[game_idx] += 1

                if game.is_terminal():
                    for board_t, pol, player in histories[game_idx]:
                        all_experiences.append(
                            (board_t, pol, game.get_outcome(player))
                        )
                    games_completed += 1
                else:
                    still_active.append(game_idx)

            active = still_active

    return all_experiences


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_step(
    net: FourInARowNet,
    optimizer: Adam,
    scaler: GradScaler,
    replay_buffer: deque,
) -> Optional[float]:
    if len(replay_buffer) < BATCH_SIZE:
        return None

    batch                    = random.sample(replay_buffer, BATCH_SIZE)
    boards, policies, values = zip(*batch)

    boards_t   = torch.tensor(np.array(boards),   dtype=torch.float32, device=DEVICE)
    policies_t = torch.tensor(np.array(policies), dtype=torch.float32, device=DEVICE)
    values_t   = torch.tensor(np.array(values),   dtype=torch.float32, device=DEVICE)

    # bfloat16 has the same exponent range as float32 — safe with custom BatchNorm
    with autocast(DEVICE, dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
        policy_logits, value_preds = net(boards_t)
        policy_loss = F.cross_entropy(policy_logits, policies_t)
        value_loss  = F.mse_loss(value_preds, values_t)
        loss        = policy_loss + value_loss

    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    return loss.item()


def save_iteration_checkpoint(net: FourInARowNet, total_games: int) -> None:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    state     = {"total_games": total_games, "model_state": net.state_dict()}
    iter_path = os.path.join(
        CHECKPOINT_DIR, f"ai-four-in-a-row-model-iteration-v2-{total_games}.pt"
    )
    torch.save(state, iter_path)
    torch.save(state, CHECKPOINT_PATH)
    print(f"{ts()} Saved → {iter_path}")


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main() -> None:
    print(f"{ts()} Training on: {DEVICE}")
    if DEVICE == "cuda":
        print(f"{ts()} GPU: {torch.cuda.get_device_name(0)}")

    net       = build_model().to(DEVICE)
    optimizer = Adam(net.parameters(), lr=LR, weight_decay=L2_REG)
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_ITERATIONS)
    scaler    = GradScaler("cuda", enabled=(DEVICE == "cuda"))
    replay_buffer: deque = deque(maxlen=REPLAY_BUFFER_SIZE)

    total_games = 0
    iter_times: List[float] = []

    for iteration in range(1, NUM_ITERATIONS + 1):
        t_iter = time.time()
        print(f"\n{ts()} === Iteration {iteration}/{NUM_ITERATIONS} | "
              f"total games so far: {total_games} ===")

        # ── Self-play ────────────────────────────────────────────────────────
        net.eval()
        t_sp = time.time()
        print(f"{ts()} Self-play  {GAMES_PER_ITER} games | "
              f"{MCTS_SIMS} sims/move | {PARALLEL_GAMES} parallel")

        experiences = self_play_batch(net, GAMES_PER_ITER)
        replay_buffer.extend(experiences)
        total_games += GAMES_PER_ITER
        sp_elapsed   = time.time() - t_sp

        print(f"{ts()} Self-play done | {len(experiences)} experiences | "
              f"buffer={len(replay_buffer)} | "
              f"{sp_elapsed:.1f}s  ({sp_elapsed / GAMES_PER_ITER:.2f}s/game)")

        # ── Train ────────────────────────────────────────────────────────────
        net.train()
        t_tr       = time.time()
        total_loss = 0.0
        steps      = 0
        for _ in range(EPOCHS_PER_ITER):
            for _ in range(max(1, len(experiences) // BATCH_SIZE)):
                loss = train_step(net, optimizer, scaler, replay_buffer)
                if loss is not None:
                    total_loss += loss
                    steps      += 1
        scheduler.step()

        avg_loss   = total_loss / steps if steps else 0.0
        tr_elapsed = time.time() - t_tr
        print(f"{ts()} Training done | avg_loss={avg_loss:.4f} | "
              f"steps={steps} | {tr_elapsed:.1f}s")

        # ── Checkpoint ───────────────────────────────────────────────────────
        save_iteration_checkpoint(net, total_games)

        # ── ETA ──────────────────────────────────────────────────────────────
        iter_elapsed = time.time() - t_iter
        iter_times.append(iter_elapsed)
        rolling_avg  = sum(iter_times[-5:]) / len(iter_times[-5:])
        remaining    = rolling_avg * (NUM_ITERATIONS - iteration)
        print(f"{ts()} Iteration {iteration} done | "
              f"{iter_elapsed:.1f}s | ETA {remaining / 60:.1f} min")

    print(f"\n{ts()} Training complete. Total self-play games: {total_games}")


if __name__ == "__main__":
    main()
