"""
Inference module: load a trained model checkpoint and select the best move.

Usage example:
    from inference import FourInARowAI
    ai = FourInARowAI("models/connect4_v1.pt")
    move = ai.best_move(game)
"""

import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from game import Connect4, COLS, ROWS, EMPTY
from model import build_model, FourInARowNet
from train import batched_mcts

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_CHECKPOINT = os.path.join("models", "ai-four-in-a-row-model-iteration-current.pt")
DEFAULT_MCTS_SIMS = 500  # more sims at inference time for stronger play

DIFFICULTY_CHECKPOINTS: dict[str, str] = {
    "medium":   os.path.join("models", "ai-four-in-a-row-model-iteration-v1-45000.pt"),
    "hard": os.path.join("models", "ai-four-in-a-row-model-iteration-v2-13000.pt"),
    "legendary":   os.path.join("models", "ai-four-in-a-row-model-iteration-v3-42000.pt"),
}

# Cache one FourInARowAI instance per difficulty so repeated API calls don't reload weights.
_ai_cache: dict[str, "FourInARowAI"] = {}


# ---------------------------------------------------------------------------
# Tactical threat detection
# ---------------------------------------------------------------------------
# def _drop_row(board: np.ndarray, col: int) -> int:
#     """Return the row a piece would land in for the given column, or -1 if full."""
#     for row in range(ROWS - 1, -1, -1):
#         if board[row][col] == EMPTY:
#             return row
#     return -1


# def _is_winning_move(board: np.ndarray, col: int, player: int) -> bool:
#     """Return True if dropping player's piece in col wins the game."""
#     row = _drop_row(board, col)
#     if row == -1:
#         return False
#     b = board.copy()
#     b[row][col] = player
#     # Check all four directions through (row, col)
#     for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
#         count = 1
#         for sign in (1, -1):
#             r, c = row + sign * dr, col + sign * dc
#             while 0 <= r < ROWS and 0 <= c < COLS and b[r][c] == player:
#                 count += 1
#                 r += sign * dr
#                 c += sign * dc
#         if count >= 4:
#             return True
#     return False


# def check_immediate_threat(game: Connect4) -> int | None:
#     """
#     Return a forced move column if one exists, else None.

#     Priority:
#       1. Take the win — if the current player can win right now, do it.
#       2. Block the loss — if the opponent wins on their next move, block it.
#     """
#     board        = game.board
#     current      = game.current_player
#     opponent     = 2 if current == 1 else 1
#     valid_moves  = game.get_valid_moves()

#     # 1. Win immediately
#     for col in valid_moves:
#         if _is_winning_move(board, col, current):
#             return col

#     # 2. Block opponent's immediate win
#     for col in valid_moves:
#         if _is_winning_move(board, col, opponent):
#             return col

#     return None


# def _gives_opponent_win(board: np.ndarray, col: int, current: int) -> bool:
#     """
#     Return True if playing col leaves the opponent with at least one
#     immediate winning reply on their next turn.
#     """
#     row = _drop_row(board, col)
#     if row == -1:
#         return False
#     b        = board.copy()
#     b[row][col] = current
#     opponent = 2 if current == 1 else 1
#     for c in range(COLS):
#         if _is_winning_move(b, c, opponent):
#             return True
#     return False


# def filter_losing_moves(game: Connect4, pi: np.ndarray) -> np.ndarray:
#     """
#     Zero out columns in the MCTS policy that hand the opponent a free win
#     on their very next turn.  Falls back to the original policy if every
#     valid move is a losing move (nothing we can do).
#     """
#     board       = game.board
#     current     = game.current_player
#     valid_moves = game.get_valid_moves()

#     safe = [m for m in valid_moves if not _gives_opponent_win(board, m, current)]
#     if not safe:          # all moves lose — return unfiltered so MCTS picks least bad
#         return pi

#     filtered = pi.copy()
#     for m in valid_moves:
#         if m not in safe:
#             filtered[m] = 0.0

#     # If no safe move was visited by MCTS (sparse policy), fall back to a
#     # uniform distribution over safe moves so argmax doesn't silently pick
#     # column 0 (which may be full or unsafe).
#     if filtered.sum() == 0.0:
#         for m in safe:
#             filtered[m] = 1.0

#     return filtered


class FourInARowAI:
    def __init__(
        self,
        checkpoint_path: str = DEFAULT_CHECKPOINT,
        mcts_sims: int = DEFAULT_MCTS_SIMS,
    ):
        self.checkpoint_path = checkpoint_path
        self.mcts_sims = mcts_sims
        self.net = build_model().to(DEVICE)
        self._load(checkpoint_path)
        self.net.eval()

    def _load(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No model checkpoint found at '{path}'. "
                "Run train.py first to generate a checkpoint."
            )
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
        state = checkpoint.get("model_state", checkpoint)
        self.net.load_state_dict(state)
        total_games = checkpoint.get("total_games", checkpoint.get("iteration", "?"))
        print(f"Loaded model from '{path}' (total_games={total_games})")

    def best_move(self, game: Connect4, use_mcts: bool = True) -> int:
        """
        Return the column index of the best move.

        Args:
            game:      Current game state.
            use_mcts:  If True (default), run MCTS for stronger play.
                       If False, use the raw policy head (faster but weaker).
        """
        valid_moves = game.get_valid_moves()
        if not valid_moves:
            raise ValueError("No valid moves available.")

        # Tactical override: win immediately or block an immediate loss
        # forced = check_immediate_threat(game)
        # if forced is not None:
        #     return forced

        if use_mcts:
            pi = batched_mcts(self.net, [game], self.mcts_sims)[0]
            # pi = filter_losing_moves(game, pi)
            return int(np.argmax(pi))

        # Fast greedy from raw policy
        board_tensor = torch.tensor(
            game.get_board_tensor(), dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            policy_logits, _ = self.net(board_tensor)

        mask = torch.full((COLS,), float("-inf"), device=DEVICE)
        for m in valid_moves:
            mask[m] = 0.0
        probs = F.softmax(policy_logits.squeeze(0) + mask, dim=-1).cpu().numpy()
        return int(np.argmax(probs))

    def move_probabilities(self, game: Connect4) -> dict[int, float]:
        """Return a dict mapping each valid column to its MCTS visit-count probability."""
        pi = batched_mcts(self.net, [game], self.mcts_sims)[0]
        return {col: float(pi[col]) for col in game.get_valid_moves()}

    def evaluate_position(self, game: Connect4) -> float:
        """
        Return the model's value estimate for the current position.
        +1.0 = current player is winning, -1.0 = current player is losing.
        """
        board_tensor = torch.tensor(
            game.get_board_tensor(), dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            _, value = self.net(board_tensor)
        return float(value.item())


# Singleton used by main.py so the model is only loaded once at startup.
_ai_instance: Optional[FourInARowAI] = None


def get_ai(checkpoint_path: str = DEFAULT_CHECKPOINT, mcts_sims: int = DEFAULT_MCTS_SIMS) -> FourInARowAI:
    global _ai_instance
    if _ai_instance is None:
        _ai_instance = FourInARowAI(checkpoint_path, mcts_sims)
    return _ai_instance


def reload_ai() -> None:
    """Replace the singleton with a freshly loaded copy of the checkpoint."""
    global _ai_instance
    if _ai_instance is not None:
        # Construct a new instance so in-flight requests finish on the old one
        _ai_instance = FourInARowAI(_ai_instance.checkpoint_path, _ai_instance.mcts_sims)


def get_ai_for_difficulty(difficulty: str = "medium") -> FourInARowAI:
    """Return a cached FourInARowAI for the requested difficulty level.

    Falls back to the default current-model singleton when a versioned
    checkpoint file doesn't exist yet (e.g. hard/v3 still in training).
    """
    ckpt = DIFFICULTY_CHECKPOINTS.get(difficulty)
    if ckpt is None or not os.path.exists(ckpt):
        return get_ai()
    if difficulty not in _ai_cache:
        _ai_cache[difficulty] = FourInARowAI(ckpt, DEFAULT_MCTS_SIMS)
    return _ai_cache[difficulty]
