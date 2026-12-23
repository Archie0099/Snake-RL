import torch
import numpy as np
import random
from collections import deque
from model import CNNQNet
from trainer import QTrainer

MAX_MEMORY          = 200_000
BATCH_SIZE          = 128
LR                  = 0.0001
GAMMA               = 0.95
TARGET_UPDATE_EVERY = 500   # steps between target-net syncs


class SnakeAgent:
    def __init__(self, device=None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {self.device}")

        self.n_games      = 0
        self.epsilon      = 1.0
        self.steps_trained = 0
        self.memory       = deque(maxlen=MAX_MEMORY)

        self.model        = CNNQNet().to(self.device)
        self.target_model = CNNQNet().to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()   # target is never trained directly

        self.trainer = QTrainer(
            self.model, self.target_model, lr=LR, gamma=GAMMA
        )

    # ── Action selection ───────────────────────────────────────────────────────

    def get_action(self, board, game):
        """
        Epsilon-greedy with flood fill safety filter.

        For every candidate action:
          1. Check if the resulting cell is immediately fatal (wall / body).
          2. Run BFS to count reachable cells from that cell.
          3. Mark action as 'safe' when reachable space ≥ snake length.

        Exploration: pick randomly among safe actions (or least-bad if none).
        Exploitation: pick highest Q-value among safe actions (or least-bad).
        """
        self.epsilon = max(0.05, 0.995 ** self.n_games)

        # Get Q-values (always, even when exploring - used for greedy branch)
        with torch.no_grad():
            tensor   = torch.tensor(board, dtype=torch.float32).unsqueeze(0).to(self.device)
            q_values = self.model(tensor).squeeze(0).cpu().numpy()   # (3,)

        snake_length = len(game.snake)
        body_set     = set(tuple(p) for p in game.snake[:-1])  # exclude tail
        safe_actions = []
        space_counts = []

        for a in (0, 1, 2):
            nr, nc = game.get_next_head(a)
            # Immediately fatal?
            if game._is_wall(nr, nc) or (nr, nc) in body_set:
                space_counts.append(0)
                continue
            count = game.flood_fill_count((nr, nc))
            space_counts.append(count)
            if count >= snake_length:
                safe_actions.append(a)

        # Explore
        if random.random() < self.epsilon:
            if safe_actions:
                return random.choice(safe_actions)
            return int(np.argmax(space_counts))   # least bad

        # Exploit
        if safe_actions:
            return max(safe_actions, key=lambda a: q_values[a])
        return int(np.argmax(space_counts))        # all unsafe - least bad

    # ── Memory ─────────────────────────────────────────────────────────────────

    def remember(self, board, action, reward, next_board, done):
        self.memory.append((board, action, reward, next_board, done))

    # ── Training ───────────────────────────────────────────────────────────────

    def train_short_memory(self, board, action, reward, next_board, done):
        self._train_batch([board], [action], [reward], [next_board], [done])

    def train_long_memory(self):
        if len(self.memory) < BATCH_SIZE:
            return
        batch = random.sample(self.memory, BATCH_SIZE)
        boards, actions, rewards, next_boards, dones = zip(*batch)
        self._train_batch(boards, actions, rewards, next_boards, dones)

    def _train_batch(self, boards, actions, rewards, next_boards, dones):
        states      = torch.tensor(np.array(boards),      dtype=torch.float32).to(self.device)
        next_states = torch.tensor(np.array(next_boards), dtype=torch.float32).to(self.device)
        actions_t   = torch.tensor(actions,  dtype=torch.long).to(self.device)
        rewards_t   = torch.tensor(rewards,  dtype=torch.float32).to(self.device)
        dones_t     = torch.tensor(dones,    dtype=torch.bool).to(self.device)

        # Single-sample: add batch dim
        if states.dim() == 3:
            states      = states.unsqueeze(0)
            next_states = next_states.unsqueeze(0)

        self.trainer.train_step(states, actions_t, rewards_t, next_states, dones_t)

        self.steps_trained += 1
        if self.steps_trained % TARGET_UPDATE_EVERY == 0:
            self.target_model.load_state_dict(self.model.state_dict())
