import torch
import numpy as np
import random
from model import CNNQNet
from trainer import QTrainer

MAX_MEMORY  = 200_000
BATCH_SIZE  = 128
LR          = 1e-4
GAMMA       = 0.95
TRAIN_EVERY = 4        # one 128-batch PER update every 4 env steps
MIN_REPLAY  = 5_000    # warm-up: no training until buffer has this many
TAU         = 0.005    # soft target update rate (Polyak averaging)

# ── PER hyperparameters ────────────────────────────────────────────────────────
ALPHA       = 0.6      # priority exponent (0=uniform, 1=full priority)
BETA_START  = 0.4      # IS weight starting value
BETA_END    = 1.0      # IS weight final value (fully unbiased)
BETA_FRAMES = 200_000  # gradient steps to anneal beta over
PER_EPS     = 1e-6     # added to TD errors to prevent zero priority


# ── SumTree ────────────────────────────────────────────────────────────────────

class SumTree:
    """
    Binary segment tree: leaves = priorities, internal nodes = sums.
    O(log n) add, update, and stratified sample.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree     = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data     = [None] * capacity
        self.size     = 0
        self.ptr      = 0           # write pointer (ring buffer)

    @property
    def total(self):
        return float(self.tree[0])

    def add(self, priority, data):
        idx = self.ptr + self.capacity - 1
        self.data[self.ptr] = data
        self.update(idx, priority)
        self.ptr  = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, tree_idx, priority):
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        while tree_idx > 0:            # propagate delta to root
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += delta

    def get(self, s):
        """Walk tree from root; return (tree_idx, priority, data)."""
        idx = 0
        while True:
            left  = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s  -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        return idx, float(self.tree[idx]), self.data[data_idx]


# ── PER replay buffer ──────────────────────────────────────────────────────────

class PERMemory:
    """
    Prioritized Experience Replay backed by a SumTree.

    Boards are stored as float16 (halves RAM: ~2.2 GB at full capacity)
    and converted back to float32 at sample time. Each transition also
    carries the invalid-action mask of the NEXT state, used to mask the
    bootstrap target in the trainer.

    New transitions enter at max_priority so they are sampled at least
    once before receiving a data-driven priority from their first TD error.
    """

    def __init__(self, capacity, alpha=ALPHA):
        self.tree         = SumTree(capacity)
        self.alpha        = alpha
        self.max_priority = 1.0

    def add(self, state, action, reward, next_state, done, next_invalid):
        data = (
            np.asarray(state,      dtype=np.float16),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float16),
            bool(done),
            np.asarray(next_invalid, dtype=bool),
        )
        self.tree.add(self.max_priority, data)

    def sample(self, batch_size, beta):
        """
        Stratified sampling: divide [0, total] into batch_size segments,
        draw one sample per segment.
        Returns ((states, actions, rewards, next_states, dones, masks),
                 tree_idxs, IS_weights).
        """
        batch, idxs, priorities = [], [], []
        segment = self.tree.total / batch_size

        for i in range(batch_size):
            s = random.uniform(segment * i, segment * (i + 1))
            idx, priority, data = self.tree.get(s)
            while data is None:       # guard against uninitialised leaves
                s = random.uniform(0, self.tree.total)
                idx, priority, data = self.tree.get(s)
            batch.append(data)
            idxs.append(idx)
            priorities.append(max(priority, PER_EPS))

        # Importance-sampling weights: down-weight over-sampled transitions
        probs   = np.array(priorities) / (self.tree.total + 1e-8)
        weights = (self.tree.size * probs) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)

        states      = np.stack([d[0] for d in batch]).astype(np.float32)
        actions     = np.array([d[1] for d in batch], dtype=np.int64)
        rewards     = np.array([d[2] for d in batch], dtype=np.float32)
        next_states = np.stack([d[3] for d in batch]).astype(np.float32)
        dones       = np.array([d[4] for d in batch], dtype=bool)
        masks       = np.stack([d[5] for d in batch])

        return (states, actions, rewards, next_states, dones, masks), idxs, weights

    def update_priorities(self, idxs, td_errors):
        priorities = (np.abs(td_errors) + PER_EPS) ** self.alpha
        for idx, p in zip(idxs, priorities):
            self.tree.update(idx, float(p))
            self.max_priority = max(self.max_priority, float(p))

    def __len__(self):
        return self.tree.size


# ── Agent ──────────────────────────────────────────────────────────────────────

class SnakeAgent:
    def __init__(self, device=None):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        print(f"Using device: {self.device}")

        self.n_games    = 0
        self.env_steps  = 0
        self.grad_steps = 0
        self.memory     = PERMemory(MAX_MEMORY)

        self.model        = CNNQNet().to(self.device)
        self.target_model = CNNQNet().to(self.device)
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

        self.trainer = QTrainer(self.model, self.target_model, lr=LR, gamma=GAMMA)

    @property
    def epsilon(self):
        return max(0.05, 0.99998 ** self.grad_steps)

    # ── Action selection ───────────────────────────────────────────────────────

    def get_action(self, board, game):
        """
        Epsilon-greedy with flood-fill safety filter.
        Q-values computed only in the exploit branch.
        """
        snake_length = len(game.snake)
        body_set     = set(tuple(p) for p in game.snake[:-1])
        safe_actions = []
        space_counts = []

        for a in (0, 1, 2):
            nr, nc = game.get_next_head(a)
            if game._is_wall(nr, nc) or (nr, nc) in body_set:
                space_counts.append(0)
                continue
            # If this move EATS, the tail does NOT vacate - count space
            # with the tail still in place (exclude_tail=False).
            eats  = (nr, nc) == game.food
            count = game.flood_fill_count((nr, nc), exclude_tail=not eats)
            space_counts.append(count)
            if count >= snake_length:
                safe_actions.append(a)

        # Explore
        if random.random() < self.epsilon:
            if safe_actions:
                return random.choice(safe_actions)
            return int(np.argmax(space_counts))

        # Exploit
        with torch.no_grad():
            tensor   = torch.tensor(board, dtype=torch.float32) \
                            .unsqueeze(0).to(self.device)
            q_values = self.model(tensor).squeeze(0).cpu().numpy()

        if safe_actions:
            return max(safe_actions, key=lambda a: q_values[a])
        return int(np.argmax(space_counts))

    # ── Memory ─────────────────────────────────────────────────────────────────

    def remember(self, board, action, reward, next_board, done, next_invalid):
        self.memory.add(board, action, reward, next_board, done, next_invalid)

    # ── Training ───────────────────────────────────────────────────────────────

    def maybe_train(self):
        """
        Called once per env step. Runs one 128-batch PER update every
        TRAIN_EVERY steps once the buffer is warm.

        This replaces the old scheme (batch-1 update every step + one
        128-batch per episode): same data throughput, far less gradient
        noise, and the GPU is actually used.
        """
        self.env_steps += 1
        if len(self.memory) < MIN_REPLAY:
            return None
        if self.env_steps % TRAIN_EVERY != 0:
            return None

        # Anneal beta from BETA_START → BETA_END over BETA_FRAMES grad steps
        beta = min(BETA_END,
                   BETA_START + self.grad_steps * (BETA_END - BETA_START) / BETA_FRAMES)

        (states, actions, rewards, next_states, dones, masks), idxs, weights = \
            self.memory.sample(BATCH_SIZE, beta)

        states_t      = torch.from_numpy(states).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        actions_t     = torch.from_numpy(actions).to(self.device)
        rewards_t     = torch.from_numpy(rewards).to(self.device)
        dones_t       = torch.from_numpy(dones).to(self.device)
        masks_t       = torch.from_numpy(masks).to(self.device)
        weights_t     = torch.from_numpy(weights).to(self.device)

        loss, td_errors = self.trainer.train_step(
            states_t, actions_t, rewards_t, next_states_t, dones_t,
            masks_t, weights=weights_t,
        )
        self.memory.update_priorities(idxs, td_errors)

        self.grad_steps += 1
        self._soft_update()
        return loss

    def _soft_update(self):
        """Polyak averaging: target ← (1−τ)·target + τ·online, every grad
        step. Smoother than hard syncs - no periodic target-jump cliffs."""
        with torch.no_grad():
            for tp, p in zip(self.target_model.parameters(),
                             self.model.parameters()):
                tp.data.mul_(1.0 - TAU).add_(p.data, alpha=TAU)
