"""
mcts.py - single-player Monte-Carlo Tree Search with PUCT, for Snake.

Key properties:
  • Discounted backups: Q(s,a) = r + γ·V(child) - required because Snake
    episodes are thousands of steps long (γ = 0.99).
  • Min-max Q normalization (MuZero-style): returns are unbounded-ish, so
    Q is rescaled to [0,1] inside the tree before mixing with the prior
    term - otherwise c_puct would need constant retuning.
  • Lazy materialization: a child's simulator state is only cloned+stepped
    the first time the search walks into it.
  • Batched leaf evaluation with virtual loss: up to `batch` leaves are
    collected per network call - the big GPU speedup.
  • Legality masking: immediately fatal moves get prior 0 (like chess
    illegal-move masking). No flood fill, no strategy crutches.
  • Dirichlet noise at the root during self-play for exploration.
"""

import math
import numpy as np

GAMMA   = 0.99
C_PUCT  = 1.5
VLOSS_W = 3.0      # virtual-loss penalty on W per in-flight visit
DIRICHLET_ALPHA = 1.0
DIRICHLET_EPS   = 0.25


class MinMaxStats:
    """Tracks the Q-value range seen in this tree for normalization."""
    __slots__ = ("lo", "hi")

    def __init__(self):
        self.lo = float("inf")
        self.hi = float("-inf")

    def update(self, v):
        self.lo = min(self.lo, v)
        self.hi = max(self.hi, v)

    def normalize(self, v):
        if self.hi > self.lo:
            return (v - self.lo) / (self.hi - self.lo)
        return 0.5


class Node:
    __slots__ = ("prior", "n", "w", "pending", "reward", "done", "sim", "children")

    def __init__(self, prior):
        self.prior    = prior
        self.n        = 0
        self.w        = 0.0
        self.pending  = 0      # visits in flight, still carrying virtual loss
        self.reward   = 0.0    # reward on the edge INTO this node
        self.done     = False
        self.sim      = None   # SnakeSim, materialized lazily
        self.children = {}     # action -> Node

    def q(self):
        return self.w / self.n if self.n > 0 else 0.0

    @property
    def expanded(self):
        return bool(self.children)


class MCTS:
    def __init__(self, net, device, sims=64, batch=8,
                 c_puct=C_PUCT, gamma=GAMMA, rng=None):
        self.net    = net
        self.device = device
        self.sims   = sims
        self.batch  = batch
        self.c_puct = c_puct
        self.gamma  = gamma
        self.rng    = rng or np.random.default_rng()

    # ── Public API ─────────────────────────────────────────────────────────────

    def run(self, root_sim, add_noise=True):
        """
        Search from root_sim (not mutated). Returns
        (visit_counts np(3,) float, root_value float).
        """
        root = Node(1.0)
        root.sim = root_sim.clone()

        minmax = MinMaxStats()

        # Expand + evaluate root, seed its stats with the network value
        v0 = self._expand(root)
        root.n, root.w = 1, v0
        if add_noise:
            self._add_dirichlet(root)

        started, completed = 1, 1          # root eval counts as one sim
        pending = []                       # [(leaf_node, path)]

        while completed < self.sims:
            if started < self.sims:
                node, path = self._select(root, minmax)
                self._apply_vloss(path)
                started += 1
                if node.done:
                    self._backup(path, 0.0, minmax)   # terminal: V(leaf)=0
                    completed += 1
                else:
                    pending.append((node, path))

            if pending and (len(pending) >= self.batch or started >= self.sims):
                completed += self._flush(pending, minmax)
                pending = []

        visits = np.array(
            [root.children[a].n if a in root.children else 0 for a in (0, 1, 2)],
            dtype=np.float64,
        )
        if visits.sum() == 0:   # sims=1 edge case: fall back to raw priors
            visits = np.array([root.children[a].prior for a in (0, 1, 2)])
        return visits, root.q()

    # ── Selection ──────────────────────────────────────────────────────────────

    def _select(self, root, minmax):
        node, path = root, [root]
        while node.expanded and not node.done:
            a, child = self._best_child(node, minmax)
            if child.sim is None:                      # lazy materialization
                child.sim = node.sim.clone()
                r, d = child.sim.step(a)
                child.reward, child.done = r, d
            node = child
            path.append(node)
        return node, path

    def _best_child(self, node, minmax):
        sqrt_n = math.sqrt(node.n)
        best_score, best = -float("inf"), None
        for a, child in node.children.items():
            if child.n > 0:
                q = minmax.normalize(child.reward + self.gamma * child.q())
            else:
                q = 0.0
            u = self.c_puct * child.prior * sqrt_n / (1 + child.n)
            s = q + u
            if s > best_score:
                best_score, best = s, (a, child)
        return best

    # ── Expansion / evaluation ─────────────────────────────────────────────────

    def _priors_for(self, node, raw_priors):
        """Mask immediately fatal moves (unless all are fatal) and renorm."""
        mask = node.sim.fatal_mask()
        p = raw_priors.astype(np.float64).copy()
        if not mask.all():
            p[mask] = 0.0
        t = p.sum()
        return p / t if t > 0 else np.full(3, 1 / 3)

    def _expand(self, node):
        """Evaluate one node with the net, create children. Returns value."""
        priors, values = self.net.infer(node.sim.get_state()[None], self.device)
        p = self._priors_for(node, priors[0])
        node.children = {a: Node(p[a]) for a in (0, 1, 2)}
        return float(values[0])

    def _flush(self, pending, minmax):
        """Batch-evaluate pending leaves, expand, back up."""
        states = np.stack([n.sim.get_state() for n, _ in pending])
        priors, values = self.net.infer(states, self.device)
        for i, (node, path) in enumerate(pending):
            if not node.expanded:          # guard: duplicates expand once
                p = self._priors_for(node, priors[i])
                node.children = {a: Node(p[a]) for a in (0, 1, 2)}
            self._backup(path, float(values[i]), minmax)
        return len(pending)

    # ── Virtual loss & backup ──────────────────────────────────────────────────

    @staticmethod
    def _apply_vloss(path):
        for node in path:
            node.n += 1
            node.w -= VLOSS_W
            node.pending += 1

    def _backup(self, path, leaf_value, minmax):
        g = leaf_value
        for node in reversed(path):
            node.w += VLOSS_W + g          # revert virtual loss, add return
            node.pending -= 1
            # Other leaves of this batch may still hold virtual loss here. Leave
            # it out: MinMaxStats never forgets, so one fake low would squash
            # the Q range for the rest of the search.
            q = (node.w + VLOSS_W * node.pending) / (node.n - node.pending)
            minmax.update(node.reward + self.gamma * q)
            g = node.reward + self.gamma * g

    # ── Root noise ─────────────────────────────────────────────────────────────

    def _add_dirichlet(self, root):
        legal = [a for a, c in root.children.items() if c.prior > 0]
        if len(legal) < 2:
            return
        noise = self.rng.dirichlet([DIRICHLET_ALPHA] * len(legal))
        for a, nz in zip(legal, noise):
            c = root.children[a]
            c.prior = (1 - DIRICHLET_EPS) * c.prior + DIRICHLET_EPS * nz


def select_action(visits, temperature, rng=None):
    """Pick a move from root visit counts.
    temperature 0 → argmax; 1 → proportional to visits."""
    if temperature <= 0:
        return int(np.argmax(visits))
    rng = rng or np.random.default_rng()
    logits = visits ** (1.0 / temperature)
    p = logits / logits.sum()
    return int(rng.choice(3, p=p))
