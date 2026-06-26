import torch
import torch.nn.functional as F
import torch.optim as optim


class QTrainer:
    """
    TRUE Double DQN with PER support and invalid-action masking.

    Double DQN  : the ONLINE net selects the next action (argmax), the
                  TARGET net evaluates it. Decoupling selection from
                  evaluation removes the max-operator overestimation bias.
                  (The old version maxed over the target net's own
                  Q-values — that is vanilla DQN, not Double DQN.)

    Action mask : the flood-fill safety filter never executes immediately
                  fatal actions during training, so their Q-values are
                  never grounded by a real −10. Left unmasked, those
                  garbage values can win the argmax and pollute targets.
                  We mask them to −inf before selecting.

    PER weights : importance-sampling weights correct the bias from
                  non-uniform replay sampling. TD errors are returned so
                  the agent can update replay priorities.
    """

    def __init__(self, model, target_model, lr=1e-4, gamma=0.95):
        self.model        = model
        self.target_model = target_model
        self.gamma        = gamma
        self.optimizer    = optim.Adam(model.parameters(), lr=lr)

    def train_step(self, states, actions, rewards, next_states, dones,
                   next_invalid, weights=None):
        """
        states, next_states : (B, 7, 20, 20) float
        actions             : (B,)   long
        rewards             : (B,)   float
        dones               : (B,)   bool
        next_invalid        : (B, 3) bool — immediately fatal actions in s'
        weights             : (B,)   PER IS weights, or None

        Returns (loss: float, td_errors: np.ndarray (B,))
        """
        # Q(s, a_taken) — only the taken action enters the loss
        q_all   = self.model(states)                                   # (B, 3)
        q_taken = q_all.gather(1, actions.view(-1, 1)).squeeze(1)      # (B,)

        with torch.no_grad():
            # ── Double DQN action selection (online net) with masking ──
            next_q_online = self.model(next_states)                    # (B, 3)
            masked = next_q_online.masked_fill(next_invalid, float("-inf"))
            # If ALL actions are fatal (snake fully trapped) fall back to
            # unmasked — those states are doomed and terminal next step.
            all_inv = next_invalid.all(dim=1, keepdim=True)
            sel     = torch.where(all_inv, next_q_online, masked)
            next_actions = sel.argmax(dim=1)                           # (B,)

            # ── Evaluation (target net) ──
            next_q_target = self.target_model(next_states) \
                                .gather(1, next_actions.view(-1, 1)).squeeze(1)
            target    = rewards + self.gamma * next_q_target * (~dones)
            td_errors = (target - q_taken).abs()

        # Per-sample Huber loss on the taken action only
        losses = F.smooth_l1_loss(q_taken, target, reduction="none")   # (B,)
        loss   = (weights * losses).mean() if weights is not None else losses.mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.optimizer.step()

        return loss.item(), td_errors.cpu().numpy()
