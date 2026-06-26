import torch
import torch.nn as nn
import torch.optim as optim


class QTrainer:
    """
    DQN trainer: the bootstrap target uses the target network's own max Q
    (standard DQN). The v2 rewrite upgrades this to true Double DQN, where the
    online network selects the next action and the target network evaluates it.
    Uses Huber (SmoothL1) loss and gradient clipping for stability.
    """

    def __init__(self, model, target_model, lr=0.0001, gamma=0.95):
        self.model        = model
        self.target_model = target_model
        self.gamma        = gamma
        self.optimizer    = optim.Adam(model.parameters(), lr=lr)
        self.criterion    = nn.SmoothL1Loss()

    def train_step(self, states, actions, rewards, next_states, dones):
        """
        states, next_states : (batch, 3, 20, 20) float tensors
        actions : (batch,) long tensor
        rewards : (batch,) float tensor
        dones   : (batch,) bool tensor
        """
        current_q = self.model(states)                        # (batch, 3)

        with torch.no_grad():
            next_q      = self.target_model(next_states)      # (batch, 3)
            max_next_q  = next_q.max(dim=1).values            # (batch,)
            target_val  = rewards + self.gamma * max_next_q * (~dones)

        # Only update the Q-value for the action that was taken
        target_q = current_q.clone()
        for i in range(len(actions)):
            target_q[i, actions[i]] = target_val[i]

        self.optimizer.zero_grad()
        loss = self.criterion(current_q, target_q)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        return loss.item()
