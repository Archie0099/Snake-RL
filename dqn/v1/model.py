import torch
import torch.nn as nn
import os


class CNNQNet(nn.Module):
    """
    Input : (batch, 3, 20, 20)
    Output: (batch, 3)  — Q-values for [straight, right, left]

    Conv block keeps spatial dims at 20×20 (padding=1, no pooling).
    Flat size: 64 × 20 × 20 = 25 600.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,  32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 20 * 20, 512), nn.ReLU(),
            nn.Linear(512, 3),
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def save(self, path="model.pth"):
        dir_ = os.path.dirname(path)
        if dir_:
            os.makedirs(dir_, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path="model.pth"):
        self.load_state_dict(torch.load(path, map_location="cpu"))
