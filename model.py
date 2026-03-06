import torch
import torch.nn as nn


class FCNet(nn.Module):
    def __init__(self):
        super(FCNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten
        return self.network(x)
