import torch
from torch import nn


class MultimodalFusion(nn.Module):

    def __init__(self, input_size=3, hidden_size=16, dropout=0.2):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, hidden_size),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(hidden_size, 8),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(8, 1)
        )

    def forward(self, x):

        return self.network(x).squeeze(-1)
