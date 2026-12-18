"""Direct recurrent forecast driven only by five probe frames and future controls."""
import torch
from torch import nn


class ActionGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(18, 96), nn.SiLU(), nn.Linear(96, 96), nn.Tanh())
        self.rnn = nn.GRU(34, 96, batch_first=True)
        self.head = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, obs, actions):
        span = obs[:, 0, 1]-obs[:, 0, 0]
        shifts = (obs[:, 1:]-obs[:, :1]).flatten(1)
        h = self.encoder(torch.cat((span*5., shifts*20.), 1))
        u = torch.cat((actions/4., h[:, None, :32].expand(-1, actions.size(1), -1)), -1)
        states, _ = self.rnn(u, h.unsqueeze(0).contiguous())
        return obs[:, :1]+.30*self.head(states).reshape(len(h), -1, 2, 2)
