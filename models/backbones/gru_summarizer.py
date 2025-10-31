import torch
import torch.nn as nn

class GRUSummarizer(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, batch_first=True)
    def forward(self, s_prev, e_t):
        # s_prev: (1, B, H), e_t: (B, 1, E)
        out, s_t = self.gru(e_t, s_prev)
        return s_t

class Enc(nn.Module):
    def __init__(self, x_dim, y_dim, enc_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(x_dim + y_dim, enc_dim), nn.ReLU(), nn.Linear(enc_dim, enc_dim))
    def forward(self, x, y):
        return self.net(torch.cat([x, y], dim=-1)).unsqueeze(1)