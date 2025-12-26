import torch
import torch.nn as nn

class GRUSummarizer(nn.Module):
    """
    Causal summarizer s_t = GRU(e_t, s_{t-1}).
    - Pass (s_prev, e_t) to get s_t.
    - If s_prev is None, it initializes zeros (1, B, H).
    """
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(input_size=in_dim, hidden_size=hidden_dim, batch_first=True)

    def init_state(self, batch_size, device=None, dtype=torch.float64):
        return torch.zeros(1, batch_size, self.hidden_dim, device=device, dtype=dtype)

    def forward(self, h_prev, e_t):
        """
        h_prev: (1, B, H) or None
        e_t:    (B, 1, E)  encoded evidence for time t
        returns h_t: (1, B, H)
        """
        if h_prev is None:
            h_prev = self.init_state(e_t.shape[0], device=e_t.device, dtype=e_t.dtype)
        _, h_t = self.gru(e_t, h_prev)
        return h_t

class Enc(nn.Module):
    """One-step encoder e_t = Enc(x_t, y_t) in (B, 1, E)."""
    def __init__(self, x_dim, y_dim, enc_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + y_dim, enc_dim),
            nn.ReLU(),
            nn.Linear(enc_dim, enc_dim)
        )

    def forward(self, x, y):
        return self.net(torch.cat([x, y], dim=-1)).unsqueeze(1)
