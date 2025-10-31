import torch
from torch.utils.data import Dataset


class JenaHourly(Dataset):
    """Minimal Jena loader. Expects preprocessed tensors.
    Produces (context_window, target) with known covariates.
    """
    def __init__(self, X_ctx, y_next, ids=None):
        self.X_ctx, self.y_next, self.ids = X_ctx, y_next, ids
    def __len__(self): return len(self.y_next)
    def __getitem__(self, i):
        return self.X_ctx[i], self.y_next[i], (self.ids[i] if self.ids is not None else i)