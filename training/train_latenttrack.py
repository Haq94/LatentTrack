import time
import torch
from ..utils.logging_utils import Meter


class LTTrainer:
    def __init__(self, model, optimizer, window_cfg):
        self.model = model
        self.opt = optimizer
        self.cfg = window_cfg


    def train_exact_window(self, stream_iter, steps):
        # Skeleton for Algorithm 1
        t0 = time.time()
        for t, (x_t, y_t, _) in zip(range(1, steps+1), stream_iter):
            # TODO: maintain s_det ring buffer; recompute last W; accumulate weighted ELBO; step
            pass
        return {"train_sec": time.time()-t0}