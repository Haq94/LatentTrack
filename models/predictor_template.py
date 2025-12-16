# models\predictor_template.py

import torch.nn as nn

def predictor_template(x_dim: int, y_dim: int, hidden_dim: int = 64):
    return nn.Sequential(
        nn.Linear(x_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, 2 * y_dim),
    )