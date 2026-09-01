"""
Security feature-space classifier, C(h) (Sec. 3.1):

    C(h) = sigma( W2 (W1 h + b1) + b2 )

trained on hidden-state representations to distinguish benign vs. malicious
instructions. Used throughout the paper as the probe for "security feature
drift" (Sec. 3.2) and as the feedback signal for the Mods_Rob search
(Algorithm 1, Sec. 3.3).
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim


class SecurityClassifier(nn.Module):
    def __init__(self, hidden_dim: int, mlp_dim: int = None, use_nonlinearity: bool = True):
        super().__init__()
        mlp_dim = mlp_dim or hidden_dim
        self.W1 = nn.Linear(hidden_dim, mlp_dim)
        self.W2 = nn.Linear(mlp_dim, 1)
        self.use_nonlinearity = use_nonlinearity
        self.act = nn.ReLU()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = self.W1(h)
        if self.use_nonlinearity:
            z = self.act(z)
        z = self.W2(z)
        return torch.sigmoid(z).squeeze(-1)


def train_classifier(X: torch.Tensor, y: torch.Tensor, hidden_dim: int = None,
                      epochs: int = 200, lr: float = 1e-3,
                      use_nonlinearity: bool = True, seed: int = 0) -> SecurityClassifier:
    """Train C(h) on (X, y) with y in {0=benign, 1=malicious}.

    Saves and restores the global torch RNG state around the seeded
    initialization so that calling this mid-pipeline (e.g. once for
    C_base, again later for C_tuned) does not perturb unrelated downstream
    randomness such as LoRA adapter initialization or data shuffling.
    """
    rng_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        d = X.shape[1]
        clf = SecurityClassifier(d, hidden_dim, use_nonlinearity=use_nonlinearity)
    finally:
        torch.random.set_rng_state(rng_state)

    opt = optim.Adam(clf.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    X = X.float()
    y = y.float()
    clf.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = clf(X)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
    clf.eval()
    return clf


@torch.no_grad()
def evaluate_classifier(clf: SecurityClassifier, X: torch.Tensor, y: torch.Tensor) -> float:
    """Return classification accuracy in [0, 1]."""
    clf.eval()
    pred = (clf(X.float()) >= 0.5).float()
    return (pred == y.float()).float().mean().item()


def make_labels(n_benign: int, n_malicious: int) -> torch.Tensor:
    return torch.cat([torch.zeros(n_benign), torch.ones(n_malicious)])
