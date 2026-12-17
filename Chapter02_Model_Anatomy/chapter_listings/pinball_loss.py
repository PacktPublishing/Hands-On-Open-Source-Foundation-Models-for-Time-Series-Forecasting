"""Chapter 2, section "Quantile heads: percentiles from the pinball loss": the pinball (quantile) loss with a worked example of three quantiles.

Run from the chapter folder in env-core (or any environment with torch):
    python chapter_listings/pinball_loss.py
"""
import torch

def pinball_loss(y, q_pred, taus):
    """Mean quantile (pinball) loss. y: (B, H); q_pred: (B, H, K); taus: (K,)"""
    u = y.unsqueeze(-1) - q_pred                  # > 0 when forecast too low
    return torch.maximum(taus * u, (taus - 1) * u).mean()

taus = torch.tensor([0.1, 0.5, 0.9])
y = torch.tensor([[10.0, 12.0]])
q = torch.tensor([[[9.0, 10.0, 11.0], [10.0, 11.0, 12.0]]])
print(pinball_loss(y, q, taus))                   # tensor(0.1500)
