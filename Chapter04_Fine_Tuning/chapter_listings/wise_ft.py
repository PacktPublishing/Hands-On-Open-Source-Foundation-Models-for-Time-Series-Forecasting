"""Chapter 4, extra example (not printed in the chapter): WiSE-FT, mixing the pretrained and fine-tuned
weights after training.

Run from the chapter folder in the env-ft-core environment:
    .venv-ft-core/bin/python chapter_listings/wise_ft.py
"""
import torch


def wise_ft(theta0: dict, theta1: dict, alpha: float) -> dict:
    """theta(alpha) = (1 - alpha) theta0 + alpha theta1; integer buffers are taken from theta1."""
    return {k: (1 - alpha) * theta0[k] + alpha * theta1[k] if theta1[k].is_floating_point() else theta1[k]
            for k in theta1}


torch.manual_seed(0)
pretrained = torch.nn.Linear(4, 1)
fine_tuned = torch.nn.Linear(4, 1)                       # stands in for the same network after fine-tuning
theta0, theta1 = pretrained.state_dict(), fine_tuned.state_dict()
mixed = torch.nn.Linear(4, 1)
for alpha in (0.0, 0.5, 1.0):                            # Notebook 10 chooses alpha on the validation windows
    mixed.load_state_dict(wise_ft(theta0, theta1, alpha))
    print(alpha, mixed.bias.item())
