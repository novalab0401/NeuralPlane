import torch


def wrap_err(x):
    """Wrap an angle difference to [-pi, pi)."""
    return (x + torch.pi) % (2 * torch.pi) - torch.pi
