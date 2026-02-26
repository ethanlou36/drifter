from __future__ import annotations

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


def compute_drift(gen: Tensor, pos: Tensor, temp: float = 0.05) -> Tensor:
    """
    Mini-batch estimate of V_{p,q}(x), evaluated at generated points.
    """
    targets = torch.cat([gen, pos], dim=0)
    n = gen.shape[0]

    dist = torch.cdist(gen, targets)
    q_dist = dist[:, :n]
    eye = torch.eye(n, device=dist.device, dtype=dist.dtype)
    q_dist_masked = q_dist * (1.0 - eye) + 1e6 * eye
    dist = torch.cat([q_dist_masked, dist[:, n:]], dim=1)

    scaled = (-dist / max(temp, 1e-8)).clamp(min=-60.0, max=0.0)
    kernel = torch.exp(scaled) + 1e-12

    normalizer = kernel.sum(dim=1, keepdim=True) * kernel.sum(dim=0, keepdim=True)
    normalizer = normalizer.clamp_min(1e-12).sqrt()
    k = kernel / normalizer
    k = torch.nan_to_num(k, nan=0.0, posinf=0.0, neginf=0.0)

    pos_coeff = k[:, n:] * k[:, :n].sum(dim=1, keepdim=True)
    pos_v = pos_coeff @ targets[n:]
    neg_coeff = k[:, :n] * k[:, n:].sum(dim=1, keepdim=True)
    neg_v = neg_coeff @ targets[:n]
    return pos_v - neg_v


def compute_drift_on_query(query: Tensor, neg: Tensor, pos: Tensor, temp: float = 0.05) -> Tensor:
    """
    Evaluate V_{p,q}(x) on arbitrary query points for visualization.
    """
    targets = torch.cat([neg, pos], dim=0)
    n = neg.shape[0]

    dist = torch.cdist(query, targets)
    scaled = (-dist / max(temp, 1e-8)).clamp(min=-60.0, max=0.0)
    kernel = torch.exp(scaled) + 1e-12

    normalizer = kernel.sum(dim=1, keepdim=True) * kernel.sum(dim=0, keepdim=True)
    normalizer = normalizer.clamp_min(1e-12).sqrt()
    k = kernel / normalizer
    k = torch.nan_to_num(k, nan=0.0, posinf=0.0, neginf=0.0)

    pos_coeff = k[:, n:] * k[:, :n].sum(dim=1, keepdim=True)
    pos_v = pos_coeff @ targets[n:]
    neg_coeff = k[:, :n] * k[:, n:].sum(dim=1, keepdim=True)
    neg_v = neg_coeff @ targets[:n]
    return pos_v - neg_v


def drifting_loss(gen: Tensor, pos: Tensor, temp: float, max_drift: float) -> tuple[Tensor, Tensor]:
    """
    Detached-target loss from the paper:
      L = || gen - stopgrad(gen + V) ||^2
    """
    with torch.no_grad():
        drift = compute_drift(gen, pos, temp=temp)
        if max_drift > 0:
            norms = drift.norm(dim=1, keepdim=True).clamp_min(1e-12)
            scale = torch.clamp(norms / max_drift, min=1.0)
            drift = drift / scale
    target = (gen + drift).detach()
    loss = F.mse_loss(gen, target)
    return loss, drift

