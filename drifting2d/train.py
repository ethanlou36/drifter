from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .config import Config
from .data import SAMPLERS
from .drift import drifting_loss
from .model import MLPGenerator
from .runtime import resolve_device, set_seed

Tensor = torch.Tensor


@torch.no_grad()
def sample_generated(model: nn.Module, n: int, latent_dim: int, device: torch.device) -> Tensor:
    z = torch.randn(n, latent_dim, device=device)
    return model(z)


def train(cfg: Config) -> tuple[nn.Module, list[tuple[int, Tensor]], torch.device]:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    sampler = SAMPLERS[cfg.dataset]

    model = MLPGenerator(cfg.latent_dim, cfg.hidden_dim, cfg.depth).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.99),
        weight_decay=cfg.weight_decay,
    )

    snapshot_steps = set(np.linspace(0, cfg.steps - 1, cfg.snapshots, dtype=int).tolist())
    snapshots: list[tuple[int, Tensor]] = []

    for step in range(cfg.steps):
        z = torch.randn(cfg.batch_size, cfg.latent_dim, device=device)
        gen = model(z)
        pos = sampler(cfg.batch_size, device)
        loss, drift = drifting_loss(gen, pos, temp=cfg.temp, max_drift=cfg.max_drift)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if grads:
                total_norm = torch.linalg.vector_norm(
                    torch.stack([g.detach().norm(2) for g in grads]),
                    2,
                )
                clip_coef = torch.clamp(cfg.grad_clip / (total_norm + 1e-6), max=1.0)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad = p.grad * clip_coef
        opt.step()

        if step in snapshot_steps or step == cfg.steps - 1:
            snap = sample_generated(model, cfg.eval_samples, cfg.latent_dim, device).cpu()
            snapshots.append((step + 1, snap))

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            drift_norm = drift.norm(dim=1).mean().item()
            print(
                f"step {step + 1:5d}/{cfg.steps} | "
                f"loss={loss.item():.6e} | mean|V|={drift_norm:.6e}"
            )

    return model, snapshots, device


def save_model(cfg: Config, model: nn.Module) -> None:
    payload = {"state_dict": model.state_dict(), "config": vars(cfg)}
    torch.save(payload, cfg.outdir / f"model_{cfg.dataset}.pt")

