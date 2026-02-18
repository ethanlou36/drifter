#!/usr/bin/env python3
"""
Toy 2D PyTorch implementation of arXiv:2602.04770 (drifting model).

This version learns a generator network G(z) that produces samples in one step.

Training objective:
  L = E[ || G(z) - stopgrad(G(z) + V_{p,q}(G(z))) ||^2 ]

where V_{p,q}(x) is the drifting field estimated from a mini-batch of
generated points q and data points p.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

# Keep plotting and threading stable in constrained environments.
_MPL_DIR = Path(__file__).resolve().parent / ".mplconfig"
_MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MPL_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_USE_SHM", "0")

import matplotlib

# Use a non-interactive backend only in clearly headless Linux environments.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor
DATA_COLOR = "#1d4ed8"
GEN_COLOR = "#0f766e"
VECTOR_COLOR = "#111827"


@dataclass
class Config:
    dataset: str
    steps: int
    batch_size: int
    eval_samples: int
    latent_dim: int
    hidden_dim: int
    depth: int
    lr: float
    weight_decay: float
    temp: float
    max_drift: float
    grad_clip: float
    seed: int
    log_every: int
    snapshots: int
    field_res: int
    show_evolution: bool
    device: str
    outdir: Path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_swiss_roll(n: int, device: torch.device) -> Tensor:
    t = 1.5 * math.pi * (1.0 + 2.0 * torch.rand(n, device=device))
    x = t * torch.cos(t)
    y = t * torch.sin(t)
    pts = torch.stack([x, y], dim=1) / 7.5
    pts = pts + 0.04 * torch.randn_like(pts)
    return pts


def sample_checkerboard(n: int, device: torch.device) -> Tensor:
    # True alternating checkerboard cells in [-1, 1] x [-1, 1].
    cells = 6
    half = cells // 2
    cell_size = 2.0 / float(cells)

    col = torch.randint(0, cells, (n,), device=device)
    parity = col % 2
    row_base = torch.randint(0, half, (n,), device=device)
    row = 2 * row_base + parity

    jitter = torch.rand(n, 2, device=device)
    x = -1.0 + (col.to(torch.float32) + jitter[:, 0]) * cell_size
    y = -1.0 + (row.to(torch.float32) + jitter[:, 1]) * cell_size
    pts = torch.stack([x, y], dim=1)
    pts = pts + 0.015 * torch.randn_like(pts)
    return pts


def sample_pinwheel(n: int, device: torch.device) -> Tensor:
    arms = 7
    arm = torch.randint(0, arms, (n,), device=device).to(torch.float32)
    base_theta = 2.0 * math.pi * arm / float(arms)
    radius = 0.12 + 0.90 * torch.sqrt(torch.rand(n, device=device))
    theta = base_theta + 2.2 * radius + 0.10 * torch.randn(n, device=device)
    x = radius * torch.cos(theta)
    y = radius * torch.sin(theta)
    pts = torch.stack([x, y], dim=1)
    pts = pts + 0.02 * torch.randn_like(pts)
    return pts


def sample_starburst(n: int, device: torch.device) -> Tensor:
    spokes = 12
    spoke_id = torch.randint(0, spokes, (n,), device=device).to(torch.float32)
    spoke_theta = 2.0 * math.pi * spoke_id / float(spokes)
    radius = torch.sqrt(torch.rand(n, device=device))
    theta = spoke_theta + 0.05 * torch.randn(n, device=device)
    x = radius * torch.cos(theta)
    y = radius * torch.sin(theta)
    pts = torch.stack([x, y], dim=1)
    pts = pts + 0.02 * torch.randn_like(pts)
    return pts


def sample_saturn_rings(n: int, device: torch.device) -> Tensor:
    comp = torch.randint(0, 4, (n,), device=device)
    radii = torch.tensor([0.35, 0.62, 0.92, 0.12], device=device, dtype=torch.float32)
    radius = radii[comp]
    theta = 2.0 * math.pi * torch.rand(n, device=device)

    x = radius * torch.cos(theta)
    y = 0.68 * radius * torch.sin(theta)

    moon_dx = torch.where(comp == 3, torch.full_like(radius, 1.20), torch.zeros_like(radius))
    moon_dy = torch.where(comp == 3, torch.full_like(radius, 0.15), torch.zeros_like(radius))
    x = x + moon_dx
    y = y + moon_dy

    noise_scale = torch.where(comp == 3, torch.full_like(radius, 0.012), torch.full_like(radius, 0.02))
    pts = torch.stack([x, y], dim=1)
    pts = pts + noise_scale.unsqueeze(1) * torch.randn_like(pts)
    return pts


def sample_lissajous(n: int, device: torch.device) -> Tensor:
    t = 2.0 * math.pi * torch.rand(n, device=device)
    x = torch.sin(3.0 * t + 0.4 * torch.sin(5.0 * t))
    y = torch.sin(4.0 * t)
    pts = 0.85 * torch.stack([x, y], dim=1)
    pts = pts + 0.025 * torch.randn_like(pts)
    return pts


def sample_twin_spirals(n: int, device: torch.device) -> Tensor:
    branch = torch.randint(0, 2, (n,), device=device).to(torch.float32)
    u = torch.sqrt(torch.rand(n, device=device))
    radius = 0.10 + 0.90 * u
    theta = 4.2 * math.pi * u + branch * math.pi
    x = radius * torch.cos(theta)
    y = radius * torch.sin(theta)
    pts = torch.stack([x, y], dim=1)
    pts = pts + 0.02 * torch.randn_like(pts)
    return pts


SAMPLERS: dict[str, Callable[[int, torch.device], Tensor]] = {
    "swiss_roll": sample_swiss_roll,
    "checkerboard": sample_checkerboard,
    "pinwheel": sample_pinwheel,
    "starburst": sample_starburst,
    "saturn_rings": sample_saturn_rings,
    "lissajous": sample_lissajous,
    "twin_spirals": sample_twin_spirals,
}


class MLPGenerator(nn.Module):
    def __init__(self, latent_dim: int, hidden_dim: int, depth: int) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")

        layers: list[nn.Module] = [nn.Linear(latent_dim, hidden_dim), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.SiLU()])
        layers.append(nn.Linear(hidden_dim, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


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


def axis_limits(points: np.ndarray, pad_frac: float = 0.12) -> tuple[float, float, float, float]:
    x_min, x_max = float(points[:, 0].min()), float(points[:, 0].max())
    y_min, y_max = float(points[:, 1].min()), float(points[:, 1].max())
    dx = max(1e-6, x_max - x_min)
    dy = max(1e-6, y_max - y_min)
    return (
        x_min - pad_frac * dx,
        x_max + pad_frac * dx,
        y_min - pad_frac * dy,
        y_max + pad_frac * dy,
    )


def plot_final(cfg: Config, model: nn.Module, device: torch.device) -> None:
    sampler = SAMPLERS[cfg.dataset]
    with torch.no_grad():
        gen = sample_generated(model, cfg.eval_samples, cfg.latent_dim, device).cpu().numpy()
        pos = sampler(cfg.eval_samples, device).cpu().numpy()

    cloud = np.concatenate([gen, pos], axis=0)
    x0, x1, y0, y1 = axis_limits(cloud)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pos[:, 0], pos[:, 1], s=7, alpha=0.30, color=DATA_COLOR, label="data p")
    ax.scatter(gen[:, 0], gen[:, 1], s=6, alpha=0.85, color=GEN_COLOR, label="generated q")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Drifting Generator (one-step) on 2D {cfg.dataset}")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(cfg.outdir / f"final_{cfg.dataset}.png", dpi=160)
    plt.close(fig)


def plot_evolution(
    cfg: Config,
    snapshots: list[tuple[int, Tensor]],
    device: torch.device,
    show: bool = False,
) -> None:
    sampler = SAMPLERS[cfg.dataset]
    cols = min(4, len(snapshots))
    rows = int(math.ceil(len(snapshots) / cols))

    ref_pos = sampler(cfg.eval_samples, device).cpu().numpy()
    all_gen = np.concatenate([snap.numpy() for _, snap in snapshots], axis=0)
    all_points = np.concatenate([all_gen, ref_pos], axis=0)
    x0, x1, y0, y1 = axis_limits(all_points)

    fig, axes = plt.subplots(rows, cols, figsize=(4.1 * cols, 4.0 * rows), squeeze=False)
    for i, (step, gen) in enumerate(snapshots):
        ax = axes[i // cols][i % cols]
        g = gen.numpy()
        ax.scatter(
            ref_pos[:, 0],
            ref_pos[:, 1],
            s=9,
            alpha=0.30,
            color=DATA_COLOR,
            edgecolors="white",
            linewidths=0.2,
            label="data p",
            zorder=1,
        )
        ax.scatter(g[:, 0], g[:, 1], s=4, alpha=0.80, color=GEN_COLOR, label="generated q", zorder=3)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"step {step}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="upper right", frameon=False, fontsize=8)

    for j in range(len(snapshots), rows * cols):
        axes[j // cols][j % cols].axis("off")

    fig.suptitle(f"Distribution Evolution: {cfg.dataset}", y=0.995)
    fig.tight_layout()
    fig.savefig(cfg.outdir / f"evolution_{cfg.dataset}.png", dpi=160)
    if show:
        backend = matplotlib.get_backend().lower()
        if "agg" in backend:
            print("Skipping interactive display: matplotlib backend is non-interactive (Agg).")
        else:
            plt.show()
    plt.close(fig)


def plot_field(cfg: Config, model: nn.Module, device: torch.device) -> None:
    sampler = SAMPLERS[cfg.dataset]

    with torch.no_grad():
        neg = sample_generated(model, min(cfg.eval_samples, 1500), cfg.latent_dim, device)
        pos = sampler(min(cfg.eval_samples, 1500), device)
        cloud = torch.cat([neg, pos], dim=0).cpu().numpy()

    x0, x1, y0, y1 = axis_limits(cloud)

    xs = torch.linspace(x0, x1, cfg.field_res, device=device)
    ys = torch.linspace(y0, y1, cfg.field_res, device=device)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    query = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

    with torch.no_grad():
        vec = compute_drift_on_query(query, neg, pos, temp=cfg.temp).cpu().numpy()

    q = query.cpu().numpy()
    neg_np = neg.cpu().numpy()
    pos_np = pos.cpu().numpy()

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(
        pos_np[:, 0],
        pos_np[:, 1],
        s=10,
        alpha=0.30,
        color=DATA_COLOR,
        edgecolors="white",
        linewidths=0.2,
        label="data p",
        zorder=1,
    )
    ax.quiver(
        q[:, 0],
        q[:, 1],
        vec[:, 0],
        vec[:, 1],
        angles="xy",
        scale_units="xy",
        scale=2.2,
        width=0.0023,
        alpha=0.58,
        color=VECTOR_COLOR,
        zorder=2,
    )
    ax.scatter(neg_np[:, 0], neg_np[:, 1], s=5, alpha=0.55, color=GEN_COLOR, label="generated q", zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Estimated Drifting Field V_{p,q}(x)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(cfg.outdir / f"vector_field_{cfg.dataset}.png", dpi=160)
    plt.close(fig)


def save_model(cfg: Config, model: nn.Module) -> None:
    payload = {"state_dict": model.state_dict(), "config": vars(cfg)}
    torch.save(payload, cfg.outdir / f"model_{cfg.dataset}.pt")


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Toy drifting generator on 2D points (PyTorch).")
    p.add_argument("--dataset", choices=sorted(SAMPLERS.keys()), default="swiss_roll")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--eval-samples", type=int, default=2500)
    p.add_argument("--latent-dim", type=int, default=2)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temp", type=float, default=0.05, help="Kernel temperature tau.")
    p.add_argument("--max-drift", type=float, default=0.15, help="Drift clipping per sample.")
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--snapshots", type=int, default=8)
    p.add_argument("--field-res", type=int, default=24)
    p.add_argument(
        "--show-evolution",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Display the evolution image at the end of training.",
    )
    p.add_argument("--device", type=str, default="auto", help="auto|cpu|cuda|mps")
    p.add_argument("--outdir", type=Path, default=Path("outputs"))
    a = p.parse_args()

    return Config(
        dataset=a.dataset,
        steps=a.steps,
        batch_size=a.batch_size,
        eval_samples=a.eval_samples,
        latent_dim=a.latent_dim,
        hidden_dim=a.hidden_dim,
        depth=a.depth,
        lr=a.lr,
        weight_decay=a.weight_decay,
        temp=a.temp,
        max_drift=a.max_drift,
        grad_clip=a.grad_clip,
        seed=a.seed,
        log_every=a.log_every,
        snapshots=a.snapshots,
        field_res=a.field_res,
        show_evolution=a.show_evolution,
        device=a.device,
        outdir=a.outdir,
    )


def main() -> None:
    cfg = parse_args()
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.device)
    print(f"device={device} dataset={cfg.dataset} outdir={cfg.outdir}")

    model, snapshots, device = train(cfg)
    plot_final(cfg, model, device)
    plot_evolution(cfg, snapshots, device, show=cfg.show_evolution)
    plot_field(cfg, model, device)
    save_model(cfg, model)

    print("Saved:")
    print(f"  {cfg.outdir / f'final_{cfg.dataset}.png'}")
    print(f"  {cfg.outdir / f'evolution_{cfg.dataset}.png'}")
    print(f"  {cfg.outdir / f'vector_field_{cfg.dataset}.png'}")
    print(f"  {cfg.outdir / f'model_{cfg.dataset}.pt'}")


if __name__ == "__main__":
    main()
