from __future__ import annotations

import math
import os
import sys

import matplotlib
import numpy as np
import torch
import torch.nn as nn

from .config import Config
from .data import SAMPLERS
from .drift import compute_drift_on_query
from .train import sample_generated

# Use a non-interactive backend only in clearly headless Linux environments.
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

Tensor = torch.Tensor
DATA_COLOR = "#1d4ed8"
GEN_COLOR = "#0f766e"
VECTOR_COLOR = "#111827"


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

