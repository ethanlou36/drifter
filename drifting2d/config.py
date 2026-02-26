from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from .data import SAMPLERS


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

