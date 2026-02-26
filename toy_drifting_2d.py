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

import os
from pathlib import Path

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

from drifting2d.config import parse_args
from drifting2d.plotting import plot_evolution, plot_field, plot_final
from drifting2d.runtime import resolve_device
from drifting2d.train import save_model, train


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
