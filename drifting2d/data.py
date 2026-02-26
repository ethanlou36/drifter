from __future__ import annotations

import math
from typing import Callable

import torch

Tensor = torch.Tensor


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

