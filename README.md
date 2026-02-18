# Toy Drifting Generator (2D, PyTorch)

This repo implements a toy version of `Generative Modeling via Drifting` (arXiv:2602.04770) where a generator network learns **single-step generation**:

- sample latent `z ~ N(0, I)`
- generate `x = G(z)` in one forward pass

File: `toy_drifting_2d.py`

## Run

```bash
python3 toy_drifting_2d.py --dataset swiss_roll --steps 2000 --outdir outputs
```

or

```bash
python3 toy_drifting_2d.py --dataset checkerboard --steps 2000 --outdir outputs
```

For a cleaner checkerboard fit, use:

```bash
python3 toy_drifting_2d.py --dataset checkerboard --steps 4000 --temp 0.07 --outdir outputs
```

## Wacky Datasets

Try any of these with `--dataset`:

- `pinwheel`
- `starburst`
- `saturn_rings`
- `lissajous`
- `twin_spirals`

Example:

```bash
python3 toy_drifting_2d.py --dataset saturn_rings --steps 3000 --temp 0.07 --outdir outputs
```

By default, the script also opens the saved evolution plot when training finishes.
Disable that with:

```bash
python3 toy_drifting_2d.py --dataset swiss_roll --no-show-evolution
```

## Model Components

1. Data distribution `p`:
   - `sample_swiss_roll(...)`
   - `sample_checkerboard(...)`
2. Generator (model distribution `q`):
   - `MLPGenerator`
   - forward pass `G(z)` gives one-step samples
3. Drift estimator `V_{p,q}(x)`:
   - `compute_drift(...)`
   - kernel-based attraction/repulsion field from mini-batches
4. Drifting loss:
   - `drifting_loss(...)`
   - detached target: `||G(z) - stopgrad(G(z)+V)||^2`
5. Backprop + optimizer:
   - `train(...)`
   - updates generator parameters with AdamW
6. Diagnostics:
   - `plot_final(...)`
   - `plot_evolution(...)`
   - `plot_field(...)`

## Outputs

- `final_<dataset>.png`
- `evolution_<dataset>.png`
- `vector_field_<dataset>.png`
- `model_<dataset>.pt`
