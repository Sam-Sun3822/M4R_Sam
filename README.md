# M4R Experiment Code

This repository contains standalone Python scripts for the M4R experiments on
shared structure recovery. The code is organized as research scripts rather
than a Python package: each experiment is run directly from the repository root
and writes tables and PNG figures to its own output directory.

## Files

- `Gaussian_exp.py` runs the Gaussian shared-means experiments. It merges the
  original `exp1.py`-`exp4.py` workflow into one standalone script and does not
  import other project Python files.
- `Conv_exp_init.py` runs the base convolution sharing experiment with
  `theta = A psi`.
- `Conv_exp_entropy_dynamics.py` tracks entropy and sharpness dynamics of the
  soft assignment matrix `A` during training.
- `Conv_exp_changing_latent_dimension.py` sweeps latent dimension `r` and
  compares recovery metrics, entropy, sharpness, singular values, and partition
  distance.
- `Conv_exp_local_symmetry_perturbations.py` runs the local symmetry
  perturbation experiment.
- `partition_distance_utils.py` contains the partition-distance helper shared
  by the convolution experiments. The Gaussian script keeps its own local copy
  of this helper so it remains standalone.

## Environment

Python 3.10 or newer is recommended. Install the minimal dependencies with:

```bash
pip install -r requirements.txt
```

or install them directly:

```bash
pip install numpy scipy matplotlib torch
```

The scripts use CPU by default when CUDA is not available.

## Running The Experiments

Run commands from the repository root.

### Gaussian Shared Means

Default output directory: `Gaussian_exp_result/`

```bash
python Gaussian_exp.py
```

Fast preview:

```bash
python Gaussian_exp.py --quick --jobs 4
```

Common parameters:

- `--out-dir`: output directory.
- `--trials`: number of trials for newly generated result files.
- `--experiments exp1 exp2 exp3 exp4`: subset of experiments to run.
- `--force`: regenerate cached result files.
- `--plot-only`: only plot from cached `.npy` files.
- `--single-loop-iters`: iterations for the single-loop method.
- `--single-loop-inits`: random initializations for the single-loop method.
- `--jobs`: number of parallel result files to generate.
- `--torch-threads`: CPU torch threads per worker.
- `--quick`: smaller preset for a fast preview.

Main outputs include cached raw `.npy` result files, `summary.csv`, one PNG
figure per selected experiment, and `Gaussian_exp_all.png`.

### Base Convolution Sharing Experiment

Default output directory: `Conv_exp_results/init/`

```bash
python Conv_exp_init.py
```

Common parameters:

- `--out-dir`
- `--H`, `--W`
- `--r`
- `--kernel`, `--kernel-size`
- `--n-train`, `--n-val`
- `--noise-std`
- `--batch-size`
- `--outer-iters`, `--inner-steps`, `--final-psi-epochs`
- `--lr-inner`, `--lr-outer`, `--lr-final`
- `--lam-H`, `--lam-nuc`
- `--seed`

Main outputs are `config.json`, `metrics.json`, `training_history.csv`, and PNG
figures under `Conv_exp_results/init/figures/`.

### Entropy Dynamics

Default output directory: `Conv_exp_results/entropy_dynamics/`

```bash
python Conv_exp_entropy_dynamics.py
```

This script records how the row entropy and sharpness of the learned assignment
matrix evolve during training. It writes `config.json`, `metrics.json`,
`entropy_dynamics_summary.csv`, `final_row_entropy_sharpness.csv`,
`row_dynamics.npz`, and PNG figures under the `figures/` subdirectory.

### Changing Latent Dimension

Default output directory: `Conv_exp_results/changing_latent_dimension/`

```bash
python Conv_exp_changing_latent_dimension.py
```

The default sweep uses:

```text
r-list = 4 5 8 32 64 144
lam_nuc_by_r = 4:1e-3,5:1e-3,8:2e-3,32:5e-3,64:8e-3,144:1e-2
```

You can override the nuclear penalties with:

```bash
python Conv_exp_changing_latent_dimension.py --lam-nuc-by-r 4:1e-3,5:1e-3,8:2e-3,32:5e-3,64:8e-3,144:1e-2
```

Main parameters include `--r-list`, `--lam-nuc-by-r`, data size and optimizer
settings, `--load-if-exists`, and `--no-save-runs`. Main outputs are
`summary.csv`, `partition_distance.csv`, `singular_values.csv`, optional cached
per-`r` `.npz` run files, and PNG figures under `figures/`.

### Local Symmetry Perturbations

Default output directory: `Conv_exp_results/local_symmetry_perturbations/`

```bash
python Conv_exp_local_symmetry_perturbations.py
```

Common parameters:

- `--alpha-list`
- `--r`
- `--lam-H`, `--lam-nuc`
- `--outer-iters`, `--inner-steps`, `--final-psi-epochs`
- `--seed`

Main outputs are `local_perturbation_summary.csv`,
`local_perturbation_arrays.npz`, and PNG figures under `figures/`. This script
only runs the local perturbation experiment.

## Smoke Tests

These commands use very small iteration counts and are intended only to check
that the scripts run and write outputs:

```bash
python Gaussian_exp.py --quick --jobs 2
python Conv_exp_init.py --outer-iters 5 --final-psi-epochs 1
python Conv_exp_changing_latent_dimension.py --r-list 4 5 --outer-iters 5 --final-psi-epochs 1
python Conv_exp_local_symmetry_perturbations.py --alpha-list 0 0.25 --outer-iters 5 --final-psi-epochs 1
```

The full defaults are much slower than these smoke tests.

## Output Notes

The default result directories are:

- `Gaussian_exp_result/`
- `Conv_exp_results/init/`
- `Conv_exp_results/entropy_dynamics/`
- `Conv_exp_results/changing_latent_dimension/`
- `Conv_exp_results/local_symmetry_perturbations/`

Figures are saved as PNG files. The scripts do not write experiment README files
inside result directories.
