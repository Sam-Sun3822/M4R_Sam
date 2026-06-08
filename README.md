# M4R Experiment Code

This folder contains the standalone experiment scripts used for the M4R project.

## Files

- `Gaussian_exp.py`: Gaussian shared-means experiment. It combines the original `exp1.py` to `exp4.py` style experiments in one script. Outputs go to `Gaussian_exp_result/`.
- `Conv_exp_init.py`: base convolution sharing experiment for the model `theta = A psi`. Outputs go to `Conv_exp_results/init/`.
- `Conv_exp_entropy_dynamics.py`: tracks entropy and sharpness of the learned assignment matrix `A`. Outputs go to `Conv_exp_results/entropy_dynamics/`.
- `Conv_exp_changing_latent_dimension.py`: runs the latent dimension `r` sweep. Outputs go to `Conv_exp_results/changing_latent_dimension/`.
- `Conv_exp_local_symmetry_perturbations.py`: runs the local symmetry perturbation experiment. Outputs go to `Conv_exp_results/local_symmetry_perturbations/`.
- `partition_distance_utils.py`: shared partition-distance utilities for the convolution experiments.
- `requirements.txt`: Python dependencies.

Run a script with:

```bash
python script_name.py
```
