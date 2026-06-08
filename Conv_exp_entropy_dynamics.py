"""Entropy dynamics experiment for the convolution sharing model.

This is the standalone version of the entropy-dynamics notebook cell. It reuses
the model, dataset, regularizers, and plotting helpers from Conv_exp_init.py.

Outputs are saved under Conv_exp_results/entropy_dynamics/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT / "Conv_exp_results" / "entropy_dynamics"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from Conv_exp_init import (
    Conv2DTeacherDataset,
    LearnedSharingConv2D,
    build_ground_truth_labels_2d,
    build_true_conv2d_operator,
    device_auto,
    nuclear_norm,
    row_entropy,
    savefig,
    set_seed,
)


@dataclass
class EntropyDynamicsConfig:
    H: int = 4
    W: int = 4
    r: int = 8
    true_kernel: tuple[tuple[float, ...], ...] = ((1.0, 2.0), (3.0, 4.0))
    n_train: int = 256
    n_val: int = 256
    noise_std: float = 0.0
    batch_size: int = 64
    outer_iters: int = 1200
    inner_steps: int = 8
    final_psi_epochs: int = 30
    lr_inner: float = 5e-2
    lr_outer: float = 5e-2
    lr_final: float = 2e-2
    lam_H: float = 1.0
    lam_nuc: float = 1e-2
    seed: int = 8
    print_every: int = 100

    def kernel_tensor(self) -> torch.Tensor:
        return torch.tensor(self.true_kernel, dtype=torch.float32)


@dataclass
class FinalMetrics:
    operator_mse: float
    mean_entropy: float
    mean_sharpness: float
    min_entropy: float
    max_entropy: float
    min_sharpness: float
    max_sharpness: float


def setup_entropy_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "image.cmap": "magma",
        }
    )


def entropy_and_sharpness_vectors(A: torch.Tensor, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    A_np = A.detach().cpu().numpy()
    entropy = -(A_np * np.log(A_np + eps)).sum(axis=1)
    sharpness = A_np.max(axis=1)
    return entropy, sharpness


def next_batch(loader: DataLoader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def train_with_entropy_dynamics(config: EntropyDynamicsConfig):
    set_seed(config.seed)
    device = device_auto()
    true_kernel = config.kernel_tensor()
    K = int(true_kernel.shape[0])

    train_ds = Conv2DTeacherDataset(
        n=config.n_train,
        H=config.H,
        W=config.W,
        true_kernel=true_kernel,
        noise_std=config.noise_std,
        seed=10_000 + config.seed,
    )
    val_ds = Conv2DTeacherDataset(
        n=config.n_val,
        H=config.H,
        W=config.W,
        true_kernel=true_kernel,
        noise_std=config.noise_std,
        seed=20_000 + config.seed,
    )
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, shuffle=True)
    model = LearnedSharingConv2D(H=config.H, W=config.W, K=K, r=config.r).to(device)

    psi_opt = torch.optim.Adam([model.psi], lr=config.lr_inner)
    A_opt = torch.optim.Adam([model.logits], lr=config.lr_outer)
    train_it = iter(train_loader)
    val_it = iter(val_loader)

    dynamics = {
        "outer_iter": [],
        "task_loss": [],
        "reg_loss": [],
        "mean_entropy": [],
        "mean_sharpness": [],
        "entropy_vectors": [],
        "sharpness_vectors": [],
    }

    for t in range(1, config.outer_iters + 1):
        (xb, yb), train_it = next_batch(train_loader, train_it)
        (xv, yv), val_it = next_batch(val_loader, val_it)
        xb, yb = xb.to(device), yb.to(device)
        xv, yv = xv.to(device), yv.to(device)

        model.logits.requires_grad_(False)
        model.psi.requires_grad_(True)
        for _ in range(config.inner_steps):
            psi_opt.zero_grad()
            loss_inner = F.mse_loss(model(xb), yb)
            loss_inner.backward()
            psi_opt.step()

        model.logits.requires_grad_(True)
        model.psi.requires_grad_(False)
        A_opt.zero_grad()
        yhat_val = model(xv)
        loss_task = F.mse_loss(yhat_val, yv)
        A = model.A()
        loss_reg = config.lam_H * row_entropy(A) + config.lam_nuc * nuclear_norm(A)
        loss_outer = loss_task + loss_reg
        loss_outer.backward()
        A_opt.step()

        with torch.no_grad():
            entropy_vec, sharpness_vec = entropy_and_sharpness_vectors(model.A())

        dynamics["outer_iter"].append(t)
        dynamics["task_loss"].append(float(loss_task.detach().cpu().item()))
        dynamics["reg_loss"].append(float(loss_reg.detach().cpu().item()))
        dynamics["mean_entropy"].append(float(entropy_vec.mean()))
        dynamics["mean_sharpness"].append(float(sharpness_vec.mean()))
        dynamics["entropy_vectors"].append(entropy_vec)
        dynamics["sharpness_vectors"].append(sharpness_vec)

        if t in {1, 5, 20, 50, config.outer_iters} or (
            config.print_every > 0 and t % config.print_every == 0
        ):
            print(
                f"outer {t:04d} | val_task {dynamics['task_loss'][-1]:.4e} | "
                f"reg {dynamics['reg_loss'][-1]:.4e} | "
                f"mean_H {dynamics['mean_entropy'][-1]:.4f} | "
                f"sharp {dynamics['mean_sharpness'][-1]:.4f}",
                flush=True,
            )

    full_ds = torch.utils.data.ConcatDataset([train_ds, val_ds])
    full_loader = DataLoader(full_ds, batch_size=config.batch_size, shuffle=True)
    model.logits.requires_grad_(False)
    model.psi.requires_grad_(True)
    final_opt = torch.optim.Adam([model.psi], lr=config.lr_final)

    for ep in range(config.final_psi_epochs):
        total = 0.0
        for x, y in full_loader:
            x, y = x.to(device), y.to(device)
            final_opt.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            final_opt.step()
            total += float(loss.detach().cpu().item())
        if ep in {0, 9, 19, config.final_psi_epochs - 1}:
            print(f"final psi epoch {ep:03d} | mse {total / len(full_loader):.4e}", flush=True)

    return model, train_ds.Gmat.cpu(), dynamics, true_kernel.cpu()


def compute_final_metrics(model: LearnedSharingConv2D, G_true: torch.Tensor, final_entropy: np.ndarray, final_sharpness: np.ndarray) -> FinalMetrics:
    G_hat = model.Gmat().detach().cpu().numpy()
    G_true_np = G_true.detach().cpu().numpy()
    return FinalMetrics(
        operator_mse=float(np.mean((G_hat - G_true_np) ** 2)),
        mean_entropy=float(final_entropy.mean()),
        mean_sharpness=float(final_sharpness.mean()),
        min_entropy=float(final_entropy.min()),
        max_entropy=float(final_entropy.max()),
        min_sharpness=float(final_sharpness.min()),
        max_sharpness=float(final_sharpness.max()),
    )


def save_tables(
    out_dir: Path,
    config: EntropyDynamicsConfig,
    metrics: FinalMetrics,
    dynamics: dict,
    labels_gt: np.ndarray,
    final_entropy: np.ndarray,
    final_sharpness: np.ndarray,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(asdict(metrics), indent=2))

    with (out_dir / "entropy_dynamics_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["outer_iter", "task_loss", "reg_loss", "mean_entropy", "mean_sharpness"],
        )
        writer.writeheader()
        for idx, outer_iter in enumerate(dynamics["outer_iter"]):
            writer.writerow(
                {
                    "outer_iter": outer_iter,
                    "task_loss": dynamics["task_loss"][idx],
                    "reg_loss": dynamics["reg_loss"][idx],
                    "mean_entropy": dynamics["mean_entropy"][idx],
                    "mean_sharpness": dynamics["mean_sharpness"][idx],
                }
            )

    with (out_dir / "final_row_entropy_sharpness.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["row", "true_label", "entropy", "sharpness"])
        writer.writeheader()
        for row, (label, entropy, sharpness) in enumerate(zip(labels_gt, final_entropy, final_sharpness)):
            writer.writerow(
                {
                    "row": row,
                    "true_label": int(label),
                    "entropy": float(entropy),
                    "sharpness": float(sharpness),
                }
            )

    np.savez_compressed(
        out_dir / "row_dynamics.npz",
        outer_iter=np.asarray(dynamics["outer_iter"]),
        entropy_vectors=np.asarray(dynamics["entropy_vectors"]),
        sharpness_vectors=np.asarray(dynamics["sharpness_vectors"]),
        labels_gt=labels_gt,
    )
    print(f"saved {out_dir / 'config.json'}")
    print(f"saved {out_dir / 'metrics.json'}")
    print(f"saved {out_dir / 'entropy_dynamics_summary.csv'}")
    print(f"saved {out_dir / 'final_row_entropy_sharpness.csv'}")
    print(f"saved {out_dir / 'row_dynamics.npz'}")


def plot_dynamics(figures_dir: Path, dynamics: dict, final_entropy: np.ndarray, final_sharpness: np.ndarray, model: LearnedSharingConv2D) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6.5, 3.8))
    plt.plot(dynamics["outer_iter"], dynamics["mean_entropy"], "o-", markersize=3)
    plt.title("Mean row entropy of A over training")
    plt.xlabel("outer iteration")
    plt.ylabel("mean_i H(A_i)")
    savefig(figures_dir / "mean_entropy_vs_outer_iter.png")

    plt.figure(figsize=(6.5, 3.8))
    plt.plot(dynamics["outer_iter"], dynamics["mean_sharpness"], "o-", markersize=3)
    plt.title("Mean assignment sharpness over training")
    plt.xlabel("outer iteration")
    plt.ylabel("mean_i max_j A_ij")
    savefig(figures_dir / "mean_sharpness_vs_outer_iter.png")

    plt.figure(figsize=(7, 3.8))
    plt.plot(dynamics["outer_iter"], dynamics["task_loss"], label="validation task loss")
    plt.plot(dynamics["outer_iter"], dynamics["reg_loss"], label="regularization loss")
    plt.yscale("log")
    plt.title("Losses during outer training")
    plt.xlabel("outer iteration")
    plt.ylabel("loss")
    plt.legend()
    savefig(figures_dir / "task_and_regularization_loss.png")

    plt.figure(figsize=(6, 3.8))
    plt.hist(final_entropy, bins=25, alpha=0.85)
    plt.title("Final distribution of row entropies")
    plt.xlabel("H(A_i)")
    plt.ylabel("count")
    savefig(figures_dir / "final_row_entropy_histogram.png")

    plt.figure(figsize=(6, 3.8))
    plt.hist(final_sharpness, bins=25, alpha=0.85)
    plt.title("Final distribution of row sharpness")
    plt.xlabel("max_j A_ij")
    plt.ylabel("count")
    savefig(figures_dir / "final_row_sharpness_histogram.png")

    entropy_G = final_entropy.reshape(model.M, model.N)
    plt.figure(figsize=(7.5, 4.5))
    plt.imshow(entropy_G, aspect="auto")
    plt.colorbar(label="H(A_i)")
    plt.title("Final row entropy reshaped as G matrix")
    plt.xlabel("input pixel index")
    plt.ylabel("output pixel index")
    savefig(figures_dir / "final_entropy_heatmap_G_shape.png")

    sharpness_G = final_sharpness.reshape(model.M, model.N)
    plt.figure(figsize=(7.5, 4.5))
    plt.imshow(sharpness_G, aspect="auto", vmin=0, vmax=1)
    plt.colorbar(label="max_j A_ij")
    plt.title("Final row sharpness reshaped as G matrix")
    plt.xlabel("input pixel index")
    plt.ylabel("output pixel index")
    savefig(figures_dir / "final_sharpness_heatmap_G_shape.png")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run convolution A entropy dynamics.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--H", type=int, default=4)
    parser.add_argument("--W", type=int, default=4)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--kernel", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0])
    parser.add_argument("--kernel-size", type=int, default=2)
    parser.add_argument("--n-train", type=int, default=256)
    parser.add_argument("--n-val", type=int, default=256)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--outer-iters", type=int, default=1200)
    parser.add_argument("--inner-steps", type=int, default=8)
    parser.add_argument("--final-psi-epochs", type=int, default=30)
    parser.add_argument("--lr-inner", type=float, default=5e-2)
    parser.add_argument("--lr-outer", type=float, default=5e-2)
    parser.add_argument("--lr-final", type=float, default=2e-2)
    parser.add_argument("--lam-H", type=float, default=1.0)
    parser.add_argument("--lam-nuc", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--print-every", type=int, default=100)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> EntropyDynamicsConfig:
    K = args.kernel_size
    if len(args.kernel) != K * K:
        raise ValueError(f"--kernel must contain {K * K} values for kernel size {K}")
    kernel = tuple(tuple(args.kernel[i * K : (i + 1) * K]) for i in range(K))
    return EntropyDynamicsConfig(
        H=args.H,
        W=args.W,
        r=args.r,
        true_kernel=kernel,
        n_train=args.n_train,
        n_val=args.n_val,
        noise_std=args.noise_std,
        batch_size=args.batch_size,
        outer_iters=args.outer_iters,
        inner_steps=args.inner_steps,
        final_psi_epochs=args.final_psi_epochs,
        lr_inner=args.lr_inner,
        lr_outer=args.lr_outer,
        lr_final=args.lr_final,
        lam_H=args.lam_H,
        lam_nuc=args.lam_nuc,
        seed=args.seed,
        print_every=args.print_every,
    )


def main() -> None:
    args = parse_args()
    setup_entropy_style()
    config = config_from_args(args)
    model, G_true, dynamics, _ = train_with_entropy_dynamics(config)
    final_entropy = dynamics["entropy_vectors"][-1]
    final_sharpness = dynamics["sharpness_vectors"][-1]
    labels_gt = build_ground_truth_labels_2d(model.H, model.W, model.K)
    metrics = compute_final_metrics(model, G_true, final_entropy, final_sharpness)

    print(f"\nFinal operator MSE = {metrics.operator_mse:.6e}")
    print(f"Final mean entropy = {metrics.mean_entropy:.4f}")
    print(f"Final mean sharpness = {metrics.mean_sharpness:.4f}")

    figures_dir = args.out_dir / "figures"
    save_tables(args.out_dir, config, metrics, dynamics, labels_gt, final_entropy, final_sharpness)
    plot_dynamics(figures_dir, dynamics, final_entropy, final_sharpness, model)
    print(f"\nDone. Entropy dynamics outputs are in: {args.out_dir}")


if __name__ == "__main__":
    main()
