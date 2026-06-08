"""Initial standalone convolution sharing experiment.

The script trains the note-style convolution sharing model

    theta = A psi,    theta = vec(G)

and saves all diagnostics under Conv_exp_results/init/.
It is written as reusable code so later experiments can import the dataset,
model, training loop, metrics, and plotting helpers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT / "Conv_exp_results" / "init"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from partition_distance_utils import labels_to_one_hot, partition_distance


def set_seed(seed: int = 0) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_auto() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 220,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "image.cmap": "viridis",
        }
    )


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="This figure includes Axes")
        plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"saved {path}")


def build_true_conv2d_operator(H: int, W: int, kernel_2d: torch.Tensor) -> torch.Tensor:
    """Build the valid single-channel 2D cross-correlation matrix G."""
    K = int(kernel_2d.shape[0])
    out_H = H - K + 1
    out_W = W - K + 1
    Gmat = torch.zeros(out_H * out_W, H * W, dtype=kernel_2d.dtype)

    row = 0
    for i in range(out_H):
        for j in range(out_W):
            for a in range(K):
                for b in range(K):
                    col = (i + a) * W + (j + b)
                    Gmat[row, col] = kernel_2d[a, b]
            row += 1
    return Gmat


class Conv2DTeacherDataset(Dataset):
    """Teacher data x ~ N(0, I), y = G x + noise.

    The notebook generated a fresh random x on every __getitem__. For a script,
    pre-generating the tensors is faster, reproducible, and easier to debug
    while preserving the same data distribution.
    """

    def __init__(
        self,
        n: int,
        H: int = 4,
        W: int = 4,
        true_kernel: torch.Tensor | None = None,
        noise_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if true_kernel is None:
            true_kernel = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.n = n
        self.H = H
        self.W = W
        self.true_kernel = true_kernel.clone().float()
        self.K = int(true_kernel.shape[0])
        self.out_H = H - self.K + 1
        self.out_W = W - self.K + 1
        self.noise_std = noise_std
        self.Gmat = build_true_conv2d_operator(H, W, self.true_kernel)
        self.M = self.out_H * self.out_W
        self.N = H * W

        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)
        self.X = torch.randn(n, H, W, generator=generator)
        self.Y = F.conv2d(self.X.unsqueeze(1), self.true_kernel.view(1, 1, self.K, self.K)).squeeze(1)
        if noise_std > 0:
            self.Y = self.Y + noise_std * torch.randn(self.Y.shape, generator=generator)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]


class LearnedSharingConv2D(nn.Module):
    """Strict note-style model with theta = A psi and theta = vec(G)."""

    def __init__(self, H: int = 4, W: int = 4, K: int = 2, r: int = 8) -> None:
        super().__init__()
        self.H = H
        self.W = W
        self.K = K
        self.r = r
        self.out_H = H - K + 1
        self.out_W = W - K + 1
        self.M = self.out_H * self.out_W
        self.N = H * W
        self.P = self.M * self.N
        self.psi = nn.Parameter(0.05 * torch.randn(self.r))
        self.logits = nn.Parameter(0.01 * torch.randn(self.P, self.r))

    def A(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=1)

    def theta_flat(self) -> torch.Tensor:
        return self.A() @ self.psi

    def Gmat(self) -> torch.Tensor:
        return self.theta_flat().view(self.M, self.N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(1)
        B = x.shape[0]
        y_flat = x.view(B, -1) @ self.Gmat().t()
        return y_flat.view(B, self.out_H, self.out_W)


def row_entropy(A: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    A = A.clamp(min=eps)
    return -(A * A.log()).sum(dim=1).mean()


def nuclear_norm(A: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(A).sum()


def build_ground_truth_labels_2d(H: int, W: int, K: int) -> np.ndarray:
    """Label each G entry by structural zero or kernel offset role."""
    out_H = H - K + 1
    out_W = W - K + 1
    labels: list[int] = []
    offset_to_label = {(a, b): a * K + b + 1 for a in range(K) for b in range(K)}

    for oi in range(out_H):
        for oj in range(out_W):
            for ii in range(H):
                for ij in range(W):
                    a = ii - oi
                    b = ij - oj
                    labels.append(offset_to_label[(a, b)] if 0 <= a < K and 0 <= b < K else 0)
    return np.asarray(labels, dtype=np.int64)


def true_partition_matrix_2d(H: int, W: int, K: int) -> np.ndarray:
    return labels_to_one_hot(build_ground_truth_labels_2d(H, W, K), num_clusters=K * K + 1)


@dataclass
class TrainConfig:
    H: int = 4
    W: int = 4
    r: int = 8
    true_kernel: tuple[tuple[float, ...], ...] = ((1.0, 2.0), (3.0, 4.0))
    n_train: int = 512
    n_val: int = 512
    noise_std: float = 0.1
    batch_size: int = 64
    outer_iters: int = 1800
    inner_steps: int = 20
    final_psi_epochs: int = 80
    lr_inner: float = 5e-2
    lr_outer: float = 5e-2
    lr_final: float = 2e-2
    lam_H: float = 1.0
    lam_nuc: float = 1e-4
    seed: int = 0
    print_every: int = 200

    def kernel_tensor(self) -> torch.Tensor:
        return torch.tensor(self.true_kernel, dtype=torch.float32)


@dataclass
class Diagnostics:
    H: int
    W: int
    K: int
    M: int
    N: int
    P: int
    r: int
    operator_mse: float
    partition_distance: int
    mean_row_entropy: float
    mean_row_sharpness: float
    nuclear_norm: float


def _next_batch(loader: DataLoader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def train_note_style_2d(config: TrainConfig):
    set_seed(config.seed)
    dev = device_auto()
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
    model = LearnedSharingConv2D(H=config.H, W=config.W, K=K, r=config.r).to(dev)
    psi_opt = torch.optim.Adam([model.psi], lr=config.lr_inner)
    A_opt = torch.optim.Adam([model.logits], lr=config.lr_outer)
    train_it = iter(train_loader)
    val_it = iter(val_loader)
    task_hist: list[float] = []
    reg_hist: list[float] = []

    for t in range(1, config.outer_iters + 1):
        (xb, yb), train_it = _next_batch(train_loader, train_it)
        (xv, yv), val_it = _next_batch(val_loader, val_it)
        xb, yb = xb.to(dev), yb.to(dev)
        xv, yv = xv.to(dev), yv.to(dev)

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

        task_hist.append(float(loss_task.detach().cpu().item()))
        reg_hist.append(float(loss_reg.detach().cpu().item()))
        if t in {1, 5, 20, 50, 100, config.outer_iters} or (
            config.print_every > 0 and t % config.print_every == 0
        ):
            print(f"outer {t:04d} | val_task {task_hist[-1]:.4e} | reg {reg_hist[-1]:.4e}")

    full_ds = torch.utils.data.ConcatDataset([train_ds, val_ds])
    full_loader = DataLoader(full_ds, batch_size=config.batch_size, shuffle=True)
    model.logits.requires_grad_(False)
    model.psi.requires_grad_(True)
    final_opt = torch.optim.Adam([model.psi], lr=config.lr_final)

    for ep in range(config.final_psi_epochs):
        total = 0.0
        for x, y in full_loader:
            x, y = x.to(dev), y.to(dev)
            final_opt.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            final_opt.step()
            total += float(loss.detach().cpu().item())
        if ep in {0, 9, 19, 39, config.final_psi_epochs - 1}:
            print(f"final psi epoch {ep:03d} | mse {total / len(full_loader):.4e}")

    return model, train_ds.Gmat.cpu(), task_hist, reg_hist, true_kernel.cpu()


@torch.no_grad()
def compute_diagnostics(model: LearnedSharingConv2D, G_true: torch.Tensor) -> Diagnostics:
    A = model.A().detach().cpu().numpy()
    G_hat = model.Gmat().detach().cpu().numpy()
    G_true_np = G_true.detach().cpu().numpy()
    A_gt = true_partition_matrix_2d(model.H, model.W, model.K)
    singular_values = np.linalg.svd(A, compute_uv=False)
    row_entropies = -(A * np.log(A + 1e-12)).sum(axis=1)

    return Diagnostics(
        H=model.H,
        W=model.W,
        K=model.K,
        M=model.M,
        N=model.N,
        P=model.P,
        r=model.r,
        operator_mse=float(np.mean((G_hat - G_true_np) ** 2)),
        partition_distance=partition_distance(A, A_gt),
        mean_row_entropy=float(row_entropies.mean()),
        mean_row_sharpness=float(A.max(axis=1).mean()),
        nuclear_norm=float(singular_values.sum()),
    )


@torch.no_grad()
def inspect_and_plot_2d(
    model: LearnedSharingConv2D,
    G_true: torch.Tensor,
    true_kernel: torch.Tensor,
    figures_dir: Path,
) -> Diagnostics:
    figures_dir.mkdir(parents=True, exist_ok=True)
    A = model.A().detach().cpu().numpy()
    psi = model.psi.detach().cpu().numpy()
    G_hat = model.Gmat().detach().cpu().numpy()
    G_true_np = G_true.detach().cpu().numpy()
    true_kernel_np = true_kernel.detach().cpu().numpy()
    diagnostics = compute_diagnostics(model, G_true)

    print("\n===== Diagnostics =====")
    for key, value in asdict(diagnostics).items():
        print(f"{key}: {value}")

    plt.figure(figsize=(7, 3))
    plt.plot(psi, "o-", markersize=3)
    plt.title("2D psi in learned order")
    plt.xlabel("psi index")
    plt.ylabel("psi value")
    savefig(figures_dir / "psi_learned_order.png")

    plt.figure(figsize=(7, 6))
    plt.imshow(A, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.title("Learned assignment matrix A")
    plt.xlabel("psi column index")
    plt.ylabel("theta index")
    savefig(figures_dir / "learned_assignment_matrix_A.png")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(G_true_np, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.title("True 2D conv operator G")
    plt.xlabel("input pixel index")
    plt.ylabel("output pixel index")
    plt.subplot(1, 2, 2)
    plt.imshow(G_hat, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.title("Learned G = reshape(A psi)")
    plt.xlabel("input pixel index")
    plt.ylabel("output pixel index")
    savefig(figures_dir / "true_vs_learned_operator_G.png")

    rows_to_show = min(4, model.M)
    plt.figure(figsize=(3 * rows_to_show, 3))
    for row in range(rows_to_show):
        plt.subplot(2, rows_to_show, row + 1)
        plt.imshow(G_true_np[row].reshape(model.H, model.W), cmap="viridis")
        plt.title(f"True G row {row}")
        plt.axis("off")
        plt.subplot(2, rows_to_show, rows_to_show + row + 1)
        plt.imshow(G_hat[row].reshape(model.H, model.W), cmap="viridis")
        plt.title(f"Learned G row {row}")
        plt.axis("off")
    savefig(figures_dir / "selected_operator_rows.png")

    pred_kernel = np.zeros_like(true_kernel_np)
    counts = np.zeros_like(true_kernel_np)
    for oi in range(model.out_H):
        for oj in range(model.out_W):
            row = oi * model.out_W + oj
            for a in range(model.K):
                for b in range(model.K):
                    col = (oi + a) * model.W + (oj + b)
                    pred_kernel[a, b] += G_hat[row, col]
                    counts[a, b] += 1
    pred_kernel = pred_kernel / np.maximum(counts, 1)

    vmin = min(float(true_kernel_np.min()), float(pred_kernel.min()))
    vmax = max(float(true_kernel_np.max()), float(pred_kernel.max()))
    fig = plt.figure(figsize=(8.5, 3.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.045], wspace=0.25)
    ax_true = fig.add_subplot(gs[0, 0])
    ax_pred = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    im = ax_true.imshow(true_kernel_np, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_true.set_title("True conv kernel")
    ax_true.axis("off")
    ax_pred.imshow(pred_kernel, vmin=vmin, vmax=vmax, cmap="viridis")
    ax_pred.set_title("Predicted conv kernel")
    ax_pred.axis("off")
    fig.colorbar(im, cax=cax)
    fig.subplots_adjust(left=0.04, right=0.92, top=0.85, bottom=0.08)
    savefig(figures_dir / "true_vs_predicted_kernel.png")
    return diagnostics


def plot_training_history(task_hist: list[float], reg_hist: list[float], figures_dir: Path) -> None:
    plt.figure(figsize=(8, 3))
    plt.subplot(1, 2, 1)
    plt.plot(task_hist)
    plt.title("Validation task loss")
    plt.xlabel("outer iteration")
    plt.ylabel("MSE")
    plt.subplot(1, 2, 2)
    plt.plot(reg_hist)
    plt.title("Regularizer")
    plt.xlabel("outer iteration")
    plt.ylabel("value")
    savefig(figures_dir / "training_history.png")


def save_outputs(
    out_dir: Path,
    config: TrainConfig,
    diagnostics: Diagnostics,
    task_hist: list[float],
    reg_hist: list[float],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (out_dir / "metrics.json").write_text(json.dumps(asdict(diagnostics), indent=2))
    with (out_dir / "training_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["outer_iter", "task_loss", "regularizer"])
        writer.writeheader()
        for idx, (task, reg) in enumerate(zip(task_hist, reg_hist), start=1):
            writer.writerow({"outer_iter": idx, "task_loss": task, "regularizer": reg})
    print(f"saved {out_dir / 'config.json'}")
    print(f"saved {out_dir / 'metrics.json'}")
    print(f"saved {out_dir / 'training_history.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the standalone note-style conv sharing experiment.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--H", type=int, default=4)
    parser.add_argument("--W", type=int, default=4)
    parser.add_argument("--r", type=int, default=8)
    parser.add_argument("--kernel", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0])
    parser.add_argument("--kernel-size", type=int, default=2)
    parser.add_argument("--n-train", type=int, default=512)
    parser.add_argument("--n-val", type=int, default=512)
    parser.add_argument("--noise-std", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--outer-iters", type=int, default=1800)
    parser.add_argument("--inner-steps", type=int, default=20)
    parser.add_argument("--final-psi-epochs", type=int, default=80)
    parser.add_argument("--lr-inner", type=float, default=5e-2)
    parser.add_argument("--lr-outer", type=float, default=5e-2)
    parser.add_argument("--lr-final", type=float, default=2e-2)
    parser.add_argument("--lam-H", type=float, default=1.0)
    parser.add_argument("--lam-nuc", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--print-every", type=int, default=200)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    K = args.kernel_size
    if len(args.kernel) != K * K:
        raise ValueError(f"--kernel must contain {K * K} values for kernel size {K}")
    kernel = tuple(tuple(args.kernel[i * K : (i + 1) * K]) for i in range(K))
    return TrainConfig(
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
    setup_plot_style()
    config = config_from_args(args)
    figures_dir = args.out_dir / "figures"
    model, G_true, task_hist, reg_hist, true_kernel = train_note_style_2d(config)
    diagnostics = inspect_and_plot_2d(model, G_true, true_kernel, figures_dir)
    plot_training_history(task_hist, reg_hist, figures_dir)
    save_outputs(args.out_dir, config, diagnostics, task_hist, reg_hist)
    print(f"\nDone. Outputs saved under: {args.out_dir}")


if __name__ == "__main__":
    main()
