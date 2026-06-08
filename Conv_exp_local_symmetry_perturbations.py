"""Local symmetry perturbation experiment for the convolution sharing model."""

from __future__ import annotations

import argparse
import csv
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT / "Conv_exp_results" / "local_symmetry_perturbations"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from Conv_exp_init import LearnedSharingConv2D, device_auto, nuclear_norm, row_entropy, set_seed, setup_plot_style


@dataclass
class LocalPerturbationConfig:
    H: int = 4
    W: int = 4
    r: int = 10
    K_left: tuple[tuple[float, ...], ...] = ((1.0, 2.0), (3.0, 4.0))
    local_alpha_list: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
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
    seed: int = 0
    active_col_threshold: float = 1e-3
    print_every: int = 200

    def kernel_tensor(self) -> torch.Tensor:
        return torch.tensor(self.K_left, dtype=torch.float32)


class LinearOperatorTeacherDataset(Dataset):
    def __init__(
        self,
        n: int,
        H: int,
        W: int,
        G_target: np.ndarray,
        noise_std: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.n = n
        self.H = H
        self.W = W
        self.G_target = torch.as_tensor(G_target, dtype=torch.float32)
        self.M, self.N = self.G_target.shape
        self.out_H = int(np.sqrt(self.M))
        self.out_W = self.M // self.out_H

        generator = torch.Generator()
        if seed is not None:
            generator.manual_seed(seed)
        self.X = torch.randn(n, H, W, generator=generator)
        y_flat = self.X.view(n, -1) @ self.G_target.t()
        self.Y = y_flat.view(n, self.out_H, self.out_W)
        if noise_std > 0:
            self.Y = self.Y + noise_std * torch.randn(self.Y.shape, generator=generator)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.Y[idx]


def savefig(path: Path, tight: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="This figure includes Axes")
            plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"saved {path}")


def K_right_from_alpha(alpha: float) -> np.ndarray:
    return np.array(
        [
            [1.0 + alpha, 2.0 - alpha],
            [3.0 + 2.0 * alpha, 4.0 - 2.0 * alpha],
        ],
        dtype=np.float32,
    )


def operator_dims(H: int, W: int, K: int) -> tuple[int, int, int, int]:
    out_H = H - K + 1
    out_W = W - K + 1
    return out_H, out_W, out_H * out_W, H * W


def build_local_operator_and_metadata(
    H: int,
    W: int,
    K_left_torch: torch.Tensor,
    alpha: float,
) -> tuple[np.ndarray, dict]:
    K_left = K_left_torch.detach().cpu().numpy().astype(np.float32)
    K = int(K_left.shape[0])
    K_right = K_right_from_alpha(alpha)
    out_H, out_W, M, N = operator_dims(H, W, K)
    G = np.zeros((M, N), dtype=np.float32)
    support_indices: list[int] = []
    left_support_indices = {(a, b): [] for a in range(K) for b in range(K)}
    right_support_indices = {(a, b): [] for a in range(K) for b in range(K)}
    output_support_indices: list[list[int]] = [[] for _ in range(M)]

    for oi in range(out_H):
        for oj in range(out_W):
            row = oi * out_W + oj
            is_left = oj < out_W / 2
            kernel = K_left if is_left else K_right
            for a in range(K):
                for b in range(K):
                    col = (oi + a) * W + (oj + b)
                    G[row, col] = kernel[a, b]
                    theta_idx = row * N + col
                    output_support_indices[row].append(theta_idx)
                    if kernel[a, b] != 0:
                        support_indices.append(theta_idx)
                    if is_left:
                        left_support_indices[(a, b)].append(theta_idx)
                    else:
                        right_support_indices[(a, b)].append(theta_idx)

    metadata = {
        "K_left": K_left,
        "K_right": K_right,
        "support_indices": np.array(sorted(set(support_indices)), dtype=np.int64),
        "output_support_indices": [np.array(x, dtype=np.int64) for x in output_support_indices],
        "left_support_indices": {k: np.array(v, dtype=np.int64) for k, v in left_support_indices.items()},
        "right_support_indices": {k: np.array(v, dtype=np.int64) for k, v in right_support_indices.items()},
        "out_H": out_H,
        "out_W": out_W,
        "M": M,
        "N": N,
    }
    return G, metadata


def _next_batch(loader: DataLoader, iterator):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def train_to_target_operator(
    G_target: np.ndarray,
    cfg: LocalPerturbationConfig,
    seed: int,
    verbose_prefix: str = "",
) -> LearnedSharingConv2D:
    set_seed(seed)
    dev = device_auto()
    H, W = cfg.H, cfg.W
    K = int(cfg.kernel_tensor().shape[0])
    train_ds = LinearOperatorTeacherDataset(
        cfg.n_train,
        H,
        W,
        G_target,
        cfg.noise_std,
        seed=10_000 + seed,
    )
    val_ds = LinearOperatorTeacherDataset(
        cfg.n_val,
        H,
        W,
        G_target,
        cfg.noise_std,
        seed=20_000 + seed,
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=True)

    model = LearnedSharingConv2D(H=H, W=W, K=K, r=cfg.r).to(dev)
    psi_opt = torch.optim.Adam([model.psi], lr=cfg.lr_inner)
    A_opt = torch.optim.Adam([model.logits], lr=cfg.lr_outer)
    train_it = iter(train_loader)
    val_it = iter(val_loader)

    for t in range(1, cfg.outer_iters + 1):
        (xb, yb), train_it = _next_batch(train_loader, train_it)
        (xv, yv), val_it = _next_batch(val_loader, val_it)
        xb, yb = xb.to(dev), yb.to(dev)
        xv, yv = xv.to(dev), yv.to(dev)

        model.logits.requires_grad_(False)
        model.psi.requires_grad_(True)
        for _ in range(cfg.inner_steps):
            psi_opt.zero_grad()
            loss_inner = F.mse_loss(model(xb), yb)
            loss_inner.backward()
            psi_opt.step()

        model.logits.requires_grad_(True)
        model.psi.requires_grad_(False)
        A_opt.zero_grad()
        loss_task = F.mse_loss(model(xv), yv)
        A = model.A()
        loss_reg = cfg.lam_H * row_entropy(A) + cfg.lam_nuc * nuclear_norm(A)
        loss_outer = loss_task + loss_reg
        loss_outer.backward()
        A_opt.step()

        if t in {1, 5, 20, 50, 100, cfg.outer_iters} or (cfg.print_every > 0 and t % cfg.print_every == 0):
            print(f"{verbose_prefix}outer {t:04d} | val_task {loss_task.item():.4e} | reg {loss_reg.item():.4e}", flush=True)

    full_ds = torch.utils.data.ConcatDataset([train_ds, val_ds])
    full_loader = DataLoader(full_ds, batch_size=cfg.batch_size, shuffle=True)
    model.logits.requires_grad_(False)
    model.psi.requires_grad_(True)
    final_opt = torch.optim.Adam([model.psi], lr=cfg.lr_final)
    for ep in range(cfg.final_psi_epochs):
        total = 0.0
        for x, y in full_loader:
            x, y = x.to(dev), y.to(dev)
            final_opt.zero_grad()
            loss = F.mse_loss(model(x), y)
            loss.backward()
            final_opt.step()
            total += loss.item()
        if ep in {0, 9, 19, 39, cfg.final_psi_epochs - 1}:
            print(f"{verbose_prefix}final psi epoch {ep:03d} | mse {total / len(full_loader):.4e}", flush=True)

    return model


def left_right_separation_score(A: np.ndarray, metadata: dict, eps: float = 1e-12) -> float:
    distances = []
    for offset in metadata["left_support_indices"]:
        left_idx = metadata["left_support_indices"][offset]
        right_idx = metadata["right_support_indices"][offset]
        if len(left_idx) == 0 or len(right_idx) == 0:
            continue
        left_mean = A[left_idx].mean(axis=0)
        right_mean = A[right_idx].mean(axis=0)
        denom = np.linalg.norm(left_mean) * np.linalg.norm(right_mean) + eps
        cosine = float(np.dot(left_mean, right_mean) / denom)
        distances.append(1.0 - cosine)
    return float(np.mean(distances)) if distances else np.nan


def support_location_maps(row_values: np.ndarray, metadata: dict) -> np.ndarray:
    values_by_output = np.zeros(metadata["M"], dtype=float)
    for row, idx in enumerate(metadata["output_support_indices"]):
        values_by_output[row] = row_values[idx].mean()
    return values_by_output.reshape(metadata["out_H"], metadata["out_W"])


def compute_local_metrics(
    model: LearnedSharingConv2D,
    G_target: np.ndarray,
    metadata: dict,
    cfg: LocalPerturbationConfig,
) -> dict:
    A = model.A().detach().cpu().numpy()
    psi = model.psi.detach().cpu().numpy()
    G_learned = (A @ psi).reshape(G_target.shape)
    ent = -(A * np.log(A + 1e-12)).sum(axis=1)
    sharp = A.max(axis=1)
    support = metadata["support_indices"]
    q = A.mean(axis=0)
    return {
        "A": A,
        "psi": psi,
        "G_target": G_target,
        "G_learned": G_learned,
        "row_entropy": ent,
        "row_sharpness": sharp,
        "mse": float(np.mean((G_learned - G_target) ** 2)),
        "overall_mean_entropy": float(ent.mean()),
        "nonzero_mean_entropy": float(ent[support].mean()),
        "overall_mean_sharpness": float(sharp.mean()),
        "nonzero_mean_sharpness": float(sharp[support].mean()),
        "left_right_separation": left_right_separation_score(A, metadata),
        "active_columns": int(np.sum(q > cfg.active_col_threshold)),
        "q": q,
        "entropy_output_support": support_location_maps(ent, metadata),
        "sharpness_output_support": support_location_maps(sharp, metadata),
        "metadata": metadata,
    }


def run_local_perturbations(cfg: LocalPerturbationConfig) -> list[dict]:
    local_results = []
    for alpha in cfg.local_alpha_list:
        print(f"\n===== Local perturbation alpha={alpha:g} =====")
        G_local, metadata = build_local_operator_and_metadata(cfg.H, cfg.W, cfg.kernel_tensor(), alpha)
        model = train_to_target_operator(
            G_local,
            cfg,
            seed=cfg.seed + 5000 + int(round(alpha * 1000)),
            verbose_prefix=f"[local alpha={alpha:g}] ",
        )
        metrics = compute_local_metrics(model, G_local, metadata, cfg)
        metrics["alpha"] = alpha
        local_results.append(metrics)
        print(
            f"alpha={alpha:g} | mse={metrics['mse']:.3e} | "
            f"H_all={metrics['overall_mean_entropy']:.3f} | H_nonzero={metrics['nonzero_mean_entropy']:.3f} | "
            f"sharp_all={metrics['overall_mean_sharpness']:.3f} | sharp_nonzero={metrics['nonzero_mean_sharpness']:.3f} | "
            f"LR_sep={metrics['left_right_separation']:.3f} | active_cols={metrics['active_columns']}"
        )
    return local_results


def save_tables(out_dir: Path, local_results: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_fields = [
        "alpha",
        "mse",
        "overall_mean_entropy",
        "nonzero_mean_entropy",
        "overall_mean_sharpness",
        "nonzero_mean_sharpness",
        "left_right_separation",
        "active_columns",
    ]
    with (out_dir / "local_perturbation_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for metrics in local_results:
            writer.writerow({key: metrics[key] for key in summary_fields})
    print(f"saved {out_dir / 'local_perturbation_summary.csv'}")

    np.savez_compressed(
        out_dir / "local_perturbation_arrays.npz",
        alphas=np.array([m["alpha"] for m in local_results], dtype=float),
        A=np.stack([m["A"] for m in local_results]),
        psi=np.stack([m["psi"] for m in local_results]),
        G_target=np.stack([m["G_target"] for m in local_results]),
        G_learned=np.stack([m["G_learned"] for m in local_results]),
        row_entropy=np.stack([m["row_entropy"] for m in local_results]),
        row_sharpness=np.stack([m["row_sharpness"] for m in local_results]),
        q=np.stack([m["q"] for m in local_results]),
    )
    print(f"saved {out_dir / 'local_perturbation_arrays.npz'}")


def plot_results(out_dir: Path, local_results: list[dict]) -> None:
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    alphas = np.array([m["alpha"] for m in local_results])

    plt.figure(figsize=(5.8, 3.6))
    plt.plot(alphas, [m["mse"] for m in local_results], "o-", linewidth=1.8)
    plt.yscale("log")
    plt.title("Local perturbation functional recovery")
    plt.xlabel("local perturbation alpha")
    plt.ylabel("MSE(G_learned, G_target)")
    savefig(figures_dir / "mse_vs_alpha_local.png")

    plt.figure(figsize=(5.8, 3.6))
    plt.plot(alphas, [m["nonzero_mean_entropy"] for m in local_results], "o-", linewidth=1.8, label="nonzero only")
    plt.plot(alphas, [m["overall_mean_entropy"] for m in local_results], "s--", linewidth=1.3, label="overall")
    plt.title("Assignment entropy under local perturbation")
    plt.xlabel("local perturbation alpha")
    plt.ylabel("mean row entropy")
    plt.legend()
    savefig(figures_dir / "nonzero_entropy_vs_alpha_local.png")

    plt.figure(figsize=(5.8, 3.6))
    plt.plot(alphas, [m["nonzero_mean_sharpness"] for m in local_results], "o-", linewidth=1.8, label="nonzero only")
    plt.plot(alphas, [m["overall_mean_sharpness"] for m in local_results], "s--", linewidth=1.3, label="overall")
    plt.title("Assignment sharpness under local perturbation")
    plt.xlabel("local perturbation alpha")
    plt.ylabel("mean max_j A_ij")
    plt.ylim(0, 1.02)
    plt.legend()
    savefig(figures_dir / "nonzero_sharpness_vs_alpha_local.png")

    n = len(local_results)
    vmin = min(min(m["G_target"].min(), m["G_learned"].min()) for m in local_results)
    vmax = max(max(m["G_target"].max(), m["G_learned"].max()) for m in local_results)
    rows_per_half = int(np.ceil(n / 2))
    fig, axes = plt.subplots(rows_per_half, 4, figsize=(14.0, 2.35 * rows_per_half), squeeze=False)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.92, bottom=0.10, hspace=0.55, wspace=0.32)
    for ax in axes.ravel():
        ax.axis("off")
    for idx, metrics in enumerate(local_results):
        block = 0 if idx < rows_per_half else 1
        row = idx if block == 0 else idx - rows_per_half
        col0 = 0 if block == 0 else 2

        ax_t = axes[row, col0]
        ax_p = axes[row, col0 + 1]
        ax_t.axis("on")
        ax_p.axis("on")

        im = ax_t.imshow(metrics["G_target"], aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax_t.set_title(f"Target G, alpha={metrics['alpha']:g}")
        ax_t.set_xlabel("input pixel index")
        ax_t.set_ylabel("output pixel index")

        ax_p.imshow(metrics["G_learned"], aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax_p.set_title(f"Predicted G, alpha={metrics['alpha']:g}")
        ax_p.set_xlabel("input pixel index")

    cax = fig.add_axes([0.925, 0.18, 0.018, 0.64])
    fig.colorbar(im, cax=cax, label="operator entry")
    savefig(figures_dir / "local_target_vs_pred_by_alpha.png", tight=False)

    fig, axes = plt.subplots(1, n, figsize=(2.7 * n, 3.7), squeeze=False)
    fig.subplots_adjust(left=0.05, right=0.88, top=0.86, bottom=0.18, wspace=0.28)
    for ax, metrics in zip(axes.ravel(), local_results):
        im = ax.imshow(metrics["A"], aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"alpha={metrics['alpha']:g}")
        ax.set_xlabel("latent column")
    axes.ravel()[0].set_ylabel("theta index")
    cax = fig.add_axes([0.90, 0.27, 0.014, 0.46])
    fig.colorbar(im, cax=cax, label="A_ij")
    savefig(figures_dir / "local_assignment_heatmaps_by_alpha.png", tight=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local symmetry perturbation experiment.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--H", type=int, default=4)
    parser.add_argument("--W", type=int, default=4)
    parser.add_argument("--r", type=int, default=10)
    parser.add_argument("--kernel", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0])
    parser.add_argument("--kernel-size", type=int, default=2)
    parser.add_argument("--alpha-list", nargs="+", type=float, default=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--active-col-threshold", type=float, default=1e-3)
    parser.add_argument("--print-every", type=int, default=200)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> LocalPerturbationConfig:
    K = args.kernel_size
    if len(args.kernel) != K * K:
        raise ValueError(f"--kernel must contain {K * K} values for kernel size {K}")
    kernel = tuple(tuple(args.kernel[i * K : (i + 1) * K]) for i in range(K))
    return LocalPerturbationConfig(
        H=args.H,
        W=args.W,
        r=args.r,
        K_left=kernel,
        local_alpha_list=tuple(args.alpha_list),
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
        active_col_threshold=args.active_col_threshold,
        print_every=args.print_every,
    )


def main() -> None:
    args = parse_args()
    setup_plot_style()
    cfg = config_from_args(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"saving outputs to {args.out_dir}")

    local_results = run_local_perturbations(cfg)
    save_tables(args.out_dir, local_results)
    plot_results(args.out_dir, local_results)
    print(f"\nDone. Outputs are in {args.out_dir}")


if __name__ == "__main__":
    main()
