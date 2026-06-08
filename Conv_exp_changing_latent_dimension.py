"""Latent-dimension sweep for the convolution sharing model."""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT / "Conv_exp_results" / "changing_latent_dimension"
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np

from Conv_exp_init import (
    TrainConfig,
    savefig,
    setup_plot_style,
    train_note_style_2d,
    true_partition_matrix_2d,
)
from partition_distance_utils import partition_distance


@dataclass
class LatentSweepConfig:
    H: int = 4
    W: int = 4
    true_kernel: tuple[tuple[float, ...], ...] = ((1.0, 2.0), (3.0, 4.0))
    r_list: tuple[int, ...] = (4, 5, 8, 32, 64, 144)
    lam_nuc_by_r: dict[int, float] | float = None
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
    seed: int = 0
    load_if_exists: bool = False
    save_runs: bool = True
    print_every: int = 200

    def __post_init__(self) -> None:
        if self.lam_nuc_by_r is None:
            self.lam_nuc_by_r = {4: 1e-3, 5: 1e-3, 8: 2e-3, 32: 5e-3, 64: 8e-3, 144: 1e-2}


def conv_dims_from_cfg(cfg: LatentSweepConfig) -> tuple[int, int, int, int, int, int]:
    K = len(cfg.true_kernel)
    M = (cfg.H - K + 1) * (cfg.W - K + 1)
    N = cfg.H * cfg.W
    P = M * N
    return cfg.H, cfg.W, K, M, N, P


def lam_nuc_for_r(cfg: LatentSweepConfig, r: int) -> float:
    values = cfg.lam_nuc_by_r
    return float(values[r] if isinstance(values, dict) else values)


def cache_path(out_dir: Path, cfg: LatentSweepConfig, r: int) -> Path:
    _, _, K, _, _, _ = conv_dims_from_cfg(cfg)
    lam_tag = f"{lam_nuc_for_r(cfg, r):.0e}".replace("-", "m").replace("+", "")
    return (
        out_dir
        / "cached_runs"
        / (
            f"Apsi_H{cfg.H}_W{cfg.W}_K{K}_r{r}_seed{cfg.seed}_outer{cfg.outer_iters}"
            f"_inner{cfg.inner_steps}_final{cfg.final_psi_epochs}_nuc{lam_tag}.npz"
        )
    )


def train_or_load_run(out_dir: Path, cfg: LatentSweepConfig, r: int) -> dict:
    H, W, K, M, N, _ = conv_dims_from_cfg(cfg)
    path = cache_path(out_dir, cfg, r)
    if cfg.load_if_exists and path.exists():
        data = np.load(path)
        print(f"loaded cached A, psi for r={r}: {path}")
        return {
            "r": r,
            "A": data["A"],
            "psi": data["psi"],
            "G_true": data["G_true"],
            "G_learned": data["G_learned"],
        }

    lam_nuc = lam_nuc_for_r(cfg, r)
    print(f"\n===== training r = {r} =====")
    print(f"regularization: lam_H={cfg.lam_H:.3e}, lam_nuc={lam_nuc:.3e}")

    train_cfg = TrainConfig(
        H=H,
        W=W,
        r=r,
        true_kernel=cfg.true_kernel,
        n_train=cfg.n_train,
        n_val=cfg.n_val,
        noise_std=cfg.noise_std,
        batch_size=cfg.batch_size,
        outer_iters=cfg.outer_iters,
        inner_steps=cfg.inner_steps,
        final_psi_epochs=cfg.final_psi_epochs,
        lr_inner=cfg.lr_inner,
        lr_outer=cfg.lr_outer,
        lr_final=cfg.lr_final,
        lam_H=cfg.lam_H,
        lam_nuc=lam_nuc,
        seed=cfg.seed,
        print_every=cfg.print_every,
    )
    model, G_true, task_hist, reg_hist, _ = train_note_style_2d(train_cfg)

    A = model.A().detach().cpu().numpy()
    psi = model.psi.detach().cpu().numpy()
    G_true_np = G_true.detach().cpu().numpy()
    G_learned = (A @ psi).reshape(M, N)

    if cfg.save_runs:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            A=A,
            psi=psi,
            G_true=G_true_np,
            G_learned=G_learned,
            task_hist=np.asarray(task_hist),
            reg_hist=np.asarray(reg_hist),
        )
        print(f"saved {path}")

    return {"r": r, "A": A, "psi": psi, "G_true": G_true_np, "G_learned": G_learned}


def compute_metrics(run: dict, cfg: LatentSweepConfig, eps: float = 1e-12) -> dict:
    r = run["r"]
    A = run["A"]
    G_true = run["G_true"]
    G_learned = run["G_learned"]

    mse_G = float(np.mean((G_learned - G_true) ** 2))
    row_entropy = -(A * np.log(A + eps)).sum(axis=1)
    sharpness = A.max(axis=1)
    singular_values = np.linalg.svd(A, compute_uv=False)
    sv_mass = singular_values / (singular_values.sum() + eps)
    sv_entropy = -np.sum(sv_mass * np.log(sv_mass + eps))

    H, W, K, _, _, _ = conv_dims_from_cfg(cfg)
    A_gt = true_partition_matrix_2d(H, W, K)
    pd = partition_distance(A, A_gt)

    return {
        "r": r,
        "A": A,
        "singular_values": singular_values,
        "mse_G": mse_G,
        "mean_entropy": float(row_entropy.mean()),
        "normalized_entropy": float(row_entropy.mean() / np.log(r)),
        "mean_sharpness": float(sharpness.mean()),
        "nuclear_norm": float(singular_values.sum()),
        "effective_rank": float(np.exp(sv_entropy)),
        "stable_rank": float(np.sum(singular_values**2) / (singular_values[0] ** 2 + eps)),
        "lam_nuc": lam_nuc_for_r(cfg, r),
        "partition_distance": int(pd),
    }


def write_tables(out_dir: Path, results: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_fields = [
        "r",
        "mse_G",
        "mean_entropy",
        "normalized_entropy",
        "mean_sharpness",
        "nuclear_norm",
        "effective_rank",
        "stable_rank",
        "lam_nuc",
        "partition_distance",
    ]
    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in summary_fields})

    with (out_dir / "partition_distance.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["r", "partition_distance"])
        writer.writeheader()
        for row in results:
            writer.writerow({"r": row["r"], "partition_distance": row["partition_distance"]})

    max_sv = max(len(row["singular_values"]) for row in results)
    with (out_dir / "singular_values.csv").open("w", newline="") as f:
        fields = ["r"] + [f"s{i + 1}" for i in range(max_sv)]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            out = {"r": row["r"]}
            out.update({f"s{i + 1}": row["singular_values"][i] if i < len(row["singular_values"]) else "" for i in range(max_sv)})
            writer.writerow(out)

    print(f"saved {out_dir / 'summary.csv'}")
    print(f"saved {out_dir / 'partition_distance.csv'}")
    print(f"saved {out_dir / 'singular_values.csv'}")


def plot_results(out_dir: Path, results: list[dict], true_structural_clusters: int) -> None:
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    rs = np.asarray([row["r"] for row in results])

    plt.figure(figsize=(5.5, 3.6))
    plt.plot(rs, [row["mse_G"] for row in results], "o-", linewidth=1.8)
    plt.yscale("log")
    plt.title("Functional recovery vs latent dimension")
    plt.xlabel("latent dimension r")
    plt.ylabel("MSE(G_learned, G_true)")
    plt.xticks(rs)
    savefig(figures_dir / "functional_recovery_vs_r.png")

    plt.figure(figsize=(5.8, 3.8))
    plt.plot(rs, [row["mean_entropy"] for row in results], "o-", linewidth=1.8, label="mean entropy")
    plt.plot(rs, [row["normalized_entropy"] for row in results], "s--", linewidth=1.5, label="mean entropy / log(r)")
    plt.title("Assignment entropy vs latent dimension")
    plt.xlabel("latent dimension r")
    plt.ylabel("entropy")
    plt.xticks(rs)
    plt.legend()
    savefig(figures_dir / "entropy_vs_r.png")

    plt.figure(figsize=(5.5, 3.6))
    plt.plot(rs, [row["mean_sharpness"] for row in results], "o-", linewidth=1.8)
    plt.title("Assignment sharpness vs latent dimension")
    plt.xlabel("latent dimension r")
    plt.ylabel("mean max_j A_ij")
    plt.xticks(rs)
    plt.ylim(0, 1.02)
    savefig(figures_dir / "sharpness_vs_r.png")

    plt.figure(figsize=(6.5, 4.0))
    max_sv_to_plot = 10
    for row in results:
        singular_values = row["singular_values"][:max_sv_to_plot]
        plt.plot(np.arange(1, len(singular_values) + 1), singular_values, "o-", markersize=3, label=f"r={row['r']}")
    plt.axvline(true_structural_clusters, color="black", linestyle="--", linewidth=1.0, label="true structural clusters")
    plt.title("Singular value spectra of A")
    plt.xlabel("singular value index")
    plt.ylabel("singular value")
    plt.xlim(1, max_sv_to_plot)
    plt.xticks(np.arange(1, max_sv_to_plot + 1))
    plt.legend(ncol=2)
    savefig(figures_dir / "singular_values_vs_r.png")

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.8), squeeze=False)
    for ax, row in zip(axes.ravel(), results):
        im = ax.imshow(row["A"], aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"r={row['r']}")
        ax.set_xlabel("latent column")
    axes.ravel()[0].set_ylabel("theta index")
    fig.subplots_adjust(left=0.06, right=0.94, wspace=0.28)
    cbar_ax = fig.add_axes([0.965, 0.20, 0.012, 0.60])
    fig.colorbar(im, cax=cbar_ax, label="A_ij")
    cbar_ax.yaxis.set_ticks_position("right")
    cbar_ax.yaxis.set_label_position("right")
    savefig(figures_dir / "assignment_heatmaps_by_r.png")


def parse_lam_nuc_by_r(text: str) -> dict[int, float]:
    out = {}
    for item in text.split(","):
        key, value = item.split(":")
        out[int(key.strip())] = float(value.strip())
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep latent dimension r for the conv sharing model.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--H", type=int, default=4)
    parser.add_argument("--W", type=int, default=4)
    parser.add_argument("--kernel", nargs="+", type=float, default=[1.0, 2.0, 3.0, 4.0])
    parser.add_argument("--kernel-size", type=int, default=2)
    parser.add_argument("--r-list", nargs="+", type=int, default=[4, 5, 8, 32, 64, 144])
    parser.add_argument("--lam-nuc-by-r", type=str, default="4:1e-3,5:1e-3,8:2e-3,32:5e-3,64:8e-3,144:1e-2")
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--load-if-exists", action="store_true")
    parser.add_argument("--no-save-runs", action="store_true")
    parser.add_argument("--print-every", type=int, default=200)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> LatentSweepConfig:
    K = args.kernel_size
    if len(args.kernel) != K * K:
        raise ValueError(f"--kernel must contain {K * K} values for kernel size {K}")
    kernel = tuple(tuple(args.kernel[i * K : (i + 1) * K]) for i in range(K))
    lam_nuc_by_r = parse_lam_nuc_by_r(args.lam_nuc_by_r)
    missing = sorted(set(args.r_list) - set(lam_nuc_by_r))
    if missing:
        raise ValueError(f"--lam-nuc-by-r is missing values for r={missing}")
    return LatentSweepConfig(
        H=args.H,
        W=args.W,
        true_kernel=kernel,
        r_list=tuple(args.r_list),
        lam_nuc_by_r=lam_nuc_by_r,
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
        seed=args.seed,
        load_if_exists=args.load_if_exists,
        save_runs=not args.no_save_runs,
        print_every=args.print_every,
    )


def main() -> None:
    args = parse_args()
    setup_plot_style()
    cfg = config_from_args(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    _, _, K, _, _, _ = conv_dims_from_cfg(cfg)
    true_structural_clusters = K * K + 1
    print(f"true structural clusters = {true_structural_clusters} = K^2 offsets + structural zero")
    print(f"saving outputs to {args.out_dir}")

    results = []
    for r in cfg.r_list:
        run = train_or_load_run(args.out_dir, cfg, r)
        metrics = compute_metrics(run, cfg)
        results.append(metrics)
        print(
            f"r={r:3d} | lam_nuc={metrics['lam_nuc']:.1e} | mse_G={metrics['mse_G']:.3e} | "
            f"mean_H={metrics['mean_entropy']:.3f} | H/log(r)={metrics['normalized_entropy']:.3f} | "
            f"sharp={metrics['mean_sharpness']:.3f} | eff_rank={metrics['effective_rank']:.2f} | "
            f"stable_rank={metrics['stable_rank']:.2f} | PD={metrics['partition_distance']}"
        )

    write_tables(args.out_dir, results)
    plot_results(args.out_dir, results, true_structural_clusters=true_structural_clusters)
    print(f"\nDone. Outputs are in {args.out_dir}")


if __name__ == "__main__":
    main()
