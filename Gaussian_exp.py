"""Run and plot the Gaussian shared-means experiments.

This file merges the behavior of the original exp1.py-exp4.py scripts and
saves all generated data and figures under Gaussian_exp_result/.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ROOT / "Gaussian_exp_result"
LEGACY_ROOT = ROOT / "equivariance_discovery" / "projects" / "GaussianSharing"

os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_OUT_DIR / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import torch.nn as nn


METHOD_LABELS = {
    "no_share": "No sharing",
    "oracle": "Oracle",
    "brute_force": "Ours*",
    "single_loop": "Ours",
}

METHOD_STYLES = {
    "no_share": {"color": "#0072B2", "linestyle": "--", "marker": None},
    "oracle": {"color": "#CC79A7", "linestyle": "--", "marker": None},
    "brute_force": {"color": "#009E73", "linestyle": "-", "marker": "o"},
    "single_loop": {"color": "#E66101", "linestyle": "-", "marker": "s"},
}


def partition(collection: list[int]):
    """Yield all set partitions of collection."""
    if len(collection) == 1:
        yield [collection]
        return

    first = collection[0]
    for smaller in partition(collection[1:]):
        for idx, subset in enumerate(smaller):
            yield smaller[:idx] + [[first] + subset] + smaller[idx + 1 :]
        yield [[first]] + smaller


def fixed_rank_random_A(kdim: int, rank: int, rng: np.random.RandomState) -> np.ndarray:
    """Match the high-dimensional A generation used by the original code."""
    A = np.zeros((kdim, kdim), dtype=float)
    for kk in range(rank):
        A[kk, kk] = 1
    for kk in range(rank, kdim):
        A[kk, rng.randint(0, rank)] = 1
    return A


def random_partition_A(kdim: int, min_rank: int, max_rank: int, rng: np.random.RandomState) -> np.ndarray:
    """Sample a one-hot assignment matrix with rank in [min_rank, max_rank]."""
    groups = list(partition(list(range(kdim))))
    groups = [g for g in groups if min_rank <= len(g) <= max_rank]
    selected = groups[rng.randint(0, len(groups))]
    A = np.zeros((kdim, kdim), dtype=float)
    for col, cluster in enumerate(selected):
        A[col, cluster] = 1
    return A.T


def adj_to_set(A: np.ndarray) -> list[set[int]]:
    """Convert assignment rows to cluster sets for the original PD metric."""
    _, num_cluster = A.shape
    cluster_all = np.argmax(A, axis=1)
    all_sets = [set() for _ in range(num_cluster)]
    for obj_idx, cluster_idx in enumerate(cluster_all):
        all_sets[int(cluster_idx)].add(int(obj_idx))
    return all_sets


def partition_distance(A1: np.ndarray, A2: np.ndarray) -> int:
    """Original exp PD: n minus the best Hungarian-matched cluster overlap."""
    if len(A1) != len(A2):
        raise ValueError("partition_distance inputs must have the same number of rows")

    S1 = adj_to_set(np.asarray(A1))
    S2 = adj_to_set(np.asarray(A2))
    cost = np.zeros((len(S1), len(S2)), dtype=float)
    for j in range(len(S1)):
        for k in range(len(S2)):
            cost[j, k] = -len(S1[j] & S2[k])
    row_ind, col_ind = linear_sum_assignment(cost)
    return int(len(A1) + cost[row_ind, col_ind].sum())


class GaussianDataset:
    """Gaussian vectors whose dimensions share means according to A."""

    def __init__(
        self,
        kdim: int,
        minmax_cluster_num: tuple[int, int],
        num_samples: int,
        cluster_mu_diff: float = 3.0,
        cluster_std: float = 1.0,
        rand_seed: int | None = None,
        A: np.ndarray | None = None,
        data: np.ndarray | None = None,
    ) -> None:
        rng = np.random.RandomState(rand_seed) if rand_seed is not None else np.random.RandomState()
        min_rank, max_rank = minmax_cluster_num
        if min_rank < 0:
            min_rank = 1
        if max_rank < 0:
            max_rank = kdim
        if kdim < max_rank:
            raise ValueError("kdim must be at least max_rank")

        if A is None:
            if min_rank == max_rank and kdim > 6:
                A = fixed_rank_random_A(kdim, min_rank, rng)
            else:
                A = random_partition_A(kdim, min_rank, max_rank, rng)

        psi = np.arange(kdim) * cluster_mu_diff
        group = np.argmax(A, axis=-1)
        theta = psi[group]
        generated = rng.randn(num_samples, kdim) * cluster_std + theta

        self.kdim = kdim
        self.num_samples = num_samples
        self.A = A.astype(float)
        self.A_gt = self.A
        self.theta_gt = theta
        self.data = generated.astype("float32") if data is None else data.astype("float32")


class AnalyticStructBiasModel(nn.Module):
    """Closed-form mean estimator with a learnable soft assignment matrix."""

    def __init__(
        self,
        in_features: int,
        train_data: np.ndarray,
        A_init: np.ndarray | None = None,
        A_init_scale: float = 5.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.bias = nn.Parameter(torch.empty(in_features, 1))
        self.structure = nn.Parameter(torch.empty(in_features, in_features))
        self.reset_parameters()
        with torch.no_grad():
            self.bias.copy_(torch.from_numpy(train_data.mean(0)).float().unsqueeze(-1))
            if A_init is not None:
                init = A_init_scale * torch.from_numpy(A_init).float().T - (A_init_scale / 2.0)
                self.structure.copy_(init)

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.bias, -0.1, 0.1)
        nn.init.normal_(self.structure, 0, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        A_t = torch.exp(nn.functional.log_softmax(self.structure, dim=0))
        A_norm = torch.sum(A_t.T, dim=0)
        A_bar = A_t.T / (A_norm + 1e-8)
        theta = self.bias.T
        mu = theta.mm(A_bar.mm(A_t))
        return mu.repeat(x.shape[0], 1)

    def get_A(self) -> torch.Tensor:
        return torch.exp(nn.functional.log_softmax(self.structure, dim=0)).T

    @staticmethod
    def total_val_loss(input_tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.mse_loss(input_tensor, target)

    def hyper_parameters(self):
        return [self.structure]


def fit_no_share(train_dataset: GaussianDataset, val_dataset: GaussianDataset) -> tuple[np.ndarray, np.ndarray]:
    kdim = train_dataset.data.shape[-1]
    A_ind = np.eye(kdim)
    train_val_data = np.concatenate([train_dataset.data, val_dataset.data], axis=0)
    model = AnalyticStructBiasModel(kdim, train_val_data, A_init=A_ind, A_init_scale=10.0)
    theta_hat = model.forward(torch.zeros([1, kdim]))
    return A_ind, theta_hat.detach().cpu().squeeze().numpy()


def fit_oracle(train_dataset: GaussianDataset, val_dataset: GaussianDataset) -> tuple[np.ndarray, np.ndarray]:
    A_gt = train_dataset.A_gt
    kdim = train_dataset.data.shape[-1]
    train_val_data = np.concatenate([train_dataset.data, val_dataset.data], axis=0)
    model = AnalyticStructBiasModel(kdim, train_val_data, A_init=A_gt, A_init_scale=10.0)
    theta_hat = model.forward(torch.zeros([1, kdim]))
    return A_gt, theta_hat.detach().cpu().squeeze().numpy()


def fit_brute_force(train_dataset: GaussianDataset, val_dataset: GaussianDataset) -> tuple[np.ndarray, np.ndarray]:
    train_data = train_dataset.data
    val_data = val_dataset.data
    train_val_data = np.concatenate([train_data, val_data], axis=0)
    torch_val_data = torch.from_numpy(val_data).float()
    kdim = train_data.shape[-1]

    min_val_loss = np.inf
    best_A = None
    for curr_group in partition(list(range(kdim))):
        A = np.zeros((kdim, kdim), dtype=float)
        for cnum, cluster in enumerate(curr_group):
            A[cnum, cluster] = 1
        A = A.T

        model = AnalyticStructBiasModel(kdim, train_data, A_init=A)
        y_pred = model.forward(torch_val_data)
        val_loss = model.total_val_loss(y_pred, torch_val_data)
        AA = model.get_A()
        val_loss = val_loss + 1e-2 * torch.trace(torch.sqrt(AA.T.mm(AA)))
        val_loss_float = float(val_loss.detach().cpu().item())
        if min_val_loss > val_loss_float:
            min_val_loss = val_loss_float
            best_A = A

    if best_A is None:
        raise RuntimeError("brute-force search did not produce an A matrix")
    model = AnalyticStructBiasModel(kdim, train_val_data, A_init=best_A, A_init_scale=10.0)
    best_theta = model.forward(torch_val_data)[0:1]
    return best_A, best_theta.detach().cpu().squeeze().numpy()


def fit_single_loop(
    train_dataset: GaussianDataset,
    val_dataset: GaussianDataset,
    num_iter: int = 1000,
    outer_lr: float = 2e-2,
    num_init: int = 3,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    kdim = train_dataset.data.shape[-1]
    torch_val_data = torch.from_numpy(val_dataset.data).float()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_val_data = torch_val_data.to(device)

    best_in_sample_loss = np.inf
    best_A = None
    best_theta = None

    for init_idx in range(num_init):
        if seed is not None:
            torch.manual_seed(seed * 1009 + init_idx)
        model = AnalyticStructBiasModel(kdim, train_dataset.data).to(device)
        optimizer = torch.optim.RMSprop(model.hyper_parameters(), outer_lr, weight_decay=1e-4)

        for _ in range(num_iter):
            y_pred = model.forward(torch_val_data)
            AA = model.get_A()
            loss_reg = torch.trace(torch.sqrt(AA.T.mm(AA)))
            loss_reg += -torch.sum(torch.log(AA + 1e-6) * (AA + 1e-6), dim=-1).mean()
            loss = model.total_val_loss(y_pred, torch_val_data) + 1e-2 * loss_reg
            model.zero_grad()
            loss.backward()
            optimizer.step()

        A_best_idx = model.get_A().detach().cpu().numpy().argmax(axis=-1)
        A_curr = np.zeros((kdim, kdim), dtype=float)
        A_curr[np.arange(kdim), A_best_idx] = 1

        train_val_data = np.concatenate([train_dataset.data, val_dataset.data], axis=0)
        refit = AnalyticStructBiasModel(kdim, train_val_data, A_init=A_curr, A_init_scale=10.0)
        theta_curr = refit.forward(torch.zeros([1, kdim]))[0]
        loss_float = float(loss.detach().cpu().item())
        if loss_float < best_in_sample_loss:
            best_in_sample_loss = loss_float
            best_A = A_curr
            best_theta = theta_curr.detach().cpu().squeeze().numpy()

    if best_A is None or best_theta is None:
        raise RuntimeError("single-loop training did not produce a result")
    return best_A, best_theta


def train_one_model(
    method: str,
    datasets: tuple[GaussianDataset, GaussianDataset, GaussianDataset],
    seed: int,
    single_loop_iters: int,
    single_loop_inits: int,
) -> tuple[np.ndarray, np.ndarray]:
    train_dataset, val_dataset, _ = datasets
    if method == "no_share":
        return fit_no_share(train_dataset, val_dataset)
    if method == "oracle":
        return fit_oracle(train_dataset, val_dataset)
    if method == "brute_force":
        return fit_brute_force(train_dataset, val_dataset)
    if method == "single_loop":
        return fit_single_loop(
            train_dataset,
            val_dataset,
            num_iter=single_loop_iters,
            num_init=single_loop_inits,
            seed=seed,
        )
    raise ValueError(f"unknown method: {method}")


def evaluate_setting(
    method: str,
    kdim: int,
    a_rank: int,
    num_train: int,
    num_val: int,
    trials: int,
    single_loop_iters: int,
    single_loop_inits: int,
) -> np.ndarray:
    rows = []
    num_data = num_train + num_val
    for seed in range(trials):
        train_val_dataset = GaussianDataset(
            kdim=kdim,
            minmax_cluster_num=(a_rank, a_rank),
            num_samples=num_data,
            rand_seed=seed,
        )
        train_dataset = GaussianDataset(
            kdim=kdim,
            minmax_cluster_num=(a_rank, a_rank),
            num_samples=num_train,
            A=train_val_dataset.A,
            data=train_val_dataset.data[:num_train],
        )
        val_dataset = GaussianDataset(
            kdim=kdim,
            minmax_cluster_num=(a_rank, a_rank),
            num_samples=num_val,
            A=train_val_dataset.A,
            data=train_val_dataset.data[num_train:],
        )
        test_dataset = GaussianDataset(
            kdim=kdim,
            minmax_cluster_num=(a_rank, a_rank),
            num_samples=10000,
            A=train_dataset.A,
            rand_seed=seed,
        )

        A_hat, theta_hat = train_one_model(
            method,
            (train_dataset, val_dataset, test_dataset),
            seed=seed,
            single_loop_iters=single_loop_iters,
            single_loop_inits=single_loop_inits,
        )
        theta_gt = np.expand_dims(test_dataset.theta_gt, axis=0)
        theta_hat = np.expand_dims(theta_hat, axis=0)
        l2_loss = np.sum(np.mean(np.square(test_dataset.data - theta_hat), axis=0))
        mse = np.sum(np.square(theta_hat - theta_gt))
        pd = partition_distance(A_hat, test_dataset.A_gt)
        rows.append([l2_loss, mse, pd])
        print(f"{method:11s} seed={seed:03d} K={kdim:03d} rank={a_rank} train={num_train}: MSE={mse:.6f} PD={pd:.3f}")
    return np.asarray(rows, dtype=float)


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    x_label: str
    x_values: tuple[float | int, ...]
    methods: tuple[str, ...]
    settings: tuple[tuple[int, int, int, int], ...]  # kdim, a_rank, num_train, num_val


@dataclass(frozen=True)
class GenerationTask:
    key: tuple[int, int, int, int, str]
    path: Path
    method: str
    kdim: int
    a_rank: int
    num_train: int
    num_val: int
    trials: int
    single_loop_iters: int
    single_loop_inits: int
    torch_threads: int


def generate_result_file(task: GenerationTask) -> tuple[tuple[int, int, int, int, str], str]:
    if task.torch_threads > 0:
        torch.set_num_threads(task.torch_threads)
    arr = evaluate_setting(
        task.method,
        task.kdim,
        task.a_rank,
        task.num_train,
        task.num_val,
        trials=task.trials,
        single_loop_iters=task.single_loop_iters,
        single_loop_inits=task.single_loop_inits,
    )
    task.path.parent.mkdir(parents=True, exist_ok=True)
    np.save(task.path, arr)
    return task.key, str(task.path)


def experiment_specs() -> dict[str, ExperimentSpec]:
    return {
        "exp1": ExperimentSpec(
            name="exp1",
            x_label="# of dimensions (K)",
            x_values=(2, 3, 4, 5, 6),
            methods=("no_share", "oracle", "brute_force", "single_loop"),
            settings=tuple((k, 1, 30, 70) for k in (2, 3, 4, 5, 6)),
        ),
        "exp2": ExperimentSpec(
            name="exp2",
            x_label="% of training example (r)",
            x_values=tuple(t / 100 for t in range(10, 100, 10)),
            methods=("no_share", "oracle", "brute_force", "single_loop"),
            settings=tuple((5, 1, t, 100 - t) for t in range(10, 100, 10)),
        ),
        "exp3": ExperimentSpec(
            name="exp3",
            x_label=r"Rank($A_{\mathrm{gt}}$)",
            x_values=(1, 2, 3, 4, 5),
            methods=("no_share", "oracle", "brute_force", "single_loop"),
            settings=tuple((5, rank, 30, 70) for rank in range(1, 6)),
        ),
        "exp4": ExperimentSpec(
            name="exp4",
            x_label="# of dimensions (K)",
            x_values=(10, 30, 50, 70, 90),
            methods=("no_share", "oracle", "single_loop"),
            settings=tuple((k, 1, 30, 70) for k in (10, 30, 50, 70, 90)),
        ),
    }


def result_filename(method: str, kdim: int, a_rank: int, num_train: int, num_val: int) -> str:
    return f"{method}_k{kdim}_r{a_rank}_t{num_train}_v{num_val}.npy"


def load_or_generate(
    spec: ExperimentSpec,
    out_dir: Path,
    trials: int,
    force: bool,
    plot_only: bool,
    use_legacy_cache: bool,
    single_loop_iters: int,
    single_loop_inits: int,
    jobs: int,
    torch_threads: int,
) -> dict[tuple[int, int, int, int, str], np.ndarray]:
    raw_dir = out_dir / "raw" / spec.name
    raw_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[tuple[int, int, int, int, str], np.ndarray] = {}
    tasks: list[GenerationTask] = []

    for kdim, a_rank, num_train, num_val in spec.settings:
        for method in spec.methods:
            filename = result_filename(method, kdim, a_rank, num_train, num_val)
            path = raw_dir / filename
            legacy_path = LEGACY_ROOT / f"_results_{spec.name}" / filename
            key = (kdim, a_rank, num_train, num_val, method)

            if not force and path.exists():
                arr = np.load(path)
            elif not force and use_legacy_cache and legacy_path.exists():
                raw_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(legacy_path, path)
                arr = np.load(path)
            elif plot_only:
                raise FileNotFoundError(f"missing cached result for {spec.name}: {filename}")
            else:
                tasks.append(
                    GenerationTask(
                        key=key,
                        path=path,
                        method=method,
                        kdim=kdim,
                        a_rank=a_rank,
                        num_train=num_train,
                        num_val=num_val,
                        trials=trials,
                        single_loop_iters=single_loop_iters,
                        single_loop_inits=single_loop_inits,
                        torch_threads=torch_threads,
                    )
                )
                continue
            loaded[key] = arr

    if tasks:
        print(f"generating {len(tasks)} missing result files with jobs={jobs}")
    if tasks and jobs > 1:
        try:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                futures = [pool.submit(generate_result_file, task) for task in tasks]
                for future in as_completed(futures):
                    key, path = future.result()
                    loaded[key] = np.load(path)
        except (OSError, PermissionError) as exc:
            print(f"parallel workers are unavailable ({exc}); falling back to jobs=1")
            for task in tasks:
                key, path = generate_result_file(task)
                loaded[key] = np.load(path)
    else:
        for task in tasks:
            key, path = generate_result_file(task)
            loaded[key] = np.load(path)

    return loaded


def mean_and_ci(values: np.ndarray, metric_idx: int) -> tuple[float, float]:
    metric = values[:, metric_idx]
    mean = float(metric.mean())
    if len(metric) <= 1:
        return mean, 0.0
    ci = float(1.96 * metric.std(ddof=1) / np.sqrt(len(metric)))
    return mean, ci


def summarize_experiment(
    spec: ExperimentSpec,
    arrays: dict[tuple[int, int, int, int, str], np.ndarray],
) -> list[dict[str, float | int | str]]:
    rows: list[dict[str, float | int | str]] = []
    for x, (kdim, a_rank, num_train, num_val) in zip(spec.x_values, spec.settings):
        for method in spec.methods:
            arr = arrays[(kdim, a_rank, num_train, num_val, method)]
            mse_mean, mse_ci = mean_and_ci(arr, 1)
            pd_mean, pd_ci = mean_and_ci(arr, 2)
            rows.append(
                {
                    "experiment": spec.name,
                    "x": x,
                    "method": method,
                    "label": METHOD_LABELS[method],
                    "kdim": kdim,
                    "rank": a_rank,
                    "num_train": num_train,
                    "num_val": num_val,
                    "trials": len(arr),
                    "mse_mean": mse_mean,
                    "mse_ci95": mse_ci,
                    "pd_mean": pd_mean,
                    "pd_ci95": pd_ci,
                }
            )
    return rows


def write_summary_csv(rows: list[dict[str, float | int | str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "experiment",
        "x",
        "method",
        "label",
        "kdim",
        "rank",
        "num_train",
        "num_val",
        "trials",
        "mse_mean",
        "mse_ci95",
        "pd_mean",
        "pd_ci95",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def style_axes(ax: plt.Axes) -> None:
    ax.grid(True, color="#C9C9C9", linewidth=0.8, alpha=0.75)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.tick_params(axis="both", labelsize=9)


def plot_metric(
    ax: plt.Axes,
    x_values: tuple[float | int, ...],
    rows: list[dict[str, float | int | str]],
    methods: tuple[str, ...],
    metric: str,
) -> None:
    mean_key = f"{metric}_mean"
    ci_key = f"{metric}_ci95"
    for method in methods:
        method_rows = [r for r in rows if r["method"] == method]
        means = np.asarray([r[mean_key] for r in method_rows], dtype=float)
        cis = np.asarray([r[ci_key] for r in method_rows], dtype=float)
        style = METHOD_STYLES[method]
        marker = style["marker"]
        ax.plot(
            x_values,
            means,
            label=METHOD_LABELS[method],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=marker,
            markersize=4 if marker else 0,
            linewidth=1.4,
        )
        if np.any(cis > 0):
            ax.fill_between(x_values, means - cis, means + cis, color=style["color"], alpha=0.18, linewidth=0)


def plot_experiment_pair(spec: ExperimentSpec, rows: list[dict[str, float | int | str]], out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 240,
            "font.size": 10,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    plot_metric(axes[0], spec.x_values, rows, spec.methods, "mse")
    plot_metric(axes[1], spec.x_values, rows, spec.methods, "pd")
    axes[0].set_ylabel("MSE")
    axes[1].set_ylabel("Partition Distance")
    for ax in axes:
        ax.set_xlabel(spec.x_label)
        style_axes(ax)
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{spec.name}_mse_pd.png", bbox_inches="tight")
    plt.close(fig)


def plot_all_experiments(
    specs: dict[str, ExperimentSpec],
    summary_rows: list[dict[str, float | int | str]],
    out_dir: Path,
    selected: tuple[str, ...],
) -> None:
    fig, axes = plt.subplots(len(selected), 2, figsize=(7.8, 2.45 * len(selected)))
    if len(selected) == 1:
        axes = np.asarray([axes])
    for row_idx, exp_name in enumerate(selected):
        spec = specs[exp_name]
        rows = [r for r in summary_rows if r["experiment"] == exp_name]
        plot_metric(axes[row_idx, 0], spec.x_values, rows, spec.methods, "mse")
        plot_metric(axes[row_idx, 1], spec.x_values, rows, spec.methods, "pd")
        axes[row_idx, 0].set_ylabel("MSE")
        axes[row_idx, 1].set_ylabel("Partition Distance")
        axes[row_idx, 0].set_title(f"{exp_name}: MSE")
        axes[row_idx, 1].set_title(f"{exp_name}: PD")
        for ax in axes[row_idx]:
            ax.set_xlabel(spec.x_label)
            style_axes(ax)
            ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(out_dir / "Gaussian_exp_all.png", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Gaussian shared-means experiments and save figures.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="output directory")
    parser.add_argument("--trials", type=int, default=200, help="number of trials for newly generated results")
    parser.add_argument("--experiments", nargs="+", default=["exp1", "exp2", "exp3", "exp4"], choices=["exp1", "exp2", "exp3", "exp4"])
    parser.add_argument("--force", action="store_true", help="regenerate results even if cached .npy files exist")
    parser.add_argument("--plot-only", action="store_true", help="only plot from cached .npy files")
    parser.add_argument("--no-legacy-cache", action="store_true", help="do not copy existing _results_exp* files from the old project")
    parser.add_argument("--single-loop-iters", type=int, default=1000, help="iterations for Ours/single_loop when generating new results")
    parser.add_argument("--single-loop-inits", type=int, default=3, help="random initializations for Ours/single_loop")
    parser.add_argument("--jobs", type=int, default=1, help="parallel result files to generate")
    parser.add_argument("--torch-threads", type=int, default=1, help="CPU threads per worker for torch")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="fast preview preset: 20 trials, 200 single-loop iterations, 1 init",
    )
    args = parser.parse_args()
    if args.quick:
        args.trials = min(args.trials, 20)
        args.single_loop_iters = min(args.single_loop_iters, 200)
        args.single_loop_inits = min(args.single_loop_inits, 1)
        if args.jobs == 1:
            args.jobs = max(1, min(4, (os.cpu_count() or 2) - 1))
    return args


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = experiment_specs()
    selected = tuple(args.experiments)
    all_rows: list[dict[str, float | int | str]] = []

    for exp_name in selected:
        spec = specs[exp_name]
        print(f"\n=== {exp_name}: loading/generating results ===")
        arrays = load_or_generate(
            spec=spec,
            out_dir=out_dir,
            trials=args.trials,
            force=args.force,
            plot_only=args.plot_only,
            use_legacy_cache=not args.no_legacy_cache,
            single_loop_iters=args.single_loop_iters,
            single_loop_inits=args.single_loop_inits,
            jobs=args.jobs,
            torch_threads=args.torch_threads,
        )
        rows = summarize_experiment(spec, arrays)
        all_rows.extend(rows)
        plot_experiment_pair(spec, rows, out_dir)
        print(f"saved {out_dir / (exp_name + '_mse_pd.png')}")

    write_summary_csv(all_rows, out_dir / "summary.csv")
    plot_all_experiments(specs, all_rows, out_dir, selected)
    print(f"\nDone. Results saved in: {out_dir}")


if __name__ == "__main__":
    main()
