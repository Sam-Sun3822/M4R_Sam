"""Partition-distance utilities shared by the convolution experiments."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def labels_to_one_hot(labels: np.ndarray, num_clusters: int | None = None) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("labels_to_one_hot expects a 1D label array")
    if labels.size == 0:
        return np.zeros((0, 0), dtype=float)
    if np.any(labels < 0):
        raise ValueError("partition labels must be non-negative")

    n_clusters = int(labels.max()) + 1 if num_clusters is None else int(num_clusters)
    if n_clusters <= int(labels.max()):
        raise ValueError("num_clusters must be larger than every label value")

    A = np.zeros((labels.size, n_clusters), dtype=float)
    A[np.arange(labels.size), labels] = 1.0
    return A


def adj_to_set(A: np.ndarray) -> list[set[int]]:
    """Match the original exp PD helper: rows are objects, columns are clusters."""
    A = np.asarray(A)
    if A.ndim == 1:
        A = labels_to_one_hot(A)
    if A.ndim != 2:
        raise ValueError("partition input must be a 2D assignment matrix or a 1D label array")

    _, num_cluster = A.shape
    cluster_all = np.argmax(A, axis=1)
    all_sets = [set() for _ in range(num_cluster)]
    for obj_idx, cluster_idx in enumerate(cluster_all):
        all_sets[int(cluster_idx)].add(int(obj_idx))
    return all_sets


def partition_distance(A1: np.ndarray, A2: np.ndarray) -> int:
    """Original exp PD: n minus the best Hungarian-matched cluster overlap."""
    A1 = np.asarray(A1)
    A2 = np.asarray(A2)
    if len(A1) != len(A2):
        raise ValueError("partition_distance inputs must have the same number of rows")

    S1 = adj_to_set(A1)
    S2 = adj_to_set(A2)
    cost = np.zeros((len(S1), len(S2)), dtype=float)
    for j in range(len(S1)):
        for k in range(len(S2)):
            cost[j, k] = -len(S1[j] & S2[k])
    row_ind, col_ind = linear_sum_assignment(cost)
    return int(len(A1) + cost[row_ind, col_ind].sum())


def partition_distance_from_labels(
    labels_pred: np.ndarray,
    labels_gt: np.ndarray,
    num_pred_clusters: int | None = None,
    num_gt_clusters: int | None = None,
) -> int:
    A_pred = labels_to_one_hot(labels_pred, num_pred_clusters)
    A_gt = labels_to_one_hot(labels_gt, num_gt_clusters)
    return partition_distance(A_pred, A_gt)
