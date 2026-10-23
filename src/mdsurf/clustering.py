"""Sparse XY-periodic layer clustering and off-layer COM aggregates."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.neighbors import sort_graph_by_row_values


def _tree(points_nm: np.ndarray, box_nm: np.ndarray) -> cKDTree:
    """Periodic in XY only; a zero boxsize leaves Z nonperiodic."""
    wrapped = np.asarray(points_nm, dtype=float).copy()
    wrapped[:, :2] = np.mod(wrapped[:, :2], box_nm[:2])
    return cKDTree(wrapped, boxsize=[float(box_nm[0]), float(box_nm[1]), 0.0])


def classify_frame(
    positions_nm: np.ndarray,
    box_nm: np.ndarray,
    eps_nm: float,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return side (1 upper), local DBSCAN labels, and main-cluster mask.

    This intentionally divides at the frame's mean COM height, as in the
    notebook. DBSCAN is run independently on each half. Z is not periodic.
    """
    n = len(positions_nm)
    if n == 0 or positions_nm.shape != (n, 3):
        raise ValueError("positions must have shape (N, 3) with N > 0")
    if not np.all(np.isfinite(positions_nm)):
        raise ValueError("center-of-mass positions contain non-finite values")
    side = (positions_nm[:, 2] >= positions_nm[:, 2].mean()).astype(np.int8)
    labels = np.full(n, -1, dtype=np.int32)
    inlier = np.zeros(n, dtype=bool)

    for value in (0, 1):
        indices = np.flatnonzero(side == value)
        if len(indices) < min_samples:
            continue
        tree = _tree(positions_nm[indices], box_nm)
        distances = tree.sparse_distance_matrix(tree, eps_nm, output_type="coo_matrix").tocsr()
        distances = sort_graph_by_row_values(distances, warn_when_not_sorted=False)
        local_labels = DBSCAN(eps=eps_nm, min_samples=min_samples, metric="precomputed").fit_predict(
            distances
        )
        labels[indices] = local_labels
        cluster_ids, counts = np.unique(local_labels[local_labels >= 0], return_counts=True)
        if len(cluster_ids):
            # np.unique sorts IDs; argmax thus breaks equal-sized ties consistently.
            main_label = cluster_ids[np.argmax(counts)]
            inlier[indices] = local_labels == main_label
    return side, labels, inlier


def cluster_aggregates(
    positions_nm: np.ndarray,
    box_nm: np.ndarray,
    off_layer: np.ndarray,
    cutoff_nm: float,
    min_micelle_size: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Connected COM components among off-layer molecules, across both Z halves.

    Aggregate IDs are local to a frame and ordered by smallest topology index.
    Layer molecules retain ID -1 and an empty kind string.
    """
    n = len(positions_nm)
    if positions_nm.shape != (n, 3) or off_layer.shape != (n,):
        raise ValueError("positions and off_layer mask have incompatible shapes")
    if not np.all(np.isfinite(positions_nm)):
        raise ValueError("center-of-mass positions contain non-finite values")
    if not np.isfinite(cutoff_nm) or cutoff_nm <= 0 or min_micelle_size < 2:
        raise ValueError("aggregate cutoff must be positive and min_micelle_size at least 2")
    aggregate_id = np.full(n, -1, dtype=np.int32)
    kind = np.full(n, "", dtype="<U12")
    indices = np.flatnonzero(off_layer)
    if not len(indices):
        return aggregate_id, kind, []
    pairs = _tree(positions_nm[indices], box_nm).query_pairs(cutoff_nm, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(2 * len(pairs), dtype=np.int8),
         (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
        shape=(len(indices), len(indices)),
    ).tocsr()
    _, labels = connected_components(graph, directed=False)
    components = [indices[labels == label] for label in np.unique(labels)]
    components.sort(key=lambda members: int(members[0]))
    for component_id, members in enumerate(components):
        aggregate_id[members] = component_id
        category = (
            "monomer" if len(members) == 1 else
            "micelle" if len(members) >= min_micelle_size else "subaggregate"
        )
        kind[members] = category
    return aggregate_id, kind, components
