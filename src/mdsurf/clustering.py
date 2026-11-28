"""Separate the two monolayers and group molecules outside them"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.neighbors import sort_graph_by_row_values


def _periodic_tree(points: np.ndarray, box: np.ndarray) -> cKDTree:
    """Use minimum-image distances in XY but ordinary distances in Z"""
    wrapped = np.asarray(points, dtype=float).copy()
    wrapped[:, :2] = np.mod(wrapped[:, :2], box[:2])
    return cKDTree(wrapped, boxsize=[float(box[0]), float(box[1]), 0.0])


def classify_frame(
    positions: np.ndarray,
    box: np.ndarray,
    eps: float,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign molecules to the upper/lower layer and its largest cluster

    The mean COM height separates the two sides. Clusters are then fitted
    independently on each side; Z is not periodic
    """
    n = len(positions)
    if positions.shape != (n, 3) or n == 0:
        raise ValueError("positions must have shape (N, 3) with N > 0")
    side = (positions[:, 2] >= positions[:, 2].mean()).astype(np.int8)
    labels = np.full(n, -1, dtype=np.int32)
    inlier = np.zeros(n, dtype=bool)

    for value in (0, 1):
        indices = np.flatnonzero(side == value)
        if len(indices) < min_samples:
            continue
        tree = _periodic_tree(positions[indices], box)
        distances = tree.sparse_distance_matrix(tree, eps, output_type="coo_matrix").tocsr()
        distances = sort_graph_by_row_values(distances, warn_when_not_sorted=False)
        local_labels = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed").fit_predict(
            distances
        )
        labels[indices] = local_labels
        cluster_ids, counts = np.unique(local_labels[local_labels >= 0], return_counts=True)
        if len(cluster_ids):
            # In a tie, use the smaller cluster label
            main_label = cluster_ids[np.argmax(counts)]
            inlier[indices] = local_labels == main_label
    return side, labels, inlier


def cluster_aggregates(
    positions: np.ndarray,
    box: np.ndarray,
    off_layer: np.ndarray,
    cutoff: float,
    min_micelle_size: int,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Group off-layer molecules by periodic 3D COM distance

    IDs restart each frame and follow topology order. Molecules in either
    monolayer keep ID -1
    """
    n = len(positions)
    if positions.shape != (n, 3) or off_layer.shape != (n,):
        raise ValueError("positions and off_layer mask have incompatible shapes")
    aggregate_id = np.full(n, -1, dtype=np.int32)
    kind = np.full(n, "", dtype="<U12")
    indices = np.flatnonzero(off_layer)
    if not len(indices):
        return aggregate_id, kind, []
    # Off-layer aggregates can cross the Z edge, unlike the two layer clusters
    points = np.mod(positions[indices], box)
    pairs = cKDTree(points, boxsize=box).query_pairs(cutoff, output_type="ndarray")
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
