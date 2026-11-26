"""High-resolution clustering metacells and soft-membership weight computation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from alphagenome.models.v2 import dna_client, gene_counts_condition
from sklearn.mixture import GaussianMixture

WeightMethod = Literal["knn_diffusion", "topk_rbf", "gmm", "hard"]
SamplingMethod = Literal["core", "random"]


@dataclass
class MetacellResult:
    """Metacell assignments, AG2 conditioning slices, and soft-membership matrix W."""

    labels: np.ndarray  # shape (N,), string metacell IDs
    metacell_names: list[str]  # length K, ordered
    conditioning_adatas: dict[str, ad.AnnData]  # each <= MAX_CONDITIONING_CELLS
    weights: sp.csr_matrix  # shape (N, K), row-stochastic soft membership W
    centroids_pca: np.ndarray  # shape (K, D)
    metadata: pd.DataFrame  # length K summary per metacell
    resolution_used: float
    weight_method: WeightMethod


def _run_leiden_to_target_k(
    analysis_adata: ad.AnnData,
    target_k: int,
    *,
    random_state: int = 42,
    max_iters: int = 12,
) -> tuple[np.ndarray, float]:
    """Binary-search Leiden resolution to approach `target_k` clusters."""
    target_k = max(2, min(target_k, analysis_adata.n_obs // 2))
    lo, hi = 0.05, 12.0
    best_labels: np.ndarray | None = None
    best_res = 1.0
    best_diff = 10**9

    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        sc.tl.leiden(
            analysis_adata,
            resolution=mid,
            key_added="_mc_leiden",
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=random_state,
        )
        labels = analysis_adata.obs["_mc_leiden"].astype(str).to_numpy()
        k = len(np.unique(labels))
        diff = abs(k - target_k)
        if diff < best_diff:
            best_diff = diff
            best_labels = labels
            best_res = mid
        if k == target_k:
            break
        if k < target_k:
            lo = mid
        else:
            hi = mid

    assert best_labels is not None
    return best_labels, best_res


def _merge_small_clusters(
    labels: np.ndarray,
    pca: np.ndarray,
    min_cells: int,
) -> np.ndarray:
    """Iteratively merge clusters smaller than `min_cells` into their nearest centroid."""
    labels = labels.astype(object).copy()
    while True:
        uniq, counts = np.unique(labels, return_counts=True)
        if len(uniq) <= 1 or int(counts.min()) >= min_cells:
            break
        smallest_idx = int(np.argmin(counts))
        smallest_label = uniq[smallest_idx]

        centroids = np.vstack([pca[labels == u].mean(axis=0) for u in uniq])
        dists = np.linalg.norm(centroids - centroids[smallest_idx], axis=1)
        dists[smallest_idx] = np.inf
        nearest_label = uniq[int(np.argmin(dists))]
        labels[labels == smallest_label] = nearest_label

    # Canonicalize names: mc_000, mc_001, ... ordered by descending size.
    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    remap = {uniq[idx]: f"mc_{rank:03d}" for rank, idx in enumerate(order)}
    return np.asarray([remap[v] for v in labels], dtype=object)


def _select_conditioning_cells(
    raw_adata: ad.AnnData,
    labels: np.ndarray,
    metacell_names: list[str],
    pca: np.ndarray,
    centroids: np.ndarray,
    *,
    max_cells: int,
    sampling: SamplingMethod,
    seed: int,
) -> dict[str, ad.AnnData]:
    """Select <= `max_cells` representative raw-count cells per metacell for AG2."""
    cap = min(max_cells, dna_client.MAX_CONDITIONING_CELLS)
    if sampling == "random":
        tmp = raw_adata.copy()
        tmp.obs["_mc_label"] = labels
        return gene_counts_condition.subsample(
            tmp,
            n_cells=cap,
            label_key="_mc_label",
            label_values=metacell_names,
            seed=seed,
            copy=True,
        )

    # Core sampling: pick cells closest to cluster centroid in PCA space.
    result: dict[str, ad.AnnData] = {}
    for k_idx, mc_name in enumerate(metacell_names):
        member_idx = np.flatnonzero(labels == mc_name)
        if len(member_idx) > cap:
            dists = np.linalg.norm(pca[member_idx] - centroids[k_idx], axis=1)
            chosen = np.sort(member_idx[np.argsort(dists)[:cap]])
        else:
            chosen = member_idx
        result[mc_name] = raw_adata[chosen].copy()
    return result


def _sparsify_and_normalize_rows(weights: np.ndarray, top_m: int | None) -> sp.csr_matrix:
    """Keep top-m entries per cell (if set) and row-normalize to sum to 1."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    n_cells, k = w.shape
    if top_m is not None and 0 < top_m < k:
        # Mask out everything outside top_m per row.
        top_idx = np.argpartition(-w, kth=top_m - 1, axis=1)[:, :top_m]
        rows = np.repeat(np.arange(n_cells), top_m)
        cols = top_idx.ravel()
        vals = w[rows, cols]
        sparse_w = sp.csr_matrix((vals, (rows, cols)), shape=(n_cells, k))
    else:
        sparse_w = sp.csr_matrix(w)

    row_sums = np.asarray(sparse_w.sum(axis=1)).ravel()
    zero_rows = row_sums <= 0
    if np.any(zero_rows):
        # Uniform fallback only for degenerate zero-mass rows.
        dense = sparse_w.toarray()
        dense[zero_rows] = 1.0 / k
        sparse_w = sp.csr_matrix(dense)
        row_sums = np.asarray(sparse_w.sum(axis=1)).ravel()

    inv = sp.diags(1.0 / row_sums)
    return (inv @ sparse_w).tocsr()


def compute_soft_weights(
    analysis_adata: ad.AnnData,
    labels: np.ndarray,
    metacell_names: list[str],
    centroids_pca: np.ndarray,
    *,
    method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    rbf_temperature: float = 1.0,
    random_state: int = 42,
) -> sp.csr_matrix:
    """Compute row-stochastic soft-membership weights W (N_cells x K_metacells).

    Supported methods:
      - `knn_diffusion`: Random walk / label propagation on the RNA kNN graph
        starting from cluster indicators (respects curved manifolds & trajectories).
      - `topk_rbf`: Adaptive-bandwidth Gaussian kernel over metacell centroids in PCA space.
      - `gmm`: Diagonal-covariance GMM posterior P(k | x_i) initialized at Leiden centroids.
      - `hard`: One-hot cluster assignment baseline.
    """
    n_cells = analysis_adata.n_obs
    k = len(metacell_names)
    name_to_idx = {name: i for i, name in enumerate(metacell_names)}
    label_idx = np.asarray([name_to_idx[v] for v in labels], dtype=np.int64)

    if method == "hard":
        return sp.csr_matrix(
            (np.ones(n_cells, dtype=np.float64), (np.arange(n_cells), label_idx)),
            shape=(n_cells, k),
        )

    pca = np.asarray(analysis_adata.obsm["X_pca"], dtype=np.float64)

    if method == "knn_diffusion":
        conn = analysis_adata.obsp["connectivities"].tocsr().astype(np.float64)
        # Add self-loop so a cell retains affinity to its own state.
        trans = conn + sp.eye(n_cells, format="csr", dtype=np.float64)
        row_sums = np.asarray(trans.sum(axis=1)).ravel()
        row_sums[row_sums == 0] = 1.0
        trans = sp.diags(1.0 / row_sums) @ trans

        prob = np.zeros((n_cells, k), dtype=np.float64)
        prob[np.arange(n_cells), label_idx] = 1.0
        for _ in range(max(1, diffusion_steps)):
            prob = trans @ prob
        return _sparsify_and_normalize_rows(prob, top_m=top_m)

    if method == "topk_rbf":
        # Squared Euclidean distances to each metacell centroid: (N, K).
        dists_sq = (
            np.sum(pca**2, axis=1, keepdims=True)
            + np.sum(centroids_pca**2, axis=1, keepdims=True).T
            - 2.0 * (pca @ centroids_pca.T)
        )
        dists_sq = np.maximum(dists_sq, 0.0)
        dists = np.sqrt(dists_sq)

        # Adaptive local scale per cell = distance to its m-th nearest centroid.
        m_scale = min(max(2, top_m or 4), k)
        sorted_d = np.partition(dists, kth=m_scale - 1, axis=1)
        sigma = np.maximum(sorted_d[:, m_scale - 1 : m_scale], 1e-6) * max(rbf_temperature, 1e-3)
        logits = -0.5 * (dists / sigma) ** 2
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return _sparsify_and_normalize_rows(probs, top_m=top_m)

    if method == "gmm":
        means_init = centroids_pca
        weights_init = np.bincount(label_idx, minlength=k).astype(np.float64)
        weights_init /= weights_init.sum()
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            means_init=means_init,
            weights_init=weights_init,
            reg_covar=1e-4,
            max_iter=50,
            random_state=random_state,
        )
        gmm.fit(pca)
        probs = gmm.predict_proba(pca)
        return _sparsify_and_normalize_rows(probs, top_m=top_m)

    raise ValueError(f"Unknown weight_method={method!r}.")


def build_metacells(
    analysis_adata: ad.AnnData,
    raw_counts_adata: ad.AnnData,
    *,
    target_k: int = 20,
    max_cells_per_metacell: int = dna_client.MAX_CONDITIONING_CELLS,
    min_cells_per_metacell: int = 15,
    sampling: SamplingMethod = "core",
    weight_method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    rbf_temperature: float = 1.0,
    seed: int = 42,
) -> MetacellResult:
    """Cluster scRNA-seq into ~`target_k` metacells and compute soft membership matrix W."""
    raw_labels, res_used = _run_leiden_to_target_k(
        analysis_adata, target_k=target_k, random_state=seed
    )
    pca = np.asarray(analysis_adata.obsm["X_pca"], dtype=np.float64)
    labels = _merge_small_clusters(raw_labels, pca=pca, min_cells=min_cells_per_metacell)

    metacell_names = sorted(np.unique(labels).tolist())
    centroids_pca = np.vstack([pca[labels == name].mean(axis=0) for name in metacell_names])

    conditioning_adatas = _select_conditioning_cells(
        raw_adata=raw_counts_adata,
        labels=labels,
        metacell_names=metacell_names,
        pca=pca,
        centroids=centroids_pca,
        max_cells=max_cells_per_metacell,
        sampling=sampling,
        seed=seed,
    )

    weights = compute_soft_weights(
        analysis_adata=analysis_adata,
        labels=labels,
        metacell_names=metacell_names,
        centroids_pca=centroids_pca,
        method=weight_method,
        top_m=top_m,
        diffusion_steps=diffusion_steps,
        rbf_temperature=rbf_temperature,
        random_state=seed,
    )

    meta_rows = []
    for mc_name in metacell_names:
        n_total = int(np.sum(labels == mc_name))
        n_cond = int(conditioning_adatas[mc_name].n_obs)
        meta_rows.append(
            {
                "metacell_id": mc_name,
                "n_cells_total": n_total,
                "n_cells_conditioning": n_cond,
                "mean_soft_weight_mass": float(weights[:, metacell_names.index(mc_name)].sum()),
            }
        )

    return MetacellResult(
        labels=labels.astype(str),
        metacell_names=metacell_names,
        conditioning_adatas=conditioning_adatas,
        weights=weights,
        centroids_pca=centroids_pca,
        metadata=pd.DataFrame(meta_rows).set_index("metacell_id"),
        resolution_used=res_used,
        weight_method=weight_method,
    )
