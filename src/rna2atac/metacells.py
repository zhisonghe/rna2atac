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

from rna2atac._matrix import Float64Array, as_csr_matrix, as_dataframe

WeightMethod = Literal["knn_diffusion", "topk_rbf", "gmm", "hard"]
SamplingMethod = Literal["core", "random"]


@dataclass
class MetacellResult:
    """Metacell assignments, AG2 conditioning slices, and soft-membership matrix `W`.

    Attributes:
        labels: Hard cluster ID per cell (`shape=(n_cells,)`).
        metacell_names: Ordered list of canonical metacell IDs (`mc_000`, `mc_001`, ...).
        conditioning_adatas: Mapping from metacell ID to raw-count `AnnData` slice
            (`<= MAX_CONDITIONING_CELLS` cells) ready for AG2 `cell_conditioning`.
        weights: Sparse row-stochastic soft-membership matrix `W` (`shape=(n_cells, n_metacells)`).
        centroids_pca: Mean PCA coordinate of each metacell (`shape=(n_metacells, n_pcs)`).
        metadata: Summary table with cell counts and total soft-weight mass per metacell.
        resolution_used: Leiden resolution chosen by binary search.
        weight_method: Soft-membership scheme used to compute `weights`.
    """

    labels: np.ndarray
    metacell_names: list[str]
    conditioning_adatas: dict[str, ad.AnnData]
    weights: sp.csr_matrix
    centroids_pca: Float64Array
    metadata: pd.DataFrame
    resolution_used: float
    weight_method: WeightMethod


def _merge_small_clusters(
    labels: np.ndarray,
    pca_coords: Float64Array,
    min_cells: int,
    connectivities: sp.spmatrix | None = None,
) -> np.ndarray:
    """Iteratively merge clusters smaller than `min_cells` into their strongest kNN neighbor cluster.

    Uses summed RNA kNN graph connectivity when available so rare subpopulations merge along
    the transcriptomic manifold rather than across lineage boundaries in Euclidean PCA space.
    """
    merged_labels = labels.astype(object).copy()
    conn_csr = connectivities.tocsr() if connectivities is not None else None

    while True:
        unique_labels, cluster_sizes = np.unique(merged_labels, return_counts=True)
        if len(unique_labels) <= 1 or int(np.min(cluster_sizes)) >= min_cells:
            break

        smallest_pos = int(np.argmin(cluster_sizes))
        smallest_label = unique_labels[smallest_pos]
        small_cell_idx = np.flatnonzero(merged_labels == smallest_label)

        best_target_label = None
        if conn_csr is not None:
            small_rows_conn = conn_csr[small_cell_idx]
            best_connectivity = 0.0
            for candidate_pos, candidate_label in enumerate(unique_labels):
                if candidate_pos == smallest_pos:
                    continue
                candidate_cell_idx = np.flatnonzero(merged_labels == candidate_label)
                edge_weight_sum = float(small_rows_conn[:, candidate_cell_idx].sum())
                if edge_weight_sum > best_connectivity:
                    best_connectivity = edge_weight_sum
                    best_target_label = candidate_label

        # Fallback for disconnected graph components: nearest cluster centroid in PCA space.
        if best_target_label is None:
            centroids = np.vstack(
                [pca_coords[merged_labels == lbl].mean(axis=0) for lbl in unique_labels]
            )
            centroid_dists = np.linalg.norm(centroids - centroids[smallest_pos], axis=1)
            centroid_dists[smallest_pos] = np.inf
            best_target_label = unique_labels[int(np.argmin(centroid_dists))]

        merged_labels[small_cell_idx] = best_target_label

    # Canonicalize names by descending cluster size (dynamic zero-padding if K >= 1000).
    unique_labels, cluster_sizes = np.unique(merged_labels, return_counts=True)
    size_order = np.argsort(-cluster_sizes)
    pad_width = max(3, len(str(len(size_order))))
    canonical_map = {
        unique_labels[idx]: f"mc_{rank:0{pad_width}d}" for rank, idx in enumerate(size_order)
    }
    return np.asarray([canonical_map[lbl] for lbl in merged_labels], dtype=object)


def _run_leiden_to_target_k(
    analysis_adata: ad.AnnData,
    target_k: int,
    *,
    min_cells: int = 15,
    random_state: int = 42,
    max_iters: int = 12,
) -> tuple[np.ndarray, float]:
    """Binary-search Leiden resolution on post-merge cluster count to approach `target_k`."""
    pca_coords: Float64Array = np.asarray(analysis_adata.obsm["X_pca"], dtype=np.float64)
    conn_graph = analysis_adata.obsp.get("connectivities")
    max_feasible_k = max(2, analysis_adata.n_obs // max(1, min_cells))
    effective_target_k = max(2, min(target_k, max_feasible_k))

    def _cluster_at_resolution(resolution: float) -> tuple[np.ndarray, int]:
        sc.tl.leiden(
            analysis_adata,
            resolution=resolution,
            key_added="_mc_leiden",
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=random_state,
        )
        raw_labels = analysis_adata.obs["_mc_leiden"].astype(str).to_numpy()
        merged = _merge_small_clusters(
            raw_labels,
            pca_coords=pca_coords,
            min_cells=min_cells,
            connectivities=conn_graph,
        )
        return merged, len(np.unique(merged))

    res_low, res_high = 0.05, 8.0
    # Expand the upper resolution bound dynamically if `res_high` still under-splits.
    best_labels, high_k = _cluster_at_resolution(res_high)
    best_resolution = res_high
    best_gap = abs(high_k - effective_target_k)
    while high_k < effective_target_k and res_high < 64.0:
        res_low = res_high
        res_high *= 2.0
        candidate_labels, high_k = _cluster_at_resolution(res_high)
        gap = abs(high_k - effective_target_k)
        if gap < best_gap:
            best_gap, best_labels, best_resolution = gap, candidate_labels, res_high

    for _ in range(max_iters):
        res_mid = 0.5 * (res_low + res_high)
        candidate_labels, mid_k = _cluster_at_resolution(res_mid)
        gap = abs(mid_k - effective_target_k)
        if gap < best_gap:
            best_gap, best_labels, best_resolution = gap, candidate_labels, res_mid
        if mid_k == effective_target_k:
            break
        if mid_k < effective_target_k:
            res_low = res_mid
        else:
            res_high = res_mid

    obs_df = as_dataframe(analysis_adata.obs)
    if "_mc_leiden" in obs_df.columns:
        analysis_adata.obs = obs_df.drop(columns=["_mc_leiden"])

    return best_labels, best_resolution


def _select_conditioning_cells(
    raw_counts_adata: ad.AnnData,
    labels: np.ndarray,
    metacell_names: list[str],
    pca_coords: Float64Array,
    centroids_pca: Float64Array,
    *,
    max_cells: int | None,
    sampling: SamplingMethod,
    enforce_ag2_limit: bool,
    seed: int,
) -> dict[str, ad.AnnData]:
    """Select raw-count conditioning cells per metacell (capped at 256 for AlphaGenome 2)."""
    cell_cap: int | None
    if max_cells is None:
        cell_cap = dna_client.MAX_CONDITIONING_CELLS if enforce_ag2_limit else None
    elif enforce_ag2_limit:
        cell_cap = min(max_cells, dna_client.MAX_CONDITIONING_CELLS)
    else:
        cell_cap = int(max_cells)

    if sampling == "random" and cell_cap is not None and enforce_ag2_limit:
        labeled_raw = raw_counts_adata.copy()
        labeled_raw.obs["_mc_label"] = labels
        return dict(
            gene_counts_condition.subsample(
                labeled_raw,
                n_cells=cell_cap,
                label_key="_mc_label",
                label_values=metacell_names,
                seed=seed,
                copy=True,
            )
        )

    rng = np.random.default_rng(seed)
    selected_slices: dict[str, ad.AnnData] = {}
    for mc_idx, mc_name in enumerate(metacell_names):
        member_indices = np.flatnonzero(labels == mc_name)
        if cell_cap is not None and len(member_indices) > cell_cap:
            if sampling == "random":
                chosen_indices = np.sort(rng.choice(member_indices, size=cell_cap, replace=False))
            else:
                # Core sampling selects cells closest to each cluster centroid in PCA space.
                dists_to_centroid = np.linalg.norm(
                    pca_coords[member_indices] - centroids_pca[mc_idx], axis=1
                )
                chosen_indices = np.sort(member_indices[np.argsort(dists_to_centroid)[:cell_cap]])
        else:
            chosen_indices = member_indices
        selected_slices[mc_name] = raw_counts_adata[chosen_indices].copy()
    return selected_slices


def _sparsify_and_normalize_rows(
    dense_weights: Float64Array,
    top_m: int | None,
) -> sp.csr_matrix:
    """Retain each cell's top-`m` metacell affinities, drop explicit zeros, and row-normalize."""
    nonneg_weights = np.maximum(np.asarray(dense_weights, dtype=np.float64), 0.0)
    n_cells, n_metacells = nonneg_weights.shape

    if top_m is not None and 0 < top_m < n_metacells:
        top_cols = np.argpartition(-nonneg_weights, kth=top_m - 1, axis=1)[:, :top_m]
        row_idx = np.repeat(np.arange(n_cells), top_m)
        col_idx = top_cols.ravel()
        sparse_weights = sp.csr_matrix(
            (nonneg_weights[row_idx, col_idx], (row_idx, col_idx)),
            shape=(n_cells, n_metacells),
        )
    else:
        sparse_weights = sp.csr_matrix(nonneg_weights)

    sparse_weights.eliminate_zeros()
    row_sums = np.asarray(sparse_weights.sum(axis=1)).ravel()
    zero_mass_rows = row_sums <= 0
    if np.any(zero_mass_rows):
        repaired = sparse_weights.toarray()
        repaired[zero_mass_rows] = 1.0 / n_metacells
        sparse_weights = sp.csr_matrix(repaired)
        row_sums = np.asarray(sparse_weights.sum(axis=1)).ravel()

    normalized = (sp.diags(1.0 / row_sums) @ sparse_weights).tocsr()
    normalized.eliminate_zeros()
    return normalized


def compute_soft_weights(
    analysis_adata: ad.AnnData,
    labels: np.ndarray,
    metacell_names: list[str],
    centroids_pca: Float64Array,
    *,
    method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    diffusion_alpha: float = 0.5,
    rbf_temperature: float = 1.0,
    random_state: int = 42,
) -> sp.csr_matrix:
    """Compute row-stochastic soft-membership weights `W` (`n_cells x n_metacells`).

    Args:
        analysis_adata: Preprocessed RNA AnnData containing `obsm["X_pca"]` and
            `obsp["connectivities"]`.
        labels: Hard metacell label per cell.
        metacell_names: Ordered canonical metacell names.
        centroids_pca: PCA centroids for each metacell (`shape=(n_metacells, n_pcs)`).
        method: Soft-assignment strategy:
            - `"knn_diffusion"`: Degree-normalized random walk `(1 - alpha) * I + alpha * P_conn`
              starting from hard cluster indicators.
            - `"topk_rbf"`: Per-metacell intra-cluster-scaled Gaussian kernel in PCA space.
            - `"gmm"`: Fixed-mean diagonal Gaussian posterior (QDA) anchored at `centroids_pca`
              so posterior column `j` always corresponds to metacell `j`.
            - `"hard"`: One-hot cluster indicator baseline.
        top_m: Maximum number of non-zero metacell weights retained per cell (`None` = dense).
        diffusion_steps: Number of random-walk steps for `"knn_diffusion"`.
        diffusion_alpha: Neighbor mixing weight in `[0, 1]` for `"knn_diffusion"`.
        rbf_temperature: Multiplicative bandwidth factor for `"topk_rbf"`.
        random_state: Reserved for API compatibility.

    Returns:
        Row-stochastic `scipy.sparse.csr_matrix` of shape `(n_cells, n_metacells)`.

    Raises:
        ValueError: If `method` is not recognized.
    """
    _ = random_state
    n_cells = analysis_adata.n_obs
    n_metacells = len(metacell_names)
    name_to_col = {name: col_idx for col_idx, name in enumerate(metacell_names)}
    label_col_idx = np.asarray([name_to_col[str(lbl)] for lbl in labels], dtype=np.int64)

    if method == "hard":
        return sp.csr_matrix(
            (np.ones(n_cells, dtype=np.float64), (np.arange(n_cells), label_col_idx)),
            shape=(n_cells, n_metacells),
        )

    pca_coords: Float64Array = np.asarray(analysis_adata.obsm["X_pca"], dtype=np.float64)

    if method == "knn_diffusion":
        conn_csr = as_csr_matrix(analysis_adata.obsp["connectivities"], dtype=np.float64)
        node_degrees = np.asarray(conn_csr.sum(axis=1)).ravel()
        inv_degrees = np.divide(
            1.0, node_degrees, out=np.zeros_like(node_degrees), where=node_degrees > 0
        )
        row_stochastic_conn = sp.diags(inv_degrees) @ conn_csr

        # Uniform self-retention across hubs and peripheral nodes.
        alpha = float(np.clip(diffusion_alpha, 0.0, 1.0))
        transition = (1.0 - alpha) * sp.eye(
            n_cells, format="csr", dtype=np.float64
        ) + alpha * row_stochastic_conn
        trans_row_sums = np.asarray(transition.sum(axis=1)).ravel()
        inv_trans_sums = np.divide(
            1.0, trans_row_sums, out=np.ones_like(trans_row_sums), where=trans_row_sums > 0
        )
        transition = sp.diags(inv_trans_sums) @ transition

        membership_probs = np.zeros((n_cells, n_metacells), dtype=np.float64)
        membership_probs[np.arange(n_cells), label_col_idx] = 1.0
        for _ in range(max(1, diffusion_steps)):
            membership_probs = transition @ membership_probs
        return _sparsify_and_normalize_rows(membership_probs, top_m=top_m)

    if method == "topk_rbf":
        squared_dists = (
            np.sum(pca_coords**2, axis=1, keepdims=True)
            + np.sum(centroids_pca**2, axis=1, keepdims=True).T
            - 2.0 * (pca_coords @ centroids_pca.T)
        )
        euclidean_dists = np.sqrt(np.maximum(squared_dists, 0.0))

        # Use each metacell's own intra-cluster spread (median member distance to centroid)
        # so distant unrelated lineages do not bleed mass into tight discrete clusters.
        intra_cluster_sigmas = np.zeros(n_metacells, dtype=np.float64)
        for mc_idx in range(n_metacells):
            member_idx = np.flatnonzero(label_col_idx == mc_idx)
            if member_idx.size >= 2:
                intra_cluster_sigmas[mc_idx] = float(np.median(euclidean_dists[member_idx, mc_idx]))
        positive_sigmas = intra_cluster_sigmas[intra_cluster_sigmas > 0]
        fallback_sigma = float(np.median(positive_sigmas)) if positive_sigmas.size > 0 else 1.0
        safe_sigmas = np.where(intra_cluster_sigmas > 1e-6, intra_cluster_sigmas, fallback_sigma)
        bandwidth = safe_sigmas[None, :] * max(rbf_temperature, 1e-3)

        logits = -0.5 * (euclidean_dists / bandwidth) ** 2
        logits -= logits.max(axis=1, keepdims=True)
        return _sparsify_and_normalize_rows(np.exp(logits), top_m=top_m)

    if method == "gmm":
        # Fixed-mean diagonal Gaussian posterior (QDA) anchored strictly at `centroids_pca`
        # so posterior column `j` cannot drift or swap away from AG2's `metacell_atac[j]`.
        n_dims = pca_coords.shape[1]
        reg_covar = 1e-3
        log_posteriors = np.zeros((n_cells, n_metacells), dtype=np.float64)
        global_variance = np.maximum(np.var(pca_coords, axis=0), reg_covar)

        for mc_idx in range(n_metacells):
            member_idx = np.flatnonzero(label_col_idx == mc_idx)
            cluster_prior = max(member_idx.size, 1) / float(n_cells)
            cluster_mean = centroids_pca[mc_idx]
            cluster_var = (
                np.var(pca_coords[member_idx], axis=0) + reg_covar
                if member_idx.size >= 3
                else global_variance + reg_covar
            )
            centered = pca_coords - cluster_mean[None, :]
            mahalanobis_sq = np.sum((centered**2) / cluster_var[None, :], axis=1)
            log_det = float(np.sum(np.log(cluster_var)))
            log_posteriors[:, mc_idx] = np.log(cluster_prior) - 0.5 * (
                n_dims * np.log(2.0 * np.pi) + log_det + mahalanobis_sq
            )

        log_posteriors -= log_posteriors.max(axis=1, keepdims=True)
        return _sparsify_and_normalize_rows(np.exp(log_posteriors), top_m=top_m)

    raise ValueError(f"Unknown weight_method={method!r}.")


def build_metacells(
    analysis_adata: ad.AnnData,
    raw_counts_adata: ad.AnnData,
    *,
    target_k: int = 20,
    max_cells_per_metacell: int | None = dna_client.MAX_CONDITIONING_CELLS,
    min_cells_per_metacell: int = 15,
    sampling: SamplingMethod = "core",
    weight_method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    rbf_temperature: float = 1.0,
    enforce_ag2_limit: bool = True,
    seed: int = 42,
) -> MetacellResult:
    """Cluster scRNA-seq into ~`target_k` metacells and compute soft membership matrix `W`."""
    labels, resolution_used = _run_leiden_to_target_k(
        analysis_adata,
        target_k=target_k,
        min_cells=min_cells_per_metacell,
        random_state=seed,
    )
    pca_coords: Float64Array = np.asarray(analysis_adata.obsm["X_pca"], dtype=np.float64)
    metacell_names = sorted(np.unique(labels).tolist())
    centroids_pca = np.vstack([pca_coords[labels == name].mean(axis=0) for name in metacell_names])

    conditioning_adatas = _select_conditioning_cells(
        raw_counts_adata=raw_counts_adata,
        labels=labels,
        metacell_names=metacell_names,
        pca_coords=pca_coords,
        centroids_pca=centroids_pca,
        max_cells=max_cells_per_metacell,
        sampling=sampling,
        enforce_ag2_limit=enforce_ag2_limit,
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

    total_mass_per_metacell = np.asarray(weights.sum(axis=0)).ravel()
    summary_rows = [
        {
            "metacell_id": mc_name,
            "n_cells_total": int(np.sum(labels == mc_name)),
            "n_cells_conditioning": int(conditioning_adatas[mc_name].n_obs),
            "total_soft_weight_mass": float(total_mass_per_metacell[mc_idx]),
        }
        for mc_idx, mc_name in enumerate(metacell_names)
    ]

    return MetacellResult(
        labels=labels.astype(str),
        metacell_names=metacell_names,
        conditioning_adatas=conditioning_adatas,
        weights=weights,
        centroids_pca=centroids_pca,
        metadata=pd.DataFrame(summary_rows).set_index("metacell_id"),
        resolution_used=resolution_used,
        weight_method=weight_method,
    )
