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


def _merge_small_clusters(
    labels: np.ndarray,
    pca: np.ndarray,
    min_cells: int,
    connectivities: sp.spmatrix | None = None,
) -> np.ndarray:
    """Iteratively merge clusters smaller than `min_cells` into their strongest kNN neighbor cluster.

    Uses summed RNA kNN graph connectivity when available (respecting manifold topology and
    avoiding cross-lineage Euclidean merges), falling back to nearest PCA centroid only for
    disconnected components.
    """
    labels = labels.astype(object).copy()
    conn = connectivities.tocsr() if connectivities is not None else None

    while True:
        uniq, counts = np.unique(labels, return_counts=True)
        if len(uniq) <= 1 or int(counts.min()) >= min_cells:
            break
        smallest_idx = int(np.argmin(counts))
        smallest_label = uniq[smallest_idx]
        small_mask = np.flatnonzero(labels == smallest_label)

        target_label = None
        if conn is not None:
            sub_conn = conn[small_mask]
            best_score = 0.0
            for u_idx, u in enumerate(uniq):
                if u_idx == smallest_idx:
                    continue
                other_mask = np.flatnonzero(labels == u)
                # Normalized mean connectivity per cell pair edge weight.
                score = float(sub_conn[:, other_mask].sum())
                if score > best_score:
                    best_score = score
                    target_label = u

        if target_label is None:
            centroids = np.vstack([pca[labels == u].mean(axis=0) for u in uniq])
            dists = np.linalg.norm(centroids - centroids[smallest_idx], axis=1)
            dists[smallest_idx] = np.inf
            target_label = uniq[int(np.argmin(dists))]

        labels[small_mask] = target_label

    # Canonicalize names: mc_000, mc_001, ... ordered by descending size (dynamic width if K >= 1000).
    uniq, counts = np.unique(labels, return_counts=True)
    order = np.argsort(-counts)
    width = max(3, len(str(len(order))))
    remap = {uniq[idx]: f"mc_{rank:0{width}d}" for rank, idx in enumerate(order)}
    return np.asarray([remap[v] for v in labels], dtype=object)


def _run_leiden_to_target_k(
    analysis_adata: ad.AnnData,
    target_k: int,
    *,
    min_cells: int = 15,
    random_state: int = 42,
    max_iters: int = 12,
) -> tuple[np.ndarray, float]:
    """Binary-search Leiden resolution on post-merge cluster count to approach `target_k`."""
    pca = np.asarray(analysis_adata.obsm["X_pca"], dtype=np.float64)
    conn = analysis_adata.obsp.get("connectivities")
    max_feasible_k = max(2, analysis_adata.n_obs // max(1, min_cells))
    eff_target = max(2, min(target_k, max_feasible_k))

    def _eval_res(res: float) -> tuple[np.ndarray, int]:
        sc.tl.leiden(
            analysis_adata,
            resolution=res,
            key_added="_mc_leiden",
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=random_state,
        )
        raw = analysis_adata.obs["_mc_leiden"].astype(str).to_numpy()
        merged = _merge_small_clusters(raw, pca=pca, min_cells=min_cells, connectivities=conn)
        return merged, len(np.unique(merged))

    lo, hi = 0.05, 8.0
    # Expand upper bound dynamically if `hi` still yields fewer than `eff_target` clusters.
    best_labels, k_hi = _eval_res(hi)
    best_res = hi
    best_diff = abs(k_hi - eff_target)
    while k_hi < eff_target and hi < 64.0:
        lo = hi
        hi *= 2.0
        lbl, k_hi = _eval_res(hi)
        diff = abs(k_hi - eff_target)
        if diff < best_diff:
            best_diff, best_labels, best_res = diff, lbl, hi

    for _ in range(max_iters):
        mid = 0.5 * (lo + hi)
        merged, k = _eval_res(mid)
        diff = abs(k - eff_target)
        if diff < best_diff:
            best_diff = diff
            best_labels = merged
            best_res = mid
        if k == eff_target:
            break
        if k < eff_target:
            lo = mid
        else:
            hi = mid

    # Clean up temporary working column.
    if "_mc_leiden" in analysis_adata.obs.columns:
        del analysis_adata.obs["_mc_leiden"]

    return best_labels, best_res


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
    """Keep top-m entries per cell (if set), drop explicit zeros, and row-normalize to sum to 1."""
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    n_cells, k = w.shape
    if top_m is not None and 0 < top_m < k:
        top_idx = np.argpartition(-w, kth=top_m - 1, axis=1)[:, :top_m]
        rows = np.repeat(np.arange(n_cells), top_m)
        cols = top_idx.ravel()
        vals = w[rows, cols]
        sparse_w = sp.csr_matrix((vals, (rows, cols)), shape=(n_cells, k))
    else:
        sparse_w = sp.csr_matrix(w)

    sparse_w.eliminate_zeros()
    row_sums = np.asarray(sparse_w.sum(axis=1)).ravel()
    zero_rows = row_sums <= 0
    if np.any(zero_rows):
        dense = sparse_w.toarray()
        dense[zero_rows] = 1.0 / k
        sparse_w = sp.csr_matrix(dense)
        row_sums = np.asarray(sparse_w.sum(axis=1)).ravel()

    inv = sp.diags(1.0 / row_sums)
    out = (inv @ sparse_w).tocsr()
    out.eliminate_zeros()
    return out


def compute_soft_weights(
    analysis_adata: ad.AnnData,
    labels: np.ndarray,
    metacell_names: list[str],
    centroids_pca: np.ndarray,
    *,
    method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    diffusion_alpha: float = 0.5,
    rbf_temperature: float = 1.0,
    random_state: int = 42,
) -> sp.csr_matrix:
    """Compute row-stochastic soft-membership weights W (N_cells x K_metacells).

    Supported methods:
      - `knn_diffusion`: Degree-normalized random walk `(1 - alpha) * I + alpha * P_conn`
        on the RNA kNN graph starting from cluster indicators.
      - `topk_rbf`: Intra-cluster-scaled Gaussian kernel over metacell centroids in PCA space
        (uses each metacell's own intra-cluster spread `sigma_k`, preventing cross-lineage bleed).
      - `gmm`: Fixed-mean diagonal Gaussian posterior `P(k | x_i)` anchored strictly at
        `centroids_pca` with per-cluster empirical diagonal covariances (no EM centroid drift).
      - `hard`: One-hot cluster assignment baseline.
    """
    _ = random_state  # kept for API compatibility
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
        deg = np.asarray(conn.sum(axis=1)).ravel()
        inv_deg = np.where(deg > 0, 1.0 / deg, 0.0)
        p_conn = sp.diags(inv_deg) @ conn
        # Uniform self-retention regardless of node degree.
        alpha = float(np.clip(diffusion_alpha, 0.0, 1.0))
        trans = (1.0 - alpha) * sp.eye(n_cells, format="csr", dtype=np.float64) + alpha * p_conn
        row_sums = np.asarray(trans.sum(axis=1)).ravel()
        trans = sp.diags(np.where(row_sums > 0, 1.0 / row_sums, 1.0)) @ trans

        prob = np.zeros((n_cells, k), dtype=np.float64)
        prob[np.arange(n_cells), label_idx] = 1.0
        for _ in range(max(1, diffusion_steps)):
            prob = trans @ prob
        return _sparsify_and_normalize_rows(prob, top_m=top_m)

    if method == "topk_rbf":
        dists_sq = (
            np.sum(pca**2, axis=1, keepdims=True)
            + np.sum(centroids_pca**2, axis=1, keepdims=True).T
            - 2.0 * (pca @ centroids_pca.T)
        )
        dists_sq = np.maximum(dists_sq, 0.0)
        dists = np.sqrt(dists_sq)

        # Per-metacell intra-cluster spread (median distance of cluster members to own centroid).
        cluster_sigmas = np.zeros(k, dtype=np.float64)
        for j in range(k):
            members = np.flatnonzero(label_idx == j)
            if members.size >= 2:
                cluster_sigmas[j] = float(np.median(dists[members, j]))
        global_fallback = float(np.median(cluster_sigmas[cluster_sigmas > 0])) if np.any(cluster_sigmas > 0) else 1.0
        cluster_sigmas = np.where(cluster_sigmas > 1e-6, cluster_sigmas, global_fallback)
        sigma = cluster_sigmas[None, :] * max(rbf_temperature, 1e-3)

        logits = -0.5 * (dists / sigma) ** 2
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return _sparsify_and_normalize_rows(probs, top_m=top_m)

    if method == "gmm":
        # Fixed-mean diagonal Gaussian posterior (QDA) strictly anchored to Leiden centroids
        # so posterior column j ALWAYS corresponds to metacell j's AG2 prediction.
        d = pca.shape[1]
        reg_covar = 1e-3
        log_probs = np.zeros((n_cells, k), dtype=np.float64)
        global_var = np.maximum(np.var(pca, axis=0), reg_covar)
        for j in range(k):
            members = np.flatnonzero(label_idx == j)
            prior = max(members.size, 1) / float(n_cells)
            mu = centroids_pca[j]
            if members.size >= 3:
                var = np.var(pca[members], axis=0) + reg_covar
            else:
                var = global_var + reg_covar
            diff = pca - mu[None, :]
            quad = np.sum((diff**2) / var[None, :], axis=1)
            log_det = float(np.sum(np.log(var)))
            log_probs[:, j] = np.log(prior) - 0.5 * (d * np.log(2.0 * np.pi) + log_det + quad)

        log_probs -= log_probs.max(axis=1, keepdims=True)
        probs = np.exp(log_probs)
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
    labels, res_used = _run_leiden_to_target_k(
        analysis_adata,
        target_k=target_k,
        min_cells=min_cells_per_metacell,
        random_state=seed,
    )
    pca = np.asarray(analysis_adata.obsm["X_pca"], dtype=np.float64)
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

    col_mass = np.asarray(weights.sum(axis=0)).ravel()
    meta_rows = []
    for k_idx, mc_name in enumerate(metacell_names):
        n_total = int(np.sum(labels == mc_name))
        n_cond = int(conditioning_adatas[mc_name].n_obs)
        meta_rows.append(
            {
                "metacell_id": mc_name,
                "n_cells_total": n_total,
                "n_cells_conditioning": n_cond,
                "total_soft_weight_mass": float(col_mass[k_idx]),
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
