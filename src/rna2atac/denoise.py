"""Weighted-kNN diffusion denoising for sparse scATAC-seq (CellMapper / HNOCA-tools style).

Implements the modular neighborhood-search -> graph-kernel -> row-stochastic transition
matrix `M` -> multi-step diffusion (`M^t @ X`) workflow used in `quadbio/cellmapper` and
`devsystemslab/HNOCA-tools`, strictly using the ATAC modality alone (zero RNA leakage).
"""

from __future__ import annotations

import warnings
from typing import Any, Literal

import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from rna2atac._matrix import (
    Float32Array,
    Float64Array,
    as_csr_matrix,
    as_dataframe,
    as_dense_float64,
    l2_normalize_rows,
)

KernelType = Literal["gaussian", "jaccard"]


def compute_atac_lsi_embedding(
    atac: ad.AnnData,
    *,
    n_components: int = 30,
    drop_first_component: bool = True,
    depth_corr_threshold: float = 0.7,
    min_cells_per_peak: int = 5,
    seed: int = 42,
) -> Float64Array:
    """Compute a standard Signac/ArchR TF-IDF + TruncatedSVD (LSI) embedding from ATAC alone.

    Args:
        atac: Measured scATAC `AnnData`.
        n_components: Maximum number of LSI dimensions to return.
        drop_first_component: If `True`, drop LSI component 1 when its correlation with
            log library size exceeds `depth_corr_threshold`.
        depth_corr_threshold: Absolute Pearson correlation cutoff for dropping LSI-1.
        min_cells_per_peak: Minimum cells in which a peak must be open to enter TF-IDF.
        seed: Random seed for `TruncatedSVD`.

    Returns:
        L2-normalized LSI embedding array of shape `(n_cells, <= n_components)`.
    """
    count_matrix = as_csr_matrix(atac.X, dtype=np.float64)
    n_cells = count_matrix.shape[0]
    full_cell_depths = np.asarray(count_matrix.sum(axis=1)).ravel()
    cells_per_peak = np.asarray((count_matrix > 0).sum(axis=0)).ravel()
    kept_peaks = np.flatnonzero(cells_per_peak >= min(min_cells_per_peak, max(1, n_cells // 20)))
    if kept_peaks.size < 5:
        kept_peaks = np.arange(count_matrix.shape[1])
    count_matrix = count_matrix[:, kept_peaks]

    # Log-TF-IDF (Signac formulation: log1p(TF * IDF * 1e4)).
    cell_depths = np.asarray(count_matrix.sum(axis=1)).ravel()
    inv_depths = np.divide(
        1.0, cell_depths, out=np.zeros_like(cell_depths, dtype=np.float64), where=cell_depths > 0
    )
    term_freq = sp.diags(inv_depths) @ count_matrix
    doc_freq = np.asarray((count_matrix > 0).sum(axis=0)).ravel()
    inv_doc_freq = np.log1p(n_cells / np.maximum(doc_freq, 1.0))
    tfidf_matrix = term_freq @ sp.diags(inv_doc_freq * 1e4)
    tfidf_matrix.data = np.log1p(np.maximum(tfidf_matrix.data, 0.0))

    max_rank = min(n_cells - 1, tfidf_matrix.shape[1] - 1)
    if max_rank < 1:
        raise ValueError(
            f"Need at least 2 cells and 2 peaks for ATAC LSI embedding, got shape "
            f"{tfidf_matrix.shape}."
        )
    n_svd_components = max(
        1,
        min(
            n_components + (1 if drop_first_component else 0),
            max_rank,
        ),
    )
    svd = TruncatedSVD(n_components=n_svd_components, random_state=seed)
    lsi_coords = np.asarray(svd.fit_transform(tfidf_matrix), dtype=np.float64)

    # Remove sequencing-depth-driven LSI component 1 if strongly correlated with full-library depth.
    if drop_first_component and lsi_coords.shape[1] > 2 and np.std(full_cell_depths) > 1e-8:
        depth_corr = abs(float(np.corrcoef(lsi_coords[:, 0], np.log1p(full_cell_depths))[0, 1]))
        if depth_corr >= depth_corr_threshold:
            lsi_coords = lsi_coords[:, 1:]

    return l2_normalize_rows(lsi_coords[:, :n_components])


def build_wknn_transition_matrix(
    embedding: Float64Array,
    *,
    k: int = 30,
    kernel: KernelType = "gaussian",
    ka: int | None = None,
    metric: str = "cosine",
    symmetric: bool = True,
    include_self: bool = True,
) -> sp.csr_matrix:
    """Construct a row-stochastic weighted kNN transition matrix `M` (`n_cells x n_cells`).

    Args:
        embedding: Cell latent representation (e.g., ATAC LSI coordinates).
        k: Number of nearest neighbors per cell (excluding self).
        kernel:
            - `"gaussian"`: Adaptive local-bandwidth Gaussian kernel
              `exp(-(d / sigma_i)^2)` where `sigma_i` is the distance to the `ka`-th
              nearest neighbor (MAGIC / CellMapper style).
            - `"jaccard"`: Self-inclusive shared-nearest-neighbor (SNN) Jaccard overlap
              kernel (Seurat / HNOCA-tools / CellMapper style).
        ka: Adaptive bandwidth rank for `"gaussian"` (defaults to `max(3, k // 3)`).
        metric: Distance metric for neighbor search (`"cosine"` or `"euclidean"`).
        symmetric: Symmetrize affinity matrix `0.5 * (W + W.T)` prior to row normalization.
        include_self: Retain self-transition weight on the diagonal.

    Returns:
        Row-stochastic `scipy.sparse.csr_matrix` of shape `(n_cells, n_cells)`.

    Raises:
        ValueError: If `kernel` is unsupported.
    """
    coords = np.asarray(embedding, dtype=np.float64)
    n_cells = coords.shape[0]
    if n_cells < 2:
        raise ValueError(f"Need at least 2 cells to build a kNN transition matrix, got {n_cells}.")
    effective_k = min(max(2, k), n_cells - 1)

    nn_model = NearestNeighbors(n_neighbors=effective_k + 1, metric=metric).fit(coords)
    raw_dists, raw_indices = nn_model.kneighbors(coords)

    # Explicitly filter out self by index so duplicate cell coordinates never drop a true neighbor.
    neighbor_indices = np.empty((n_cells, effective_k), dtype=np.int64)
    neighbor_dists = np.empty((n_cells, effective_k), dtype=np.float64)
    for cell_idx in range(n_cells):
        row_idx = raw_indices[cell_idx]
        row_dist = raw_dists[cell_idx]
        not_self_mask = row_idx != cell_idx
        if int(np.sum(not_self_mask)) >= effective_k:
            neighbor_indices[cell_idx] = row_idx[not_self_mask][:effective_k]
            neighbor_dists[cell_idx] = np.maximum(row_dist[not_self_mask][:effective_k], 0.0)
        else:
            neighbor_indices[cell_idx] = row_idx[1 : effective_k + 1]
            neighbor_dists[cell_idx] = np.maximum(row_dist[1 : effective_k + 1], 0.0)

    row_coords = np.repeat(np.arange(n_cells, dtype=np.int64), effective_k)
    col_coords = neighbor_indices.ravel()

    self_weight: float | None
    if kernel == "gaussian":
        bandwidth_rank = min(
            effective_k - 1, max(1, (ka if ka is not None else max(3, effective_k // 3)) - 1)
        )
        local_sigma = np.maximum(neighbor_dists[:, bandwidth_rank : bandwidth_rank + 1], 1e-6)
        gaussian_weights = np.exp(-((neighbor_dists / local_sigma) ** 2)).ravel()
        affinity_matrix = sp.csr_matrix(
            (gaussian_weights, (row_coords, col_coords)), shape=(n_cells, n_cells), dtype=np.float64
        )
        self_weight = 1.0
    elif kernel == "jaccard":
        # Include self in every cell's neighborhood so mutual neighbors always share >= 2 nodes.
        neighbor_adj = sp.csr_matrix(
            (np.ones(row_coords.size, dtype=np.float64), (row_coords, col_coords)),
            shape=(n_cells, n_cells),
        )
        neighbor_adj = (neighbor_adj + sp.eye(n_cells, format="csr", dtype=np.float64)).tocsr()
        shared_counts = (neighbor_adj @ neighbor_adj.T).tocsr()
        candidate_edges = ((neighbor_adj + neighbor_adj.T) > 0).astype(np.float64).tocsr()
        shared_edges = shared_counts.multiply(candidate_edges).tocoo()
        neighborhood_size = float(effective_k + 1)
        jaccard_weights = shared_edges.data / np.maximum(
            2.0 * neighborhood_size - shared_edges.data, 1.0
        )
        affinity_matrix = sp.csr_matrix(
            (jaccard_weights, (shared_edges.row, shared_edges.col)),
            shape=(n_cells, n_cells),
            dtype=np.float64,
        )
        # Diagonal of Jaccard(N(i), N(i)) is naturally 1.0.
        self_weight = None
    else:
        raise ValueError(f"Unsupported kernel={kernel!r}. Use 'gaussian' or 'jaccard'.")

    if symmetric:
        affinity_matrix = 0.5 * (affinity_matrix + affinity_matrix.T)

    if include_self:
        if self_weight is not None:
            affinity_lil = affinity_matrix.tolil()
            affinity_lil.setdiag(self_weight)
            affinity_matrix = affinity_lil.tocsr()
    else:
        affinity_lil = affinity_matrix.tolil()
        affinity_lil.setdiag(0.0)
        affinity_matrix = affinity_lil.tocsr()
        affinity_matrix.eliminate_zeros()

    row_sums = np.asarray(affinity_matrix.sum(axis=1)).ravel()
    inv_row_sums = np.divide(
        1.0, row_sums, out=np.zeros_like(row_sums, dtype=np.float64), where=row_sums > 0
    )
    return (sp.diags(inv_row_sums) @ affinity_matrix).tocsr()


def diffuse_matrix(
    transition: sp.csr_matrix,
    matrix: Any,
    *,
    n_steps: int = 2,
) -> Float32Array:
    """Apply `n_steps` of Markov diffusion (`M^t @ X`) via repeated sparse matmuls."""
    current = as_dense_float64(matrix)
    if n_steps <= 0:
        return current.astype(np.float32)
    for _ in range(int(n_steps)):
        current = np.asarray(transition @ current, dtype=np.float64)
    return current.astype(np.float32)


def denoise_atac_wknn(
    atac: ad.AnnData,
    *,
    lsi_source_atac: ad.AnnData | None = None,
    batch_key: str | None = None,
    k: int = 30,
    n_steps: int = 2,
    kernel: KernelType = "gaussian",
    ka: int | None = None,
    n_lsi: int = 30,
    drop_first_lsi: bool = True,
    library_norm: bool = True,
    target_sum: float = 1e4,
    seed: int = 42,
) -> ad.AnnData:
    """Smooth and denoise sparse measured scATAC-seq using ATAC-only weighted-kNN diffusion.

    Library-size normalizes counts prior to diffusion (`library_norm=True`) so sequencing
    depth does not bias neighbor averages. Strictly uses measured ATAC alone (zero RNA leakage).

    When `batch_key` is provided and contains multiple batches/samples, builds an independent
    LSI neighborhood graph and transition matrix strictly **within each sample**, assembling a
    block-diagonal `wknn_transition` matrix so zero cross-sample smoothing occurs before
    downstream integration.

    Args:
        atac: Target scATAC `AnnData` (e.g., ENCODE cCRE counts) to denoise.
        lsi_source_atac: Optional broader scATAC `AnnData` (e.g., full genome-wide peak matrix)
            used to build a higher-SNR ATAC LSI neighborhood graph and library totals.
        batch_key: Optional `.obs` column identifying independent ATAC samples/batches.
        k: Number of nearest neighbors in the ATAC LSI graph.
        n_steps: Number of diffusion steps `t` in `M^t @ X`.
        kernel: `"gaussian"` or `"jaccard"`.
        ka: Adaptive bandwidth rank for `"gaussian"`.
        n_lsi: Number of LSI components for building the ATAC graph.
        drop_first_lsi: Whether to drop depth-correlated LSI component 1.
        library_norm: Normalize each cell to `target_sum` before diffusing.
        target_sum: Library normalization target sum.
        seed: Random seed for LSI.

    Returns:
        Denoised `AnnData` with smoothed accessibility in `.X`, original matrix in
        `.layers["raw"]`, LSI coordinates in `.obsm["X_atac_lsi"]`, and transition matrix
        in `.obsp["wknn_transition"]`.
    """
    lsi_source = lsi_source_atac if lsi_source_atac is not None else atac
    if lsi_source.n_obs != atac.n_obs or not np.array_equal(
        lsi_source.obs_names.to_numpy(), atac.obs_names.to_numpy()
    ):
        lsi_source = lsi_source[atac.obs_names].copy()

    obs_df = as_dataframe(atac.obs)
    if batch_key is not None and batch_key in obs_df.columns:
        batch_vals = obs_df[batch_key].astype(str).to_numpy()
        unique_batches = list(dict.fromkeys(batch_vals.tolist()))
        if len(unique_batches) >= 2:
            n_cells, n_feats = atac.shape
            denoised_all = np.zeros((n_cells, n_feats), dtype=np.float32)
            lsi_blocks: list[tuple[np.ndarray, np.ndarray]] = []
            row_parts: list[np.ndarray] = []
            col_parts: list[np.ndarray] = []
            data_parts: list[np.ndarray] = []

            for batch_idx, batch_name in enumerate(unique_batches):
                cell_idx = np.flatnonzero(batch_vals == batch_name)
                if cell_idx.size < 2:
                    warnings.warn(
                        f"Batch {batch_name!r} has only {cell_idx.size} cell; keeping identity "
                        "transition (no denoising) for this singleton batch.",
                        UserWarning,
                        stacklevel=2,
                    )
                    raw_sub = as_dense_float64(atac[cell_idx].X)
                    if library_norm:
                        tot_sub = float(as_csr_matrix(lsi_source[cell_idx].X).sum())
                        if tot_sub > 0:
                            raw_sub = (raw_sub / tot_sub) * target_sum
                    denoised_all[cell_idx] = raw_sub.astype(np.float32)
                    lsi_blocks.append((cell_idx, np.zeros((cell_idx.size, 1), dtype=np.float32)))
                    row_parts.append(cell_idx.astype(np.int64))
                    col_parts.append(cell_idx.astype(np.int64))
                    data_parts.append(np.ones(cell_idx.size, dtype=np.float64))
                    continue
                sub_atac = atac[cell_idx].copy()
                sub_lsi = lsi_source[cell_idx].copy()
                sub_denoised = denoise_atac_wknn(
                    sub_atac,
                    lsi_source_atac=sub_lsi,
                    batch_key=None,
                    k=k,
                    n_steps=n_steps,
                    kernel=kernel,
                    ka=ka,
                    n_lsi=n_lsi,
                    drop_first_lsi=drop_first_lsi,
                    library_norm=library_norm,
                    target_sum=target_sum,
                    seed=seed + batch_idx,
                )
                denoised_all[cell_idx] = np.asarray(sub_denoised.X, dtype=np.float32)
                lsi_blocks.append(
                    (cell_idx, np.asarray(sub_denoised.obsm["X_atac_lsi"], dtype=np.float32))
                )
                sub_trans = as_csr_matrix(sub_denoised.obsp["wknn_transition"]).tocoo()
                row_parts.append(cell_idx[sub_trans.row])
                col_parts.append(cell_idx[sub_trans.col])
                data_parts.append(sub_trans.data.astype(np.float32))

            min_lsi_dim = min(block.shape[1] for _, block in lsi_blocks)
            lsi_all = np.zeros((n_cells, min_lsi_dim), dtype=np.float32)
            for cell_idx, block in lsi_blocks:
                lsi_all[cell_idx] = block[:, :min_lsi_dim]

            block_transition = sp.csr_matrix(
                (
                    np.concatenate(data_parts),
                    (np.concatenate(row_parts), np.concatenate(col_parts)),
                ),
                shape=(n_cells, n_cells),
                dtype=np.float32,
            )
            denoised_adata = ad.AnnData(
                X=denoised_all,
                obs=obs_df.copy(),
                var=as_dataframe(atac.var).copy(),
            )
            denoised_adata.layers["raw"] = as_csr_matrix(atac.X, copy=True)
            denoised_adata.obsm["X_atac_lsi"] = lsi_all
            denoised_adata.obsp["wknn_transition"] = block_transition
            denoised_adata.uns["wknn_denoise"] = {
                "k": int(k),
                "n_steps": int(n_steps),
                "kernel": str(kernel),
                "ka": ka,
                "n_lsi": int(min_lsi_dim),
                "library_norm": bool(library_norm),
                "used_external_lsi_source": lsi_source_atac is not None,
                "batch_key": str(batch_key),
                "n_batches": int(len(unique_batches)),
            }
            return denoised_adata

    atac_lsi = compute_atac_lsi_embedding(
        lsi_source,
        n_components=n_lsi,
        drop_first_component=drop_first_lsi,
        seed=seed,
    )
    transition = build_wknn_transition_matrix(
        atac_lsi,
        k=k,
        kernel=kernel,
        ka=ka,
        metric="cosine",
        symmetric=True,
        include_self=True,
    )

    input_matrix = as_csr_matrix(atac.X, dtype=np.float64)
    if library_norm:
        source_csr = as_csr_matrix(lsi_source.X, dtype=np.float64)
        total_counts = np.asarray(source_csr.sum(axis=1)).ravel()
        scale_factors = np.divide(
            target_sum,
            total_counts,
            out=np.zeros_like(total_counts, dtype=np.float64),
            where=total_counts > 0,
        )
        input_matrix = (sp.diags(scale_factors) @ input_matrix).tocsr()

    denoised_values = diffuse_matrix(transition, input_matrix, n_steps=n_steps)

    denoised_adata = ad.AnnData(
        X=denoised_values,
        obs=as_dataframe(atac.obs).copy(),
        var=as_dataframe(atac.var).copy(),
    )
    denoised_adata.layers["raw"] = as_csr_matrix(atac.X, copy=True)
    denoised_adata.obsm["X_atac_lsi"] = atac_lsi.astype(np.float32)
    denoised_adata.obsp["wknn_transition"] = transition.astype(np.float32)
    denoised_adata.uns["wknn_denoise"] = {
        "k": int(k),
        "n_steps": int(n_steps),
        "kernel": str(kernel),
        "ka": ka,
        "n_lsi": int(atac_lsi.shape[1]),
        "library_norm": bool(library_norm),
        "used_external_lsi_source": lsi_source_atac is not None,
    }
    return denoised_adata
