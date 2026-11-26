"""Weighted-kNN diffusion denoising for sparse scATAC-seq (CellMapper / HNOCA-tools style).

Follows the modular neighborhood-search -> graph-kernel -> row-stochastic transition
matrix M -> multi-step diffusion (M^t @ X) paradigm used in `quadbio/cellmapper` and
`devsystemslab/HNOCA-tools`, strictly using the ATAC modality alone (zero RNA leakage).
"""

from __future__ import annotations

from typing import Literal

import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

KernelType = Literal["gaussian", "jaccard"]


def compute_atac_lsi_embedding(
    atac: ad.AnnData,
    *,
    n_components: int = 30,
    drop_first_component: bool = True,
    depth_corr_threshold: float = 0.7,
    min_cells_per_peak: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Compute a standard Signac/ArchR TF-IDF + TruncatedSVD (LSI) embedding from ATAC alone."""
    x = atac.X.tocsr().astype(np.float64) if sp.issparse(atac.X) else sp.csr_matrix(atac.X, dtype=np.float64)
    n_cells = x.shape[0]
    col_nnz = np.asarray((x > 0).sum(axis=0)).ravel()
    keep = np.flatnonzero(col_nnz >= min(min_cells_per_peak, max(1, n_cells // 20)))
    if keep.size < 5:
        keep = np.arange(x.shape[1])
    x = x[:, keep]

    row_sums = np.asarray(x.sum(axis=1)).ravel()
    inv_row = np.divide(1.0, row_sums, out=np.zeros_like(row_sums, dtype=np.float64), where=row_sums > 0)
    tf = sp.diags(inv_row) @ x
    df = np.asarray((x > 0).sum(axis=0)).ravel()
    idf = np.log1p(n_cells / np.maximum(df, 1.0))
    tfidf = tf @ sp.diags(idf * 1e4)
    tfidf.data = np.log1p(np.maximum(tfidf.data, 0.0))

    k_svd = min(n_components + (1 if drop_first_component else 0), n_cells - 2, tfidf.shape[1] - 1)
    k_svd = max(2, k_svd)
    svd = TruncatedSVD(n_components=k_svd, random_state=seed)
    lsi = svd.fit_transform(tfidf)

    # Drop LSI component 1 if strongly correlated with sequencing depth; otherwise cap at n_components.
    if drop_first_component and lsi.shape[1] > 2 and np.std(row_sums) > 1e-8:
        corr = abs(float(np.corrcoef(lsi[:, 0], np.log1p(row_sums))[0, 1]))
        if corr >= depth_corr_threshold:
            lsi = lsi[:, 1:]
    lsi = lsi[:, :n_components]

    norms = np.linalg.norm(lsi, axis=1, keepdims=True)
    return lsi / np.maximum(norms, 1e-9)


def build_wknn_transition_matrix(
    embedding: np.ndarray,
    *,
    k: int = 30,
    kernel: KernelType = "gaussian",
    ka: int | None = None,
    metric: str = "cosine",
    symmetric: bool = True,
    include_self: bool = True,
) -> sp.csr_matrix:
    """Construct a row-stochastic weighted kNN transition matrix M (N x N).

    Args:
      embedding: Cell embedding matrix (N x D), e.g., ATAC LSI coordinates.
      k: Number of nearest neighbors per cell (excluding self).
      kernel:
        - `"gaussian"`: Adaptive local-bandwidth Gaussian kernel
          `exp(-(d / sigma_i)^2)` where `sigma_i` is the distance to the `ka`-th
          nearest neighbor (MAGIC / CellMapper style).
        - `"jaccard"`: Shared-nearest-neighbor (SNN) Jaccard overlap kernel with self
          included in neighborhoods (Seurat / HNOCA-tools / CellMapper style).
      ka: Adaptive bandwidth neighbor rank for `"gaussian"` (defaults to `max(3, k // 3)`).
      metric: Distance metric for neighbor search (`"cosine"` or `"euclidean"`).
      symmetric: Symmetrize affinity matrix `0.5 * (W + W.T)` before row normalization.
      include_self: Ensure each cell has non-zero self-transition weight.
    """
    emb = np.asarray(embedding, dtype=np.float64)
    n = emb.shape[0]
    k_eff = min(max(2, k), n - 1)

    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric=metric).fit(emb)
    dists, indices = nn.kneighbors(emb)

    # Explicitly exclude self by index (safe even when duplicate embeddings exist).
    nbr_idx = np.empty((n, k_eff), dtype=np.int64)
    nbr_dist = np.empty((n, k_eff), dtype=np.float64)
    for i in range(n):
        row_i = indices[i]
        row_d = dists[i]
        not_self = row_i != i
        if np.sum(not_self) >= k_eff:
            nbr_idx[i] = row_i[not_self][:k_eff]
            nbr_dist[i] = np.maximum(row_d[not_self][:k_eff], 0.0)
        else:
            nbr_idx[i] = row_i[1 : k_eff + 1]
            nbr_dist[i] = np.maximum(row_d[1 : k_eff + 1], 0.0)

    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    cols = nbr_idx.ravel()

    if kernel == "gaussian":
        ka_eff = min(k_eff - 1, max(1, (ka if ka is not None else max(3, k_eff // 3)) - 1))
        sigma = np.maximum(nbr_dist[:, ka_eff : ka_eff + 1], 1e-6)
        weights = np.exp(-((nbr_dist / sigma) ** 2)).ravel()
        w_mat = sp.csr_matrix((weights, (rows, cols)), shape=(n, n), dtype=np.float64)
        self_weight = 1.0
    elif kernel == "jaccard":
        # Include self in each cell's (k_eff + 1)-neighborhood so mutual neighbors share >= 2 nodes.
        adj = sp.csr_matrix((np.ones(rows.size, dtype=np.float64), (rows, cols)), shape=(n, n))
        adj = (adj + sp.eye(n, format="csr", dtype=np.float64)).tocsr()
        shared = (adj @ adj.T).tocsr()
        union_mask = ((adj + adj.T) > 0).astype(np.float64).tocsr()
        inter = shared.multiply(union_mask).tocoo()
        k_plus_1 = float(k_eff + 1)
        jacc = inter.data / np.maximum(2.0 * k_plus_1 - inter.data, 1.0)
        w_mat = sp.csr_matrix((jacc, (inter.row, inter.col)), shape=(n, n), dtype=np.float64)
        # Diagonal of Jaccard(N(i), N(i)) is naturally 1.0; optionally keep or drop self below.
        self_weight = None
    else:
        raise ValueError(f"Unsupported kernel={kernel!r}. Use 'gaussian' or 'jaccard'.")

    if symmetric:
        w_mat = 0.5 * (w_mat + w_mat.T)

    if include_self:
        if self_weight is not None:
            w_mat = w_mat.tolil()
            w_mat.setdiag(self_weight)
            w_mat = w_mat.tocsr()
    else:
        w_mat = w_mat.tolil()
        w_mat.setdiag(0.0)
        w_mat = w_mat.tocsr()
        w_mat.eliminate_zeros()

    row_sums = np.asarray(w_mat.sum(axis=1)).ravel()
    inv = np.where(row_sums > 0, 1.0 / row_sums, 0.0)
    return (sp.diags(inv) @ w_mat).tocsr()


def diffuse_matrix(
    transition: sp.csr_matrix,
    x: np.ndarray | sp.spmatrix,
    *,
    n_steps: int = 2,
) -> np.ndarray:
    """Apply `n_steps` of diffusion `M^t @ X` via repeated sparse matrix multiplication."""
    arr = x.toarray().astype(np.float64) if sp.issparse(x) else np.asarray(x, dtype=np.float64)
    if n_steps <= 0:
        return arr.astype(np.float32)
    cur = arr
    for _ in range(int(n_steps)):
        cur = transition @ cur
    return cur.astype(np.float32)


def denoise_atac_wknn(
    atac: ad.AnnData,
    *,
    lsi_source_atac: ad.AnnData | None = None,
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

    Library-size normalizes cell counts prior to diffusion (`library_norm=True`) so deeper-
    sequenced cells do not dominate neighborhood averages. Uses `lsi_source_atac` totals when
    provided, otherwise `atac` totals. Strictly ATAC-only (zero RNA leakage).
    """
    src = lsi_source_atac if lsi_source_atac is not None else atac
    if src.n_obs != atac.n_obs or not np.array_equal(src.obs_names.to_numpy(), atac.obs_names.to_numpy()):
        src = src[atac.obs_names].copy()

    lsi = compute_atac_lsi_embedding(
        src,
        n_components=n_lsi,
        drop_first_component=drop_first_lsi,
        seed=seed,
    )
    trans = build_wknn_transition_matrix(
        lsi,
        k=k,
        kernel=kernel,
        ka=ka,
        metric="cosine",
        symmetric=True,
        include_self=True,
    )

    x_in = atac.X.tocsr().astype(np.float64) if sp.issparse(atac.X) else np.asarray(atac.X, dtype=np.float64)
    if library_norm:
        totals = np.asarray(src.X.sum(axis=1)).ravel().astype(np.float64)
        scale = np.divide(target_sum, totals, out=np.zeros_like(totals, dtype=np.float64), where=totals > 0)
        x_in = sp.diags(scale) @ x_in if sp.issparse(x_in) else x_in * scale[:, None]

    denoised_x = diffuse_matrix(trans, x_in, n_steps=n_steps)

    out = ad.AnnData(X=denoised_x, obs=atac.obs.copy(), var=atac.var.copy())
    out.layers["raw"] = atac.X.copy()
    out.obsm["X_atac_lsi"] = lsi.astype(np.float32)
    out.obsp["wknn_transition"] = trans.astype(np.float32)
    out.uns["wknn_denoise"] = {
        "k": int(k),
        "n_steps": int(n_steps),
        "kernel": str(kernel),
        "ka": ka,
        "n_lsi": int(lsi.shape[1]),
        "library_norm": bool(library_norm),
        "used_external_lsi_source": lsi_source_atac is not None,
    }
    return out
