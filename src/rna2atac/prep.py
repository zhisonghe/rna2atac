"""Preprocessing and AlphaGenome 2 conditioning validation for human scRNA-seq."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from alphagenome.models.v2 import gene_counts_condition


@dataclass
class PreparedRNA:
    """Pair of AnnData views: analysis view (PCA/kNN) and AG2-ready raw counts."""

    analysis_adata: ad.AnnData
    raw_counts_adata: ad.AnnData


def _extract_raw_csr(adata: ad.AnnData, counts_layer: str | None) -> sp.csr_matrix:
    """Extract raw positive integer UMI counts as a clean CSR int32 matrix."""
    x = adata.layers[counts_layer] if counts_layer is not None else adata.X
    csr = x.tocsr().copy() if sp.issparse(x) else sp.csr_matrix(x)

    if not np.issubdtype(csr.dtype, np.integer):
        if csr.nnz > 0 and not np.allclose(csr.data, np.round(csr.data), atol=1e-4):
            raise ValueError(
                "AlphaGenome 2 cell_conditioning requires raw integer UMI counts, "
                "but non-integer values were found. Pass `counts_layer` pointing to raw counts."
            )
        csr.data = np.round(csr.data).astype(np.int32)
    else:
        csr.data = csr.data.astype(np.int32, copy=False)

    if csr.nnz > 0 and np.any(csr.data < 0):
        raise ValueError("Negative counts detected; raw UMI counts must be non-negative.")

    csr.eliminate_zeros()
    return csr


def _resolve_ensembl_ids(
    adata: ad.AnnData, gene_id_col: str | None = None
) -> tuple[list[str], np.ndarray]:
    """Return cleaned unique valid human Ensembl IDs and column indices to keep."""
    raw_ids = (
        adata.var[gene_id_col].astype(str).tolist()
        if gene_id_col is not None
        else adata.var_names.astype(str).tolist()
    )

    seen: set[str] = set()
    kept_ids: list[str] = []
    kept_indices: list[int] = []
    n_duplicates = 0
    for idx, gid in enumerate(raw_ids):
        cleaned = gene_counts_condition.clean_gene_id(gid)
        if not gene_counts_condition.is_valid_ensembl_id(cleaned):
            continue
        if cleaned in seen:
            n_duplicates += 1
            continue
        seen.add(cleaned)
        kept_ids.append(cleaned)
        kept_indices.append(idx)

    if n_duplicates > 0:
        warnings.warn(
            f"Dropped {n_duplicates} duplicate Ensembl gene ID(s) after stripping version suffixes "
            "(kept first occurrence).",
            UserWarning,
            stacklevel=3,
        )

    if not kept_ids:
        raise ValueError(
            "No valid human Ensembl gene IDs (ENSG...) found in `adata.var_names`"
            + (f" or `adata.var[{gene_id_col!r}]`" if gene_id_col else "")
            + ". AlphaGenome 2 requires Ensembl gene IDs for cell_conditioning."
        )

    return kept_ids, np.asarray(kept_indices, dtype=np.int64)


def prepare_rna_anndata(
    adata: ad.AnnData,
    *,
    counts_layer: str | None = None,
    gene_id_col: str | None = None,
    min_genes_per_cell: int = 1,
    n_top_genes: int = 2000,
    n_pcs: int = 30,
    n_neighbors: int = 15,
    random_state: int = 42,
) -> PreparedRNA:
    """Validate raw counts + Ensembl IDs and compute PCA/kNN graph for clustering.

    Returns two aligned AnnData objects with identical cell order:
      - `analysis_adata`: log-normalized, HVG-selected PCA + kNN graph in `.obsm`/`.obsp`.
      - `raw_counts_adata`: clean CSR int32 raw UMI counts with unique `ENSG...` `var_names`,
        ready for `alphagenome.models.v2.gene_counts_condition.from_anndata`.
    """
    csr = _extract_raw_csr(adata, counts_layer=counts_layer)
    ensembl_ids, gene_idx = _resolve_ensembl_ids(adata, gene_id_col=gene_id_col)
    csr = csr[:, gene_idx].tocsr()
    csr.eliminate_zeros()

    nnz_per_cell = np.diff(csr.indptr)
    min_req = max(1, int(min_genes_per_cell))
    cell_mask = nnz_per_cell >= min_req
    if not np.any(cell_mask):
        raise ValueError(f"No cells have at least {min_req} non-zero Ensembl genes.")

    csr = csr[cell_mask].tocsr()
    csr.eliminate_zeros()

    obs = adata.obs.iloc[np.flatnonzero(cell_mask)].copy()
    var = adata.var.iloc[gene_idx].copy()
    var.index = ensembl_ids
    var.index.name = "ensembl_id"

    raw_counts_adata = ad.AnnData(X=csr, obs=obs.copy(), var=var.copy())

    if raw_counts_adata.n_obs < 3 or raw_counts_adata.n_vars < 3:
        raise ValueError(
            f"Need at least 3 cells and 3 valid Ensembl genes for PCA/clustering, "
            f"got shape {raw_counts_adata.shape}."
        )

    analysis = raw_counts_adata.copy()
    analysis.X = analysis.X.astype(np.float32)
    sc.pp.normalize_total(analysis, target_sum=1e4)
    sc.pp.log1p(analysis)

    n_genes_avail = analysis.n_vars
    n_hvg = min(n_top_genes, n_genes_avail)
    if n_hvg < n_genes_avail and analysis.n_obs >= 20:
        try:
            sc.pp.highly_variable_genes(
                analysis, n_top_genes=n_hvg, flavor="seurat", subset=False
            )
            use_hvg = int(analysis.var["highly_variable"].sum()) >= 5
        except Exception:
            use_hvg = False
    else:
        use_hvg = False

    if not use_hvg:
        analysis.var["highly_variable"] = True

    n_hvg_actual = int(analysis.var["highly_variable"].sum())
    max_pcs = min(n_pcs, analysis.n_obs - 1, n_hvg_actual - 1)
    max_pcs = max(2, max_pcs)
    solver = "arpack" if min(analysis.n_obs, n_hvg_actual) > max_pcs + 2 else "full"
    sc.tl.pca(
        analysis,
        n_comps=max_pcs,
        mask_var="highly_variable",
        svd_solver=solver,
        random_state=random_state,
    )
    eff_neighbors = min(n_neighbors, max(2, analysis.n_obs - 1))
    sc.pp.neighbors(
        analysis,
        n_neighbors=eff_neighbors,
        use_rep="X_pca",
        random_state=random_state,
    )

    return PreparedRNA(analysis_adata=analysis, raw_counts_adata=raw_counts_adata)
