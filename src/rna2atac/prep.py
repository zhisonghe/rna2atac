"""Preprocessing and AlphaGenome 2 conditioning validation for human scRNA-seq."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from alphagenome.models.v2 import gene_counts_condition

from rna2atac._matrix import Int64Array, as_csr_matrix, as_dataframe


@dataclass
class PreparedRNA:
    """Aligned AnnData pair: an analysis view (PCA/kNN) and an AG2-ready raw counts view.

    Attributes:
        analysis_adata: Log-normalized expression with HVG selection, PCA (`obsm["X_pca"]`),
            and RNA kNN graph (`obsp["connectivities"]`) used for clustering and soft weights.
        raw_counts_adata: Validated `int32` CSR raw UMI counts indexed by unique human
            Ensembl gene IDs (`ENSG...`), ready for `gene_counts_condition.from_anndata`.
    """

    analysis_adata: ad.AnnData
    raw_counts_adata: ad.AnnData


def _extract_raw_umi_csr(adata: ad.AnnData, counts_layer: str | None) -> sp.csr_matrix:
    """Extract positive integer raw UMI counts from `.X` or a named layer as `int32` CSR.

    Raises:
        ValueError: If non-integer values or negative counts are present.
    """
    raw_source = adata.layers[counts_layer] if counts_layer is not None else adata.X
    count_csr = as_csr_matrix(raw_source, copy=True)

    int32_max = int(np.iinfo(np.int32).max)
    # Allow float matrices only if all stored values are whole numbers (common in .h5ad files).
    if not np.issubdtype(count_csr.dtype, np.integer):
        if count_csr.nnz > 0:
            if not np.all(np.isfinite(count_csr.data)):
                raise ValueError("RNA count matrix contains NaN or infinite values.")
            if not np.allclose(count_csr.data, np.round(count_csr.data), atol=1e-4):
                raise ValueError(
                    "AlphaGenome 2 cell_conditioning requires raw integer UMI counts, "
                    "but non-integer values were found. Pass `counts_layer` pointing to raw counts."
                )
            rounded = np.round(count_csr.data)
            if np.any(rounded < 0):
                raise ValueError("Negative counts detected; raw UMI counts must be non-negative.")
            if np.any(rounded > int32_max):
                raise ValueError(f"RNA UMI counts exceed int32 maximum ({int32_max}).")
            count_csr.data = rounded.astype(np.int32)
        else:
            count_csr.data = count_csr.data.astype(np.int32, copy=False)
    else:
        if count_csr.nnz > 0:
            if np.any(count_csr.data < 0):
                raise ValueError("Negative counts detected; raw UMI counts must be non-negative.")
            if np.any(count_csr.data > int32_max):
                raise ValueError(f"RNA UMI counts exceed int32 maximum ({int32_max}).")
        count_csr.data = count_csr.data.astype(np.int32, copy=False)

    # AlphaGenome's proto serializer rejects explicit zeros stored in sparse `.data`.
    count_csr.eliminate_zeros()
    return count_csr


def _resolve_unique_gene_ids(
    adata: ad.AnnData,
    gene_id_col: str | None = None,
    *,
    require_ensembl_ids: bool = True,
) -> tuple[list[str], Int64Array, sp.csr_matrix | None]:
    """Filter and deduplicate gene identifiers, summing counts across duplicate gene IDs.

    When `require_ensembl_ids=True`, strips version suffixes (e.g., `ENSG00000167286.12` ->
    `ENSG00000167286`) via AlphaGenome's `clean_gene_id` and drops non-Ensembl entries.
    When `require_ensembl_ids=False`, retains all non-empty unique gene identifiers.
    When duplicate cleaned IDs occur, their raw UMI counts are summed rather than dropped.

    Returns:
        Tuple of `(resolved_gene_ids, representative_column_indices, optional_sum_aggregator)`.
        When no duplicates exist, `optional_sum_aggregator` is `None` for zero-overhead slicing.

    Raises:
        ValueError: If no valid gene identifiers remain.
    """
    var_df = as_dataframe(adata.var)
    raw_gene_ids = (
        var_df[gene_id_col].astype(str).tolist()
        if gene_id_col is not None
        else adata.var_names.astype(str).tolist()
    )

    id_to_out_idx: dict[str, int] = {}
    kept_ids: list[str] = []
    kept_indices: list[int] = []
    src_cols: list[int] = []
    dst_cols: list[int] = []
    n_duplicates = 0

    for col_idx, raw_id in enumerate(raw_gene_ids):
        if require_ensembl_ids:
            cleaned_id = gene_counts_condition.clean_gene_id(raw_id)
            if not gene_counts_condition.is_valid_ensembl_id(cleaned_id):
                continue
        else:
            cleaned_id = str(raw_id).strip()
            if not cleaned_id or cleaned_id.lower() == "nan":
                continue
        existing_out = id_to_out_idx.get(cleaned_id)
        if existing_out is not None:
            n_duplicates += 1
            src_cols.append(col_idx)
            dst_cols.append(existing_out)
            continue
        out_idx = len(kept_ids)
        id_to_out_idx[cleaned_id] = out_idx
        kept_ids.append(cleaned_id)
        kept_indices.append(col_idx)
        src_cols.append(col_idx)
        dst_cols.append(out_idx)

    if n_duplicates > 0:
        id_kind = (
            "Ensembl gene ID(s) after stripping version suffixes"
            if require_ensembl_ids
            else "gene ID(s)"
        )
        warnings.warn(
            f"Merged {n_duplicates} duplicate {id_kind} by summing counts across duplicate columns "
            "(retaining `.var` metadata from first occurrence).",
            UserWarning,
            stacklevel=3,
        )

    if not kept_ids:
        col_hint = f" or `adata.var[{gene_id_col!r}]`" if gene_id_col else ""
        if require_ensembl_ids:
            raise ValueError(
                f"No valid human Ensembl gene IDs (ENSG...) found in `adata.var_names`{col_hint}. "
                "AlphaGenome 2 requires Ensembl gene IDs for cell_conditioning."
            )
        raise ValueError(f"No valid gene identifiers found in `adata.var_names`{col_hint}.")

    aggregator: sp.csr_matrix | None = None
    if n_duplicates > 0:
        aggregator = sp.csr_matrix(
            (np.ones(len(src_cols), dtype=np.int64), (src_cols, dst_cols)),
            shape=(adata.n_vars, len(kept_ids)),
            dtype=np.int64,
        )

    return kept_ids, np.asarray(kept_indices, dtype=np.int64), aggregator


def prepare_rna_anndata(
    adata: ad.AnnData,
    *,
    counts_layer: str | None = None,
    gene_id_col: str | None = None,
    require_ensembl_ids: bool = True,
    min_genes_per_cell: int = 1,
    n_top_genes: int = 2000,
    n_pcs: int = 30,
    n_neighbors: int = 15,
    random_state: int = 42,
) -> PreparedRNA:
    """Validate raw counts + gene IDs and compute PCA/kNN graph for clustering.

    Args:
        adata: Input human scRNA-seq AnnData object.
        counts_layer: Optional `.layers` key storing raw integer UMI counts. If `None`,
            `adata.X` is used.
        gene_id_col: Optional `.var` column containing gene IDs. If `None`,
            `adata.var_names` is used.
        require_ensembl_ids: If `True` (default, required by AlphaGenome 2), retain only valid
            human `ENSG...` IDs. If `False` (e.g., for Sequoia with gene-symbol inputs),
            retain all unique non-empty gene names.
        min_genes_per_cell: Minimum number of non-zero genes required per cell
            (clamped to `>= 1` so conditioning cells are non-empty).
        n_top_genes: Maximum number of highly variable genes selected for PCA.
        n_pcs: Target number of principal components.
        n_neighbors: Number of neighbors for the Scanpy RNA kNN graph.
        random_state: Seed for PCA and neighbor graph construction.

    Returns:
        `PreparedRNA` holding `analysis_adata` and `raw_counts_adata` with identical cell order.

    Raises:
        ValueError: If counts are non-integer/negative, no valid gene IDs exist, or fewer
            than 3 cells / 3 genes remain after filtering.
    """
    raw_csr = _extract_raw_umi_csr(adata, counts_layer=counts_layer)
    resolved_ids, kept_gene_idx, dedup_aggregator = _resolve_unique_gene_ids(
        adata,
        gene_id_col=gene_id_col,
        require_ensembl_ids=require_ensembl_ids,
    )
    if dedup_aggregator is not None:
        merged_i64 = (raw_csr.astype(np.int64) @ dedup_aggregator).tocsr()
        int32_max = int(np.iinfo(np.int32).max)
        if merged_i64.nnz > 0 and np.any(merged_i64.data > int32_max):
            raise ValueError(
                f"Summed counts across duplicate gene IDs exceed int32 maximum ({int32_max})."
            )
        filtered_csr = merged_i64.astype(np.int32)
    else:
        filtered_csr = raw_csr[:, kept_gene_idx].tocsr()
    filtered_csr.eliminate_zeros()

    # Conditioning cells must contain at least 1 non-zero gene count.
    expressed_genes_per_cell = np.diff(filtered_csr.indptr)
    min_required_genes = max(1, int(min_genes_per_cell))
    valid_cell_mask = expressed_genes_per_cell >= min_required_genes
    if not np.any(valid_cell_mask):
        gene_label = "Ensembl genes" if require_ensembl_ids else "genes"
        raise ValueError(f"No cells have at least {min_required_genes} non-zero {gene_label}.")

    filtered_csr = filtered_csr[valid_cell_mask].tocsr()
    filtered_csr.eliminate_zeros()

    obs_df = as_dataframe(adata.obs).iloc[np.flatnonzero(valid_cell_mask)].copy()
    var_df = as_dataframe(adata.var).iloc[kept_gene_idx].copy()
    var_df.index = resolved_ids
    var_df.index.name = "ensembl_id" if require_ensembl_ids else "gene_id"

    raw_counts_adata = ad.AnnData(X=filtered_csr, obs=obs_df.copy(), var=var_df.copy())

    if raw_counts_adata.n_obs < 3 or raw_counts_adata.n_vars < 3:
        gene_label = "valid Ensembl genes" if require_ensembl_ids else "valid genes"
        raise ValueError(
            f"Need at least 3 cells and 3 {gene_label} for PCA/clustering, "
            f"got shape {raw_counts_adata.shape}."
        )

    # Build standard Scanpy log-normalized representation for clustering and soft weights.
    analysis_adata = raw_counts_adata.copy()
    analysis_adata.X = as_csr_matrix(analysis_adata.X, dtype=np.float32)
    sc.pp.normalize_total(analysis_adata, target_sum=1e4)
    sc.pp.log1p(analysis_adata)

    n_genes_avail = analysis_adata.n_vars
    target_hvg_count = min(n_top_genes, n_genes_avail)
    use_hvg_subset = False
    if target_hvg_count < n_genes_avail and analysis_adata.n_obs >= 20:
        try:
            sc.pp.highly_variable_genes(
                analysis_adata,
                n_top_genes=target_hvg_count,
                flavor="seurat",
                subset=False,
            )
            use_hvg_subset = int(as_dataframe(analysis_adata.var)["highly_variable"].sum()) >= 5
        except Exception:
            use_hvg_subset = False

    if not use_hvg_subset:
        analysis_adata.var["highly_variable"] = True

    n_hvg_selected = int(as_dataframe(analysis_adata.var)["highly_variable"].sum())
    n_pca_comps = max(2, min(n_pcs, analysis_adata.n_obs - 1, n_hvg_selected - 1))
    # ARPACK requires strictly fewer components than min(n_obs, n_vars) - 2.
    svd_solver = "arpack" if min(analysis_adata.n_obs, n_hvg_selected) > n_pca_comps + 2 else "full"
    sc.tl.pca(
        analysis_adata,
        n_comps=n_pca_comps,
        mask_var="highly_variable",
        svd_solver=svd_solver,
        random_state=random_state,
    )

    effective_neighbors = min(n_neighbors, max(2, analysis_adata.n_obs - 1))
    sc.pp.neighbors(
        analysis_adata,
        n_neighbors=effective_neighbors,
        use_rep="X_pca",
        random_state=random_state,
    )

    return PreparedRNA(analysis_adata=analysis_adata, raw_counts_adata=raw_counts_adata)
