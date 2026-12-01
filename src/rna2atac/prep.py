"""Preprocessing and AlphaGenome 2 conditioning validation for human scRNA-seq."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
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


_ENSEMBL_VAR_COL_CANDIDATES: tuple[str, ...] = (
    "gene_id",
    "gene_ids",
    "ensembl_id",
    "ensembl_ids",
    "ensembl_gene_id",
    "ensembl_gene_ids",
    "feature_id",
)


def _series_to_clean_strings(values: Any) -> list[str]:
    """Convert a `.var` column or Index into strings, mapping missing values to `''`."""
    ser = pd.Series(values, dtype=object)
    return ["" if pd.isna(v) else str(v).strip() for v in ser.tolist()]


def _count_valid_ensembl(raw_ids: list[str]) -> int:
    """Count how many entries in `raw_ids` clean to a valid human Ensembl ID (`ENSG...`)."""
    return sum(
        1
        for raw_id in raw_ids
        if raw_id
        and gene_counts_condition.is_valid_ensembl_id(gene_counts_condition.clean_gene_id(raw_id))
    )


def _auto_detect_ensembl_var_col(var_df: pd.DataFrame) -> tuple[str, list[str]] | None:
    """Scan `.var` columns for human Ensembl gene IDs (`ENSG...`) when `var_names` lacks them."""
    lower_to_actual = {str(col).lower(): str(col) for col in var_df.columns}
    ordered_cols: list[str] = []
    for cand in _ENSEMBL_VAR_COL_CANDIDATES:
        actual = lower_to_actual.get(cand)
        if actual is not None and actual not in ordered_cols:
            ordered_cols.append(actual)
    for col in var_df.columns:
        col_str = str(col)
        if col_str in ordered_cols:
            continue
        dtype = var_df[col].dtype
        if (
            pd.api.types.is_string_dtype(dtype)
            or pd.api.types.is_object_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            ordered_cols.append(col_str)

    best_col: str | None = None
    best_ids: list[str] | None = None
    best_count = 0
    for col_name in ordered_cols:
        vals = _series_to_clean_strings(var_df[col_name])
        cnt = _count_valid_ensembl(vals)
        if cnt > best_count:
            best_count = cnt
            best_col = col_name
            best_ids = vals
            # Fast-path: stop immediately if a canonical candidate column matched clearly.
            if col_name.lower() in _ENSEMBL_VAR_COL_CANDIDATES:
                break
    if best_col is not None and best_ids is not None and best_count > 0:
        return best_col, best_ids
    return None


def _resolve_unique_gene_ids(
    adata: ad.AnnData,
    gene_id_col: str | None = None,
    *,
    require_ensembl_ids: bool = True,
) -> tuple[list[str], Int64Array, sp.csr_matrix | None]:
    """Filter and deduplicate gene identifiers, summing counts across duplicate gene IDs.

    When `require_ensembl_ids=True`:
      - If `gene_id_col` is provided, reads Ensembl IDs from `adata.var[gene_id_col]`.
      - If `gene_id_col` is `None` and `adata.var_names` has no valid `ENSG...` IDs,
        auto-detects an Ensembl ID column in `adata.var` (e.g., `gene_id`, `gene_ids`,
        `ensembl_id`) with a warning.
      - Strips version suffixes (`ENSG00000167286.12` -> `ENSG00000167286`), subsets to genes
        with valid `ENSG...` IDs (warning with exact valid/dropped counts if any genes lack valid
        Ensembl IDs), and sums counts across any duplicate Ensembl IDs.

    When `require_ensembl_ids=False`, retains all non-empty unique gene identifiers.

    Returns:
        Tuple of `(resolved_gene_ids, representative_column_indices, optional_sum_aggregator)`.
        When no duplicates exist, `optional_sum_aggregator` is `None` for zero-overhead slicing.

    Raises:
        KeyError: If an explicit `gene_id_col` is not found in `adata.var`.
        ValueError: If no valid gene identifiers remain.
    """
    var_df = as_dataframe(adata.var)
    active_col = gene_id_col
    if active_col is not None:
        if active_col not in var_df.columns:
            raise KeyError(
                f"`gene_id_col={active_col!r}` not found in `adata.var` "
                f"(available columns: {list(var_df.columns)})."
            )
        raw_gene_ids = _series_to_clean_strings(var_df[active_col])
        source_desc = f"`adata.var[{active_col!r}]`"
    else:
        raw_gene_ids = _series_to_clean_strings(adata.var_names)
        source_desc = "`adata.var_names`"
        if require_ensembl_ids and _count_valid_ensembl(raw_gene_ids) == 0:
            detected = _auto_detect_ensembl_var_col(var_df)
            if detected is not None:
                active_col, raw_gene_ids = detected
                source_desc = f"`adata.var[{active_col!r}]`"
                n_det = _count_valid_ensembl(raw_gene_ids)
                warnings.warn(
                    f"No valid human Ensembl IDs (ENSG...) found in `adata.var_names`; "
                    f"auto-detected {n_det:,} valid Ensembl ID(s) in {source_desc}. "
                    f"Pass `gene_id_col={active_col!r}` (CLI: `--gene-id-col {active_col}`) "
                    "to specify this column explicitly.",
                    UserWarning,
                    stacklevel=3,
                )

    id_to_out_idx: dict[str, int] = {}
    kept_ids: list[str] = []
    kept_indices: list[int] = []
    src_cols: list[int] = []
    dst_cols: list[int] = []
    n_duplicates = 0
    n_invalid = 0

    for col_idx, raw_id in enumerate(raw_gene_ids):
        if require_ensembl_ids:
            cleaned_id = gene_counts_condition.clean_gene_id(raw_id) if raw_id else ""
            if not cleaned_id or not gene_counts_condition.is_valid_ensembl_id(cleaned_id):
                n_invalid += 1
                continue
        else:
            cleaned_id = raw_id.strip()
            if not cleaned_id or cleaned_id.lower() == "nan":
                n_invalid += 1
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

    if not kept_ids:
        col_hint = f" or `adata.var[{gene_id_col!r}]`" if gene_id_col else ""
        if require_ensembl_ids:
            raise ValueError(
                f"No valid human Ensembl gene IDs (ENSG...) found in `adata.var_names`{col_hint} "
                "(or in any `.var` column). AlphaGenome 2 requires Ensembl gene IDs for "
                "cell_conditioning."
            )
        raise ValueError(f"No valid gene identifiers found in `adata.var_names`{col_hint}.")

    if require_ensembl_ids and n_invalid > 0:
        n_total_genes = int(adata.n_vars)
        n_valid_genes = n_total_genes - n_invalid
        pct_valid = 100.0 * n_valid_genes / max(1, n_total_genes)
        warnings.warn(
            f"{n_valid_genes:,} / {n_total_genes:,} genes ({pct_valid:.1f}%) have valid human "
            f"Ensembl IDs (ENSG...) in {source_desc}; subsetting RNA to those {n_valid_genes:,} "
            f"genes ({len(kept_ids):,} unique after deduplication) and dropping {n_invalid:,} "
            "gene(s) without valid Ensembl IDs.",
            UserWarning,
            stacklevel=3,
        )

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

    aggregator: sp.csr_matrix | None = None
    if n_duplicates > 0:
        aggregator = sp.csr_matrix(
            (np.ones(len(src_cols), dtype=np.int64), (src_cols, dst_cols)),
            shape=(adata.n_vars, len(kept_ids)),
            dtype=np.int64,
        )

    return kept_ids, np.asarray(kept_indices, dtype=np.int64), aggregator


def prepare_raw_rna_counts(
    adata: ad.AnnData,
    *,
    counts_layer: str | None = None,
    gene_id_col: str | None = None,
    require_ensembl_ids: bool = True,
    min_genes_per_cell: int = 1,
) -> ad.AnnData:
    """Validate raw integer UMI counts, deduplicate gene IDs, and filter empty cells.

    Skips log-normalization, HVG selection, PCA, and neighbor graph construction so cached
    metacell workflows can reconstruct AG2/Sequoia conditioning slices in milliseconds.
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

    raw_counts_adata = ad.AnnData(X=filtered_csr, obs=obs_df, var=var_df)

    if raw_counts_adata.n_obs < 3 or raw_counts_adata.n_vars < 3:
        gene_label = "valid Ensembl genes" if require_ensembl_ids else "valid genes"
        raise ValueError(
            f"Need at least 3 cells and 3 {gene_label} for PCA/clustering, "
            f"got shape {raw_counts_adata.shape}."
        )
    return raw_counts_adata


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
    raw_counts_adata = prepare_raw_rna_counts(
        adata,
        counts_layer=counts_layer,
        gene_id_col=gene_id_col,
        require_ensembl_ids=require_ensembl_ids,
        min_genes_per_cell=min_genes_per_cell,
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
