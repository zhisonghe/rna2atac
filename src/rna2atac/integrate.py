"""Unpaired cross-modal RNA-ATAC integration benchmark and relative-distance diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from rna2atac._matrix import (
    Float64Array,
    Int64Array,
    as_csr_matrix,
    as_dataframe,
    as_dense_float64,
    column_zscore,
    l2_normalize_rows,
    valid_label_mask,
)
from rna2atac.denoise import diffuse_matrix
from rna2atac.intervals import GRCH38_CHROM_LENGTHS


@dataclass
class IntegrationResult:
    """Reference-projected embeddings and pairing + label-transfer benchmark metrics.

    Attributes:
        method_name: Identifier of the evaluated alignment setup.
        ref_emb: L2-normalized reference modality embedding (`shape=(n_cells, n_dims)`).
        qry_emb: L2-normalized projected/aligned query modality embedding.
        cell_names: Ordered cell barcodes matching rows of `ref_emb` and `qry_emb`.
        metrics: Dictionary of scalar evaluation metrics (`rel_pair_dist_median`,
            `within_ct_rel_dist_median`, `foscttm`, `top5pct_recall`, label transfer, etc.).
        per_cell_rel_dist: Linear Euclidean chord relative paired distance per cell.
        per_cell_type_metrics: Optional per-cell-type breakdown DataFrame.
    """

    method_name: str
    ref_emb: Float64Array
    qry_emb: Float64Array
    cell_names: list[str]
    metrics: dict[str, float]
    per_cell_rel_dist: Float64Array
    per_cell_type_metrics: pd.DataFrame | None = None


def _preprocess_shared_matrix(
    matrix: Any,
    *,
    library_norm: bool = True,
    total_counts: Float64Array | None = None,
    target_sum: float = 1e4,
) -> Float64Array:
    """Unsupervised per-modality preprocessing: optional CPM norm -> `log1p` -> column z-score."""
    values = np.maximum(as_dense_float64(matrix), 0.0)
    if library_norm:
        row_totals = (
            np.asarray(total_counts, dtype=np.float64).reshape(-1, 1)
            if total_counts is not None
            else values.sum(axis=1, keepdims=True)
        )
        safe_totals = np.where(row_totals > 0, row_totals, 1.0)
        values = (values / safe_totals) * target_sum
    return column_zscore(np.log1p(values))


def _tfidf_zscore_matrix(matrix: Any) -> Float64Array:
    """Signac-style `log1p(TF * IDF * 1e4)` followed by per-feature z-scoring."""
    values = np.maximum(as_dense_float64(matrix), 0.0)
    term_freq = values / np.maximum(values.sum(axis=1, keepdims=True), 1.0)
    n_cells = values.shape[0]
    doc_freq = np.sum(values > 0, axis=0, keepdims=True)
    inv_doc_freq = np.log1p(n_cells / np.maximum(doc_freq, 1.0))
    return column_zscore(np.log1p(term_freq * inv_doc_freq * 1e4))


def _mnn_anchor_align_to_ref(
    ref_emb: Float64Array,
    qry_emb: Float64Array,
    *,
    k_mnn: int = 20,
    k_anchor: int = 30,
    sigma_scale: float = 1.0,
) -> Float64Array:
    """Unsupervised Seurat/Signac-style MNN anchor alignment keeping `ref_emb` fixed.

    Aggregates MNN shift vectors per unique query anchor coordinate prior to computing
    local anchor bandwidths so identical metacell embeddings never collapse `sigma` to zero.
    """
    ref_unit = l2_normalize_rows(ref_emb)
    qry_unit = l2_normalize_rows(qry_emb)

    effective_k_mnn = min(k_mnn, ref_unit.shape[0] - 1, qry_unit.shape[0] - 1)
    nn_ref = NearestNeighbors(n_neighbors=effective_k_mnn, metric="cosine").fit(ref_unit)
    nn_qry = NearestNeighbors(n_neighbors=effective_k_mnn, metric="cosine").fit(qry_unit)

    _, query_to_ref_neighbors = nn_ref.kneighbors(qry_unit)
    _, ref_to_query_neighbors = nn_qry.kneighbors(ref_unit)

    ref_neighbor_sets = [set(row.tolist()) for row in ref_to_query_neighbors]
    query_anchor_matches: dict[int, list[int]] = {}
    for qry_idx in range(qry_unit.shape[0]):
        mutual_refs = [
            int(ref_idx)
            for ref_idx in query_to_ref_neighbors[qry_idx]
            if qry_idx in ref_neighbor_sets[int(ref_idx)]
        ]
        if mutual_refs:
            query_anchor_matches[qry_idx] = mutual_refs

    if len(query_anchor_matches) < 5:
        # Fallback when MNN graph is too sparse: soft barycentric projection onto ref neighbors.
        ref_dists, ref_nbrs = nn_ref.kneighbors(qry_unit, n_neighbors=min(15, ref_unit.shape[0]))
        local_sigma = np.maximum(np.median(ref_dists, axis=1, keepdims=True), 1e-4)
        weights = np.exp(-0.5 * (ref_dists / local_sigma) ** 2)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
        projected = np.einsum("ij,ijd->id", weights, ref_unit[ref_nbrs])
        return l2_normalize_rows(projected)

    # Deduplicate identical query anchor coordinates (common for interior metacell cells)
    # so the k_anchor neighbor search spans distinct states on the manifold.
    grouped_deltas: dict[tuple[float, ...], list[Float64Array]] = {}
    unique_coords: dict[tuple[float, ...], Float64Array] = {}
    for qry_idx, matched_refs in query_anchor_matches.items():
        qry_vec = qry_unit[qry_idx]
        coord_key = tuple(np.round(qry_vec, 6).tolist())
        anchor_shift = ref_unit[matched_refs].mean(axis=0) - qry_vec
        grouped_deltas.setdefault(coord_key, []).append(anchor_shift)
        if coord_key not in unique_coords:
            unique_coords[coord_key] = qry_vec

    anchor_coords = np.vstack([unique_coords[key] for key in grouped_deltas])
    anchor_shifts = np.vstack([np.mean(grouped_deltas[key], axis=0) for key in grouped_deltas])

    effective_k_anchor = min(k_anchor, len(anchor_coords))
    nn_anchors = NearestNeighbors(n_neighbors=effective_k_anchor, metric="cosine").fit(
        anchor_coords
    )
    anchor_dists, anchor_indices = nn_anchors.kneighbors(qry_unit)

    farthest_dist = anchor_dists[:, -1:]
    positive_dists = anchor_dists[anchor_dists > 1e-6]
    positive_median = float(np.median(positive_dists)) if positive_dists.size > 0 else 0.1
    bandwidth = np.where(farthest_dist > 1e-4, farthest_dist, positive_median) * sigma_scale

    kernel_weights = np.exp(-0.5 * (anchor_dists / bandwidth) ** 2)
    kernel_weights /= np.maximum(kernel_weights.sum(axis=1, keepdims=True), 1e-9)
    smooth_correction = np.einsum("ij,ijd->id", kernel_weights, anchor_shifts[anchor_indices])
    return l2_normalize_rows(qry_unit + smooth_correction)


def compute_gene_activity(
    atac: ad.AnnData,
    rna: ad.AnnData,
    *,
    upstream_bp: int = 2_000,
    length_normalize: bool = True,
) -> ad.AnnData:
    """Compute Signac/ArchR-style ATAC-inferred gene activity (gene body + flanking promoter).

    When `length_normalize=True` (default), divides each gene's summed ATAC counts by its
    genomic span in kilobases (RPK-like scaling) so megabase-scale genes do not drown out
    short immune marker genes.

    Args:
        atac: Measured peak-level scATAC `AnnData` with `chrom`, `start`, `end` in `.var`.
        rna: Reference scRNA `AnnData` with GRCh38 `interval` (`"chr:start-end"`) in `.var`.
        upstream_bp: Flanking window extension (bp) added around each gene interval.
        length_normalize: Whether to divide gene activity by extended gene span (kb).

    Returns:
        Gene-activity `AnnData` aligned with `atac.obs` and `rna.var`.

    Raises:
        ValueError: If `rna.var["interval"]` is missing or no ATAC peaks overlap any gene.
    """
    rna_var = as_dataframe(rna.var)
    if "interval" not in rna_var.columns:
        raise ValueError("`rna.var` must contain an `interval` column ('chr:start-end').")

    gene_records: list[tuple[int, str, int, int, float]] = []
    for gene_idx, raw_interval in enumerate(rna_var["interval"].astype(str)):
        if ":" not in raw_interval or "-" not in raw_interval:
            continue
        chrom, span_str = raw_interval.split(":", 1)
        if chrom not in GRCH38_CHROM_LENGTHS:
            continue
        try:
            start_str, end_str = span_str.split("-", 1)
            gene_start, gene_end = int(start_str), int(end_str)
        except ValueError:
            continue
        ext_start = max(0, gene_start - upstream_bp)
        ext_end = gene_end + upstream_bp
        span_kb = max((ext_end - ext_start) / 1000.0, 1.0)
        gene_records.append((gene_idx, chrom, ext_start, ext_end, span_kb))

    if not gene_records:
        raise ValueError("No valid GRCh38 gene intervals found in `rna.var['interval']`.")

    genes_df = pd.DataFrame(gene_records, columns=["gene_idx", "chrom", "start", "end", "span_kb"])
    peaks_df = as_dataframe(atac.var).reset_index(drop=True)

    all_peak_rows: list[np.ndarray] = []
    all_gene_cols: list[np.ndarray] = []
    all_weights: list[np.ndarray] = []
    genes_by_chrom = {
        str(chrom): grp for chrom, grp in genes_df.groupby("chrom", sort=False, observed=True)
    }

    for chrom_name, peak_group in peaks_df.groupby("chrom", sort=False, observed=True):
        gene_group = genes_by_chrom.get(str(chrom_name))
        if gene_group is None or len(gene_group) == 0:
            continue

        gene_order = np.argsort(gene_group["start"].to_numpy(dtype=np.int64))
        sorted_gene_idx = gene_group["gene_idx"].to_numpy(dtype=np.int64)[gene_order]
        gene_starts = gene_group["start"].to_numpy(dtype=np.int64)[gene_order]
        gene_ends = gene_group["end"].to_numpy(dtype=np.int64)[gene_order]
        gene_spans_kb = gene_group["span_kb"].to_numpy(dtype=np.float64)[gene_order]
        max_gene_width = int(np.max(gene_ends - gene_starts))

        peak_indices = peak_group.index.to_numpy(dtype=np.int64)
        peak_starts = peak_group["start"].to_numpy(dtype=np.int64)
        peak_ends = peak_group["end"].to_numpy(dtype=np.int64)

        candidate_left = np.searchsorted(gene_starts, peak_starts - max_gene_width, side="left")
        candidate_right = np.searchsorted(gene_starts, peak_ends, side="left")

        peak_row_indices: list[int] = []
        gene_col_indices: list[int] = []
        length_weights: list[float] = []

        for local_idx in range(len(peak_indices)):
            left_bound = int(candidate_left[local_idx])
            right_bound = int(candidate_right[local_idx])
            if left_bound >= right_bound:
                continue
            peak_start = int(peak_starts[local_idx])
            peak_end = int(peak_ends[local_idx])
            hit_offsets = np.flatnonzero(
                (gene_ends[left_bound:right_bound] > peak_start)
                & (gene_starts[left_bound:right_bound] < peak_end)
            )
            peak_row = int(peak_indices[local_idx])
            for offset in hit_offsets:
                gene_pos = left_bound + int(offset)
                peak_row_indices.append(peak_row)
                gene_col_indices.append(int(sorted_gene_idx[gene_pos]))
                length_weights.append(
                    1.0 / float(gene_spans_kb[gene_pos]) if length_normalize else 1.0
                )

        if peak_row_indices:
            all_peak_rows.append(np.asarray(peak_row_indices, dtype=np.int64))
            all_gene_cols.append(np.asarray(gene_col_indices, dtype=np.int64))
            all_weights.append(np.asarray(length_weights, dtype=np.float32))

    if not all_peak_rows:
        raise ValueError("No overlaps found between ATAC peaks and RNA gene intervals.")

    peak_to_gene = sp.csr_matrix(
        (
            np.concatenate(all_weights),
            (np.concatenate(all_peak_rows), np.concatenate(all_gene_cols)),
        ),
        shape=(atac.n_vars, rna.n_vars),
        dtype=np.float32,
    )
    atac_csr = as_csr_matrix(atac.X, dtype=np.float32)
    ga_csr = (atac_csr @ peak_to_gene).tocsr()
    ga_csr.eliminate_zeros()
    return ad.AnnData(X=ga_csr, obs=as_dataframe(atac.obs).copy(), var=rna_var.copy())


def _off_diagonal_row_medians(distance_matrix: Float64Array) -> Float64Array:
    """Compute per-row median strictly excluding the diagonal entry (`j != i`)."""
    n_rows = distance_matrix.shape[0]
    if n_rows <= 1:
        return np.diag(distance_matrix).copy()
    off_diag_mask = ~np.eye(n_rows, dtype=bool)
    off_diag_values = distance_matrix[off_diag_mask].reshape(n_rows, n_rows - 1)
    return np.asarray(np.median(off_diag_values, axis=1), dtype=np.float64)


def evaluate_cross_modal_embedding(
    ref_emb: Float64Array,
    qry_emb: Float64Array,
    *,
    cell_types: np.ndarray | None = None,
    k_transfer: int = 15,
    method_name: str = "integration",
    cell_names: list[str] | None = None,
) -> IntegrationResult:
    """Evaluate unpaired cross-modal integration with tie-safe FOSCTTM and chord relative distance.

    Args:
        ref_emb: Reference modality coordinates (`shape=(n_cells, n_dims)`).
        qry_emb: Query modality coordinates paired row-for-row with `ref_emb`.
        cell_types: Optional cell-type labels for bidirectional kNN label transfer and
            within-cell-type relative distance.
        k_transfer: Number of neighbors for kNN label transfer.
        method_name: Descriptive label recorded on the returned `IntegrationResult`.
        cell_names: Optional list of cell barcodes.

    Returns:
        `IntegrationResult` with normalized embeddings, summary metrics, per-cell relative
        chord distances, and optional per-cell-type breakdown.
    """
    ref_unit = l2_normalize_rows(np.asarray(ref_emb, dtype=np.float64))
    qry_unit = l2_normalize_rows(np.asarray(qry_emb, dtype=np.float64))
    n_cells = ref_unit.shape[0]

    # Cosine distance in [0, 2] and linear Euclidean chord distance = sqrt(2 * d_cos).
    cos_dist_mat = np.clip(1.0 - (ref_unit @ qry_unit.T), 0.0, 2.0)
    chord_dist_mat = np.sqrt(2.0 * cos_dist_mat)

    true_pair_cos = np.diag(cos_dist_mat)
    true_pair_chord = np.diag(chord_dist_mat)

    median_nonmatch_cos = _off_diagonal_row_medians(cos_dist_mat)
    median_nonmatch_chord = _off_diagonal_row_medians(chord_dist_mat)

    rel_cos_dists = true_pair_cos / np.maximum(median_nonmatch_cos, 1e-9)
    rel_chord_dists = true_pair_chord / np.maximum(median_nonmatch_chord, 1e-9)

    # Symmetric mid-rank tie-corrected FOSCTTM (excluding self j == i):
    # guarantees collapsed/identical query vectors score 0.50 (random), never 0.00.
    n_others = max(1, n_cells - 1)
    tie_eps = 1e-12
    true_cos_col = true_pair_cos[:, None]

    strictly_closer_r2q = np.sum(cos_dist_mat < (true_cos_col - tie_eps), axis=1)
    tied_r2q = np.maximum(np.sum(np.abs(cos_dist_mat - true_cos_col) <= tie_eps, axis=1) - 1, 0)
    rank_frac_r2q = (strictly_closer_r2q + 0.5 * tied_r2q) / n_others

    cos_dist_T = cos_dist_mat.T
    strictly_closer_q2r = np.sum(cos_dist_T < (true_cos_col - tie_eps), axis=1)
    tied_q2r = np.maximum(np.sum(np.abs(cos_dist_T - true_cos_col) <= tie_eps, axis=1) - 1, 0)
    rank_frac_q2r = (strictly_closer_q2r + 0.5 * tied_q2r) / n_others

    foscttm_per_cell = 0.5 * (rank_frac_r2q + rank_frac_q2r)
    top5_recall = 0.5 * (
        float(np.mean(rank_frac_r2q <= 0.05)) + float(np.mean(rank_frac_q2r <= 0.05))
    )

    # Modality mixing: tiny deterministic jitter prevents identical metacell duplicates
    # from monopolizing all k neighbors purely by floating-point ties.
    tie_break_rng = np.random.default_rng(0)
    joint_coords = np.vstack([ref_unit, qry_unit]) + tie_break_rng.normal(
        0.0, 1e-7, size=(2 * n_cells, ref_unit.shape[1])
    )
    modality_ids = np.concatenate(
        [np.zeros(n_cells, dtype=np.int8), np.ones(n_cells, dtype=np.int8)]
    )
    k_mix = min(30, 2 * n_cells - 1)
    nn_joint = NearestNeighbors(n_neighbors=k_mix + 1, metric="cosine").fit(joint_coords)
    _, joint_nbrs = nn_joint.kneighbors(joint_coords)

    cross_modality_rates = np.empty(2 * n_cells, dtype=np.float64)
    for row_idx in range(2 * n_cells):
        other_nbrs = joint_nbrs[row_idx][joint_nbrs[row_idx] != row_idx][:k_mix]
        cross_modality_rates[row_idx] = float(
            np.mean(modality_ids[other_nbrs] != modality_ids[row_idx])
        )

    metrics: dict[str, float] = {
        "rel_pair_dist_median": float(np.median(rel_chord_dists)),
        "rel_pair_dist_mean": float(np.mean(rel_chord_dists)),
        "cos_rel_pair_dist_median": float(np.median(rel_cos_dists)),
        "true_pair_chord_dist_median": float(np.median(true_pair_chord)),
        "random_pair_chord_dist_median": float(np.median(median_nonmatch_chord)),
        "foscttm": float(np.mean(foscttm_per_cell)),
        "median_rank_pct": float(np.median(foscttm_per_cell)),
        "top5pct_recall": top5_recall,
        "modality_mixing": float(np.mean(cross_modality_rates)),
    }

    per_cell_type_df: pd.DataFrame | None = None
    if cell_types is not None:
        valid_ct, ct_clean = valid_label_mask(cell_types)
        valid_pos = np.flatnonzero(valid_ct)
        if valid_pos.size >= 2 and len(np.unique(ct_clean[valid_pos])) >= 2:
            cell_type_labels = ct_clean[valid_pos]
            ref_ct = ref_unit[valid_pos]
            qry_ct = qry_unit[valid_pos]
            effective_k = min(k_transfer, valid_pos.size - 1)

            clf_qry_to_ref = KNeighborsClassifier(n_neighbors=effective_k, metric="cosine").fit(
                qry_ct, cell_type_labels
            )
            transferred_to_ref = clf_qry_to_ref.predict(ref_ct)

            clf_ref_to_qry = KNeighborsClassifier(n_neighbors=effective_k, metric="cosine").fit(
                ref_ct, cell_type_labels
            )
            transferred_to_qry = clf_ref_to_qry.predict(qry_ct)

            metrics["label_transfer_acc_rna2atac"] = float(
                accuracy_score(cell_type_labels, transferred_to_ref)
            )
            metrics["label_transfer_macro_f1_rna2atac"] = float(
                f1_score(cell_type_labels, transferred_to_ref, average="macro", zero_division=0)
            )
            metrics["label_transfer_acc_atac2rna"] = float(
                accuracy_score(cell_type_labels, transferred_to_qry)
            )
            metrics["label_transfer_macro_f1_atac2rna"] = float(
                f1_score(cell_type_labels, transferred_to_qry, average="macro", zero_division=0)
            )

            within_ct_rel = np.full(n_cells, np.nan, dtype=np.float64)
            cell_type_rows: list[dict[str, str | int | float]] = []
            for label in sorted(np.unique(cell_type_labels)):
                local_mask = cell_type_labels == label
                ct_indices = valid_pos[local_mask]
                if ct_indices.size >= 2:
                    sub_chord = chord_dist_mat[np.ix_(ct_indices, ct_indices)]
                    sub_medians = _off_diagonal_row_medians(sub_chord)
                    within_ct_rel[ct_indices] = true_pair_chord[ct_indices] / np.maximum(
                        sub_medians, 1e-9
                    )
                cell_type_rows.append(
                    {
                        "cell_type": str(label),
                        "n_cells": int(ct_indices.size),
                        "rel_pair_dist_median": float(np.median(rel_chord_dists[ct_indices])),
                        "within_ct_rel_dist_median": float(np.nanmedian(within_ct_rel[ct_indices])),
                        "foscttm": float(np.mean(foscttm_per_cell[ct_indices])),
                        "label_transfer_acc_rna2atac": float(
                            np.mean(transferred_to_ref[local_mask] == label)
                        ),
                    }
                )
            metrics["within_ct_rel_dist_median"] = float(np.nanmedian(within_ct_rel))
            per_cell_type_df = pd.DataFrame(cell_type_rows).set_index("cell_type")

    return IntegrationResult(
        method_name=method_name,
        ref_emb=ref_unit,
        qry_emb=qry_unit,
        cell_names=cell_names if cell_names is not None else [str(i) for i in range(n_cells)],
        metrics=metrics,
        per_cell_rel_dist=rel_chord_dists,
        per_cell_type_metrics=per_cell_type_df,
    )


def _select_normalized_rna_hvgs(
    rna_sub: ad.AnnData,
    shared_gene_indices: Int64Array,
    *,
    n_top_genes: int = 2000,
) -> Int64Array:
    """Select top HVGs on full-library-normalized `log1p` RNA (avoids raw-count variance bias)."""
    if shared_gene_indices.size <= n_top_genes:
        return shared_gene_indices
    norm_rna = rna_sub.copy()
    norm_rna.X = as_csr_matrix(norm_rna.X, dtype=np.float32)
    sc.pp.normalize_total(norm_rna, target_sum=1e4)
    sc.pp.log1p(norm_rna)

    shared_view = norm_rna[:, shared_gene_indices].copy()
    try:
        sc.pp.highly_variable_genes(
            shared_view, n_top_genes=n_top_genes, flavor="seurat", subset=False
        )
        hvg_mask = as_dataframe(shared_view.var)["highly_variable"].to_numpy(dtype=bool)
        if int(hvg_mask.sum()) >= 5:
            return np.asarray(shared_gene_indices[hvg_mask], dtype=np.int64)
    except Exception:
        pass

    normalized_dense = as_dense_float64(shared_view.X)
    top_positions = np.argsort(-normalized_dense.var(axis=0))[:n_top_genes]
    return shared_gene_indices[top_positions]


def run_cross_modal_integration_benchmark(
    rna: ad.AnnData,
    measured_atac_ccre: ad.AnnData,
    pred_atac_ccre: ad.AnnData,
    *,
    measured_atac_full: ad.AnnData | None = None,
    cell_type_key: str = "cell_type",
    n_components: int = 25,
    k_mnn: int = 20,
    k_anchor: int = 30,
    hybrid_ag2_weight: float = 0.5,
    denoise_gene_activity: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, IntegrationResult]]:
    """Run a head-to-head unpaired cross-modal integration benchmark on paired multiome cells.

    Pairings are completely hidden during embedding and MNN alignment, and revealed solely
    during evaluation. Evaluates 5 setups:
      1. `AG2_direct_on_ATAC_emb`
      2. `AG2_MNN_on_ATAC_emb`
      3. `GeneActivity_direct_on_RNA_emb`
      4. `GeneActivity_MNN_on_RNA_emb`
      5. `Hybrid_AG2_plus_GeneActivity`

    Args:
        rna: Raw human scRNA-seq `AnnData`.
        measured_atac_ccre: Measured scATAC in ENCODE cCRE (or peak) space (raw or denoised).
        pred_atac_ccre: AG2-predicted scATAC in the same cCRE/peak space.
        measured_atac_full: Optional full genome-wide measured scATAC used to compute the
            `GeneActivity` baseline.
        cell_type_key: Column in `rna.obs` holding cell-type annotations.
        n_components: SVD dimensionality for reference embeddings.
        k_mnn: Number of neighbors for mutual-nearest-neighbor anchor discovery.
        k_anchor: Number of distinct anchors smoothed per query cell during MNN correction.
        hybrid_ag2_weight: Variance weight in `[0, 1]` assigned to AG2 in the Hybrid embedding.
        denoise_gene_activity: If `True` and `measured_atac_ccre` carries a `wknn_transition`
            matrix, applies the exact same ATAC diffusion operator `M^t` to `GeneActivity`.
        seed: Random seed for SVD.

    Returns:
        Tuple `(summary_df, results_by_method)`.
    """
    common_cells = rna.obs_names.intersection(measured_atac_ccre.obs_names).intersection(
        pred_atac_ccre.obs_names
    )
    common_features = measured_atac_ccre.var_names.intersection(pred_atac_ccre.var_names)
    if len(common_cells) == 0 or len(common_features) == 0:
        raise ValueError(
            "No overlapping cells or cCREs across RNA, measured ATAC, and predicted ATAC."
        )

    rna_sub = rna[common_cells].copy()
    atac_measured = measured_atac_ccre[common_cells, common_features].copy()
    atac_predicted = pred_atac_ccre[common_cells, common_features].copy()
    rna_obs = as_dataframe(rna_sub.obs)
    cell_types = (
        rna_obs[cell_type_key].to_numpy(dtype=object) if cell_type_key in rna_obs.columns else None
    )
    cell_names = list(common_cells)

    # --- Branches 1 & 2: AG2 RNA -> ATAC projected onto the fixed measured ATAC embedding ---
    is_denoised = bool(
        "wknn_denoise" in atac_measured.uns
        and atac_measured.uns["wknn_denoise"].get("n_steps", 0) > 0
    )
    ref_atac_features = (
        _preprocess_shared_matrix(atac_measured.X, library_norm=False)
        if is_denoised
        else _tfidf_zscore_matrix(atac_measured.X)
    )
    qry_atac_features = _preprocess_shared_matrix(atac_predicted.X, library_norm=False)

    n_atac_dims = max(
        1, min(n_components, ref_atac_features.shape[0] - 2, ref_atac_features.shape[1] - 1)
    )
    # Compute 1 extra SVD component on raw ATAC so depth-correlated LSI-1 can be dropped cleanly.
    n_atac_svd = (
        min(n_atac_dims + 1, ref_atac_features.shape[0] - 2, ref_atac_features.shape[1] - 1)
        if not is_denoised
        else n_atac_dims
    )
    svd_atac = TruncatedSVD(n_components=max(1, n_atac_svd), random_state=seed)
    ref_atac_scores = np.asarray(svd_atac.fit_transform(ref_atac_features), dtype=np.float64)
    atac_loadings = np.asarray(svd_atac.components_, dtype=np.float64)

    drop_lsi_first = False
    if not is_denoised and ref_atac_scores.shape[1] > 2:
        raw_atac_depths = np.asarray(as_csr_matrix(atac_measured.X).sum(axis=1)).ravel()
        if np.std(raw_atac_depths) > 1e-8:
            depth_corr = abs(
                float(np.corrcoef(ref_atac_scores[:, 0], np.log1p(raw_atac_depths))[0, 1])
            )
            drop_lsi_first = depth_corr >= 0.7

    if drop_lsi_first:
        ref_atac_emb = ref_atac_scores[:, 1 : n_atac_dims + 1]
        atac_loadings = atac_loadings[1 : n_atac_dims + 1]
    else:
        ref_atac_emb = ref_atac_scores[:, :n_atac_dims]
        atac_loadings = atac_loadings[:n_atac_dims]

    qry_atac_direct = qry_atac_features @ atac_loadings.T
    qry_atac_mnn = _mnn_anchor_align_to_ref(
        ref_atac_emb, qry_atac_direct, k_mnn=k_mnn, k_anchor=k_anchor
    )

    res_ag2_direct = evaluate_cross_modal_embedding(
        ref_atac_emb,
        qry_atac_direct,
        cell_types=cell_types,
        method_name="AG2_direct_on_ATAC_emb",
        cell_names=cell_names,
    )
    res_ag2_mnn = evaluate_cross_modal_embedding(
        ref_atac_emb,
        qry_atac_mnn,
        cell_types=cell_types,
        method_name="AG2_MNN_on_ATAC_emb",
        cell_names=cell_names,
    )

    results: dict[str, IntegrationResult] = {
        res_ag2_direct.method_name: res_ag2_direct,
        res_ag2_mnn.method_name: res_ag2_mnn,
    }

    # --- Branches 3, 4 & 5: Classic ATAC -> RNA Gene Activity & Hybrid Fusion ---
    has_gene_intervals = "interval" in as_dataframe(rna_sub.var).columns and bool(
        as_dataframe(rna_sub.var)["interval"].astype(str).str.contains(":").any()
    )
    if has_gene_intervals:
        atac_for_ga = (
            measured_atac_full[common_cells].copy()
            if measured_atac_full is not None
            else measured_atac_ccre[common_cells].copy()
        )
        ga_adata = compute_gene_activity(atac_for_ga, rna_sub, length_normalize=True)

        rna_csr = as_csr_matrix(rna_sub.X, dtype=np.float64)
        ga_csr = as_csr_matrix(ga_adata.X, dtype=np.float64)
        rna_cell_totals = np.asarray(rna_csr.sum(axis=1)).ravel()
        ga_cell_totals = np.asarray(ga_csr.sum(axis=1)).ravel()

        rna_cells_expressed = np.asarray((rna_csr > 0).sum(axis=0)).ravel()
        ga_cells_open = np.asarray((ga_csr > 0).sum(axis=0)).ravel()
        min_cells_per_gene = max(5, int(0.01 * len(common_cells)))
        shared_gene_indices = np.flatnonzero(
            (rna_cells_expressed >= min_cells_per_gene) & (ga_cells_open >= min_cells_per_gene)
        )
        if shared_gene_indices.size < 2:
            shared_gene_indices = np.flatnonzero((rna_cells_expressed > 0) & (ga_cells_open > 0))
        if shared_gene_indices.size < 2:
            raise ValueError("Fewer than 2 shared non-zero genes between RNA and GeneActivity.")

        selected_genes = _select_normalized_rna_hvgs(rna_sub, shared_gene_indices, n_top_genes=2000)

        ref_rna_features = _preprocess_shared_matrix(
            rna_csr[:, selected_genes], library_norm=True, total_counts=rna_cell_totals
        )

        if denoise_gene_activity and is_denoised and "wknn_transition" in atac_measured.obsp:
            # Symmetric denoising: apply the exact same ATAC M^t transition matrix to GeneActivity.
            atac_transition = as_csr_matrix(atac_measured.obsp["wknn_transition"], dtype=np.float64)
            n_diff_steps = int(atac_measured.uns["wknn_denoise"].get("n_steps", 0))
            ga_subset_dense = as_dense_float64(ga_csr[:, selected_genes])
            ga_scales = np.divide(
                1e4, ga_cell_totals, out=np.zeros_like(ga_cell_totals), where=ga_cell_totals > 0
            )
            ga_diffused = diffuse_matrix(
                atac_transition, ga_subset_dense * ga_scales[:, None], n_steps=n_diff_steps
            )
            qry_ga_features = _preprocess_shared_matrix(ga_diffused, library_norm=False)
        else:
            qry_ga_features = _preprocess_shared_matrix(
                ga_csr[:, selected_genes], library_norm=True, total_counts=ga_cell_totals
            )

        n_rna_dims = max(
            1, min(n_components, ref_rna_features.shape[0] - 2, ref_rna_features.shape[1] - 1)
        )
        svd_rna = TruncatedSVD(n_components=n_rna_dims, random_state=seed)
        ref_rna_emb = np.asarray(svd_rna.fit_transform(ref_rna_features), dtype=np.float64)
        rna_loadings = np.asarray(svd_rna.components_, dtype=np.float64)
        qry_ga_direct = qry_ga_features @ rna_loadings.T

        qry_ga_mnn = _mnn_anchor_align_to_ref(
            ref_rna_emb, qry_ga_direct, k_mnn=k_mnn, k_anchor=k_anchor
        )

        # Consistent role convention across all methods: ref = ATAC side, qry = RNA side.
        res_ga_direct = evaluate_cross_modal_embedding(
            qry_ga_direct,
            ref_rna_emb,
            cell_types=cell_types,
            method_name="GeneActivity_direct_on_RNA_emb",
            cell_names=cell_names,
        )
        res_ga_mnn = evaluate_cross_modal_embedding(
            qry_ga_mnn,
            ref_rna_emb,
            cell_types=cell_types,
            method_name="GeneActivity_MNN_on_RNA_emb",
            cell_names=cell_names,
        )

        # --- Branch 5: Hybrid Bidirectional Fusion (AG2 cCRE space + GeneActivity gene space) ---
        clipped_weight = float(np.clip(hybrid_ag2_weight, 0.0, 1.0))
        ag2_scale = float(np.sqrt(clipped_weight))
        ga_scale = float(np.sqrt(1.0 - clipped_weight))
        atac_side_hybrid = np.hstack(
            [ag2_scale * res_ag2_mnn.ref_emb, ga_scale * res_ga_mnn.ref_emb]
        )
        rna_side_hybrid = np.hstack(
            [ag2_scale * res_ag2_mnn.qry_emb, ga_scale * res_ga_mnn.qry_emb]
        )

        res_hybrid = evaluate_cross_modal_embedding(
            atac_side_hybrid,
            rna_side_hybrid,
            cell_types=cell_types,
            method_name="Hybrid_AG2_plus_GeneActivity",
            cell_names=cell_names,
        )
        results[res_ga_direct.method_name] = res_ga_direct
        results[res_ga_mnn.method_name] = res_ga_mnn
        results[res_hybrid.method_name] = res_hybrid

    summary_df = pd.DataFrame(
        [{"method": name, **res.metrics} for name, res in results.items()]
    ).set_index("method")
    return summary_df, results
