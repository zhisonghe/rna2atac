"""Evaluation metrics comparing predicted scATAC vs. paired ground-truth scATAC."""

from __future__ import annotations

import anndata as ad
import numpy as np
from scipy.stats import pearsonr, spearmanr

from rna2atac._matrix import (
    Float64Array,
    as_dataframe,
    as_dense_float64,
    column_zscore,
    l2_normalize_rows,
)


def _columnwise_correlations(
    pred_matrix: Float64Array,
    true_matrix: Float64Array,
) -> tuple[Float64Array, Float64Array]:
    """Compute per-column (per-peak) Pearson and Spearman correlations across observations."""
    n_peaks = pred_matrix.shape[1]
    pearsons = np.full(n_peaks, np.nan, dtype=np.float64)
    spearmans = np.full(n_peaks, np.nan, dtype=np.float64)
    for col_idx in range(n_peaks):
        pred_col = pred_matrix[:, col_idx]
        true_col = true_matrix[:, col_idx]
        if np.std(pred_col) < 1e-9 or np.std(true_col) < 1e-9:
            continue
        pearsons[col_idx] = float(pearsonr(pred_col, true_col).statistic)
        spearmans[col_idx] = float(spearmanr(pred_col, true_col).statistic)
    return pearsons, spearmans


def _pseudobulk_log1p_cpm(
    raw_counts: Float64Array,
    group_labels: np.ndarray,
    ordered_groups: list[str],
    *,
    library_norm: bool = True,
    target_sum: float = 1e4,
) -> Float64Array:
    """Compute pseudobulk profiles per group as `log1p(CPM_sum)` rather than `mean(log1p(raw))`."""
    group_rows: list[Float64Array] = []
    for group_name in ordered_groups:
        group_cells = raw_counts[group_labels == group_name]
        if library_norm:
            summed = group_cells.sum(axis=0)
            total = float(summed.sum())
            profile = (summed / total) * target_sum if total > 0 else summed
        else:
            profile = group_cells.mean(axis=0)
        group_rows.append(np.log1p(np.maximum(profile, 0.0)))
    return np.vstack(group_rows)


def _symmetric_top1_retrieval(
    pred_pseudobulk: Float64Array,
    true_pseudobulk: Float64Array,
) -> float:
    """Symmetric top-1 retrieval accuracy after stripping per-peak constitutive baselines."""
    pred_unit = l2_normalize_rows(column_zscore(pred_pseudobulk))
    true_unit = l2_normalize_rows(column_zscore(true_pseudobulk))
    similarity = pred_unit @ true_unit.T
    n_groups = len(pred_pseudobulk)
    expected = np.arange(n_groups)
    acc_pred_to_true = float(np.mean(np.argmax(similarity, axis=1) == expected))
    acc_true_to_pred = float(np.mean(np.argmax(similarity, axis=0) == expected))
    return 0.5 * (acc_pred_to_true + acc_true_to_pred)


def evaluate_predictions(
    pred_atac: ad.AnnData,
    true_atac: ad.AnnData,
    *,
    metacell_key: str = "metacell_id",
    cell_type_key: str = "cell_type",
    library_norm_true: bool = True,
) -> dict[str, float]:
    """Evaluate predicted vs. ground-truth paired scATAC at metacell and single-cell levels.

    Applies library-size normalization (`library_norm_true=True`) to `true_atac` before
    `log1p` (automatically skipped if `true_atac` was already library-normalized during
    wKNN denoising) and builds pseudobulks as `log1p(CPM_sum)`.

    Args:
        pred_atac: Predicted single-cell ATAC `AnnData`.
        true_atac: Paired ground-truth scATAC `AnnData` (raw or denoised).
        metacell_key: `.obs` column holding metacell IDs for metacell-level evaluation.
        cell_type_key: `.obs` column holding cell-type labels for cell-type retrieval.
        library_norm_true: Whether to CPM-normalize `true_atac` before `log1p`.

    Returns:
        Dictionary of correlation and top-1 retrieval metrics.

    Raises:
        ValueError: If `pred_atac` and `true_atac` share no cells or peaks.
    """
    common_cells = pred_atac.obs_names.intersection(true_atac.obs_names)
    common_peaks = pred_atac.var_names.intersection(true_atac.var_names)
    if len(common_cells) == 0 or len(common_peaks) == 0:
        raise ValueError("No overlapping cells or peaks between predicted and true ATAC AnnData.")

    pred_subset = pred_atac[common_cells, common_peaks]
    true_subset = true_atac[common_cells, common_peaks]

    pred_raw = np.maximum(as_dense_float64(pred_subset.X), 0.0)
    true_raw = np.maximum(as_dense_float64(true_subset.X), 0.0)

    already_lib_normed = bool(
        "wknn_denoise" in true_atac.uns and true_atac.uns["wknn_denoise"].get("library_norm", False)
    )
    apply_lib_norm = library_norm_true and not already_lib_normed

    pred_log1p = np.log1p(pred_raw)
    if apply_lib_norm:
        row_totals = true_raw.sum(axis=1, keepdims=True)
        safe_totals = np.where(row_totals > 0, row_totals, 1.0)
        true_log1p = np.log1p((true_raw / safe_totals) * 1e4)
    else:
        true_log1p = np.log1p(true_raw)

    cell_pearson, cell_spearman = _columnwise_correlations(pred_log1p, true_log1p)
    metrics: dict[str, float] = {
        "n_cells": float(len(common_cells)),
        "n_peaks": float(len(common_peaks)),
        "n_peaks_valid": float(np.sum(~np.isnan(cell_pearson))),
        "cell_peak_pearson_mean": float(np.nanmean(cell_pearson)),
        "cell_peak_spearman_mean": float(np.nanmean(cell_spearman)),
    }

    pred_var = as_dataframe(pred_subset.var)
    pred_obs = as_dataframe(pred_subset.obs)

    if "peak_type" in pred_var.columns:
        peak_types = pred_var["peak_type"].astype(str).to_numpy()
        for peak_type in sorted(np.unique(peak_types)):
            type_mask = peak_types == peak_type
            metrics[f"cell_peak_pearson_{peak_type}"] = float(np.nanmean(cell_pearson[type_mask]))

    if metacell_key in pred_obs.columns:
        mc_labels = pred_obs[metacell_key].astype(str).to_numpy()
        ordered_mcs = sorted(np.unique(mc_labels).tolist())
        if len(ordered_mcs) >= 2:
            pb_pred = np.vstack(
                [np.log1p(pred_raw[mc_labels == mc].mean(axis=0)) for mc in ordered_mcs]
            )
            pb_true = _pseudobulk_log1p_cpm(
                true_raw, mc_labels, ordered_mcs, library_norm=apply_lib_norm
            )

            mc_pearson, mc_spearman = _columnwise_correlations(pb_pred, pb_true)
            metrics["metacell_peak_pearson_mean"] = float(np.nanmean(mc_pearson))
            metrics["metacell_peak_spearman_mean"] = float(np.nanmean(mc_spearman))

            if "peak_type" in pred_var.columns:
                peak_types = pred_var["peak_type"].astype(str).to_numpy()
                for peak_type in sorted(np.unique(peak_types)):
                    type_mask = peak_types == peak_type
                    metrics[f"metacell_peak_pearson_{peak_type}"] = float(
                        np.nanmean(mc_pearson[type_mask])
                    )

            metrics["metacell_top1_retrieval_acc"] = _symmetric_top1_retrieval(pb_pred, pb_true)

    if cell_type_key in pred_obs.columns:
        ct_labels = pred_obs[cell_type_key].astype(str).to_numpy()
        ordered_cts = sorted(np.unique(ct_labels).tolist())
        if len(ordered_cts) >= 2:
            pb_pred_ct = np.vstack(
                [np.log1p(pred_raw[ct_labels == ct].mean(axis=0)) for ct in ordered_cts]
            )
            pb_true_ct = _pseudobulk_log1p_cpm(
                true_raw, ct_labels, ordered_cts, library_norm=apply_lib_norm
            )
            metrics["cell_type_top1_retrieval_acc"] = _symmetric_top1_retrieval(
                pb_pred_ct, pb_true_ct
            )

    return metrics
