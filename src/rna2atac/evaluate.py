"""Evaluation metrics comparing predicted scATAC vs. paired ground-truth scATAC."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr


def _to_dense(x) -> np.ndarray:
    return x.toarray().astype(np.float64) if sp.issparse(x) else np.asarray(x, dtype=np.float64)


def _columnwise_corr(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-column (per-peak) Pearson and Spearman correlations across observations."""
    n_cols = a.shape[1]
    pearsons = np.full(n_cols, np.nan, dtype=np.float64)
    spearmans = np.full(n_cols, np.nan, dtype=np.float64)
    for j in range(n_cols):
        aj, bj = a[:, j], b[:, j]
        if np.std(aj) < 1e-9 or np.std(bj) < 1e-9:
            continue
        pearsons[j] = pearsonr(aj, bj).statistic
        spearmans[j] = spearmanr(aj, bj).statistic
    return pearsons, spearmans


def _pseudobulk_log1p_cpm(
    raw_counts: np.ndarray,
    labels: np.ndarray,
    uniq: list[str],
    *,
    library_norm: bool = True,
    target_sum: float = 1e4,
) -> np.ndarray:
    """Compute pseudobulk profile per group as log1p(CPM_sum) rather than mean(log1p(raw))."""
    rows = []
    for u in uniq:
        grp = raw_counts[labels == u]
        summed = grp.sum(axis=0)
        if library_norm:
            tot = float(summed.sum())
            if tot > 0:
                summed = (summed / tot) * target_sum
        else:
            summed = grp.mean(axis=0)
        rows.append(np.log1p(np.maximum(summed, 0.0)))
    return np.vstack(rows)


def _symmetric_top1_retrieval(pb_pred: np.ndarray, pb_true: np.ndarray) -> float:
    """Symmetric top-1 retrieval accuracy after removing per-peak constitutive baseline."""
    std_p = pb_pred.std(axis=0, keepdims=True)
    std_t = pb_true.std(axis=0, keepdims=True)
    zp = (pb_pred - pb_pred.mean(axis=0, keepdims=True)) / np.where(std_p < 1e-6, 1.0, std_p)
    zt = (pb_true - pb_true.mean(axis=0, keepdims=True)) / np.where(std_t < 1e-6, 1.0, std_t)
    zp /= np.maximum(np.linalg.norm(zp, axis=1, keepdims=True), 1e-9)
    zt /= np.maximum(np.linalg.norm(zt, axis=1, keepdims=True), 1e-9)
    sim = zp @ zt.T
    k = len(pb_pred)
    acc_p2t = float(np.mean(np.argmax(sim, axis=1) == np.arange(k)))
    acc_t2p = float(np.mean(np.argmax(sim, axis=0) == np.arange(k)))
    return 0.5 * (acc_p2t + acc_t2p)


def evaluate_predictions(
    pred_atac: ad.AnnData,
    true_atac: ad.AnnData,
    *,
    metacell_key: str = "metacell_id",
    cell_type_key: str = "cell_type",
    library_norm_true: bool = True,
) -> dict[str, float]:
    """Evaluate predicted vs. ground-truth paired scATAC at both metacell and single-cell levels.

    Applies library-size normalization (`library_norm_true=True`) to `true_atac` before
    `log1p` (skipped automatically if `true_atac` was already library-normalized during
    wKNN denoising) and builds metacell pseudobulks as `log1p(library_normalized_sum)`.
    """
    common_cells = pred_atac.obs_names.intersection(true_atac.obs_names)
    common_peaks = pred_atac.var_names.intersection(true_atac.var_names)
    if len(common_cells) == 0 or len(common_peaks) == 0:
        raise ValueError("No overlapping cells or peaks between predicted and true ATAC AnnData.")

    p_sub = pred_atac[common_cells, common_peaks]
    t_sub = true_atac[common_cells, common_peaks]

    pred_raw = np.maximum(_to_dense(p_sub.X), 0.0)
    true_raw = np.maximum(_to_dense(t_sub.X), 0.0)

    already_lib_normed = bool(
        "wknn_denoise" in true_atac.uns and true_atac.uns["wknn_denoise"].get("library_norm", False)
    )
    do_lib_norm = library_norm_true and not already_lib_normed

    pred_x = np.log1p(pred_raw)
    if do_lib_norm:
        row_sums = true_raw.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        true_x = np.log1p((true_raw / row_sums) * 1e4)
    else:
        true_x = np.log1p(true_raw)

    cell_r, cell_rho = _columnwise_corr(pred_x, true_x)
    metrics: dict[str, float] = {
        "n_cells": float(len(common_cells)),
        "n_peaks": float(len(common_peaks)),
        "n_peaks_valid": float(np.sum(~np.isnan(cell_r))),
        "cell_peak_pearson_mean": float(np.nanmean(cell_r)),
        "cell_peak_spearman_mean": float(np.nanmean(cell_rho)),
    }

    if "peak_type" in p_sub.var.columns:
        ptypes = p_sub.var["peak_type"].astype(str).to_numpy()
        for ptype in sorted(np.unique(ptypes)):
            mask = ptypes == ptype
            metrics[f"cell_peak_pearson_{ptype}"] = float(np.nanmean(cell_r[mask]))

    if metacell_key in p_sub.obs.columns:
        labels = p_sub.obs[metacell_key].astype(str).to_numpy()
        uniq = sorted(np.unique(labels).tolist())
        if len(uniq) >= 2:
            pb_pred = np.vstack([np.log1p(pred_raw[labels == u].mean(axis=0)) for u in uniq])
            pb_true = _pseudobulk_log1p_cpm(true_raw, labels, uniq, library_norm=do_lib_norm)

            mc_r, mc_rho = _columnwise_corr(pb_pred, pb_true)
            metrics["metacell_peak_pearson_mean"] = float(np.nanmean(mc_r))
            metrics["metacell_peak_spearman_mean"] = float(np.nanmean(mc_rho))

            if "peak_type" in p_sub.var.columns:
                ptypes = p_sub.var["peak_type"].astype(str).to_numpy()
                for ptype in sorted(np.unique(ptypes)):
                    mask = ptypes == ptype
                    metrics[f"metacell_peak_pearson_{ptype}"] = float(np.nanmean(mc_r[mask]))

            metrics["metacell_top1_retrieval_acc"] = _symmetric_top1_retrieval(pb_pred, pb_true)

    if cell_type_key in p_sub.obs.columns:
        ct_labels = p_sub.obs[cell_type_key].astype(str).to_numpy()
        ct_uniq = sorted(np.unique(ct_labels).tolist())
        if len(ct_uniq) >= 2:
            pb_pred_ct = np.vstack([np.log1p(pred_raw[ct_labels == u].mean(axis=0)) for u in ct_uniq])
            pb_true_ct = _pseudobulk_log1p_cpm(true_raw, ct_labels, ct_uniq, library_norm=do_lib_norm)
            metrics["cell_type_top1_retrieval_acc"] = _symmetric_top1_retrieval(
                pb_pred_ct, pb_true_ct
            )

    return metrics
