"""Evaluation metrics comparing predicted scATAC vs. paired ground-truth scATAC."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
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


def _pseudobulk_by_label(mat: np.ndarray, labels: np.ndarray, uniq: list[str]) -> np.ndarray:
    return np.vstack([mat[labels == u].mean(axis=0) for u in uniq])


def evaluate_predictions(
    pred_atac: ad.AnnData,
    true_atac: ad.AnnData,
    *,
    metacell_key: str = "metacell_id",
    cell_type_key: str = "cell_type",
) -> dict[str, float]:
    """Evaluate predicted vs. ground-truth paired scATAC at both metacell and single-cell levels.

    Metrics focus on cross-state (per-peak) discrimination—the quantity that matters most
    for RNA-ATAC cross-modal integration—as well as top-1 metacell retrieval accuracy
    using per-peak z-scored profiles (constitutive baseline removed).
    """
    common_cells = pred_atac.obs_names.intersection(true_atac.obs_names)
    common_peaks = pred_atac.var_names.intersection(true_atac.var_names)
    if len(common_cells) == 0 or len(common_peaks) == 0:
        raise ValueError("No overlapping cells or peaks between predicted and true ATAC AnnData.")

    p_sub = pred_atac[common_cells, common_peaks]
    t_sub = true_atac[common_cells, common_peaks]

    pred_x = np.log1p(np.maximum(_to_dense(p_sub.X), 0.0))
    true_x = np.log1p(np.maximum(_to_dense(t_sub.X), 0.0))

    cell_r, cell_rho = _columnwise_corr(pred_x, true_x)
    metrics: dict[str, float] = {
        "n_cells": float(len(common_cells)),
        "n_peaks": float(len(common_peaks)),
        "cell_peak_pearson_mean": float(np.nanmean(cell_r)),
        "cell_peak_spearman_mean": float(np.nanmean(cell_rho)),
    }

    # Stratify by peak_type (e.g., promoter vs distal) if annotated.
    if "peak_type" in p_sub.var.columns:
        ptypes = p_sub.var["peak_type"].astype(str).to_numpy()
        for ptype in sorted(np.unique(ptypes)):
            mask = ptypes == ptype
            metrics[f"cell_peak_pearson_{ptype}"] = float(np.nanmean(cell_r[mask]))

    # Metacell-level evaluation + cross-modal metacell retrieval accuracy.
    if metacell_key in p_sub.obs.columns:
        labels = p_sub.obs[metacell_key].astype(str).to_numpy()
        uniq = sorted(np.unique(labels).tolist())
        if len(uniq) >= 2:
            pb_pred = _pseudobulk_by_label(pred_x, labels, uniq)
            pb_true = _pseudobulk_by_label(true_x, labels, uniq)

            mc_r, mc_rho = _columnwise_corr(pb_pred, pb_true)
            metrics["metacell_peak_pearson_mean"] = float(np.nanmean(mc_r))
            metrics["metacell_peak_spearman_mean"] = float(np.nanmean(mc_rho))

            if "peak_type" in p_sub.var.columns:
                ptypes = p_sub.var["peak_type"].astype(str).to_numpy()
                for ptype in sorted(np.unique(ptypes)):
                    mask = ptypes == ptype
                    metrics[f"metacell_peak_pearson_{ptype}"] = float(np.nanmean(mc_r[mask]))

            # Cross-modal metacell retrieval after removing per-peak constitutive mean.
            zp = (pb_pred - pb_pred.mean(axis=0, keepdims=True)) / np.maximum(
                pb_pred.std(axis=0, keepdims=True), 1e-6
            )
            zt = (pb_true - pb_true.mean(axis=0, keepdims=True)) / np.maximum(
                pb_true.std(axis=0, keepdims=True), 1e-6
            )
            zp /= np.maximum(np.linalg.norm(zp, axis=1, keepdims=True), 1e-9)
            zt /= np.maximum(np.linalg.norm(zt, axis=1, keepdims=True), 1e-9)
            sim = zp @ zt.T
            top1_acc = float(np.mean(np.argmax(sim, axis=1) == np.arange(len(uniq))))
            metrics["metacell_top1_retrieval_acc"] = top1_acc

    # Cell-type-level retrieval accuracy (robust to over-clustering within homogeneous cell types).
    if cell_type_key in p_sub.obs.columns:
        ct_labels = p_sub.obs[cell_type_key].astype(str).to_numpy()
        ct_uniq = sorted(np.unique(ct_labels).tolist())
        if len(ct_uniq) >= 2:
            pb_pred_ct = _pseudobulk_by_label(pred_x, ct_labels, ct_uniq)
            pb_true_ct = _pseudobulk_by_label(true_x, ct_labels, ct_uniq)
            zp_ct = (pb_pred_ct - pb_pred_ct.mean(axis=0, keepdims=True)) / np.maximum(
                pb_pred_ct.std(axis=0, keepdims=True), 1e-6
            )
            zt_ct = (pb_true_ct - pb_true_ct.mean(axis=0, keepdims=True)) / np.maximum(
                pb_true_ct.std(axis=0, keepdims=True), 1e-6
            )
            zp_ct /= np.maximum(np.linalg.norm(zp_ct, axis=1, keepdims=True), 1e-9)
            zt_ct /= np.maximum(np.linalg.norm(zt_ct, axis=1, keepdims=True), 1e-9)
            metrics["cell_type_top1_retrieval_acc"] = float(
                np.mean(np.argmax(zp_ct @ zt_ct.T, axis=1) == np.arange(len(ct_uniq)))
            )

    return metrics
