"""Evaluation metrics comparing predicted scATAC vs. paired ground-truth scATAC."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from rna2atac._matrix import (
    Float64Array,
    as_csr_matrix,
    as_dataframe,
    as_dense_float64,
    column_zscore,
    l2_normalize_rows,
    valid_label_mask,
)
from rna2atac.ccres import annotate_ccre_peak_overlaps, map_atac_to_ccres

OpenScoreAgg = Literal["max_group", "mean", "p95"]


@dataclass
class OpenCCRERecoveryResult:
    """Results of unbiased open-vs-closed ENCODE cCRE peak-overlap benchmarking.

    Attributes:
        overall_table: Per-cCRE-class summary (`all`, `PLS`, `pELS`, `dELS`, ...) containing
            threshold-free (`auprc`, `auroc`, `spearman_vs_atac_frac`) and matched-budget
            overlap metrics (`precision_at_n`, `fold_enrichment_at_n`, `odds_ratio_at_n`,
            `log10_p_at_n`, `jaccard_at_n`, `closed_fpr_at_open_median`).
        per_cell_type_table: Optional per-cell-type differential peak-recovery table controlling
            for constitutive sequence-only openness (`auroc_matched_ct` vs.
            `auroc_mismatched_ct_mean` negative control).
        ccre_scores_df: Per-cCRE table of predicted openness scores and measured peak-overlap
            annotations for downstream inspection and PR/ROC curve plotting.
        metadata: Benchmark parameters (aggregation method, overlap cutoff, class filters).
    """

    overall_table: pd.DataFrame
    per_cell_type_table: pd.DataFrame | None
    ccre_scores_df: pd.DataFrame
    metadata: dict[str, object]
    cross_ct_auroc_matrix: pd.DataFrame | None = None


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
        valid_ct, ct_labels_all = valid_label_mask(pred_obs[cell_type_key])
        if int(valid_ct.sum()) >= 2:
            ct_labels = ct_labels_all[valid_ct]
            ordered_cts = sorted(np.unique(ct_labels).tolist())
            if len(ordered_cts) >= 2:
                pred_raw_ct = pred_raw[valid_ct]
                true_raw_ct = true_raw[valid_ct]
                pb_pred_ct = np.vstack(
                    [np.log1p(pred_raw_ct[ct_labels == ct].mean(axis=0)) for ct in ordered_cts]
                )
                pb_true_ct = _pseudobulk_log1p_cpm(
                    true_raw_ct, ct_labels, ordered_cts, library_norm=apply_lib_norm
                )
                metrics["cell_type_top1_retrieval_acc"] = _symmetric_top1_retrieval(
                    pb_pred_ct, pb_true_ct
                )

    return metrics


def _binary_recovery_metrics(
    scores: Float64Array,
    is_open: np.ndarray,
    atac_open_frac: Float64Array | None = None,
) -> dict[str, float]:
    """Compute threshold-free and matched-budget peak-overlap enrichment metrics."""
    y_true = np.asarray(is_open, dtype=bool)
    score_vec = np.asarray(scores, dtype=np.float64)
    n_total = int(len(y_true))
    n_open = int(np.sum(y_true))
    n_closed = n_total - n_open
    base_rate = n_open / n_total if n_total > 0 else float("nan")

    out: dict[str, float] = {
        "n_ccres": float(n_total),
        "n_called_open": float(n_open),
        "called_open_frac": float(base_rate),
        "auprc": float("nan"),
        "auroc": float("nan"),
        "precision_at_n": float("nan"),
        "fold_enrichment_at_n": float("nan"),
        "odds_ratio_at_n": float("nan"),
        "log10_p_at_n": float("nan"),
        "jaccard_at_n": float("nan"),
        "closed_fpr_at_open_median": float("nan"),
        "spearman_vs_atac_frac": float("nan"),
    }
    if n_open == 0 or n_closed == 0 or np.std(score_vec) < 1e-12:
        return out

    out["auprc"] = float(average_precision_score(y_true.astype(np.int32), score_vec))
    out["auroc"] = float(roc_auc_score(y_true.astype(np.int32), score_vec))

    # Matched-budget top-N overlap where N = number of truly called open cCREs.
    top_n_indices = np.argpartition(-score_vec, kth=n_open - 1)[:n_open]
    tp = int(np.sum(y_true[top_n_indices]))
    fp = n_open - tp
    fn = n_open - tp
    tn = n_closed - fp

    precision_at_n = tp / float(n_open)
    out["precision_at_n"] = float(precision_at_n)
    out["fold_enrichment_at_n"] = (
        float(precision_at_n / base_rate) if base_rate > 0 else float("nan")
    )
    # Haldane-Anscombe 0.5 continuity correction when any contingency cell is zero.
    if fp == 0 or fn == 0 or tp == 0 or tn == 0:
        odds_ratio = ((tp + 0.5) * (tn + 0.5)) / ((fp + 0.5) * (fn + 0.5))
    else:
        odds_ratio = (tp * tn) / (fp * fn)
    out["odds_ratio_at_n"] = float(odds_ratio)

    # Exact one-sided hypergeometric log10(p) without float64 underflow to 0.0.
    log_p = float(hypergeom.logsf(tp - 1, n_total, n_open, n_open))
    out["log10_p_at_n"] = float(log_p / np.log(10.0))

    union = tp + fp + fn
    out["jaccard_at_n"] = float(tp / union) if union > 0 else 0.0

    # Sequoia-style negatives check: share of closed cCREs exceeding the median open cCRE score.
    open_median = float(np.median(score_vec[y_true]))
    out["closed_fpr_at_open_median"] = float(np.mean(score_vec[~y_true] > open_median))

    if atac_open_frac is not None and np.std(atac_open_frac) > 1e-12:
        out["spearman_vs_atac_frac"] = float(spearmanr(score_vec, atac_open_frac).statistic)

    return out


def evaluate_open_ccre_recovery(
    pred_atac: ad.AnnData,
    measured_atac: ad.AnnData,
    *,
    min_overlap_bp: int = 50,
    score_agg: OpenScoreAgg = "max_group",
    group_key: str = "metacell_id",
    cell_type_key: str = "cell_type",
    cell_type_ccre_classes: Sequence[str] | None = ("dELS",),
    min_ct_open_frac: float = 0.05,
    min_ct_fold_change: float = 2.0,
    min_ct_peaks: int = 10,
) -> OpenCCRERecoveryResult:
    """Evaluate how well predicted openness over unbiased ENCODE cCREs recovers called ATAC peaks.

    Tests two complementary aspects of sequence-to-ATAC fidelity:
      1. **Tissue-level open vs. closed (`overall_table`):** Stratified across `"all"` and each
         ENCODE cCRE class (`PLS`, `pELS`, `dELS`, `CA-CTCF`, ...) so constitutive promoters do
         not mask distal enhancer accuracy.
      2. **Cell-type-specific peak recovery (`per_cell_type_table`):** Controls for sequence-only
         constitutive openness by testing whether each cell type's *differential* predicted score
         (`log1p(pred_ct) - mean_other log1p(pred_other)`) recovers that cell type's specific
         called ATAC peaks better than mismatched cell types (negative control).

    Args:
        pred_atac: Predicted single-cell ATAC `AnnData` covering an unbiased set of ENCODE cCREs
            (both open and closed; `.var` must have `chrom`, `start`, `end`).
        measured_atac: Measured peak-level scATAC `AnnData` containing called peaks in `.var`
            (`chrom`, `start`, `end`) and fragment counts in `.X`.
        min_overlap_bp: Minimum bp overlap to consider a cCRE covered by a called ATAC peak.
        score_agg: How to aggregate per-cell predicted accessibility into a single tissue-level
            openness score per cCRE:
              - `"max_group"` *(default)*: max group-mean `log1p(pred)` across `group_key`
                (or `cell_type_key` if `group_key` is absent), preserving rare-lineage enhancers.
              - `"mean"`: global mean `log1p(pred)` across all cells.
              - `"p95"`: 95th percentile of `log1p(pred)` across cells.
        group_key: `.obs` column used by `score_agg="max_group"` (defaults to `"metacell_id"`).
        cell_type_key: `.obs` column with cell-type labels for cell-type-specific peak recovery.
        cell_type_ccre_classes: cCRE classes evaluated in `per_cell_type_table` (defaults to
            `("dELS",)` when present, falling back to all cCREs otherwise).
        min_ct_open_frac: Minimum fraction of cells open in cell type `c` for a cCRE to count as
            a cell-type-specific marker peak.
        min_ct_fold_change: Minimum fold enrichment `open_frac_c / (mean_other + 0.01)` for a
            cell-type-specific marker peak.
        min_ct_peaks: Minimum number of cell-type-specific peaks required to score a cell type.

    Returns:
        `OpenCCRERecoveryResult` with `overall_table`, `per_cell_type_table`, `ccre_scores_df`,
        and `metadata`.
    """
    pred_var = as_dataframe(pred_atac.var).copy().reset_index(drop=True)
    if "peak_id" not in pred_var.columns:
        pred_var["peak_id"] = pred_atac.var_names.astype(str).to_numpy()
    for required_col in ("chrom", "start", "end"):
        if required_col not in pred_var.columns:
            raise ValueError(f"`pred_atac.var` must contain column {required_col!r}.")

    # Step 1: Annotate exact interval overlap with called ATAC peaks (`min_overlap_bp`).
    annotated = annotate_ccre_peak_overlaps(pred_var, measured_atac, min_overlap_bp=min_overlap_bp)

    # Step 2: Map measured ATAC counts onto all target cCREs (including closed zeros).
    common_cells = pred_atac.obs_names.intersection(measured_atac.obs_names)
    atac_for_mapping = measured_atac[common_cells] if len(common_cells) > 0 else measured_atac
    mapped_ccre_atac: ad.AnnData | None = None
    atac_open_frac: Float64Array | None = None
    try:
        mapped_ccre_atac = map_atac_to_ccres(
            atac_for_mapping,
            pred_var,
            min_overlap_bp=min_overlap_bp,
            drop_empty_ccres=False,
        )
        mapped_csr = as_csr_matrix(mapped_ccre_atac.X, dtype=np.float32)
        atac_open_frac = np.asarray((mapped_csr > 0).sum(axis=0)).ravel().astype(np.float64) / max(
            1, mapped_ccre_atac.n_obs
        )
    except ValueError:
        atac_open_frac = np.zeros(len(pred_var), dtype=np.float64)

    # Step 3: Aggregate per-cell predicted accessibility to a tissue-level openness score per cCRE.
    pred_log1p = np.maximum(as_dense_float64(pred_atac.X), 0.0)
    np.log1p(pred_log1p, out=pred_log1p)
    pred_mean = pred_log1p.mean(axis=0)

    pred_obs = as_dataframe(pred_atac.obs)
    active_group_key = (
        group_key
        if group_key in pred_obs.columns
        else (cell_type_key if cell_type_key in pred_obs.columns else None)
    )

    pred_p95: Float64Array | None = None
    if score_agg == "p95" or active_group_key is None:
        pred_p95 = np.percentile(pred_log1p, 95, axis=0)

    if active_group_key is not None:
        valid_grp, grp_clean = valid_label_mask(pred_obs[active_group_key])
        unique_groups = sorted(np.unique(grp_clean[valid_grp]).tolist())
        if unique_groups:
            group_means = np.vstack(
                [pred_log1p[valid_grp & (grp_clean == grp)].mean(axis=0) for grp in unique_groups]
            )
            pred_max_group = group_means.max(axis=0)
        else:
            if pred_p95 is None:
                pred_p95 = np.percentile(pred_log1p, 95, axis=0)
            pred_max_group = pred_p95
    else:
        if pred_p95 is None:
            pred_p95 = np.percentile(pred_log1p, 95, axis=0)
        pred_max_group = pred_p95

    if score_agg == "max_group":
        primary_score = pred_max_group
    elif score_agg == "mean":
        primary_score = pred_mean
    elif score_agg == "p95":
        if pred_p95 is None:
            pred_p95 = np.percentile(pred_log1p, 95, axis=0)
        primary_score = pred_p95
    else:
        raise ValueError(f"Unknown score_agg={score_agg!r}; use 'max_group', 'mean', or 'p95'.")

    annotated["pred_score"] = primary_score
    annotated["pred_max_group"] = pred_max_group
    annotated["pred_mean"] = pred_mean
    if pred_p95 is not None:
        annotated["pred_p95"] = pred_p95
    annotated["atac_open_frac"] = atac_open_frac

    # Step 4: Stratified tissue-level recovery metrics across all cCREs and per cCRE class.
    class_col = (
        "ccre_primary"
        if "ccre_primary" in annotated.columns
        else ("peak_type" if "peak_type" in annotated.columns else None)
    )
    overall_rows: list[dict[str, object]] = [
        {
            "ccre_class": "all",
            **_binary_recovery_metrics(
                primary_score,
                annotated["overlaps_called_peak"].to_numpy(dtype=bool),
                atac_open_frac,
            ),
        }
    ]
    if class_col is not None:
        class_values = annotated[class_col].astype(str).to_numpy()
        for cls_name in sorted(np.unique(class_values).tolist()):
            cls_mask = class_values == cls_name
            overall_rows.append(
                {
                    "ccre_class": cls_name,
                    **_binary_recovery_metrics(
                        primary_score[cls_mask],
                        annotated["overlaps_called_peak"].to_numpy(dtype=bool)[cls_mask],
                        atac_open_frac[cls_mask] if atac_open_frac is not None else None,
                    ),
                }
            )
    overall_table = pd.DataFrame(overall_rows).set_index("ccre_class")
    # Benjamini-Hochberg FDR across disjoint per-class rows only (excluding aggregate "all").
    log10_ps = overall_table["log10_p_at_n"].to_numpy(dtype=np.float64)
    fdr_vals = np.full_like(log10_ps, np.nan)
    is_subclass = overall_table.index.astype(str).to_numpy() != "all"
    target_mask = is_subclass if np.any(is_subclass) else np.ones(len(log10_ps), dtype=bool)
    finite_idx = np.flatnonzero(target_mask & np.isfinite(log10_ps))
    if finite_idx.size > 0:
        pvals = np.power(10.0, np.clip(log10_ps[finite_idx], -300.0, 0.0))
        order = np.argsort(pvals)
        ranks = np.arange(1, len(pvals) + 1, dtype=np.float64)
        adj = np.minimum.accumulate((pvals[order] * len(pvals) / ranks)[::-1])[::-1]
        fdr_sub = np.empty_like(pvals)
        fdr_sub[order] = np.clip(adj, 0.0, 1.0)
        fdr_vals[finite_idx] = fdr_sub
    overall_table["fdr_at_n"] = fdr_vals

    # Step 5: Per-cell-type differential peak recovery (matched vs. mismatched cell-type control).
    per_ct_table: pd.DataFrame | None = None
    cross_ct_auroc_df: pd.DataFrame | None = None
    if (
        mapped_ccre_atac is not None
        and len(common_cells) > 0
        and cell_type_key in pred_obs.columns
        and cell_type_key in as_dataframe(measured_atac.obs).columns
    ):
        pred_common = pred_atac[common_cells]
        valid_ct, ct_labels_all = valid_label_mask(as_dataframe(pred_common.obs)[cell_type_key])
        ct_labels = ct_labels_all[valid_ct]
        ordered_cts = sorted(np.unique(ct_labels).tolist())

        if int(valid_ct.sum()) >= 2 and len(ordered_cts) >= 2:
            pred_common_log = np.log1p(np.maximum(as_dense_float64(pred_common[valid_ct].X), 0.0))
            if len(ordered_cts) == 2:
                warnings.warn(
                    "Only 2 cell types are present; per-cell-type differential scores are exact "
                    "negations (`delta[0] = -delta[1]`), so `auroc_mismatched_ct_mean` equals "
                    "`1 - auroc_matched_ct`.",
                    UserWarning,
                    stacklevel=2,
                )
            if (
                cell_type_ccre_classes is not None
                and class_col is not None
                and np.any(annotated[class_col].isin(set(cell_type_ccre_classes)).to_numpy())
            ):
                ct_eval_mask = annotated[class_col].isin(set(cell_type_ccre_classes)).to_numpy()
            else:
                ct_eval_mask = np.ones(len(annotated), dtype=bool)

            mapped_csr = as_csr_matrix(mapped_ccre_atac.X, dtype=np.float32)[valid_ct][
                :, ct_eval_mask
            ]
            called_mask_sub = annotated["overlaps_called_peak"].to_numpy(dtype=bool)[ct_eval_mask]
            pred_log_sub = pred_common_log[:, ct_eval_mask]

            n_cts = len(ordered_cts)
            n_eval_ccres = int(np.sum(ct_eval_mask))
            obs_open_by_ct = np.zeros((n_cts, n_eval_ccres), dtype=np.float64)
            pred_mean_by_ct = np.zeros((n_cts, n_eval_ccres), dtype=np.float64)
            for ct_idx, ct_name in enumerate(ordered_cts):
                ct_cells = np.flatnonzero(ct_labels == ct_name)
                obs_open_by_ct[ct_idx] = np.asarray(
                    (mapped_csr[ct_cells] > 0).sum(axis=0)
                ).ravel().astype(np.float64) / max(1, len(ct_cells))
                pred_mean_by_ct[ct_idx] = pred_log_sub[ct_cells].mean(axis=0)

            # Strip constitutive sequence-only openness via cross-cell-type differential score.
            delta_pred_by_ct = np.zeros_like(pred_mean_by_ct)
            for ct_idx in range(n_cts):
                other_mask = np.arange(n_cts) != ct_idx
                delta_pred_by_ct[ct_idx] = pred_mean_by_ct[ct_idx] - pred_mean_by_ct[
                    other_mask
                ].mean(axis=0)

            ct_rows: list[dict[str, object]] = []
            auroc_matrix_rows: dict[str, list[float]] = {}
            for ct_idx, ct_name in enumerate(ordered_cts):
                other_mask = np.arange(n_cts) != ct_idx
                other_open_mean = obs_open_by_ct[other_mask].mean(axis=0)
                fc = obs_open_by_ct[ct_idx] / (other_open_mean + 0.01)
                ct_specific = (
                    called_mask_sub
                    & (obs_open_by_ct[ct_idx] >= min_ct_open_frac)
                    & (fc >= min_ct_fold_change)
                )
                n_spec = int(np.sum(ct_specific))
                if n_spec < min_ct_peaks or n_spec >= n_eval_ccres:
                    continue

                matched_metrics = _binary_recovery_metrics(
                    delta_pred_by_ct[ct_idx],
                    ct_specific,
                    obs_open_by_ct[ct_idx],
                )
                mismatch_aurocs: list[float] = []
                mismatch_auprcs: list[float] = []
                row_aurocs: list[float] = []
                for other_idx in range(n_cts):
                    if other_idx == ct_idx:
                        row_aurocs.append(float(matched_metrics["auroc"]))
                        continue
                    mm = _binary_recovery_metrics(delta_pred_by_ct[other_idx], ct_specific)
                    mismatch_aurocs.append(mm["auroc"])
                    mismatch_auprcs.append(mm["auprc"])
                    row_aurocs.append(float(mm["auroc"]))
                auroc_matrix_rows[ct_name] = row_aurocs

                matched_auroc = matched_metrics["auroc"]
                ct_rows.append(
                    {
                        "cell_type": ct_name,
                        "n_eval_ccres": float(n_eval_ccres),
                        "n_ct_specific_peaks": float(n_spec),
                        "auprc_matched_ct": matched_metrics["auprc"],
                        "auprc_mismatched_ct_mean": float(np.nanmean(mismatch_auprcs)),
                        "auroc_matched_ct": matched_auroc,
                        "auroc_mismatched_ct_mean": float(np.nanmean(mismatch_aurocs)),
                        "precision_at_n": matched_metrics["precision_at_n"],
                        "fold_enrichment_at_n": matched_metrics["fold_enrichment_at_n"],
                        "odds_ratio_at_n": matched_metrics["odds_ratio_at_n"],
                        "log10_p_at_n": matched_metrics["log10_p_at_n"],
                        "is_best_matched_ct": bool(
                            all(matched_auroc > other_auc for other_auc in mismatch_aurocs)
                        ),
                    }
                )

            if ct_rows:
                per_ct_table = pd.DataFrame(ct_rows).set_index("cell_type")
                scored_cts = [str(c) for c in per_ct_table.index.tolist()]
                col_pos = [ordered_cts.index(c) for c in scored_cts]
                cross_ct_auroc_df = pd.DataFrame(
                    {
                        ct_col: [auroc_matrix_rows[ct_row][c_idx] for ct_row in scored_cts]
                        for ct_col, c_idx in zip(scored_cts, col_pos, strict=True)
                    },
                    index=pd.Index(scored_cts, name="measured_cell_type"),
                )

    return OpenCCRERecoveryResult(
        overall_table=overall_table,
        per_cell_type_table=per_ct_table,
        ccre_scores_df=annotated,
        cross_ct_auroc_matrix=cross_ct_auroc_df,
        metadata={
            "min_overlap_bp": int(min_overlap_bp),
            "score_agg": score_agg,
            "group_key": active_group_key,
            "cell_type_key": cell_type_key,
            "cell_type_ccre_classes": (
                list(cell_type_ccre_classes) if cell_type_ccre_classes is not None else None
            ),
            "min_ct_open_frac": float(min_ct_open_frac),
            "min_ct_fold_change": float(min_ct_fold_change),
        },
    )
