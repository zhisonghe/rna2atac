"""Propagate metacell-level predicted ATAC profiles back to single cells."""

from __future__ import annotations

import warnings
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from rna2atac._matrix import as_csr_matrix, column_zscore

PropagationScale = Literal["linear", "log1p"]


def propagate_to_single_cells(
    metacell_atac: np.ndarray,
    weights: sp.csr_matrix | np.ndarray,
    peaks_df: pd.DataFrame,
    cell_obs: pd.DataFrame,
    metacell_names: list[str],
    *,
    metacell_labels: np.ndarray | None = None,
    scale: PropagationScale = "linear",
    protocol: str = "10x_scatac",
    weight_method: str = "knn_diffusion",
) -> ad.AnnData:
    """Propagate `(K x P)` metacell ATAC predictions to `(N x P)` single-cell profiles via `W`.

    Under `scale="linear"`, each cell's predicted accessibility is the posterior expectation
    `A_cell = W @ A_metacell`. Under `scale="log1p"`, blending occurs in `log1p` space:
    `A_cell = expm1(W @ log1p(A_metacell))`.

    Populates two integration-ready layers on the returned `AnnData`:
      - `layers["log1p"]`: `log1p`-transformed predicted accessibility.
      - `layers["zscore"]`: per-peak z-scored across cells (strips constitutive accessibility).

    Args:
        metacell_atac: Predicted metacell-by-peak matrix (`shape=(n_metacells, n_peaks)`).
        weights: Row-stochastic cell-by-metacell soft-membership matrix `W`.
        peaks_df: Target peak metadata (`peak_id`, `chrom`, `start`, `end`, ...).
        cell_obs: Per-cell metadata DataFrame aligned with rows of `weights`.
        metacell_names: Ordered metacell identifiers matching rows of `metacell_atac`.
        metacell_labels: Optional hard cluster assignment per cell stored in `.obs["metacell_id"]`.
        scale: Propagation space (`"linear"` or `"log1p"`).
        protocol: Protocol name recorded in `.uns["rna2atac"]`.
        weight_method: Weighting method name recorded in `.uns["rna2atac"]`.

    Returns:
        Single-cell predicted ATAC `anndata.AnnData`.

    Raises:
        ValueError: If metacell dimensions mismatch or `scale` is unsupported.
    """
    metacell_matrix = np.asarray(metacell_atac, dtype=np.float32)
    weight_matrix = as_csr_matrix(weights)

    if metacell_matrix.ndim != 2:
        raise ValueError(f"`metacell_atac` must be 2D (K, P), got shape {metacell_matrix.shape}.")
    if not np.all(np.isfinite(metacell_matrix)):
        raise ValueError("`metacell_atac` contains NaN or infinite values.")
    if weight_matrix.shape[0] == 0:
        raise ValueError("`weights` and `cell_obs` must contain at least 1 cell.")
    if weight_matrix.nnz > 0 and not np.all(np.isfinite(weight_matrix.data)):
        raise ValueError("`weights` contains NaN or infinite values.")
    if weight_matrix.nnz > 0 and np.any(weight_matrix.data < -1e-6):
        raise ValueError("`weights` contains negative membership weights.")
    row_sums = np.asarray(weight_matrix.sum(axis=1)).ravel().astype(np.float64)
    if np.any(row_sums <= 0.0):
        raise ValueError(
            "`weights` contains zero-sum row(s); every cell must have positive weight."
        )
    if float(np.max(np.abs(row_sums - 1.0))) > 1e-2:
        warnings.warn(
            "`weights` rows do not sum to 1.0 (max deviation > 1e-2); row-normalizing weights "
            "before propagation.",
            UserWarning,
            stacklevel=2,
        )
        weight_matrix = (sp.diags(1.0 / row_sums) @ weight_matrix).tocsr()
    if weight_matrix.shape[0] != len(cell_obs):
        raise ValueError(
            f"Shape mismatch: weights has N={weight_matrix.shape[0]} cells, "
            f"but cell_obs has N={len(cell_obs)} rows."
        )
    if weight_matrix.shape[1] != metacell_matrix.shape[0]:
        raise ValueError(
            f"Shape mismatch: weights has K={weight_matrix.shape[1]} metacells, "
            f"but metacell_atac has K={metacell_matrix.shape[0]}."
        )
    if metacell_matrix.shape[1] != len(peaks_df):
        raise ValueError(
            f"Shape mismatch: metacell_atac has P={metacell_matrix.shape[1]} peaks, "
            f"but peaks_df has P={len(peaks_df)} rows."
        )

    if scale == "linear":
        cell_atac = np.asarray(weight_matrix @ metacell_matrix, dtype=np.float32)
    elif scale == "log1p":
        log_metacell = np.log1p(np.maximum(metacell_matrix, 0.0))
        cell_atac = np.expm1(np.asarray(weight_matrix @ log_metacell, dtype=np.float32))
    else:
        raise ValueError(f"Unsupported propagation scale={scale!r}. Use 'linear' or 'log1p'.")

    obs_df = cell_obs.copy()
    if metacell_labels is not None:
        if len(metacell_labels) != len(cell_obs):
            raise ValueError(
                f"Length mismatch: metacell_labels has {len(metacell_labels)} entries, "
                f"expected {len(cell_obs)}."
            )
        valid_mc_set = set(metacell_names)
        unknown_labels = {
            str(lbl) for lbl in metacell_labels if pd.notna(lbl) and str(lbl) not in valid_mc_set
        }
        if unknown_labels:
            raise ValueError(
                f"`metacell_labels` contains labels not present in `metacell_names`: "
                f"{sorted(unknown_labels)[:5]}."
            )
        obs_df["metacell_id"] = pd.Categorical(metacell_labels, categories=metacell_names)

    var_df = peaks_df.copy()
    if "peak_id" in var_df.columns:
        var_df.index = var_df["peak_id"].astype(str)
    var_df.index.name = "peak_id"

    pred_adata = ad.AnnData(X=cell_atac, obs=obs_df, var=var_df)
    log1p_matrix = np.log1p(np.maximum(cell_atac, 0.0)).astype(np.float64)
    pred_adata.layers["log1p"] = log1p_matrix.astype(np.float32)
    pred_adata.layers["zscore"] = column_zscore(log1p_matrix).astype(np.float32)
    pred_adata.obsm["metacell_weights"] = weight_matrix.astype(np.float32)
    pred_adata.uns["rna2atac"] = {
        "protocol": protocol,
        "weight_method": weight_method,
        "propagation_scale": scale,
        "metacell_names": list(metacell_names),
        "metacell_atac": metacell_matrix,
    }
    return pred_adata
