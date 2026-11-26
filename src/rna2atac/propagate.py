"""Propagate metacell-level predicted ATAC profiles back to single cells."""

from __future__ import annotations

from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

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
    """Propagate (K x P) metacell ATAC predictions to (N x P) single-cell profiles via W.

    Under `scale="linear"`, each cell's predicted accessibility is the posterior expectation:
        A_cell = W @ A_metacell
    Under `scale="log1p"`, interpolation is done in log1p space:
        A_cell = expm1(W @ log1p(A_metacell))

    Also populates two integration-ready layers:
      - `layers["log1p"]`: log1p-transformed predicted accessibility
      - `layers["zscore"]`: per-peak z-scored across cells (strips constitutive baseline)
    """
    mc_mat = np.asarray(metacell_atac, dtype=np.float32)
    w_mat = weights.tocsr() if sp.issparse(weights) else sp.csr_matrix(weights)

    if w_mat.shape[1] != mc_mat.shape[0]:
        raise ValueError(
            f"Shape mismatch: weights has K={w_mat.shape[1]} metacells, "
            f"but metacell_atac has K={mc_mat.shape[0]}."
        )

    if scale == "linear":
        cell_atac = np.asarray(w_mat @ mc_mat, dtype=np.float32)
    elif scale == "log1p":
        log_mc = np.log1p(np.maximum(mc_mat, 0.0))
        cell_atac = np.expm1(np.asarray(w_mat @ log_mc, dtype=np.float32))
    else:
        raise ValueError(f"Unsupported propagation scale={scale!r}. Use 'linear' or 'log1p'.")

    obs = cell_obs.copy()
    if metacell_labels is not None:
        obs["metacell_id"] = pd.Categorical(metacell_labels, categories=metacell_names)

    var = peaks_df.copy()
    if "peak_id" in var.columns:
        var.index = var["peak_id"].astype(str)
    var.index.name = "peak_id"

    pred_adata = ad.AnnData(X=cell_atac, obs=obs, var=var)
    log1p_mat = np.log1p(np.maximum(cell_atac, 0.0)).astype(np.float32)
    pred_adata.layers["log1p"] = log1p_mat

    # Per-peak z-score across cells: removes constitutive sequence-driven accessibility
    # so cross-modal integration emphasizes cell-state-specific regulatory variation.
    mean_p = log1p_mat.mean(axis=0, keepdims=True)
    std_p = log1p_mat.std(axis=0, keepdims=True)
    std_p = np.where(std_p < 1e-6, 1.0, std_p)
    pred_adata.layers["zscore"] = ((log1p_mat - mean_p) / std_p).astype(np.float32)

    pred_adata.obsm["metacell_weights"] = w_mat.astype(np.float32)
    pred_adata.uns["rna2atac"] = {
        "protocol": protocol,
        "weight_method": weight_method,
        "propagation_scale": scale,
        "metacell_names": list(metacell_names),
        "metacell_atac": mc_mat,
    }
    return pred_adata
