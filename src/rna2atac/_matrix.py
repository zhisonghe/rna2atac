"""Shared, strictly typed matrix and AnnData table conversion helpers.

Centralizes sparse/dense conversions, row L2 normalization, and column z-scoring so
downstream modules stay concise, consistent, and cleanly typed under `mypy --strict`
despite `anndata`'s wide union types for `.X`, `.obs`, and `.var`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.sparse as sp

Float64Array = npt.NDArray[np.float64]
Float32Array = npt.NDArray[np.float32]
Int64Array = npt.NDArray[np.int64]


def as_csr_matrix(
    matrix: Any,
    *,
    dtype: npt.DTypeLike | None = None,
    copy: bool = False,
) -> sp.csr_matrix:
    """Convert any array-like or AnnData `.X` container into a `scipy.sparse.csr_matrix`.

    Args:
        matrix: Dense array, sparse matrix, or AnnData matrix backing store.
        dtype: Optional NumPy dtype to cast the resulting matrix data to.
        copy: Whether to force a copy when `matrix` is already a CSR matrix.

    Returns:
        A `scipy.sparse.csr_matrix` instance.

    Raises:
        ValueError: If `matrix` is `None`.
    """
    if matrix is None:
        raise ValueError("Expected a count or feature matrix, got None.")
    csr = matrix.tocsr(copy=copy) if sp.issparse(matrix) else sp.csr_matrix(np.asarray(matrix))
    if dtype is not None and csr.dtype != np.dtype(dtype):
        csr = csr.astype(dtype)
    return csr


def as_dense_float64(matrix: Any) -> Float64Array:
    """Convert any dense or sparse matrix to a contiguous 2D `float64` NumPy array.

    Args:
        matrix: Dense array, sparse matrix, or AnnData `.X` backing store.

    Returns:
        Two-dimensional `float64` NumPy array.

    Raises:
        ValueError: If `matrix` is `None`.
    """
    if matrix is None:
        raise ValueError("Expected a matrix, got None.")
    if sp.issparse(matrix):
        return np.asarray(matrix.toarray(), dtype=np.float64)
    return np.asarray(matrix, dtype=np.float64)


def as_dataframe(table: Any) -> pd.DataFrame:
    """Narrow an AnnData `.obs` or `.var` attribute to a concrete `pandas.DataFrame`."""
    if isinstance(table, pd.DataFrame):
        return table
    return pd.DataFrame(table)


def l2_normalize_rows(matrix: Float64Array, *, eps: float = 1e-9) -> Float64Array:
    """Scale each row of a 2D matrix to unit L2 norm while leaving zero rows finite.

    Args:
        matrix: Two-dimensional numeric array of shape `(n_samples, n_features)`.
        eps: Minimum norm floor to avoid division by zero.

    Returns:
        Row-normalized `float64` array of the same shape.
    """
    row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.asarray(matrix / np.maximum(row_norms, eps), dtype=np.float64)


def column_zscore(matrix: Float64Array, *, eps: float = 1e-6) -> Float64Array:
    """Standardize each column to zero mean and unit variance (zero-variance columns -> 0).

    Used to strip constitutive sequence-driven accessibility across cells/metacells so
    alignment emphasizes cell-state-specific regulatory variation.

    Args:
        matrix: Two-dimensional numeric array of shape `(n_samples, n_features)`.
        eps: Threshold below which a column's standard deviation is treated as constant.

    Returns:
        Column-standardized `float64` array of the same shape.
    """
    col_mean = matrix.mean(axis=0, keepdims=True)
    col_std = matrix.std(axis=0, keepdims=True)
    safe_std = np.where(col_std < eps, 1.0, col_std)
    return np.asarray((matrix - col_mean) / safe_std, dtype=np.float64)


_MISSING_LABEL_TOKENS: frozenset[str] = frozenset({"", "nan", "none", "<na>", "na", "null"})


def valid_label_mask(raw_labels: np.ndarray | pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return `(valid_mask, cleaned_str_labels)` excluding `NaN`/`None`/empty placeholders."""
    arr = np.asarray(raw_labels, dtype=object)
    valid = np.ones(len(arr), dtype=bool)
    cleaned = np.empty(len(arr), dtype=object)
    for i, val in enumerate(arr):
        if pd.isna(val):
            valid[i] = False
            cleaned[i] = ""
        else:
            s = str(val).strip()
            if s.lower() in _MISSING_LABEL_TOKENS:
                valid[i] = False
                cleaned[i] = ""
            else:
                cleaned[i] = s
    return valid, cleaned.astype(str)
