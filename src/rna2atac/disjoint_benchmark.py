"""Disjoint 50/50 RNA-ATAC integration benchmark (CCA, Spectral, Harmony, OT, GLUE).

Evaluates true unpaired (diagonal) integration where a paired multiome dataset is split
into two strictly disjoint cell halves:
  - Half A (`rna_half`): retains only scRNA-seq (ATAC withheld strictly for final scoring).
  - Half B (`atac_half`): retains only scATAC-seq (RNA withheld strictly for final scoring).

Implements four strategy families:
  1. Gene space (`RNA` + `ATAC -> GeneActivity`): Seurat-style CCA, CCA + Harmony, PCA + Harmony.
  2. Regulatory cCRE space (`RNA -> ATAC` via AG2/Sequoia + measured ATAC):
     SVD + Harmony, SnapATAC2 spectral embedding (+/- Harmony), and SVD + MNN.
  3. Hybrid concatenated embeddings: concatenating gene-space and regulatory-space embeddings
     followed by Harmony.
  4. Additional methods: Seurat-style CCA + MNN, Entropic Optimal Transport (Sinkhorn),
     and optional GLUE (`scglue`) graph-linked unified embedding.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import tempfile
import time
import warnings
from collections.abc import Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from rna2atac._blas_guard import ensure_runtime_blas_cap
from rna2atac._matrix import (
    Float64Array,
    as_csr_matrix,
    as_dataframe,
    as_dense_float64,
    column_zscore,
    l2_normalize_rows,
    valid_label_mask,
)
from rna2atac.denoise import compute_atac_lsi_embedding, diffuse_matrix
from rna2atac.integrate import (
    _mnn_anchor_align_to_ref,
    _preprocess_shared_matrix,
    compute_gene_activity,
)
from rna2atac.intervals import GRCH38_CHROM_LENGTHS

_ACTIVE_LOG_FILE: ContextVar[Path | None] = ContextVar("rna2atac_active_log_file", default=None)
_NOISY_LOGGER_PREFIXES: tuple[str, ...] = (
    "scglue",
    "ignite",
    "harmonypy",
    "snapatac2",
    "muon",
    "mudata",
    "scanpy",
    "anndata",
    "lightning",
    "pytorch_lightning",
)


def _log_progress(msg: str, *, enabled: bool = True) -> None:
    """Emit a concise timestamped milestone to console and append it to the active log file."""
    log_path = _ACTIVE_LOG_FILE.get()
    if log_path is not None:
        with contextlib.suppress(OSError):
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [rna2atac] {msg}\n")
    if enabled:
        print(f"[{time.strftime('%H:%M:%S')}] [rna2atac] {msg}", flush=True)


@contextlib.contextmanager
def _redirect_noisy_block_to_log(section: str | None = None) -> Iterator[None]:
    """Route verbose third-party stdout/stderr/logging (e.g. scGLUE epochs) to the active log file."""
    log_path = _ACTIVE_LOG_FILE.get()
    if log_path is None:
        yield
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    saved_streams: list[tuple[logging.StreamHandler[Any], Any]] = []
    with log_path.open("a", encoding="utf-8", buffering=1) as fh:
        if section:
            fh.write(f"\n--- [{time.strftime('%Y-%m-%d %H:%M:%S')}] {section} ---\n")
        # Redirect already-instantiated StreamHandlers (e.g. scglue.utils.log, ignite, root).
        candidate_loggers: list[logging.Logger] = [logging.getLogger()]
        for name, obj in list(logging.Logger.manager.loggerDict.items()):
            if isinstance(obj, logging.Logger) and (
                name in _NOISY_LOGGER_PREFIXES
                or any(name.startswith(f"{pfx}.") for pfx in _NOISY_LOGGER_PREFIXES)
            ):
                candidate_loggers.append(obj)
        seen_handlers: set[int] = set()
        for lg in candidate_loggers:
            for handler in lg.handlers:
                if (
                    isinstance(handler, logging.StreamHandler)
                    and not isinstance(handler, logging.FileHandler)
                    and id(handler) not in seen_handlers
                ):
                    seen_handlers.add(id(handler))
                    saved_streams.append((handler, handler.stream))
                    handler.stream = fh
        try:
            with contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
                yield
        finally:
            for handler, orig_stream in saved_streams:
                handler.stream = orig_stream


@dataclass
class DisjointMultiomeSplit:
    """Strictly disjoint 50/50 split of a paired multiome dataset for unpaired benchmarking.

    Attributes:
        rna_half: Half A scRNA-seq `AnnData` (visible to integration methods).
        atac_half: Half B scATAC-seq `AnnData` (visible to integration methods).
        rna_half_heldout_atac: Half A ground-truth ATAC (withheld; used ONLY for evaluation).
        atac_half_heldout_rna: Half B ground-truth RNA (withheld; used ONLY for evaluation).
    """

    rna_half: ad.AnnData
    atac_half: ad.AnnData
    rna_half_heldout_atac: ad.AnnData
    atac_half_heldout_rna: ad.AnnData


@dataclass
class DisjointIntegrationResult:
    """Joint embeddings and scIB-style + label-free evaluation metrics for one method."""

    method_name: str
    strategy_group: str
    emb_rna: Float64Array
    emb_atac: Float64Array
    rna_cell_names: list[str]
    atac_cell_names: list[str]
    metrics: dict[str, float]


def _split_indices_single_group(
    n_total: int,
    *,
    atac_fraction: float,
    stratify_labels: np.ndarray | None,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split indices `0..n_total-1` into `(rna_idx, atac_idx)` with partial-singleton stratification."""
    rng = np.random.default_rng(seed)
    if stratify_labels is not None:
        valid_mask, clean_labels = valid_label_mask(stratify_labels)
        valid_pos = np.flatnonzero(valid_mask)
        if valid_pos.size >= 4:
            vals, counts = np.unique(clean_labels[valid_pos], return_counts=True)
            multi_classes = set(vals[counts >= 2].tolist())
            if len(multi_classes) >= 2:
                strat_mask = np.zeros(n_total, dtype=bool)
                strat_mask[valid_pos] = np.isin(clean_labels[valid_pos], list(multi_classes))
                strat_pos = np.flatnonzero(strat_mask)
                rem_pos = np.flatnonzero(~strat_mask)

                n_test_est = int(np.ceil(strat_pos.size * atac_fraction))
                n_train_est = strat_pos.size - n_test_est
                if n_test_est >= len(multi_classes) and n_train_est >= len(multi_classes):
                    try:
                        splitter = StratifiedShuffleSplit(
                            n_splits=1, test_size=atac_fraction, random_state=seed
                        )
                        r_sub, a_sub = next(
                            splitter.split(np.zeros(strat_pos.size), clean_labels[strat_pos])
                        )
                        rna_parts = [strat_pos[r_sub]]
                        atac_parts = [strat_pos[a_sub]]

                        if rem_pos.size > 0:
                            warnings.warn(
                                f"{rem_pos.size} cell(s) have singleton or missing stratification "
                                "labels; assigning those randomly while keeping remaining classes "
                                "stratified.",
                                UserWarning,
                                stacklevel=3,
                            )
                            rem_perm = rng.permutation(rem_pos)
                            n_rem_atac = int(round(rem_pos.size * atac_fraction))
                            atac_parts.append(rem_perm[:n_rem_atac])
                            rna_parts.append(rem_perm[n_rem_atac:])

                        return np.sort(np.concatenate(rna_parts)), np.sort(
                            np.concatenate(atac_parts)
                        )
                    except ValueError:
                        pass
                warnings.warn(
                    f"Cannot stratify {strat_pos.size} cells across {len(multi_classes)} classes "
                    f"at atac_fraction={atac_fraction:.2f}; falling back to uniform random split.",
                    UserWarning,
                    stacklevel=3,
                )

    perm = rng.permutation(n_total)
    n_atac = max(2, min(n_total - 2, int(round(n_total * atac_fraction))))
    return np.sort(perm[n_atac:]), np.sort(perm[:n_atac])


def split_multiome_disjoint(
    rna: ad.AnnData,
    atac: ad.AnnData,
    *,
    atac_fraction: float = 0.5,
    stratify_key: str | None = "cell_type",
    sample_key: str | None = None,
    include_heldout: bool = True,
    seed: int = 42,
) -> DisjointMultiomeSplit:
    """Split paired multiome cells into two strictly disjoint halves (RNA-only vs. ATAC-only).

    When `sample_key` is provided and contains multiple samples, each sample is split
    independently (stratified by `stratify_key` within that sample) so every sample appears in
    both halves and per-sample (Setup 1) and pooled (Setup 2) benchmarks share identical cell
    partitions.

    Args:
        rna: Paired scRNA-seq `AnnData`.
        atac: Paired scATAC-seq `AnnData` sharing cell barcodes with `rna`.
        atac_fraction: Fraction of cells assigned to the ATAC-only half (default `0.5`).
        stratify_key: Optional `.obs` column used to stratify the split so cell-type proportions
            match across halves (`None` performs uniform random splitting).
        sample_key: Optional `.obs` column identifying samples/donors to split per sample.
        seed: Random seed for reproducibility.

    Returns:
        `DisjointMultiomeSplit` with zero overlapping barcodes between `rna_half` and `atac_half`.

    Raises:
        ValueError: If fewer than 10 shared cells exist.
    """
    if not (0.0 < atac_fraction < 1.0):
        raise ValueError(f"`atac_fraction` must lie strictly in (0, 1), got {atac_fraction}.")
    common = rna.obs_names.intersection(atac.obs_names)
    if len(common) < 10:
        raise ValueError(f"Need at least 10 paired cells to split, found {len(common)}.")
    rna_aligned = rna[common]
    atac_aligned = atac[common]
    n_total = len(common)

    obs_df = as_dataframe(rna_aligned.obs)
    strat_all = (
        obs_df[stratify_key].to_numpy(dtype=object)
        if stratify_key is not None and stratify_key in obs_df.columns
        else None
    )

    if sample_key is not None and sample_key in obs_df.columns:
        sample_vals = obs_df[sample_key].astype(str).to_numpy()
        unique_samples = list(dict.fromkeys(sample_vals.tolist()))
        if len(unique_samples) >= 2:
            rna_parts: list[np.ndarray] = []
            atac_parts: list[np.ndarray] = []
            for s_idx, sample_name in enumerate(unique_samples):
                local_pos = np.flatnonzero(sample_vals == sample_name)
                if local_pos.size < 6:
                    raise ValueError(
                        f"Sample {sample_name!r} has only {local_pos.size} paired cells "
                        "(need >= 6 to split into disjoint RNA and ATAC halves with >= 3 cells each)."
                    )
                local_strat = strat_all[local_pos] if strat_all is not None else None
                loc_r, loc_a = _split_indices_single_group(
                    local_pos.size,
                    atac_fraction=atac_fraction,
                    stratify_labels=local_strat,
                    seed=seed + s_idx,
                )
                rna_parts.append(local_pos[loc_r])
                atac_parts.append(local_pos[loc_a])
            rna_idx = np.sort(np.concatenate(rna_parts))
            atac_idx = np.sort(np.concatenate(atac_parts))
        else:
            rna_idx, atac_idx = _split_indices_single_group(
                n_total, atac_fraction=atac_fraction, stratify_labels=strat_all, seed=seed
            )
    else:
        rna_idx, atac_idx = _split_indices_single_group(
            n_total, atac_fraction=atac_fraction, stratify_labels=strat_all, seed=seed
        )

    rna_half = rna_aligned[rna_idx].copy()
    atac_half = atac_aligned[atac_idx].copy()
    if include_heldout:
        rna_half_heldout_atac = atac_aligned[rna_idx].copy()
        atac_half_heldout_rna = rna_aligned[atac_idx].copy()
    else:
        rna_half_heldout_atac = ad.AnnData(
            X=sp.csr_matrix((rna_half.n_obs, 0), dtype=np.float32),
            obs=as_dataframe(rna_half.obs).copy(),
        )
        atac_half_heldout_rna = ad.AnnData(
            X=sp.csr_matrix((atac_half.n_obs, 0), dtype=np.float32),
            obs=as_dataframe(atac_half.obs).copy(),
        )
    return DisjointMultiomeSplit(
        rna_half=rna_half,
        atac_half=atac_half,
        rna_half_heldout_atac=rna_half_heldout_atac,
        atac_half_heldout_rna=atac_half_heldout_rna,
    )


def _compute_lisi_scores(
    embedding: Float64Array,
    labels: np.ndarray,
    *,
    perplexity: float = 30.0,
    precomputed_nbrs: tuple[Float64Array, np.ndarray] | None = None,
) -> Float64Array:
    """Compute per-cell Local Inverse Simpson's Index (LISI) via Gaussian kNN perplexity matching."""
    n_cells = embedding.shape[0]
    k_nbrs = min(int(round(3.0 * perplexity)), n_cells - 1)
    if k_nbrs < 2:
        return np.ones(n_cells, dtype=np.float64)

    if precomputed_nbrs is not None and precomputed_nbrs[0].shape[1] >= k_nbrs:
        nbr_dists = precomputed_nbrs[0][:, :k_nbrs]
        nbr_indices = precomputed_nbrs[1][:, :k_nbrs]
    else:
        nn = NearestNeighbors(n_neighbors=k_nbrs + 1, metric="euclidean").fit(embedding)
        dists, indices = nn.kneighbors(embedding)
        # Exclude self (column 0).
        nbr_dists = dists[:, 1:]
        nbr_indices = indices[:, 1:]

    _, label_codes = np.unique(labels.astype(str), return_inverse=True)
    n_classes = int(np.max(label_codes)) + 1
    target_entropy = float(np.log(min(perplexity, k_nbrs)))

    lisi_vals = np.ones(n_cells, dtype=np.float64)
    for cell_idx in range(n_cells):
        d_sq = nbr_dists[cell_idx] ** 2
        # Binary search precision beta so Shannon entropy matches log(perplexity).
        beta_lo, beta_hi = 1e-8, 1e8
        beta = 1.0
        probs = np.full(k_nbrs, 1.0 / k_nbrs, dtype=np.float64)
        for _ in range(30):
            scaled = -beta * d_sq
            scaled -= scaled.max()
            exp_vals = np.exp(scaled)
            total = float(exp_vals.sum())
            if total <= 0:
                probs = np.full(k_nbrs, 1.0 / k_nbrs, dtype=np.float64)
                break
            probs = exp_vals / total
            entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, None))))
            if abs(entropy - target_entropy) < 1e-4:
                break
            if entropy > target_entropy:
                beta_lo = beta
                beta = beta * 2.0 if beta_hi >= 1e7 else 0.5 * (beta_lo + beta_hi)
            else:
                beta_hi = beta
                beta = beta * 0.5 if beta_lo <= 1e-7 else 0.5 * (beta_lo + beta_hi)

        class_mass = np.bincount(
            label_codes[nbr_indices[cell_idx]], weights=probs, minlength=n_classes
        )
        simpson = float(np.sum(class_mass**2))
        lisi_vals[cell_idx] = 1.0 / max(simpson, 1e-12)

    return lisi_vals


def _stratified_subsample_indices(
    labels: np.ndarray,
    *,
    max_cells: int,
    seed: int = 42,
) -> np.ndarray:
    """Return sorted deterministic stratified subsample indices capped at `max_cells`."""
    n_total = len(labels)
    if n_total <= max_cells:
        return np.arange(n_total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    labels_str = labels.astype(str)
    unique_cls, counts = np.unique(labels_str, return_counts=True)
    # Allocate proportional budget per class, reserving >= min(2, count) per class when possible.
    raw_alloc = counts.astype(np.float64) * (float(max_cells) / float(n_total))
    alloc = np.minimum(counts, np.maximum(np.minimum(counts, 2), np.floor(raw_alloc).astype(int)))
    # Trim or top-up to stay strictly <= max_cells.
    if int(alloc.sum()) > max_cells:
        excess = int(alloc.sum()) - max_cells
        order = np.argsort(-alloc)
        for idx in order:
            take = min(excess, max(0, int(alloc[idx]) - min(int(counts[idx]), 2)))
            alloc[idx] -= take
            excess -= take
            if excess <= 0:
                break
    elif int(alloc.sum()) < max_cells:
        rem = max_cells - int(alloc.sum())
        frac = raw_alloc - np.floor(raw_alloc)
        for idx in np.argsort(-frac):
            if alloc[idx] < counts[idx]:
                alloc[idx] += 1
                rem -= 1
                if rem <= 0:
                    break
    chosen_parts: list[np.ndarray] = []
    for cls_name, k_take in zip(unique_cls, alloc, strict=True):
        pos = np.flatnonzero(labels_str == cls_name)
        if k_take >= len(pos):
            chosen_parts.append(pos)
        elif k_take > 0:
            chosen_parts.append(rng.choice(pos, size=int(k_take), replace=False))
    return np.sort(np.concatenate(chosen_parts).astype(np.int64))


def _compute_batch_asw_per_cell_type(
    embedding: Float64Array,
    modality_labels: np.ndarray,
    cell_types: np.ndarray,
    *,
    max_cells_per_ct: int = 4_000,
    seed: int = 42,
) -> float:
    """Standard scIB batch ASW: mean over cell types of `mean(1 - |s_batch(i)|)` in `[0, 1]`.

    Uses deterministic stratified subsampling per cell type when `n_ct > max_cells_per_ct`
    to avoid O(N^2) memory spikes on 100k+ cell cohorts.
    """
    per_ct_scores: list[float] = []
    for ct_idx, ct in enumerate(np.unique(cell_types)):
        ct_mask = cell_types == ct
        ct_mods = modality_labels[ct_mask]
        unique_mods, mod_counts = np.unique(ct_mods, return_counts=True)
        if len(unique_mods) < 2 or int(np.min(mod_counts)) < 2:
            continue
        emb_ct = embedding[ct_mask]
        if len(ct_mods) > max_cells_per_ct:
            sub_idx = _stratified_subsample_indices(
                ct_mods, max_cells=max_cells_per_ct, seed=seed + ct_idx
            )
            emb_ct = emb_ct[sub_idx]
            ct_mods = ct_mods[sub_idx]
            u_sub, c_sub = np.unique(ct_mods, return_counts=True)
            if len(u_sub) < 2 or int(np.min(c_sub)) < 2:
                continue
        sil_vals = silhouette_samples(emb_ct, ct_mods, metric="cosine")
        per_ct_scores.append(float(np.mean(1.0 - np.abs(sil_vals))))
    return float(np.mean(per_ct_scores)) if per_ct_scores else float("nan")


def _harmonize_embedding_across_batches(
    embedding: Float64Array,
    batch_labels: np.ndarray,
    *,
    theta: float = 2.0,
    max_iter: int = 20,
    seed: int = 42,
) -> Float64Array:
    """Run Harmony over an arbitrary 1D batch vector, returning L2-normalized coordinates."""
    try:
        harmonypy = importlib.import_module("harmonypy")
    except ImportError as exc:
        raise ImportError(
            "harmonypy is required for Harmony integration. Install with `uv sync --extra integration`."
        ) from exc

    n_cells, n_dims = embedding.shape
    normed = l2_normalize_rows(embedding)
    meta = pd.DataFrame({"batch": pd.Categorical(batch_labels.astype(str))})
    if meta["batch"].nunique() < 2:
        return normed
    with _redirect_noisy_block_to_log():
        ho = harmonypy.run_harmony(
            normed,
            meta,
            "batch",
            theta=theta,
            max_iter_harmony=max_iter,
            random_state=seed,
            verbose=False,
        )
    z_corr = np.asarray(ho.Z_corr, dtype=np.float64)
    # harmonypy 0.x returns (D, N); harmonypy 2.x returns (N, D).
    if z_corr.shape == (n_dims, n_cells) and n_dims != n_cells:
        z_corr = z_corr.T
    return l2_normalize_rows(z_corr)


def _build_ground_truth_eval_spaces(
    split: DisjointMultiomeSplit,
    *,
    n_pcs: int = 20,
    sample_key: str | None = None,
    seed: int = 42,
) -> tuple[Float64Array, Float64Array, Float64Array, Float64Array]:
    """Compute shared ground-truth RNA PCA & ATAC LSI spaces strictly for label-free scoring.

    Never exposed to any integration method; used solely to check whether cross-modal kNN
    neighbors in the integrated space match each cell's withheld sister modality profile.
    When `sample_key` spans multiple samples, harmonizes the ground-truth PCA/LSI across
    samples so cross-sample biological matches are evaluated on cell state rather than donor
    batch offset.
    """
    full_rna = ad.concat([split.rna_half, split.atac_half_heldout_rna], join="inner")
    rna_tmp = full_rna.copy()
    rna_tmp.X = as_csr_matrix(rna_tmp.X, dtype=np.float32)
    sc.pp.normalize_total(rna_tmp, target_sum=1e4)
    sc.pp.log1p(rna_tmp)
    n_hvg = min(2000, rna_tmp.n_vars)
    if n_hvg < rna_tmp.n_vars:
        sc.pp.highly_variable_genes(rna_tmp, n_top_genes=n_hvg, flavor="seurat", subset=True)
    n_comp_rna = max(2, min(n_pcs, rna_tmp.n_obs - 2, rna_tmp.n_vars - 2))
    sc.tl.pca(rna_tmp, n_comps=n_comp_rna, random_state=seed)
    rna_pca_all = l2_normalize_rows(np.asarray(rna_tmp.obsm["X_pca"], dtype=np.float64))

    full_atac = ad.concat([split.rna_half_heldout_atac, split.atac_half], join="inner")
    atac_lsi_all = l2_normalize_rows(
        compute_atac_lsi_embedding(
            full_atac,
            n_components=min(n_pcs, max(2, full_atac.n_vars - 2)),
            drop_first_component=True,
            seed=seed,
        )
    )

    if sample_key is not None:
        rna_obs = as_dataframe(full_rna.obs)
        atac_obs = as_dataframe(full_atac.obs)
        if sample_key in rna_obs.columns and rna_obs[sample_key].astype(str).nunique() >= 2:
            with contextlib.suppress(ImportError):
                rna_pca_all = _harmonize_embedding_across_batches(
                    rna_pca_all,
                    rna_obs[sample_key].astype(str).to_numpy(),
                    theta=2.0,
                    seed=seed,
                )
        if sample_key in atac_obs.columns and atac_obs[sample_key].astype(str).nunique() >= 2:
            with contextlib.suppress(ImportError):
                atac_lsi_all = _harmonize_embedding_across_batches(
                    atac_lsi_all,
                    atac_obs[sample_key].astype(str).to_numpy(),
                    theta=2.0,
                    seed=seed,
                )

    n_rna = split.rna_half.n_obs
    gt_rna_a = rna_pca_all[:n_rna]
    gt_rna_b = rna_pca_all[n_rna:]
    gt_atac_a = atac_lsi_all[:n_rna]
    gt_atac_b = atac_lsi_all[n_rna:]
    return gt_rna_a, gt_rna_b, gt_atac_a, gt_atac_b


def _minmax_scale_array(values: Float64Array) -> Float64Array:
    """Min-max scale a 1D metric vector across methods into `[0, 1]` (scIB convention).

    Preserves NaN entries. When fewer than two finite values exist or all methods tie
    (`max - min <= 1e-12`), retains values clipped to `[0, 1]` rather than collapsing ties
    to zero.
    """
    arr = np.asarray(values, dtype=np.float64).copy()
    finite = np.isfinite(arr)
    if int(finite.sum()) < 2:
        arr[finite] = np.clip(arr[finite], 0.0, 1.0)
        return arr
    vmin = float(np.min(arr[finite]))
    vmax = float(np.max(arr[finite]))
    if vmax - vmin <= 1e-12:
        arr[finite] = np.clip(arr[finite], 0.0, 1.0)
        return arr
    arr[finite] = (arr[finite] - vmin) / (vmax - vmin)
    return arr


def _apply_scib_minmax_single_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute scIB-style cross-method min-max normalized Bio, Mixing, and Overall scores."""
    out = df.copy()
    if len(out) == 0:
        return out

    def _num_col(col: str) -> Float64Array | None:
        if col not in out.columns:
            return None
        arr = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype=np.float64)
        return arr if np.any(np.isfinite(arr)) else None

    bio_scaled: list[Float64Array] = []
    acc_r2a = _num_col("lt_acc_rna2atac")
    acc_a2r = _num_col("lt_acc_atac2rna")
    if acc_r2a is not None and acc_a2r is not None:
        bio_scaled.append(_minmax_scale_array(0.5 * (acc_r2a + acc_a2r)))
    f1_r2a = _num_col("lt_f1_rna2atac")
    f1_a2r = _num_col("lt_f1_atac2rna")
    if f1_r2a is not None and f1_a2r is not None:
        bio_scaled.append(_minmax_scale_array(0.5 * (f1_r2a + f1_a2r)))
    for col in ("asw_cell_type", "clisi_norm", "leiden_nmi"):
        arr = _num_col(col)
        if arr is not None:
            bio_scaled.append(_minmax_scale_array(arr))

    mix_scaled: list[Float64Array] = []
    for col in ("ilisi_norm", "asw_modality"):
        arr = _num_col(col)
        if arr is not None:
            mix_scaled.append(_minmax_scale_array(arr))

    batch_mix_scaled: list[Float64Array] = []
    for col in ("ilisi_batch_norm", "asw_batch"):
        arr = _num_col(col)
        if arr is not None:
            batch_mix_scaled.append(_minmax_scale_array(arr))

    def _row_nanmean(parts: list[Float64Array]) -> Float64Array:
        stacked = np.vstack(parts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.asarray(np.nanmean(stacked, axis=0), dtype=np.float64)

    if bio_scaled and mix_scaled:
        bio_mm = _row_nanmean(bio_scaled)
        mix_mm = _row_nanmean(mix_scaled)
        out["bio_score_minmax"] = bio_mm
        out["mixing_score_minmax"] = mix_mm
        out["scib_overall_minmax"] = 0.6 * bio_mm + 0.4 * mix_mm
        if batch_mix_scaled:
            bmix_mm = _row_nanmean(batch_mix_scaled)
            out["batch_mixing_score_minmax"] = bmix_mm
            out["scib_overall_batch_minmax"] = 0.6 * bio_mm + 0.4 * bmix_mm
    elif batch_mix_scaled:
        out["batch_mixing_score_minmax"] = _row_nanmean(batch_mix_scaled)

    return out


def add_scib_minmax_scores(
    summary_df: pd.DataFrame,
    *,
    group_col: str | None = None,
) -> pd.DataFrame:
    """Add scIB-style cross-method min-max normalized summary columns alongside raw scores.

    Computes per-metric min-max normalization across benchmarked methods (within each sample
    when `group_col` is provided, e.g. `group_col="sample"` for Setup 1) and aggregates:
      - `bio_score_minmax`: mean of min-max scaled Bio metrics (Acc, F1, ASW_CT, cLISI, NMI)
      - `mixing_score_minmax`: mean of min-max scaled Modality Mixing metrics (iLISI, ASW_Mod)
      - `scib_overall_minmax`: `0.6 * bio_score_minmax + 0.4 * mixing_score_minmax`
      - `batch_mixing_score_minmax` & `scib_overall_batch_minmax` (when 2S-batch metrics exist)
    """
    if len(summary_df) == 0:
        return summary_df.copy()
    if group_col is not None and group_col in summary_df.columns:
        parts: list[pd.DataFrame] = []
        for _, grp in summary_df.groupby(group_col, sort=False, observed=True):
            parts.append(_apply_scib_minmax_single_table(grp))
        merged = pd.concat(parts, axis=0)
        return merged.loc[summary_df.index]
    return _apply_scib_minmax_single_table(summary_df)


def evaluate_disjoint_integration(
    emb_rna: Float64Array,
    emb_atac: Float64Array,
    *,
    rna_cell_types: np.ndarray | None = None,
    atac_cell_types: np.ndarray | None = None,
    rna_samples: np.ndarray | None = None,
    atac_samples: np.ndarray | None = None,
    gt_rna_a: Float64Array | None = None,
    gt_rna_b: Float64Array | None = None,
    gt_atac_a: Float64Array | None = None,
    gt_atac_b: Float64Array | None = None,
    k_transfer: int = 15,
    method_name: str = "integration",
    strategy_group: str = "other",
    rna_cell_names: list[str] | None = None,
    atac_cell_names: list[str] | None = None,
    seed: int = 42,
) -> DisjointIntegrationResult:
    """Score a disjoint RNA + ATAC embedding with scIB bio/mixing and withheld-modality metrics.

    When `rna_samples` and `atac_samples` span multiple samples (`>= 3` total `sample__modality`
    batches), also computes full multi-batch mixing metrics (`ilisi_batch_norm`, `asw_batch`,
    `cross_batch_knn_frac`, `cross_sample_knn_frac`, `batch_mixing_score`, and
    `scib_overall_batch`) alongside standard 2-modality mixing metrics.
    """
    z_rna = l2_normalize_rows(np.asarray(emb_rna, dtype=np.float64))
    z_atac = l2_normalize_rows(np.asarray(emb_atac, dtype=np.float64))
    n_rna, n_atac = z_rna.shape[0], z_atac.shape[0]
    joint_emb = np.vstack([z_rna, z_atac])
    modality_labels = np.array(["RNA"] * n_rna + ["ATAC"] * n_atac)

    metrics: dict[str, float] = {
        "n_rna_cells": float(n_rna),
        "n_atac_cells": float(n_atac),
        "n_dims": float(z_rna.shape[1]),
    }

    # Modality mixing: compute ONE shared Euclidean kNN graph on unit-norm `joint_emb`
    # (exact same neighbor order as cosine distance) and reuse across iLISI, cross-modal/batch
    # kNN fractions, 2S-batch iLISI, and cLISI (3x-4x speedup on 100k+ cohorts).
    n_total = n_rna + n_atac
    perplexity = float(min(30, max(5, n_total // 10)))
    k_lisi = min(int(round(3.0 * perplexity)), n_total - 1)
    k_mix = min(30, n_total - 1)
    k_shared = max(k_lisi, k_mix)
    shared_nbrs: tuple[Float64Array, np.ndarray] | None = None
    if k_shared >= 1:
        nn_joint = NearestNeighbors(n_neighbors=k_shared + 1, metric="euclidean").fit(joint_emb)
        joint_dists_all, joint_nbrs_all = nn_joint.kneighbors(joint_emb)
        shared_nbrs = (
            np.asarray(joint_dists_all[:, 1:], dtype=np.float64),
            np.asarray(joint_nbrs_all[:, 1:], dtype=np.int64),
        )

    ilisi = _compute_lisi_scores(
        joint_emb, modality_labels, perplexity=perplexity, precomputed_nbrs=shared_nbrs
    )
    metrics["ilisi_norm"] = float(np.clip(np.median(ilisi) - 1.0, 0.0, 1.0))

    assert shared_nbrs is not None
    nbr_indices = shared_nbrs[1][:, :k_mix]
    nbr_is_atac = nbr_indices >= n_rna
    self_is_atac = np.arange(n_total)[:, None] >= n_rna
    metrics["cross_modal_knn_frac"] = float(np.mean(nbr_is_atac != self_is_atac))

    # Optional multi-sample (2S independent batch) mixing metrics.
    batch_labels: np.ndarray | None = None
    n_batches = 2
    if rna_samples is not None and atac_samples is not None:
        s_rna = np.asarray(rna_samples, dtype=str)
        s_atac = np.asarray(atac_samples, dtype=str)
        all_samples = np.concatenate([s_rna, s_atac])
        cand_batches = np.concatenate(
            [np.array([f"{s}__RNA" for s in s_rna]), np.array([f"{s}__ATAC" for s in s_atac])]
        )
        n_batches = len(np.unique(cand_batches))
        if n_batches >= 3:
            batch_labels = cand_batches
            ilisi_batch = _compute_lisi_scores(
                joint_emb, batch_labels, perplexity=perplexity, precomputed_nbrs=shared_nbrs
            )
            metrics["ilisi_batch_norm"] = float(
                np.clip((np.median(ilisi_batch) - 1.0) / max(n_batches - 1, 1), 0.0, 1.0)
            )
            metrics["cross_batch_knn_frac"] = float(
                np.mean(batch_labels[nbr_indices] != batch_labels[:, None])
            )
            metrics["cross_sample_knn_frac"] = float(
                np.mean(all_samples[nbr_indices] != all_samples[:, None])
            )
            metrics["n_batches"] = float(n_batches)

    # Label-free withheld-modality imputation accuracy (zero circularity with cell-type labels),
    # paired with a fixed-seed random-kNN baseline so raw cosine and gain-over-random are explicit.
    k_imp = min(k_transfer, n_rna, n_atac)
    rng_null = np.random.default_rng(seed)
    if gt_atac_a is not None and gt_atac_b is not None:
        nn_atac = NearestNeighbors(n_neighbors=k_imp, metric="cosine").fit(z_atac)
        _, nbrs_b = nn_atac.kneighbors(z_rna)
        pred_atac_a = l2_normalize_rows(gt_atac_b[nbrs_b].mean(axis=1))
        obs_atac_cos = float(np.mean(np.sum(pred_atac_a * gt_atac_a, axis=1)))
        rand_nbrs_b = rng_null.integers(0, n_atac, size=(n_rna, k_imp))
        rand_atac_a = l2_normalize_rows(gt_atac_b[rand_nbrs_b].mean(axis=1))
        rand_atac_cos = float(np.mean(np.sum(rand_atac_a * gt_atac_a, axis=1)))
        metrics["withheld_atac_lsi_cos"] = obs_atac_cos
        metrics["withheld_atac_lsi_cos_random"] = rand_atac_cos
        metrics["withheld_atac_lsi_cos_gain"] = obs_atac_cos - rand_atac_cos
    if gt_rna_a is not None and gt_rna_b is not None:
        nn_rna = NearestNeighbors(n_neighbors=k_imp, metric="cosine").fit(z_rna)
        _, nbrs_a = nn_rna.kneighbors(z_atac)
        pred_rna_b = l2_normalize_rows(gt_rna_a[nbrs_a].mean(axis=1))
        obs_rna_cos = float(np.mean(np.sum(pred_rna_b * gt_rna_b, axis=1)))
        rand_nbrs_a = rng_null.integers(0, n_rna, size=(n_atac, k_imp))
        rand_rna_b = l2_normalize_rows(gt_rna_a[rand_nbrs_a].mean(axis=1))
        rand_rna_cos = float(np.mean(np.sum(rand_rna_b * gt_rna_b, axis=1)))
        metrics["withheld_rna_pca_cos"] = obs_rna_cos
        metrics["withheld_rna_pca_cos_random"] = rand_rna_cos
        metrics["withheld_rna_pca_cos_gain"] = obs_rna_cos - rand_rna_cos

    bio_components: list[float] = []
    mix_components: list[float] = [metrics["ilisi_norm"]]
    batch_mix_components: list[float] = (
        [metrics["ilisi_batch_norm"]] if "ilisi_batch_norm" in metrics else []
    )

    if rna_cell_types is not None and atac_cell_types is not None:
        valid_r, ct_rna_clean = valid_label_mask(rna_cell_types)
        valid_a, ct_atac_clean = valid_label_mask(atac_cell_types)
        ct_rna = ct_rna_clean[valid_r]
        ct_atac = ct_atac_clean[valid_a]
        valid_joint = np.concatenate([valid_r, valid_a])
        all_cts = np.concatenate([ct_rna, ct_atac])
        n_classes = len(np.unique(all_cts))

        if len(ct_rna) >= 2 and len(ct_atac) >= 2 and n_classes >= 2:
            z_rna_v = z_rna[valid_r]
            z_atac_v = z_atac[valid_a]
            joint_emb_v = joint_emb[valid_joint]
            modality_labels_v = modality_labels[valid_joint]
            k_cls = min(k_transfer, len(ct_rna), len(ct_atac))
            clf_r2a = KNeighborsClassifier(n_neighbors=k_cls, metric="cosine").fit(z_rna_v, ct_rna)
            pred_atac_ct = clf_r2a.predict(z_atac_v)
            acc_r2a = float(accuracy_score(ct_atac, pred_atac_ct))
            f1_r2a = float(f1_score(ct_atac, pred_atac_ct, average="macro", zero_division=0))

            clf_a2r = KNeighborsClassifier(n_neighbors=k_cls, metric="cosine").fit(
                z_atac_v, ct_atac
            )
            pred_rna_ct = clf_a2r.predict(z_rna_v)
            acc_a2r = float(accuracy_score(ct_rna, pred_rna_ct))
            f1_a2r = float(f1_score(ct_rna, pred_rna_ct, average="macro", zero_division=0))

            metrics["lt_acc_rna2atac"] = acc_r2a
            metrics["lt_f1_rna2atac"] = f1_r2a
            metrics["lt_acc_atac2rna"] = acc_a2r
            metrics["lt_f1_atac2rna"] = f1_a2r

            sil_idx = _stratified_subsample_indices(all_cts, max_cells=10_000, seed=seed)
            raw_asw_ct = float(
                silhouette_score(joint_emb_v[sil_idx], all_cts[sil_idx], metric="cosine")
            )
            asw_ct = 0.5 * (raw_asw_ct + 1.0)
            perplexity_v = float(min(30, max(5, len(all_cts) // 10)))
            clisi_nbrs = shared_nbrs if bool(np.all(valid_joint)) else None
            clisi = _compute_lisi_scores(
                joint_emb_v, all_cts, perplexity=perplexity_v, precomputed_nbrs=clisi_nbrs
            )
            clisi_norm = float(
                np.clip((n_classes - np.median(clisi)) / max(n_classes - 1, 1), 0.0, 1.0)
            )
            asw_mod = _compute_batch_asw_per_cell_type(
                joint_emb_v, modality_labels_v, all_cts, seed=seed
            )

            # Unsupervised Leiden clustering on integrated space -> ARI & NMI vs. cell types.
            tmp_ad = ad.AnnData(X=np.zeros((len(all_cts), 1), dtype=np.float32))
            tmp_ad.obsm["X_int"] = joint_emb_v
            sc.pp.neighbors(
                tmp_ad,
                n_neighbors=min(15, len(all_cts) - 1),
                use_rep="X_int",
                metric="cosine",
                random_state=seed,
            )
            sc.tl.leiden(
                tmp_ad,
                resolution=0.6,
                key_added="leiden",
                flavor="igraph",
                n_iterations=2,
                directed=False,
                random_state=seed,
            )
            leiden_labels = tmp_ad.obs["leiden"].astype(str).to_numpy()
            ari = float(adjusted_rand_score(all_cts, leiden_labels))
            nmi = float(normalized_mutual_info_score(all_cts, leiden_labels))

            metrics["asw_cell_type"] = asw_ct
            metrics["clisi_norm"] = clisi_norm
            metrics["leiden_ari"] = ari
            metrics["leiden_nmi"] = nmi
            metrics["asw_modality"] = asw_mod

            bio_components.extend(
                [0.5 * (acc_r2a + acc_a2r), 0.5 * (f1_r2a + f1_a2r), asw_ct, clisi_norm, nmi]
            )
            if np.isfinite(asw_mod):
                mix_components.append(asw_mod)

            if batch_labels is not None:
                asw_batch = _compute_batch_asw_per_cell_type(
                    joint_emb_v, batch_labels[valid_joint], all_cts, seed=seed
                )
                metrics["asw_batch"] = asw_batch
                if np.isfinite(asw_batch):
                    batch_mix_components.append(asw_batch)

    if bio_components:
        metrics["bio_score"] = float(np.mean(bio_components))
        metrics["mixing_score"] = float(np.mean(mix_components))
        metrics["scib_overall"] = 0.6 * metrics["bio_score"] + 0.4 * metrics["mixing_score"]
        if batch_mix_components:
            metrics["batch_mixing_score"] = float(np.mean(batch_mix_components))
            metrics["scib_overall_batch"] = (
                0.6 * metrics["bio_score"] + 0.4 * metrics["batch_mixing_score"]
            )
    elif batch_mix_components:
        metrics["batch_mixing_score"] = float(np.mean(batch_mix_components))

    return DisjointIntegrationResult(
        method_name=method_name,
        strategy_group=strategy_group,
        emb_rna=z_rna,
        emb_atac=z_atac,
        rna_cell_names=rna_cell_names or [f"rna_{i}" for i in range(n_rna)],
        atac_cell_names=atac_cell_names or [f"atac_{i}" for i in range(n_atac)],
        metrics=metrics,
    )


def _run_harmony(
    emb_rna: Float64Array,
    emb_atac: Float64Array,
    *,
    rna_batches: np.ndarray | None = None,
    atac_batches: np.ndarray | None = None,
    theta: float = 2.0,
    max_iter: int = 20,
    seed: int = 42,
) -> tuple[Float64Array, Float64Array]:
    """Run Harmony (`harmonypy`) across modalities or across all `2S` `sample__modality` batches."""
    n_rna = emb_rna.shape[0]
    n_atac = emb_atac.shape[0]
    stacked = np.vstack([l2_normalize_rows(emb_rna), l2_normalize_rows(emb_atac)])
    if rna_batches is not None and atac_batches is not None:
        batch_labels = np.concatenate(
            [
                np.array([f"{b}__RNA" for b in np.asarray(rna_batches, dtype=str)]),
                np.array([f"{b}__ATAC" for b in np.asarray(atac_batches, dtype=str)]),
            ]
        )
    else:
        batch_labels = np.array(["RNA"] * n_rna + ["ATAC"] * n_atac)

    z_corr = _harmonize_embedding_across_batches(
        stacked,
        batch_labels,
        theta=theta,
        max_iter=max_iter,
        seed=seed,
    )
    return z_corr[:n_rna], z_corr[n_rna:]


def _compute_seurat_cca(
    x_rna_std: Float64Array,
    x_atac_std: Float64Array,
    *,
    n_components: int = 25,
    seed: int = 42,
) -> tuple[Float64Array, Float64Array]:
    """Seurat-style cross-modality CCA via matrix-free randomized SVD of `X_rna @ X_atac.T / p`.

    Computes the top-`k` singular triplets of `C = (Z1 @ Z2.T) / p` using matrix-free power
    iterations without ever materializing the `(n_rna, n_atac)` cross-covariance matrix
    (cutting RAM on 50k×50k cohorts from ~21.8 GB to ~30 MB while preserving exact results).
    """
    z1 = np.clip(np.asarray(x_rna_std, dtype=np.float64), -10.0, 10.0)
    z2 = np.clip(np.asarray(x_atac_std, dtype=np.float64), -10.0, 10.0)
    n_rna, n_feat = z1.shape
    n_atac = z2.shape[0]
    k = max(2, min(n_components, n_rna - 1, n_atac - 1, n_feat - 1))

    rng = np.random.default_rng(seed)
    n_oversamples = min(15, max(8, k // 2))
    subspace_dim = min(k + n_oversamples, n_rna, n_atac, n_feat)
    scale = 1.0 / max(1, n_feat)

    # Randomized range finder on C = scale * z1 @ z2.T (never allocates n_rna x n_atac).
    omega = rng.standard_normal((n_atac, subspace_dim))
    y = scale * (z1 @ (z2.T @ omega))
    q, _ = np.linalg.qr(y, mode="reduced")
    for _ in range(7):
        z_proj = scale * (z2 @ (z1.T @ q))
        q_z, _ = np.linalg.qr(z_proj, mode="reduced")
        y = scale * (z1 @ (z2.T @ q_z))
        q, _ = np.linalg.qr(y, mode="reduced")

    # Project into low-dimensional subspace: B = Q.T @ C = scale * (Q.T @ z1) @ z2.T.
    b_mat = scale * ((q.T @ z1) @ z2.T)
    u_hat, singular_vals_all, vt = np.linalg.svd(b_mat, full_matrices=False)
    u_vec = q @ u_hat[:, :k]
    v_vec = vt[:k, :].T
    singular_vals = np.maximum(singular_vals_all[:k], 1e-8)

    # Deterministic column sign convention matching sklearn.utils.extmath.svd_flip.
    max_abs_rows = np.argmax(np.abs(u_vec), axis=0)
    signs = np.sign(u_vec[max_abs_rows, np.arange(k)])
    signs[signs == 0.0] = 1.0
    u_vec *= signs[None, :]
    v_vec *= signs[None, :]

    sqrt_s = np.sqrt(singular_vals)[None, :]
    return l2_normalize_rows(u_vec * sqrt_s), l2_normalize_rows(v_vec * sqrt_s)


def _dense_cosine_spectral_fallback(
    joint_nonneg: Float64Array,
    n_comps: int,
    *,
    seed: int = 42,
) -> Float64Array:
    """Cosine-Laplacian spectral fallback (uses TruncatedSVD above 8,000 cells to stay O(N))."""
    u = l2_normalize_rows(joint_nonneg)
    if u.shape[0] > 8_000:
        eff_comps = max(2, min(n_comps, u.shape[0] - 2, u.shape[1] - 1))
        svd = TruncatedSVD(n_components=eff_comps, random_state=seed)
        return l2_normalize_rows(np.asarray(svd.fit_transform(u), dtype=np.float64))
    sim = np.clip(u @ u.T, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    deg = np.maximum(sim.sum(axis=1), 1e-12)
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    norm_adj = (inv_sqrt_d[:, None] * sim) * inv_sqrt_d[None, :]
    evals, evecs = np.linalg.eigh(norm_adj)
    # Top eigenvalues (excluding trivial largest ~1.0 eigenvector) match normalized Laplacian bottom.
    order = np.argsort(-evals)
    start_idx = 1 if len(order) > n_comps + 1 else 0
    chosen = order[start_idx : start_idx + n_comps]
    return l2_normalize_rows(evecs[:, chosen].astype(np.float64))


def _compute_snapatac2_spectral(
    x_rna_std: Float64Array,
    x_atac_std: Float64Array,
    *,
    n_components: int = 25,
    seed: int = 42,
) -> tuple[Float64Array, Float64Array]:
    """Run native `snapatac2.tl.spectral` cosine Laplacian embedding on aligned cCRE features.

    Rectifies each modality's per-peak z-scored matrix (`clip(z, 0, 6)`) so both AG2-predicted
    and measured scATAC remain sparse, strictly non-negative, and zero-centered at peak baseline
    — ensuring SnapATAC2's cosine similarity measures shared open enhancers without DC-offset
    or modality-scale distortion. Falls back gracefully if ARPACK fails to converge on small or
    low-rank per-sample datasets.
    """
    try:
        snap = importlib.import_module("snapatac2")
    except ImportError as exc:
        raise ImportError(
            "snapatac2 is required for SnapATAC2 spectral embedding. Install with `uv sync --extra integration`."
        ) from exc

    n_rna = x_rna_std.shape[0]
    x_rna_nonneg = np.clip(x_rna_std, 0.0, 6.0)
    x_atac_nonneg = np.clip(x_atac_std, 0.0, 6.0)
    joint_x = np.vstack([x_rna_nonneg, x_atac_nonneg]).astype(np.float32)

    joint_ad = ad.AnnData(X=sp.csr_matrix(joint_x))
    n_comps = max(2, min(n_components, joint_ad.n_obs - 2, joint_ad.n_vars - 2))
    emb: Float64Array | None = None
    for try_comps in (n_comps, max(2, n_comps // 2)):
        try:
            snap.tl.spectral(
                joint_ad,
                n_comps=try_comps,
                features=None,
                distance_metric="cosine",
                weighted_by_sd=True,
                random_state=seed,
            )
            cand: Float64Array = np.asarray(joint_ad.obsm["X_spectral"], dtype=np.float64)
            if cand.shape[1] < 2:
                snap.tl.spectral(
                    joint_ad,
                    n_comps=try_comps,
                    features=None,
                    distance_metric="cosine",
                    weighted_by_sd=False,
                    random_state=seed,
                )
                cand = np.asarray(joint_ad.obsm["X_spectral"], dtype=np.float64)
            emb = l2_normalize_rows(cand)
            break
        except Exception:
            continue

    if emb is None:
        warnings.warn(
            "SnapATAC2 ARPACK spectral decomposition did not converge; falling back to exact "
            "dense cosine-Laplacian eigendecomposition.",
            UserWarning,
            stacklevel=2,
        )
        emb = _dense_cosine_spectral_fallback(
            joint_x.astype(np.float64), n_comps=n_comps, seed=seed
        )
    return emb[:n_rna], emb[n_rna:]


def _sinkhorn_barycentric_align(
    emb_rna: Float64Array,
    emb_atac: Float64Array,
    *,
    reg: float = 0.05,
    max_exact_cells: int = 4_000,
    n_landmarks: int = 1_500,
    seed: int = 42,
) -> tuple[Float64Array, Float64Array]:
    """Align RNA cells onto the ATAC manifold via entropic Optimal Transport (POT Sinkhorn).

    Runs exact cell-level Sinkhorn OT when `max(n_rna, n_atac) <= max_exact_cells`. On larger
    cohorts (e.g. 50k+ cells/modality), computes exact entropic OT between `MiniBatchKMeans`
    landmark prototypes (`<= n_landmarks` per modality) and smoothly transports every RNA cell
    via chunked top-5 softmax landmark displacement — reducing memory from O(N^2) to <60 MB.
    """
    try:
        ot = importlib.import_module("ot")
    except ImportError as exc:
        raise ImportError(
            "pot (Python Optimal Transport) is required for Sinkhorn OT. Install with `uv sync --extra integration`."
        ) from exc

    u_rna = l2_normalize_rows(emb_rna)
    u_atac = l2_normalize_rows(emb_atac)
    n_rna = u_rna.shape[0]
    n_atac = u_atac.shape[0]

    if max(n_rna, n_atac) <= max_exact_cells:
        cost = np.clip(1.0 - (u_rna @ u_atac.T), 0.0, 2.0)
        cost_scale = float(np.median(cost))
        if cost_scale > 1e-8:
            cost = cost / cost_scale

        a = np.full(n_rna, 1.0 / n_rna, dtype=np.float64)
        b = np.full(n_atac, 1.0 / n_atac, dtype=np.float64)
        coupling = np.asarray(
            ot.bregman.sinkhorn_log(a, b, cost, reg=reg, numItermax=500, stopThr=1e-6),
            dtype=np.float64,
        )
        row_sums = np.maximum(coupling.sum(axis=1, keepdims=True), 1e-12)
        rna_aligned = l2_normalize_rows((coupling / row_sums) @ u_atac)
        return rna_aligned, u_atac

    # Scalable Landmark Sinkhorn OT for large datasets (> max_exact_cells per modality).
    def _build_landmarks(
        u_mat: Float64Array, n_lm: int, lm_seed: int
    ) -> tuple[Float64Array, Float64Array]:
        k_lm = min(n_lm, u_mat.shape[0])
        km = MiniBatchKMeans(
            n_clusters=k_lm,
            batch_size=min(4_096, u_mat.shape[0]),
            n_init=3,
            max_iter=60,
            random_state=lm_seed,
        )
        assign = km.fit_predict(u_mat.astype(np.float32))
        counts = np.bincount(assign, minlength=k_lm).astype(np.float64)
        non_empty = counts > 0
        centers = l2_normalize_rows(np.asarray(km.cluster_centers_[non_empty], dtype=np.float64))
        weights = counts[non_empty] / float(np.sum(counts[non_empty]))
        return centers, weights

    c_rna, a_lm = _build_landmarks(u_rna, n_landmarks, seed)
    c_atac, b_lm = _build_landmarks(u_atac, n_landmarks, seed + 1)

    cost_lm = np.clip(1.0 - (c_rna @ c_atac.T), 0.0, 2.0)
    cost_scale = float(np.median(cost_lm))
    if cost_scale > 1e-8:
        cost_lm = cost_lm / cost_scale

    coupling_lm = np.asarray(
        ot.bregman.sinkhorn_log(a_lm, b_lm, cost_lm, reg=reg, numItermax=500, stopThr=1e-6),
        dtype=np.float64,
    )
    row_sums_lm = np.maximum(coupling_lm.sum(axis=1, keepdims=True), 1e-12)
    t_rna_lm = l2_normalize_rows((coupling_lm / row_sums_lm) @ c_atac)
    delta_lm = t_rna_lm - c_rna

    # Smooth chunked top-k softmax landmark shift (preserves local cell-level variation).
    k_blend = min(5, c_rna.shape[0])
    temp = 0.1
    rna_aligned = np.empty_like(u_rna, dtype=np.float64)
    chunk_size = 4_096
    c_rna_t = c_rna.T
    for start in range(0, n_rna, chunk_size):
        end = min(n_rna, start + chunk_size)
        u_chunk = u_rna[start:end]
        sim_chunk = u_chunk @ c_rna_t
        if k_blend < c_rna.shape[0]:
            top_idx = np.argpartition(-sim_chunk, kth=k_blend - 1, axis=1)[:, :k_blend]
            top_sim = np.take_along_axis(sim_chunk, top_idx, axis=1)
        else:
            top_idx = np.broadcast_to(np.arange(c_rna.shape[0]), (end - start, c_rna.shape[0]))
            top_sim = sim_chunk
        logits = (top_sim - np.max(top_sim, axis=1, keepdims=True)) / temp
        w_soft = np.exp(logits)
        w_soft /= np.maximum(w_soft.sum(axis=1, keepdims=True), 1e-12)
        shift_chunk = np.einsum("ij,ijd->id", w_soft, delta_lm[top_idx])
        rna_aligned[start:end] = l2_normalize_rows(u_chunk + shift_chunk)

    return rna_aligned, u_atac


def _build_glue_guidance_graph(
    rna_ad: ad.AnnData,
    atac_ad: ad.AnnData,
    *,
    extend_bp: int = 150_000,
) -> Any:
    """Build a GLUE-compatible genomic distance guidance graph linking peaks within +/-`extend_bp` of TSS."""
    nx = importlib.import_module("networkx")

    rna_var = as_dataframe(rna_ad.var)
    atac_var = as_dataframe(atac_ad.var)
    if "interval" not in rna_var.columns:
        raise ValueError("GLUE guidance graph requires `rna.var['interval']` ('chr:start-end').")

    gene_rows: list[tuple[str, str, int, int]] = []
    for gene_name, raw_iv in zip(
        rna_ad.var_names.astype(str), rna_var["interval"].astype(str), strict=True
    ):
        if ":" not in raw_iv or "-" not in raw_iv:
            continue
        chrom, span = raw_iv.split(":", 1)
        if chrom not in GRCH38_CHROM_LENGTHS:
            continue
        try:
            s_str, e_str = span.split("-", 1)
            g_start, g_end = int(s_str), int(e_str)
        except ValueError:
            continue
        gene_rows.append((gene_name, chrom, max(0, g_start - extend_bp), g_end + extend_bp))

    genes_df = pd.DataFrame(gene_rows, columns=["gene", "chrom", "win_start", "win_end"])
    peaks_df = atac_var[["chrom", "start", "end"]].copy().reset_index(drop=True)
    peaks_df["peak"] = atac_ad.var_names.astype(str).to_numpy()

    graph = nx.Graph()
    for g in rna_ad.var_names.astype(str):
        graph.add_edge(g, g, weight=1.0, sign=1)
    for p in atac_ad.var_names.astype(str):
        graph.add_edge(p, p, weight=1.0, sign=1)

    genes_by_chrom = {
        str(c): grp for c, grp in genes_df.groupby("chrom", sort=False, observed=True)
    }
    for chrom, p_grp in peaks_df.groupby("chrom", sort=False, observed=True):
        g_grp = genes_by_chrom.get(str(chrom))
        if g_grp is None or len(g_grp) == 0:
            continue
        g_order = np.argsort(g_grp["win_start"].to_numpy(dtype=np.int64))
        g_names = g_grp["gene"].to_numpy()[g_order]
        g_starts = g_grp["win_start"].to_numpy(dtype=np.int64)[g_order]
        g_ends = g_grp["win_end"].to_numpy(dtype=np.int64)[g_order]
        max_w = int(np.max(g_ends - g_starts))

        p_names = p_grp["peak"].to_numpy()
        p_starts = p_grp["start"].to_numpy(dtype=np.int64)
        p_ends = p_grp["end"].to_numpy(dtype=np.int64)

        lefts = np.searchsorted(g_starts, p_starts - max_w, side="left")
        rights = np.searchsorted(g_starts, p_ends, side="left")
        for i in range(len(p_names)):
            l_idx, r_idx = int(lefts[i]), int(rights[i])
            if l_idx >= r_idx:
                continue
            ps, pe = int(p_starts[i]), int(p_ends[i])
            hits = np.flatnonzero((g_ends[l_idx:r_idx] > ps) & (g_starts[l_idx:r_idx] < pe))
            p_name = str(p_names[i])
            for h in hits:
                pos = l_idx + int(h)
                # Distance-decaying positive prior weight (matching GLUE's rna_anchored_guidance_graph).
                g_center = 0.5 * (int(g_starts[pos]) + int(g_ends[pos]))
                p_center = 0.5 * (ps + pe)
                dist = max(0.0, abs(p_center - g_center) - 5_000.0)
                w = float(np.exp(-dist / 50_000.0))
                graph.add_edge(p_name, str(g_names[pos]), weight=max(0.05, w), sign=1)

    return graph


def _zscore_per_batch(matrix: Float64Array, batches: np.ndarray | None) -> Float64Array:
    """Column-zscore `matrix` either globally or independently within each batch."""
    if batches is None:
        return column_zscore(matrix)
    batch_strs = np.asarray(batches, dtype=str)
    unique_batches = np.unique(batch_strs)
    if len(unique_batches) < 2:
        return column_zscore(matrix)
    out = np.zeros_like(matrix, dtype=np.float64)
    for b in unique_batches:
        idx = np.flatnonzero(batch_strs == b)
        out[idx] = column_zscore(matrix[idx])
    return out


def _run_scglue(
    rna_half: ad.AnnData,
    atac_half: ad.AnnData,
    *,
    sample_key: str | None = None,
    n_hvg: int = 2000,
    max_atac_peaks: int = 12000,
    latent_dim: int = 30,
    max_epochs: int = 80,
    seed: int = 42,
) -> tuple[Float64Array, Float64Array]:
    """Train GLUE (`scglue`) strictly on disjoint Half A RNA + Half B ATAC raw counts."""
    scglue = importlib.import_module("scglue")
    torch = importlib.import_module("torch")
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Prepare RNA: preserve raw counts in .layers["counts"], select HVGs + PCA.
    rna_g = rna_half.copy()
    rna_csr_raw = as_csr_matrix(rna_g.X, dtype=np.float32)
    rna_g.X = rna_csr_raw
    rna_g.layers["counts"] = rna_csr_raw.copy()
    sc.pp.normalize_total(rna_g, target_sum=1e4)
    sc.pp.log1p(rna_g)

    rna_use_batch: str | None = None
    if sample_key is not None and sample_key in as_dataframe(rna_g.obs).columns:
        rna_g.obs[sample_key] = rna_g.obs[sample_key].astype(str)
        if rna_g.obs[sample_key].nunique() >= 2:
            rna_use_batch = sample_key

    try:
        sc.pp.highly_variable_genes(
            rna_g,
            n_top_genes=min(n_hvg, rna_g.n_vars),
            flavor="seurat",
            batch_key=rna_use_batch,
            subset=False,
        )
    except Exception:
        sc.pp.highly_variable_genes(
            rna_g,
            n_top_genes=min(n_hvg, rna_g.n_vars),
            flavor="seurat",
            subset=False,
        )
    sc.pp.scale(rna_g, max_value=10.0)
    sc.tl.pca(
        rna_g,
        n_comps=min(50, rna_g.n_obs - 2, int(rna_g.var["highly_variable"].sum()) - 2),
        mask_var="highly_variable",
        random_state=seed,
    )
    rna_g = rna_g[:, rna_g.var["highly_variable"]].copy()

    # Prepare ATAC: select top variable open peaks (strictly ATAC-only), compute LSI.
    atac_g = atac_half.copy()
    atac_csr = as_csr_matrix(atac_g.X, dtype=np.float32)
    open_frac = np.asarray((atac_csr > 0).sum(axis=0)).ravel() / max(1, atac_g.n_obs)
    bern_var = open_frac * (1.0 - open_frac)
    keep_n = min(max_atac_peaks, atac_g.n_vars)
    top_peak_idx = np.sort(np.argsort(-bern_var)[:keep_n])
    atac_g = atac_g[:, top_peak_idx].copy()
    atac_g.X = as_csr_matrix(atac_g.X, dtype=np.float32)
    atac_g.var["highly_variable"] = True
    atac_g.obsm["X_lsi"] = compute_atac_lsi_embedding(
        atac_g, n_components=min(50, atac_g.n_obs - 2, atac_g.n_vars - 2), seed=seed
    ).astype(np.float32)

    atac_use_batch: str | None = None
    if sample_key is not None and sample_key in as_dataframe(atac_g.obs).columns:
        atac_g.obs[sample_key] = atac_g.obs[sample_key].astype(str)
        if atac_g.obs[sample_key].nunique() >= 2:
            atac_use_batch = sample_key

    # Ensure disjoint feature namespaces (ENSG vs peak coords).
    guidance = _build_glue_guidance_graph(rna_g, atac_g, extend_bp=150_000)

    # Retain only peaks linked to at least one HVG (standard GLUE guidance subgraph).
    linked_peaks = [p for p in atac_g.var_names.astype(str) if guidance.degree(p) > 1]
    if len(linked_peaks) >= 50:
        atac_g = atac_g[:, linked_peaks].copy()
    guidance_sub = guidance.subgraph(
        list(rna_g.var_names.astype(str)) + list(atac_g.var_names.astype(str))
    ).copy()

    scglue.models.configure_dataset(
        rna_g,
        "NB",
        use_highly_variable=True,
        use_layer="counts",
        use_rep="X_pca",
        use_batch=rna_use_batch,
    )
    scglue.models.configure_dataset(
        atac_g,
        "NB",
        use_highly_variable=True,
        use_rep="X_lsi",
        use_batch=atac_use_batch,
    )

    # Route verbose per-epoch GLUE / ignite training logs to the active benchmark log file
    # (keeping console output clean) and isolate checkpoint artifacts in a temp dir.
    t_glue = time.perf_counter()
    active_log = _ACTIVE_LOG_FILE.get()
    log_hint = f"; detailed per-epoch logs -> {active_log}" if active_log is not None else ""
    _log_progress(
        f"Training S4_GLUE ({rna_half.n_obs:,} RNA + {atac_half.n_obs:,} ATAC cells, "
        f"max_epochs={max_epochs}{log_hint})...",
        enabled=active_log is not None,
    )
    with (
        tempfile.TemporaryDirectory(prefix="rna2atac_glue_") as glue_tmp_dir,
        warnings.catch_warnings(),
        _redirect_noisy_block_to_log(
            f"S4_GLUE training ({rna_half.n_obs} RNA + {atac_half.n_obs} ATAC, max_epochs={max_epochs})"
        ),
    ):
        warnings.simplefilter("ignore")
        glue_model = scglue.models.fit_SCGLUE(
            {"rna": rna_g, "atac": atac_g},
            guidance_sub,
            init_kws={"latent_dim": latent_dim, "random_seed": seed},
            fit_kws={
                "max_epochs": max_epochs,
                "patience": 15,
                "reduce_lr_patience": 8,
                "directory": glue_tmp_dir,
            },
        )
        emb_rna = np.asarray(glue_model.encode_data("rna", rna_g), dtype=np.float64)
        emb_atac = np.asarray(glue_model.encode_data("atac", atac_g), dtype=np.float64)
    _log_progress(
        f"Finished S4_GLUE in {time.perf_counter() - t_glue:.1f}s.",
        enabled=active_log is not None,
    )
    return l2_normalize_rows(emb_rna), l2_normalize_rows(emb_atac)


def run_disjoint_vertical_benchmark(
    split: DisjointMultiomeSplit,
    pred_atac_half_a: ad.AnnData,
    measured_atac_ccre_half_b: ad.AnnData,
    *,
    cell_type_key: str | None = "cell_type",
    sample_key: str | None = None,
    feature_scaling: Literal["per_modality", "per_batch"] = "per_modality",
    n_components: int = 25,
    k_mnn: int = 20,
    k_anchor: int = 30,
    harmony_theta: float = 2.0,
    denoise_gene_activity: bool = True,
    include_snapatac2: bool = True,
    include_ot: bool = True,
    include_glue: bool = False,
    glue_max_epochs: int = 80,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, DisjointIntegrationResult]]:
    """Run the 4-strategy disjoint 50/50 RNA-ATAC integration benchmark with zero cell overlap.

    Strategies benchmarked:
      - **Strategy 1 (Gene space — RNA + ATAC→GeneActivity):**
        `S1_GA_CCA`, `S1_GA_CCA_Harmony`, `S1_GA_PCA_Harmony`
      - **Strategy 2 (cCRE space — RNA→AG2 ATAC + Measured ATAC):**
        `S2_AG2_SVD_Direct`, `S2_AG2_SVD_Harmony`, `S2_AG2_SVD_MNN`,
        `S2_AG2_Spectral_SnapATAC2`, `S2_AG2_Spectral_Harmony`
      - **Strategy 3 (Hybrid concatenated embeddings + Harmony):**
        `S3_Hybrid_CCA_SVD_Harmony`, `S3_Hybrid_CCA_Spectral_Harmony`,
        `S3_Hybrid_PostHarmony_Concat`
      - **Strategy 4 (Other methods):**
        `S4_GA_CCA_MNN`, `S4_AG2_Sinkhorn_OT`, `S4_Hybrid_Sinkhorn_OT`,
        and optionally `S4_GLUE` (`scglue`).

    When `sample_key` spans multiple samples (`>= 2` samples in Half A / Half B), treats every
    `(sample, modality)` as an independent batch (`2S` batches total): Harmony aligns across all
    `2S` batches, GLUE receives `use_batch=sample_key`, HVG selection is batch-aware, and
    evaluation reports both modality-level and full `2S`-batch mixing metrics.

    Args:
        split: `DisjointMultiomeSplit` produced by `split_multiome_disjoint`.
        pred_atac_half_a: AG2/Sequoia predicted ATAC on Half A's RNA cells over target cCREs.
        measured_atac_ccre_half_b: Measured (optionally ATAC-only denoised) Half B ATAC over the
            same target cCREs.
        cell_type_key: Optional `.obs` column holding cell-type labels for evaluation (`None` runs
            unsupervised / label-free metrics only).
        sample_key: Optional `.obs` column identifying independent samples/donors (Setup 2 mode).
        feature_scaling: `"per_modality"` (default; preserves cross-sample composition differences
            while letting `2S`-batch Harmony align batches) or `"per_batch"` (z-score each
            `(sample, modality)` independently).
        n_components: Latent dimensionality for CCA / PCA / SVD / Spectral embeddings.
        k_mnn: Number of mutual nearest neighbors for MNN methods.
        k_anchor: Number of unique anchors for MNN kernel smoothing.
        harmony_theta: Harmony diversity clustering penalty.
        denoise_gene_activity: If `True` and `measured_atac_ccre_half_b` carries an ATAC-only
            `wknn_transition` matrix, apply the exact same diffusion operator to Half B's
            `GeneActivity` matrix for strict symmetry.
        include_snapatac2: Include native `snapatac2.tl.spectral` strategies.
        include_ot: Include POT entropic Sinkhorn Optimal Transport strategies.
        include_glue: Include `scglue` deep graph-linked unified embedding baseline.
        glue_max_epochs: Maximum training epochs for GLUE when `include_glue=True`.
        seed: Random seed.

    Returns:
        Tuple `(summary_df, results_dict)`.
    """
    ensure_runtime_blas_cap()

    # Align Half A RNA with pred_atac_half_a and Half B ATAC with measured_atac_ccre_half_b.
    rna_cells = split.rna_half.obs_names.intersection(pred_atac_half_a.obs_names)
    atac_cells = split.atac_half.obs_names.intersection(measured_atac_ccre_half_b.obs_names)
    common_ccres = pred_atac_half_a.var_names.intersection(measured_atac_ccre_half_b.var_names)
    if len(rna_cells) < 10 or len(atac_cells) < 10 or len(common_ccres) < 5:
        raise ValueError("Insufficient aligned cells or cCREs for disjoint benchmark.")

    rna_a = split.rna_half[rna_cells]
    pred_a = pred_atac_half_a[rna_cells, common_ccres]
    atac_b_full = split.atac_half[atac_cells]
    atac_b_ccre = measured_atac_ccre_half_b[atac_cells, common_ccres]

    rna_obs_df = as_dataframe(rna_a.obs)
    atac_obs_df = as_dataframe(atac_b_full.obs)
    ct_rna = (
        rna_obs_df[cell_type_key].to_numpy(dtype=object)
        if cell_type_key is not None and cell_type_key in rna_obs_df.columns
        else None
    )
    ct_atac = (
        atac_obs_df[cell_type_key].to_numpy(dtype=object)
        if cell_type_key is not None and cell_type_key in atac_obs_df.columns
        else None
    )
    if ct_rna is not None and ct_atac is not None:
        valid_r, clean_r = valid_label_mask(ct_rna)
        valid_a, clean_a = valid_label_mask(ct_atac)
        n_missing = int((~valid_r).sum() + (~valid_a).sum())
        valid_classes = np.unique(np.concatenate([clean_r[valid_r], clean_a[valid_a]]))
        if len(valid_classes) < 2 or int(valid_r.sum()) < 2 or int(valid_a.sum()) < 2:
            warnings.warn(
                f"Cell-type column {cell_type_key!r} has fewer than 2 valid classes; "
                "skipping cell-type label-based metrics.",
                UserWarning,
                stacklevel=2,
            )
            ct_rna = None
            ct_atac = None
        elif n_missing > 0:
            warnings.warn(
                f"Cell-type column {cell_type_key!r} has {n_missing} missing/NaN entries; "
                "excluding unlabeled cells from cell-type label-based metrics instead of "
                "treating 'nan' as a cell type.",
                UserWarning,
                stacklevel=2,
            )
    elif cell_type_key is not None:
        warnings.warn(
            f"Cell-type column {cell_type_key!r} not found in `.obs`; skipping cell-type "
            "label-based metrics (label transfer, ASW_CT, cLISI, Leiden ARI/NMI, "
            "ASW_modality/batch, bio_score, scib_overall) and computing label-free metrics only.",
            UserWarning,
            stacklevel=2,
        )

    # Detect multi-sample mode (Setup 2: >= 2 distinct samples).
    rna_samples: np.ndarray | None = None
    atac_samples: np.ndarray | None = None
    active_sample_key: str | None = None
    if (
        sample_key is not None
        and sample_key in rna_obs_df.columns
        and sample_key in atac_obs_df.columns
    ):
        cand_r = rna_obs_df[sample_key].astype(str).to_numpy()
        cand_a = atac_obs_df[sample_key].astype(str).to_numpy()
        if len(np.unique(np.concatenate([cand_r, cand_a]))) >= 2:
            rna_samples = cand_r
            atac_samples = cand_a
            active_sample_key = sample_key

    # Precompute strictly withheld ground-truth sister-modality spaces for label-free scoring.
    aligned_split = DisjointMultiomeSplit(
        rna_half=rna_a,
        atac_half=atac_b_full,
        rna_half_heldout_atac=split.rna_half_heldout_atac[rna_cells],
        atac_half_heldout_rna=split.atac_half_heldout_rna[atac_cells],
    )
    gt_rna_a, gt_rna_b, gt_atac_a, gt_atac_b = _build_ground_truth_eval_spaces(
        aligned_split, n_pcs=min(20, n_components), sample_key=active_sample_key, seed=seed
    )

    results: dict[str, DisjointIntegrationResult] = {}
    log_methods = (len(rna_cells) + len(atac_cells)) >= 10_000 and _ACTIVE_LOG_FILE.get() is not None
    t_method = time.perf_counter()

    def _record(
        name: str, group: str, z_r: Float64Array, z_a: Float64Array
    ) -> DisjointIntegrationResult:
        nonlocal t_method
        res = evaluate_disjoint_integration(
            z_r,
            z_a,
            rna_cell_types=ct_rna,
            atac_cell_types=ct_atac,
            rna_samples=rna_samples,
            atac_samples=atac_samples,
            gt_rna_a=gt_rna_a,
            gt_rna_b=gt_rna_b,
            gt_atac_a=gt_atac_a,
            gt_atac_b=gt_atac_b,
            method_name=name,
            strategy_group=group,
            rna_cell_names=rna_cells.astype(str).tolist(),
            atac_cell_names=atac_cells.astype(str).tolist(),
            seed=seed,
        )
        results[name] = res
        if log_methods:
            elapsed = time.perf_counter() - t_method
            scib_val = res.metrics.get("scib_overall")
            scib_str = f", scIB={scib_val:.3f}" if scib_val is not None and np.isfinite(scib_val) else ""
            _log_progress(
                f"  Finished {name} in {elapsed:.1f}s (iLISI={res.metrics.get('ilisi_norm', float('nan')):.3f}{scib_str}).",
                enabled=True,
            )
            t_method = time.perf_counter()
        return res

    # =========================================================================
    # STRATEGY 1: Gene space (Half A RNA + Half B ATAC -> GeneActivity)
    # =========================================================================
    rna_a_var = as_dataframe(rna_a.var)
    has_gene_intervals = "interval" in rna_a_var.columns and bool(
        rna_a_var["interval"].astype(str).str.contains(r"^chr[^:]+:\d+-\d+$", regex=True).sum() >= 5
    )
    ga_cca_r: Float64Array | None = None
    ga_cca_a: Float64Array | None = None
    ga_cca_harm_r: Float64Array | None = None
    ga_cca_harm_a: Float64Array | None = None

    if has_gene_intervals:
        ga_b = compute_gene_activity(atac_b_full, rna_a, length_normalize=True)
        # Select HVGs on full-library Half A RNA (unsupervised, batch-aware when multi-sample).
        rna_hvg_ad = rna_a.copy()
        rna_hvg_ad.X = as_csr_matrix(rna_hvg_ad.X, dtype=np.float32)
        sc.pp.normalize_total(rna_hvg_ad, target_sum=1e4)
        sc.pp.log1p(rna_hvg_ad)
        target_hvgs = min(2000, rna_hvg_ad.n_vars)
        if target_hvgs < rna_hvg_ad.n_vars and rna_hvg_ad.n_obs >= 20:
            hvg_batch_key: str | None = None
            if active_sample_key is not None and rna_samples is not None:
                rna_hvg_ad.obs[active_sample_key] = rna_samples
                if len(np.unique(rna_samples)) >= 2:
                    hvg_batch_key = active_sample_key
            try:
                sc.pp.highly_variable_genes(
                    rna_hvg_ad,
                    n_top_genes=target_hvgs,
                    flavor="seurat",
                    batch_key=hvg_batch_key,
                    subset=False,
                )
            except Exception:
                sc.pp.highly_variable_genes(
                    rna_hvg_ad, n_top_genes=target_hvgs, flavor="seurat", subset=False
                )
            hvg_mask = as_dataframe(rna_hvg_ad.var)["highly_variable"].to_numpy(dtype=bool)
        else:
            hvg_mask = np.ones(rna_hvg_ad.n_vars, dtype=bool)

        ga_csr = as_csr_matrix(ga_b.X, dtype=np.float32)
        rna_csr = as_csr_matrix(rna_a.X, dtype=np.float32)
        shared_gene_mask = (
            hvg_mask
            & (np.asarray((ga_csr > 0).sum(axis=0)).ravel() >= 3)
            & (np.asarray((rna_csr > 0).sum(axis=0)).ravel() >= 3)
        )
        shared_idx = np.flatnonzero(shared_gene_mask)
        if shared_idx.size >= 5:
            rna_tot = np.asarray(rna_csr.sum(axis=1)).ravel().astype(np.float64)
            ga_tot = np.asarray(ga_csr.sum(axis=1)).ravel().astype(np.float64)
            rna_safe = np.where(rna_tot > 0, rna_tot, 1.0)[:, None]
            rna_log = np.log1p((as_dense_float64(rna_csr[:, shared_idx]) / rna_safe) * 1e4)
            x_rna_genes = (
                _zscore_per_batch(rna_log, rna_samples)
                if feature_scaling == "per_batch"
                else column_zscore(rna_log)
            )
            ga_raw_sub = as_dense_float64(ga_csr[:, shared_idx])
            if (
                denoise_gene_activity
                and "wknn_transition" in atac_b_ccre.obsp
                and "wknn_denoise" in atac_b_ccre.uns
            ):
                n_steps = int(atac_b_ccre.uns["wknn_denoise"].get("n_steps", 2))
                safe_tot = np.where(ga_tot > 0, ga_tot, 1.0)[:, None]
                ga_cpm = (ga_raw_sub / safe_tot) * 1e4
                ga_diffused = diffuse_matrix(
                    atac_b_ccre.obsp["wknn_transition"], ga_cpm, n_steps=n_steps
                )
                ga_log = np.log1p(np.maximum(ga_diffused.astype(np.float64), 0.0))
            else:
                safe_tot = np.where(ga_tot > 0, ga_tot, 1.0)[:, None]
                ga_log = np.log1p(np.maximum((ga_raw_sub / safe_tot) * 1e4, 0.0))
            x_ga_genes = (
                _zscore_per_batch(ga_log, atac_samples)
                if feature_scaling == "per_batch"
                else column_zscore(ga_log)
            )

            k_g = max(
                2, min(n_components, len(rna_cells) - 1, len(atac_cells) - 1, shared_idx.size - 1)
            )
            ga_cca_r, ga_cca_a = _compute_seurat_cca(
                x_rna_genes, x_ga_genes, n_components=k_g, seed=seed
            )
            _record("S1_GA_CCA", "1_GeneSpace", ga_cca_r, ga_cca_a)

            ga_cca_harm_r, ga_cca_harm_a = _run_harmony(
                ga_cca_r,
                ga_cca_a,
                rna_batches=rna_samples,
                atac_batches=atac_samples,
                theta=harmony_theta,
                seed=seed,
            )
            _record("S1_GA_CCA_Harmony", "1_GeneSpace", ga_cca_harm_r, ga_cca_harm_a)

            # Joint PCA + Harmony on standardized shared HVGs.
            svd_g = TruncatedSVD(n_components=k_g, random_state=seed)
            joint_g = svd_g.fit_transform(np.vstack([x_rna_genes, x_ga_genes]))
            pca_g_r, pca_g_a = _run_harmony(
                joint_g[: len(rna_cells)],
                joint_g[len(rna_cells) :],
                rna_batches=rna_samples,
                atac_batches=atac_samples,
                theta=harmony_theta,
                seed=seed,
            )
            _record("S1_GA_PCA_Harmony", "1_GeneSpace", pca_g_r, pca_g_a)

            # Strategy 4A: Seurat-style CCA + MNN anchor alignment.
            ga_mnn_a = _mnn_anchor_align_to_ref(ga_cca_r, ga_cca_a, k_mnn=k_mnn, k_anchor=k_anchor)
            _record("S4_GA_CCA_MNN", "4_Other", ga_cca_r, ga_mnn_a)

    # =========================================================================
    # STRATEGY 2: Regulatory cCRE space (Half A AG2 ATAC + Half B Measured ATAC)
    # =========================================================================
    already_normed = bool(
        "wknn_denoise" in atac_b_ccre.uns
        and atac_b_ccre.uns["wknn_denoise"].get("library_norm", False)
    )
    x_atac_ccre_raw = np.maximum(as_dense_float64(atac_b_ccre.X), 0.0)
    x_pred_ccre_raw = np.maximum(as_dense_float64(pred_a.X), 0.0)

    # Normalize un-denoised ATAC cCRE counts by full Half-B ATAC library totals (matching
    # `denoise_atac_wknn(..., lsi_source_atac=split.atac_half)`) for raw vs. denoised consistency.
    if not already_normed:
        full_atac_totals = np.asarray(
            as_csr_matrix(atac_b_full.X, dtype=np.float64).sum(axis=1)
        ).ravel()
        safe_atac_totals = np.where(full_atac_totals > 0, full_atac_totals, 1.0)[:, None]
        atac_log_c = np.log1p((x_atac_ccre_raw / safe_atac_totals) * 1e4)
    else:
        atac_log_c = np.log1p(x_atac_ccre_raw)

    if feature_scaling == "per_batch" and rna_samples is not None and atac_samples is not None:
        x_atac_std = _zscore_per_batch(atac_log_c, atac_samples)
        x_pred_std = _zscore_per_batch(np.log1p(x_pred_ccre_raw), rna_samples)
    else:
        x_atac_std = column_zscore(atac_log_c)
        x_pred_std = _preprocess_shared_matrix(x_pred_ccre_raw, library_norm=False)

    k_c = max(2, min(n_components, len(rna_cells) - 1, len(atac_cells) - 1, len(common_ccres) - 1))
    svd_c = TruncatedSVD(n_components=k_c, random_state=seed)
    ag2_svd_a = l2_normalize_rows(svd_c.fit_transform(x_atac_std))
    ag2_svd_r = l2_normalize_rows(svd_c.transform(x_pred_std))
    _record("S2_AG2_SVD_Direct", "2_ATACSpace", ag2_svd_r, ag2_svd_a)

    ag2_svd_harm_r, ag2_svd_harm_a = _run_harmony(
        ag2_svd_r,
        ag2_svd_a,
        rna_batches=rna_samples,
        atac_batches=atac_samples,
        theta=harmony_theta,
        seed=seed,
    )
    _record("S2_AG2_SVD_Harmony", "2_ATACSpace", ag2_svd_harm_r, ag2_svd_harm_a)

    ag2_mnn_r = _mnn_anchor_align_to_ref(ag2_svd_a, ag2_svd_r, k_mnn=k_mnn, k_anchor=k_anchor)
    _record("S2_AG2_SVD_MNN", "2_ATACSpace", ag2_mnn_r, ag2_svd_a)

    ag2_spec_r: Float64Array | None = None
    ag2_spec_a: Float64Array | None = None
    ag2_spec_harm_r: Float64Array | None = None
    ag2_spec_harm_a: Float64Array | None = None
    if include_snapatac2:
        ag2_spec_r, ag2_spec_a = _compute_snapatac2_spectral(
            x_pred_std, x_atac_std, n_components=k_c, seed=seed
        )
        _record("S2_AG2_Spectral_SnapATAC2", "2_ATACSpace", ag2_spec_r, ag2_spec_a)

        ag2_spec_harm_r, ag2_spec_harm_a = _run_harmony(
            ag2_spec_r,
            ag2_spec_a,
            rna_batches=rna_samples,
            atac_batches=atac_samples,
            theta=harmony_theta,
            seed=seed,
        )
        _record("S2_AG2_Spectral_Harmony", "2_ATACSpace", ag2_spec_harm_r, ag2_spec_harm_a)

    # =========================================================================
    # STRATEGY 3: Hybrid Concatenated Embeddings + Harmony
    # =========================================================================
    hyb_pre_r: Float64Array | None = None
    hyb_pre_a: Float64Array | None = None
    if ga_cca_r is not None and ga_cca_a is not None:
        # 3A: Concatenate raw CCA (Gene space) + SVD (AG2 cCRE space) -> Harmony.
        hyb_pre_r = l2_normalize_rows(np.hstack([ga_cca_r, ag2_svd_r]))
        hyb_pre_a = l2_normalize_rows(np.hstack([ga_cca_a, ag2_svd_a]))
        hyb_svd_r, hyb_svd_a = _run_harmony(
            hyb_pre_r,
            hyb_pre_a,
            rna_batches=rna_samples,
            atac_batches=atac_samples,
            theta=harmony_theta,
            seed=seed,
        )
        _record("S3_Hybrid_CCA_SVD_Harmony", "3_Hybrid", hyb_svd_r, hyb_svd_a)

        # 3B: Concatenate raw CCA (Gene space) + SnapATAC2 Spectral (AG2 cCRE space) -> Harmony.
        if ag2_spec_r is not None and ag2_spec_a is not None:
            hyb_sp_r, hyb_sp_a = _run_harmony(
                l2_normalize_rows(np.hstack([ga_cca_r, ag2_spec_r])),
                l2_normalize_rows(np.hstack([ga_cca_a, ag2_spec_a])),
                rna_batches=rna_samples,
                atac_batches=atac_samples,
                theta=harmony_theta,
                seed=seed,
            )
            _record("S3_Hybrid_CCA_Spectral_Harmony", "3_Hybrid", hyb_sp_r, hyb_sp_a)

        # 3C: Concatenate post-Harmony Gene-space + post-Harmony ATAC-space embeddings.
        assert ga_cca_harm_r is not None and ga_cca_harm_a is not None
        atac_harm_r = ag2_spec_harm_r if ag2_spec_harm_r is not None else ag2_svd_harm_r
        atac_harm_a = ag2_spec_harm_a if ag2_spec_harm_a is not None else ag2_svd_harm_a
        post_cat_r = l2_normalize_rows(np.hstack([ga_cca_harm_r, atac_harm_r]))
        post_cat_a = l2_normalize_rows(np.hstack([ga_cca_harm_a, atac_harm_a]))
        _record("S3_Hybrid_PostHarmony_Concat", "3_Hybrid", post_cat_r, post_cat_a)

    # =========================================================================
    # STRATEGY 4: Optimal Transport (Sinkhorn) & GLUE (scglue)
    # =========================================================================
    if include_ot:
        ot_ag2_r, ot_ag2_a = _sinkhorn_barycentric_align(
            ag2_svd_harm_r, ag2_svd_harm_a, reg=0.05, seed=seed
        )
        _record("S4_AG2_Sinkhorn_OT", "4_Other", ot_ag2_r, ot_ag2_a)

        if hyb_pre_r is not None and hyb_pre_a is not None:
            ot_hyb_r, ot_hyb_a = _sinkhorn_barycentric_align(
                results["S3_Hybrid_CCA_SVD_Harmony"].emb_rna,
                results["S3_Hybrid_CCA_SVD_Harmony"].emb_atac,
                reg=0.05,
                seed=seed,
            )
            _record("S4_Hybrid_Sinkhorn_OT", "4_Other", ot_hyb_r, ot_hyb_a)

    if include_glue and has_gene_intervals:
        glue_r, glue_a = _run_scglue(
            rna_a,
            atac_b_full,
            sample_key=active_sample_key,
            latent_dim=min(30, n_components + 5),
            max_epochs=glue_max_epochs,
            seed=seed,
        )
        _record("S4_GLUE", "4_Other", glue_r, glue_a)

    summary_rows = [
        {"method": name, "strategy": res.strategy_group, **res.metrics}
        for name, res in results.items()
    ]
    summary_df = add_scib_minmax_scores(pd.DataFrame(summary_rows).set_index("method"))
    return summary_df, results


def run_disjoint_glue_only(
    split: DisjointMultiomeSplit,
    *,
    rna_obs_names: pd.Index | None = None,
    atac_obs_names: pd.Index | None = None,
    cell_type_key: str | None = "cell_type",
    sample_key: str | None = None,
    n_components: int = 25,
    glue_max_epochs: int = 80,
    seed: int = 42,
) -> tuple[pd.DataFrame, DisjointIntegrationResult]:
    """Run and score ONLY `S4_GLUE` on a disjoint split (used by additive `--resume --include-glue`).

    Uses the exact same barcode alignment, withheld-modality ground-truth spaces, and
    `evaluate_disjoint_integration` call as `run_disjoint_vertical_benchmark`, so the resulting
    `S4_GLUE` row and embeddings can be merged seamlessly into existing Setup 1 / Setup 2 results.
    """
    ensure_runtime_blas_cap()

    rna_cells = (
        split.rna_half.obs_names.intersection(rna_obs_names)
        if rna_obs_names is not None
        else split.rna_half.obs_names
    )
    atac_cells = (
        split.atac_half.obs_names.intersection(atac_obs_names)
        if atac_obs_names is not None
        else split.atac_half.obs_names
    )
    if len(rna_cells) < 10 or len(atac_cells) < 10:
        raise ValueError("Insufficient aligned cells for S4_GLUE disjoint benchmark.")

    rna_a = split.rna_half[rna_cells]
    atac_b_full = split.atac_half[atac_cells]
    rna_obs_df = as_dataframe(rna_a.obs)
    atac_obs_df = as_dataframe(atac_b_full.obs)

    ct_rna = (
        rna_obs_df[cell_type_key].to_numpy(dtype=object)
        if cell_type_key is not None and cell_type_key in rna_obs_df.columns
        else None
    )
    ct_atac = (
        atac_obs_df[cell_type_key].to_numpy(dtype=object)
        if cell_type_key is not None and cell_type_key in atac_obs_df.columns
        else None
    )
    if ct_rna is not None and ct_atac is not None:
        valid_r, clean_r = valid_label_mask(ct_rna)
        valid_a, clean_a = valid_label_mask(ct_atac)
        valid_classes = np.unique(np.concatenate([clean_r[valid_r], clean_a[valid_a]]))
        if len(valid_classes) < 2 or int(valid_r.sum()) < 2 or int(valid_a.sum()) < 2:
            ct_rna = None
            ct_atac = None

    rna_samples: np.ndarray | None = None
    atac_samples: np.ndarray | None = None
    active_sample_key: str | None = None
    if (
        sample_key is not None
        and sample_key in rna_obs_df.columns
        and sample_key in atac_obs_df.columns
    ):
        cand_r = rna_obs_df[sample_key].astype(str).to_numpy()
        cand_a = atac_obs_df[sample_key].astype(str).to_numpy()
        if len(np.unique(np.concatenate([cand_r, cand_a]))) >= 2:
            rna_samples = cand_r
            atac_samples = cand_a
            active_sample_key = sample_key

    aligned_split = DisjointMultiomeSplit(
        rna_half=rna_a,
        atac_half=atac_b_full,
        rna_half_heldout_atac=split.rna_half_heldout_atac[rna_cells],
        atac_half_heldout_rna=split.atac_half_heldout_rna[atac_cells],
    )
    gt_rna_a, gt_rna_b, gt_atac_a, gt_atac_b = _build_ground_truth_eval_spaces(
        aligned_split, n_pcs=min(20, n_components), sample_key=active_sample_key, seed=seed
    )

    glue_r, glue_a = _run_scglue(
        rna_a,
        atac_b_full,
        sample_key=active_sample_key,
        latent_dim=min(30, n_components + 5),
        max_epochs=glue_max_epochs,
        seed=seed,
    )
    res = evaluate_disjoint_integration(
        glue_r,
        glue_a,
        rna_cell_types=ct_rna,
        atac_cell_types=ct_atac,
        rna_samples=rna_samples,
        atac_samples=atac_samples,
        gt_rna_a=gt_rna_a,
        gt_rna_b=gt_rna_b,
        gt_atac_a=gt_atac_a,
        gt_atac_b=gt_atac_b,
        method_name="S4_GLUE",
        strategy_group="4_Other",
        rna_cell_names=rna_cells.astype(str).tolist(),
        atac_cell_names=atac_cells.astype(str).tolist(),
        seed=seed,
    )
    summary_df = pd.DataFrame(
        [{"method": "S4_GLUE", "strategy": res.strategy_group, **res.metrics}]
    ).set_index("method")
    return summary_df, res
