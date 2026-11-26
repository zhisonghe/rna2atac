"""Unpaired cross-modal RNA-ATAC integration benchmark and relative-distance diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from rna2atac.denoise import diffuse_matrix
from rna2atac.intervals import GRCH38_CHROM_LENGTHS


@dataclass
class IntegrationResult:
    """Joint / reference-projected embeddings and pairing + label-transfer metrics."""

    method_name: str
    ref_emb: np.ndarray  # shape (N, D), measured target modality embedding (fixed for ATAC space)
    qry_emb: np.ndarray  # shape (N, D), projected/aligned query modality embedding
    cell_names: list[str]
    metrics: dict[str, float]
    per_cell_rel_dist: np.ndarray  # shape (N,), Euclidean chord relative distance
    per_cell_type_metrics: pd.DataFrame | None = None


def _to_dense_float(x) -> np.ndarray:
    return x.toarray().astype(np.float64) if sp.issparse(x) else np.asarray(x, dtype=np.float64)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-9)


def _zscore_columns(arr: np.ndarray) -> np.ndarray:
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (arr - mean) / std


def _preprocess_shared_matrix(
    x: np.ndarray | sp.spmatrix,
    *,
    library_norm: bool = True,
    total_counts: np.ndarray | None = None,
    target_sum: float = 1e4,
) -> np.ndarray:
    """Unsupervised per-modality normalization: optional library norm -> log1p -> per-feature z-score."""
    arr = np.maximum(_to_dense_float(x), 0.0)
    if library_norm:
        row_sums = (
            np.asarray(total_counts, dtype=np.float64).reshape(-1, 1)
            if total_counts is not None
            else arr.sum(axis=1, keepdims=True)
        )
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        arr = (arr / row_sums) * target_sum
    arr = np.log1p(arr)
    return _zscore_columns(arr)


def _tfidf_log_matrix(x: np.ndarray | sp.spmatrix) -> np.ndarray:
    """Standard Signac-style log(TF * IDF) + per-feature z-score for sparse scATAC matrices."""
    arr = np.maximum(_to_dense_float(x), 0.0)
    tf = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    n_cells = arr.shape[0]
    df = np.sum(arr > 0, axis=0, keepdims=True)
    idf = np.log1p(n_cells / np.maximum(df, 1.0))
    mat = np.log1p(tf * idf * 1e4)
    return _zscore_columns(mat)


def _mnn_anchor_align_to_ref(
    ref_emb: np.ndarray,
    qry_emb: np.ndarray,
    *,
    k_mnn: int = 20,
    k_anchor: int = 30,
    sigma_scale: float = 1.0,
) -> np.ndarray:
    """Unsupervised Seurat/Signac-style MNN anchor alignment keeping `ref_emb` fixed.

    Aggregates MNN deltas per unique query anchor coordinate before computing local anchor
    bandwidths so tied/identical metacell embeddings never collapse `sigma` to zero.
    """
    ref_norm = _l2_normalize_rows(ref_emb)
    qry_norm = _l2_normalize_rows(qry_emb)

    k_eff = min(k_mnn, ref_norm.shape[0] - 1, qry_norm.shape[0] - 1)
    nn_ref = NearestNeighbors(n_neighbors=k_eff, metric="cosine").fit(ref_norm)
    nn_qry = NearestNeighbors(n_neighbors=k_eff, metric="cosine").fit(qry_norm)

    _, q_to_r = nn_ref.kneighbors(qry_norm)
    _, r_to_q = nn_qry.kneighbors(ref_norm)

    r_to_q_sets = [set(row.tolist()) for row in r_to_q]
    # Group matched ref indices by unique query anchor cell q_idx.
    q_to_matched_r: dict[int, list[int]] = {}
    for q_idx in range(qry_norm.shape[0]):
        matched = [int(r_idx) for r_idx in q_to_r[q_idx] if q_idx in r_to_q_sets[int(r_idx)]]
        if matched:
            q_to_matched_r[q_idx] = matched

    if len(q_to_matched_r) < 5:
        dists, nbrs = nn_ref.kneighbors(qry_norm, n_neighbors=min(15, ref_norm.shape[0]))
        sigma = np.maximum(np.median(dists, axis=1, keepdims=True), 1e-4)
        w = np.exp(-0.5 * (dists / sigma) ** 2)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
        aligned = np.einsum("ij,ijd->id", w, ref_norm[nbrs])
        return _l2_normalize_rows(aligned)

    # Collapse identical query coordinates (e.g., interior cells sharing a metacell profile)
    # by rounding to 6 decimals so anchor neighbor search operates on distinct locations.
    coord_groups: dict[tuple[float, ...], list[np.ndarray]] = {}
    coord_reps: dict[tuple[float, ...], np.ndarray] = {}
    for q_idx, r_list in q_to_matched_r.items():
        q_vec = qry_norm[q_idx]
        key = tuple(np.round(q_vec, 6).tolist())
        delta_q = ref_norm[r_list].mean(axis=0) - q_vec
        coord_groups.setdefault(key, []).append(delta_q)
        if key not in coord_reps:
            coord_reps[key] = q_vec

    anchor_q_coords = np.vstack([coord_reps[k] for k in coord_groups])
    deltas = np.vstack([np.mean(coord_groups[k], axis=0) for k in coord_groups])

    k_anc_eff = min(k_anchor, len(anchor_q_coords))
    nn_anc = NearestNeighbors(n_neighbors=k_anc_eff, metric="cosine").fit(anchor_q_coords)
    anc_dists, anc_idx = nn_anc.kneighbors(qry_norm)

    # Use positive non-degenerate scale (median of positive distances if farthest is tiny).
    far_dist = anc_dists[:, -1:]
    pos_med = float(np.median(anc_dists[anc_dists > 1e-6])) if np.any(anc_dists > 1e-6) else 0.1
    sigma = np.where(far_dist > 1e-4, far_dist, pos_med) * sigma_scale
    w = np.exp(-0.5 * (anc_dists / sigma) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)

    correction = np.einsum("ij,ijd->id", w, deltas[anc_idx])
    return _l2_normalize_rows(qry_norm + correction)


def compute_gene_activity(
    atac: ad.AnnData,
    rna: ad.AnnData,
    *,
    upstream_bp: int = 2_000,
    length_normalize: bool = True,
) -> ad.AnnData:
    """Compute Signac/ArchR-style ATAC-inferred gene activity (gene body + upstream promoter).

    When `length_normalize=True` (default), divides each gene's summed ATAC counts by its
    genomic span in kilobases (RPK-like scaling) so 1-Mb genes do not overwhelm short
    marker genes like `CD3D`, `S100A8`, or `NKG7`.
    """
    if "interval" not in rna.var.columns:
        raise ValueError("`rna.var` must contain an `interval` column ('chr:start-end').")

    gene_rows: list[tuple[int, str, int, int, float]] = []
    for g_idx, raw in enumerate(rna.var["interval"].astype(str)):
        if ":" not in raw or "-" not in raw:
            continue
        chrom, span = raw.split(":", 1)
        if chrom not in GRCH38_CHROM_LENGTHS:
            continue
        try:
            s_str, e_str = span.split("-", 1)
            s, e = int(s_str), int(e_str)
        except ValueError:
            continue
        ext_s = max(0, s - upstream_bp)
        ext_e = e + upstream_bp
        span_kb = max((ext_e - ext_s) / 1000.0, 1.0)
        gene_rows.append((g_idx, chrom, ext_s, ext_e, span_kb))

    if not gene_rows:
        raise ValueError("No valid GRCh38 gene intervals found in `rna.var['interval']`.")

    genes_df = pd.DataFrame(gene_rows, columns=["gene_idx", "chrom", "start", "end", "span_kb"])
    peaks_df = atac.var.reset_index(drop=True)

    rows_p: list[np.ndarray] = []
    cols_g: list[np.ndarray] = []
    vals_w: list[np.ndarray] = []
    gene_groups = {str(ch): grp for ch, grp in genes_df.groupby("chrom", sort=False)}

    for chrom, p_grp in peaks_df.groupby("chrom", sort=False):
        g_grp = gene_groups.get(str(chrom))
        if g_grp is None or len(g_grp) == 0:
            continue
        g_order = np.argsort(g_grp["start"].to_numpy(dtype=np.int64))
        g_idx_sorted = g_grp["gene_idx"].to_numpy(dtype=np.int64)[g_order]
        g_starts = g_grp["start"].to_numpy(dtype=np.int64)[g_order]
        g_ends = g_grp["end"].to_numpy(dtype=np.int64)[g_order]
        g_spans_kb = g_grp["span_kb"].to_numpy(dtype=np.float64)[g_order]
        max_gene_len = int(np.max(g_ends - g_starts))

        p_indices = p_grp.index.to_numpy(dtype=np.int64)
        p_starts = p_grp["start"].to_numpy(dtype=np.int64)
        p_ends = p_grp["end"].to_numpy(dtype=np.int64)

        left = np.searchsorted(g_starts, p_starts - max_gene_len, side="left")
        right = np.searchsorted(g_starts, p_ends, side="left")

        lp: list[int] = []
        lg: list[int] = []
        lw: list[float] = []
        for k in range(len(p_indices)):
            lo, hi = int(left[k]), int(right[k])
            if lo >= hi:
                continue
            ps, pe = int(p_starts[k]), int(p_ends[k])
            hits = np.flatnonzero((g_ends[lo:hi] > ps) & (g_starts[lo:hi] < pe))
            p_i = int(p_indices[k])
            for h in hits:
                pos = lo + int(h)
                lp.append(p_i)
                lg.append(int(g_idx_sorted[pos]))
                lw.append(1.0 / float(g_spans_kb[pos]) if length_normalize else 1.0)

        if lp:
            rows_p.append(np.asarray(lp, dtype=np.int64))
            cols_g.append(np.asarray(lg, dtype=np.int64))
            vals_w.append(np.asarray(lw, dtype=np.float32))

    if not rows_p:
        raise ValueError("No overlaps found between ATAC peaks and RNA gene intervals.")

    mapping = sp.csr_matrix(
        (np.concatenate(vals_w), (np.concatenate(rows_p), np.concatenate(cols_g))),
        shape=(atac.n_vars, rna.n_vars),
        dtype=np.float32,
    )
    atac_x = atac.X.tocsr().astype(np.float32) if sp.issparse(atac.X) else sp.csr_matrix(atac.X, dtype=np.float32)
    ga_x = (atac_x @ mapping).tocsr()
    ga_x.eliminate_zeros()
    return ad.AnnData(X=ga_x, obs=atac.obs.copy(), var=rna.var.copy())


def _off_diag_row_medians(mat: np.ndarray) -> np.ndarray:
    """Compute per-row median excluding the diagonal entry (j != i)."""
    n = mat.shape[0]
    if n <= 1:
        return np.diag(mat).copy()
    mask = ~np.eye(n, dtype=bool)
    off = mat[mask].reshape(n, n - 1)
    return np.median(off, axis=1)


def evaluate_cross_modal_embedding(
    ref_emb: np.ndarray,
    qry_emb: np.ndarray,
    *,
    cell_types: np.ndarray | None = None,
    k_transfer: int = 15,
    method_name: str = "integration",
    cell_names: list[str] | None = None,
) -> IntegrationResult:
    """Evaluate unpaired cross-modal integration with tie-safe FOSCTTM, relative distance, and label transfer.

    Key metrics computed on L2-normalized embeddings:
      - `rel_pair_dist_median` / `rel_pair_dist_mean`:
            Euclidean chord distance ratio `||u_i - v_i||_2 / median_{j != i} ||u_i - v_j||_2`
            (linear in geometric distance: 1.0 = random, 0.25 = 4x closer than random, 0.0 = exact).
      - `cos_rel_pair_dist_median`:
            Cosine distance ratio `(1 - u_i . v_i) / median_{j != i} (1 - u_i . v_j)` (squared chord ratio).
      - `within_ct_rel_dist_median`:
            Chord distance ratio computed strictly against peers of the SAME cell type (`j != i`).
      - `foscttm`: Symmetric Fraction of Samples Closer Than the True Match with **mid-rank tie correction**
            `(count(d < d_ii) + 0.5 * count(d == d_ii, j != i)) / (N - 1)` so collapsed/identical
            predictions cannot artificially deflate FOSCTTM (0.5 = random, 0.0 = perfect).
      - `top5pct_recall`: Symmetric fraction of cells whose tie-corrected rank percentile <= 0.05.
      - `label_transfer_acc_*` / `label_transfer_macro_f1_*`: Bidirectional kNN label transfer.
      - `modality_mixing`: Fraction of k nearest neighbors from the opposite modality (ideal = 0.50).
    """
    u = _l2_normalize_rows(np.asarray(ref_emb, dtype=np.float64))
    v = _l2_normalize_rows(np.asarray(qry_emb, dtype=np.float64))
    n = u.shape[0]

    # Cosine distance in [0, 2] and linear Euclidean chord distance = sqrt(2 * d_cos) in [0, 2].
    cos_mat = np.clip(1.0 - (u @ v.T), 0.0, 2.0)
    chord_mat = np.sqrt(2.0 * cos_mat)

    true_cos = np.diag(cos_mat)
    true_chord = np.diag(chord_mat)

    # Off-diagonal medians (excluding j == i).
    med_cos = _off_diag_row_medians(cos_mat)
    med_chord = _off_diag_row_medians(chord_mat)

    rel_cos = true_cos / np.maximum(med_cos, 1e-9)
    rel_chord = true_chord / np.maximum(med_chord, 1e-9)

    # Symmetric mid-rank tie-corrected FOSCTTM (excluding self j == i).
    denom = max(1, n - 1)
    # Use small tolerance 1e-12 for floating-point tie detection.
    eps = 1e-12
    lt_r2q = np.sum(cos_mat < (true_cos[:, None] - eps), axis=1)
    eq_r2q = np.maximum(np.sum(np.abs(cos_mat - true_cos[:, None]) <= eps, axis=1) - 1, 0)
    closer_r2q = (lt_r2q + 0.5 * eq_r2q) / denom

    lt_q2r = np.sum(cos_mat.T < (true_cos[:, None] - eps), axis=1)
    eq_q2r = np.maximum(np.sum(np.abs(cos_mat.T - true_cos[:, None]) <= eps, axis=1) - 1, 0)
    closer_q2r = (lt_q2r + 0.5 * eq_q2r) / denom

    foscttm_per_cell = 0.5 * (closer_r2q + closer_q2r)
    top5_recall = 0.5 * (float(np.mean(closer_r2q <= 0.05)) + float(np.mean(closer_q2r <= 0.05)))
    median_rank_pct = float(np.median(foscttm_per_cell))

    # Modality mixing in the combined (2N x D) space (tiny deterministic tie-break jitter prevents
    # duplicate metacell vectors from monopolizing all k neighbors purely by floating-point ties).
    rng_mix = np.random.default_rng(0)
    joint = np.vstack([u, v]) + rng_mix.normal(0.0, 1e-7, size=(2 * n, u.shape[1]))
    mod_labels = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)])
    k_mix = min(30, 2 * n - 1)
    nn_joint = NearestNeighbors(n_neighbors=k_mix + 1, metric="cosine").fit(joint)
    _, nbrs = nn_joint.kneighbors(joint)
    cross_counts = np.empty(2 * n, dtype=np.float64)
    for i in range(2 * n):
        row_n = nbrs[i]
        not_self = row_n[row_n != i][:k_mix]
        cross_counts[i] = float(np.mean(mod_labels[not_self] != mod_labels[i]))
    cross_mod_frac = float(np.mean(cross_counts))

    metrics: dict[str, float] = {
        "rel_pair_dist_median": float(np.median(rel_chord)),
        "rel_pair_dist_mean": float(np.mean(rel_chord)),
        "cos_rel_pair_dist_median": float(np.median(rel_cos)),
        "true_pair_chord_dist_median": float(np.median(true_chord)),
        "random_pair_chord_dist_median": float(np.median(med_chord)),
        "foscttm": float(np.mean(foscttm_per_cell)),
        "median_rank_pct": median_rank_pct,
        "top5pct_recall": top5_recall,
        "modality_mixing": cross_mod_frac,
    }

    per_ct_df: pd.DataFrame | None = None
    if cell_types is not None:
        ct = np.asarray(cell_types).astype(str)
        k_eff = min(k_transfer, n - 1)
        clf_q2r = KNeighborsClassifier(n_neighbors=k_eff, metric="cosine").fit(v, ct)
        pred_on_ref = clf_q2r.predict(u)
        clf_r2q = KNeighborsClassifier(n_neighbors=k_eff, metric="cosine").fit(u, ct)
        pred_on_qry = clf_r2q.predict(v)

        metrics["label_transfer_acc_rna2atac"] = float(accuracy_score(ct, pred_on_ref))
        metrics["label_transfer_macro_f1_rna2atac"] = float(
            f1_score(ct, pred_on_ref, average="macro", zero_division=0)
        )
        metrics["label_transfer_acc_atac2rna"] = float(accuracy_score(ct, pred_on_qry))
        metrics["label_transfer_macro_f1_atac2rna"] = float(
            f1_score(ct, pred_on_qry, average="macro", zero_division=0)
        )

        within_rel = np.full(n, np.nan, dtype=np.float64)
        ct_rows = []
        for label in sorted(np.unique(ct)):
            idx = np.flatnonzero(ct == label)
            if idx.size >= 2:
                sub_d = chord_mat[np.ix_(idx, idx)]
                sub_med = _off_diag_row_medians(sub_d)
                within_rel[idx] = true_chord[idx] / np.maximum(sub_med, 1e-9)
            ct_rows.append(
                {
                    "cell_type": label,
                    "n_cells": int(idx.size),
                    "rel_pair_dist_median": float(np.median(rel_chord[idx])),
                    "within_ct_rel_dist_median": float(np.nanmedian(within_rel[idx])),
                    "foscttm": float(np.mean(foscttm_per_cell[idx])),
                    "label_transfer_acc_rna2atac": float(np.mean(pred_on_ref[idx] == label)),
                }
            )
        metrics["within_ct_rel_dist_median"] = float(np.nanmedian(within_rel))
        per_ct_df = pd.DataFrame(ct_rows).set_index("cell_type")

    return IntegrationResult(
        method_name=method_name,
        ref_emb=u,
        qry_emb=v,
        cell_names=cell_names if cell_names is not None else [str(i) for i in range(n)],
        metrics=metrics,
        per_cell_rel_dist=rel_chord,
        per_cell_type_metrics=per_ct_df,
    )


def _select_normalized_rna_hvgs(
    rna_sub: ad.AnnData,
    shared_idx: np.ndarray,
    *,
    n_top_genes: int = 2000,
) -> np.ndarray:
    """Select top HVGs on full-library-normalized log1p RNA (unbiased, no raw-count variance bias)."""
    if shared_idx.size <= n_top_genes:
        return shared_idx
    tmp = rna_sub.copy()
    tmp.X = tmp.X.astype(np.float32)
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    sub = tmp[:, shared_idx].copy()
    try:
        sc.pp.highly_variable_genes(sub, n_top_genes=n_top_genes, flavor="seurat", subset=False)
        hvg_mask = sub.var["highly_variable"].to_numpy()
        if int(hvg_mask.sum()) >= 5:
            return shared_idx[hvg_mask]
    except Exception:
        pass
    # Fallback: variance on library-normalized log1p expression.
    vals = _to_dense_float(sub.X)
    top = np.argsort(-vals.var(axis=0))[:n_top_genes]
    return shared_idx[top]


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

    Fixes applied from scientific audit:
      - Drops depth-correlated LSI-1 on raw ATAC SVD (`|r| >= 0.7`) so raw ATAC isn't handicapped.
      - Uses full-genome library-normalized HVG selection and gene-length-normalized Gene Activity.
      - Supports `denoise_gene_activity=True` to apply the exact same ATAC wKNN diffusion operator
        `M^t` stored on `measured_atac_ccre` to `GeneActivity` for a strictly symmetric denoised comparison.
      - Uses mid-rank tie-corrected FOSCTTM and linear Euclidean chord relative distances.
    """
    common_cells = (
        rna.obs_names.intersection(measured_atac_ccre.obs_names).intersection(pred_atac_ccre.obs_names)
    )
    common_ccres = measured_atac_ccre.var_names.intersection(pred_atac_ccre.var_names)
    if len(common_cells) == 0 or len(common_ccres) == 0:
        raise ValueError("No overlapping cells or cCREs across RNA, measured ATAC, and predicted ATAC.")

    rna_sub = rna[common_cells].copy()
    atac_meas = measured_atac_ccre[common_cells, common_ccres].copy()
    atac_pred = pred_atac_ccre[common_cells, common_ccres].copy()
    cell_types = (
        rna_sub.obs[cell_type_key].astype(str).to_numpy()
        if cell_type_key in rna_sub.obs.columns
        else None
    )
    cell_names = list(common_cells)

    # --- 1 & 2. AG2 RNA -> ATAC on the FIXED measured ATAC embedding ---
    is_denoised = "wknn_denoise" in atac_meas.uns and atac_meas.uns["wknn_denoise"].get("n_steps", 0) > 0
    if is_denoised:
        x_atac_ref = _preprocess_shared_matrix(atac_meas.X, library_norm=False)
    else:
        x_atac_ref = _tfidf_log_matrix(atac_meas.X)
    x_atac_qry = _preprocess_shared_matrix(atac_pred.X, library_norm=False)

    d_atac_req = max(1, min(n_components, x_atac_ref.shape[0] - 2, x_atac_ref.shape[1] - 1))
    # Compute 1 extra component for raw ATAC so we can drop depth-correlated LSI-1 cleanly.
    drop_pc1 = False
    d_svd = (
        min(d_atac_req + 1, x_atac_ref.shape[0] - 2, x_atac_ref.shape[1] - 1)
        if not is_denoised
        else d_atac_req
    )
    svd_atac = TruncatedSVD(n_components=max(1, d_svd), random_state=seed)
    ref_atac_raw = svd_atac.fit_transform(x_atac_ref)
    comps_atac = svd_atac.components_
    if not is_denoised and ref_atac_raw.shape[1] > 2:
        atac_depths = np.asarray(atac_meas.X.sum(axis=1)).ravel().astype(np.float64)
        if np.std(atac_depths) > 1e-8:
            r_depth = abs(float(np.corrcoef(ref_atac_raw[:, 0], np.log1p(atac_depths))[0, 1]))
            if r_depth >= 0.7:
                drop_pc1 = True

    if drop_pc1:
        ref_atac_emb = ref_atac_raw[:, 1 : d_atac_req + 1]
        comps_atac = comps_atac[1 : d_atac_req + 1]
    else:
        ref_atac_emb = ref_atac_raw[:, :d_atac_req]
        comps_atac = comps_atac[:d_atac_req]

    qry_atac_direct = x_atac_qry @ comps_atac.T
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

    # --- 3 & 4. Classic ATAC -> RNA Gene Activity baseline on measured RNA embedding ---
    atac_for_ga = (
        measured_atac_full[common_cells].copy()
        if measured_atac_full is not None
        else measured_atac_ccre[common_cells].copy()
    )
    ga = compute_gene_activity(atac_for_ga, rna_sub, length_normalize=True)

    # Full-genome library totals BEFORE subsetting to HVGs (fixes subset-normalization bias).
    rna_totals = np.asarray(rna_sub.X.sum(axis=1)).ravel().astype(np.float64)
    ga_totals = np.asarray(ga.X.sum(axis=1)).ravel().astype(np.float64)

    rna_nnz = np.asarray((rna_sub.X > 0).sum(axis=0)).ravel()
    ga_nnz = np.asarray((ga.X > 0).sum(axis=0)).ravel()
    min_cells_gene = max(5, int(0.01 * len(common_cells)))
    shared_gene_mask = (rna_nnz >= min_cells_gene) & (ga_nnz >= min_cells_gene)
    shared_idx = np.flatnonzero(shared_gene_mask)
    if shared_idx.size < 2:
        shared_idx = np.flatnonzero((rna_nnz > 0) & (ga_nnz > 0))
    if shared_idx.size < 2:
        raise ValueError("Fewer than 2 shared non-zero genes between RNA and GeneActivity.")

    shared_idx = _select_normalized_rna_hvgs(rna_sub, shared_idx, n_top_genes=2000)

    x_rna_ref = _preprocess_shared_matrix(
        rna_sub.X[:, shared_idx], library_norm=True, total_counts=rna_totals
    )

    if denoise_gene_activity and is_denoised and "wknn_transition" in atac_meas.obsp:
        # Apply the exact same ATAC wKNN diffusion operator M^t to library-normalized GeneActivity.
        trans = atac_meas.obsp["wknn_transition"].tocsr().astype(np.float64)
        n_steps = int(atac_meas.uns["wknn_denoise"].get("n_steps", 0))
        ga_sub_x = _to_dense_float(ga.X[:, shared_idx])
        scale = np.where(ga_totals > 0, 1e4 / ga_totals, 0.0)
        ga_norm = ga_sub_x * scale[:, None]
        ga_diff = diffuse_matrix(trans, ga_norm, n_steps=n_steps)
        x_ga_qry = _preprocess_shared_matrix(ga_diff, library_norm=False)
    else:
        x_ga_qry = _preprocess_shared_matrix(
            ga.X[:, shared_idx], library_norm=True, total_counts=ga_totals
        )

    d_rna = max(1, min(n_components, x_rna_ref.shape[0] - 2, x_rna_ref.shape[1] - 1))
    svd_rna = TruncatedSVD(n_components=d_rna, random_state=seed)
    ref_rna_emb = svd_rna.fit_transform(x_rna_ref)
    qry_ga_direct = x_ga_qry @ svd_rna.components_.T

    qry_ga_mnn = _mnn_anchor_align_to_ref(
        ref_rna_emb, qry_ga_direct, k_mnn=k_mnn, k_anchor=k_anchor
    )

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

    # --- 5. Hybrid Bidirectional Fusion (AG2 cCRE space + Gene Activity gene space) ---
    w_a = float(np.sqrt(np.clip(hybrid_ag2_weight, 0.0, 1.0)))
    w_g = float(np.sqrt(1.0 - np.clip(hybrid_ag2_weight, 0.0, 1.0)))
    atac_side_hybrid = np.hstack([w_a * res_ag2_mnn.ref_emb, w_g * res_ga_mnn.ref_emb])
    rna_side_hybrid = np.hstack([w_a * res_ag2_mnn.qry_emb, w_g * res_ga_mnn.qry_emb])

    res_hybrid = evaluate_cross_modal_embedding(
        atac_side_hybrid,
        rna_side_hybrid,
        cell_types=cell_types,
        method_name="Hybrid_AG2_plus_GeneActivity",
        cell_names=cell_names,
    )

    results = {
        res.method_name: res
        for res in (res_ag2_direct, res_ag2_mnn, res_ga_direct, res_ga_mnn, res_hybrid)
    }
    summary = pd.DataFrame(
        [{"method": name, **res.metrics} for name, res in results.items()]
    ).set_index("method")
    return summary, results
