"""Unpaired cross-modal RNA-ATAC integration benchmark and relative-distance diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from rna2atac.intervals import GRCH38_CHROM_LENGTHS


@dataclass
class IntegrationResult:
    """Joint / reference-projected embeddings and pairing + label-transfer metrics."""

    method_name: str
    ref_emb: np.ndarray  # shape (N, D), measured target modality embedding (fixed for ATAC space)
    qry_emb: np.ndarray  # shape (N, D), projected/aligned query modality embedding
    cell_names: list[str]
    metrics: dict[str, float]
    per_cell_rel_dist: np.ndarray  # shape (N,)
    per_cell_type_metrics: pd.DataFrame | None = None


def _to_dense_float(x) -> np.ndarray:
    return x.toarray().astype(np.float64) if sp.issparse(x) else np.asarray(x, dtype=np.float64)


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-9)


def _preprocess_shared_matrix(
    x: np.ndarray | sp.spmatrix,
    *,
    library_norm: bool = True,
    target_sum: float = 1e4,
) -> np.ndarray:
    """Unsupervised per-modality normalization: optional library norm -> log1p -> per-feature z-score."""
    arr = np.maximum(_to_dense_float(x), 0.0)
    if library_norm:
        row_sums = arr.sum(axis=1, keepdims=True)
        row_sums = np.where(row_sums > 0, row_sums, 1.0)
        arr = (arr / row_sums) * target_sum
    arr = np.log1p(arr)
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (arr - mean) / std


def _tfidf_log_matrix(x: np.ndarray | sp.spmatrix) -> np.ndarray:
    """Standard Signac-style log(TF * IDF) normalization for sparse scATAC matrices."""
    arr = np.maximum(_to_dense_float(x), 0.0)
    tf = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1.0)
    n_cells = arr.shape[0]
    df = np.sum(arr > 0, axis=0, keepdims=True)
    idf = np.log1p(n_cells / np.maximum(df, 1.0))
    mat = np.log1p(tf * idf * 1e4)
    mean = mat.mean(axis=0, keepdims=True)
    std = mat.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (mat - mean) / std


def _mnn_anchor_align_to_ref(
    ref_emb: np.ndarray,
    qry_emb: np.ndarray,
    *,
    k_mnn: int = 20,
    k_anchor: int = 30,
    sigma_scale: float = 1.0,
) -> np.ndarray:
    """Unsupervised Seurat/Signac-style MNN anchor alignment keeping `ref_emb` fixed.

    Finds Mutual Nearest Neighbors (MNNs) between L2-normalized `ref_emb` and `qry_emb`
    (completely unpaired!), computes correction vectors `ref_emb[i] - qry_emb[j]` at
    anchor pairs, and smoothly transfers corrections to all query cells via a Gaussian
    kernel over each query cell's nearest query-side anchors.
    """
    ref_norm = _l2_normalize_rows(ref_emb)
    qry_norm = _l2_normalize_rows(qry_emb)

    k_eff = min(k_mnn, ref_norm.shape[0] - 1, qry_norm.shape[0] - 1)
    nn_ref = NearestNeighbors(n_neighbors=k_eff, metric="cosine").fit(ref_norm)
    nn_qry = NearestNeighbors(n_neighbors=k_eff, metric="cosine").fit(qry_norm)

    _, q_to_r = nn_ref.kneighbors(qry_norm)  # for each qry cell, k nearest ref cells
    _, r_to_q = nn_qry.kneighbors(ref_norm)  # for each ref cell, k nearest qry cells

    r_to_q_sets = [set(row.tolist()) for row in r_to_q]
    anchor_r: list[int] = []
    anchor_q: list[int] = []
    for q_idx in range(qry_norm.shape[0]):
        for r_idx in q_to_r[q_idx]:
            if q_idx in r_to_q_sets[int(r_idx)]:
                anchor_r.append(int(r_idx))
                anchor_q.append(q_idx)

    if len(anchor_r) < 5:
        # Fallback: soft barycentric projection onto nearest reference neighbors.
        dists, nbrs = nn_ref.kneighbors(qry_norm, n_neighbors=min(15, ref_norm.shape[0]))
        sigma = np.maximum(np.median(dists, axis=1, keepdims=True), 1e-4)
        w = np.exp(-0.5 * (dists / sigma) ** 2)
        w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
        aligned = np.einsum("ij,ijd->id", w, ref_emb[nbrs])
        return _l2_normalize_rows(aligned)

    a_r = np.asarray(anchor_r, dtype=np.int64)
    a_q = np.asarray(anchor_q, dtype=np.int64)
    # Correction vectors directly in the fixed reference embedding space.
    deltas = ref_norm[a_r] - qry_norm[a_q]  # (n_anchors, D)
    anchor_q_coords = qry_norm[a_q]

    k_anc_eff = min(k_anchor, len(a_q))
    nn_anc = NearestNeighbors(n_neighbors=k_anc_eff, metric="cosine").fit(anchor_q_coords)
    anc_dists, anc_idx = nn_anc.kneighbors(qry_norm)

    sigma = np.maximum(anc_dists[:, -1:], 1e-4) * sigma_scale
    w = np.exp(-0.5 * (anc_dists / sigma) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)

    correction = np.einsum("ij,ijd->id", w, deltas[anc_idx])
    return _l2_normalize_rows(qry_norm + correction)


def compute_gene_activity(
    atac: ad.AnnData,
    rna: ad.AnnData,
    *,
    upstream_bp: int = 2_000,
) -> ad.AnnData:
    """Compute Signac/ArchR-style ATAC-inferred gene activity (gene body + 2 kb upstream).

    Uses gene coordinates from `rna.var["interval"]` (`chr:start-end`) and measured ATAC
    peak coordinates from `atac.var[["chrom", "start", "end"]]`.
    """
    if "interval" not in rna.var.columns:
        raise ValueError("`rna.var` must contain an `interval` column ('chr:start-end').")

    gene_rows: list[tuple[int, str, int, int]] = []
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
        # Extend +/- upstream_bp on both ends since strand isn't stored in 10x H5 interval.
        gene_rows.append((g_idx, chrom, max(0, s - upstream_bp), e + upstream_bp))

    genes_df = pd.DataFrame(gene_rows, columns=["gene_idx", "chrom", "start", "end"])
    peaks_df = atac.var.reset_index(drop=True)

    rows_p: list[np.ndarray] = []
    cols_g: list[np.ndarray] = []
    gene_groups = {str(ch): grp for ch, grp in genes_df.groupby("chrom", sort=False)}

    for chrom, p_grp in peaks_df.groupby("chrom", sort=False):
        g_grp = gene_groups.get(str(chrom))
        if g_grp is None or len(g_grp) == 0:
            continue
        g_order = np.argsort(g_grp["start"].to_numpy(dtype=np.int64))
        g_idx_sorted = g_grp["gene_idx"].to_numpy(dtype=np.int64)[g_order]
        g_starts = g_grp["start"].to_numpy(dtype=np.int64)[g_order]
        g_ends = g_grp["end"].to_numpy(dtype=np.int64)[g_order]
        max_gene_len = int(np.max(g_ends - g_starts))

        p_indices = p_grp.index.to_numpy(dtype=np.int64)
        p_starts = p_grp["start"].to_numpy(dtype=np.int64)
        p_ends = p_grp["end"].to_numpy(dtype=np.int64)

        left = np.searchsorted(g_starts, p_starts - max_gene_len, side="left")
        right = np.searchsorted(g_starts, p_ends, side="left")

        lp: list[int] = []
        lg: list[int] = []
        for k in range(len(p_indices)):
            lo, hi = int(left[k]), int(right[k])
            if lo >= hi:
                continue
            ps, pe = int(p_starts[k]), int(p_ends[k])
            hits = np.flatnonzero((g_ends[lo:hi] > ps) & (g_starts[lo:hi] < pe))
            p_i = int(p_indices[k])
            for h in hits:
                lp.append(p_i)
                lg.append(int(g_idx_sorted[lo + int(h)]))

        if lp:
            rows_p.append(np.asarray(lp, dtype=np.int64))
            cols_g.append(np.asarray(lg, dtype=np.int64))

    mapping = sp.csr_matrix(
        (np.ones(sum(len(r) for r in rows_p), dtype=np.float32), (np.concatenate(rows_p), np.concatenate(cols_g))),
        shape=(atac.n_vars, rna.n_vars),
        dtype=np.float32,
    )
    atac_x = atac.X.tocsr().astype(np.float32) if sp.issparse(atac.X) else sp.csr_matrix(atac.X, dtype=np.float32)
    ga_x = (atac_x @ mapping).tocsr()
    ga_x.eliminate_zeros()
    return ad.AnnData(X=ga_x, obs=atac.obs.copy(), var=rna.var.copy())


def evaluate_cross_modal_embedding(
    ref_emb: np.ndarray,
    qry_emb: np.ndarray,
    *,
    cell_types: np.ndarray | None = None,
    k_transfer: int = 15,
    method_name: str = "integration",
    cell_names: list[str] | None = None,
) -> IntegrationResult:
    """Evaluate unpaired cross-modal integration on pairing distance, FOSCTTM, and label transfer.

    Key metrics computed on L2-normalized embedding (cosine distance in [0, 2]):
      - `rel_pair_dist_median` / `rel_pair_dist_mean`:
            d(ref_i, qry_i) / median_j d(ref_i, qry_j)
        Measures how close a cell's predicted profile is to its own measured profile
        relative to typical cell-to-cell distance on the embedding (1.0 = random, 0.0 = exact).
      - `within_ct_rel_dist_median`:
            Same ratio computed ONLY against cells of the SAME cell type (tests fine-grained
            sub-state alignment beyond coarse cell-type separation!).
      - `foscttm`: Fraction of Samples Closer Than the True Match (0.5 = random, 0.0 = perfect).
      - `top5pct_recall`: Fraction of cells whose true match is within the closest 5% of cells.
      - `label_transfer_acc` / `label_transfer_macro_f1`: kNN label transfer (ref -> qry & qry -> ref).
      - `modality_mixing`: Fraction of k nearest neighbors in the joint space coming from the
        opposite modality (ideal = 0.50; 0.0 = completely separated modality clouds).
    """
    u = _l2_normalize_rows(np.asarray(ref_emb, dtype=np.float64))
    v = _l2_normalize_rows(np.asarray(qry_emb, dtype=np.float64))
    n = u.shape[0]

    # Pairwise cosine distance matrix D[i, j] = 1 - u_i . v_j in [0, 2].
    dist_mat = np.clip(1.0 - (u @ v.T), 0.0, 2.0)
    true_dists = np.diag(dist_mat)  # (N,)

    # Relative distance of cell i's true match vs median distance to all cells on the embedding.
    med_dists = np.median(dist_mat, axis=1)
    rel_dists = true_dists / np.maximum(med_dists, 1e-9)

    # FOSCTTM (symmetric across both directions).
    closer_r2q = np.sum(dist_mat < true_dists[:, None], axis=1) / max(1, n - 1)
    closer_q2r = np.sum(dist_mat.T < true_dists[:, None], axis=1) / max(1, n - 1)
    foscttm_per_cell = 0.5 * (closer_r2q + closer_q2r)
    top5_recall = float(np.mean(closer_r2q <= 0.05))
    median_rank_pct = float(np.median(foscttm_per_cell))

    # Modality mixing in the combined (2N x D) embedding.
    joint = np.vstack([u, v])
    mod_labels = np.concatenate([np.zeros(n, dtype=np.int8), np.ones(n, dtype=np.int8)])
    k_mix = min(30, 2 * n - 1)
    nn_joint = NearestNeighbors(n_neighbors=k_mix + 1, metric="cosine").fit(joint)
    _, nbrs = nn_joint.kneighbors(joint)
    nbr_mods = mod_labels[nbrs[:, 1:]]  # exclude self
    cross_mod_frac = float(np.mean(nbr_mods != mod_labels[:, None]))

    metrics: dict[str, float] = {
        "rel_pair_dist_median": float(np.median(rel_dists)),
        "rel_pair_dist_mean": float(np.mean(rel_dists)),
        "true_pair_cos_dist_median": float(np.median(true_dists)),
        "random_pair_cos_dist_median": float(np.median(med_dists)),
        "foscttm": float(np.mean(foscttm_per_cell)),
        "median_rank_pct": median_rank_pct,
        "top5pct_recall": top5_recall,
        "modality_mixing": cross_mod_frac,
    }

    per_ct_df: pd.DataFrame | None = None
    if cell_types is not None:
        ct = np.asarray(cell_types).astype(str)
        # Bidirectional kNN label transfer (qry -> ref AND ref -> qry).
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

        # Within-cell-type relative distance + per-cell-type breakdown.
        within_rel = np.full(n, np.nan, dtype=np.float64)
        ct_rows = []
        for label in sorted(np.unique(ct)):
            idx = np.flatnonzero(ct == label)
            if idx.size >= 2:
                sub_d = dist_mat[np.ix_(idx, idx)]
                sub_med = np.median(sub_d, axis=1)
                within_rel[idx] = true_dists[idx] / np.maximum(sub_med, 1e-9)
            ct_rows.append(
                {
                    "cell_type": label,
                    "n_cells": int(idx.size),
                    "rel_pair_dist_median": float(np.median(rel_dists[idx])),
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
        per_cell_rel_dist=rel_dists,
        per_cell_type_metrics=per_ct_df,
    )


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
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, IntegrationResult]]:
    """Run a head-to-head unpaired cross-modal integration benchmark on paired multiome cells.

    Pairings are completely hidden during embedding & alignment, and revealed only to
    compute pairing distance (relative distance on the ATAC embedding, FOSCTTM) and
    label transfer accuracy.

    Evaluates 5 setups:
      1. `AG2_direct_on_ATAC_emb`: AG2-predicted cCRE ATAC directly projected onto the
         measured ATAC cCRE embedding (tests raw zero-shot alignment with no anchor correction).
      2. `AG2_MNN_on_ATAC_emb`: Same measured ATAC embedding + unsupervised MNN anchor
         alignment of AG2-predicted ATAC (removes sparsity/modality domain shift).
      3. `GeneActivity_direct_on_RNA_emb`: Classic ATAC->RNA gene activity directly projected
         onto the measured RNA PCA embedding.
      4. `GeneActivity_MNN_on_RNA_emb`: Classic ATAC->RNA gene activity + unsupervised MNN
         anchor alignment onto the measured RNA embedding.
      5. `Hybrid_AG2_plus_GeneActivity`: Bidirectional fusion combining aligned AG2 (cCRE space)
         and aligned Gene Activity (gene space) — directly testing complementarity.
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

    # --- 1 & 2. AG2 RNA -> ATAC on the FIXED measured ATAC embedding (ENCODE cCRE space) ---
    is_denoised = "wknn_denoise" in atac_meas.uns and atac_meas.uns["wknn_denoise"].get("n_steps", 0) > 0
    if is_denoised:
        x_atac_ref = _preprocess_shared_matrix(atac_meas.X, library_norm=False)
    else:
        x_atac_ref = _tfidf_log_matrix(atac_meas.X)
    x_atac_qry = _preprocess_shared_matrix(atac_pred.X, library_norm=False)

    d_atac = min(n_components, x_atac_ref.shape[0] - 2, x_atac_ref.shape[1] - 1)
    svd_atac = TruncatedSVD(n_components=d_atac, random_state=seed)
    ref_atac_emb = svd_atac.fit_transform(x_atac_ref)
    qry_atac_direct = x_atac_qry @ svd_atac.components_.T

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
    ga = compute_gene_activity(atac_for_ga, rna_sub)

    # Select top variable genes present with nonzero signal in both RNA and Gene Activity.
    rna_nnz = np.asarray((rna_sub.X > 0).sum(axis=0)).ravel()
    ga_nnz = np.asarray((ga.X > 0).sum(axis=0)).ravel()
    shared_gene_mask = (rna_nnz >= max(10, int(0.01 * len(common_cells)))) & (
        ga_nnz >= max(10, int(0.01 * len(common_cells)))
    )
    shared_idx = np.flatnonzero(shared_gene_mask)
    if shared_idx.size > 2000:
        # Rank by log-RNA variance (unsupervised).
        rna_tmp = np.log1p(_to_dense_float(rna_sub.X[:, shared_idx]))
        top_var = np.argsort(-rna_tmp.var(axis=0))[:2000]
        shared_idx = shared_idx[top_var]

    x_rna_ref = _preprocess_shared_matrix(rna_sub.X[:, shared_idx], library_norm=True)
    x_ga_qry = _preprocess_shared_matrix(ga.X[:, shared_idx], library_norm=True)

    d_rna = min(n_components, x_rna_ref.shape[0] - 2, x_rna_ref.shape[1] - 1)
    svd_rna = TruncatedSVD(n_components=d_rna, random_state=seed)
    ref_rna_emb = svd_rna.fit_transform(x_rna_ref)
    qry_ga_direct = x_ga_qry @ svd_rna.components_.T

    qry_ga_mnn = _mnn_anchor_align_to_ref(
        ref_rna_emb, qry_ga_direct, k_mnn=k_mnn, k_anchor=k_anchor
    )

    # Note: keep role convention consistent: ref = measured ATAC side, qry = measured RNA side!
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
