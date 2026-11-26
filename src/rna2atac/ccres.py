"""ENCODE GRCh38 cCRE (Registry V4/V3) loader, ATAC-to-cCRE mapper, and window selectors."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Literal, Sequence

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from alphagenome.models.v2 import dna_client

from rna2atac.intervals import GRCH38_CHROM_LENGTHS, pack_peaks_into_intervals

CCREVersion = Literal["v4", "v3"]

ENCODE_CCRE_URLS: dict[CCREVersion, str] = {
    "v4": "https://downloads.wenglab.org/Registry-V4/GRCh38-cCREs.bed",
    "v3": "https://downloads.wenglab.org/V3/GRCh38-cCREs.bed",
}

DEFAULT_ENHANCER_PROMOTER_CLASSES: tuple[str, ...] = (
    "PLS",
    "pELS",
    "dELS",
)


def _classify_ccre_peak_type(ccre_class: str) -> str:
    tag = str(ccre_class).split(",")[0].strip()
    if tag == "PLS":
        return "promoter"
    if tag == "pELS":
        return "proximal_enhancer"
    if tag == "dELS":
        return "distal_enhancer"
    return tag.lower() if tag else "other"


def download_encode_ccres(
    version: CCREVersion = "v4",
    data_dir: str | Path = "data/encode_ccres",
    *,
    force: bool = False,
) -> Path:
    """Download and cache the official ENCODE SCREEN GRCh38 cCREs BED file."""
    if version not in ENCODE_CCRE_URLS:
        raise ValueError(f"Unknown version={version!r}. Choose from {list(ENCODE_CCRE_URLS)}.")
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    url = ENCODE_CCRE_URLS[version]
    dest = out_dir / f"GRCh38-cCREs.{version}.bed"
    if dest.exists() and not force:
        return dest

    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; rna2atac/0.1)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fout:
            while True:
                chunk = resp.read(2 * 1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def load_encode_ccres(
    version: CCREVersion = "v4",
    data_dir: str | Path = "data/encode_ccres",
    *,
    ccre_classes: Sequence[str] | None = DEFAULT_ENHANCER_PROMOTER_CLASSES,
    use_parquet_cache: bool = True,
) -> pd.DataFrame:
    """Load ENCODE GRCh38 cCREs into a standardized DataFrame with fast parquet caching."""
    out_dir = Path(data_dir)
    parquet_path = out_dir / f"GRCh38-cCREs.{version}.parquet"

    if use_parquet_cache and parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    else:
        bed_path = download_encode_ccres(version=version, data_dir=out_dir)
        df = pd.read_csv(
            bed_path,
            sep="\t",
            header=None,
            names=["chrom", "start", "end", "rdhs_id", "peak_id", "ccre_class"],
            dtype={
                "chrom": "string",
                "start": "int32",
                "end": "int32",
                "rdhs_id": "string",
                "peak_id": "string",
                "ccre_class": "string",
            },
        )
        df = df[df["chrom"].isin(GRCH38_CHROM_LENGTHS)].copy()
        df["ccre_primary"] = df["ccre_class"].str.split(",").str[0].str.strip()
        df["peak_type"] = df["ccre_primary"].map(_classify_ccre_peak_type)
        df = df.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
        if use_parquet_cache:
            tmp_pq = parquet_path.with_name(f"{parquet_path.name}.{os.getpid()}.tmp")
            df.to_parquet(tmp_pq, index=False)
            tmp_pq.replace(parquet_path)

    if ccre_classes is not None:
        allowed = set(ccre_classes)
        df = df[df["ccre_primary"].isin(allowed)].copy().reset_index(drop=True)

    return df


def map_atac_to_ccres(
    atac: ad.AnnData,
    ccres_df: pd.DataFrame,
    *,
    min_overlap_bp: int = 50,
    drop_empty_ccres: bool = True,
) -> ad.AnnData:
    """Project a peak-level scATAC AnnData onto the universal ENCODE cCRE vocabulary.

    Requires at least `min_overlap_bp` (default 50 bp) of overlap so wide peaks barely
    grazing a flanking cCRE do not leak spurious counts. Weights each peak-cCRE overlap
    by `overlap / max(peak_len, sum(overlaps))` so a grazed cCRE only receives the fraction
    of the peak overlapping it, while total assigned weight never exceeds 1.0 per peak.
    """
    for col in ("chrom", "start", "end"):
        if col not in atac.var.columns:
            raise ValueError(f"`atac.var` must contain column {col!r} to map onto ENCODE cCREs.")

    peaks_var = atac.var.reset_index(drop=True)
    ccres = ccres_df.reset_index(drop=True)

    rows_peak: list[np.ndarray] = []
    cols_ccre: list[np.ndarray] = []
    vals_weight: list[np.ndarray] = []

    ccre_groups = {str(ch): grp for ch, grp in ccres.groupby("chrom", sort=False)}

    for chrom, p_grp in peaks_var.groupby("chrom", sort=False):
        c_grp = ccre_groups.get(str(chrom))
        if c_grp is None or len(c_grp) == 0:
            continue

        c_order = np.argsort(c_grp["start"].to_numpy(dtype=np.int64))
        c_idx_sorted = c_grp.index.to_numpy(dtype=np.int64)[c_order]
        c_starts = c_grp["start"].to_numpy(dtype=np.int64)[c_order]
        c_ends = c_grp["end"].to_numpy(dtype=np.int64)[c_order]
        max_ccre_len = int(np.max(c_ends - c_starts))

        p_indices = p_grp.index.to_numpy(dtype=np.int64)
        p_starts = p_grp["start"].to_numpy(dtype=np.int64)
        p_ends = p_grp["end"].to_numpy(dtype=np.int64)

        left = np.searchsorted(c_starts, p_starts - max_ccre_len, side="left")
        right = np.searchsorted(c_starts, p_ends, side="left")

        local_p: list[int] = []
        local_c: list[int] = []
        local_w: list[float] = []

        for k in range(len(p_indices)):
            lo, hi = int(left[k]), int(right[k])
            if lo >= hi:
                continue
            ps, pe = int(p_starts[k]), int(p_ends[k])
            ov = np.minimum(pe, c_ends[lo:hi]) - np.maximum(ps, c_starts[lo:hi])
            hits = np.flatnonzero(ov >= min_overlap_bp)
            if hits.size == 0:
                continue
            ov_hits = ov[hits].astype(np.float64)
            # Fraction of overlapping cCREs or peak: prevents 1-bp grazing from taking 100% weight
            # while conserving total weight <= 1.0 when multiple cCREs sit inside one peak.
            ccre_lens = np.maximum((c_ends[lo:hi][hits] - c_starts[lo:hi][hits]).astype(np.float64), 1.0)
            frac_of_ccre = np.minimum(1.0, ov_hits / ccre_lens)
            total_w = float(frac_of_ccre.sum())
            weights = frac_of_ccre / total_w if total_w > 1.0 else frac_of_ccre

            p_i = int(p_indices[k])
            for h_idx, w in zip(hits, weights):
                local_p.append(p_i)
                local_c.append(int(c_idx_sorted[lo + int(h_idx)]))
                local_w.append(float(w))

        if local_p:
            rows_peak.append(np.asarray(local_p, dtype=np.int64))
            cols_ccre.append(np.asarray(local_c, dtype=np.int64))
            vals_weight.append(np.asarray(local_w, dtype=np.float32))

    if not rows_peak:
        raise ValueError("No overlaps found between `atac` peaks and `ccres_df`.")

    mapping = sp.csr_matrix(
        (np.concatenate(vals_weight), (np.concatenate(rows_peak), np.concatenate(cols_ccre))),
        shape=(atac.n_vars, len(ccres)),
        dtype=np.float32,
    )

    atac_x = atac.X.tocsr().astype(np.float32) if sp.issparse(atac.X) else sp.csr_matrix(atac.X, dtype=np.float32)
    ccre_x = (atac_x @ mapping).tocsr()
    ccre_x.eliminate_zeros()

    if drop_empty_ccres:
        nnz_cols = np.asarray((ccre_x > 0).sum(axis=0)).ravel()
        keep = np.flatnonzero(nnz_cols > 0)
        ccre_x = ccre_x[:, keep].tocsr()
        ccres_out = ccres.iloc[keep].copy().reset_index(drop=True)
    else:
        ccres_out = ccres.copy()

    var = ccres_out.set_index("peak_id", drop=False)
    var.index.name = "ccre_id"
    return ad.AnnData(X=ccre_x, obs=atac.obs.copy(), var=var)


def _enforce_max_windows(
    chosen: pd.DataFrame,
    *,
    score_col: str,
    max_windows: int,
    window_length: int,
    edge_margin: int,
) -> pd.DataFrame:
    """Pack `chosen` peaks and trim lowest-scoring windows if packing exceeds `max_windows`."""
    ordered = chosen.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    windows = pack_peaks_into_intervals(ordered, window_length=window_length, edge_margin=edge_margin)
    if len(windows) <= max_windows:
        return ordered
    win_scores = [
        (float(ordered.iloc[list(w.peak_indices)][score_col].sum()), w) for w in windows
    ]
    win_scores.sort(key=lambda pair: -pair[0])
    kept_idx: list[int] = []
    for _, w in win_scores[:max_windows]:
        kept_idx.extend(w.peak_indices)
    kept_idx = sorted(set(kept_idx))
    return ordered.iloc[kept_idx].sort_values(["chrom", "start", "end"]).reset_index(drop=True)


def select_genome_wide_ccres(
    atac_ccre: ad.AnnData,
    *,
    max_windows: int = 12,
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
    min_cell_frac: float = 0.02,
    max_ccres_per_window: int | None = 150,
    min_ccres_per_window: int = 20,
    prefer_enhancers_and_promoters: bool = True,
) -> pd.DataFrame:
    """Select an unbiased, genome-wide set of active ENCODE cCREs packed into `<= max_windows`."""
    n_cells = max(1, atac_ccre.n_obs)
    open_frac = np.asarray((atac_ccre.X > 0).sum(axis=0)).ravel() / n_cells
    active_mask = open_frac >= min_cell_frac

    var = atac_ccre.var.copy().reset_index(drop=True)
    if prefer_enhancers_and_promoters and "ccre_primary" in var.columns:
        active_mask &= var["ccre_primary"].isin(DEFAULT_ENHANCER_PROMOTER_CLASSES).to_numpy()

    active = var.loc[active_mask].copy().reset_index(drop=True)
    if len(active) == 0:
        raise ValueError(f"No active ENCODE cCREs pass min_cell_frac={min_cell_frac}.")

    p = open_frac[active_mask]
    active["open_frac"] = p
    active["bern_var"] = p * (1.0 - p)

    eff_margin = min(max(0, int(edge_margin)), window_length // 8)
    bin_span = window_length - 2 * eff_margin
    bin_idx = active["start"].to_numpy(dtype=np.int64) // bin_span
    # Exclude elements crossing past the usable span of their bin so each bin packs into <=1 window.
    fits_bin = active["end"].to_numpy(dtype=np.int64) <= (bin_idx + 1) * bin_span
    active = active.loc[fits_bin].copy().reset_index(drop=True)
    bin_idx = bin_idx[fits_bin]
    active["_bin_id"] = active["chrom"].astype(str) + ":" + bin_idx.astype(str)

    bin_stats = (
        active.groupby("_bin_id", sort=False)
        .agg(n_ccres=("peak_id", "count"), total_var=("bern_var", "sum"))
        .reset_index()
    )
    filtered = bin_stats[bin_stats["n_ccres"] >= min_ccres_per_window]
    if len(filtered) >= max_windows:
        bin_stats = filtered

    top_bins = bin_stats.nlargest(max_windows, "total_var")["_bin_id"].tolist()
    chosen = active[active["_bin_id"].isin(top_bins)].copy()

    if max_ccres_per_window is not None:
        chosen = (
            chosen.sort_values("bern_var", ascending=False)
            .groupby("_bin_id", group_keys=False)
            .head(max_ccres_per_window)
        )

    chosen = chosen.drop(columns=["_bin_id"])
    return _enforce_max_windows(
        chosen,
        score_col="bern_var",
        max_windows=max_windows,
        window_length=window_length,
        edge_margin=edge_margin,
    )


def select_da_ccre_windows(
    atac_ccre: ad.AnnData,
    *,
    lsi_source_atac: ad.AnnData | None = None,
    ccre_classes: Sequence[str] = ("dELS",),
    max_windows: int = 8,
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
    min_cell_frac: float = 0.005,
    min_cluster_open_frac: float = 0.05,
    max_ccres_per_window: int | None = 150,
    min_ccres_per_window: int = 15,
    atac_cluster_resolution: float = 0.6,
    seed: int = 42,
) -> pd.DataFrame:
    """Select genome-wide 1-Mb windows enriched for ATAC-differentially-accessible cCREs.

    Clusters measured ATAC alone (zero RNA leakage), filters cCREs using per-cluster open
    fraction (`min_cluster_open_frac` so rare-cell-type enhancers survive), scores each cCRE
    by binary between-cluster variance ratio (`da_eta_sq` = Var_between / Var_total), and
    packs the top `<= max_windows` 1-Mb bins strictly within the window budget.
    """
    import scanpy as sc

    from rna2atac.denoise import compute_atac_lsi_embedding

    src = lsi_source_atac if lsi_source_atac is not None else atac_ccre
    if src.n_obs != atac_ccre.n_obs or not np.array_equal(
        src.obs_names.to_numpy(), atac_ccre.obs_names.to_numpy()
    ):
        src = src[atac_ccre.obs_names].copy()

    lsi = compute_atac_lsi_embedding(src, n_components=25, drop_first_component=True, seed=seed)
    tmp_obs = ad.AnnData(X=np.zeros((src.n_obs, 1), dtype=np.float32), obs=src.obs.copy())
    tmp_obs.obsm["X_lsi"] = lsi
    sc.pp.neighbors(tmp_obs, n_neighbors=15, use_rep="X_lsi", random_state=seed)
    sc.tl.leiden(
        tmp_obs,
        resolution=atac_cluster_resolution,
        key_added="_atac_cl",
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=seed,
    )
    cl = tmp_obs.obs["_atac_cl"].astype(str).to_numpy()
    uniq_cl = np.unique(cl)

    n_cells = max(1, atac_ccre.n_obs)
    open_frac = np.asarray((atac_ccre.X > 0).sum(axis=0)).ravel() / n_cells
    active_mask = open_frac >= min_cell_frac

    var = atac_ccre.var.copy().reset_index(drop=True)
    if ccre_classes and "ccre_primary" in var.columns:
        active_mask &= var["ccre_primary"].isin(set(ccre_classes)).to_numpy()

    keep_idx = np.flatnonzero(active_mask)
    if keep_idx.size == 0:
        raise ValueError(
            f"No active cCREs match classes={ccre_classes!r} and min_cell_frac={min_cell_frac}."
        )

    x_sub = atac_ccre.X[:, keep_idx]
    x_csr = x_sub.tocsr().astype(np.float32) if sp.issparse(x_sub) else sp.csr_matrix(x_sub, dtype=np.float32)
    x_bin = (x_csr > 0).astype(np.float32)
    grand_mean = np.asarray(x_bin.mean(axis=0)).ravel().astype(np.float64)
    tot_var = np.maximum(grand_mean * (1.0 - grand_mean), 1e-6)

    between_var = np.zeros_like(grand_mean)
    max_cl_open = np.zeros_like(grand_mean)
    for u in uniq_cl:
        m = np.flatnonzero(cl == u)
        cl_mean = np.asarray(x_bin[m].mean(axis=0)).ravel().astype(np.float64)
        between_var += (len(m) / n_cells) * (cl_mean - grand_mean) ** 2
        max_cl_open = np.maximum(max_cl_open, cl_mean)

    da_eta_sq = between_var / tot_var

    # Retain cCREs open in >= min_cluster_open_frac of at least one ATAC cluster.
    cl_pass = max_cl_open >= min_cluster_open_frac
    if np.any(cl_pass):
        keep_idx = keep_idx[cl_pass]
        da_eta_sq = da_eta_sq[cl_pass]
        max_cl_open = max_cl_open[cl_pass]

    active = var.iloc[keep_idx].copy().reset_index(drop=True)
    active["open_frac"] = open_frac[keep_idx]
    active["max_cluster_open_frac"] = max_cl_open
    active["da_eta_sq"] = da_eta_sq

    eff_margin = min(max(0, int(edge_margin)), window_length // 8)
    bin_span = window_length - 2 * eff_margin
    bin_idx = active["start"].to_numpy(dtype=np.int64) // bin_span
    fits_bin = active["end"].to_numpy(dtype=np.int64) <= (bin_idx + 1) * bin_span
    active = active.loc[fits_bin].copy().reset_index(drop=True)
    bin_idx = bin_idx[fits_bin]
    active["_bin_id"] = active["chrom"].astype(str) + ":" + bin_idx.astype(str)

    bin_stats = (
        active.sort_values("da_eta_sq", ascending=False)
        .groupby("_bin_id", sort=False)
        .apply(
            lambda g: pd.Series(
                {
                    "n_ccres": len(g),
                    "da_sum": float(g["da_eta_sq"].head(max_ccres_per_window or len(g)).sum()),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    filtered_bins = bin_stats[bin_stats["n_ccres"] >= min_ccres_per_window]
    if len(filtered_bins) >= max_windows:
        bin_stats = filtered_bins

    top_bins = bin_stats.nlargest(max_windows, "da_sum")["_bin_id"].tolist()
    chosen = active[active["_bin_id"].isin(top_bins)].copy()
    if max_ccres_per_window is not None:
        chosen = (
            chosen.sort_values("da_eta_sq", ascending=False)
            .groupby("_bin_id", group_keys=False)
            .head(max_ccres_per_window)
        )

    chosen = chosen.drop(columns=["_bin_id"])
    return _enforce_max_windows(
        chosen,
        score_col="da_eta_sq",
        max_windows=max_windows,
        window_length=window_length,
        edge_margin=edge_margin,
    )
