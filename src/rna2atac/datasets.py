"""Public human 10x Genomics Multiome PBMC dataset loader and pilot peak selection."""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from alphagenome.models.v2 import dna_client

from rna2atac.intervals import GRCH38_CHROM_LENGTHS, pack_peaks_into_intervals, parse_peaks

PBMCVariant = Literal["pbmc_3k", "pbmc_10k"]

PBMC_MULTIOME_URLS: dict[PBMCVariant, str] = {
    "pbmc_3k": (
        "https://cf.10xgenomics.com/samples/cell-arc/2.0.0/"
        "pbmc_granulocyte_sorted_3k/"
        "pbmc_granulocyte_sorted_3k_filtered_feature_bc_matrix.h5"
    ),
    "pbmc_10k": (
        "https://cf.10xgenomics.com/samples/cell-arc/2.0.0/"
        "pbmc_granulocyte_sorted_10k/"
        "pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5"
    ),
}

# Canonical PBMC marker panels for quick coarse cell-type annotation.
PBMC_MARKER_PANELS: dict[str, list[str]] = {
    "CD14_Mono": ["CD14", "LYZ", "S100A8", "S100A9", "VCAN", "FCN1"],
    "CD16_Mono": ["FCGR3A", "MS4A7", "LST1", "IFITM3"],
    "B_cell": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "PAX5"],
    "CD4_T": ["IL7R", "CD3D", "CD3E", "CCR7", "LEF1", "TCF7", "LTB"],
    "CD8_T": ["CD8A", "CD8B", "CD3D", "CD3E", "CCL5", "GZMK"],
    "NK_cell": ["GNLY", "NKG7", "KLRD1", "KLRF1", "PRF1", "GZMB", "NCAM1"],
    "DC": ["FCER1A", "CST3", "CLEC10A", "HLA-DQA1", "LILRA4", "TCF4"],
}

# Canonical PBMC immune gene symbols for focusing pilot 1-Mb windows on biologically rich loci.
CANONICAL_PBMC_LOCI_GENES: tuple[str, ...] = (
    "CD3D",     # chr11 T-cell cluster (CD3D/CD3E/CD3G)
    "MS4A1",    # chr11 B-cell CD20
    "LYZ",      # chr12 Monocyte lysozyme
    "S100A8",   # chr1  Monocyte S100A8/A9/A12 cluster
    "NKG7",     # chr19 NK/CD8 cytolytic + CD79A nearby
    "GNLY",     # chr2  NK granulysin + CD8A/CD8B nearby
    "IL7R",     # chr5  CD4/naive T-cell receptor
    "FCGR3A",   # chr1  CD16 monocyte / NK
    "HLA-DRA",  # chr6  MHC-II antigen presentation (B/Mono/DC)
    "BCL11B",   # chr14 T-cell lineage master TF
    "PAX5",     # chr9  B-cell lineage master TF
    "SPI1",     # chr11 Myeloid PU.1 master TF
)


@dataclass
class MultiomeDataset:
    """Paired human scRNA-seq and scATAC-seq AnnData loaded from 10x Cell Ranger ARC H5."""

    rna: ad.AnnData
    atac: ad.AnnData
    h5_path: Path


def download_10x_pbmc_h5(
    variant: PBMCVariant = "pbmc_3k",
    data_dir: str | Path = "data/pbmc_multiome",
    *,
    force: bool = False,
) -> Path:
    """Download the official 10x Genomics PBMC Multiome filtered H5 matrix if not cached."""
    if variant not in PBMC_MULTIOME_URLS:
        raise ValueError(f"Unknown variant={variant!r}. Choose from {list(PBMC_MULTIOME_URLS)}.")
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    url = PBMC_MULTIOME_URLS[variant]
    dest = out_dir / Path(url).name
    if dest.exists() and not force:
        return dest

    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; rna2atac/0.1; +https://10xgenomics.com)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fout:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def read_10x_multiome_h5(h5_path: str | Path) -> MultiomeDataset:
    """Read a 10x Cell Ranger ARC `filtered_feature_bc_matrix.h5` into paired RNA & ATAC AnnData.

    Returns:
      - `rna`: raw integer UMI counts (`int32` CSR), `var_names` = Ensembl IDs (`ENSG...`),
        with `var["gene_symbol"]` and `var["interval"]`.
      - `atac`: raw integer ATAC peak counts (`int32` CSR), `var_names` = `chr:start-end`,
        filtered to primary human GRCh38 chromosomes (`chr1`..`chr22`, `chrX`, `chrY`),
        with `var[["peak_id", "chrom", "start", "end", "peak_type"]]`.
    """
    path = Path(h5_path)
    with h5py.File(path, "r") as f:
        grp = f["matrix"]
        barcodes = [b.decode("utf-8") for b in grp["barcodes"][:]]
        data = grp["data"][:].astype(np.int32)
        indices = grp["indices"][:].astype(np.int32)
        indptr = grp["indptr"][:].astype(np.int64)
        n_features, n_cells = int(grp["shape"][0]), int(grp["shape"][1])

        # 10x H5 stores CSC (features x cells); transpose to CSR (cells x features).
        csc = sp.csc_matrix((data, indices, indptr), shape=(n_features, n_cells))
        csr_all = csc.T.tocsr()

        feat = grp["features"]
        feat_id = np.asarray([x.decode("utf-8") for x in feat["id"][:]], dtype=object)
        feat_name = np.asarray([x.decode("utf-8") for x in feat["name"][:]], dtype=object)
        feat_type = np.asarray([x.decode("utf-8") for x in feat["feature_type"][:]], dtype=object)
        feat_interval = (
            np.asarray([x.decode("utf-8") for x in feat["interval"][:]], dtype=object)
            if "interval" in feat
            else np.full(n_features, "", dtype=object)
        )

    obs = pd.DataFrame(index=pd.Index(barcodes, name="barcode"))

    # --- RNA modality ---
    rna_idx = np.flatnonzero(feat_type == "Gene Expression")
    rna_x = csr_all[:, rna_idx].tocsr()
    rna_x.eliminate_zeros()
    rna_var = pd.DataFrame(
        {
            "gene_symbol": feat_name[rna_idx],
            "interval": feat_interval[rna_idx],
        },
        index=pd.Index(feat_id[rna_idx], name="ensembl_id"),
    )
    rna = ad.AnnData(X=rna_x, obs=obs.copy(), var=rna_var)

    # --- ATAC modality ---
    atac_idx = np.flatnonzero(feat_type == "Peaks")
    raw_peak_ids = feat_id[atac_idx].astype(str)
    peaks_df = parse_peaks(raw_peak_ids)
    valid_chrom_mask = peaks_df["chrom"].isin(GRCH38_CHROM_LENGTHS).to_numpy()
    kept_atac_idx = atac_idx[valid_chrom_mask]
    peaks_df = peaks_df.loc[valid_chrom_mask].reset_index(drop=True)

    # Annotate promoter vs distal peaks using gene coordinates from RNA `interval`.
    peaks_df["peak_type"] = _annotate_promoter_vs_distal(peaks_df, rna_var["interval"])

    atac_x = csr_all[:, kept_atac_idx].tocsr()
    atac_x.eliminate_zeros()
    atac_var = peaks_df.set_index("peak_id", drop=False)
    atac = ad.AnnData(X=atac_x, obs=obs.copy(), var=atac_var)

    return MultiomeDataset(rna=rna, atac=atac, h5_path=path)


def _annotate_promoter_vs_distal(
    peaks_df: pd.DataFrame,
    gene_intervals: pd.Series,
    promoter_bp: int = 2_000,
) -> np.ndarray:
    """Classify each peak as `promoter` (within +/- promoter_bp of a gene boundary) or `distal`."""
    gene_coords_by_chrom: dict[str, list[tuple[int, int]]] = {}
    for raw in gene_intervals.astype(str):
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
        gene_coords_by_chrom.setdefault(chrom, []).append((s, e))

    # Build sorted TSS candidate coordinates (both gene start and end, since strand isn't in H5).
    tss_by_chrom: dict[str, np.ndarray] = {}
    for chrom, spans in gene_coords_by_chrom.items():
        pts = np.asarray([p for s, e in spans for p in (s, e)], dtype=np.int64)
        pts.sort()
        tss_by_chrom[chrom] = pts

    out = np.full(len(peaks_df), "distal", dtype=object)
    for chrom, grp in peaks_df.groupby("chrom", sort=False):
        tss = tss_by_chrom.get(str(chrom))
        if tss is None or tss.size == 0:
            continue
        mids = ((grp["start"].to_numpy(dtype=np.int64) + grp["end"].to_numpy(dtype=np.int64)) // 2)
        pos = np.searchsorted(tss, mids)
        dist_right = np.where(pos < tss.size, np.abs(tss[np.minimum(pos, tss.size - 1)] - mids), 10**12)
        dist_left = np.where(pos > 0, np.abs(mids - tss[np.maximum(pos - 1, 0)]), 10**12)
        min_dist = np.minimum(dist_left, dist_right)
        is_prom = min_dist <= promoter_bp
        out[grp.index.to_numpy()[is_prom]] = "promoter"
    return out


def load_10x_multiome_pbmc(
    variant: PBMCVariant = "pbmc_3k",
    data_dir: str | Path = "data/pbmc_multiome",
    *,
    min_rna_counts: int = 500,
    max_rna_counts: int = 25_000,
    max_pct_mt: float = 20.0,
    min_atac_counts: int = 500,
    max_atac_counts: int = 100_000,
    annotate_cell_types: bool = True,
) -> MultiomeDataset:
    """Download (if needed), load, QC-filter (counts + %MT), and optionally annotate PBMC."""
    h5_path = download_10x_pbmc_h5(variant=variant, data_dir=data_dir)
    ds = read_10x_multiome_h5(h5_path)

    rna_counts = np.asarray(ds.rna.X.sum(axis=1)).ravel().astype(np.float64)
    atac_counts = np.asarray(ds.atac.X.sum(axis=1)).ravel().astype(np.float64)
    if "gene_symbol" in ds.rna.var.columns:
        mt_mask = ds.rna.var["gene_symbol"].astype(str).str.upper().str.startswith("MT-").to_numpy()
        mt_counts = np.asarray(ds.rna.X[:, mt_mask].sum(axis=1)).ravel().astype(np.float64) if np.any(mt_mask) else np.zeros_like(rna_counts)
        pct_mt = 100.0 * mt_counts / np.maximum(rna_counts, 1.0)
    else:
        pct_mt = np.zeros_like(rna_counts)

    keep = (
        (rna_counts >= min_rna_counts)
        & (rna_counts <= max_rna_counts)
        & (pct_mt <= max_pct_mt)
        & (atac_counts >= min_atac_counts)
        & (atac_counts <= max_atac_counts)
    )
    keep_idx = np.flatnonzero(keep)
    rna = ds.rna[keep_idx].copy()
    atac = ds.atac[keep_idx].copy()
    rna.obs["pct_counts_mt"] = pct_mt[keep_idx]
    atac.obs["pct_counts_mt"] = pct_mt[keep_idx]

    if annotate_cell_types:
        labels = annotate_pbmc_cell_types(rna)
        rna.obs["cell_type"] = labels
        atac.obs["cell_type"] = labels

    return MultiomeDataset(rna=rna, atac=atac, h5_path=h5_path)


def annotate_pbmc_cell_types(rna: ad.AnnData, *, resolution: float = 0.6, seed: int = 42) -> pd.Categorical:
    """Assign coarse canonical PBMC cell types by clustering RNA and scoring marker panels."""
    tmp = rna.copy()
    tmp.X = tmp.X.astype(np.float32)
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)

    # Index by gene symbol for marker matching.
    if "gene_symbol" in tmp.var.columns:
        tmp.var_names = tmp.var["gene_symbol"].astype(str)
        tmp.var_names_make_unique()

    sc.pp.highly_variable_genes(tmp, n_top_genes=min(2000, tmp.n_vars), flavor="seurat")
    sc.tl.pca(tmp, n_comps=30, mask_var="highly_variable", random_state=seed)
    sc.pp.neighbors(tmp, n_neighbors=15, use_rep="X_pca", random_state=seed)
    sc.tl.leiden(
        tmp,
        resolution=resolution,
        key_added="_ct_leiden",
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=seed,
    )

    # Score each marker panel per cell, then assign each cluster to its highest z-scored panel.
    panel_names = list(PBMC_MARKER_PANELS.keys())
    scores = np.zeros((tmp.n_obs, len(panel_names)), dtype=np.float64)
    for j, pname in enumerate(panel_names):
        present = [g for g in PBMC_MARKER_PANELS[pname] if g in tmp.var_names]
        if present:
            sub = tmp[:, present].X
            vals = sub.toarray() if sp.issparse(sub) else np.asarray(sub)
            mean_expr = vals.mean(axis=1)
            std = mean_expr.std()
            scores[:, j] = (mean_expr - mean_expr.mean()) / (std if std > 1e-6 else 1.0)

    clusters = tmp.obs["_ct_leiden"].astype(str).to_numpy()
    cell_types = np.empty(tmp.n_obs, dtype=object)
    for cl in np.unique(clusters):
        mask = clusters == cl
        best_panel = panel_names[int(np.argmax(scores[mask].mean(axis=0)))]
        cell_types[mask] = best_panel

    return pd.Categorical(cell_types, categories=panel_names)


def select_dense_pilot_peaks(
    atac: ad.AnnData,
    rna: ad.AnnData,
    *,
    loci_genes: tuple[str, ...] = CANONICAL_PBMC_LOCI_GENES,
    max_windows: int = 10,
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
    min_cell_frac: float = 0.02,
    max_peaks_per_window: int | None = 120,
) -> pd.DataFrame:
    """Select active PBMC peaks concentrated around canonical immune gene loci.

    This packs hundreds of real promoter + distal enhancer peaks into a small,
    budget-friendly number of 1-Mb AlphaGenome 2 windows (`<= max_windows`),
    so a pilot benchmark evaluates ~500-1,000 real peaks in ~100-150 API calls.
    """
    # Filter to peaks open in at least `min_cell_frac` of cells.
    n_cells = atac.n_obs
    open_frac = np.asarray((atac.X > 0).sum(axis=0)).ravel() / max(1, n_cells)
    active_mask = open_frac >= min_cell_frac
    active_peaks = atac.var.loc[active_mask].copy().reset_index(drop=True)
    active_peaks["open_frac"] = open_frac[active_mask]

    # Compute variance across cells on binary accessibility to rank informative peaks.
    p = active_peaks["open_frac"].to_numpy()
    active_peaks["bern_var"] = p * (1.0 - p)

    # Locate canonical PBMC marker gene midpoints from `rna.var["interval"]`.
    half_usable = (window_length - 2 * edge_margin) // 2
    gene_sym = rna.var["gene_symbol"].astype(str) if "gene_symbol" in rna.var.columns else rna.var_names
    sym_to_interval = dict(zip(gene_sym, rna.var["interval"].astype(str)))

    selected_parts: list[pd.DataFrame] = []
    used_peak_ids: set[str] = set()
    used_loci: list[tuple[str, int, int]] = []

    for g in loci_genes:
        if len(used_loci) >= max_windows:
            break
        raw_iv = sym_to_interval.get(g, "")
        if ":" not in raw_iv or "-" not in raw_iv:
            continue
        chrom, span = raw_iv.split(":", 1)
        if chrom not in GRCH38_CHROM_LENGTHS:
            continue
        s_str, e_str = span.split("-", 1)
        mid = (int(s_str) + int(e_str)) // 2
        lo = max(0, mid - half_usable)
        hi = min(GRCH38_CHROM_LENGTHS[chrom], mid + half_usable)

        # Skip if heavily overlapping an already chosen locus.
        if any(c == chrom and min(hi, h2) - max(lo, l2) > window_length // 3 for c, l2, h2 in used_loci):
            continue

        in_win = active_peaks[
            (active_peaks["chrom"] == chrom)
            & (active_peaks["start"] >= lo)
            & (active_peaks["end"] <= hi)
            & (~active_peaks["peak_id"].isin(used_peak_ids))
        ].copy()
        if len(in_win) == 0:
            continue

        if max_peaks_per_window is not None and len(in_win) > max_peaks_per_window:
            in_win = in_win.nlargest(max_peaks_per_window, "bern_var")
        in_win["locus_gene"] = g
        selected_parts.append(in_win)
        used_peak_ids.update(in_win["peak_id"].tolist())
        used_loci.append((chrom, lo, hi))

    if not selected_parts:
        raise ValueError("No active ATAC peaks matched the requested PBMC loci genes.")

    out = pd.concat(selected_parts, ignore_index=True)
    # Sort canonically and verify packing count stays bounded.
    out = out.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    _ = pack_peaks_into_intervals(out, window_length=window_length, edge_margin=edge_margin)
    return out
