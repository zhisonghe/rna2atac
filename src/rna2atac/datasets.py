"""Public human 10x Genomics Multiome PBMC dataset loader and pilot peak selection."""

from __future__ import annotations

import os
import urllib.request
import warnings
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

from rna2atac._matrix import as_csr_matrix, as_dataframe, as_dense_float64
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

# Canonical PBMC marker panels for coarse RNA-derived cell-type annotation.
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
    "CD3D",
    "MS4A1",
    "LYZ",
    "S100A8",
    "NKG7",
    "GNLY",
    "IL7R",
    "FCGR3A",
    "HLA-DRA",
    "BCL11B",
    "PAX5",
    "SPI1",
)


@dataclass
class MultiomeDataset:
    """Paired human scRNA-seq and scATAC-seq AnnData loaded from 10x Cell Ranger ARC H5."""

    rna: ad.AnnData
    atac: ad.AnnData
    h5_path: Path


def _validate_10x_h5_integrity(path: Path) -> bool:
    """Return `True` if `path` is a valid HDF5 file containing a 10x `/matrix` group."""
    if not path.exists() or not h5py.is_hdf5(path):
        return False
    try:
        with h5py.File(path, "r") as fh:
            if "matrix" not in fh:
                return False
            grp = fh["matrix"]
            return all(k in grp for k in ("barcodes", "data", "indices", "indptr", "shape"))
    except Exception:
        return False


def download_10x_pbmc_h5(
    variant: PBMCVariant = "pbmc_3k",
    data_dir: str | Path = "data/pbmc_multiome",
    *,
    force: bool = False,
) -> Path:
    """Download the official 10x Genomics PBMC Multiome filtered H5 matrix if not cached."""
    if variant not in PBMC_MULTIOME_URLS:
        raise ValueError(f"Unknown variant={variant!r}. Choose from {list(PBMC_MULTIOME_URLS)}.")
    output_dir = Path(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    url = PBMC_MULTIOME_URLS[variant]
    dest_path = output_dir / Path(url).name
    if dest_path.exists() and not force:
        if _validate_10x_h5_integrity(dest_path):
            return dest_path
        warnings.warn(
            f"Cached 10x H5 file {dest_path} failed HDF5 integrity validation; re-downloading.",
            UserWarning,
            stacklevel=2,
        )

    tmp_path = dest_path.with_name(f"{dest_path.name}.{os.getpid()}.part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; rna2atac/0.1; +https://10xgenomics.com)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response, tmp_path.open("wb") as fout:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
        if not _validate_10x_h5_integrity(tmp_path):
            raise RuntimeError(f"Downloaded file from {url} failed 10x HDF5 integrity validation.")
        tmp_path.replace(dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def read_10x_multiome_h5(h5_path: str | Path) -> MultiomeDataset:
    """Read a 10x Cell Ranger ARC `filtered_feature_bc_matrix.h5` into paired RNA & ATAC AnnData.

    Returns:
        `MultiomeDataset` where `rna` holds raw `int32` UMI counts indexed by Ensembl IDs
        (`ENSG...`) and `atac` holds raw `int32` peak counts on primary GRCh38 chromosomes.
    """
    file_path = Path(h5_path)
    with h5py.File(file_path, "r") as h5_file:
        matrix_group = h5_file["matrix"]
        barcodes = [raw.decode("utf-8") for raw in matrix_group["barcodes"][:]]
        data = matrix_group["data"][:].astype(np.int32)
        indices = matrix_group["indices"][:].astype(np.int32)
        indptr = matrix_group["indptr"][:].astype(np.int64)
        n_features = int(matrix_group["shape"][0])
        n_cells = int(matrix_group["shape"][1])

        # 10x H5 stores CSC (features x cells); transpose to CSR (cells x features).
        all_features_csr = sp.csc_matrix(
            (data, indices, indptr), shape=(n_features, n_cells)
        ).T.tocsr()

        features_group = matrix_group["features"]
        feature_ids = np.asarray(
            [raw.decode("utf-8") for raw in features_group["id"][:]], dtype=object
        )
        feature_names = np.asarray(
            [raw.decode("utf-8") for raw in features_group["name"][:]], dtype=object
        )
        feature_types = np.asarray(
            [raw.decode("utf-8") for raw in features_group["feature_type"][:]], dtype=object
        )
        feature_intervals = (
            np.asarray([raw.decode("utf-8") for raw in features_group["interval"][:]], dtype=object)
            if "interval" in features_group
            else np.full(n_features, "", dtype=object)
        )

    obs_df = pd.DataFrame(index=pd.Index(barcodes, name="barcode"))

    # --- RNA modality ---
    rna_cols = np.flatnonzero(feature_types == "Gene Expression")
    rna_csr = all_features_csr[:, rna_cols].tocsr()
    rna_csr.eliminate_zeros()
    rna_var = pd.DataFrame(
        {"gene_symbol": feature_names[rna_cols], "interval": feature_intervals[rna_cols]},
        index=pd.Index(feature_ids[rna_cols], name="ensembl_id"),
    )
    rna_adata = ad.AnnData(X=rna_csr, obs=obs_df.copy(), var=rna_var)

    # --- ATAC modality ---
    atac_cols = np.flatnonzero(feature_types == "Peaks")
    peaks_df = parse_peaks(feature_ids[atac_cols].astype(str), deduplicate=False)
    peaks_df["_source_col"] = atac_cols
    if peaks_df["peak_id"].duplicated().any():
        n_dup_peaks = int(peaks_df["peak_id"].duplicated().sum())
        warnings.warn(
            f"Detected {n_dup_peaks} duplicate ATAC peak_id entries in {file_path.name}; "
            "keeping first occurrence while maintaining exact matrix column alignment.",
            UserWarning,
            stacklevel=2,
        )
        peaks_df = peaks_df.drop_duplicates(subset=["peak_id"], keep="first")
    primary_chrom_mask = peaks_df["chrom"].isin(GRCH38_CHROM_LENGTHS).to_numpy()
    peaks_df = peaks_df.loc[primary_chrom_mask].reset_index(drop=True)
    kept_atac_cols = peaks_df.pop("_source_col").to_numpy(dtype=np.int64)
    peaks_df["peak_type"] = _annotate_promoter_vs_distal(peaks_df, rna_var["interval"])

    atac_csr = all_features_csr[:, kept_atac_cols].tocsr()
    atac_csr.eliminate_zeros()
    atac_var = peaks_df.set_index("peak_id", drop=False)
    atac_adata = ad.AnnData(X=atac_csr, obs=obs_df.copy(), var=atac_var)

    return MultiomeDataset(rna=rna_adata, atac=atac_adata, h5_path=file_path)


def _annotate_promoter_vs_distal(
    peaks_df: pd.DataFrame,
    gene_intervals: pd.Series,
    promoter_bp: int = 2_000,
) -> np.ndarray:
    """Heuristically classify peaks within `+/- promoter_bp` of a gene boundary as `promoter`.

    Note: 10x H5 `interval` fields are unstranded, so both 5' and 3' gene boundaries are
    included. For strict promoter vs. enhancer annotations, prefer ENCODE4 cCRE `PLS`/`dELS`.
    """
    gene_spans_by_chrom: dict[str, list[tuple[int, int]]] = {}
    for raw_interval in gene_intervals.astype(str):
        if ":" not in raw_interval or "-" not in raw_interval:
            continue
        chrom, span_str = raw_interval.split(":", 1)
        if chrom not in GRCH38_CHROM_LENGTHS:
            continue
        try:
            start_str, end_str = span_str.split("-", 1)
            gene_start, gene_end = int(start_str), int(end_str)
        except ValueError:
            continue
        gene_spans_by_chrom.setdefault(chrom, []).append((gene_start, gene_end))

    boundary_positions: dict[str, np.ndarray] = {}
    for chrom, spans in gene_spans_by_chrom.items():
        sorted_pts = np.asarray([pt for start, end in spans for pt in (start, end)], dtype=np.int64)
        sorted_pts.sort()
        boundary_positions[chrom] = sorted_pts

    annotations = np.full(len(peaks_df), "distal", dtype=object)
    for chrom_name, peak_group in peaks_df.groupby("chrom", sort=False):
        boundaries = boundary_positions.get(str(chrom_name))
        if boundaries is None or boundaries.size == 0:
            continue
        peak_midpoints = (
            peak_group["start"].to_numpy(dtype=np.int64)
            + peak_group["end"].to_numpy(dtype=np.int64)
        ) // 2
        insert_pos = np.searchsorted(boundaries, peak_midpoints)
        dist_right = np.where(
            insert_pos < boundaries.size,
            np.abs(boundaries[np.minimum(insert_pos, boundaries.size - 1)] - peak_midpoints),
            10**12,
        )
        dist_left = np.where(
            insert_pos > 0,
            np.abs(peak_midpoints - boundaries[np.maximum(insert_pos - 1, 0)]),
            10**12,
        )
        is_promoter = np.minimum(dist_left, dist_right) <= promoter_bp
        annotations[peak_group.index.to_numpy()[is_promoter]] = "promoter"
    return annotations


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
    """Download (if needed), load, QC-filter (counts + `%MT`), and optionally annotate PBMC."""
    h5_path = download_10x_pbmc_h5(variant=variant, data_dir=data_dir)
    raw_dataset = read_10x_multiome_h5(h5_path)

    rna_csr = as_csr_matrix(raw_dataset.rna.X, dtype=np.float64)
    atac_csr = as_csr_matrix(raw_dataset.atac.X, dtype=np.float64)
    rna_totals = np.asarray(rna_csr.sum(axis=1)).ravel()
    atac_totals = np.asarray(atac_csr.sum(axis=1)).ravel()

    rna_var = as_dataframe(raw_dataset.rna.var)
    if "gene_symbol" in rna_var.columns:
        mt_gene_mask = (
            rna_var["gene_symbol"].astype(str).str.upper().str.startswith("MT-").to_numpy()
        )
        mt_totals = (
            np.asarray(rna_csr[:, mt_gene_mask].sum(axis=1)).ravel()
            if np.any(mt_gene_mask)
            else np.zeros_like(rna_totals)
        )
        pct_mt = 100.0 * mt_totals / np.maximum(rna_totals, 1.0)
    else:
        pct_mt = np.zeros_like(rna_totals)

    qc_pass_mask = (
        (rna_totals >= min_rna_counts)
        & (rna_totals <= max_rna_counts)
        & (pct_mt <= max_pct_mt)
        & (atac_totals >= min_atac_counts)
        & (atac_totals <= max_atac_counts)
    )
    kept_cells = np.flatnonzero(qc_pass_mask)
    rna_filtered = raw_dataset.rna[kept_cells].copy()
    atac_filtered = raw_dataset.atac[kept_cells].copy()
    rna_filtered.obs["pct_counts_mt"] = pct_mt[kept_cells]
    atac_filtered.obs["pct_counts_mt"] = pct_mt[kept_cells]

    if annotate_cell_types:
        coarse_labels = annotate_pbmc_cell_types(rna_filtered)
        rna_filtered.obs["cell_type"] = coarse_labels
        atac_filtered.obs["cell_type"] = coarse_labels

    return MultiomeDataset(rna=rna_filtered, atac=atac_filtered, h5_path=h5_path)


def annotate_pbmc_cell_types(
    rna: ad.AnnData,
    *,
    resolution: float = 0.6,
    seed: int = 42,
) -> pd.Categorical:
    """Assign coarse canonical PBMC cell types by clustering RNA and scoring marker panels.

    Note: Because these labels are derived from RNA clustering, treat label-transfer scores
    on this annotation as a coarse sanity check rather than an independent multimodal reference.
    """
    work_rna = rna.copy()
    work_rna.X = as_csr_matrix(work_rna.X, dtype=np.float32)
    sc.pp.normalize_total(work_rna, target_sum=1e4)
    sc.pp.log1p(work_rna)

    work_var = as_dataframe(work_rna.var)
    if "gene_symbol" in work_var.columns:
        work_rna.var_names = work_var["gene_symbol"].astype(str)
        work_rna.var_names_make_unique()

    n_hvg = min(2000, work_rna.n_vars)
    if n_hvg < work_rna.n_vars and work_rna.n_obs >= 20:
        sc.pp.highly_variable_genes(work_rna, n_top_genes=n_hvg, flavor="seurat")
        n_selected_hvg = int(as_dataframe(work_rna.var)["highly_variable"].sum())
    else:
        work_rna.var["highly_variable"] = True
        n_selected_hvg = work_rna.n_vars
    n_pca = max(2, min(30, work_rna.n_obs - 2, n_selected_hvg - 1))
    svd_solver = "arpack" if min(work_rna.n_obs, n_selected_hvg) > n_pca + 2 else "full"
    sc.tl.pca(
        work_rna,
        n_comps=n_pca,
        mask_var="highly_variable",
        svd_solver=svd_solver,
        random_state=seed,
    )
    sc.pp.neighbors(
        work_rna,
        n_neighbors=min(15, max(2, work_rna.n_obs - 1)),
        use_rep="X_pca",
        random_state=seed,
    )
    sc.tl.leiden(
        work_rna,
        resolution=resolution,
        key_added="_ct_leiden",
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=seed,
    )

    panel_names = list(PBMC_MARKER_PANELS.keys())
    panel_scores = np.full((work_rna.n_obs, len(panel_names)), -np.inf, dtype=np.float64)
    n_matched_panels = 0
    for col_idx, panel_name in enumerate(panel_names):
        present_markers = [
            gene for gene in PBMC_MARKER_PANELS[panel_name] if gene in work_rna.var_names
        ]
        if present_markers:
            n_matched_panels += 1
            panel_values = as_dense_float64(work_rna[:, present_markers].X)
            mean_expr = panel_values.mean(axis=1)
            expr_std = float(mean_expr.std())
            panel_scores[:, col_idx] = (mean_expr - mean_expr.mean()) / (
                expr_std if expr_std > 1e-6 else 1.0
            )

    if n_matched_panels == 0:
        warnings.warn(
            "None of the canonical PBMC marker genes were found in `rna.var_names`; "
            "assigning 'Unknown' to all clusters instead of fabricating cell types.",
            UserWarning,
            stacklevel=2,
        )

    cluster_ids = work_rna.obs["_ct_leiden"].astype(str).to_numpy()
    assigned_types = np.empty(work_rna.n_obs, dtype=object)
    used_unknown = False
    for cluster_id in np.unique(cluster_ids):
        cluster_mask = cluster_ids == cluster_id
        cluster_means = panel_scores[cluster_mask].mean(axis=0)
        if not np.any(np.isfinite(cluster_means)):
            assigned_types[cluster_mask] = "Unknown"
            used_unknown = True
        else:
            best_panel = panel_names[int(np.argmax(cluster_means))]
            assigned_types[cluster_mask] = best_panel

    categories = [*panel_names, "Unknown"] if used_unknown else panel_names
    return pd.Categorical(assigned_types, categories=categories)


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
    """Select active PBMC peaks concentrated around canonical immune gene loci."""
    atac_csr = as_csr_matrix(atac.X, dtype=np.float32)
    open_fraction = np.asarray((atac_csr > 0).sum(axis=0)).ravel() / max(1, atac.n_obs)
    active_mask = open_fraction >= min_cell_frac
    active_peaks = as_dataframe(atac.var).loc[active_mask].copy().reset_index(drop=True)
    active_open = open_fraction[active_mask]
    active_peaks["open_frac"] = active_open
    active_peaks["bern_var"] = active_open * (1.0 - active_open)

    half_usable_span = (window_length - 2 * edge_margin) // 2
    rna_var = as_dataframe(rna.var)
    gene_symbols = (
        rna_var["gene_symbol"].astype(str)
        if "gene_symbol" in rna_var.columns
        else rna.var_names.astype(str)
    )
    symbol_to_interval = dict(zip(gene_symbols, rna_var["interval"].astype(str), strict=True))

    selected_chunks: list[pd.DataFrame] = []
    seen_peak_ids: set[str] = set()
    chosen_loci: list[tuple[str, int, int]] = []

    for gene_symbol in loci_genes:
        if len(chosen_loci) >= max_windows:
            break
        raw_interval = symbol_to_interval.get(gene_symbol, "")
        if ":" not in raw_interval or "-" not in raw_interval:
            continue
        chrom, span_str = raw_interval.split(":", 1)
        if chrom not in GRCH38_CHROM_LENGTHS:
            continue
        start_str, end_str = span_str.split("-", 1)
        locus_mid = (int(start_str) + int(end_str)) // 2
        window_low = max(0, locus_mid - half_usable_span)
        window_high = min(GRCH38_CHROM_LENGTHS[chrom], locus_mid + half_usable_span)

        # Avoid heavily overlapping adjacent loci.
        if any(
            existing_chrom == chrom
            and min(window_high, existing_hi) - max(window_low, existing_lo) > window_length // 3
            for existing_chrom, existing_lo, existing_hi in chosen_loci
        ):
            continue

        locus_peaks = active_peaks[
            (active_peaks["chrom"] == chrom)
            & (active_peaks["start"] >= window_low)
            & (active_peaks["end"] <= window_high)
            & (~active_peaks["peak_id"].isin(seen_peak_ids))
        ].copy()
        if len(locus_peaks) == 0:
            continue

        if max_peaks_per_window is not None and len(locus_peaks) > max_peaks_per_window:
            locus_peaks = locus_peaks.nlargest(max_peaks_per_window, "bern_var")
        locus_peaks["locus_gene"] = gene_symbol
        selected_chunks.append(locus_peaks)
        seen_peak_ids.update(locus_peaks["peak_id"].tolist())
        chosen_loci.append((chrom, window_low, window_high))

    if not selected_chunks:
        raise ValueError("No active ATAC peaks matched the requested PBMC loci genes.")

    selected_df = (
        pd.concat(selected_chunks, ignore_index=True)
        .sort_values(["chrom", "start", "end"])
        .reset_index(drop=True)
    )
    packed = pack_peaks_into_intervals(
        selected_df, window_length=window_length, edge_margin=edge_margin
    )
    if len(packed) > max_windows:
        kept_indices = sorted({idx for win in packed[:max_windows] for idx in win.peak_indices})
        selected_df = selected_df.iloc[kept_indices].reset_index(drop=True)
    return selected_df
