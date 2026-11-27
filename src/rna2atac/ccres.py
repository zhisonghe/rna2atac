"""ENCODE GRCh38 cCRE (Registry V4/V3) loader, ATAC-to-cCRE mapper, and window selectors."""

from __future__ import annotations

import os
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from alphagenome.models.v2 import dna_client

from rna2atac._matrix import as_csr_matrix, as_dataframe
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
    """Map an ENCODE cCRE primary class tag (`PLS`, `pELS`, `dELS`, ...) to a readable category."""
    primary_tag = str(ccre_class).split(",")[0].strip()
    if primary_tag == "PLS":
        return "promoter"
    if primary_tag == "pELS":
        return "proximal_enhancer"
    if primary_tag == "dELS":
        return "distal_enhancer"
    return primary_tag.lower() if primary_tag else "other"


def download_encode_ccres(
    version: CCREVersion = "v4",
    data_dir: str | Path = "data/encode_ccres",
    *,
    force: bool = False,
) -> Path:
    """Download and cache the official ENCODE SCREEN GRCh38 cCREs BED file.

    Args:
        version: ENCODE Registry version (`"v4"` or `"v3"`).
        data_dir: Directory where the BED file is stored.
        force: If `True`, re-download even if the file already exists.

    Returns:
        Path to the cached `.bed` file.

    Raises:
        ValueError: If `version` is not supported.
    """
    if version not in ENCODE_CCRE_URLS:
        raise ValueError(f"Unknown version={version!r}. Choose from {list(ENCODE_CCRE_URLS)}.")

    output_dir = Path(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    url = ENCODE_CCRE_URLS[version]
    dest_path = output_dir / f"GRCh38-cCREs.{version}.bed"
    if dest_path.exists() and not force:
        return dest_path

    tmp_path = dest_path.with_name(f"{dest_path.name}.{os.getpid()}.part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; rna2atac/0.1)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=180) as response, tmp_path.open("wb") as fout:
            while True:
                chunk = response.read(2 * 1024 * 1024)
                if not chunk:
                    break
                fout.write(chunk)
        tmp_path.replace(dest_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return dest_path


def load_encode_ccres(
    version: CCREVersion = "v4",
    data_dir: str | Path = "data/encode_ccres",
    *,
    ccre_classes: Sequence[str] | None = DEFAULT_ENHANCER_PROMOTER_CLASSES,
    use_parquet_cache: bool = True,
) -> pd.DataFrame:
    """Load ENCODE GRCh38 cCREs into a standardized DataFrame with fast parquet caching.

    Args:
        version: ENCODE Registry version (`"v4"` or `"v3"`).
        data_dir: Directory for cached BED and parquet files.
        ccre_classes: Optional subset of primary cCRE classes to retain (defaults to
            `("PLS", "pELS", "dELS")`; pass `None` to keep all classes).
        use_parquet_cache: Whether to read/write a binary `.parquet` cache for fast reloads.

    Returns:
        Sorted `DataFrame` with `peak_id` (`EH38E...`), `chrom`, `start`, `end`, `rdhs_id`,
        `ccre_class`, `ccre_primary`, and `peak_type`.
    """
    cache_dir = Path(data_dir)
    parquet_path = cache_dir / f"GRCh38-cCREs.{version}.parquet"

    if use_parquet_cache and parquet_path.exists():
        ccre_df = pd.read_parquet(parquet_path)
    else:
        bed_path = download_encode_ccres(version=version, data_dir=cache_dir)
        ccre_df = pd.read_csv(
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
        ccre_df = ccre_df[ccre_df["chrom"].isin(GRCH38_CHROM_LENGTHS)].copy()
        ccre_df["ccre_primary"] = ccre_df["ccre_class"].str.split(",").str[0].str.strip()
        ccre_df["peak_type"] = ccre_df["ccre_primary"].map(_classify_ccre_peak_type)
        ccre_df = ccre_df.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
        if use_parquet_cache:
            tmp_parquet = parquet_path.with_name(f"{parquet_path.name}.{os.getpid()}.tmp")
            ccre_df.to_parquet(tmp_parquet, index=False)
            tmp_parquet.replace(parquet_path)

    if ccre_classes is not None:
        allowed_classes = set(ccre_classes)
        ccre_df = (
            ccre_df[ccre_df["ccre_primary"].isin(allowed_classes)].copy().reset_index(drop=True)
        )

    return ccre_df


def map_atac_to_ccres(
    atac: ad.AnnData,
    ccres_df: pd.DataFrame,
    *,
    min_overlap_bp: int = 50,
    drop_empty_ccres: bool = True,
) -> ad.AnnData:
    """Project a peak-level scATAC `AnnData` onto the universal ENCODE cCRE vocabulary.

    Uses sorted per-chromosome interval search (`O(N log M)`, no external `bedtools`).
    Requires at least `min_overlap_bp` base pairs of overlap so wide ATAC peaks barely
    grazing a flanking cCRE do not leak spurious counts. Each overlapping peak-cCRE edge
    is weighted by `min(1.0, overlap_bp / ccre_width)` and capped so total weight emitted
    per peak never exceeds `1.0`.

    Args:
        atac: Measured peak-level scATAC `AnnData` with `chrom`, `start`, `end` in `.var`.
        ccres_df: ENCODE cCRE DataFrame returned by `load_encode_ccres`.
        min_overlap_bp: Minimum overlap width (bp) required to link a peak to a cCRE.
        drop_empty_ccres: Whether to drop cCREs with zero mapped signal across all cells.

    Returns:
        New `AnnData` indexed by ENCODE `peak_id` (`EH38E...`) in `.var_names`.

    Raises:
        ValueError: If coordinate columns are missing or no peak-cCRE overlaps exist.
    """
    atac_var = as_dataframe(atac.var)
    for required_col in ("chrom", "start", "end"):
        if required_col not in atac_var.columns:
            raise ValueError(
                f"`atac.var` must contain column {required_col!r} to map onto ENCODE cCREs."
            )

    peaks_table = atac_var.reset_index(drop=True)
    ccres_table = ccres_df.reset_index(drop=True)

    all_peak_rows: list[np.ndarray] = []
    all_ccre_cols: list[np.ndarray] = []
    all_edge_weights: list[np.ndarray] = []

    ccres_by_chrom = {str(chrom): grp for chrom, grp in ccres_table.groupby("chrom", sort=False)}

    for chrom_name, peak_group in peaks_table.groupby("chrom", sort=False):
        ccre_group = ccres_by_chrom.get(str(chrom_name))
        if ccre_group is None or len(ccre_group) == 0:
            continue

        ccre_sort_order = np.argsort(ccre_group["start"].to_numpy(dtype=np.int64))
        sorted_ccre_idx = ccre_group.index.to_numpy(dtype=np.int64)[ccre_sort_order]
        ccre_starts = ccre_group["start"].to_numpy(dtype=np.int64)[ccre_sort_order]
        ccre_ends = ccre_group["end"].to_numpy(dtype=np.int64)[ccre_sort_order]
        max_ccre_width = int(np.max(ccre_ends - ccre_starts))

        peak_indices = peak_group.index.to_numpy(dtype=np.int64)
        peak_starts = peak_group["start"].to_numpy(dtype=np.int64)
        peak_ends = peak_group["end"].to_numpy(dtype=np.int64)

        # Narrow candidate cCRE slice per peak using sorted start coordinates.
        candidate_left = np.searchsorted(ccre_starts, peak_starts - max_ccre_width, side="left")
        candidate_right = np.searchsorted(ccre_starts, peak_ends, side="left")

        peak_row_indices: list[int] = []
        ccre_col_indices: list[int] = []
        overlap_weights: list[float] = []

        for local_idx in range(len(peak_indices)):
            left_bound = int(candidate_left[local_idx])
            right_bound = int(candidate_right[local_idx])
            if left_bound >= right_bound:
                continue

            peak_start = int(peak_starts[local_idx])
            peak_end = int(peak_ends[local_idx])
            overlap_bp = np.minimum(peak_end, ccre_ends[left_bound:right_bound]) - np.maximum(
                peak_start, ccre_starts[left_bound:right_bound]
            )
            hit_offsets = np.flatnonzero(overlap_bp >= min_overlap_bp)
            if hit_offsets.size == 0:
                continue

            hit_overlaps = overlap_bp[hit_offsets].astype(np.float64)
            hit_ccre_widths = np.maximum(
                (
                    ccre_ends[left_bound:right_bound][hit_offsets]
                    - ccre_starts[left_bound:right_bound][hit_offsets]
                ).astype(np.float64),
                1.0,
            )
            frac_covered = np.minimum(1.0, hit_overlaps / hit_ccre_widths)
            total_weight = float(frac_covered.sum())
            normalized_weights = frac_covered / total_weight if total_weight > 1.0 else frac_covered

            peak_row = int(peak_indices[local_idx])
            for offset, weight in zip(hit_offsets, normalized_weights, strict=True):
                peak_row_indices.append(peak_row)
                ccre_col_indices.append(int(sorted_ccre_idx[left_bound + int(offset)]))
                overlap_weights.append(float(weight))

        if peak_row_indices:
            all_peak_rows.append(np.asarray(peak_row_indices, dtype=np.int64))
            all_ccre_cols.append(np.asarray(ccre_col_indices, dtype=np.int64))
            all_edge_weights.append(np.asarray(overlap_weights, dtype=np.float32))

    if not all_peak_rows:
        raise ValueError("No overlaps found between `atac` peaks and `ccres_df`.")

    peak_to_ccre = sp.csr_matrix(
        (
            np.concatenate(all_edge_weights),
            (np.concatenate(all_peak_rows), np.concatenate(all_ccre_cols)),
        ),
        shape=(atac.n_vars, len(ccres_table)),
        dtype=np.float32,
    )

    atac_csr = as_csr_matrix(atac.X, dtype=np.float32)
    ccre_csr = (atac_csr @ peak_to_ccre).tocsr()
    ccre_csr.eliminate_zeros()

    if drop_empty_ccres:
        nonzero_per_ccre = np.asarray((ccre_csr > 0).sum(axis=0)).ravel()
        active_cols = np.flatnonzero(nonzero_per_ccre > 0)
        ccre_csr = ccre_csr[:, active_cols].tocsr()
        ccres_out = ccres_table.iloc[active_cols].copy().reset_index(drop=True)
    else:
        ccres_out = ccres_table.copy()

    var_df = ccres_out.set_index("peak_id", drop=False)
    var_df.index.name = "ccre_id"
    return ad.AnnData(X=ccre_csr, obs=as_dataframe(atac.obs).copy(), var=var_df)


def _enforce_max_windows(
    chosen_df: pd.DataFrame,
    *,
    score_col: str,
    max_windows: int,
    window_length: int,
    edge_margin: int,
) -> pd.DataFrame:
    """Pack `chosen_df` and trim lowest-scoring windows if packing exceeds `max_windows`."""
    ordered = chosen_df.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    packed = pack_peaks_into_intervals(
        ordered, window_length=window_length, edge_margin=edge_margin
    )
    if len(packed) <= max_windows:
        return ordered

    scored_windows = [
        (float(ordered.iloc[list(win.peak_indices)][score_col].sum()), win) for win in packed
    ]
    scored_windows.sort(key=lambda pair: -pair[0])
    kept_indices = sorted(
        {idx for _, win in scored_windows[:max_windows] for idx in win.peak_indices}
    )
    return ordered.iloc[kept_indices].sort_values(["chrom", "start", "end"]).reset_index(drop=True)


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
    """Select an unbiased genome-wide set of active ENCODE cCREs packed into `<= max_windows`."""
    ccre_csr = as_csr_matrix(atac_ccre.X, dtype=np.float32)
    n_cells = max(1, atac_ccre.n_obs)
    open_fraction = np.asarray((ccre_csr > 0).sum(axis=0)).ravel() / n_cells
    active_mask = open_fraction >= min_cell_frac

    var_df = as_dataframe(atac_ccre.var).copy().reset_index(drop=True)
    if prefer_enhancers_and_promoters and "ccre_primary" in var_df.columns:
        active_mask &= var_df["ccre_primary"].isin(DEFAULT_ENHANCER_PROMOTER_CLASSES).to_numpy()

    active_df = var_df.loc[active_mask].copy().reset_index(drop=True)
    if len(active_df) == 0:
        raise ValueError(f"No active ENCODE cCREs pass min_cell_frac={min_cell_frac}.")

    active_open_frac = open_fraction[active_mask]
    active_df["open_frac"] = active_open_frac
    active_df["bern_var"] = active_open_frac * (1.0 - active_open_frac)

    effective_margin = min(max(0, int(edge_margin)), window_length // 8)
    bin_span = window_length - 2 * effective_margin
    bin_indices = active_df["start"].to_numpy(dtype=np.int64) // bin_span
    # Require the entire cCRE to fit inside its bin so each chosen bin packs into <= 1 AG2 window.
    fits_in_bin = active_df["end"].to_numpy(dtype=np.int64) <= (bin_indices + 1) * bin_span
    active_df = active_df.loc[fits_in_bin].copy().reset_index(drop=True)
    bin_indices = bin_indices[fits_in_bin]
    active_df["_bin_id"] = active_df["chrom"].astype(str) + ":" + bin_indices.astype(str)

    bin_summary = (
        active_df.groupby("_bin_id", sort=False)
        .agg(n_ccres=("peak_id", "count"), total_var=("bern_var", "sum"))
        .reset_index()
    )
    dense_bins = bin_summary[bin_summary["n_ccres"] >= min_ccres_per_window]
    if len(dense_bins) >= max_windows:
        bin_summary = dense_bins

    top_bin_ids = bin_summary.nlargest(max_windows, "total_var")["_bin_id"].tolist()
    chosen_df = active_df[active_df["_bin_id"].isin(top_bin_ids)].copy()

    if max_ccres_per_window is not None:
        chosen_df = (
            chosen_df.sort_values("bern_var", ascending=False)
            .groupby("_bin_id", group_keys=False)
            .head(max_ccres_per_window)
        )

    return _enforce_max_windows(
        chosen_df.drop(columns=["_bin_id"]),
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
    """Select `<= max_windows` 1-Mb windows enriched for ATAC-differentially-accessible cCREs.

    Clusters the measured ATAC manifold alone (zero RNA leakage), filters cCREs using
    per-cluster open fraction (`min_cluster_open_frac`) so rare cell-type enhancers survive,
    scores each cCRE by its binary between-cluster variance ratio (`da_eta_sq`), and packs
    the highest-signal genome-wide windows strictly within `max_windows`.
    """
    import scanpy as sc

    from rna2atac.denoise import compute_atac_lsi_embedding

    lsi_source = lsi_source_atac if lsi_source_atac is not None else atac_ccre
    if lsi_source.n_obs != atac_ccre.n_obs or not np.array_equal(
        lsi_source.obs_names.to_numpy(), atac_ccre.obs_names.to_numpy()
    ):
        lsi_source = lsi_source[atac_ccre.obs_names].copy()

    # Step 1: Unsupervised ATAC-only LSI + Leiden clustering to discover chromatin states.
    atac_lsi = compute_atac_lsi_embedding(
        lsi_source, n_components=25, drop_first_component=True, seed=seed
    )
    clustering_holder = ad.AnnData(
        X=np.zeros((lsi_source.n_obs, 1), dtype=np.float32),
        obs=as_dataframe(lsi_source.obs).copy(),
    )
    clustering_holder.obsm["X_lsi"] = atac_lsi
    sc.pp.neighbors(clustering_holder, n_neighbors=15, use_rep="X_lsi", random_state=seed)
    sc.tl.leiden(
        clustering_holder,
        resolution=atac_cluster_resolution,
        key_added="_atac_cluster",
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=seed,
    )
    atac_clusters = clustering_holder.obs["_atac_cluster"].astype(str).to_numpy()
    unique_clusters = np.unique(atac_clusters)

    # Step 2: Candidate filtering by global activity floor and ENCODE cCRE class.
    ccre_csr = as_csr_matrix(atac_ccre.X, dtype=np.float32)
    n_cells = max(1, atac_ccre.n_obs)
    global_open_frac = np.asarray((ccre_csr > 0).sum(axis=0)).ravel() / n_cells
    active_mask = global_open_frac >= min_cell_frac

    var_df = as_dataframe(atac_ccre.var).copy().reset_index(drop=True)
    if ccre_classes and "ccre_primary" in var_df.columns:
        active_mask &= var_df["ccre_primary"].isin(set(ccre_classes)).to_numpy()

    candidate_cols = np.flatnonzero(active_mask)
    if candidate_cols.size == 0:
        raise ValueError(
            f"No active cCREs match classes={ccre_classes!r} and min_cell_frac={min_cell_frac}."
        )

    # Step 3: Binary between-cluster variance ratio (eta^2 = Var_between / Var_total).
    binary_accessibility = (ccre_csr[:, candidate_cols] > 0).astype(np.float32)
    grand_mean = np.asarray(binary_accessibility.mean(axis=0)).ravel().astype(np.float64)
    total_variance = np.maximum(grand_mean * (1.0 - grand_mean), 1e-6)

    between_variance = np.zeros_like(grand_mean)
    max_cluster_open = np.zeros_like(grand_mean)
    for cluster_id in unique_clusters:
        cluster_cell_indices = np.flatnonzero(atac_clusters == cluster_id)
        cluster_mean = (
            np.asarray(binary_accessibility[cluster_cell_indices].mean(axis=0))
            .ravel()
            .astype(np.float64)
        )
        cluster_weight = len(cluster_cell_indices) / n_cells
        between_variance += cluster_weight * (cluster_mean - grand_mean) ** 2
        max_cluster_open = np.maximum(max_cluster_open, cluster_mean)

    da_eta_sq = between_variance / total_variance

    # Retain cCREs open in >= min_cluster_open_frac of at least one ATAC cluster.
    passes_cluster_floor = max_cluster_open >= min_cluster_open_frac
    if np.any(passes_cluster_floor):
        candidate_cols = candidate_cols[passes_cluster_floor]
        da_eta_sq = da_eta_sq[passes_cluster_floor]
        max_cluster_open = max_cluster_open[passes_cluster_floor]

    active_df = var_df.iloc[candidate_cols].copy().reset_index(drop=True)
    active_df["open_frac"] = global_open_frac[candidate_cols]
    active_df["max_cluster_open_frac"] = max_cluster_open
    active_df["da_eta_sq"] = da_eta_sq

    # Step 4: Bin into non-overlapping usable-span bins and rank by top-cCRE DA signal.
    effective_margin = min(max(0, int(edge_margin)), window_length // 8)
    bin_span = window_length - 2 * effective_margin
    bin_indices = active_df["start"].to_numpy(dtype=np.int64) // bin_span
    fits_in_bin = active_df["end"].to_numpy(dtype=np.int64) <= (bin_indices + 1) * bin_span
    active_df = active_df.loc[fits_in_bin].copy().reset_index(drop=True)
    bin_indices = bin_indices[fits_in_bin]
    active_df["_bin_id"] = active_df["chrom"].astype(str) + ":" + bin_indices.astype(str)

    bin_summary = (
        active_df.sort_values("da_eta_sq", ascending=False)
        .groupby("_bin_id", sort=False)
        .apply(
            lambda group: pd.Series(
                {
                    "n_ccres": len(group),
                    "da_sum": float(
                        group["da_eta_sq"].head(max_ccres_per_window or len(group)).sum()
                    ),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    dense_bins = bin_summary[bin_summary["n_ccres"] >= min_ccres_per_window]
    if len(dense_bins) >= max_windows:
        bin_summary = dense_bins

    top_bin_ids = bin_summary.nlargest(max_windows, "da_sum")["_bin_id"].tolist()
    chosen_df = active_df[active_df["_bin_id"].isin(top_bin_ids)].copy()
    if max_ccres_per_window is not None:
        chosen_df = (
            chosen_df.sort_values("da_eta_sq", ascending=False)
            .groupby("_bin_id", group_keys=False)
            .head(max_ccres_per_window)
        )

    return _enforce_max_windows(
        chosen_df.drop(columns=["_bin_id"]),
        score_col="da_eta_sq",
        max_windows=max_windows,
        window_length=window_length,
        edge_margin=edge_margin,
    )


def select_unbiased_ccres(
    ccres_df: pd.DataFrame,
    *,
    chroms: Sequence[str] = ("chr22",),
    ccre_classes: Sequence[str] | None = None,
    max_windows: int | None = None,
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
    sampling: Literal["evenly_spaced", "random"] = "evenly_spaced",
    seed: int = 42,
) -> pd.DataFrame:
    """Select an unbiased set of ENCODE cCREs (both open and closed) with zero ATAC filtering.

    Designed for benchmarking open-vs-closed chromatin recovery: retains every ENCODE cCRE
    inside the selected chromosome(s) or 1-Mb windows regardless of whether any ATAC peak was
    called there.

    Args:
        ccres_df: Full ENCODE cCRE DataFrame returned by `load_encode_ccres`.
        chroms: Chromosomes to include (default `("chr22",)` — ~40 1-Mb windows covering all
            ~43k ENCODE4 cCREs on chr22).
        ccre_classes: Optional subset of `ccre_primary` classes to retain (`None` keeps all
            classes already present in `ccres_df`).
        max_windows: Optional cap on the number of 1-Mb AG2 windows (`None` keeps every
            window covering `chroms`).
        window_length: AlphaGenome 2 genomic interval length (bp).
        edge_margin: Flanking buffer reserved near window boundaries when packing.
        sampling: How to subsample windows when `max_windows` is smaller than total windows
            (`"evenly_spaced"` along the chromosome(s) or `"random"`).
        seed: Random generator seed used when `sampling="random"`.

    Returns:
        Sorted `DataFrame` of unbiased ENCODE cCREs ready for `RNA2ATAC`.

    Raises:
        ValueError: If no cCREs match `chroms`/`ccre_classes` or `sampling` is unsupported.
    """
    selected = ccres_df[ccres_df["chrom"].isin(set(chroms))].copy()
    if ccre_classes is not None and "ccre_primary" in selected.columns:
        selected = selected[selected["ccre_primary"].isin(set(ccre_classes))].copy()
    selected = selected.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
    if len(selected) == 0:
        raise ValueError(
            f"No ENCODE cCREs found for chroms={tuple(chroms)!r}, ccre_classes={ccre_classes!r}."
        )

    if max_windows is None:
        return selected

    packed = pack_peaks_into_intervals(
        selected, window_length=window_length, edge_margin=edge_margin
    )
    if len(packed) <= max_windows:
        return selected

    if sampling == "evenly_spaced":
        chosen_win_idx = np.linspace(0, len(packed) - 1, int(max_windows), dtype=int)
    elif sampling == "random":
        rng = np.random.default_rng(seed)
        chosen_win_idx = np.sort(rng.choice(len(packed), size=int(max_windows), replace=False))
    else:
        raise ValueError(f"Unsupported sampling={sampling!r}; use 'evenly_spaced' or 'random'.")

    kept_rows = sorted(
        {idx for win_idx in chosen_win_idx for idx in packed[int(win_idx)].peak_indices}
    )
    return selected.iloc[kept_rows].sort_values(["chrom", "start", "end"]).reset_index(drop=True)


def annotate_ccre_peak_overlaps(
    ccres_df: pd.DataFrame,
    called_peaks: ad.AnnData | pd.DataFrame,
    *,
    min_overlap_bp: int = 50,
) -> pd.DataFrame:
    """Annotate every ENCODE cCRE with whether it overlaps any called ATAC peak (`O(N log M)`).

    Args:
        ccres_df: Target ENCODE cCRE DataFrame containing `chrom`, `start`, `end`.
        called_peaks: Either a peak-level scATAC `AnnData` (reads `.var`) or a peak `DataFrame`
            with `chrom`, `start`, `end` columns.
        min_overlap_bp: Minimum base-pair overlap required to count a cCRE as overlapping a
            called peak.

    Returns:
        Copy of `ccres_df` with added columns:
          - `overlaps_called_peak` (`bool`)
          - `max_overlap_bp` (`int64`)
    """
    peaks_df = (
        as_dataframe(called_peaks.var) if isinstance(called_peaks, ad.AnnData) else called_peaks
    )
    for required_col in ("chrom", "start", "end"):
        if required_col not in peaks_df.columns:
            raise ValueError(f"`called_peaks` must contain column {required_col!r}.")

    ccres_out = ccres_df.copy().reset_index(drop=True)
    overlaps_flag = np.zeros(len(ccres_out), dtype=bool)
    max_overlap = np.zeros(len(ccres_out), dtype=np.int64)

    peaks_by_chrom = {
        str(chrom): grp
        for chrom, grp in peaks_df.reset_index(drop=True).groupby("chrom", sort=False)
    }

    for chrom_name, ccre_group in ccres_out.groupby("chrom", sort=False):
        peak_group = peaks_by_chrom.get(str(chrom_name))
        if peak_group is None or len(peak_group) == 0:
            continue

        peak_order = np.argsort(peak_group["start"].to_numpy(dtype=np.int64))
        peak_starts = peak_group["start"].to_numpy(dtype=np.int64)[peak_order]
        peak_ends = peak_group["end"].to_numpy(dtype=np.int64)[peak_order]
        max_peak_width = int(np.max(peak_ends - peak_starts))

        ccre_indices = ccre_group.index.to_numpy(dtype=np.int64)
        ccre_starts = ccre_group["start"].to_numpy(dtype=np.int64)
        ccre_ends = ccre_group["end"].to_numpy(dtype=np.int64)

        left_bounds = np.searchsorted(peak_starts, ccre_starts - max_peak_width, side="left")
        right_bounds = np.searchsorted(peak_starts, ccre_ends, side="left")

        for local_idx in range(len(ccre_indices)):
            left = int(left_bounds[local_idx])
            right = int(right_bounds[local_idx])
            if left >= right:
                continue
            ov = np.minimum(int(ccre_ends[local_idx]), peak_ends[left:right]) - np.maximum(
                int(ccre_starts[local_idx]), peak_starts[left:right]
            )
            best_ov = int(np.max(ov)) if ov.size > 0 else 0
            if best_ov > 0:
                row_pos = int(ccre_indices[local_idx])
                max_overlap[row_pos] = best_ov
                overlaps_flag[row_pos] = best_ov >= min_overlap_bp

    ccres_out["overlaps_called_peak"] = overlaps_flag
    ccres_out["max_overlap_bp"] = max_overlap
    return ccres_out
