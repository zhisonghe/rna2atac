"""Peak coordinate parsing and greedy genomic interval packing for AlphaGenome 2."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client

# Human GRCh38 primary chromosome lengths (bp).
GRCH38_CHROM_LENGTHS: dict[str, int] = {
    "chr1": 248_956_422,
    "chr2": 242_193_529,
    "chr3": 198_295_559,
    "chr4": 190_214_555,
    "chr5": 181_538_259,
    "chr6": 170_805_979,
    "chr7": 159_345_973,
    "chr8": 145_138_636,
    "chr9": 138_394_717,
    "chr10": 133_797_422,
    "chr11": 135_086_622,
    "chr12": 133_275_309,
    "chr13": 114_364_328,
    "chr14": 107_043_718,
    "chr15": 101_991_189,
    "chr16": 90_338_345,
    "chr17": 83_257_441,
    "chr18": 80_373_285,
    "chr19": 58_617_616,
    "chr20": 64_444_167,
    "chr21": 46_709_983,
    "chr22": 50_818_468,
    "chrX": 156_040_895,
    "chrY": 57_227_415,
}

# Mitochondrial contig lengths (rejected by 16kb-1Mb window packing rather than silently unclamped).
_GRCH38_MITO_LENGTHS: dict[str, int] = {
    "chrM": 16_569,
    "MT": 16_569,
}

SUPPORTED_WINDOW_LENGTHS: tuple[int, ...] = tuple(
    sorted(dna_client.SUPPORTED_SEQUENCE_LENGTHS.values())
)

# Consistent coordinate formats: "chr1:100-200", "chr1-100-200", or "chr1_100_200".
_PEAK_COORD_PATTERN = re.compile(
    r"^(?:([A-Za-z0-9_.]+):(\d+)-(\d+)|([A-Za-z0-9_.]+)-(\d+)-(\d+)|([A-Za-z0-9_.]+)_(\d+)_(\d+))$"
)


@dataclass(frozen=True)
class PackedWindow:
    """An AlphaGenome-sized genomic interval covering a subset of target peaks.

    Attributes:
        window_id: Human-readable window label (`win_0000_chr1_start_end`).
        interval: Exact `alphagenome.data.genome.Interval` passed to AG2.
        peak_indices: Tuple of positional indices (`0..len(peaks_df)-1`) contained in `interval`.
    """

    window_id: str
    interval: genome.Interval
    peak_indices: tuple[int, ...]

    @property
    def n_peaks(self) -> int:
        """Number of target peaks covered by this window."""
        return len(self.peak_indices)


def _empty_peaks_dataframe() -> pd.DataFrame:
    """Return an empty peak DataFrame with canonical column names and dtypes."""
    return pd.DataFrame(
        {
            "peak_id": pd.Series(dtype="object"),
            "chrom": pd.Series(dtype="object"),
            "start": pd.Series(dtype="int64"),
            "end": pd.Series(dtype="int64"),
        }
    )


def _validate_and_deduplicate_peaks(
    peaks_df: pd.DataFrame, *, deduplicate: bool = True
) -> pd.DataFrame:
    """Ensure valid 0-based half-open intervals (`0 <= start < end`) and unique `peak_id`s."""
    if len(peaks_df) == 0:
        return peaks_df.reset_index(drop=True)

    starts = peaks_df["start"].to_numpy(dtype=np.int64)
    ends = peaks_df["end"].to_numpy(dtype=np.int64)
    if np.any(starts < 0):
        raise ValueError("Peak `start` coordinates must be >= 0.")
    if np.any(ends <= starts):
        raise ValueError("Peak `end` coordinates must be strictly greater than `start`.")

    if deduplicate and peaks_df["peak_id"].duplicated().any():
        n_duplicates = int(peaks_df["peak_id"].duplicated().sum())
        warnings.warn(
            f"Detected {n_duplicates} duplicate peak_id entries; deduplicating by keeping first occurrence.",
            UserWarning,
            stacklevel=3,
        )
        peaks_df = peaks_df.drop_duplicates(subset=["peak_id"], keep="first")

    return peaks_df.reset_index(drop=True)


def parse_peaks(
    peaks: pd.DataFrame | Sequence[str] | Path | str,
    *,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Parse target peaks into a standardized DataFrame (`peak_id`, `chrom`, `start`, `end`).

    Args:
        peaks: One of:
            - A `DataFrame` with `chrom` (or `chr`/`chromosome`), `start`, and `end` columns.
            - A path to a BED/TSV file (skips `#` comments and UCSC `track`/`browser` headers).
            - A single coordinate string (`"chr1:1000-1500"`) or sequence of coordinate strings
              (`"chr1:1000-1500"`, `"chr1-1000-1500"`, or `"chr1_1000_1500"`).
        deduplicate: Drop duplicate `peak_id` entries keeping first occurrence (default `True`).

    Returns:
        Validated `DataFrame` with at least `peak_id`, `chrom`, `start`, `end` columns.

    Raises:
        ValueError: If columns are missing, strings cannot be parsed, or coordinates are invalid.
    """
    if isinstance(peaks, str) and _PEAK_COORD_PATTERN.match(peaks.strip()):
        bed_candidate = Path(peaks)
        if not bed_candidate.exists():
            peaks = [peaks]

    if isinstance(peaks, (str, Path)):
        bed_path = Path(peaks)
        data_lines: list[str] = []
        with bed_path.open(encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if (
                    not stripped
                    or stripped.startswith("#")
                    or stripped.startswith("track ")
                    or stripped.startswith("browser ")
                ):
                    continue
                data_lines.append(stripped)

        if not data_lines:
            return _empty_peaks_dataframe()

        first_fields = data_lines[0].split("\t")
        if len(first_fields) < 3:
            raise ValueError(f"BED file {bed_path} must have at least 3 tab-separated columns.")

        # Detect whether row 0 is a header by testing if column 1 parses as an integer start coord.
        try:
            int(first_fields[1])
            has_header = False
        except (ValueError, TypeError):
            has_header = True

        if has_header:
            body_rows = [line.split("\t") for line in data_lines[1:]]
            if not body_rows:
                return _empty_peaks_dataframe()
            peaks = pd.DataFrame(body_rows, columns=first_fields)
        else:
            body_rows = [line.split("\t") for line in data_lines]
            extra_col_names = [f"col_{idx}" for idx in range(3, len(body_rows[0]))]
            peaks = pd.DataFrame(body_rows, columns=["chrom", "start", "end", *extra_col_names])

    if isinstance(peaks, pd.DataFrame):
        if len(peaks) == 0:
            return _empty_peaks_dataframe()
        peaks_frame = peaks.copy()
        lowercase_cols = {col.lower(): col for col in peaks_frame.columns}
        chrom_col = (
            lowercase_cols.get("chrom")
            or lowercase_cols.get("chr")
            or lowercase_cols.get("chromosome")
        )
        start_col = lowercase_cols.get("start")
        end_col = lowercase_cols.get("end")
        if not (chrom_col and start_col and end_col):
            raise ValueError(
                "Peak DataFrame must contain `chrom` (or `chr`/`chromosome`), `start`, and `end`."
            )

        standardized = peaks_frame.rename(
            columns={chrom_col: "chrom", start_col: "start", end_col: "end"}
        )
        standardized["chrom"] = standardized["chrom"].astype(str)
        standardized["start"] = standardized["start"].astype(np.int64)
        standardized["end"] = standardized["end"].astype(np.int64)
        if "peak_id" not in standardized.columns:
            standardized["peak_id"] = [
                f"{chrom}:{start}-{end}"
                for chrom, start, end in zip(
                    standardized["chrom"], standardized["start"], standardized["end"], strict=True
                )
            ]
        return _validate_and_deduplicate_peaks(standardized, deduplicate=deduplicate)

    peak_strings = list(peaks)
    if not peak_strings:
        return _empty_peaks_dataframe()

    parsed_rows: list[dict[str, str | int]] = []
    for raw_peak in peak_strings:
        match = _PEAK_COORD_PATTERN.match(str(raw_peak).strip())
        if not match:
            raise ValueError(
                f"Could not parse peak string {raw_peak!r}; expected format "
                "'chr1:start-end', 'chr1-start-end', or 'chr1_start_end'."
            )
        if match.group(1) is not None:
            chrom, start_str, end_str = match.group(1), match.group(2), match.group(3)
        elif match.group(4) is not None:
            chrom, start_str, end_str = match.group(4), match.group(5), match.group(6)
        else:
            chrom, start_str, end_str = match.group(7), match.group(8), match.group(9)
        start, end = int(start_str), int(end_str)
        parsed_rows.append(
            {"peak_id": f"{chrom}:{start}-{end}", "chrom": chrom, "start": start, "end": end}
        )
    return _validate_and_deduplicate_peaks(pd.DataFrame(parsed_rows), deduplicate=deduplicate)


def _clamp_window_to_chrom(chrom: str, desired_start: int, window_length: int) -> tuple[int, int]:
    """Clamp a fixed-width genomic window to valid `[0, chrom_length]` GRCh38 bounds."""
    chrom_length = GRCH38_CHROM_LENGTHS.get(chrom)
    if chrom_length is None:
        chrom_length = _GRCH38_MITO_LENGTHS.get(chrom)
    if chrom_length is not None and chrom_length < window_length:
        raise ValueError(
            f"Chromosome {chrom!r} length ({chrom_length}) is smaller than window_length={window_length}."
        )
    win_start = max(0, int(desired_start))
    win_end = win_start + window_length
    if chrom_length is not None and win_end > chrom_length:
        win_end = chrom_length
        win_start = max(0, win_end - window_length)
    return win_start, win_end


def pack_peaks_into_intervals(
    peaks_df: pd.DataFrame,
    *,
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
    allow_unknown_chroms: bool = False,
) -> list[PackedWindow]:
    """Greedily cover all target peaks using the minimum number of AG2 sequence windows.

    Stores **positional** indices (`0..len(peaks_df)-1`) in `PackedWindow.peak_indices`
    regardless of `peaks_df.index`.

    Args:
        peaks_df: Standardized peak DataFrame with `chrom`, `start`, and `end` columns.
        window_length: Supported AlphaGenome 2 window length (`16384`, `131072`, `524288`,
            or `1048576` bp).
        edge_margin: Flanking sequence buffer (bp) reserved near window boundaries so
            peaks retain balanced cis-regulatory context (capped at `window_length // 8`).

    Returns:
        List of `PackedWindow` instances covering every peak in `peaks_df` exactly once.

    Raises:
        ValueError: If `window_length` is unsupported or any peak has invalid/out-of-bounds coords.
    """
    if window_length not in SUPPORTED_WINDOW_LENGTHS:
        raise ValueError(
            f"Unsupported window_length={window_length}. Must be one of {SUPPORTED_WINDOW_LENGTHS}."
        )
    if len(peaks_df) == 0:
        return []

    # Preserve positional row indices 0..N-1 so filtered/custom-index DataFrames never misalign.
    working_df = peaks_df[["chrom", "start", "end"]].copy().reset_index(drop=True)
    working_df["_positional_idx"] = np.arange(len(working_df), dtype=np.int64)

    all_starts = working_df["start"].to_numpy(dtype=np.int64)
    all_ends = working_df["end"].to_numpy(dtype=np.int64)
    if np.any(all_starts < 0) or np.any(all_ends <= all_starts):
        raise ValueError("All peaks must satisfy 0 <= start < end.")

    for chrom_name, chrom_group in working_df.groupby("chrom", sort=False):
        chrom_str = str(chrom_name)
        chrom_len = GRCH38_CHROM_LENGTHS.get(chrom_str, _GRCH38_MITO_LENGTHS.get(chrom_str))
        if chrom_len is None and not allow_unknown_chroms:
            raise ValueError(
                f"Unsupported chromosome {chrom_str!r} outside GRCh38 primary chromosomes "
                "(chr1-chr22, chrX, chrY). Filter non-primary contigs or pass "
                "`allow_unknown_chroms=True`."
            )
        if chrom_len is not None and int(chrom_group["end"].max()) > chrom_len:
            raise ValueError(
                f"Peak on {chrom_name!r} has end={int(chrom_group['end'].max())} "
                f"exceeding GRCh38 length {chrom_len}."
            )

    effective_margin = min(max(0, int(edge_margin)), window_length // 8)
    usable_span = window_length - 2 * effective_margin

    packed_windows: list[PackedWindow] = []
    window_counter = 0

    for chrom_name, chrom_group in working_df.groupby("chrom", sort=True):
        chrom_str = str(chrom_name)
        sorted_group = chrom_group.sort_values(["start", "end"])
        pos_indices = sorted_group["_positional_idx"].to_numpy(dtype=np.int64)
        starts = sorted_group["start"].to_numpy(dtype=np.int64)
        ends = sorted_group["end"].to_numpy(dtype=np.int64)

        n_chrom_peaks = len(pos_indices)
        start_cursor = 0
        while start_cursor < n_chrom_peaks:
            first_start = int(starts[start_cursor])
            first_end = int(ends[start_cursor])
            if (first_end - first_start) > window_length:
                raise ValueError(
                    f"Peak {chrom_str}:{first_start}-{first_end} exceeds window_length={window_length}."
                )

            # Greedily extend the cluster of peaks while total span fits inside `usable_span`.
            end_cursor = start_cursor + 1
            cluster_max_end = first_end
            while (
                end_cursor < n_chrom_peaks
                and (max(cluster_max_end, int(ends[end_cursor])) - first_start) <= usable_span
            ):
                cluster_max_end = max(cluster_max_end, int(ends[end_cursor]))
                end_cursor += 1

            # Center the AG2 window around the peak cluster for balanced upstream/downstream context.
            cluster_midpoint = (first_start + cluster_max_end) // 2
            win_start, win_end = _clamp_window_to_chrom(
                chrom_str, cluster_midpoint - window_length // 2, window_length
            )

            covered_indices: list[int] = []
            scan_cursor = start_cursor
            while scan_cursor < end_cursor:
                if starts[scan_cursor] >= win_start and ends[scan_cursor] <= win_end:
                    covered_indices.append(int(pos_indices[scan_cursor]))
                    scan_cursor += 1
                else:
                    break

            if not covered_indices:
                # Fallback if chromosome clamping shifted the first peak out of bounds.
                margin_shift = (
                    effective_margin
                    if (first_end - first_start) <= (window_length - effective_margin)
                    else 0
                )
                win_start, win_end = _clamp_window_to_chrom(
                    chrom_str, first_start - margin_shift, window_length
                )
                scan_cursor = start_cursor
                while (
                    scan_cursor < n_chrom_peaks
                    and starts[scan_cursor] >= win_start
                    and ends[scan_cursor] <= win_end
                ):
                    covered_indices.append(int(pos_indices[scan_cursor]))
                    scan_cursor += 1

            if not covered_indices:
                raise ValueError(
                    f"Failed to pack peak {chrom_str}:{first_start}-{first_end} "
                    f"into window_length={window_length}."
                )

            interval = genome.Interval(chromosome=chrom_str, start=win_start, end=win_end)
            packed_windows.append(
                PackedWindow(
                    window_id=f"win_{window_counter:04d}_{chrom_str}_{win_start}_{win_end}",
                    interval=interval,
                    peak_indices=tuple(covered_indices),
                )
            )
            window_counter += 1
            start_cursor = scan_cursor

    return packed_windows


def estimate_api_budget(
    n_metacells: int,
    windows: Iterable[PackedWindow],
) -> dict[str, int | float]:
    """Summarize total AlphaGenome 2 API call budget for a set of metacells and packed windows."""
    window_list = list(windows)
    n_windows = len(window_list)
    n_peaks = sum(window.n_peaks for window in window_list)
    return {
        "n_metacells": n_metacells,
        "n_windows": n_windows,
        "n_peaks": n_peaks,
        "avg_peaks_per_window": round(n_peaks / n_windows, 2) if n_windows else 0.0,
        "total_api_calls": n_metacells * n_windows,
    }
