"""Peak coordinate parsing and greedy genomic interval packing for AlphaGenome 2."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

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

SUPPORTED_WINDOW_LENGTHS: tuple[int, ...] = tuple(
    sorted(dna_client.SUPPORTED_SEQUENCE_LENGTHS.values())
)

_PEAK_RE = re.compile(r"^(?:([A-Za-z0-9_.]+):(\d+)-(\d+)|(chr[\w]+)[-_](\d+)[-_](\d+))$")


@dataclass(frozen=True)
class PackedWindow:
    """An AlphaGenome-sized genomic interval covering a subset of target peaks."""

    window_id: str
    interval: genome.Interval
    peak_indices: tuple[int, ...]

    @property
    def n_peaks(self) -> int:
        return len(self.peak_indices)


def parse_peaks(peaks: pd.DataFrame | Sequence[str] | Path | str) -> pd.DataFrame:
    """Parse target peaks into a standardized DataFrame (`peak_id`, `chrom`, `start`, `end`).

    Accepts:
      - DataFrame with `chrom` (or `chr`/`chromosome`), `start`, `end` columns
      - Path to a BED / TSV file (first 3 columns: chrom, start, end)
      - Sequence of peak strings such as `"chr1:1000-1500"` or `"chr1-1000-1500"`
    """
    if isinstance(peaks, (str, Path)):
        path = Path(peaks)
        df = pd.read_csv(path, sep="\t", comment="#", header=None)
        if df.shape[1] < 3:
            raise ValueError(f"BED file {path} must have at least 3 tab-separated columns.")
        # Detect header row if second column isn't numeric.
        try:
            int(df.iloc[0, 1])
            has_header = False
        except (ValueError, TypeError):
            has_header = True
        if has_header:
            df = pd.read_csv(path, sep="\t", comment="#")
        else:
            extra_cols = [f"col_{i}" for i in range(3, df.shape[1])]
            df.columns = ["chrom", "start", "end", *extra_cols]
        peaks = df

    if isinstance(peaks, pd.DataFrame):
        df = peaks.copy()
        col_map = {c.lower(): c for c in df.columns}
        chrom_col = col_map.get("chrom") or col_map.get("chr") or col_map.get("chromosome")
        start_col = col_map.get("start")
        end_col = col_map.get("end")
        if not (chrom_col and start_col and end_col):
            raise ValueError(
                "Peak DataFrame must contain `chrom` (or `chr`/`chromosome`), `start`, and `end`."
            )
        out = df.rename(columns={chrom_col: "chrom", start_col: "start", end_col: "end"})
        out["chrom"] = out["chrom"].astype(str)
        out["start"] = out["start"].astype(int)
        out["end"] = out["end"].astype(int)
        if "peak_id" not in out.columns:
            out["peak_id"] = [
                f"{c}:{s}-{e}" for c, s, e in zip(out["chrom"], out["start"], out["end"])
            ]
        return out.reset_index(drop=True)

    # Sequence of strings like "chr1:1000-1500" or "chr1-1000-1500"
    rows = []
    for raw in peaks:
        m = _PEAK_RE.match(str(raw).strip())
        if not m:
            raise ValueError(
                f"Could not parse peak string {raw!r}; expected format 'chr1:start-end' or 'chr1-start-end'."
            )
        if m.group(1) is not None:
            chrom, start_s, end_s = m.group(1), m.group(2), m.group(3)
        else:
            chrom, start_s, end_s = m.group(4), m.group(5), m.group(6)
        start, end = int(start_s), int(end_s)
        rows.append({"peak_id": f"{chrom}:{start}-{end}", "chrom": chrom, "start": start, "end": end})
    return pd.DataFrame(rows)


def _clamp_window(chrom: str, start: int, window_length: int) -> tuple[int, int]:
    """Clamp a window of exact width `window_length` to valid chromosome bounds."""
    chrom_len = GRCH38_CHROM_LENGTHS.get(chrom)
    start = max(0, int(start))
    end = start + window_length
    if chrom_len is not None and end > chrom_len:
        end = chrom_len
        start = max(0, end - window_length)
    return start, end


def pack_peaks_into_intervals(
    peaks_df: pd.DataFrame,
    *,
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
) -> list[PackedWindow]:
    """Greedily cover all target peaks using the minimum number of AG2 windows.

    Args:
      peaks_df: DataFrame with `chrom`, `start`, `end` columns (0-based half-open).
      window_length: Must be one of AlphaGenome 2's supported sequence lengths
        (16384, 131072, 524288, or 1048576 bp).
      edge_margin: Minimum buffer (bp) kept from window boundaries when placing
        windows so peaks retain flanking sequence context. Automatically capped
        at `window_length // 8` to keep usable span large.

    Returns:
      List of `PackedWindow` objects covering every peak in `peaks_df` exactly once.
    """
    if window_length not in SUPPORTED_WINDOW_LENGTHS:
        raise ValueError(
            f"Unsupported window_length={window_length}. "
            f"Must be one of {SUPPORTED_WINDOW_LENGTHS}."
        )

    eff_margin = min(max(0, int(edge_margin)), window_length // 8)
    usable_span = window_length - 2 * eff_margin

    windows: list[PackedWindow] = []
    win_counter = 0

    for chrom, group in peaks_df.groupby("chrom", sort=True):
        chrom_str = str(chrom)
        ordered = group.sort_values(["start", "end"])
        orig_indices = ordered.index.to_numpy()
        starts = ordered["start"].to_numpy(dtype=np.int64)
        ends = ordered["end"].to_numpy(dtype=np.int64)

        n = len(orig_indices)
        i = 0
        while i < n:
            first_start = int(starts[i])
            first_end = int(ends[i])
            if (first_end - first_start) > window_length:
                raise ValueError(
                    f"Peak {chrom_str}:{first_start}-{first_end} exceeds window_length={window_length}."
                )

            # Collect maximal contiguous run of peaks fitting within `usable_span`.
            j = i + 1
            max_end = first_end
            while j < n and (max(max_end, int(ends[j])) - first_start) <= usable_span:
                max_end = max(max_end, int(ends[j]))
                j += 1

            # Center the AG2 window around the span of covered peaks for balanced flanking context.
            span_mid = (first_start + max_end) // 2
            win_start, win_end = _clamp_window(
                chrom_str, span_mid - window_length // 2, window_length
            )

            # Safety check in case clamping shifted peaks out of bounds.
            covered: list[int] = []
            k = i
            while k < j:
                if starts[k] >= win_start and ends[k] <= win_end:
                    covered.append(int(orig_indices[k]))
                    k += 1
                else:
                    break
            if not covered:
                # Fallback: place window directly starting at first_start - eff_margin.
                win_start, win_end = _clamp_window(
                    chrom_str, first_start - eff_margin, window_length
                )
                k = i
                while k < n and starts[k] >= win_start and ends[k] <= win_end:
                    covered.append(int(orig_indices[k]))
                    k += 1

            interval = genome.Interval(chromosome=chrom_str, start=win_start, end=win_end)
            windows.append(
                PackedWindow(
                    window_id=f"win_{win_counter:04d}_{chrom_str}_{win_start}_{win_end}",
                    interval=interval,
                    peak_indices=tuple(covered),
                )
            )
            win_counter += 1
            i = k

    return windows


def estimate_api_budget(n_metacells: int, windows: Iterable[PackedWindow]) -> dict[str, int | float]:
    """Return summary statistics on AlphaGenome 2 API call budget."""
    win_list = list(windows)
    n_windows = len(win_list)
    n_peaks = sum(w.n_peaks for w in win_list)
    total_calls = n_metacells * n_windows
    return {
        "n_metacells": n_metacells,
        "n_windows": n_windows,
        "n_peaks": n_peaks,
        "avg_peaks_per_window": round(n_peaks / n_windows, 2) if n_windows else 0.0,
        "total_api_calls": total_calls,
    }
