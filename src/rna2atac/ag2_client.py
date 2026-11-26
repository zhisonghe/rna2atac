"""AlphaGenome 2 SC_ATAC predictor (live API + realistic offline mock) with multi-channel caching."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import anndata as ad
import dotenv
import numpy as np
import pandas as pd
from alphagenome.data import genome, track_data
from alphagenome.models.v2 import dna_client, gene_counts_condition
from tqdm.auto import tqdm

ProtocolChoice = Literal[
    "10x_scatac",
    "10x_scatac_cellranger",
    "10x_scatac_bowtie2",
    "10x_scatac_all",
    "share_seq",
    "easy_sci_atac",
    "sci_atac",
    "mean_all",
]
PeakAggMethod = Literal["mean", "sum", "max"]


@dataclass
class MetacellPredictionResult:
    """Raw multi-channel metacell x peak SC_ATAC predictions from AlphaGenome 2.

    Stores all 5 AG2 SC_ATAC channels (`all_channel_scores`: shape K x P x C) alongside
    `track_metadata`, allowing instant protocol switching in notebooks with zero extra API calls.
    """

    all_channel_scores: np.ndarray  # shape (K, P, C), float32
    track_metadata: pd.DataFrame  # length C
    metacell_names: list[str]
    api_calls_made: int
    cache_hits: int

    def select_protocol(self, protocol: ProtocolChoice | str = "10x_scatac") -> np.ndarray:
        """Collapse multi-channel (K, P, C) scores to a (K, P) matrix for `protocol`."""
        idx = select_sc_atac_track_indices(self.track_metadata, protocol=protocol)
        return self.all_channel_scores[:, :, idx].mean(axis=2).astype(np.float32)


def _row_search_text(metadata: pd.DataFrame) -> list[str]:
    """Build a lowercase searchable string per track row from metadata columns."""
    texts: list[str] = []
    for _, row in metadata.iterrows():
        parts = [str(v) for v in row.values if pd.notna(v)]
        texts.append(" | ".join(parts).lower())
    return texts


def select_sc_atac_track_indices(
    metadata: pd.DataFrame,
    protocol: ProtocolChoice | str = "10x_scatac",
) -> np.ndarray:
    """Select SC_ATAC channel indices matching the requested AlphaGenome 2 protocol.

    Observed live AlphaGenome 2 human `SC_ATAC` channels (5 tracks):
      - `EasySci-ATAC` (`data_source=easy_sci`)
      - `SHARE-seq` (`data_source=cellranger`)
      - `scATAC-seq 10X` (`data_source=bowtie2`)
      - `scATAC-seq 10X` (`data_source=cellranger`)  <-- default for `10x_scatac`
      - `sciATAC-seq` (`data_source=bowtie2`)

    Supported `protocol` values:
      - `"10x_scatac"` / `"10x_scatac_cellranger"`: `scATAC-seq 10X` + `cellranger` (default)
      - `"10x_scatac_bowtie2"`: `scATAC-seq 10X` + `bowtie2`
      - `"10x_scatac_all"`: average of all `scATAC-seq 10X` tracks (cellranger + bowtie2)
      - `"share_seq"`: `SHARE-seq` (joint RNA+ATAC assay channel)
      - `"easy_sci_atac"`: `EasySci-ATAC`
      - `"sci_atac"`: `sciATAC-seq`
      - `"mean_all"`: average across all returned `SC_ATAC` channels
      - `"regex:<pattern>"`: custom case-insensitive regex against track metadata
    """
    n_tracks = len(metadata)
    if n_tracks == 0:
        raise ValueError("SC_ATAC TrackData has 0 tracks.")

    if protocol == "mean_all":
        return np.arange(n_tracks, dtype=np.int64)

    row_texts = _row_search_text(metadata)

    if protocol in ("10x_scatac", "10x_scatac_cellranger"):
        matches = [
            i
            for i, txt in enumerate(row_texts)
            if ("scatac-seq 10x" in txt or "10x" in txt) and ("cellranger" in txt)
        ]
        if not matches:
            matches = [i for i, txt in enumerate(row_texts) if "10x" in txt]
    elif protocol == "10x_scatac_bowtie2":
        matches = [
            i
            for i, txt in enumerate(row_texts)
            if ("scatac-seq 10x" in txt or "10x" in txt) and ("bowtie2" in txt)
        ]
    elif protocol == "10x_scatac_all":
        matches = [i for i, txt in enumerate(row_texts) if "10x" in txt]
    elif protocol == "share_seq":
        matches = [i for i, txt in enumerate(row_texts) if "share-seq" in txt or "share_seq" in txt]
    elif protocol == "easy_sci_atac":
        matches = [i for i, txt in enumerate(row_texts) if "easysci" in txt or "easy_sci" in txt]
    elif protocol == "sci_atac":
        matches = [
            i
            for i, txt in enumerate(row_texts)
            if ("sciatac" in txt) and ("easysci" not in txt)
        ]
    elif isinstance(protocol, str) and protocol.startswith("regex:"):
        pattern = re.compile(protocol[len("regex:") :], flags=re.IGNORECASE)
        matches = [i for i, txt in enumerate(row_texts) if pattern.search(txt)]
    else:
        available = "\n".join(f"  [{i}] {txt}" for i, txt in enumerate(row_texts))
        raise ValueError(
            f"Unsupported protocol={protocol!r}. Note: live AlphaGenome 2 SC_ATAC provides "
            f"5 tracks (`scATAC-seq 10X` cellranger/bowtie2, `SHARE-seq`, `EasySci-ATAC`, "
            f"`sciATAC-seq`) and does not have a separate 10x Multiome channel.\n"
            f"Use '10x_scatac' (default), '10x_scatac_all', '10x_scatac_bowtie2', "
            f"'share_seq', 'easy_sci_atac', 'sci_atac', 'mean_all', or 'regex:<pattern>'.\n"
            f"Available tracks:\n{available}"
        )

    if not matches:
        available = "\n".join(f"  [{i}] {txt}" for i, txt in enumerate(row_texts))
        raise ValueError(
            f"No SC_ATAC tracks matched protocol={protocol!r}. Available tracks:\n{available}"
        )
    return np.asarray(matches, dtype=np.int64)


def pool_all_channels_over_peaks(
    sc_atac_track: track_data.TrackData,
    peaks_df: pd.DataFrame,
    peak_indices: Sequence[int],
    *,
    agg: PeakAggMethod = "mean",
) -> np.ndarray:
    """Aggregate predicted SC_ATAC signal over each peak for ALL protocol channels.

    Returns array of shape `(len(peak_indices), n_channels)` (float32).
    Indexes directly in track bin coordinates so arbitrary peak widths work cleanly
    for both 1-bp (live AG2 SC_ATAC) and binned resolutions.
    """
    if sc_atac_track.interval is None:
        raise ValueError("SC_ATAC TrackData is missing its genomic interval.")

    values = np.asarray(sc_atac_track.values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    n_bins, n_channels = values.shape
    res = int(sc_atac_track.resolution)
    win_start = int(sc_atac_track.interval.start)

    scores = np.zeros((len(peak_indices), n_channels), dtype=np.float32)
    for out_pos, p_idx in enumerate(peak_indices):
        row = peaks_df.iloc[int(p_idx)]
        rel_start = max(0, int(row["start"]) - win_start)
        rel_end = max(rel_start + 1, int(row["end"]) - win_start)
        b_start = min(n_bins - 1, rel_start // res)
        b_end = min(n_bins, max(b_start + 1, (rel_end + res - 1) // res))
        chunk = values[b_start:b_end, :]
        if chunk.shape[0] == 0:
            scores[out_pos, :] = 0.0
        elif agg == "mean":
            scores[out_pos, :] = chunk.mean(axis=0)
        elif agg == "sum":
            scores[out_pos, :] = chunk.sum(axis=0)
        elif agg == "max":
            scores[out_pos, :] = chunk.max(axis=0)
        else:
            raise ValueError(f"Unknown peak aggregation method: {agg!r}")
    return scores


class BaseATACPredictor(ABC):
    """Interface for predicting metacell x peak SC_ATAC matrices over packed genomic windows."""

    def __init__(
        self,
        *,
        protocol: ProtocolChoice | str = "10x_scatac",
        peak_agg: PeakAggMethod = "mean",
        cache_dir: str | Path | None = None,
    ) -> None:
        self.protocol = protocol
        self.peak_agg = peak_agg
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_calls_made: int = 0
        self.cache_hits: int = 0
        self.last_track_metadata: pd.DataFrame | None = None

    @abstractmethod
    def _predict_window_track(
        self,
        interval: genome.Interval,
        conditioning_adata: ad.AnnData,
        condition_name: str,
    ) -> track_data.TrackData:
        """Predict `SC_ATAC` TrackData for a single (condition, genomic interval) pair."""

    def _metadata_cache_path(self) -> Path | None:
        return (self.cache_dir / "sc_atac_track_metadata.csv") if self.cache_dir else None

    def _cache_path(
        self,
        mc_name: str,
        window: PackedWindow,
        peaks_df: pd.DataFrame,
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        # Protocol-agnostic cache key: stores ALL 5 channels per (metacell, window)
        # so users can switch protocols interactively with 0 extra API calls.
        sig_payload = {
            "v": 2,
            "mc": mc_name,
            "win": window.window_id,
            "agg": self.peak_agg,
            "peaks": [
                (
                    str(peaks_df.iloc[i]["chrom"]),
                    int(peaks_df.iloc[i]["start"]),
                    int(peaks_df.iloc[i]["end"]),
                )
                for i in window.peak_indices
            ],
        }
        digest = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode()).hexdigest()[:16]
        safe_mc = re.sub(r"[^A-Za-z0-9_.-]+", "_", mc_name)
        return self.cache_dir / f"{safe_mc}__{window.window_id}__{digest}.npz"

    def predict_metacell_peaks_all_channels(
        self,
        conditioning_adatas: dict[str, ad.AnnData],
        metacell_names: Sequence[str],
        windows: Sequence[PackedWindow],
        peaks_df: pd.DataFrame,
        *,
        show_progress: bool = True,
        max_workers: int = 1,
    ) -> MetacellPredictionResult:
        """Predict (K, P, C) SC_ATAC scores across all protocol channels with disk caching."""
        k = len(metacell_names)
        n_peaks = len(peaks_df)
        all_scores: np.ndarray | None = None

        meta_path = self._metadata_cache_path()
        if self.last_track_metadata is None and meta_path is not None and meta_path.exists():
            self.last_track_metadata = pd.read_csv(meta_path)

        tasks = [
            (mc_idx, mc_name, window)
            for mc_idx, mc_name in enumerate(metacell_names)
            for window in windows
        ]
        total_steps = len(tasks)
        pbar = tqdm(
            total=total_steps,
            desc="AG2 SC_ATAC prediction",
            disable=not show_progress,
        )
        calls_start = self.api_calls_made
        hits_start = self.cache_hits
        lock = threading.Lock()

        def _run_one(
            mc_idx: int, mc_name: str, window: PackedWindow
        ) -> tuple[int, PackedWindow, np.ndarray]:
            cpath = self._cache_path(mc_name, window, peaks_df)
            if cpath is not None and cpath.exists():
                cached = np.load(cpath)
                peak_scores = cached["scores"]
                with lock:
                    self.cache_hits += 1
                return mc_idx, window, peak_scores

            cond_adata = conditioning_adatas[mc_name]
            track = self._predict_window_track(
                interval=window.interval,
                conditioning_adata=cond_adata,
                condition_name=mc_name,
            )
            with lock:
                if self.last_track_metadata is None:
                    self.last_track_metadata = track.metadata.copy()
                    if meta_path is not None:
                        self.last_track_metadata.to_csv(meta_path, index=False)
                self.api_calls_made += 1
            peak_scores = pool_all_channels_over_peaks(
                track,
                peaks_df=peaks_df,
                peak_indices=window.peak_indices,
                agg=self.peak_agg,
            )
            if cpath is not None:
                # Atomic write so parallel workers never read half-written cache files.
                tmp_path = cpath.with_name(f"{cpath.stem}.{threading.get_ident()}.tmp.npz")
                np.savez_compressed(tmp_path, scores=peak_scores)
                tmp_path.replace(cpath)
            return mc_idx, window, peak_scores

        def _store(mc_idx: int, window: PackedWindow, peak_scores: np.ndarray) -> None:
            nonlocal all_scores
            if all_scores is None:
                n_channels = int(peak_scores.shape[1])
                all_scores = np.zeros((k, n_peaks, n_channels), dtype=np.float32)
            all_scores[mc_idx, list(window.peak_indices), :] = peak_scores
            pbar.update(1)
            pbar.set_postfix(
                api_calls=self.api_calls_made - calls_start,
                cache_hits=self.cache_hits - hits_start,
            )

        try:
            eff_workers = max(1, int(max_workers))
            if eff_workers == 1:
                for mc_idx, mc_name, window in tasks:
                    res_mc, res_win, scores = _run_one(mc_idx, mc_name, window)
                    _store(res_mc, res_win, scores)
            else:
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    futures = [
                        pool.submit(_run_one, mc_idx, mc_name, window)
                        for mc_idx, mc_name, window in tasks
                    ]
                    for fut in as_completed(futures):
                        res_mc, res_win, scores = fut.result()
                        _store(res_mc, res_win, scores)
        finally:
            pbar.close()

        if all_scores is None:
            all_scores = np.zeros((k, n_peaks, 0), dtype=np.float32)
        if self.last_track_metadata is None:
            self.last_track_metadata = pd.DataFrame()

        return MetacellPredictionResult(
            all_channel_scores=all_scores,
            track_metadata=self.last_track_metadata.copy(),
            metacell_names=list(metacell_names),
            api_calls_made=self.api_calls_made - calls_start,
            cache_hits=self.cache_hits - hits_start,
        )

    def predict_metacell_peaks(
        self,
        conditioning_adatas: dict[str, ad.AnnData],
        metacell_names: Sequence[str],
        windows: Sequence[PackedWindow],
        peaks_df: pd.DataFrame,
        *,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Predict a (K_metacells, N_peaks) SC_ATAC matrix for `self.protocol`."""
        res = self.predict_metacell_peaks_all_channels(
            conditioning_adatas=conditioning_adatas,
            metacell_names=metacell_names,
            windows=windows,
            peaks_df=peaks_df,
            show_progress=show_progress,
        )
        return res.select_protocol(self.protocol)


class AlphaGenome2Predictor(BaseATACPredictor):
    """Live AlphaGenome 2 API client for human scRNA-conditioned SC_ATAC prediction."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        protocol: ProtocolChoice | str = "10x_scatac",
        peak_agg: PeakAggMethod = "mean",
        cache_dir: str | Path | None = None,
        max_retries: int = 4,
        base_backoff_s: float = 2.0,
        timeout: float | None = 120.0,
    ) -> None:
        super().__init__(protocol=protocol, peak_agg=peak_agg, cache_dir=cache_dir)
        self._api_key_arg = api_key
        self._timeout = timeout
        self._client: dna_client.DnaClient | None = None
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s

    def _ensure_client(self) -> dna_client.DnaClient:
        """Lazily initialize the gRPC AlphaGenome 2 client only on cache miss / live calls."""
        if self._client is None:
            dotenv.load_dotenv(os.path.expanduser("~/.env"))
            dotenv.load_dotenv()
            resolved_key = self._api_key_arg or os.environ.get("ALPHAGENOME_API_KEY")
            if not resolved_key:
                raise RuntimeError(
                    "ALPHAGENOME_API_KEY not found in environment or ~/.env. "
                    "Register at https://deepmind.google.com/science/alphagenome/ and save it to ~/.env."
                )
            self._client = dna_client.create(api_key=resolved_key, timeout=self._timeout)
        return self._client

    def encode_cells_diagnostic(
        self,
        raw_counts_adata: ad.AnnData,
        *,
        progress_bar: bool = True,
        max_workers: int = 4,
    ) -> np.ndarray:
        """Fast pre-flight check using AG2's scRNA autoencoder (`encode_cells`)."""
        return self._ensure_client().encode_cells(
            raw_counts_adata, progress_bar=progress_bar, max_workers=max_workers
        )

    def _predict_window_track(
        self,
        interval: genome.Interval,
        conditioning_adata: ad.AnnData,
        condition_name: str,
    ) -> track_data.TrackData:
        if conditioning_adata.n_obs > dna_client.MAX_CONDITIONING_CELLS:
            raise ValueError(
                f"Metacell {condition_name!r} has {conditioning_adata.n_obs} cells, "
                f"exceeding MAX_CONDITIONING_CELLS={dna_client.MAX_CONDITIONING_CELLS}."
            )
        gene_counts_condition.from_anndata(conditioning_adata)

        client = self._ensure_client()
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                out = client.predict_interval(
                    interval=interval,
                    organism=dna_client.Organism.HOMO_SAPIENS,
                    requested_outputs=[dna_client.OutputType.SC_ATAC],
                    cell_conditioning=conditioning_adata,
                    cell_condition_name=condition_name,
                )
                if out.sc_atac is None:
                    raise RuntimeError("AlphaGenome 2 returned `sc_atac=None`.")
                return out.sc_atac
            except Exception as exc:  # pragma: no cover - network retries
                last_err = exc
                if attempt >= self.max_retries:
                    break
                time.sleep(self.base_backoff_s * (2**attempt))

        assert last_err is not None
        raise last_err


class MockAlphaGenome2Predictor(BaseATACPredictor):
    """Offline mock AG2 predictor mirroring the exact 5 live AG2 SC_ATAC track channels."""

    # Mirrors the exact 5 channels observed from live `alphagenome==2.0.0` SC_ATAC output.
    MOCK_PROTOCOLS: tuple[dict[str, str], ...] = (
        {
            "name": "EasySci-ATAC-easy_sci-nuclear",
            "strand": ".",
            "biosample_curie": "",
            "imputation_mode": "",
            "biosample_type": "unspecified",
            "Assay title": "EasySci-ATAC",
            "data_source": "easy_sci",
            "suspension_type": "nuclear",
        },
        {
            "name": "SHARE-seq-cellranger-nuclear",
            "strand": ".",
            "biosample_curie": "",
            "imputation_mode": "",
            "biosample_type": "unspecified",
            "Assay title": "SHARE-seq",
            "data_source": "cellranger",
            "suspension_type": "nuclear",
        },
        {
            "name": "scATAC-seq 10X-bowtie2-nuclear",
            "strand": ".",
            "biosample_curie": "",
            "imputation_mode": "",
            "biosample_type": "unspecified",
            "Assay title": "scATAC-seq 10X",
            "data_source": "bowtie2",
            "suspension_type": "nuclear",
        },
        {
            "name": "scATAC-seq 10X-cellranger-nuclear",
            "strand": ".",
            "biosample_curie": "",
            "imputation_mode": "",
            "biosample_type": "unspecified",
            "Assay title": "scATAC-seq 10X",
            "data_source": "cellranger",
            "suspension_type": "nuclear",
        },
        {
            "name": "sciATAC-seq-bowtie2-nuclear",
            "strand": ".",
            "biosample_curie": "",
            "imputation_mode": "",
            "biosample_type": "unspecified",
            "Assay title": "sciATAC-seq",
            "data_source": "bowtie2",
            "suspension_type": "nuclear",
        },
    )

    def __init__(
        self,
        peaks_df: pd.DataFrame,
        tf_to_peak_weights: np.ndarray,
        constitutive_baseline: np.ndarray,
        *,
        protocol: ProtocolChoice | str = "10x_scatac",
        peak_agg: PeakAggMethod = "mean",
        cache_dir: str | Path | None = None,
        resolution: int = 128,
        noise_std: float = 0.05,
        seed: int = 42,
    ) -> None:
        super().__init__(protocol=protocol, peak_agg=peak_agg, cache_dir=cache_dir)
        self._peaks_df = peaks_df.reset_index(drop=True)
        self._tf_to_peak = np.asarray(tf_to_peak_weights, dtype=np.float64)
        self._constitutive = np.asarray(constitutive_baseline, dtype=np.float64)
        self._resolution = resolution
        self._noise_std = noise_std
        self._rng = np.random.default_rng(seed)

    def _infer_latent_program_from_rna(self, conditioning_adata: ad.AnnData) -> np.ndarray:
        x = conditioning_adata.X
        mean_counts = np.asarray(x.mean(axis=0)).ravel().astype(np.float64)
        n_programs = self._tf_to_peak.shape[0]
        genes_per_prog = max(1, min(15, len(mean_counts) // n_programs))
        prog = np.zeros(n_programs, dtype=np.float64)
        for p in range(n_programs):
            s = p * genes_per_prog
            e = min(s + genes_per_prog, len(mean_counts))
            prog[p] = mean_counts[s:e].mean() if e > s else 0.0
        total = prog.sum()
        return prog / total if total > 0 else np.full(n_programs, 1.0 / n_programs)

    def _predict_window_track(
        self,
        interval: genome.Interval,
        conditioning_adata: ad.AnnData,
        condition_name: str,
    ) -> track_data.TrackData:
        if conditioning_adata.n_obs > dna_client.MAX_CONDITIONING_CELLS:
            raise ValueError(
                f"Metacell {condition_name!r} has {conditioning_adata.n_obs} cells, "
                f"exceeding MAX_CONDITIONING_CELLS={dna_client.MAX_CONDITIONING_CELLS}."
            )
        gene_counts_condition.from_anndata(conditioning_adata)

        prog = self._infer_latent_program_from_rna(conditioning_adata)
        peak_signal = self._constitutive + prog @ self._tf_to_peak

        n_bins = interval.width // self._resolution
        n_tracks = len(self.MOCK_PROTOCOLS)
        values = np.full((n_bins, n_tracks), 0.02, dtype=np.float32)

        # Channel-specific scaling matching the 5 real protocols.
        proto_scales = np.array([0.65, 0.80, 0.92, 1.00, 0.72], dtype=np.float32)

        chrom_mask = (
            (self._peaks_df["chrom"] == interval.chromosome)
            & (self._peaks_df["start"] >= interval.start)
            & (self._peaks_df["end"] <= interval.end)
        )
        for p_idx in np.flatnonzero(chrom_mask.to_numpy()):
            row = self._peaks_df.iloc[p_idx]
            b_start = max(0, (int(row["start"]) - interval.start) // self._resolution)
            b_end = min(
                n_bins,
                max(
                    b_start + 1,
                    (int(row["end"]) - interval.start + self._resolution - 1) // self._resolution,
                ),
            )
            base_val = max(
                0.0,
                float(peak_signal[p_idx] + self._rng.normal(0.0, self._noise_std)),
            )
            values[b_start:b_end, :] = base_val * proto_scales[None, :]

        metadata = pd.DataFrame(
            [
                {
                    **row,
                    "name": f"{row['name']}_{condition_name}",
                    "biosample_name": condition_name,
                }
                for row in self.MOCK_PROTOCOLS
            ]
        )
        return track_data.TrackData(
            values=values,
            metadata=metadata,
            resolution=self._resolution,
            interval=interval,
        )
