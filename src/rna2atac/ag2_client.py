"""AlphaGenome 2 SC_ATAC predictor (live API + offline mock) with content-addressed caching."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import dotenv
import grpc
import numpy as np
import pandas as pd
from alphagenome.data import genome, track_data
from alphagenome.models.v2 import dna_client, gene_counts_condition
from tqdm.auto import tqdm

from rna2atac._matrix import Float32Array, Int64Array, as_csr_matrix
from rna2atac.intervals import PackedWindow

ProtocolChoice = Literal[
    "10x_scatac",
    "10x_scatac_cellranger",
    "10x_scatac_bowtie2",
    "10x_scatac_all",
    "share_seq",
    "easy_sci_atac",
    "sci_atac",
    "sequoia",
    "mean_all",
]
PeakAggMethod = Literal["mean", "sum", "max"]

_TRANSIENT_GRPC_CODES = {
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
    grpc.StatusCode.RESOURCE_EXHAUSTED,
    grpc.StatusCode.INTERNAL,
    grpc.StatusCode.ABORTED,
}


@dataclass
class MetacellPredictionResult:
    """Raw multi-channel metacell-by-peak `SC_ATAC` predictions from AlphaGenome 2.

    Stores all 5 AG2 `SC_ATAC` protocol channels (`all_channel_scores`: shape `K x P x C`)
    alongside `track_metadata`, enabling instant protocol switching with zero extra API calls.
    """

    all_channel_scores: Float32Array
    track_metadata: pd.DataFrame
    metacell_names: list[str]
    api_calls_made: int
    cache_hits: int

    def select_protocol(self, protocol: ProtocolChoice | str = "10x_scatac") -> Float32Array:
        """Collapse multi-channel `(K, P, C)` scores to a `(K, P)` matrix for `protocol`."""
        selected_indices = select_sc_atac_track_indices(self.track_metadata, protocol=protocol)
        return np.asarray(
            self.all_channel_scores[:, :, selected_indices].mean(axis=2),
            dtype=np.float32,
        )


def _conditioning_content_digest(adata: ad.AnnData) -> str:
    """Compute a deterministic SHA-256 digest of a metacell's conditioning cells and UMI counts."""
    hasher = hashlib.sha256()
    hasher.update(f"{adata.shape[0]}x{adata.shape[1]}|".encode())
    hasher.update("\n".join(adata.obs_names.astype(str)).encode())
    hasher.update(b"|")
    hasher.update("\n".join(adata.var_names.astype(str)).encode())
    hasher.update(b"|")

    count_csr = as_csr_matrix(adata.X, copy=True)
    count_csr.sort_indices()
    count_csr.eliminate_zeros()
    hasher.update(np.asarray(count_csr.indptr, dtype=np.int64).tobytes())
    hasher.update(np.asarray(count_csr.indices, dtype=np.int32).tobytes())
    hasher.update(np.asarray(count_csr.data, dtype=np.int32).tobytes())
    return hasher.hexdigest()[:20]


def _is_transient_error(exc: Exception) -> bool:
    """Return `True` only for transient gRPC or network failures suitable for retry."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, grpc.RpcError):
        try:
            return exc.code() in _TRANSIENT_GRPC_CODES
        except Exception:
            return False
    return False


def _format_track_descriptions(metadata: pd.DataFrame) -> list[str]:
    """Flatten each metadata row into a lowercase searchable description string."""
    return [
        " | ".join(str(val) for val in row.values if pd.notna(val)).lower()
        for _, row in metadata.iterrows()
    ]


def select_sc_atac_track_indices(
    metadata: pd.DataFrame,
    protocol: ProtocolChoice | str = "10x_scatac",
) -> Int64Array:
    """Select `SC_ATAC` channel indices matching the requested AlphaGenome 2 protocol.

    Live AlphaGenome 2 human `SC_ATAC` returns 5 channels:
      - `EasySci-ATAC` (`easy_sci`)
      - `SHARE-seq` (`cellranger`)
      - `scATAC-seq 10X` (`bowtie2`)
      - `scATAC-seq 10X` (`cellranger`)  <- default (`"10x_scatac"`)
      - `sciATAC-seq` (`bowtie2`)

    Args:
        metadata: `TrackData.metadata` DataFrame returned by AlphaGenome 2.
        protocol: Named protocol preset or `"regex:<pattern>"`.

    Returns:
        1D `int64` array of matching track indices.

    Raises:
        ValueError: If `metadata` is empty or no tracks match `protocol`.
    """
    n_tracks = len(metadata)
    if n_tracks == 0:
        raise ValueError("SC_ATAC TrackData has 0 tracks.")

    if protocol == "mean_all":
        return np.arange(n_tracks, dtype=np.int64)

    descriptions = _format_track_descriptions(metadata)

    if protocol in ("10x_scatac", "10x_scatac_cellranger"):
        matched = [
            idx
            for idx, desc in enumerate(descriptions)
            if ("scatac-seq 10x" in desc or "10x" in desc) and ("cellranger" in desc)
        ]
        if not matched:
            matched = [idx for idx, desc in enumerate(descriptions) if "10x" in desc]
    elif protocol == "10x_scatac_bowtie2":
        matched = [
            idx
            for idx, desc in enumerate(descriptions)
            if ("scatac-seq 10x" in desc or "10x" in desc) and ("bowtie2" in desc)
        ]
    elif protocol == "10x_scatac_all":
        matched = [idx for idx, desc in enumerate(descriptions) if "10x" in desc]
    elif protocol == "share_seq":
        matched = [
            idx
            for idx, desc in enumerate(descriptions)
            if "share-seq" in desc or "share_seq" in desc
        ]
    elif protocol == "easy_sci_atac":
        matched = [
            idx for idx, desc in enumerate(descriptions) if "easysci" in desc or "easy_sci" in desc
        ]
    elif protocol == "sci_atac":
        matched = [
            idx
            for idx, desc in enumerate(descriptions)
            if ("sciatac" in desc) and ("easysci" not in desc)
        ]
    elif protocol == "sequoia":
        matched = [idx for idx, desc in enumerate(descriptions) if "sequoia" in desc]
    elif isinstance(protocol, str) and protocol.startswith("regex:"):
        pattern = re.compile(protocol[len("regex:") :], flags=re.IGNORECASE)
        matched = [idx for idx, desc in enumerate(descriptions) if pattern.search(desc)]
    else:
        available = "\n".join(f"  [{idx}] {desc}" for idx, desc in enumerate(descriptions))
        raise ValueError(
            f"Unsupported protocol={protocol!r}. Live AlphaGenome 2 SC_ATAC provides "
            f"5 tracks (`scATAC-seq 10X` cellranger/bowtie2, `SHARE-seq`, `EasySci-ATAC`, "
            f"`sciATAC-seq`) and does not have a separate 10x Multiome channel; Sequoia provides "
            f"a single `'sequoia'` accessibility track.\n"
            f"Use '10x_scatac' (default for AG2), '10x_scatac_all', '10x_scatac_bowtie2', "
            f"'share_seq', 'easy_sci_atac', 'sci_atac', 'sequoia', 'mean_all', or 'regex:<pattern>'.\n"
            f"Available tracks:\n{available}"
        )

    if not matched:
        available = "\n".join(f"  [{idx}] {desc}" for idx, desc in enumerate(descriptions))
        raise ValueError(
            f"No SC_ATAC tracks matched protocol={protocol!r}. Available tracks:\n{available}"
        )
    return np.asarray(matched, dtype=np.int64)


def pool_all_channels_over_peaks(
    sc_atac_track: track_data.TrackData,
    peaks_df: pd.DataFrame,
    peak_indices: Sequence[int],
    *,
    agg: PeakAggMethod = "mean",
) -> Float32Array:
    """Aggregate predicted `SC_ATAC` signal over each peak across all protocol channels.

    Indexes directly in track bin coordinates so arbitrary peak widths work cleanly at
    both 1-bp and binned track resolutions, while strictly validating window containment.

    Args:
        sc_atac_track: AlphaGenome 2 `TrackData` for one genomic window.
        peaks_df: Full peak DataFrame containing `chrom`, `start`, and `end`.
        peak_indices: Positional peak indices inside `sc_atac_track.interval`.
        agg: Within-peak bin aggregation (`"mean"`, `"sum"`, or `"max"`).

    Returns:
        `float32` array of shape `(len(peak_indices), n_channels)`.

    Raises:
        ValueError: If track metadata is missing, empty, or any peak lies outside the window.
    """
    if sc_atac_track.interval is None:
        raise ValueError("SC_ATAC TrackData is missing its genomic interval.")

    track_values = np.asarray(sc_atac_track.values, dtype=np.float64)
    if track_values.ndim == 1:
        track_values = track_values[:, None]
    n_bins, n_channels = track_values.shape
    if n_bins == 0:
        raise ValueError("SC_ATAC TrackData has 0 positional bins.")

    resolution_bp = int(sc_atac_track.resolution)
    win_chrom = str(sc_atac_track.interval.chromosome)
    win_start = int(sc_atac_track.interval.start)
    win_end = int(sc_atac_track.interval.end)

    pooled_scores = np.zeros((len(peak_indices), n_channels), dtype=np.float32)
    for out_row, peak_idx in enumerate(peak_indices):
        peak_row = peaks_df.iloc[int(peak_idx)]
        peak_chrom = str(peak_row["chrom"])
        peak_start = int(peak_row["start"])
        peak_end = int(peak_row["end"])
        if (
            peak_chrom != win_chrom
            or peak_start < win_start
            or peak_end > win_end
            or peak_end <= peak_start
        ):
            raise ValueError(
                f"Peak {peak_chrom}:{peak_start}-{peak_end} is not contained in window "
                f"{win_chrom}:{win_start}-{win_end}."
            )

        rel_start = peak_start - win_start
        rel_end = peak_end - win_start
        bin_start = min(n_bins - 1, rel_start // resolution_bp)
        bin_end = min(n_bins, max(bin_start + 1, (rel_end + resolution_bp - 1) // resolution_bp))
        peak_slice = track_values[bin_start:bin_end, :]

        if agg == "mean":
            pooled_scores[out_row, :] = peak_slice.mean(axis=0)
        elif agg == "sum":
            pooled_scores[out_row, :] = peak_slice.sum(axis=0)
        elif agg == "max":
            pooled_scores[out_row, :] = peak_slice.max(axis=0)
        else:
            raise ValueError(f"Unknown peak aggregation method: {agg!r}")

    return pooled_scores


class BaseATACPredictor(ABC):
    """Abstract base class shared by all RNA-to-ATAC backends (AlphaGenome 2, Sequoia, mocks)."""

    backend_name: str = "alphagenome2"
    default_protocol: ProtocolChoice | str = "10x_scatac"
    requires_windows: bool = True
    requires_ensembl_ids: bool = True
    max_conditioning_cells: int | None = dna_client.MAX_CONDITIONING_CELLS
    supports_direct_single_cell: bool = False

    def __init__(
        self,
        *,
        protocol: ProtocolChoice | str | None = None,
        peak_agg: PeakAggMethod = "mean",
        cache_dir: str | Path | None = None,
    ) -> None:
        if peak_agg not in ("mean", "sum", "max"):
            raise ValueError(
                f"Unsupported peak_agg={peak_agg!r}. Choose from 'mean', 'sum', or 'max'."
            )
        self.protocol: ProtocolChoice | str = (
            protocol if protocol is not None else self.default_protocol
        )
        self.peak_agg: PeakAggMethod = peak_agg
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_calls_made: int = 0
        self.cache_hits: int = 0
        self.last_track_metadata: pd.DataFrame | None = None

    @property
    def predictor_id(self) -> str:
        """Predictor class tag included in cache keys so backends and mocks never collide."""
        return type(self).__name__

    def extra_cache_params(self) -> dict[str, Any]:
        """Optional predictor-specific parameters hashed into cache keys (e.g. model version/seed)."""
        return {}

    @abstractmethod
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
        """Predict `(K_metacells, N_peaks, N_channels)` accessibility scores."""

    def predict_metacell_peaks(
        self,
        conditioning_adatas: dict[str, ad.AnnData],
        metacell_names: Sequence[str],
        windows: Sequence[PackedWindow],
        peaks_df: pd.DataFrame,
        *,
        show_progress: bool = True,
        max_workers: int = 1,
    ) -> Float32Array:
        """Predict a `(K_metacells, N_peaks)` `SC_ATAC` matrix for `self.protocol`."""
        result = self.predict_metacell_peaks_all_channels(
            conditioning_adatas=conditioning_adatas,
            metacell_names=metacell_names,
            windows=windows,
            peaks_df=peaks_df,
            show_progress=show_progress,
            max_workers=max_workers,
        )
        return result.select_protocol(self.protocol)


class BaseWindowATACPredictor(BaseATACPredictor):
    """Window-based `BaseATACPredictor` (AlphaGenome 2 and compatible genomic-interval tracks)."""

    @abstractmethod
    def _predict_window_track(
        self,
        interval: genome.Interval,
        conditioning_adata: ad.AnnData,
        condition_name: str,
    ) -> track_data.TrackData:
        """Predict `SC_ATAC` `TrackData` for one `(condition, genomic interval)` pair."""

    def _metadata_cache_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        extra = self.extra_cache_params()
        if not extra:
            tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", self.predictor_id)
            scoped = self.cache_dir / f"sc_atac_track_metadata__{tag}.csv"
            legacy = self.cache_dir / "sc_atac_track_metadata.csv"
            # Preserve backwards-compatible read of existing v3 default live caches.
            if (
                not scoped.exists()
                and legacy.exists()
                and self.predictor_id == "AlphaGenome2Predictor"
            ):
                return legacy
            return scoped
        fp = hashlib.sha256(
            json.dumps({"predictor": self.predictor_id, "extra": extra}, sort_keys=True).encode()
        ).hexdigest()[:12]
        return self.cache_dir / f"sc_atac_track_metadata__{fp}.csv"

    def _cache_path(
        self,
        metacell_name: str,
        conditioning_digest: str,
        window: PackedWindow,
        peaks_df: pd.DataFrame,
    ) -> Path | None:
        """Build a content-addressed, protocol-agnostic cache path for one `(metacell, window)`."""
        if self.cache_dir is None:
            return None
        interval = window.interval
        key_payload: dict[str, Any] = {
            "v": 3,
            "predictor": self.predictor_id,
            "cond_digest": conditioning_digest,
            "interval": [str(interval.chromosome), int(interval.start), int(interval.end)],
            "agg": self.peak_agg,
            "peaks": [
                (
                    str(peaks_df.iloc[idx]["chrom"]),
                    int(peaks_df.iloc[idx]["start"]),
                    int(peaks_df.iloc[idx]["end"]),
                )
                for idx in window.peak_indices
            ],
        }
        extra = self.extra_cache_params()
        if extra:
            key_payload["extra"] = extra
        digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode()).hexdigest()[:20]
        safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", metacell_name).strip("_") or "mc"
        safe_chrom = re.sub(r"[^A-Za-z0-9_-]+", "_", str(interval.chromosome)).strip("_") or "chr"
        return (
            self.cache_dir
            / f"{safe_name}__{safe_chrom}_{int(interval.start)}_{int(interval.end)}__{digest}.npz"
        )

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
        """Predict `(K, P, C)` `SC_ATAC` scores across all protocol channels with disk caching."""
        n_metacells = len(metacell_names)
        n_peaks = len(peaks_df)
        all_scores: Float32Array | None = None

        # Validate each metacell's conditioning AnnData and hash its content ONCE before the loop.
        conditioning_digests: dict[str, str] = {}
        max_cond = (
            self.max_conditioning_cells
            if self.max_conditioning_cells is not None
            else dna_client.MAX_CONDITIONING_CELLS
        )
        for mc_name in metacell_names:
            cond_adata = conditioning_adatas[mc_name]
            if cond_adata.n_obs > max_cond:
                raise ValueError(
                    f"Metacell {mc_name!r} has {cond_adata.n_obs} cells, "
                    f"exceeding max_conditioning_cells={max_cond}."
                )
            gene_counts_condition.from_anndata(cond_adata)
            conditioning_digests[mc_name] = _conditioning_content_digest(cond_adata)

        meta_path = self._metadata_cache_path()
        if self.last_track_metadata is None and meta_path is not None and meta_path.exists():
            try:
                self.last_track_metadata = pd.read_csv(meta_path)
            except Exception:
                self.last_track_metadata = None

        task_list = [
            (mc_idx, mc_name, window)
            for mc_idx, mc_name in enumerate(metacell_names)
            for window in windows
        ]
        progress_bar = tqdm(
            total=len(task_list),
            desc="AG2 SC_ATAC prediction",
            disable=not show_progress,
        )
        calls_before = self.api_calls_made
        hits_before = self.cache_hits
        state_lock = threading.Lock()
        stop_event = threading.Event()

        def _load_valid_cache(cache_path: Path, expected_peaks: int) -> Float32Array | None:
            try:
                with np.load(cache_path, allow_pickle=False) as cached_npz:
                    if "scores" not in cached_npz.files:
                        return None
                    arr = np.asarray(cached_npz["scores"], dtype=np.float32).copy()
                if (
                    arr.ndim != 2
                    or arr.shape[0] != expected_peaks
                    or arr.shape[1] < 1
                    or not np.all(np.isfinite(arr))
                ):
                    return None
                with state_lock:
                    meta_ref = self.last_track_metadata
                if meta_ref is not None and len(meta_ref) > 0 and arr.shape[1] != len(meta_ref):
                    return None
                return arr
            except Exception:
                return None

        def _evaluate_task(
            mc_idx: int,
            mc_name: str,
            window: PackedWindow,
        ) -> tuple[int, PackedWindow, Float32Array]:
            if stop_event.is_set():
                raise RuntimeError("Cancelled after earlier fatal prediction error.")
            cache_path = self._cache_path(mc_name, conditioning_digests[mc_name], window, peaks_df)
            if cache_path is not None and cache_path.exists():
                cached_scores = _load_valid_cache(cache_path, len(window.peak_indices))
                if cached_scores is not None:
                    with state_lock:
                        self.cache_hits += 1
                    return mc_idx, window, cached_scores
                # Corrupt or shape-mismatched cache file: warn, remove, and recompute cleanly.
                warnings.warn(
                    f"Corrupt or mismatched cache file {cache_path.name}; deleting and recomputing.",
                    UserWarning,
                    stacklevel=2,
                )
                cache_path.unlink(missing_ok=True)

            if stop_event.is_set():
                raise RuntimeError("Cancelled after earlier fatal prediction error.")

            track = self._predict_window_track(
                interval=window.interval,
                conditioning_adata=conditioning_adatas[mc_name],
                condition_name=mc_name,
            )
            with state_lock:
                if self.last_track_metadata is None:
                    self.last_track_metadata = track.metadata.copy()
                    if meta_path is not None:
                        tmp_meta = meta_path.with_name(
                            f"{meta_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.csv"
                        )
                        self.last_track_metadata.to_csv(tmp_meta, index=False)
                        tmp_meta.replace(meta_path)
                self.api_calls_made += 1

            peak_scores = pool_all_channels_over_peaks(
                track,
                peaks_df=peaks_df,
                peak_indices=window.peak_indices,
                agg=self.peak_agg,
            )
            if cache_path is not None:
                # Atomic replace guarantees concurrent readers never see partial `.npz` files.
                tmp_npz = cache_path.with_name(
                    f"{cache_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
                )
                np.savez_compressed(tmp_npz, scores=peak_scores)
                tmp_npz.replace(cache_path)
            return mc_idx, window, peak_scores

        def _record_result(mc_idx: int, window: PackedWindow, peak_scores: Float32Array) -> None:
            nonlocal all_scores
            if all_scores is None:
                n_channels = int(peak_scores.shape[1])
                all_scores = np.zeros((n_metacells, n_peaks, n_channels), dtype=np.float32)
            all_scores[mc_idx, list(window.peak_indices), :] = peak_scores
            progress_bar.update(1)
            progress_bar.set_postfix(
                api_calls=self.api_calls_made - calls_before,
                cache_hits=self.cache_hits - hits_before,
            )

        try:
            effective_workers = max(1, int(max_workers))
            if effective_workers == 1:
                for mc_idx, mc_name, window in task_list:
                    res_mc, res_win, scores = _evaluate_task(mc_idx, mc_name, window)
                    _record_result(res_mc, res_win, scores)
            else:
                executor = ThreadPoolExecutor(max_workers=effective_workers)
                try:
                    futures = [
                        executor.submit(_evaluate_task, mc_idx, mc_name, window)
                        for mc_idx, mc_name, window in task_list
                    ]
                    for future in as_completed(futures):
                        try:
                            res_mc, res_win, scores = future.result()
                        except Exception:
                            stop_event.set()
                            executor.shutdown(wait=False, cancel_futures=True)
                            raise
                        _record_result(res_mc, res_win, scores)
                finally:
                    executor.shutdown(wait=not stop_event.is_set(), cancel_futures=True)
        finally:
            progress_bar.close()

        if all_scores is None:
            all_scores = np.zeros((n_metacells, n_peaks, 0), dtype=np.float32)
        if self.last_track_metadata is None:
            if (self.cache_hits - hits_before) > 0 and meta_path is not None:
                raise RuntimeError(
                    f"Cache hits occurred in {self.cache_dir}, but track metadata file "
                    f"{meta_path.name} is missing. Remove stale .npz files or restore metadata."
                )
            self.last_track_metadata = pd.DataFrame()

        return MetacellPredictionResult(
            all_channel_scores=all_scores,
            track_metadata=self.last_track_metadata.copy(),
            metacell_names=list(metacell_names),
            api_calls_made=self.api_calls_made - calls_before,
            cache_hits=self.cache_hits - hits_before,
        )


def _resolve_api_key(explicit_key: str | None) -> str | None:
    """Resolve `ALPHAGENOME_API_KEY` without mutating global `os.environ`.

    Precedence: explicit arg -> `os.environ` -> workspace `.env` -> `~/.env`.
    """
    if explicit_key:
        return explicit_key
    env_key = os.environ.get("ALPHAGENOME_API_KEY")
    if env_key:
        return env_key
    for env_file in (Path(".env"), Path.home() / ".env"):
        if env_file.exists():
            dotenv_map = dotenv.dotenv_values(env_file)
            key_val = dotenv_map.get("ALPHAGENOME_API_KEY")
            if key_val:
                return str(key_val)
    return None


class AlphaGenome2Predictor(BaseWindowATACPredictor):
    """Live AlphaGenome 2 API client for human scRNA-conditioned `SC_ATAC` prediction."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        protocol: ProtocolChoice | str = "10x_scatac",
        peak_agg: PeakAggMethod = "mean",
        cache_dir: str | Path | None = None,
        model_version: str | None = None,
        max_retries: int = 4,
        base_backoff_s: float = 2.0,
        timeout: float | None = 120.0,
    ) -> None:
        super().__init__(protocol=protocol, peak_agg=peak_agg, cache_dir=cache_dir)
        self._explicit_api_key: str | None = api_key
        self.model_version: str | None = model_version
        self._timeout: float | None = timeout
        self._client: dna_client.DnaClient | None = None
        self._client_lock = threading.Lock()
        self.max_retries: int = max_retries
        self.base_backoff_s: float = base_backoff_s

    def extra_cache_params(self) -> dict[str, Any]:
        return {"model_version": self.model_version} if self.model_version is not None else {}

    def _ensure_client(self) -> dna_client.DnaClient:
        """Thread-safely and lazily initialize the gRPC AlphaGenome 2 client on cache miss."""
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                resolved_key = _resolve_api_key(self._explicit_api_key)
                if not resolved_key:
                    raise RuntimeError(
                        "ALPHAGENOME_API_KEY not found in environment, .env, or ~/.env. "
                        "Register at https://deepmind.google.com/science/alphagenome/ "
                        "and save it to ~/.env."
                    )
                create_kwargs: dict[str, Any] = {"api_key": resolved_key, "timeout": self._timeout}
                if self.model_version is not None:
                    create_kwargs["model_version"] = self.model_version
                self._client = dna_client.create(**create_kwargs)
        return self._client

    def encode_cells_diagnostic(
        self,
        raw_counts_adata: ad.AnnData,
        *,
        progress_bar: bool = True,
        max_workers: int = 4,
    ) -> np.ndarray:
        """Run AG2's scRNA autoencoder (`encode_cells`) as a fast pre-flight diagnostic."""
        return np.asarray(
            self._ensure_client().encode_cells(
                raw_counts_adata, progress_bar=progress_bar, max_workers=max_workers
            )
        )

    def _predict_window_track(
        self,
        interval: genome.Interval,
        conditioning_adata: ad.AnnData,
        condition_name: str,
    ) -> track_data.TrackData:
        client = self._ensure_client()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.predict_interval(
                    interval=interval,
                    organism=dna_client.Organism.HOMO_SAPIENS,
                    requested_outputs=[dna_client.OutputType.SC_ATAC],
                    cell_conditioning=conditioning_adata,
                    cell_condition_name=condition_name,
                )
                if response.sc_atac is None:
                    raise RuntimeError("AlphaGenome 2 returned `sc_atac=None`.")
                return response.sc_atac
            except Exception as exc:  # pragma: no cover - live network retries
                last_error = exc
                if attempt >= self.max_retries or not _is_transient_error(exc):
                    break
                jitter_factor = random.uniform(0.5, 1.5)
                time.sleep(self.base_backoff_s * (2**attempt) * jitter_factor)

        if last_error is not None:
            raise last_error
        raise RuntimeError(f"AlphaGenome 2 prediction failed for {condition_name!r} on {interval}.")


class MockAlphaGenome2Predictor(BaseWindowATACPredictor):
    """Thread-safe offline mock AG2 predictor mirroring the exact 5 live `SC_ATAC` channels."""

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
        self._resolution = int(resolution)
        self._noise_std = float(noise_std)
        self._seed = int(seed)
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(self._tf_to_peak, dtype=np.float64).tobytes())
        h.update(np.ascontiguousarray(self._constitutive, dtype=np.float64).tobytes())
        self._weights_digest = h.hexdigest()[:16]

    def extra_cache_params(self) -> dict[str, Any]:
        return {
            "seed": self._seed,
            "noise_std": self._noise_std,
            "resolution": self._resolution,
            "weights_digest": self._weights_digest,
        }

    def _infer_latent_program_from_rna(self, conditioning_adata: ad.AnnData) -> np.ndarray:
        """Estimate mock TF program weights from the conditioning cells' mean gene counts."""
        count_csr = as_csr_matrix(conditioning_adata.X, dtype=np.float64)
        mean_counts = np.asarray(count_csr.mean(axis=0)).ravel()
        n_programs = self._tf_to_peak.shape[0]
        genes_per_program = max(1, min(15, len(mean_counts) // n_programs))

        program_scores = np.zeros(n_programs, dtype=np.float64)
        for prog_idx in range(n_programs):
            module_start = prog_idx * genes_per_program
            module_end = min(module_start + genes_per_program, len(mean_counts))
            if module_end > module_start:
                program_scores[prog_idx] = float(mean_counts[module_start:module_end].mean())
        total_score = float(program_scores.sum())
        if total_score > 0:
            return program_scores / total_score
        return np.full(n_programs, 1.0 / n_programs, dtype=np.float64)

    def _deterministic_call_rng(
        self, condition_name: str, interval: genome.Interval
    ) -> np.random.Generator:
        """Derive a per-call RNG so sequential and parallel mock runs are bit-identical."""
        seed_key = (
            f"{self._seed}|{condition_name}|{interval.chromosome}:{interval.start}-{interval.end}"
        )
        seed_int = int.from_bytes(hashlib.sha256(seed_key.encode()).digest()[:8], "little")
        return np.random.default_rng(seed_int)

    def _predict_window_track(
        self,
        interval: genome.Interval,
        conditioning_adata: ad.AnnData,
        condition_name: str,
    ) -> track_data.TrackData:
        if interval.width % self._resolution != 0:
            raise ValueError(
                f"Interval width {interval.width} is not divisible by resolution={self._resolution}."
            )

        rng = self._deterministic_call_rng(condition_name, interval)
        latent_program = self._infer_latent_program_from_rna(conditioning_adata)
        peak_accessibility = self._constitutive + latent_program @ self._tf_to_peak

        n_bins = interval.width // self._resolution
        n_tracks = len(self.MOCK_PROTOCOLS)
        track_values = np.full((n_bins, n_tracks), 0.02, dtype=np.float32)

        # Protocol-specific relative amplitude scaling across the 5 channels.
        protocol_scales = np.array([0.65, 0.80, 0.92, 1.00, 0.72], dtype=np.float32)

        in_window_mask = (
            (self._peaks_df["chrom"] == interval.chromosome)
            & (self._peaks_df["start"] >= interval.start)
            & (self._peaks_df["end"] <= interval.end)
        )
        for peak_idx in np.flatnonzero(in_window_mask.to_numpy()):
            peak_row = self._peaks_df.iloc[peak_idx]
            bin_start = max(0, (int(peak_row["start"]) - interval.start) // self._resolution)
            bin_end = min(
                n_bins,
                max(
                    bin_start + 1,
                    (int(peak_row["end"]) - interval.start + self._resolution - 1)
                    // self._resolution,
                ),
            )
            noisy_signal = max(
                0.0,
                float(peak_accessibility[peak_idx] + rng.normal(0.0, self._noise_std)),
            )
            track_values[bin_start:bin_end, :] = noisy_signal * protocol_scales[None, :]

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
            values=track_values,
            metadata=metadata,
            resolution=self._resolution,
            interval=interval,
        )
