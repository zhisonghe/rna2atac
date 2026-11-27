"""Sequoia Part 1 chromatin accessibility backend (pretrained model + offline mock).

Wraps Sequoia's `AccessibilityModel` (`quadbio/sequoia`) as a drop-in alternative to
AlphaGenome 2 inside `rna2atac`. Supports:
  - Pretrained `sequoia.JointModel` instances, saved `model.pt` checkpoints (via
    `JointModel.load` or portable standalone accessibility-state loading), and bare
    `AccessibilityModel` modules.
  - Both sequence input modes used by Sequoia: precomputed peak embeddings
    (`SequenceEmbeddings`, `.npz` or NumPy array) and on-the-fly one-hot DNA windows
    fetched from a reference FASTA (`CrestedEncoder` / `AlphaGenomeEncoder`).
  - Optional explicit TF-binding / motif-prior models (`accessibility.needs_motifs`).
  - Both metacell-level prediction (matching `BaseATACPredictor` for seamless `RNA2ATAC`
    propagation and comparison with AlphaGenome 2) and direct single-cell prediction
    (`predict_cells`, with optional TF-kNN smoothing).
  - Pure-NumPy `MockSequoiaATACPredictor` and `MockSequoiaAccessibilityModel` that exercise
    the entire adapter code path offline without requiring PyTorch or Sequoia installed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm.auto import tqdm

from rna2atac._matrix import Float32Array, as_csr_matrix, as_dataframe, column_zscore
from rna2atac.ag2_client import BaseATACPredictor, MetacellPredictionResult, ProtocolChoice
from rna2atac.intervals import PackedWindow

MetacellTFAgg = Literal["mean_log1p", "pseudobulk"]

_DNA_ALPHABET = "ACGT"
_ONE_HOT_LUT = np.zeros((256, 4), dtype=np.uint8)
for _base_idx, _base_char in enumerate(_DNA_ALPHABET):
    _ONE_HOT_LUT[ord(_base_char), _base_idx] = 1
    _ONE_HOT_LUT[ord(_base_char.lower()), _base_idx] = 1

_SYMBOL_COLUMN_CANDIDATES: tuple[str, ...] = (
    "gene_symbol",
    "gene_symbols",
    "symbol",
    "gene_name",
    "feature_name",
)

_SEQUOIA_TRACK_METADATA: tuple[dict[str, str], ...] = (
    {
        "name": "Sequoia-Accessibility",
        "strand": ".",
        "biosample_curie": "",
        "imputation_mode": "",
        "biosample_type": "unspecified",
        "Assay title": "Sequoia",
        "data_source": "sequoia",
        "suspension_type": "nuclear",
    },
)


@runtime_checkable
class SequoiaAccessibilityProtocol(Protocol):
    """Duck-typed interface matching `sequoia.models.accessibility.AccessibilityModel`."""

    has_backbone: bool
    needs_motifs: bool
    log_n_peaks: float
    cell_input_layer: Any

    def embed(self, sequence: Any) -> Any:
        """Embed a batch of peak sequences/features into `(B, d_seq)` or `(B, L, d_seq)`."""

    def __call__(
        self,
        sequence: Any,
        cell_emb_batch: Any,
        log_lib_batch: Any,
        motif_rows: Any = None,
        tf_batch: Any = None,
        peak_emb: Any = None,
    ) -> Any:
        """Return `(B_peaks, N_cells)` predicted log accessibility rates."""


def _model_weights_digest(
    model: Any,
    *,
    tf_names: Sequence[str],
    tf_mean: Float32Array,
    tf_std: Float32Array,
    acc_log_lib_reference: float,
    n_covariates: int = 0,
) -> str:
    """Compute a content digest covering model weights/parameters (full dtype) and norm stats."""
    hasher = hashlib.sha256()
    hasher.update(type(model).__name__.encode())
    hasher.update(json.dumps(list(tf_names)).encode())
    hasher.update(np.ascontiguousarray(tf_mean, dtype=np.float32).tobytes())
    hasher.update(np.ascontiguousarray(tf_std, dtype=np.float32).tobytes())
    hasher.update(f"{float(acc_log_lib_reference):.8g}|cov={int(n_covariates)}".encode())

    if hasattr(model, "state_dict") and callable(model.state_dict):
        state = model.state_dict()
        for key in sorted(state.keys()):
            hasher.update(str(key).encode())
            raw_val = state[key]
            arr = (
                raw_val.detach().cpu().numpy()
                if hasattr(raw_val, "detach")
                else np.asarray(raw_val)
            )
            hasher.update(arr.dtype.str.encode())
            hasher.update(str(arr.shape).encode())
            hasher.update(np.ascontiguousarray(arr).tobytes())
    else:
        # Duck-typed / NumPy models: hash all NumPy ndarray and scalar attributes deterministically.
        for attr_name in sorted(vars(model).keys()):
            val = getattr(model, attr_name)
            if isinstance(val, np.ndarray):
                hasher.update(attr_name.encode())
                hasher.update(val.dtype.str.encode())
                hasher.update(str(val.shape).encode())
                hasher.update(np.ascontiguousarray(val).tobytes())
            elif isinstance(val, (int, float, bool, str)):
                hasher.update(f"{attr_name}={val!r}".encode())
    return hasher.hexdigest()[:16]


@dataclass
class SequoiaModelBundle:
    """Self-contained bundle of a pretrained Sequoia Part 1 accessibility model and metadata.

    Attributes:
        accessibility_model: Pretrained Sequoia `AccessibilityModel` (or compatible duck-typed
            module implementing `SequoiaAccessibilityProtocol`).
        tf_names: Ordered TF gene symbols expected along axis 1 of TF expression inputs.
        tf_mean: Training-set per-TF mean (`shape=(n_tfs,)`) for z-scoring cell tower inputs.
        tf_std: Training-set per-TF standard deviation (`shape=(n_tfs,)`, floored at `1e-6`).
        acc_log_lib_reference: Scalar reference ATAC log-library offset used at inference time.
        seq_len: Window length in bp for on-the-fly sequence encoders (`2114` for CREsted,
            `5000` for AlphaGenomeEncoder), or `None` for precomputed peak embeddings.
        sequence_encoder: Optional Sequoia sequence encoder instance (`SequenceEmbeddings`,
            `CrestedEncoder`, `AlphaGenomeEncoder`).
        n_covariates: Number of one-hot cell covariate columns appended to the cell tower input.
        model_fingerprint: Short deterministic hash used in disk cache keys (auto-computed from
            weights & normalization stats when left at `"custom"`).
    """

    accessibility_model: Any
    tf_names: tuple[str, ...]
    tf_mean: Float32Array
    tf_std: Float32Array
    acc_log_lib_reference: float
    seq_len: int | None = None
    sequence_encoder: Any = None
    n_covariates: int = 0
    model_fingerprint: str = "custom"

    def __post_init__(self) -> None:
        self.tf_names = tuple(str(name).strip() for name in self.tf_names)
        self.tf_mean = np.asarray(self.tf_mean, dtype=np.float32).ravel()
        self.tf_std = np.clip(np.asarray(self.tf_std, dtype=np.float32).ravel(), 1e-6, None)
        n_tfs = len(self.tf_names)
        if n_tfs == 0:
            raise ValueError("SequoiaModelBundle requires at least one TF symbol in `tf_names`.")
        if self.tf_mean.shape != (n_tfs,) or self.tf_std.shape != (n_tfs,):
            raise ValueError(
                f"Shape mismatch: got {n_tfs} TF names, tf_mean={self.tf_mean.shape}, "
                f"tf_std={self.tf_std.shape}."
            )
        if self.model_fingerprint == "custom":
            self.model_fingerprint = _model_weights_digest(
                self.accessibility_model,
                tf_names=self.tf_names,
                tf_mean=self.tf_mean,
                tf_std=self.tf_std,
                acc_log_lib_reference=self.acc_log_lib_reference,
                n_covariates=self.n_covariates,
            )

    @classmethod
    def from_joint_model(cls, joint_model: Any) -> SequoiaModelBundle:
        """Extract the Part 1 accessibility model and normalization buffers from a `JointModel`."""
        accessibility = joint_model.accessibility
        if hasattr(accessibility, "eval"):
            accessibility.eval()

        tf_names = tuple(str(tf) for tf in joint_model.d.tf_names)
        tf_mean = _to_numpy_float32(joint_model.tf_mean)
        tf_std = _to_numpy_float32(joint_model.tf_std)

        expr_module = getattr(joint_model, "expression", None)
        if expr_module is not None and hasattr(expr_module, "acc_log_lib_reference"):
            log_lib_ref = float(_to_numpy_float32(expr_module.acc_log_lib_reference).item())
        else:
            log_lib_ref = float(getattr(accessibility, "log_n_peaks", 0.0))

        seq_encoder = getattr(getattr(joint_model, "data", None), "sequence", None)
        seq_len = (
            int(seq_encoder.seq_len)
            if seq_encoder is not None and getattr(seq_encoder, "on_the_fly", False)
            else None
        )
        covariate_names = list(getattr(joint_model, "covariate_names", []))

        weights_digest = _model_weights_digest(
            accessibility,
            tf_names=tf_names,
            tf_mean=tf_mean,
            tf_std=tf_std,
            acc_log_lib_reference=log_lib_ref,
        )
        fingerprint_payload = {
            "source": "joint_model",
            "options": _json_safe(getattr(joint_model, "options", {})),
            "tf_names": list(tf_names),
            "n_covariates": len(covariate_names),
            "seq_len": seq_len,
            "fusion_enabled": bool(getattr(accessibility, "fusion_enabled", True)),
            "weights_digest": weights_digest,
        }
        fingerprint = hashlib.sha256(
            json.dumps(fingerprint_payload, sort_keys=True).encode()
        ).hexdigest()[:16]

        return cls(
            accessibility_model=accessibility,
            tf_names=tf_names,
            tf_mean=tf_mean,
            tf_std=tf_std,
            acc_log_lib_reference=log_lib_ref,
            seq_len=seq_len,
            sequence_encoder=seq_encoder,
            n_covariates=len(covariate_names),
            model_fingerprint=fingerprint,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        data: Any = None,
        tf_names: Sequence[str] | str | Path | None = None,
        device: str | None = None,
        n_peaks: int | None = None,
        acc_log_lib_reference: float | None = None,
    ) -> SequoiaModelBundle:
        """Load a pretrained Sequoia Part 1 accessibility model from a `JointModel.save()` checkpoint.

        Security note:
            Sequoia checkpoints are PyTorch pickle-backed archives; **only load checkpoint files
            from trusted sources**.

        Loading strategy:
          1. If `data` is supplied or the training paths recorded in `ckpt["data"]` exist on disk,
             delegates directly to `sequoia.JointModel.load(checkpoint_path, data=data, device=device)`.
          2. Otherwise (portable checkpoint copied without the original training `rna.h5ad` /
             `atac.h5ad`), reconstructs `sequoia.models.accessibility.AccessibilityModel` directly
             from `ckpt["options"]`, `ckpt["accessibility"]`, `ckpt["tf_mean"]`, and `ckpt["tf_std"]`
             (requires `tf_names` or an accessible `tfs` list file in `ckpt["data"]`).

        Raises:
            ImportError: If `torch` or `sequoia` (`sequoia-sc`) is not installed.
            FileNotFoundError: If `checkpoint_path` does not exist.
            ValueError: If standalone loading is attempted for a model requiring training metadata
                that is absent (e.g., missing `tf_names` or `tf_binding` motif annotations).
        """
        torch = _import_torch()
        sequoia_model_mod = _import_sequoia_module("sequoia.api.model")

        ckpt_file = Path(checkpoint_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Sequoia checkpoint not found: {ckpt_file}")

        ckpt = sequoia_model_mod._read_checkpoint(str(ckpt_file))
        data_spec = ckpt.get("data", {})
        spec_kwargs = data_spec.get("kwargs", {}) if isinstance(data_spec, dict) else {}

        can_load_joint = data is not None or _checkpoint_training_files_exist(spec_kwargs)
        if can_load_joint:
            joint_model = sequoia_model_mod.JointModel.load(
                str(ckpt_file), data=data, device=device
            )
            bundle = cls.from_joint_model(joint_model)
            ckpt_fp = _checkpoint_fingerprint(ckpt_file, ckpt)
            bundle.model_fingerprint = hashlib.sha256(
                f"{ckpt_fp}:{bundle.model_fingerprint}".encode()
            ).hexdigest()[:16]
            return bundle

        # Portable standalone reconstruction: load Part 1 AccessibilityModel without training data.
        return _reconstruct_standalone_accessibility_bundle(
            ckpt_file=ckpt_file,
            ckpt=ckpt,
            tf_names=tf_names,
            device=device,
            n_peaks=n_peaks,
            acc_log_lib_reference=acc_log_lib_reference,
            torch_mod=torch,
        )


def _import_torch() -> Any:
    """Lazily import PyTorch with a clear installation error message."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to load pretrained Sequoia checkpoints. "
            "Install it with `uv sync --extra sequoia` or `pip install torch`."
        ) from exc


def _import_sequoia_module(module_name: str) -> Any:
    """Lazily import a Sequoia module with installation guidance pointing to `quadbio/sequoia`."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Could not import {module_name!r}. Install Sequoia (`sequoia-sc`) from "
            "https://github.com/quadbio/sequoia (e.g. `pip install git+https://github.com/quadbio/sequoia.git`)."
        ) from exc


def _to_numpy_float32(value: Any) -> Float32Array:
    """Convert a PyTorch tensor or array-like object to a detached `float32` NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _json_safe(obj: Any) -> Any:
    """Recursively convert nested config structures into JSON-serializable primitives."""
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _checkpoint_training_files_exist(spec_kwargs: dict[str, Any]) -> bool:
    """Check whether core training files referenced in a checkpoint's `data` spec exist on disk."""
    required_keys = ("rna", "atac", "genes", "tfs", "motifs", "motif_annotation")
    for key in required_keys:
        raw_path = spec_kwargs.get(key)
        if not raw_path or not Path(str(raw_path)).exists():
            return False
    return True


def _checkpoint_fingerprint(ckpt_file: Path, ckpt: dict[str, Any]) -> str:
    """Build a deterministic cache fingerprint from checkpoint bytes SHA-256 and model options."""
    file_hasher = hashlib.sha256()
    with ckpt_file.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            file_hasher.update(chunk)
    payload = {
        "file_sha256": file_hasher.hexdigest()[:24],
        "options": _json_safe(ckpt.get("options", {})),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _resolve_tf_name_list(
    tf_names: Sequence[str] | str | Path | None,
    spec_kwargs: dict[str, Any],
) -> tuple[str, ...]:
    """Resolve an ordered tuple of TF symbols from an explicit sequence/file or checkpoint spec."""
    source: Sequence[str] | str | Path | None = tf_names
    if source is None:
        spec_tfs = spec_kwargs.get("tfs")
        if spec_tfs and Path(str(spec_tfs)).exists():
            source = Path(str(spec_tfs))

    if source is None:
        raise ValueError(
            "Standalone Sequoia checkpoint loading requires `tf_names` (a list of TF symbols or "
            "path to Sequoia's `tfs` text file) because the original training dataset files in the "
            "checkpoint are not present on disk."
        )

    if isinstance(source, (str, Path)):
        lines = [line.strip() for line in Path(source).read_text().splitlines() if line.strip()]
        return tuple(lines)
    return tuple(str(name).strip() for name in source if str(name).strip())


def _reconstruct_standalone_accessibility_bundle(
    *,
    ckpt_file: Path,
    ckpt: dict[str, Any],
    tf_names: Sequence[str] | str | Path | None,
    device: str | None,
    n_peaks: int | None,
    acc_log_lib_reference: float | None,
    torch_mod: Any,
) -> SequoiaModelBundle:
    """Rebuild Sequoia's `AccessibilityModel` directly from checkpoint tensors without training data."""
    acc_mod = _import_sequoia_module("sequoia.models.accessibility")
    seq_mod = _import_sequoia_module("sequoia.api.sequence")

    options = dict(ckpt["options"])
    if options.get("accessibility_tf_binding"):
        raise ValueError(
            "Checkpoint uses `accessibility_tf_binding=True`, which requires motif-TF cognate "
            "metadata from `MultiomeData`. Pass `data=MultiomeData(...)` to "
            "`SequoiaModelBundle.from_checkpoint` or pass an already-loaded `JointModel`."
        )

    data_spec = ckpt.get("data", {})
    spec_kwargs = data_spec.get("kwargs", {}) if isinstance(data_spec, dict) else {}
    resolved_tfs = _resolve_tf_name_list(tf_names, spec_kwargs)

    tf_mean = _to_numpy_float32(ckpt["tf_mean"])
    tf_std = _to_numpy_float32(ckpt["tf_std"])
    if len(resolved_tfs) != len(tf_mean):
        raise ValueError(
            f"TF count mismatch: resolved {len(resolved_tfs)} TF symbols, but checkpoint "
            f"`tf_mean` has length {len(tf_mean)}."
        )

    acc_state: dict[str, Any] = ckpt["accessibility"]
    seq_fc1_weight = acc_state.get("sequence_tower.fc1.weight")
    if seq_fc1_weight is None:
        raise ValueError(
            "Checkpoint accessibility state_dict is missing `sequence_tower.fc1.weight`."
        )
    d_seq = int(seq_fc1_weight.shape[1])

    cell_fc1_weight = acc_state.get("cell_tower.fc1.weight")
    d_cell = int(cell_fc1_weight.shape[1]) if cell_fc1_weight is not None else len(resolved_tfs)
    n_covariates = max(0, d_cell - len(resolved_tfs))

    torch_device = torch_mod.device(device or ("cuda" if torch_mod.cuda.is_available() else "cpu"))

    seq_spec = dict(data_spec.get("sequence", {})) if isinstance(data_spec, dict) else {}
    seq_type = seq_spec.pop("type", None)
    seq_encoder = None
    seq_kwargs: dict[str, Any] = {"crested_model_path": None, "d_seq": d_seq}
    seq_len: int | None = None
    if seq_type in seq_mod.ENCODERS and seq_type != "SequenceEmbeddings":
        seq_encoder = seq_mod.ENCODERS[seq_type](**seq_spec)
        if getattr(seq_encoder, "on_the_fly", False):
            seq_len = int(seq_encoder.seq_len)
            seq_kwargs = seq_encoder.model_kwargs(None, torch_device)
    elif seq_type == "SequenceEmbeddings":
        seq_encoder = seq_mod.SequenceEmbeddings(**seq_spec)

    inferred_n_peaks = n_peaks if n_peaks is not None else 100_000
    accessibility = acc_mod.AccessibilityModel(
        cell_emb=d_cell,
        log_lib=None,
        n_peaks=inferred_n_peaks,
        d_proj=options.get("d_proj", 512),
        cell_hidden=options.get("cell_hidden", 32),
        peak_hidden=options.get("peak_hidden", 128),
        mlp_hidden=options.get("mlp_hidden", 256),
        film_hidden=options.get("film_hidden"),
        film_gamma_clamp=options.get("film_gamma_clamp"),
        attn_heads=options.get("attn_heads", 4),
        fusion=options.get("fusion", "film"),
        peak_intercept=options.get("peak_intercept", False),
        log_rate_clamp=options.get("log_rate_clamp", 15.0),
        amp_bf16=options.get("amp_bf16", False),
        checkpoint_fusion=False,
        tf_binding=None,
        cell_intercept=options.get("cell_intercept", False),
        **seq_kwargs,
    ).to(torch_device)

    if options.get("cell_input") == "hill":
        tf_binding_mod = _import_sequoia_module("sequoia.models.tf_binding")
        accessibility.cell_input_layer = tf_binding_mod.HillInput(
            np.full(len(resolved_tfs), 0.1, dtype=np.float32)
        ).to(torch_device)
    if options.get("residual_film"):
        accessibility.residual = acc_mod.ResidualFiLM(d_seq, d_cell, **options["residual_film"]).to(
            torch_device
        )

    missing, unexpected = accessibility.load_state_dict(acc_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Standalone Sequoia accessibility state mismatch: missing={missing}, "
            f"unexpected={unexpected}."
        )
    accessibility.fusion_enabled = bool(ckpt.get("fusion_enabled", True))
    accessibility.eval()

    expr_state = ckpt.get("expression", {})
    if acc_log_lib_reference is not None:
        log_lib_ref = float(acc_log_lib_reference)
    elif isinstance(expr_state, dict) and "acc_log_lib_reference" in expr_state:
        log_lib_ref = float(_to_numpy_float32(expr_state["acc_log_lib_reference"]).item())
    else:
        log_lib_ref = float(accessibility.log_n_peaks)

    return SequoiaModelBundle(
        accessibility_model=accessibility,
        tf_names=resolved_tfs,
        tf_mean=tf_mean,
        tf_std=tf_std,
        acc_log_lib_reference=log_lib_ref,
        seq_len=seq_len,
        sequence_encoder=seq_encoder,
        n_covariates=n_covariates,
        model_fingerprint=_checkpoint_fingerprint(ckpt_file, ckpt),
    )


def _canonical_peak_names(peaks_df: pd.DataFrame) -> list[str]:
    """Format `peaks_df` rows as Sequoia `"chrom:start-end"` coordinate strings."""
    return [
        f"{row['chrom']}:{int(row['start'])}-{int(row['end'])}" for _, row in peaks_df.iterrows()
    ]


def _one_hot_dna(sequence: str) -> np.ndarray:
    """Encode a DNA string as `(len(seq), 4)` `uint8` in Sequoia/CREsted `ACGT` order."""
    encoded = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    return _ONE_HOT_LUT[encoded]


def extract_peak_one_hot_windows(
    peaks_df: pd.DataFrame,
    genome_fasta: str | Path,
    *,
    seq_len: int = 2114,
) -> np.ndarray:
    """Extract N-padded, peak-centered one-hot DNA windows from a reference FASTA.

    Matches `sequoia.utils.sequence.one_hot_windows` (`ACGT` channel order, window centered on
    `(start + end) // 2`, `N` and non-ACGT bases encoded as all-zeros).

    Args:
        peaks_df: Peak table with columns `chrom`, `start`, `end`.
        genome_fasta: Path to an indexed (or indexable) FASTA file (e.g. `hg38.fa`).
        seq_len: Window length in base pairs (default `2114` for CREsted; `5000` for
            AlphaGenomeEncoder).

    Returns:
        `uint8` array of shape `(n_peaks, seq_len, 4)`.

    Raises:
        ImportError: If `pyfaidx` is not installed.
        FileNotFoundError: If `genome_fasta` does not exist.
        KeyError: If a peak chromosome is missing from `genome_fasta`.
    """
    fasta_path = Path(genome_fasta)
    if not fasta_path.exists():
        raise FileNotFoundError(f"Reference genome FASTA not found: {fasta_path}")
    try:
        pyfaidx = importlib.import_module("pyfaidx")
    except ImportError as exc:
        raise ImportError(
            "pyfaidx is required for FASTA sequence extraction. Install with `pip install pyfaidx`."
        ) from exc

    genome = pyfaidx.Fasta(str(fasta_path))
    n_peaks = len(peaks_df)
    windows = np.empty((n_peaks, int(seq_len), 4), dtype=np.uint8)
    half_len = int(seq_len) // 2

    try:
        for row_idx, (_, peak_row) in enumerate(peaks_df.iterrows()):
            chrom = str(peak_row["chrom"])
            if chrom not in genome:
                raise KeyError(f"Chromosome {chrom!r} not found in FASTA {fasta_path}.")
            center = (int(peak_row["start"]) + int(peak_row["end"])) // 2
            fetch_start = center - half_len
            fetch_end = fetch_start + int(seq_len)
            contig_len = len(genome[chrom])
            raw_seq = str(genome[chrom][max(0, fetch_start) : min(contig_len, fetch_end)]).upper()
            padded = ("N" * max(0, -fetch_start)) + raw_seq + ("N" * max(0, fetch_end - contig_len))
            windows[row_idx] = _one_hot_dna(padded)
    finally:
        genome.close()

    return windows


def load_sequoia_peak_embeddings(
    embeddings_source: str | Path | np.ndarray,
    peaks_df: pd.DataFrame,
    *,
    standardize: bool = False,
    standardize_stats_path: str | Path | None = None,
) -> Float32Array:
    """Load and align precomputed Sequoia peak embeddings to `peaks_df`.

    Accepts either an already-aligned NumPy array (`(n_peaks, d_seq)` or `(n_peaks, n_bins, d_seq)`)
    or a `.npz` archive containing `"embeddings"` and `"ids"` (or `"peak_names"`), matching
    `sequoia.api.sequence.SequenceEmbeddings`.

    Args:
        embeddings_source: Precomputed array or `.npz` path.
        peaks_df: Target peak metadata DataFrame.
        standardize: Whether to z-score embedding channels across peaks (or using fixed stats).
        standardize_stats_path: Optional `.npz` with `"mean"` and `"std"` arrays for fixed scaling.

    Returns:
        `float32` embedding array aligned row-for-row with `peaks_df`.

    Raises:
        ValueError: If array length mismatches `peaks_df` or peaks are absent from the `.npz`.
    """
    n_peaks = len(peaks_df)
    if isinstance(embeddings_source, np.ndarray):
        emb = np.asarray(embeddings_source, dtype=np.float32)
        if emb.shape[0] != n_peaks:
            raise ValueError(
                f"Peak embedding row count ({emb.shape[0]}) does not match peaks_df ({n_peaks})."
            )
    else:
        npz_path = Path(embeddings_source)
        if not npz_path.exists():
            raise FileNotFoundError(f"Peak embeddings file not found: {npz_path}")
        try:
            with np.load(npz_path, allow_pickle=False) as npz_data:
                id_key = "ids" if "ids" in npz_data.files else "peak_names"
                if id_key not in npz_data.files or "embeddings" not in npz_data.files:
                    raise ValueError(
                        f"Peak embeddings archive {npz_path} must contain 'embeddings' and "
                        f"'ids' (or 'peak_names'); found keys: {npz_data.files}."
                    )
                stored_ids = [str(x) for x in npz_data[id_key]]
                id_to_row = {peak_id: idx for idx, peak_id in enumerate(stored_ids)}
                coord_names = _canonical_peak_names(peaks_df)
                alt_names = (
                    peaks_df["peak_id"].astype(str).tolist()
                    if "peak_id" in peaks_df.columns
                    else coord_names
                )
                matched_rows: list[int] = []
                missing_names: list[str] = []
                for coord_name, alt_name in zip(coord_names, alt_names, strict=True):
                    row_pos = id_to_row.get(coord_name)
                    if row_pos is None:
                        row_pos = id_to_row.get(alt_name)
                    if row_pos is None:
                        missing_names.append(coord_name)
                    else:
                        matched_rows.append(row_pos)
                if missing_names:
                    preview = ", ".join(missing_names[:5])
                    raise ValueError(
                        f"{len(missing_names)} target peak(s) missing from {npz_path} "
                        f"(e.g. {preview})."
                    )
                emb = np.asarray(npz_data["embeddings"][matched_rows], dtype=np.float32)
        except ValueError as exc:
            if "allow_pickle=False" in str(exc) or "Object arrays cannot be loaded" in str(exc):
                raise ValueError(
                    f"Object arrays cannot be loaded safely from {npz_path} with "
                    "`allow_pickle=False`. Re-save string ID arrays as fixed-width Unicode "
                    "strings (`np.savez(path, ids=ids.astype(str), embeddings=embeddings)`)."
                ) from exc
            raise

    if standardize:
        axes = tuple(range(emb.ndim - 1))
        if standardize_stats_path is not None:
            with np.load(Path(standardize_stats_path)) as stats_npz:
                mean = np.asarray(stats_npz["mean"], dtype=np.float32)
                std = np.clip(np.asarray(stats_npz["std"], dtype=np.float32), 1e-6, None)
        else:
            mean = emb.mean(axis=axes)
            std = np.clip(emb.std(axis=axes), 1e-6, None)
        emb = np.asarray((emb - mean) / std, dtype=np.float32)

    return emb


def load_sequoia_motif_matrix(
    motifs_source: str | Path | np.ndarray,
    peaks_df: pd.DataFrame,
) -> Float32Array:
    """Load and align a Sequoia `(n_peaks, n_motifs)` motif score matrix to `peaks_df`."""
    n_peaks = len(peaks_df)
    if isinstance(motifs_source, np.ndarray):
        motif_mat = np.asarray(motifs_source, dtype=np.float32)
        if motif_mat.shape[0] != n_peaks:
            raise ValueError(
                f"Motif matrix row count ({motif_mat.shape[0]}) does not match peaks_df ({n_peaks})."
            )
        return motif_mat

    npz_path = Path(motifs_source)
    if not npz_path.exists():
        raise FileNotFoundError(f"Sequoia motif matrix file not found: {npz_path}")
    try:
        with np.load(npz_path, allow_pickle=False) as mnpz:
            if "peaks" not in mnpz.files or "M" not in mnpz.files:
                raise ValueError(
                    f"Motif archive {npz_path} must contain 'peaks' and 'M'; found {mnpz.files}."
                )
            stored_peaks = [str(x) for x in mnpz["peaks"]]
            peak_to_row = {name: idx for idx, name in enumerate(stored_peaks)}
            coord_names = _canonical_peak_names(peaks_df)
            alt_names = (
                peaks_df["peak_id"].astype(str).tolist()
                if "peak_id" in peaks_df.columns
                else coord_names
            )
            matched_rows: list[int] = []
            missing_names: list[str] = []
            for coord_name, alt_name in zip(coord_names, alt_names, strict=True):
                pos = peak_to_row.get(coord_name)
                if pos is None:
                    pos = peak_to_row.get(alt_name)
                if pos is None:
                    missing_names.append(coord_name)
                else:
                    matched_rows.append(pos)
            if missing_names:
                preview = ", ".join(missing_names[:5])
                raise ValueError(
                    f"{len(missing_names)} peak(s) missing from motif archive {npz_path} "
                    f"(e.g. {preview})."
                )
            return np.asarray(mnpz["M"][matched_rows], dtype=np.float32)
    except ValueError as exc:
        if "allow_pickle=False" in str(exc) or "Object arrays cannot be loaded" in str(exc):
            raise ValueError(
                f"Object arrays cannot be loaded safely from motif archive {npz_path} with "
                "`allow_pickle=False`. Re-save `peaks` as fixed-width Unicode strings "
                "(`np.savez(path, peaks=peaks.astype(str), M=M)`)."
            ) from exc
        raise


def _resolve_rna_gene_symbol_map(
    adata: ad.AnnData,
    gene_symbol_col: str | None = None,
) -> dict[str, int]:
    """Map uppercase gene symbols (and `var_names` fallback) to column indices in `adata`."""
    var_df = as_dataframe(adata.var)
    symbol_map: dict[str, int] = {}

    chosen_col = gene_symbol_col
    if chosen_col is None:
        for candidate in _SYMBOL_COLUMN_CANDIDATES:
            if candidate in var_df.columns:
                chosen_col = candidate
                break

    if chosen_col is not None:
        if chosen_col not in var_df.columns:
            raise KeyError(
                f"gene_symbol_col={chosen_col!r} not found in `adata.var` columns: "
                f"{list(var_df.columns)}."
            )
        for col_idx, sym in enumerate(var_df[chosen_col].astype(str)):
            key = sym.strip().upper()
            if key and key != "NAN" and key not in symbol_map:
                symbol_map[key] = col_idx

    # Also register `var_names` as fallback so gene-symbol-indexed AnnData works directly.
    for col_idx, name in enumerate(adata.var_names.astype(str)):
        key = name.strip().upper()
        if key and key != "NAN" and key not in symbol_map:
            symbol_map[key] = col_idx

    return symbol_map


def _cell_library_sizes(adata: ad.AnnData) -> np.ndarray:
    """Compute full-transcriptome raw library size per cell (matching Sequoia's `_library_sizes`)."""
    obs_df = as_dataframe(adata.obs)
    if "nCount_RNA" in obs_df.columns:
        vals = np.asarray(pd.to_numeric(obs_df["nCount_RNA"], errors="coerce"), dtype=np.float32)
        if np.all(np.isfinite(vals)) and np.all(vals >= 0):
            return vals
        warnings.warn(
            "Non-finite or negative values found in `obs['nCount_RNA']`; recomputing library sizes from `.X`.",
            UserWarning,
            stacklevel=2,
        )
    count_csr = as_csr_matrix(adata.X, dtype=np.float32)
    return np.asarray(count_csr.sum(axis=1), dtype=np.float32).ravel()


def extract_sequoia_tf_expression(
    rna_adata: ad.AnnData,
    tf_names: Sequence[str],
    *,
    gene_symbol_col: str | None = None,
    reference_library_size: float | None = None,
    warn_on_missing: bool = True,
) -> tuple[Float32Array, list[str]]:
    """Compute Sequoia-style library-normalized `log1p` TF expression from raw UMI counts.

    Matches `sequoia.utils.regulators.build_tf_expr`:
      1. Match each TF symbol case-insensitively against `rna_adata.var[gene_symbol_col]`
         (auto-detecting `"gene_symbol"` / `"symbol"` / `"feature_name"`) or `var_names`.
      2. Scale raw TF UMI counts by `target_lib / clip(cell_lib, 1e-8, None)` where
         `target_lib` is `reference_library_size` or the median positive full-transcriptome
         library size across cells.
      3. Return `log1p(normalized)` (`shape=(n_cells, len(tf_names))`, `float32`). Missing
         TFs are zero-filled with a warning.

    Args:
        rna_adata: Raw UMI count `AnnData` (`n_cells x n_genes`).
        tf_names: Ordered sequence of TF symbols expected by the pretrained Sequoia model.
        gene_symbol_col: Optional `.var` column containing gene symbols.
        reference_library_size: Optional fixed target library size (e.g. training median UMI).
        warn_on_missing: Whether to warn when some TFs are missing from `rna_adata`.

    Returns:
        Tuple of `(tf_log1p_matrix, missing_tf_names)`.

    Raises:
        ValueError: If none of `tf_names` match any gene in `rna_adata`.
    """
    n_cells = rna_adata.n_obs
    n_tfs = len(tf_names)
    symbol_to_col = _resolve_rna_gene_symbol_map(rna_adata, gene_symbol_col=gene_symbol_col)

    matched_tf_positions: list[int] = []
    matched_gene_cols: list[int] = []
    missing_tfs: list[str] = []
    for tf_idx, tf_symbol in enumerate(tf_names):
        col_idx = symbol_to_col.get(str(tf_symbol).strip().upper())
        if col_idx is None:
            missing_tfs.append(str(tf_symbol))
        else:
            matched_tf_positions.append(tf_idx)
            matched_gene_cols.append(col_idx)

    if not matched_tf_positions:
        raise ValueError(
            f"None of the {n_tfs} Sequoia TF symbols (e.g. {list(tf_names[:5])}) matched "
            "`rna_adata.var_names` or `gene_symbol_col`. Check gene symbol annotations."
        )

    if missing_tfs and warn_on_missing:
        preview = ", ".join(missing_tfs[:5])
        warnings.warn(
            f"{len(missing_tfs)}/{n_tfs} Sequoia TF symbol(s) were not found in `rna_adata` "
            f"(e.g. {preview}) and will be filled with 0.0.",
            UserWarning,
            stacklevel=2,
        )

    lib_sizes = _cell_library_sizes(rna_adata)
    if reference_library_size is not None:
        target_lib = float(reference_library_size)
    else:
        positive_libs = lib_sizes[lib_sizes > 0]
        target_lib = float(np.median(positive_libs)) if positive_libs.size > 0 else 1e4

    count_csr = as_csr_matrix(rna_adata.X, dtype=np.float32)
    tf_counts = np.asarray(count_csr[:, matched_gene_cols].toarray(), dtype=np.float32)
    scale_factors = (target_lib / np.clip(lib_sizes, 1e-8, None))[:, None]
    normalized_tfs = np.log1p(np.maximum(tf_counts * scale_factors, 0.0))

    tf_matrix = np.zeros((n_cells, n_tfs), dtype=np.float32)
    tf_matrix[:, matched_tf_positions] = normalized_tfs
    return tf_matrix, missing_tfs


def smooth_tf_expression_knn(
    tf_matrix: Float32Array,
    connectivities: sp.spmatrix,
    *,
    n_steps: int = 1,
    include_self: bool = True,
) -> Float32Array:
    """Denoise per-cell TF expression along a Scanpy kNN graph (Sequoia `tf_knn` analogue)."""
    conn = connectivities.tocsr().astype(np.float64, copy=True)
    if include_self:
        conn = conn + sp.eye(conn.shape[0], format="csr", dtype=np.float64)
    else:
        conn.setdiag(0.0)
        conn.eliminate_zeros()

    row_sums = np.asarray(conn.sum(axis=1)).ravel()
    isolated = row_sums <= 0
    inv_sums = np.divide(1.0, row_sums, out=np.zeros_like(row_sums), where=row_sums > 0)
    transition = sp.diags(inv_sums) @ conn

    smoothed = np.asarray(tf_matrix, dtype=np.float64)
    for _ in range(max(1, int(n_steps))):
        updated = np.asarray(transition @ smoothed, dtype=np.float64)
        if np.any(isolated):
            updated[isolated] = smoothed[isolated]
        smoothed = updated
    return np.asarray(smoothed, dtype=np.float32)


class SequoiaATACPredictor(BaseATACPredictor):
    """Pretrained Sequoia Part 1 (`AccessibilityModel`) backend for `rna2atac`.

    Predicts chromatin accessibility from peak genomic sequences (or precomputed peak
    embeddings) and scRNA-seq TF expression, returning predictions in the exact
    `MetacellPredictionResult` / `AnnData` formats consumed by `RNA2ATAC`.

    Supports both:
      - Metacell-level prediction (`predict_metacell_peaks_all_channels`), allowing drop-in
        comparison with AlphaGenome 2 inside `RNA2ATAC`.
      - Direct single-cell prediction (`predict_cells`), leveraging Sequoia's fast local
        per-cell inference without metacell compression.
    """

    backend_name: str = "sequoia"
    default_protocol: ProtocolChoice | str = "sequoia"
    requires_windows: bool = False
    requires_ensembl_ids: bool = False
    max_conditioning_cells: int | None = None
    supports_direct_single_cell: bool = True

    def __init__(
        self,
        *,
        model: Any = None,
        checkpoint_path: str | Path | None = None,
        data: Any = None,
        genome_fasta: str | Path | None = None,
        peak_embeddings: str | Path | np.ndarray | None = None,
        standardize_embeddings: bool = False,
        standardize_stats_path: str | Path | None = None,
        motifs: str | Path | np.ndarray | None = None,
        tf_names: Sequence[str] | str | Path | None = None,
        tf_mean: np.ndarray | None = None,
        tf_std: np.ndarray | None = None,
        acc_log_lib_reference: float | None = None,
        seq_len: int | None = None,
        gene_symbol_col: str | None = None,
        reference_library_size: float | None = None,
        metacell_tf_agg: MetacellTFAgg = "mean_log1p",
        peak_batch_size: int = 256,
        cell_chunk_size: int = 2048,
        device: str | None = None,
        protocol: ProtocolChoice | str = "sequoia",
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__(protocol=protocol, peak_agg="mean", cache_dir=cache_dir)
        if model is None and checkpoint_path is None:
            raise ValueError(
                "Pass either `model` (SequoiaModelBundle, sequoia.JointModel, or "
                "AccessibilityModel) or `checkpoint_path` (path to `model.pt`)."
            )
        if metacell_tf_agg not in ("mean_log1p", "pseudobulk"):
            raise ValueError(
                f"metacell_tf_agg must be 'mean_log1p' or 'pseudobulk', got {metacell_tf_agg!r}."
            )

        self._raw_model: Any = model
        self._checkpoint_path: Path | None = (
            Path(checkpoint_path) if checkpoint_path is not None else None
        )
        self._checkpoint_data: Any = data
        self._bundle: SequoiaModelBundle | None = None
        self._bundle_lock = threading.Lock()

        self._explicit_tf_names = tf_names
        self._explicit_tf_mean = tf_mean
        self._explicit_tf_std = tf_std
        self._explicit_log_lib_ref = acc_log_lib_reference
        self._explicit_seq_len = seq_len

        self.genome_fasta: Path | None = Path(genome_fasta) if genome_fasta is not None else None
        self.peak_embeddings = peak_embeddings
        self.standardize_embeddings: bool = bool(standardize_embeddings)
        self.standardize_stats_path: Path | None = (
            Path(standardize_stats_path) if standardize_stats_path is not None else None
        )
        self.motifs = motifs
        self.gene_symbol_col: str | None = gene_symbol_col
        self.reference_library_size: float | None = reference_library_size
        self.metacell_tf_agg: MetacellTFAgg = metacell_tf_agg
        self.peak_batch_size: int = max(1, int(peak_batch_size))
        self.cell_chunk_size: int = max(1, int(cell_chunk_size))
        self.device: str | None = device

    def _ensure_bundle(self) -> SequoiaModelBundle:
        """Thread-safely resolve or lazily load the `SequoiaModelBundle`."""
        if self._bundle is not None:
            return self._bundle
        with self._bundle_lock:
            if self._bundle is not None:
                return self._bundle

            if isinstance(self._raw_model, SequoiaModelBundle):
                self._bundle = self._raw_model
            elif self._raw_model is not None and hasattr(self._raw_model, "accessibility"):
                self._bundle = SequoiaModelBundle.from_joint_model(self._raw_model)
            elif self._raw_model is not None:
                # Bare AccessibilityModel (or duck-typed mock module).
                if self._explicit_tf_names is None:
                    raise ValueError(
                        "Passing a bare AccessibilityModel requires `tf_names` (ordered TF symbols)."
                    )
                resolved_tfs = _resolve_tf_name_list(self._explicit_tf_names, {})
                n_tfs = len(resolved_tfs)
                tf_mean = (
                    np.asarray(self._explicit_tf_mean, dtype=np.float32)
                    if self._explicit_tf_mean is not None
                    else np.zeros(n_tfs, dtype=np.float32)
                )
                tf_std = (
                    np.asarray(self._explicit_tf_std, dtype=np.float32)
                    if self._explicit_tf_std is not None
                    else np.ones(n_tfs, dtype=np.float32)
                )
                log_lib_ref = (
                    float(self._explicit_log_lib_ref)
                    if self._explicit_log_lib_ref is not None
                    else float(getattr(self._raw_model, "log_n_peaks", 0.0))
                )
                if hasattr(self._raw_model, "eval"):
                    self._raw_model.eval()
                weights_digest = _model_weights_digest(
                    self._raw_model,
                    tf_names=resolved_tfs,
                    tf_mean=tf_mean,
                    tf_std=tf_std,
                    acc_log_lib_reference=log_lib_ref,
                )
                fingerprint = hashlib.sha256(
                    json.dumps(
                        {
                            "cls": type(self._raw_model).__name__,
                            "tf_names": list(resolved_tfs),
                            "seq_len": self._explicit_seq_len,
                            "weights_digest": weights_digest,
                        },
                        sort_keys=True,
                    ).encode()
                ).hexdigest()[:16]
                self._bundle = SequoiaModelBundle(
                    accessibility_model=self._raw_model,
                    tf_names=resolved_tfs,
                    tf_mean=tf_mean,
                    tf_std=tf_std,
                    acc_log_lib_reference=log_lib_ref,
                    seq_len=self._explicit_seq_len,
                    model_fingerprint=fingerprint,
                )
            else:
                assert self._checkpoint_path is not None
                self._bundle = SequoiaModelBundle.from_checkpoint(
                    self._checkpoint_path,
                    data=self._checkpoint_data,
                    tf_names=self._explicit_tf_names,
                    device=self.device,
                    acc_log_lib_reference=self._explicit_log_lib_ref,
                )

            if self._explicit_seq_len is not None and self._bundle.seq_len is None:
                self._bundle.seq_len = int(self._explicit_seq_len)

        return self._bundle

    def _metadata_cache_path(self) -> Path | None:
        return (self.cache_dir / "sequoia_track_metadata.csv") if self.cache_dir else None

    def _prepare_peak_features(
        self,
        peaks_df: pd.DataFrame,
        bundle: SequoiaModelBundle,
    ) -> tuple[np.ndarray, bool, str]:
        """Build peak input array `(P, ...)` and return `(array, is_precomputed_embedding, digest)`.

        Uses:
          1. Explicit `self.peak_embeddings` (array or `.npz`), OR
          2. On-the-fly one-hot DNA windows from `self.genome_fasta` (or the encoder's FASTA)
             when `accessibility_model.has_backbone` is `True`, OR
          3. The encoder's `.features(peak_names)` if available (e.g., `SequenceEmbeddings`).
        """
        acc_model = bundle.accessibility_model
        has_backbone = bool(getattr(acc_model, "has_backbone", False))

        if self.peak_embeddings is not None:
            features = load_sequoia_peak_embeddings(
                self.peak_embeddings,
                peaks_df,
                standardize=self.standardize_embeddings,
                standardize_stats_path=self.standardize_stats_path,
            )
            return features, not has_backbone, _array_digest(features)

        if has_backbone:
            fasta_path = self.genome_fasta
            if fasta_path is None:
                enc_fasta = getattr(bundle.sequence_encoder, "genome_fasta", None)
                if enc_fasta is not None:
                    fasta_path = Path(str(enc_fasta))
            if fasta_path is None:
                raise ValueError(
                    "Sequoia model uses an on-the-fly sequence backbone and requires "
                    "`genome_fasta` (path to e.g. `hg38.fa`) or precomputed `peak_embeddings`."
                )
            effective_seq_len = (
                bundle.seq_len
                if bundle.seq_len is not None
                else int(getattr(bundle.sequence_encoder, "seq_len", 2114))
            )
            windows = extract_peak_one_hot_windows(peaks_df, fasta_path, seq_len=effective_seq_len)
            return windows, False, _array_digest(windows)

        if bundle.sequence_encoder is not None and hasattr(bundle.sequence_encoder, "features"):
            coord_names = _canonical_peak_names(peaks_df)
            features = np.asarray(bundle.sequence_encoder.features(coord_names), dtype=np.float32)
            return features, True, _array_digest(features)

        raise ValueError(
            "Pretrained Sequoia model expects precomputed peak embeddings: pass "
            "`peak_embeddings` (NumPy array or `.npz` from `sequoia-pp alphagenome`)."
        )

    def _prepare_motif_matrix(
        self,
        peaks_df: pd.DataFrame,
        bundle: SequoiaModelBundle,
    ) -> Float32Array | None:
        """Load aligned motif scores `(P, M)` if the Sequoia model has an active TF-binding path."""
        if not bool(getattr(bundle.accessibility_model, "needs_motifs", False)):
            return None
        if self.motifs is None:
            raise ValueError(
                "This Sequoia accessibility model has `tf_binding` enabled (`needs_motifs=True`) "
                "and requires `motifs` (path to `sequoia-pp motifs` `.npz` or `(n_peaks, n_motifs)` array)."
            )
        return load_sequoia_motif_matrix(self.motifs, peaks_df)

    def _is_torch_module(self, module: Any) -> bool:
        """Return `True` if `module` is a PyTorch `nn.Module`."""
        try:
            torch = importlib.import_module("torch")
        except ImportError:
            return False
        return isinstance(module, torch.nn.Module)

    def _score_matrix(
        self,
        tf_matrix: Float32Array,
        peaks_df: pd.DataFrame,
        bundle: SequoiaModelBundle,
        *,
        peak_inputs: np.ndarray | None = None,
        is_precomputed: bool | None = None,
        motif_matrix: Float32Array | None = None,
        show_progress: bool = True,
    ) -> Float32Array:
        """Run batched Sequoia Part 1 accessibility inference returning `(N_obs, N_peaks)` rates."""
        if peak_inputs is None or is_precomputed is None:
            peak_inputs, is_precomputed, _ = self._prepare_peak_features(peaks_df, bundle)
        if motif_matrix is None:
            motif_matrix = self._prepare_motif_matrix(peaks_df, bundle)

        n_obs = tf_matrix.shape[0]
        n_peaks = len(peaks_df)
        acc_model = bundle.accessibility_model

        if self._is_torch_module(acc_model):
            return self._score_matrix_torch(
                acc_model=acc_model,
                tf_matrix=tf_matrix,
                peak_inputs=peak_inputs,
                is_precomputed=is_precomputed,
                motif_matrix=motif_matrix,
                bundle=bundle,
                show_progress=show_progress,
            )

        # Pure-NumPy duck-typed path (used by MockSequoiaAccessibilityModel & lightweight adapters).
        return self._score_matrix_numpy(
            acc_model=acc_model,
            tf_matrix=tf_matrix,
            peak_inputs=peak_inputs,
            is_precomputed=is_precomputed,
            motif_matrix=motif_matrix,
            bundle=bundle,
            n_obs=n_obs,
            n_peaks=n_peaks,
            show_progress=show_progress,
        )

    def _score_matrix_numpy(
        self,
        *,
        acc_model: Any,
        tf_matrix: Float32Array,
        peak_inputs: np.ndarray,
        is_precomputed: bool,
        motif_matrix: Float32Array | None,
        bundle: SequoiaModelBundle,
        n_obs: int,
        n_peaks: int,
        show_progress: bool,
    ) -> Float32Array:
        """Pure-NumPy batched inference mirroring `JointModel._acc_block`."""
        cell_input_layer = getattr(acc_model, "cell_input_layer", None)
        if cell_input_layer is not None:
            cell_emb = np.asarray(cell_input_layer(tf_matrix), dtype=np.float32)
        else:
            cell_emb = np.asarray((tf_matrix - bundle.tf_mean) / bundle.tf_std, dtype=np.float32)
        if bundle.n_covariates > 0:
            cov_zeros = np.zeros((n_obs, bundle.n_covariates), dtype=np.float32)
            cell_emb = np.concatenate([cell_emb, cov_zeros], axis=1)

        needs_motifs = bool(getattr(acc_model, "needs_motifs", False))
        log_lib_all = np.full(n_obs, bundle.acc_log_lib_reference, dtype=np.float32)

        rates = np.empty((n_obs, n_peaks), dtype=np.float32)
        n_batches = max(1, (n_peaks + self.peak_batch_size - 1) // self.peak_batch_size)
        progress = tqdm(
            total=n_batches,
            desc="Sequoia accessibility prediction",
            disable=not show_progress,
        )
        try:
            for peak_start in range(0, n_peaks, self.peak_batch_size):
                peak_end = min(peak_start + self.peak_batch_size, n_peaks)
                batch_inputs = peak_inputs[peak_start:peak_end]
                peak_emb = (
                    batch_inputs.astype(np.float32, copy=False)
                    if is_precomputed
                    else np.asarray(acc_model.embed(batch_inputs), dtype=np.float32)
                )
                batch_motifs = (
                    motif_matrix[peak_start:peak_end] if motif_matrix is not None else None
                )
                for cell_start in range(0, n_obs, self.cell_chunk_size):
                    cell_end = min(cell_start + self.cell_chunk_size, n_obs)
                    log_rates = np.asarray(
                        acc_model(
                            None,
                            cell_emb_batch=cell_emb[cell_start:cell_end],
                            log_lib_batch=log_lib_all[cell_start:cell_end],
                            motif_rows=batch_motifs,
                            tf_batch=tf_matrix[cell_start:cell_end] if needs_motifs else None,
                            peak_emb=peak_emb,
                        ),
                        dtype=np.float32,
                    )
                    rates[cell_start:cell_end, peak_start:peak_end] = np.exp(log_rates).T
                progress.update(1)
        finally:
            progress.close()
        return rates

    def _score_matrix_torch(
        self,
        *,
        acc_model: Any,
        tf_matrix: Float32Array,
        peak_inputs: np.ndarray,
        is_precomputed: bool,
        motif_matrix: Float32Array | None,
        bundle: SequoiaModelBundle,
        show_progress: bool,
    ) -> Float32Array:
        """PyTorch batched inference mirroring `sequoia.api.inference.InferenceMixin.predict`."""
        torch = _import_torch()
        acc_model.eval()
        first_param = next(acc_model.parameters(), None)
        model_device = (
            torch.device(self.device)
            if self.device is not None
            else (first_param.device if first_param is not None else torch.device("cpu"))
        )
        if first_param is not None and first_param.device != model_device:
            acc_model.to(model_device)

        n_obs = tf_matrix.shape[0]
        n_peaks = peak_inputs.shape[0]
        needs_motifs = bool(getattr(acc_model, "needs_motifs", False))

        tf_np = np.asarray(tf_matrix, dtype=np.float32)
        tf_mean_t = torch.from_numpy(bundle.tf_mean).to(model_device)
        tf_std_t = torch.from_numpy(bundle.tf_std).to(model_device)

        with torch.no_grad():
            cell_input_layer = getattr(acc_model, "cell_input_layer", None)
            rates = np.empty((n_obs, n_peaks), dtype=np.float32)
            n_batches = max(1, (n_peaks + self.peak_batch_size - 1) // self.peak_batch_size)
            progress = tqdm(
                total=n_batches,
                desc="Sequoia accessibility prediction",
                disable=not show_progress,
            )
            try:
                for peak_start in range(0, n_peaks, self.peak_batch_size):
                    peak_end = min(peak_start + self.peak_batch_size, n_peaks)
                    batch_x = torch.from_numpy(
                        np.asarray(peak_inputs[peak_start:peak_end], dtype=np.float32)
                    ).to(model_device)
                    peak_emb = batch_x if is_precomputed else acc_model.embed(batch_x)
                    batch_motifs = (
                        torch.from_numpy(motif_matrix[peak_start:peak_end]).to(model_device)
                        if motif_matrix is not None
                        else None
                    )
                    for cell_start in range(0, n_obs, self.cell_chunk_size):
                        cell_end = min(cell_start + self.cell_chunk_size, n_obs)
                        tf_chunk = torch.from_numpy(tf_np[cell_start:cell_end]).to(model_device)
                        if cell_input_layer is not None:
                            cell_emb_chunk = cell_input_layer(tf_chunk)
                        else:
                            cell_emb_chunk = (tf_chunk - tf_mean_t) / tf_std_t
                        if bundle.n_covariates > 0:
                            cov_zeros = torch.zeros(
                                (cell_end - cell_start, bundle.n_covariates),
                                dtype=cell_emb_chunk.dtype,
                                device=model_device,
                            )
                            cell_emb_chunk = torch.cat([cell_emb_chunk, cov_zeros], dim=1)
                        log_lib_chunk = torch.full(
                            (cell_end - cell_start,),
                            float(bundle.acc_log_lib_reference),
                            dtype=torch.float32,
                            device=model_device,
                        )
                        log_rates = acc_model(
                            None,
                            cell_emb_batch=cell_emb_chunk,
                            log_lib_batch=log_lib_chunk,
                            motif_rows=batch_motifs,
                            tf_batch=tf_chunk if needs_motifs else None,
                            peak_emb=peak_emb,
                        )
                        rates[cell_start:cell_end, peak_start:peak_end] = (
                            torch.exp(log_rates.float()).cpu().numpy().T
                        )
                    progress.update(1)
            finally:
                progress.close()
        return rates

    def _compute_metacell_tf_matrix(
        self,
        conditioning_adatas: dict[str, ad.AnnData],
        metacell_names: Sequence[str],
        bundle: SequoiaModelBundle,
    ) -> Float32Array:
        """Compute `(K_metacells, n_tfs)` Sequoia `log1p`-normalized TF expression matrix."""
        if not metacell_names:
            return np.zeros((0, len(bundle.tf_names)), dtype=np.float32)

        # Compute one shared median library size across all conditioning cells so metacells are
        # normalized onto the exact same scale.
        if self.reference_library_size is not None:
            shared_target_lib = float(self.reference_library_size)
        else:
            all_libs = np.concatenate(
                [_cell_library_sizes(conditioning_adatas[mc]) for mc in metacell_names]
            )
            positive_libs = all_libs[all_libs > 0]
            shared_target_lib = float(np.median(positive_libs)) if positive_libs.size > 0 else 1e4

        rows: list[Float32Array] = []
        warned = False
        for mc_name in metacell_names:
            cond_adata = conditioning_adatas[mc_name]
            if self.metacell_tf_agg == "mean_log1p":
                cell_tf, missing = extract_sequoia_tf_expression(
                    cond_adata,
                    bundle.tf_names,
                    gene_symbol_col=self.gene_symbol_col,
                    reference_library_size=shared_target_lib,
                    warn_on_missing=not warned,
                )
                warned = warned or bool(missing)
                rows.append(np.asarray(cell_tf.mean(axis=0), dtype=np.float32))
            else:
                # Pseudobulk: sum raw counts across the metacell's cells, then normalize + log1p.
                count_csr = as_csr_matrix(cond_adata.X, dtype=np.float32)
                summed_counts = np.asarray(count_csr.sum(axis=0), dtype=np.float32)
                pb_adata = ad.AnnData(
                    X=sp.csr_matrix(summed_counts),
                    obs=pd.DataFrame(index=[mc_name]),
                    var=as_dataframe(cond_adata.var).copy(),
                )
                pb_tf, missing = extract_sequoia_tf_expression(
                    pb_adata,
                    bundle.tf_names,
                    gene_symbol_col=self.gene_symbol_col,
                    reference_library_size=shared_target_lib,
                    warn_on_missing=not warned,
                )
                warned = warned or bool(missing)
                rows.append(pb_tf[0])

        return np.vstack(rows).astype(np.float32, copy=False)

    def _cache_path(
        self,
        tf_matrix: Float32Array,
        peaks_df: pd.DataFrame,
        bundle: SequoiaModelBundle,
        *,
        mode: str,
        peak_features_digest: str,
        motif_digest: str | None,
    ) -> Path | None:
        """Build a content-addressed cache path isolated from AlphaGenome 2 cache files."""
        if self.cache_dir is None:
            return None
        peaks_payload = [
            (str(row["chrom"]), int(row["start"]), int(row["end"]))
            for _, row in peaks_df.iterrows()
        ]
        norm_hasher = hashlib.sha256()
        norm_hasher.update(json.dumps(list(bundle.tf_names)).encode())
        norm_hasher.update(np.ascontiguousarray(bundle.tf_mean, dtype=np.float32).tobytes())
        norm_hasher.update(np.ascontiguousarray(bundle.tf_std, dtype=np.float32).tobytes())
        norm_hasher.update(
            f"{float(bundle.acc_log_lib_reference):.8g}|cov={int(bundle.n_covariates)}".encode()
        )
        key_payload = {
            "v": 4,
            "backend": "sequoia",
            "mode": mode,
            "predictor": self.predictor_id,
            "model_fingerprint": bundle.model_fingerprint,
            "bundle_norm_digest": norm_hasher.hexdigest()[:16],
            "metacell_tf_agg": self.metacell_tf_agg,
            "tf_digest": _array_digest(tf_matrix),
            "peaks_digest": hashlib.sha256(json.dumps(peaks_payload).encode()).hexdigest()[:20],
            "peak_features_digest": peak_features_digest,
            "motif_digest": motif_digest or "",
            "seq_len": bundle.seq_len,
            "standardize_embeddings": self.standardize_embeddings,
        }
        digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode()).hexdigest()[:20]
        return self.cache_dir / f"sequoia_{mode}__{digest}.npz"

    def _load_valid_sequoia_cache(
        self,
        cache_path: Path,
        expected_shape: tuple[int, ...],
    ) -> Float32Array | None:
        """Load cached Sequoia predictions if intact and matching `expected_shape`."""
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if "scores" not in cached.files:
                    return None
                arr = np.asarray(cached["scores"], dtype=np.float32).copy()
            if arr.shape != expected_shape or not np.all(np.isfinite(arr)):
                return None
            return arr
        except Exception:
            return None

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
        """Predict `(K_metacells, N_peaks, 1)` Sequoia accessibility scores with disk caching."""
        _ = (windows, max_workers)  # Sequoia scores peaks directly without 1-Mb windows.
        bundle = self._ensure_bundle()
        track_metadata = pd.DataFrame(_SEQUOIA_TRACK_METADATA)
        self.last_track_metadata = track_metadata.copy()

        n_metacells = len(metacell_names)
        n_peaks = len(peaks_df)
        if n_metacells == 0 or n_peaks == 0:
            return MetacellPredictionResult(
                all_channel_scores=np.zeros((n_metacells, n_peaks, 1), dtype=np.float32),
                track_metadata=track_metadata,
                metacell_names=list(metacell_names),
                api_calls_made=0,
                cache_hits=0,
            )

        tf_matrix = self._compute_metacell_tf_matrix(conditioning_adatas, metacell_names, bundle)
        peak_inputs, is_precomputed, peak_features_digest = self._prepare_peak_features(
            peaks_df, bundle
        )
        motif_matrix = self._prepare_motif_matrix(peaks_df, bundle)
        motif_digest = _array_digest(motif_matrix) if motif_matrix is not None else None
        cache_path = self._cache_path(
            tf_matrix,
            peaks_df,
            bundle,
            mode="metacell",
            peak_features_digest=peak_features_digest,
            motif_digest=motif_digest,
        )
        meta_path = self._metadata_cache_path()

        calls_before = self.api_calls_made
        hits_before = self.cache_hits

        cached_scores = (
            self._load_valid_sequoia_cache(cache_path, (n_metacells, n_peaks, 1))
            if cache_path is not None and cache_path.exists()
            else None
        )
        if cached_scores is not None:
            all_scores = cached_scores
            self.cache_hits += 1
        else:
            if cache_path is not None and cache_path.exists():
                cache_path.unlink(missing_ok=True)
            rates = self._score_matrix(
                tf_matrix=tf_matrix,
                peaks_df=peaks_df,
                bundle=bundle,
                peak_inputs=peak_inputs,
                is_precomputed=is_precomputed,
                motif_matrix=motif_matrix,
                show_progress=show_progress,
            )
            all_scores = rates[:, :, None]
            self.api_calls_made += 1
            if cache_path is not None:
                tmp_npz = cache_path.with_name(
                    f"{cache_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
                )
                np.savez_compressed(tmp_npz, scores=all_scores)
                tmp_npz.replace(cache_path)
            if meta_path is not None and not meta_path.exists():
                tmp_meta = meta_path.with_name(
                    f"{meta_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.csv"
                )
                track_metadata.to_csv(tmp_meta, index=False)
                tmp_meta.replace(meta_path)

        return MetacellPredictionResult(
            all_channel_scores=all_scores,
            track_metadata=track_metadata,
            metacell_names=list(metacell_names),
            api_calls_made=self.api_calls_made - calls_before,
            cache_hits=self.cache_hits - hits_before,
        )

    def predict_cells(
        self,
        rna_adata: ad.AnnData,
        peaks_df: pd.DataFrame,
        *,
        analysis_adata: ad.AnnData | None = None,
        smooth_tf_knn: bool = False,
        smooth_tf_steps: int = 1,
        show_progress: bool = True,
    ) -> ad.AnnData:
        """Predict single-cell ATAC profiles `(N_cells, N_peaks)` directly without metacells.

        Args:
            rna_adata: Raw UMI count `AnnData` (`n_cells x n_genes`).
            peaks_df: Target peak DataFrame (`peak_id`, `chrom`, `start`, `end`, ...).
            analysis_adata: Optional preprocessed RNA `AnnData` holding `obsp["connectivities"]`
                (required when `smooth_tf_knn=True`).
            smooth_tf_knn: Whether to denoise TF inputs along the RNA kNN graph (analogous to
                Sequoia's `tf_input.smoothing = "tf_knn"`).
            smooth_tf_steps: Number of kNN averaging steps when `smooth_tf_knn=True`.
            show_progress: Whether to show a tqdm progress bar over peak batches.

        Returns:
            Single-cell predicted ATAC `AnnData` matching `propagate_to_single_cells` schema
            (`X`, `layers["log1p"]`, `layers["zscore"]`, `uns["rna2atac"]`).
        """
        bundle = self._ensure_bundle()
        tf_matrix, _ = extract_sequoia_tf_expression(
            rna_adata,
            bundle.tf_names,
            gene_symbol_col=self.gene_symbol_col,
            reference_library_size=self.reference_library_size,
        )
        if smooth_tf_knn:
            if analysis_adata is None or "connectivities" not in analysis_adata.obsp:
                raise ValueError(
                    "`smooth_tf_knn=True` requires `analysis_adata` with `obsp['connectivities']`."
                )
            tf_matrix = smooth_tf_expression_knn(
                tf_matrix,
                analysis_adata.obsp["connectivities"],
                n_steps=smooth_tf_steps,
                include_self=True,
            )

        peak_inputs, is_precomputed, peak_features_digest = self._prepare_peak_features(
            peaks_df, bundle
        )
        motif_matrix = self._prepare_motif_matrix(peaks_df, bundle)
        motif_digest = _array_digest(motif_matrix) if motif_matrix is not None else None
        cache_path = self._cache_path(
            tf_matrix,
            peaks_df,
            bundle,
            mode="single_cell",
            peak_features_digest=peak_features_digest,
            motif_digest=motif_digest,
        )
        cached_rates = (
            self._load_valid_sequoia_cache(cache_path, (rna_adata.n_obs, len(peaks_df)))
            if cache_path is not None and cache_path.exists()
            else None
        )
        if cached_rates is not None:
            rates = cached_rates
            self.cache_hits += 1
        else:
            if cache_path is not None and cache_path.exists():
                cache_path.unlink(missing_ok=True)
            rates = self._score_matrix(
                tf_matrix=tf_matrix,
                peaks_df=peaks_df,
                bundle=bundle,
                peak_inputs=peak_inputs,
                is_precomputed=is_precomputed,
                motif_matrix=motif_matrix,
                show_progress=show_progress,
            )
            self.api_calls_made += 1
            if cache_path is not None:
                tmp_npz = cache_path.with_name(
                    f"{cache_path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
                )
                np.savez_compressed(tmp_npz, scores=rates)
                tmp_npz.replace(cache_path)

        obs_df = as_dataframe(rna_adata.obs).copy()
        var_df = peaks_df.copy()
        if "peak_id" in var_df.columns:
            var_df.index = var_df["peak_id"].astype(str)
        var_df.index.name = "peak_id"

        pred_adata = ad.AnnData(X=rates, obs=obs_df, var=var_df)
        log1p_matrix = np.log1p(np.maximum(rates, 0.0)).astype(np.float64)
        pred_adata.layers["log1p"] = log1p_matrix.astype(np.float32)
        pred_adata.layers["zscore"] = column_zscore(log1p_matrix).astype(np.float32)
        pred_adata.uns["rna2atac"] = {
            "backend": "sequoia",
            "protocol": str(self.protocol),
            "weight_method": "direct_single_cell",
            "smooth_tf_knn": bool(smooth_tf_knn),
        }
        return pred_adata


def _array_digest(array: np.ndarray) -> str:
    """Compute a compact deterministic SHA-256 digest of a NumPy array's shape, dtype, and bytes."""
    contiguous = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(f"{contiguous.shape}|{contiguous.dtype}|".encode())
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()[:20]


class MockSequoiaAccessibilityModel:
    """Pure-NumPy mock implementing `SequoiaAccessibilityProtocol` for offline testing.

    Mirrors the exact tensor shapes and forward contract of `sequoia.models.accessibility.AccessibilityModel`:
      - Accepts precomputed peak embeddings `(B, d_seq)` OR one-hot DNA windows `(B, seq_len, 4)`
        (when `has_backbone=True`), embedding sequences deterministically via `embed(...)`.
      - Computes FiLM-style multiplicative modulation of peak program features by z-scored TF
        expression (`cell_emb_batch`), plus an optional motif x TF binding term (`needs_motifs=True`),
        plus `log_lib_batch - log_n_peaks` clamped to `[-log_rate_clamp, +log_rate_clamp]`.
    """

    def __init__(
        self,
        tf_to_program_matrix: np.ndarray,
        *,
        n_peaks: int,
        has_backbone: bool = False,
        needs_motifs: bool = False,
        motif_weights: np.ndarray | None = None,
        log_rate_clamp: float = 15.0,
        noise_std: float = 0.03,
        seed: int = 42,
    ) -> None:
        self.tf_to_program = np.asarray(tf_to_program_matrix, dtype=np.float32)
        self.has_backbone: bool = bool(has_backbone)
        self.needs_motifs: bool = bool(needs_motifs)
        self.motif_weights: Float32Array | None = (
            np.asarray(motif_weights, dtype=np.float32) if motif_weights is not None else None
        )
        self.log_n_peaks: float = float(np.log(max(1, int(n_peaks))))
        self.log_rate_clamp: float = float(log_rate_clamp)
        self.noise_std: float = float(noise_std)
        self.seed: int = int(seed)
        self.cell_input_layer: Any = None
        self.fusion_enabled: bool = True

    def eval(self) -> MockSequoiaAccessibilityModel:
        """No-op `.eval()` mirroring `torch.nn.Module.eval()`."""
        return self

    def embed(self, sequence: np.ndarray) -> Float32Array:
        """Embed `(B, seq_len, 4)` one-hot DNA windows into `(B, d_seq)` peak features.

        Reads the base-composition + positional k-mer summary of each window so sequences
        carry deterministic program signatures without requiring PyTorch or Keras.
        """
        seq_arr = np.asarray(sequence, dtype=np.float32)
        if seq_arr.ndim == 2:
            return seq_arr
        # Partition each window into 4 spatial bins x 4 bases = 16 deterministic sequence features,
        # then map to the latent program dimension + constitutive baseline channel.
        n_batch, seq_len, _ = seq_arr.shape
        n_programs = self.tf_to_program.shape[1]
        n_chunks = max(1, n_programs + 1)
        chunk_edges = np.linspace(0, seq_len, n_chunks + 1, dtype=int)
        emb = np.zeros((n_batch, n_programs + 1), dtype=np.float32)
        for chunk_idx in range(n_chunks):
            start_bp, end_bp = int(chunk_edges[chunk_idx]), int(chunk_edges[chunk_idx + 1])
            window_slice = seq_arr[:, start_bp:end_bp, :]
            # Recover non-negative program/baseline amplitude from chunk GC enrichment.
            gc_frac = window_slice[:, :, 1].mean(axis=1) + window_slice[:, :, 2].mean(axis=1)
            emb[:, chunk_idx] = np.maximum(0.0, (gc_frac - 0.35) / 0.55) * 4.5
        return emb

    def __call__(
        self,
        sequence: np.ndarray | None,
        cell_emb_batch: np.ndarray,
        log_lib_batch: np.ndarray,
        motif_rows: np.ndarray | None = None,
        tf_batch: np.ndarray | None = None,
        peak_emb: np.ndarray | None = None,
    ) -> Float32Array:
        """Predict `(B_peaks, N_cells)` log accessibility rates."""
        if peak_emb is None:
            if sequence is None:
                raise ValueError("Pass either `sequence` or `peak_emb`.")
            peak_emb = self.embed(sequence)
        peak_arr = np.asarray(peak_emb, dtype=np.float32)
        if peak_arr.ndim == 3:
            peak_arr = peak_arr.mean(axis=1)

        cell_arr = np.asarray(cell_emb_batch, dtype=np.float32)
        log_lib_arr = np.asarray(log_lib_batch, dtype=np.float32)

        # Peak embedding layout: columns 0..K-1 hold program weights; last column holds baseline.
        n_programs = self.tf_to_program.shape[1]
        if peak_arr.shape[1] < n_programs + 1:
            raise ValueError(
                f"Expected peak_emb width >= {n_programs + 1}, got {peak_arr.shape[1]}."
            )
        peak_program_weights = peak_arr[:, :n_programs]
        peak_baseline = peak_arr[:, n_programs : n_programs + 1]

        # Cell tower: project z-scored TFs to sharp non-negative program activations (FiLM gate).
        cell_program_logits = 3.0 * (cell_arr @ self.tf_to_program)
        shifted = cell_program_logits - cell_program_logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        cell_programs = exp_logits / np.clip(exp_logits.sum(axis=1, keepdims=True), 1e-8, None)

        rate = np.maximum(peak_baseline + peak_program_weights @ cell_programs.T, 1e-3)
        log_rate = np.log(rate)

        if self.needs_motifs:
            if motif_rows is None or tf_batch is None:
                raise ValueError("tf_binding model needs motif_rows and tf_batch")
            motifs_arr = np.asarray(motif_rows, dtype=np.float32)
            tf_arr = np.asarray(tf_batch, dtype=np.float32)
            if self.motif_weights is not None:
                # (B, M) @ (M, J) @ (J, N) -> (B, N)
                binding_term = (motifs_arr @ self.motif_weights) @ tf_arr.T
            else:
                binding_term = np.zeros_like(log_rate)
            log_rate = log_rate + 0.15 * np.tanh(binding_term)

        if self.noise_std > 0:
            key = f"{self.seed}|{_array_digest(peak_arr)}|{_array_digest(cell_arr)}"
            seed_int = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed_int)
            log_rate = log_rate + rng.normal(0.0, self.noise_std, size=log_rate.shape).astype(
                np.float32
            )

        log_rate = log_rate + log_lib_arr[None, :] - self.log_n_peaks
        return np.clip(log_rate, -self.log_rate_clamp, self.log_rate_clamp).astype(np.float32)


class MockSequoiaATACPredictor(SequoiaATACPredictor):
    """Offline mock Sequoia Part 1 predictor wired through the full `SequoiaATACPredictor` path.

    Builds a synthetic pretrained `SequoiaModelBundle` whose TF list (`MOCKG000`...) and
    precomputed peak embeddings (or FASTA sequences) mirror `generate_mock_multiome()`,
    exercising real TF-symbol lookup, library normalization, z-scoring, batched scoring,
    content-addressed disk caching, metacell propagation, and direct single-cell inference.
    """

    def __init__(
        self,
        peaks_df: pd.DataFrame,
        tf_to_peak_weights: np.ndarray,
        constitutive_baseline: np.ndarray,
        *,
        tf_names: Sequence[str] | None = None,
        rna_for_stats: ad.AnnData | None = None,
        genome_fasta: str | Path | None = None,
        seq_len: int = 256,
        motifs: np.ndarray | None = None,
        gene_symbol_col: str | None = None,
        metacell_tf_agg: MetacellTFAgg = "mean_log1p",
        peak_batch_size: int = 64,
        cell_chunk_size: int = 256,
        noise_std: float = 0.03,
        protocol: ProtocolChoice | str = "sequoia",
        cache_dir: str | Path | None = None,
        seed: int = 42,
    ) -> None:
        tf_to_peak = np.asarray(tf_to_peak_weights, dtype=np.float32)
        baseline = np.asarray(constitutive_baseline, dtype=np.float32).ravel()
        n_programs, n_peaks = tf_to_peak.shape
        if len(peaks_df) != n_peaks or len(baseline) != n_peaks:
            raise ValueError(
                f"Shape mismatch: peaks_df={len(peaks_df)}, tf_to_peak={tf_to_peak.shape}, "
                f"constitutive_baseline={baseline.shape}."
            )

        # Default TF symbols match the marker modules generated by `generate_mock_multiome`.
        genes_per_program = 15
        if tf_names is None:
            resolved_tf_names = tuple(
                f"MOCKG{gene_idx:03d}" for gene_idx in range(n_programs * genes_per_program)
            )
        else:
            resolved_tf_names = tuple(str(name) for name in tf_names)
        n_tfs = len(resolved_tf_names)

        tf_to_program = np.zeros((n_tfs, n_programs), dtype=np.float32)
        block_size = max(1, n_tfs // n_programs)
        for prog_idx in range(n_programs):
            start_col = prog_idx * block_size
            end_col = n_tfs if prog_idx == n_programs - 1 else min(n_tfs, start_col + block_size)
            if end_col > start_col:
                tf_to_program[start_col:end_col, prog_idx] = 1.0 / float(end_col - start_col)

        if rna_for_stats is not None:
            tf_train, _ = extract_sequoia_tf_expression(
                rna_for_stats,
                resolved_tf_names,
                gene_symbol_col=gene_symbol_col,
                warn_on_missing=False,
            )
            tf_mean = tf_train.mean(axis=0).astype(np.float32)
            tf_std = np.clip(tf_train.std(axis=0), 1e-2, None).astype(np.float32)
        else:
            tf_mean = np.zeros(n_tfs, dtype=np.float32)
            tf_std = np.ones(n_tfs, dtype=np.float32)

        use_fasta = genome_fasta is not None
        motif_weights: np.ndarray | None = None
        if motifs is not None:
            n_motifs = int(np.asarray(motifs).shape[1])
            rng = np.random.default_rng(seed)
            motif_weights = rng.normal(0.0, 0.25, size=(n_motifs, n_tfs)).astype(np.float32)

        mock_acc_model = MockSequoiaAccessibilityModel(
            tf_to_program_matrix=tf_to_program,
            n_peaks=n_peaks,
            has_backbone=use_fasta,
            needs_motifs=motifs is not None,
            motif_weights=motif_weights,
            noise_std=noise_std,
            seed=seed,
        )

        # Precomputed peak embeddings carry [tf_to_peak.T, baseline] unless testing FASTA backbone.
        precomputed_emb: Float32Array | None = None
        if not use_fasta:
            precomputed_emb = np.hstack([tf_to_peak.T, baseline[:, None]]).astype(np.float32)

        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "mock_sequoia": True,
                    "seed": int(seed),
                    "n_peaks": int(n_peaks),
                    "n_tfs": int(n_tfs),
                    "use_fasta": bool(use_fasta),
                    "seq_len": int(seq_len) if use_fasta else None,
                    "noise_std": float(noise_std),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:16]

        bundle = SequoiaModelBundle(
            accessibility_model=mock_acc_model,
            tf_names=resolved_tf_names,
            tf_mean=tf_mean,
            tf_std=tf_std,
            acc_log_lib_reference=float(mock_acc_model.log_n_peaks),
            seq_len=int(seq_len) if use_fasta else None,
            model_fingerprint=fingerprint,
        )

        super().__init__(
            model=bundle,
            genome_fasta=genome_fasta,
            peak_embeddings=precomputed_emb,
            motifs=motifs,
            gene_symbol_col=gene_symbol_col,
            metacell_tf_agg=metacell_tf_agg,
            peak_batch_size=peak_batch_size,
            cell_chunk_size=cell_chunk_size,
            protocol=protocol,
            cache_dir=cache_dir,
        )


def write_mock_genome_fasta(
    peaks_df: pd.DataFrame,
    fasta_path: str | Path,
    *,
    tf_to_peak_weights: np.ndarray | None = None,
    constitutive_baseline: np.ndarray | None = None,
    seq_len: int = 256,
    seed: int = 42,
) -> Path:
    """Write a compact synthetic FASTA covering all `peaks_df` coordinates for offline tests.

    Encodes subtle GC-content signatures into each peak window when `tf_to_peak_weights` is
    provided so `MockSequoiaAccessibilityModel(has_backbone=True)` recovers program-specific
    accessibility directly from DNA sequence windows via `pyfaidx`.
    """
    out_path = Path(fasta_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Determine required contig lengths per chromosome (just past the rightmost peak window).
    contig_max_end: dict[str, int] = {}
    half_len = int(seq_len) // 2
    for _, row in peaks_df.iterrows():
        chrom = str(row["chrom"])
        center = (int(row["start"]) + int(row["end"])) // 2
        needed_end = center + half_len + 64
        contig_max_end[chrom] = max(contig_max_end.get(chrom, 0), needed_end)

    # Guard against accidentally writing tens of megabases for full-chromosome GRCh38 coordinates.
    max_needed = max(contig_max_end.values(), default=0)
    if max_needed > 5_000_000:
        raise ValueError(
            f"write_mock_genome_fasta requires compact synthetic coordinates (<= 5 Mb per contig), "
            f"got max coordinate {max_needed:,}. Shift mock peak coordinates near 0 for FASTA tests."
        )

    bases = np.array(list("ACGT"), dtype="S1")
    contigs: dict[str, np.ndarray] = {
        chrom: rng.choice(bases, size=length) for chrom, length in sorted(contig_max_end.items())
    }

    if tf_to_peak_weights is not None:
        w = np.asarray(tf_to_peak_weights, dtype=np.float64)
        n_programs = w.shape[0]
        base_vec = (
            np.asarray(constitutive_baseline, dtype=np.float64)
            if constitutive_baseline is not None
            else np.zeros(len(peaks_df), dtype=np.float64)
        )
        n_chunks = n_programs + 1
        chunk_edges = np.linspace(0, int(seq_len), n_chunks + 1, dtype=int)
        gc_bases = np.array([b"G", b"C"], dtype="S1")
        at_bases = np.array([b"A", b"T"], dtype="S1")

        for peak_idx, (_, row) in enumerate(peaks_df.iterrows()):
            chrom = str(row["chrom"])
            center = (int(row["start"]) + int(row["end"])) // 2
            win_start = max(0, center - half_len)
            seq_buf = contigs[chrom]
            # Encode each program weight + baseline as GC fraction in its spatial chunk.
            feature_vals = np.append(w[:, peak_idx], base_vec[peak_idx])
            norm_vals = np.clip(feature_vals / 4.5, 0.0, 1.0)
            for chunk_idx, strength in enumerate(norm_vals):
                c_start = win_start + int(chunk_edges[chunk_idx])
                c_end = min(len(seq_buf), win_start + int(chunk_edges[chunk_idx + 1]))
                chunk_len = c_end - c_start
                if chunk_len <= 0:
                    continue
                gc_prob = 0.35 + 0.55 * float(strength)
                is_gc = rng.random(chunk_len) < gc_prob
                seq_buf[c_start:c_end] = np.where(
                    is_gc,
                    rng.choice(gc_bases, size=chunk_len),
                    rng.choice(at_bases, size=chunk_len),
                )

    with out_path.open("w", encoding="ascii") as handle:
        for chrom, seq_arr in contigs.items():
            handle.write(f">{chrom}\n")
            seq_str = seq_arr.tobytes().decode("ascii")
            for pos in range(0, len(seq_str), 80):
                handle.write(seq_str[pos : pos + 80] + "\n")

    return out_path
