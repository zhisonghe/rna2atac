"""Generic & multi-sample single-cell multiome benchmark API.

Supports both:
  1. A single `MuData` / `muon` object (in-memory or `.h5mu` file), and
  2. Two `AnnData` objects (in-memory or `.h5ad` files) linked by `.obs_names`.

For multi-sample datasets (`sample_key` with `>= 2` samples), generates metacells and sends
AlphaGenome 2 / Sequoia predictions **strictly per sample**, and benchmarks two complementary
setups:
  - **Setup 1 (`per_sample`):** Benchmarks every sample independently (50/50 disjoint RNA vs. ATAC
    split per sample, simulating matched-sample / split-suspension profiling), then aggregates
    mean +/- std across samples.
  - **Setup 2 (`all_independent`):** Treats all `S` RNA halves and all `S` ATAC halves as `2S`
    independent samples/batches, jointly testing cross-modality alignment and inter-sample batch
    integration.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib
import json
import os
import time
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from alphagenome.models.v2 import dna_client

from rna2atac._blas_guard import ensure_runtime_blas_cap
from rna2atac._matrix import as_csr_matrix, as_dataframe, l2_normalize_rows, valid_label_mask
from rna2atac.ag2_client import AlphaGenome2Predictor, BaseATACPredictor
from rna2atac.api import RNA2ATAC
from rna2atac.ccres import (
    CCREVersion,
    load_encode_ccres,
    map_atac_to_ccres,
    select_da_ccre_windows,
    select_unbiased_ccres,
)
from rna2atac.denoise import KernelType, compute_atac_lsi_embedding, denoise_atac_wknn
from rna2atac.disjoint_benchmark import (
    _ACTIVE_LOG_FILE,
    DisjointIntegrationResult,
    DisjointMultiomeSplit,
    _harmonize_embedding_across_batches,
    _log_progress,
    _redirect_noisy_block_to_log,
    add_scib_minmax_scores,
    evaluate_disjoint_integration,
    run_disjoint_glue_only,
    run_disjoint_vertical_benchmark,
    split_multiome_disjoint,
)
from rna2atac.evaluate import OpenCCRERecoveryResult, evaluate_open_ccre_recovery
from rna2atac.integrate import run_cross_modal_integration_benchmark
from rna2atac.intervals import (
    GRCH38_CHROM_LENGTHS,
    estimate_api_budget,
    pack_peaks_into_intervals,
    parse_peaks,
)
from rna2atac.metacells import SamplingMethod, WeightMethod
from rna2atac.prep import _ENSEMBL_VAR_COL_CANDIDATES, prepare_raw_rna_counts
from rna2atac.propagate import propagate_to_single_cells

BenchmarkSetup = Literal["per_sample", "all_independent"]
WindowSelectionMode = Literal["shared_atac", "per_sample_for_setup1"]
ClusterModality = Literal["wnn", "joint", "rna", "atac"]

_RNA_MOD_CANDIDATES: tuple[str, ...] = (
    "rna",
    "RNA",
    "gex",
    "GEX",
    "gene_expression",
    "Gene Expression",
)
_ATAC_MOD_CANDIDATES: tuple[str, ...] = (
    "atac",
    "ATAC",
    "peaks",
    "Peaks",
    "chromatin",
)


@dataclass
class BenchmarkConfig:
    """Configuration for running the generic single- or multi-sample multiome benchmark."""

    sample_key: str | None = None
    cell_type_key: str | None = "cell_type"
    auto_cluster_single_sample: bool = False
    auto_cluster_modality: ClusterModality = "wnn"
    auto_cluster_resolution: float = 0.6
    evaluate_wnn_clusters: bool = True
    wnn_cluster_resolution: float = 0.6
    rna_mod_key: str | None = None
    atac_mod_key: str | None = None
    rna_counts_layer: str | None = None
    atac_counts_layer: str | None = None
    gene_id_col: str | None = None
    gene_annotation_path: str | Path | None = None
    setups: tuple[BenchmarkSetup, ...] = ("per_sample", "all_independent")
    atac_fraction: float = 0.5
    window_selection_mode: WindowSelectionMode = "shared_atac"
    use_encode_ccres: bool = True
    encode_ccre_version: CCREVersion = "v4"
    encode_ccre_dir: str | Path = "data/encode_ccres"
    ccre_classes: tuple[str, ...] = ("dELS",)
    max_windows: int = 6
    max_ccres_per_window: int | None = 150
    min_ccres_per_window: int = 15
    min_overlap_bp: int = 50
    target_k_per_sample: int | None = None
    cells_per_metacell: int = 80
    min_k_per_sample: int = 8
    max_k_per_sample: int = 30
    min_cells_per_metacell: int = 15
    sampling: SamplingMethod = "core"
    weight_method: WeightMethod = "knn_diffusion"
    top_m: int | None = 4
    protocol: str | None = None
    denoise_atac: bool = True
    include_raw_atac: bool = False
    denoise_k: int = 30
    denoise_steps: int = 2
    denoise_kernel: KernelType = "gaussian"
    feature_scaling: Literal["per_modality", "per_batch"] = "per_modality"
    n_components: int = 20
    harmony_theta: float = 2.0
    include_snapatac2: bool = True
    include_ot: bool = True
    include_glue: bool = False
    glue_max_epochs: int = 80
    run_open_ccre_recovery: bool = False
    open_ccre_chroms: tuple[str, ...] = ("chr22",)
    open_ccre_max_windows: int | None = None
    run_ablations: bool = False
    ablation_k_values: tuple[int, ...] = ()
    ablation_weight_methods: tuple[WeightMethod, ...] = (
        "hard",
        "topk_rbf",
        "gmm",
        "knn_diffusion",
    )
    cache_dir: str | Path | None = None
    output_dir: str | Path | None = None
    log_file: str | Path | None = None
    generate_html_report: bool = True
    save_figures: bool = True
    include_umap_in_report: bool = True
    report_title: str | None = None
    max_workers: int = 4
    dry_run: bool = False
    resume: bool = False
    verbose: bool = True
    seed: int = 42


@dataclass
class PairedWNNGoldStandard:
    """Paired multiome WNN gold-standard reference embedding, UMAP, and ceiling metrics."""

    emb_rna: np.ndarray
    emb_atac: np.ndarray
    umap_coords: np.ndarray | None
    rna_cell_names: list[str]
    atac_cell_names: list[str]
    metrics_cell_type: dict[str, float]
    metrics_wnn: dict[str, float]
    backend: str


@dataclass
class PerSamplePredictionResult:
    """Concatenated single-cell predictions and budget accounting from per-sample inference."""

    pred_atac: ad.AnnData | None
    budget_table: pd.DataFrame
    total_api_calls: int
    api_calls_made: int
    cache_hits: int
    elapsed_s: float


@dataclass
class MultiomeBenchmarkResult:
    """Structured results from `run_multiome_benchmark` across Setup 1 and Setup 2."""

    config: BenchmarkConfig
    samples: list[str]
    budget_table: pd.DataFrame
    setup1_per_sample: pd.DataFrame | None = None
    setup1_summary: pd.DataFrame | None = None
    setup1_results: dict[str, dict[str, DisjointIntegrationResult]] = field(default_factory=dict)
    setup1_raw_per_sample: pd.DataFrame | None = None
    setup1_raw_summary: pd.DataFrame | None = None
    setup1_wnn_per_sample: pd.DataFrame | None = None
    setup1_wnn_summary: pd.DataFrame | None = None
    setup2_summary: pd.DataFrame | None = None
    setup2_results: dict[str, DisjointIntegrationResult] = field(default_factory=dict)
    setup2_raw_summary: pd.DataFrame | None = None
    setup2_wnn_summary: pd.DataFrame | None = None
    open_ccre_recovery: OpenCCRERecoveryResult | None = None
    dataset_summary: pd.DataFrame | None = None
    gold_standard_wnn: PairedWNNGoldStandard | None = None
    ablation_weight_methods: pd.DataFrame | None = None
    ablation_denoising: pd.DataFrame | None = None
    ablation_k_sweep: pd.DataFrame | None = None
    rna_obs_eval: pd.DataFrame | None = None
    atac_obs_eval: pd.DataFrame | None = None
    html_report_path: Path | None = None
    figure_paths: dict[str, Path] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def generate_html_report(
        self,
        output_path: str | Path,
        *,
        title: str | None = None,
        include_umaps: bool | None = None,
        max_umap_cells: int = 8000,
        figures_dir: str | Path | None = None,
        seed: int | None = None,
    ) -> Path:
        """Render a self-contained HTML web report (and optional standalone PNG slide figures)."""
        from rna2atac.report_html import generate_benchmark_html_report

        use_umaps = self.config.include_umap_in_report if include_umaps is None else include_umaps
        out_path = generate_benchmark_html_report(
            self,
            output_path,
            title=title or self.config.report_title,
            include_umaps=use_umaps,
            max_umap_cells=max_umap_cells,
            figures_dir=figures_dir,
            seed=self.config.seed if seed is None else seed,
        )
        self.html_report_path = out_path
        return out_path

    def save(
        self,
        output_dir: str | Path,
        *,
        save_embeddings: bool = True,
        generate_html: bool | None = None,
    ) -> Path:
        """Persist benchmark tables, metadata JSON, optional embeddings, and HTML web report."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.budget_table.to_csv(out / "budget_summary.csv", index=False)
        if self.setup1_per_sample is not None:
            self.setup1_per_sample.to_csv(out / "setup1_per_sample.csv", index=False)
        if self.setup1_summary is not None:
            self.setup1_summary.to_csv(out / "setup1_summary.csv")
        if self.setup1_raw_per_sample is not None:
            self.setup1_raw_per_sample.to_csv(out / "setup1_raw_per_sample.csv", index=False)
        if self.setup1_raw_summary is not None:
            self.setup1_raw_summary.to_csv(out / "setup1_raw_summary.csv")
        if self.setup1_wnn_per_sample is not None:
            self.setup1_wnn_per_sample.to_csv(out / "setup1_wnn_per_sample.csv", index=False)
        if self.setup1_wnn_summary is not None:
            self.setup1_wnn_summary.to_csv(out / "setup1_wnn_summary.csv")
        if self.setup2_summary is not None:
            self.setup2_summary.to_csv(out / "setup2_all_independent.csv")
        if self.setup2_raw_summary is not None:
            self.setup2_raw_summary.to_csv(out / "setup2_raw_all_independent.csv")
        if self.setup2_wnn_summary is not None:
            self.setup2_wnn_summary.to_csv(out / "setup2_wnn_all_independent.csv")
        if self.dataset_summary is not None:
            self.dataset_summary.to_csv(out / "dataset_summary.csv", index=False)
        if self.gold_standard_wnn is not None:
            gs_rows: list[dict[str, Any]] = []
            if self.gold_standard_wnn.metrics_cell_type:
                gs_rows.append(
                    {
                        "label_space": "provided_cell_type",
                        "backend": self.gold_standard_wnn.backend,
                        **self.gold_standard_wnn.metrics_cell_type,
                    }
                )
            if self.gold_standard_wnn.metrics_wnn:
                gs_rows.append(
                    {
                        "label_space": "paired_wnn_cluster",
                        "backend": self.gold_standard_wnn.backend,
                        **self.gold_standard_wnn.metrics_wnn,
                    }
                )
            if gs_rows:
                pd.DataFrame(gs_rows).to_csv(out / "gold_standard_wnn.csv", index=False)
        if self.ablation_weight_methods is not None:
            self.ablation_weight_methods.to_csv(out / "ablation_weight_methods.csv")
        if self.ablation_denoising is not None:
            self.ablation_denoising.to_csv(out / "ablation_denoising.csv")
        if self.ablation_k_sweep is not None:
            self.ablation_k_sweep.to_csv(out / "ablation_k_sweep.csv")
        if self.open_ccre_recovery is not None:
            self.open_ccre_recovery.overall_table.to_csv(out / "open_ccre_overall.csv")
            if self.open_ccre_recovery.per_cell_type_table is not None:
                self.open_ccre_recovery.per_cell_type_table.to_csv(
                    out / "open_ccre_per_cell_type.csv"
                )
            if self.open_ccre_recovery.cross_ct_auroc_matrix is not None:
                self.open_ccre_recovery.cross_ct_auroc_matrix.to_csv(
                    out / "open_ccre_cross_ct_auroc.csv"
                )

        # Persist embeddings for multi-sample (setup2) OR single-sample (setup1).
        emb_results_to_save: dict[str, DisjointIntegrationResult] | None = None
        emb_filename = "setup2_embeddings.npz"
        if self.setup2_results:
            emb_results_to_save = self.setup2_results
            emb_filename = "setup2_embeddings.npz"
        elif self.setup1_results and len(self.samples) == 1:
            emb_results_to_save = self.setup1_results.get(self.samples[0])
            emb_filename = "setup1_embeddings.npz"

        if save_embeddings and emb_results_to_save:
            emb_payload: dict[str, Any] = {}
            for method_name, res in emb_results_to_save.items():
                emb_payload[f"{method_name}__rna"] = res.emb_rna.astype(np.float32)
                emb_payload[f"{method_name}__atac"] = res.emb_atac.astype(np.float32)
            if self.gold_standard_wnn is not None:
                emb_payload["Gold_Standard_WNN__rna"] = self.gold_standard_wnn.emb_rna.astype(
                    np.float32
                )
                emb_payload["Gold_Standard_WNN__atac"] = self.gold_standard_wnn.emb_atac.astype(
                    np.float32
                )
                if self.gold_standard_wnn.umap_coords is not None:
                    emb_payload["Gold_Standard_WNN__umap"] = (
                        self.gold_standard_wnn.umap_coords.astype(np.float32)
                    )
            first_res = next(iter(emb_results_to_save.values()))
            emb_payload["rna_cell_names"] = np.asarray(first_res.rna_cell_names, dtype=str)
            emb_payload["atac_cell_names"] = np.asarray(first_res.atac_cell_names, dtype=str)
            if self.rna_obs_eval is not None and self.atac_obs_eval is not None:
                active_ct_key = self.metadata.get("active_cell_type_key", self.config.cell_type_key)
                wnn_col_key = self.metadata.get("wnn_cluster_key")
                for key_name, col_key in (
                    ("samples", self.config.sample_key),
                    ("cell_types", active_ct_key),
                    ("wnn_clusters", wnn_col_key),
                ):
                    if (
                        col_key is not None
                        and col_key in self.rna_obs_eval.columns
                        and col_key in self.atac_obs_eval.columns
                    ):
                        emb_payload[f"rna_{key_name}"] = (
                            self.rna_obs_eval.loc[first_res.rna_cell_names, col_key]
                            .astype(object)
                            .fillna("")
                            .astype(str)
                            .to_numpy(dtype=str)
                        )
                        emb_payload[f"atac_{key_name}"] = (
                            self.atac_obs_eval.loc[first_res.atac_cell_names, col_key]
                            .astype(object)
                            .fillna("")
                            .astype(str)
                            .to_numpy(dtype=str)
                        )
            np.savez_compressed(out / emb_filename, **emb_payload)

        def _write_metadata_json() -> None:
            meta_out = {
                "samples": self.samples,
                "metadata": self.metadata,
                "html_report": str(self.html_report_path)
                if self.html_report_path is not None
                else None,
                "figures": {k: str(v) for k, v in self.figure_paths.items()},
                "config": {
                    k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.config).items()
                },
            }
            (out / "metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

        # Always persist metadata.json BEFORE HTML rendering so a plotting error never loses data.
        _write_metadata_json()

        should_render_html = (
            self.config.generate_html_report if generate_html is None else generate_html
        )
        if should_render_html and not self.metadata.get("dry_run", False):
            try:
                figs_dir = out / "figures" if self.config.save_figures else None
                self.generate_html_report(out / "benchmark_report.html", figures_dir=figs_dir)
                _write_metadata_json()
            except Exception as exc:
                warnings.warn(
                    f"HTML report generation failed ({type(exc).__name__}: {exc}); "
                    f"all CSV tables, embeddings, and metadata.json were preserved in {out}.",
                    UserWarning,
                    stacklevel=2,
                )
        return out

    @classmethod
    def load(cls, output_dir: str | Path) -> MultiomeBenchmarkResult:
        """Reload a previously saved `MultiomeBenchmarkResult` from `output_dir` for report rendering."""
        return load_benchmark_result(output_dir)


def _config_from_saved_dict(raw_cfg: dict[str, Any] | None) -> BenchmarkConfig:
    """Reconstruct a `BenchmarkConfig` from `metadata.json['config']`, ignoring unknown keys."""
    if not isinstance(raw_cfg, dict):
        return BenchmarkConfig()
    valid_names = {f.name for f in fields(BenchmarkConfig)}
    tuple_fields = {
        "setups",
        "ccre_classes",
        "open_ccre_chroms",
        "ablation_k_values",
        "ablation_weight_methods",
    }
    kwargs: dict[str, Any] = {}
    for k, v in raw_cfg.items():
        if k not in valid_names:
            continue
        if k in tuple_fields and isinstance(v, list):
            kwargs[k] = tuple(v)
        else:
            kwargs[k] = v
    return BenchmarkConfig(**kwargs)


def load_benchmark_result(output_dir: str | Path) -> MultiomeBenchmarkResult:
    """Load saved CSV tables, embeddings `.npz`, WNN gold standard, and metadata from `output_dir`.

    Enables instant regeneration of `benchmark_report.html` and standalone 220-DPI PNG figures
    without re-loading `.h5mu`/`.h5ad` inputs or re-running any benchmark calculations.
    """
    out = Path(output_dir).expanduser()
    if not out.is_dir():
        raise FileNotFoundError(f"Benchmark output directory does not exist: {out}")

    meta_raw: dict[str, Any] = {}
    meta_path = out / "metadata.json"
    if meta_path.is_file():
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))

    cfg = _config_from_saved_dict(meta_raw.get("config"))
    cfg.output_dir = out
    metadata: dict[str, Any] = dict(meta_raw.get("metadata") or {})
    metadata.setdefault("dry_run", False)

    def _read_csv_opt(name: str, *, index_col: int | None = None) -> pd.DataFrame | None:
        path = out / name
        if not path.is_file():
            return None
        df = pd.read_csv(path, index_col=index_col)
        if index_col == 0 and df.index.name is None:
            df.index.name = "method"
        return df

    budget_table = _read_csv_opt("budget_summary.csv")
    if budget_table is None:
        budget_table = pd.DataFrame()

    setup1_per_sample = _read_csv_opt("setup1_per_sample.csv")
    if setup1_per_sample is not None and len(setup1_per_sample) > 0:
        setup1_per_sample = add_scib_minmax_scores(setup1_per_sample, group_col="sample")
    setup1_summary = _read_csv_opt("setup1_summary.csv", index_col=0)
    if (
        setup1_per_sample is not None
        and len(setup1_per_sample) > 0
        and (
            setup1_summary is None
            or (
                "scib_overall_minmax" in setup1_per_sample.columns
                and "scib_overall_minmax_mean" not in setup1_summary.columns
            )
        )
    ):
        setup1_summary = _aggregate_setup1_tables(setup1_per_sample)
    setup1_raw_per_sample = _read_csv_opt("setup1_raw_per_sample.csv")
    if setup1_raw_per_sample is not None and len(setup1_raw_per_sample) > 0:
        setup1_raw_per_sample = add_scib_minmax_scores(setup1_raw_per_sample, group_col="sample")
    setup1_raw_summary = _read_csv_opt("setup1_raw_summary.csv", index_col=0)
    if (
        setup1_raw_per_sample is not None
        and len(setup1_raw_per_sample) > 0
        and (
            setup1_raw_summary is None
            or (
                "scib_overall_minmax" in setup1_raw_per_sample.columns
                and "scib_overall_minmax_mean" not in setup1_raw_summary.columns
            )
        )
    ):
        setup1_raw_summary = _aggregate_setup1_tables(setup1_raw_per_sample)
    setup1_wnn_per_sample = _read_csv_opt("setup1_wnn_per_sample.csv")
    if setup1_wnn_per_sample is not None and len(setup1_wnn_per_sample) > 0:
        setup1_wnn_per_sample = add_scib_minmax_scores(setup1_wnn_per_sample, group_col="sample")
    setup1_wnn_summary = _read_csv_opt("setup1_wnn_summary.csv", index_col=0)
    if (
        setup1_wnn_per_sample is not None
        and len(setup1_wnn_per_sample) > 0
        and (
            setup1_wnn_summary is None
            or (
                "scib_overall_minmax" in setup1_wnn_per_sample.columns
                and "scib_overall_minmax_mean" not in setup1_wnn_summary.columns
            )
        )
    ):
        setup1_wnn_summary = _aggregate_setup1_tables(setup1_wnn_per_sample)

    setup2_summary = _read_csv_opt("setup2_all_independent.csv", index_col=0)
    if setup2_summary is not None and len(setup2_summary) > 0:
        setup2_summary = add_scib_minmax_scores(setup2_summary)
    setup2_raw_summary = _read_csv_opt("setup2_raw_all_independent.csv", index_col=0)
    if setup2_raw_summary is not None and len(setup2_raw_summary) > 0:
        setup2_raw_summary = add_scib_minmax_scores(setup2_raw_summary)
    setup2_wnn_summary = _read_csv_opt("setup2_wnn_all_independent.csv", index_col=0)
    if setup2_wnn_summary is not None and len(setup2_wnn_summary) > 0:
        setup2_wnn_summary = add_scib_minmax_scores(setup2_wnn_summary)
    dataset_summary = _read_csv_opt("dataset_summary.csv")
    ablation_weight = _read_csv_opt("ablation_weight_methods.csv", index_col=0)
    ablation_denoising = _read_csv_opt("ablation_denoising.csv", index_col=0)
    ablation_k_sweep = _read_csv_opt("ablation_k_sweep.csv", index_col=0)

    # Reconstruct sample list from metadata.json, setup1_per_sample, or budget_summary.
    samples: list[str] = [str(s) for s in (meta_raw.get("samples") or [])]
    if not samples and setup1_per_sample is not None and "sample" in setup1_per_sample.columns:
        samples = list(dict.fromkeys(setup1_per_sample["sample"].astype(str).tolist()))
    if not samples and "sample" in budget_table.columns:
        samples = list(dict.fromkeys(budget_table["sample"].astype(str).tolist()))
    if not samples:
        samples = ["sample_0"]

    if (
        setup1_summary is None
        and setup2_summary is None
        and not (out / "open_ccre_overall.csv").is_file()
    ):
        raise FileNotFoundError(
            f"No benchmark summary tables (setup1_summary.csv, setup2_all_independent.csv, "
            f"or open_ccre_overall.csv) found in {out}."
        )

    # Reload embeddings (.npz), observation labels (rna_obs_eval / atac_obs_eval), and Gold Std WNN.
    setup1_results: dict[str, dict[str, DisjointIntegrationResult]] = {}
    setup2_results: dict[str, DisjointIntegrationResult] = {}
    rna_obs_eval: pd.DataFrame | None = None
    atac_obs_eval: pd.DataFrame | None = None
    gold_standard_wnn: PairedWNNGoldStandard | None = None

    emb_path_s2 = out / "setup2_embeddings.npz"
    emb_path_s1 = out / "setup1_embeddings.npz"
    active_emb_path = (
        emb_path_s2
        if emb_path_s2.is_file()
        else (emb_path_s1 if emb_path_s1.is_file() else None)
    )
    if active_emb_path is not None:
        with np.load(active_emb_path, allow_pickle=False) as zf:
            files_set = set(zf.files)
            # Determine RNA & ATAC cell names and counts.
            if "rna_cell_names" in files_set and "atac_cell_names" in files_set:
                rna_names = [str(x) for x in zf["rna_cell_names"].tolist()]
                atac_names = [str(x) for x in zf["atac_cell_names"].tolist()]
            else:
                first_r_key = next((k for k in zf.files if k.endswith("__rna")), None)
                first_a_key = next((k for k in zf.files if k.endswith("__atac")), None)
                n_r_inf = int(zf[first_r_key].shape[0]) if first_r_key else 0
                n_a_inf = int(zf[first_a_key].shape[0]) if first_a_key else 0
                rna_names = [f"rna_{i}" for i in range(n_r_inf)]
                atac_names = [f"atac_{i}" for i in range(n_a_inf)]
            n_rna = len(rna_names)
            n_atac = len(atac_names)

            # Reconstruct rna_obs_eval / atac_obs_eval for UMAP coloring.
            active_ct_key = metadata.get("active_cell_type_key", cfg.cell_type_key)
            wnn_col_key = metadata.get("wnn_cluster_key")
            rna_obs_cols: dict[str, Any] = {}
            atac_obs_cols: dict[str, Any] = {}
            for key_name, col_key in (
                ("samples", cfg.sample_key),
                ("cell_types", active_ct_key),
                ("wnn_clusters", wnn_col_key),
            ):
                rk, ak = f"rna_{key_name}", f"atac_{key_name}"
                if col_key is not None and rk in files_set and ak in files_set:
                    rna_obs_cols[str(col_key)] = [str(x) for x in zf[rk].tolist()]
                    atac_obs_cols[str(col_key)] = [str(x) for x in zf[ak].tolist()]
            if rna_obs_cols:
                rna_obs_eval = pd.DataFrame(rna_obs_cols, index=pd.Index(rna_names))
                atac_obs_eval = pd.DataFrame(atac_obs_cols, index=pd.Index(atac_names))

            # Reconstruct Paired WNN Gold Standard reference if present.
            if "Gold_Standard_WNN__rna" in files_set and "Gold_Standard_WNN__atac" in files_set:
                gs_emb_r = np.asarray(zf["Gold_Standard_WNN__rna"], dtype=np.float64)
                gs_emb_a = np.asarray(zf["Gold_Standard_WNN__atac"], dtype=np.float64)
                gs_umap = (
                    np.asarray(zf["Gold_Standard_WNN__umap"], dtype=np.float64)
                    if "Gold_Standard_WNN__umap" in files_set
                    else None
                )
                gs_metrics_ct: dict[str, float] = {}
                gs_metrics_wnn: dict[str, float] = {}
                gs_backend = str(metadata.get("wnn_cluster_backend") or "muon_wnn")
                gs_df = _read_csv_opt("gold_standard_wnn.csv")
                if gs_df is not None and "label_space" in gs_df.columns:
                    for _, grow in gs_df.iterrows():
                        if "backend" in grow.index and pd.notna(grow["backend"]):
                            gs_backend = str(grow["backend"])
                        target_dict = (
                            gs_metrics_ct
                            if str(grow["label_space"]) == "provided_cell_type"
                            else gs_metrics_wnn
                        )
                        for col, val in grow.items():
                            if str(col) in {"label_space", "backend"}:
                                continue
                            with contextlib.suppress(TypeError, ValueError):
                                fv = float(val)
                                if np.isfinite(fv):
                                    target_dict[str(col)] = fv
                gold_standard_wnn = PairedWNNGoldStandard(
                    emb_rna=gs_emb_r,
                    emb_atac=gs_emb_a,
                    umap_coords=gs_umap,
                    rna_cell_names=rna_names,
                    atac_cell_names=atac_names,
                    metrics_cell_type=gs_metrics_ct,
                    metrics_wnn=gs_metrics_wnn,
                    backend=gs_backend,
                )

        if active_emb_path == emb_path_s2 and setup2_summary is not None:
            reloaded_s2 = _reconstruct_results_from_checkpoint(
                setup2_summary,
                emb_path_s2,
                n_rna=n_rna,
                n_atac=n_atac,
                rna_cell_names=rna_names,
                atac_cell_names=atac_names,
            )
            if reloaded_s2 is not None:
                setup2_results = reloaded_s2
        elif active_emb_path == emb_path_s1 and setup1_per_sample is not None and len(samples) == 1:
            s0 = samples[0]
            s0_df = setup1_per_sample[setup1_per_sample["sample"].astype(str) == s0].set_index(
                "method"
            )
            reloaded_s1 = _reconstruct_results_from_checkpoint(
                s0_df,
                emb_path_s1,
                n_rna=n_rna,
                n_atac=n_atac,
                rna_cell_names=rna_names,
                atac_cell_names=atac_names,
            )
            if reloaded_s1 is not None:
                setup1_results[s0] = reloaded_s1

    # Reload optional open-cCRE recovery tables.
    open_ccre_recovery: OpenCCRERecoveryResult | None = None
    open_overall = _read_csv_opt("open_ccre_overall.csv", index_col=0)
    if open_overall is not None:
        open_per_ct = _read_csv_opt("open_ccre_per_cell_type.csv", index_col=0)
        open_cross_ct = _read_csv_opt("open_ccre_cross_ct_auroc.csv", index_col=0)
        open_ccre_recovery = OpenCCRERecoveryResult(
            overall_table=open_overall,
            per_cell_type_table=open_per_ct,
            ccre_scores_df=pd.DataFrame(),
            metadata={},
            cross_ct_auroc_matrix=open_cross_ct,
        )

    return MultiomeBenchmarkResult(
        config=cfg,
        samples=samples,
        budget_table=budget_table,
        setup1_per_sample=setup1_per_sample,
        setup1_summary=setup1_summary,
        setup1_results=setup1_results,
        setup1_raw_per_sample=setup1_raw_per_sample,
        setup1_raw_summary=setup1_raw_summary,
        setup1_wnn_per_sample=setup1_wnn_per_sample,
        setup1_wnn_summary=setup1_wnn_summary,
        setup2_summary=setup2_summary,
        setup2_results=setup2_results,
        setup2_raw_summary=setup2_raw_summary,
        setup2_wnn_summary=setup2_wnn_summary,
        open_ccre_recovery=open_ccre_recovery,
        dataset_summary=dataset_summary,
        gold_standard_wnn=gold_standard_wnn,
        ablation_weight_methods=ablation_weight,
        ablation_denoising=ablation_denoising,
        ablation_k_sweep=ablation_k_sweep,
        rna_obs_eval=rna_obs_eval,
        atac_obs_eval=atac_obs_eval,
        metadata=metadata,
    )


def _resolve_mudata_mod_key(
    mod_dict: Any,
    requested: str | None,
    candidates: Sequence[str],
    modality_label: str,
) -> str:
    """Resolve an RNA or ATAC modality key inside a `MuData.mod` mapping."""
    available = list(mod_dict.keys())
    if requested is not None:
        if requested not in mod_dict:
            raise KeyError(
                f"Requested {modality_label} modality {requested!r} not found in MuData.mod "
                f"(available: {available})."
            )
        return requested
    for cand in candidates:
        if cand in mod_dict:
            return cand
    lower_map = {str(k).lower(): str(k) for k in available}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(
        f"Could not auto-detect {modality_label} modality in MuData.mod (available: {available}). "
        f"Pass `{modality_label.lower()}_mod_key` explicitly."
    )


def _propagate_mudata_obs_column(
    mdata: Any,
    rna: ad.AnnData,
    atac: ad.AnnData,
    col: str | None,
    rna_mod_key: str,
    atac_mod_key: str,
) -> None:
    """Ensure `col` is available on both `rna.obs` and `atac.obs` from MuData `.obs` or modality obs."""
    if col is None:
        return
    mdata_obs = as_dataframe(mdata.obs)
    rna_obs = as_dataframe(rna.obs)
    atac_obs = as_dataframe(atac.obs)

    source_series: pd.Series | None = None
    if col in mdata_obs.columns:
        source_series = mdata_obs.loc[rna.obs_names, col]
    elif col in rna_obs.columns:
        source_series = rna_obs[col]
    elif col in atac_obs.columns:
        source_series = atac_obs.loc[rna.obs_names, col]
    elif f"{rna_mod_key}:{col}" in mdata_obs.columns:
        source_series = mdata_obs.loc[rna.obs_names, f"{rna_mod_key}:{col}"]
    elif f"{atac_mod_key}:{col}" in mdata_obs.columns:
        source_series = mdata_obs.loc[rna.obs_names, f"{atac_mod_key}:{col}"]

    if source_series is not None:
        values = source_series.to_numpy()
        if col not in rna.obs.columns:
            rna.obs[col] = values
        if col not in atac.obs.columns:
            atac.obs[col] = values


def _normalize_chrom_name(raw_chrom: str) -> str:
    """Normalize Ensembl-style chromosome names (`1..22`, `X`, `Y`) to UCSC (`chr1..chrY`)."""
    chrom = str(raw_chrom).strip()
    if chrom in GRCH38_CHROM_LENGTHS:
        return chrom
    if f"chr{chrom}" in GRCH38_CHROM_LENGTHS:
        return f"chr{chrom}"
    return chrom


def _validate_atac_counts(atac: ad.AnnData) -> None:
    """Validate that `atac.X` contains non-negative counts; warn if non-integer floats appear."""
    csr = as_csr_matrix(atac.X)
    if csr.nnz == 0:
        return
    if not np.all(np.isfinite(csr.data)):
        raise ValueError("ATAC `.X` contains NaN or infinite values.")
    if np.any(csr.data < 0):
        raise ValueError(
            "ATAC `.X` contains negative values; pass raw fragment/peak counts or specify "
            "`atac_counts_layer`."
        )
    if not np.issubdtype(csr.dtype, np.integer) and not np.allclose(
        csr.data, np.round(csr.data), atol=1e-4
    ):
        warnings.warn(
            "ATAC `.X` contains non-integer floating-point values (possibly pre-normalized or "
            "TF-IDF transformed). Pass raw peak counts via `atac_counts_layer` for unbiased "
            "LSI/wKNN/GeneActivity benchmarking.",
            UserWarning,
            stacklevel=3,
        )


def _validate_optional_integration_deps(cfg: BenchmarkConfig) -> None:
    """Fail fast before paid API calls if enabled integration backends are not installed."""
    missing: list[str] = []
    checks: list[tuple[bool, str, str]] = [
        (True, "harmonypy", "Harmony integration"),
        (
            cfg.include_snapatac2,
            "snapatac2",
            "SnapATAC2 spectral embedding (`include_snapatac2=True`)",
        ),
        (cfg.include_ot, "ot", "POT Sinkhorn OT (`include_ot=True`)"),
        (cfg.include_glue, "scglue", "GLUE (`include_glue=True`)"),
        (cfg.include_glue, "networkx", "GLUE guidance graph (`include_glue=True`)"),
        (cfg.include_glue, "torch", "GLUE PyTorch backend (`include_glue=True`)"),
    ]
    for enabled, mod_name, desc in checks:
        if not enabled:
            continue
        try:
            importlib.import_module(mod_name)
        except ImportError:
            missing.append(f"`{mod_name}` ({desc})")
    if missing:
        raise ImportError(
            "Missing optional benchmark integration package(s) before starting predictions: "
            + ", ".join(missing)
            + ". Install with `uv sync --extra integration` or disable the corresponding option."
        )


def _load_gene_intervals_from_annotation(
    annotation_path: Path,
) -> tuple[dict[str, str], dict[str, str]]:
    """Parse gene intervals from a BED/TSV or GTF/GFF file into `(ensembl_map, symbol_map)`."""
    ensembl_map: dict[str, str] = {}
    symbol_map: dict[str, str] = {}
    suffix = annotation_path.suffix.lower()

    if suffix in {".gtf", ".gff", ".gff3"}:
        with annotation_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line or line.startswith("#"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 9 or parts[2] != "gene":
                    continue
                chrom = _normalize_chrom_name(parts[0])
                if chrom not in GRCH38_CHROM_LENGTHS:
                    continue
                start_0 = max(0, int(parts[3]) - 1)
                end_0 = int(parts[4])
                interval_str = f"{chrom}:{start_0}-{end_0}"
                attrs = parts[8]
                for field_item in attrs.split(";"):
                    item = field_item.strip()
                    if item.startswith("gene_id"):
                        gid = item.split('"')[1] if '"' in item else item.split("=")[-1]
                        ensembl_map[gid.split(".")[0]] = interval_str
                    elif item.startswith("gene_name"):
                        gname = item.split('"')[1] if '"' in item else item.split("=")[-1]
                        symbol_map[gname.upper()] = interval_str
        return ensembl_map, symbol_map

    # Generic TSV/CSV/BED with columns chrom/start/end and gene_id/ensembl_id/gene_symbol.
    sep = "," if suffix == ".csv" else "\t"
    df = pd.read_csv(annotation_path, sep=sep)
    lower_cols = {c.lower(): c for c in df.columns}
    chrom_c = lower_cols.get("chrom") or lower_cols.get("chr") or lower_cols.get("chromosome")
    start_c = lower_cols.get("start")
    end_c = lower_cols.get("end")
    if chrom_c is None or start_c is None or end_c is None:
        raise ValueError(
            f"Gene annotation file {annotation_path} must contain chrom/start/end columns or be GTF/GFF."
        )
    ens_c = lower_cols.get("ensembl_id") or lower_cols.get("gene_id")
    sym_c = lower_cols.get("gene_symbol") or lower_cols.get("gene_name") or lower_cols.get("symbol")

    for _, row in df.iterrows():
        chrom = _normalize_chrom_name(str(row[chrom_c]))
        if chrom not in GRCH38_CHROM_LENGTHS:
            continue
        iv = f"{chrom}:{int(row[start_c])}-{int(row[end_c])}"
        if ens_c is not None and pd.notna(row[ens_c]):
            ensembl_map[str(row[ens_c]).split(".")[0]] = iv
        if sym_c is not None and pd.notna(row[sym_c]):
            symbol_map[str(row[sym_c]).upper()] = iv
    return ensembl_map, symbol_map


def _ensure_atac_coordinates(atac: ad.AnnData) -> ad.AnnData:
    """Ensure `atac.var` carries `chrom`, `start`, `end`, `peak_id` on GRCh38 primary chroms."""
    atac_var = as_dataframe(atac.var)
    if {"chrom", "start", "end"}.issubset(atac_var.columns):
        chrom_mask = atac_var["chrom"].astype(str).isin(GRCH38_CHROM_LENGTHS).to_numpy()
        if not np.all(chrom_mask):
            atac = atac[:, chrom_mask].copy()
        var_names_arr = atac.var_names.astype(str).to_numpy()
        if "peak_id" not in atac.var.columns:
            atac.var["peak_id"] = var_names_arr
        elif not np.array_equal(atac.var["peak_id"].astype(str).to_numpy(), var_names_arr):
            warnings.warn(
                "`atac.var['peak_id']` differed from `atac.var_names`; synchronizing `peak_id` "
                "to `atac.var_names` so downstream peak indexing stays aligned.",
                UserWarning,
                stacklevel=2,
            )
            atac.var["peak_id"] = var_names_arr
        return atac

    # Attempt to parse coordinates from `atac.var["interval"]` or `atac.var_names`.
    coord_source = (
        atac_var["interval"].astype(str).tolist()
        if "interval" in atac_var.columns
        else atac.var_names.astype(str).tolist()
    )
    parsed = parse_peaks(coord_source)
    primary_mask = parsed["chrom"].isin(GRCH38_CHROM_LENGTHS).to_numpy()
    if not np.any(primary_mask):
        raise ValueError(
            "Could not find any primary GRCh38 ATAC peaks after parsing peak coordinates."
        )
    if not np.all(primary_mask):
        n_dropped = int((~primary_mask).sum())
        warnings.warn(
            f"Dropped {n_dropped} non-primary-contig ATAC peaks outside GRCh38 primary chromosomes.",
            UserWarning,
            stacklevel=2,
        )
    atac_sub = atac[:, primary_mask].copy()
    parsed_sub = parsed.loc[primary_mask].reset_index(drop=True)
    atac_sub.var["chrom"] = parsed_sub["chrom"].to_numpy()
    atac_sub.var["start"] = parsed_sub["start"].to_numpy(dtype=np.int64)
    atac_sub.var["end"] = parsed_sub["end"].to_numpy(dtype=np.int64)
    atac_sub.var["peak_id"] = atac_sub.var_names.astype(str).to_numpy()
    return atac_sub


def _ensure_rna_gene_intervals(
    rna: ad.AnnData,
    *,
    gene_id_col: str | None = None,
    gene_annotation_path: str | Path | None = None,
) -> ad.AnnData:
    """Populate `rna.var['interval']` if derivable from `.var` columns or an annotation file."""
    rna_var = as_dataframe(rna.var)
    if "interval" in rna_var.columns and bool(
        rna_var["interval"].astype(str).str.contains(":").any()
    ):
        return rna

    lower_cols = {c.lower(): c for c in rna_var.columns}
    chrom_c = lower_cols.get("chrom") or lower_cols.get("chr") or lower_cols.get("chromosome")
    start_c = lower_cols.get("start")
    end_c = lower_cols.get("end")
    if chrom_c is not None and start_c is not None and end_c is not None:
        intervals = [
            f"{_normalize_chrom_name(str(c))}:{int(s)}-{int(e)}"
            if pd.notna(c) and pd.notna(s) and pd.notna(e)
            else ""
            for c, s, e in zip(rna_var[chrom_c], rna_var[start_c], rna_var[end_c], strict=True)
        ]
        rna.var["interval"] = intervals
        return rna

    if gene_annotation_path is not None:
        ens_map, sym_map = _load_gene_intervals_from_annotation(Path(gene_annotation_path))
        ens_col = (
            gene_id_col if (gene_id_col is not None and gene_id_col in rna_var.columns) else None
        )
        if ens_col is None:
            for cand in _ENSEMBL_VAR_COL_CANDIDATES:
                if cand in rna_var.columns:
                    ens_col = cand
                    break
        ids_series = (
            rna_var[ens_col].astype(str) if ens_col is not None else rna.var_names.astype(str)
        )
        sym_series = (
            rna_var["gene_symbol"].astype(str)
            if "gene_symbol" in rna_var.columns
            else rna.var_names.astype(str)
        )
        intervals_out = []
        for gid, sym in zip(ids_series, sym_series, strict=True):
            iv = ens_map.get(gid.split(".")[0], "") or sym_map.get(sym.upper(), "")
            intervals_out.append(iv)
        if any(intervals_out):
            rna.var["interval"] = intervals_out
    return rna


def load_multiome_input(
    data: Any,
    atac: ad.AnnData | str | Path | None = None,
    *,
    rna_mod_key: str | None = None,
    atac_mod_key: str | None = None,
    rna_counts_layer: str | None = None,
    atac_counts_layer: str | None = None,
    gene_id_col: str | None = None,
    gene_annotation_path: str | Path | None = None,
    sample_key: str | None = None,
    cell_type_key: str | None = "cell_type",
) -> tuple[ad.AnnData, ad.AnnData]:
    """Load and align paired RNA + ATAC from either a MuData/muon object or two AnnData objects.

    Supported input formats:
      1. **MuData / muon:** An in-memory `mudata.MuData` object OR a path to an `.h5mu` file
         (pass as `data`, leave `atac=None`).
      2. **Two AnnData objects linked by `.obs_names`:** Either `(rna, atac)` passed as two
         arguments (`AnnData` objects or `.h5ad` file paths) OR as a 2-tuple `(rna, atac)` in
         `data`.

    Automatically intersects `.obs_names`, propagates shared `sample_key` / `cell_type_key`
    metadata onto both modalities, extracts specified raw count layers, ensures GRCh38 peak
    coordinates on `atac.var`, and populates `rna.var['interval']` when available.
    """
    mdata_obj: Any = None
    resolved_rna_key: str | None = None
    resolved_atac_key: str | None = None
    rna_from_disk = False
    atac_from_disk = False

    if atac is None and isinstance(data, tuple) and len(data) == 2:
        data, atac = data[0], data[1]

    # Case 1: Path to .h5mu file.
    if atac is None and isinstance(data, (str, Path)):
        path = Path(data)
        if path.suffix.lower() == ".h5mu":
            try:
                mudata = importlib.import_module("mudata")
            except ImportError as exc:
                raise ImportError(
                    "Reading .h5mu files requires `mudata`. Install with `uv sync --extra integration`."
                ) from exc
            mdata_obj = mudata.read_h5mu(path)
            rna_from_disk = True
            atac_from_disk = True
        else:
            raise ValueError(
                f"Single path input {path} must be an `.h5mu` file; for `.h5ad`, pass both "
                "`rna` and `atac` paths."
            )
    elif atac is None and hasattr(data, "mod"):
        # Case 1B: In-memory MuData / muon object.
        mdata_obj = data

    if mdata_obj is not None:
        resolved_rna_key = _resolve_mudata_mod_key(
            mdata_obj.mod, rna_mod_key, _RNA_MOD_CANDIDATES, "RNA"
        )
        resolved_atac_key = _resolve_mudata_mod_key(
            mdata_obj.mod, atac_mod_key, _ATAC_MOD_CANDIDATES, "ATAC"
        )
        rna_raw: ad.AnnData = mdata_obj.mod[resolved_rna_key]
        atac_raw: ad.AnnData = mdata_obj.mod[resolved_atac_key]
    else:
        # Case 2: Two AnnData objects or .h5ad file paths linked via `.obs_names`.
        if atac is None:
            raise ValueError(
                "Pass either a MuData/.h5mu object in `data`, or both `rna` (`data`) and `atac` "
                "(AnnData objects or `.h5ad` paths)."
            )
        if isinstance(data, (str, Path)):
            rna_from_disk = True
            rna_raw = ad.read_h5ad(data)
        else:
            rna_raw = data
        if isinstance(atac, (str, Path)):
            atac_from_disk = True
            atac_raw = ad.read_h5ad(atac)
        else:
            atac_raw = atac
        if not isinstance(rna_raw, ad.AnnData) or not isinstance(atac_raw, ad.AnnData):
            raise TypeError(
                "Expected AnnData objects (or paths to .h5ad files) for `rna` and `atac`."
            )

    common_cells = rna_raw.obs_names.intersection(atac_raw.obs_names)
    if len(common_cells) < 10:
        raise ValueError(
            f"Need at least 10 shared cell barcodes across RNA and ATAC `.obs_names`, "
            f"found {len(common_cells)}."
        )

    identical_cells = len(common_cells) == rna_raw.n_obs == atac_raw.n_obs and bool(
        rna_raw.obs_names.equals(atac_raw.obs_names)
    )
    # Reuse freshly loaded disk objects directly when cells already match to halve peak RAM.
    rna_out = rna_raw if (identical_cells and rna_from_disk) else rna_raw[common_cells].copy()
    atac_out = atac_raw if (identical_cells and atac_from_disk) else atac_raw[common_cells].copy()

    # Copy requested raw count layers into `.X`, then drop unused layers & `.raw` to save RAM.
    if rna_counts_layer is not None:
        if rna_counts_layer not in rna_out.layers:
            raise KeyError(
                f"Layer {rna_counts_layer!r} not found in RNA `.layers` "
                f"(available: {list(rna_out.layers.keys())})."
            )
        rna_out.X = as_csr_matrix(rna_out.layers[rna_counts_layer], copy=True)
    if atac_counts_layer is not None:
        if atac_counts_layer not in atac_out.layers:
            raise KeyError(
                f"Layer {atac_counts_layer!r} not found in ATAC `.layers` "
                f"(available: {list(atac_out.layers.keys())})."
            )
        atac_out.X = as_csr_matrix(atac_out.layers[atac_counts_layer], copy=True)

    for layer_name in list(rna_out.layers.keys()):
        if layer_name is not None:
            del rna_out.layers[layer_name]
    for layer_name in list(atac_out.layers.keys()):
        if layer_name is not None:
            del atac_out.layers[layer_name]
    rna_out.raw = None
    atac_out.raw = None

    # Propagate sample_key & cell_type_key from MuData.obs or across modalities.
    if mdata_obj is not None and resolved_rna_key is not None and resolved_atac_key is not None:
        for col in (sample_key, cell_type_key):
            _propagate_mudata_obs_column(
                mdata_obj, rna_out, atac_out, col, resolved_rna_key, resolved_atac_key
            )
    else:
        for col in (sample_key, cell_type_key):
            if col is None:
                continue
            if col in rna_out.obs.columns and col not in atac_out.obs.columns:
                atac_out.obs[col] = rna_out.obs[col].to_numpy()
            elif col in atac_out.obs.columns and col not in rna_out.obs.columns:
                rna_out.obs[col] = atac_out.obs[col].to_numpy()

    # Release container references before validation/coordinate parsing.
    mdata_obj = None
    del rna_raw, atac_raw
    gc.collect()

    _validate_atac_counts(atac_out)
    atac_out = _ensure_atac_coordinates(atac_out)
    rna_out = _ensure_rna_gene_intervals(
        rna_out, gene_id_col=gene_id_col, gene_annotation_path=gene_annotation_path
    )
    return rna_out, atac_out


def _fingerprint_anndata_for_cache(
    adata: ad.AnnData,
    *,
    extra_var_cols: Sequence[str] = (),
    params: dict[str, Any],
) -> str:
    """Compute a fast, bit-exact SHA-256 cache key over an AnnData matrix, names, and params."""
    h = hashlib.sha256()
    h.update(f"shape:{adata.n_obs}x{adata.n_vars}\x00".encode())
    h.update("\x00".join(adata.obs_names.astype(str).tolist()).encode("utf-8"))
    h.update(b"\x01")
    h.update("\x00".join(adata.var_names.astype(str).tolist()).encode("utf-8"))
    h.update(b"\x01")

    var_df = as_dataframe(adata.var)
    for col in extra_var_cols:
        if col in var_df.columns:
            h.update(f"var:{col}:".encode())
            h.update("\x00".join(var_df[col].astype(str).tolist()).encode("utf-8"))
            h.update(b"\x01")

    csr = as_csr_matrix(adata.X)
    h.update(f"nnz:{csr.nnz}:{csr.data.dtype.str}\x00".encode())
    h.update(memoryview(np.ascontiguousarray(csr.indptr)))
    h.update(memoryview(np.ascontiguousarray(csr.indices)))
    h.update(memoryview(np.ascontiguousarray(csr.data)))
    h.update(b"\x02")
    h.update(json.dumps(params, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:20]


def _da_windows_cache_key(
    atac_half: ad.AnnData,
    *,
    ccres_df: pd.DataFrame | None,
    config: BenchmarkConfig,
    seed: int,
) -> str:
    """Build a collision-proof cache key for ATAC-only target cCRE/peak window selection."""
    ccre_sig = "default_encode"
    if ccres_df is not None:
        ch = hashlib.sha256()
        ch.update(f"n:{len(ccres_df)}\x00".encode())
        for col in ("chrom", "start", "end", "peak_id"):
            if col in ccres_df.columns:
                ch.update("\x00".join(ccres_df[col].astype(str).tolist()).encode("utf-8"))
                ch.update(b"\x01")
        ccre_sig = ch.hexdigest()[:16]
    params = {
        "v": 1,
        "use_encode_ccres": bool(config.use_encode_ccres),
        "encode_ccre_version": str(config.encode_ccre_version),
        "ccre_classes": list(config.ccre_classes),
        "max_windows": int(config.max_windows),
        "max_ccres_per_window": config.max_ccres_per_window,
        "min_ccres_per_window": int(config.min_ccres_per_window),
        "min_overlap_bp": int(config.min_overlap_bp),
        "ccre_sig": ccre_sig,
        "seed": int(seed),
    }
    return _fingerprint_anndata_for_cache(
        atac_half,
        extra_var_cols=("chrom", "start", "end", "peak_id"),
        params=params,
    )


def _metacell_cache_key(
    sub_rna: ad.AnnData,
    *,
    gene_id_col: str | None,
    require_ensembl_ids: bool,
    target_k: int,
    min_cells_per_metacell: int,
    max_cells_per_metacell: int | None,
    sampling: SamplingMethod,
    weight_method: WeightMethod,
    top_m: int | None,
    n_pcs: int,
    n_neighbors: int,
    seed: int,
) -> str:
    """Build a collision-proof cache key for per-sample RNA metacells and soft weights."""
    extra_cols: tuple[str, ...]
    if gene_id_col is not None:
        extra_cols = (gene_id_col,)
    elif require_ensembl_ids:
        var_cols = set(as_dataframe(sub_rna.var).columns.astype(str).tolist())
        extra_cols = tuple(c for c in _ENSEMBL_VAR_COL_CANDIDATES if c in var_cols)
    else:
        extra_cols = ()
    params = {
        "v": 1,
        "gene_id_col": gene_id_col,
        "require_ensembl_ids": bool(require_ensembl_ids),
        "target_k": int(target_k),
        "min_cells_per_metacell": int(min_cells_per_metacell),
        "max_cells_per_metacell": max_cells_per_metacell,
        "sampling": str(sampling),
        "weight_method": str(weight_method),
        "top_m": top_m,
        "n_pcs": int(n_pcs),
        "n_neighbors": int(n_neighbors),
        "seed": int(seed),
    }
    return _fingerprint_anndata_for_cache(sub_rna, extra_var_cols=extra_cols, params=params)


def _save_cached_metacells(
    cache_dir: Path,
    mc_key: str,
    model: RNA2ATAC,
) -> None:
    """Atomically persist per-sample metacell labels, conditioning indices, and soft weights."""
    if model.metacells is None:
        return
    prep_dir = cache_dir / "prep_cache"
    prep_dir.mkdir(parents=True, exist_ok=True)
    npz_path = prep_dir / f"metacells_{mc_key}.npz"
    meta_path = prep_dir / f"metacells_{mc_key}.json"

    kept_names = model.raw_counts_adata.obs_names.astype(str).to_numpy(dtype=str)
    name_to_pos = {name: i for i, name in enumerate(kept_names.tolist())}
    mc = model.metacells
    w_csr = mc.weights.tocsr()

    payload: dict[str, Any] = {
        "kept_cell_names": kept_names,
        "labels": np.asarray(mc.labels, dtype=str),
        "metacell_names": np.asarray(mc.metacell_names, dtype=str),
        "weights_data": np.asarray(w_csr.data, dtype=np.float64),
        "weights_indices": np.asarray(w_csr.indices, dtype=np.int32),
        "weights_indptr": np.asarray(w_csr.indptr, dtype=np.int32),
        "weights_shape": np.asarray(w_csr.shape, dtype=np.int64),
    }
    for i, mc_name in enumerate(mc.metacell_names):
        cond_names = mc.conditioning_adatas[mc_name].obs_names.astype(str).tolist()
        payload[f"cond_idx_{i}"] = np.asarray([name_to_pos[n] for n in cond_names], dtype=np.int32)

    pid = os.getpid()
    tmp_npz = prep_dir / f"metacells_{mc_key}.{pid}.tmp.npz"
    tmp_meta = prep_dir / f"metacells_{mc_key}.{pid}.tmp.json"
    try:
        np.savez_compressed(tmp_npz, **payload)
        tmp_meta.write_text(
            json.dumps(
                {
                    "v": 1,
                    "resolution_used": float(mc.resolution_used),
                    "weight_method": str(mc.weight_method),
                    "n_metacells": len(mc.metacell_names),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp_npz.replace(npz_path)
        tmp_meta.replace(meta_path)
    except Exception as exc:
        tmp_npz.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)
        warnings.warn(
            f"Could not write metacell prep cache ({type(exc).__name__}: {exc}); continuing uncached.",
            UserWarning,
            stacklevel=3,
        )


def _load_cached_metacells(
    cache_dir: Path,
    mc_key: str,
    expected_kept_names: np.ndarray,
) -> tuple[list[str], np.ndarray, sp.csr_matrix, list[np.ndarray], str] | None:
    """Load cached metacells safely (`allow_pickle=False`), returning None on miss or mismatch."""
    prep_dir = cache_dir / "prep_cache"
    npz_path = prep_dir / f"metacells_{mc_key}.npz"
    meta_path = prep_dir / f"metacells_{mc_key}.json"
    if not (npz_path.exists() and meta_path.exists()):
        return None
    try:
        meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta_doc.get("v", 0)) != 1:
            return None
        with np.load(npz_path, allow_pickle=False) as data:
            kept = np.asarray(data["kept_cell_names"], dtype=str)
            if not np.array_equal(kept, expected_kept_names):
                return None
            mc_names = [str(x) for x in np.asarray(data["metacell_names"], dtype=str).tolist()]
            labels = np.asarray(data["labels"], dtype=str)
            w_shape_arr = np.asarray(data["weights_shape"], dtype=np.int64)
            w_csr = sp.csr_matrix(
                (
                    np.asarray(data["weights_data"], dtype=np.float64),
                    np.asarray(data["weights_indices"], dtype=np.int32),
                    np.asarray(data["weights_indptr"], dtype=np.int32),
                ),
                shape=(int(w_shape_arr[0]), int(w_shape_arr[1])),
            )
            cond_indices = [
                np.asarray(data[f"cond_idx_{i}"], dtype=np.int32) for i in range(len(mc_names))
            ]
        return (
            mc_names,
            labels,
            w_csr,
            cond_indices,
            str(meta_doc.get("weight_method", "knn_diffusion")),
        )
    except Exception:
        return None


def _resolve_sample_target_k(
    n_cells: int,
    *,
    target_k_per_sample: int | None,
    cells_per_metacell: int,
    min_k_per_sample: int,
    max_k_per_sample: int,
    min_cells_per_metacell: int,
) -> tuple[int, int]:
    """Compute safe `(target_k, min_cells_per_metacell)` for one sample of size `n_cells`."""
    eff_min_cells = min(min_cells_per_metacell, max(2, n_cells // 4))
    max_feasible_k = max(2, n_cells // max(2, eff_min_cells))
    if target_k_per_sample is not None:
        chosen_k = min(target_k_per_sample, max_feasible_k)
    else:
        raw_k = int(round(n_cells / max(1, cells_per_metacell)))
        chosen_k = int(np.clip(raw_k, min_k_per_sample, max_k_per_sample))
        chosen_k = min(chosen_k, max_feasible_k)
    return max(2, chosen_k), eff_min_cells


def predict_per_sample(
    rna_adata: ad.AnnData,
    peaks_df: pd.DataFrame,
    *,
    sample_key: str | None = None,
    gene_id_col: str | None = None,
    protocol: str | None = None,
    target_k_per_sample: int | None = None,
    cells_per_metacell: int = 80,
    min_k_per_sample: int = 8,
    max_k_per_sample: int = 30,
    min_cells_per_metacell: int = 15,
    sampling: SamplingMethod = "core",
    weight_method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    cache_dir: str | Path | None = None,
    predictor: BaseATACPredictor | None = None,
    max_workers: int = 4,
    dry_run: bool = False,
    show_progress: bool = False,
    seed: int = 42,
) -> PerSamplePredictionResult:
    """Build metacells and run AG2 / Sequoia predictions independently for every sample.

    Ensures zero cross-sample mixing inside metacells, conditioning sets, or soft-weight graphs.
    All samples safely share the same content-addressed v3 `cache_dir` without collisions.

    Args:
        rna_adata: Human scRNA-seq `AnnData` containing one or more samples.
        peaks_df: Target peaks or ENCODE cCREs `DataFrame` (`chrom`, `start`, `end`).
        sample_key: Optional `.obs` column identifying samples (`None` treats all cells as one
            sample).
        gene_id_col: Optional `.var` column holding Ensembl gene IDs.
        protocol: Optional SC_ATAC protocol selector.
        target_k_per_sample: Fixed metacell budget per sample (`None` uses adaptive sizing from
            `cells_per_metacell` clamped to `[min_k_per_sample, max_k_per_sample]`).
        cells_per_metacell: Target cells per metacell when `target_k_per_sample=None`.
        min_k_per_sample: Lower bound on adaptive `K` per sample.
        max_k_per_sample: Upper bound on adaptive `K` per sample.
        min_cells_per_metacell: Minimum cells per metacell before kNN cluster merging.
        sampling: Conditioning cell sampling (`"core"` or `"random"`).
        weight_method: Soft-membership weight builder (`"knn_diffusion"`, `"gmm"`, `"topk_rbf"`,
            `"hard"`).
        top_m: Max metacells contributing soft weight per cell.
        cache_dir: Optional content-addressed v3 disk cache directory shared across samples.
        predictor: Optional custom `BaseATACPredictor` (e.g., `MockAlphaGenome2Predictor` or
            `SequoiaATACPredictor`).
        max_workers: Parallel worker threads per sample.
        dry_run: If `True`, build metacells and compute exact API budget without predicting.
        show_progress: Show tqdm progress bars during prediction.
        seed: Random seed (offset deterministically per sample).

    Returns:
        `PerSamplePredictionResult` with concatenated single-cell predicted `AnnData` (in exact
        `rna_adata.obs_names` order, or `None` when `dry_run=True`) and per-sample budget table.
    """
    t0 = time.perf_counter()
    obs_df = as_dataframe(rna_adata.obs)
    if sample_key is not None:
        if sample_key not in obs_df.columns:
            raise KeyError(
                f"`sample_key={sample_key!r}` not found in `rna_adata.obs` "
                f"(available: {list(obs_df.columns)})."
            )
        valid_s, clean_s = valid_label_mask(obs_df[sample_key])
        if not np.all(valid_s):
            n_bad = int((~valid_s).sum())
            raise ValueError(
                f"Sample column {sample_key!r} contains {n_bad} missing/NaN value(s); "
                "fill or drop unlabeled sample rows before running per-sample prediction."
            )
        sample_series = clean_s
        unique_samples = list(dict.fromkeys(sample_series.tolist()))
    else:
        sample_series = np.full(rna_adata.n_obs, "all", dtype=object)
        unique_samples = ["all"]

    budget_rows: list[dict[str, Any]] = []
    pred_chunks: list[ad.AnnData] = []
    total_calls_planned = 0
    total_calls_made = 0
    total_cache_hits = 0

    cache_path = Path(cache_dir) if cache_dir is not None else None
    peaks_df_parsed = parse_peaks(peaks_df)
    requires_windows = predictor.requires_windows if predictor is not None else True
    require_ensembl_ids = predictor.requires_ensembl_ids if predictor is not None else True
    effective_max_cells = (
        predictor.max_conditioning_cells
        if predictor is not None
        else dna_client.MAX_CONDITIONING_CELLS
    )
    active_protocol = (
        protocol
        if protocol is not None
        else (predictor.default_protocol if predictor is not None else "10x_scatac")
    )
    packed_windows_shared = pack_peaks_into_intervals(peaks_df_parsed) if requires_windows else []

    for s_idx, sample_name in enumerate(unique_samples):
        cell_idx = np.flatnonzero(sample_series == sample_name)
        sub_rna = rna_adata[cell_idx].copy()
        n_s = sub_rna.n_obs
        k_s, eff_min_cells = _resolve_sample_target_k(
            n_s,
            target_k_per_sample=target_k_per_sample,
            cells_per_metacell=cells_per_metacell,
            min_k_per_sample=min_k_per_sample,
            max_k_per_sample=max_k_per_sample,
            min_cells_per_metacell=min_cells_per_metacell,
        )
        n_pcs_s = min(30, max(2, n_s - 2))
        n_nbrs_s = min(15, max(2, n_s - 1))

        mc_key: str | None = None
        cached_mc: tuple[list[str], np.ndarray, sp.csr_matrix, list[np.ndarray], str] | None = None
        raw_counts_cached: ad.AnnData | None = None
        if cache_path is not None:
            mc_key = _metacell_cache_key(
                sub_rna,
                gene_id_col=gene_id_col,
                require_ensembl_ids=require_ensembl_ids,
                target_k=k_s,
                min_cells_per_metacell=eff_min_cells,
                max_cells_per_metacell=effective_max_cells,
                sampling=sampling,
                weight_method=weight_method,
                top_m=top_m,
                n_pcs=n_pcs_s,
                n_neighbors=n_nbrs_s,
                seed=seed + s_idx,
            )
            prep_npz = cache_path / "prep_cache" / f"metacells_{mc_key}.npz"
            if prep_npz.exists():
                raw_counts_cached = prepare_raw_rna_counts(
                    sub_rna,
                    gene_id_col=gene_id_col,
                    require_ensembl_ids=require_ensembl_ids,
                )
                cached_mc = _load_cached_metacells(
                    cache_path,
                    mc_key,
                    raw_counts_cached.obs_names.astype(str).to_numpy(dtype=str),
                )

        calls_made_s = 0
        cache_hits_s = 0
        used_prep_cache = cached_mc is not None

        if cached_mc is not None and raw_counts_cached is not None:
            mc_names, mc_labels, w_csr, cond_indices, cached_w_method = cached_mc
            n_mc = len(mc_names)
            if requires_windows:
                budget_d = estimate_api_budget(n_mc, packed_windows_shared)
                n_win = int(budget_d["n_windows"])
                planned_calls = int(budget_d["total_api_calls"])
            else:
                n_win = 0
                planned_calls = 0
            total_calls_planned += planned_calls

            if not dry_run:
                cond_adatas = {
                    mc_name: raw_counts_cached[cond_indices[i]].copy()
                    for i, mc_name in enumerate(mc_names)
                }
                active_predictor: BaseATACPredictor = (
                    predictor
                    if predictor is not None
                    else AlphaGenome2Predictor(
                        protocol=active_protocol,
                        cache_dir=cache_path,
                    )
                )
                mc_preds = active_predictor.predict_metacell_peaks_all_channels(
                    conditioning_adatas=cond_adatas,
                    metacell_names=mc_names,
                    windows=packed_windows_shared,
                    peaks_df=peaks_df_parsed,
                    show_progress=show_progress,
                    max_workers=max_workers,
                )
                calls_made_s = int(mc_preds.api_calls_made)
                cache_hits_s = int(mc_preds.cache_hits)
                total_calls_made += calls_made_s
                total_cache_hits += cache_hits_s

                mc_atac = mc_preds.select_protocol(active_protocol)
                pred_s = propagate_to_single_cells(
                    metacell_atac=mc_atac,
                    weights=w_csr,
                    peaks_df=peaks_df_parsed,
                    cell_obs=raw_counts_cached.obs,
                    metacell_names=mc_names,
                    metacell_labels=mc_labels,
                    scale="linear",
                    protocol=str(active_protocol),
                    weight_method=cached_w_method,
                )
                if "metacell_id" in pred_s.obs.columns:
                    pred_s.obs["metacell_id"] = [
                        f"{sample_name}__{mc}" for mc in pred_s.obs["metacell_id"].astype(str)
                    ]
                if sample_key is not None and sample_key not in pred_s.obs.columns:
                    pred_s.obs[sample_key] = sample_name
                pred_chunks.append(pred_s)
        else:
            model = RNA2ATAC(
                sub_rna,
                peaks=peaks_df_parsed,
                gene_id_col=gene_id_col,
                protocol=protocol,
                cache_dir=cache_dir,
                predictor=predictor,
                n_pcs=n_pcs_s,
                n_neighbors=n_nbrs_s,
                seed=seed + s_idx,
            )
            model.build_metacells(
                target_k=k_s,
                min_cells_per_metacell=eff_min_cells,
                sampling=sampling,
                weight_method=weight_method,
                top_m=top_m,
            )
            if cache_path is not None and mc_key is not None:
                _save_cached_metacells(cache_path, mc_key, model)
            if requires_windows:
                model.pack_windows()

            budget = model.budget_summary()
            n_mc = int(budget["n_metacells"])
            n_win = int(budget.get("n_windows", 0))
            planned_calls = int(budget.get("total_api_calls", 0))
            total_calls_planned += planned_calls

            if not dry_run:
                pred_s = model.predict(max_workers=max_workers, show_progress=show_progress)
                if model.metacell_predictions is None:
                    raise RuntimeError(
                        "Metacell predictions unexpectedly missing after `model.predict()`."
                    )
                calls_made_s = int(model.metacell_predictions.api_calls_made)
                cache_hits_s = int(model.metacell_predictions.cache_hits)
                total_calls_made += calls_made_s
                total_cache_hits += cache_hits_s

                # Prefix metacell IDs with sample name so IDs are unique across samples.
                if "metacell_id" in pred_s.obs.columns:
                    pred_s.obs["metacell_id"] = [
                        f"{sample_name}__{mc}" for mc in pred_s.obs["metacell_id"].astype(str)
                    ]
                if sample_key is not None and sample_key not in pred_s.obs.columns:
                    pred_s.obs[sample_key] = sample_name
                pred_chunks.append(pred_s)

        budget_rows.append(
            {
                "sample": sample_name,
                "n_rna_cells": int(n_s),
                "target_k": int(k_s),
                "actual_k": n_mc,
                "n_peaks": int(len(peaks_df_parsed)),
                "n_windows": n_win,
                "planned_api_calls": planned_calls,
                "api_calls_made": calls_made_s,
                "cache_hits": cache_hits_s,
                "prep_cache_hit": bool(used_prep_cache),
            }
        )

    budget_df = pd.DataFrame(budget_rows)
    if dry_run:
        return PerSamplePredictionResult(
            pred_atac=None,
            budget_table=budget_df,
            total_api_calls=total_calls_planned,
            api_calls_made=0,
            cache_hits=0,
            elapsed_s=time.perf_counter() - t0,
        )

    if len(pred_chunks) == 1:
        combined = pred_chunks[0]
    else:
        ref_var = as_dataframe(pred_chunks[0].var).copy()
        combined = ad.concat(pred_chunks, axis=0, join="inner", merge="same")
        combined.var = ref_var.loc[combined.var_names].copy()

    # Restore exact cell ordering of `rna_adata` (gracefully handling any 0-UMI cells dropped in prep).
    combined_set = set(combined.obs_names.astype(str).tolist())
    ordered_kept = [name for name in rna_adata.obs_names.astype(str) if name in combined_set]
    n_dropped = rna_adata.n_obs - len(ordered_kept)
    if n_dropped > 0:
        warnings.warn(
            f"{n_dropped} RNA cell(s) were filtered out during preprocessing (e.g. zero non-zero "
            "Ensembl gene counts) and excluded from per-sample predicted ATAC output.",
            UserWarning,
            stacklevel=2,
        )
    combined = combined[ordered_kept].copy()
    return PerSamplePredictionResult(
        pred_atac=combined,
        budget_table=budget_df,
        total_api_calls=total_calls_planned,
        api_calls_made=total_calls_made,
        cache_hits=total_cache_hits,
        elapsed_s=time.perf_counter() - t0,
    )


def _select_target_features_from_atac(
    atac_half: ad.AnnData,
    *,
    ccres_df: pd.DataFrame | None,
    config: BenchmarkConfig,
    seed: int,
    dry_run: bool = False,
) -> tuple[ad.AnnData | None, pd.DataFrame, bool]:
    """Map Half B ATAC to ENCODE cCREs (or keep native peaks) and select DA target windows.

    When `config.cache_dir` is set, caches the selected `peaks_df` under
    `<cache_dir>/prep_cache/da_windows_<hash>.parquet` so a subsequent real run after
    `--dry-run` skips loading the full 2.35M ENCODE cCRE catalog, ATAC TF-IDF LSI, and ATAC
    Leiden clustering completely.
    """
    cache_file: Path | None = None
    if config.cache_dir is not None:
        win_key = _da_windows_cache_key(atac_half, ccres_df=ccres_df, config=config, seed=seed)
        cache_file = Path(config.cache_dir) / "prep_cache" / f"da_windows_{win_key}.parquet"
        if cache_file.exists():
            try:
                cached_df = pd.read_parquet(cache_file)
                if len(cached_df) > 0 and {"chrom", "start", "end", "peak_id"}.issubset(
                    cached_df.columns
                ):
                    if dry_run:
                        return None, cached_df, True
                    if config.use_encode_ccres:
                        atac_mapped_fast = map_atac_to_ccres(
                            atac_half,
                            cached_df,
                            min_overlap_bp=config.min_overlap_bp,
                            drop_empty_ccres=False,
                        )
                        return atac_mapped_fast, cached_df, True
                    return atac_half, cached_df, True
            except Exception:
                pass

    if config.use_encode_ccres:
        active_ccres = (
            ccres_df
            if ccres_df is not None
            else load_encode_ccres(
                version=config.encode_ccre_version,
                data_dir=config.encode_ccre_dir,
            )
        )
        atac_mapped: ad.AnnData = map_atac_to_ccres(
            atac_half, active_ccres, min_overlap_bp=config.min_overlap_bp
        )
        selected_df = select_da_ccre_windows(
            atac_mapped,
            lsi_source_atac=atac_half,
            ccre_classes=config.ccre_classes,
            max_windows=config.max_windows,
            max_ccres_per_window=config.max_ccres_per_window,
            min_ccres_per_window=min(config.min_ccres_per_window, max(5, atac_mapped.n_vars // 4)),
            seed=seed,
        )
        out_atac: ad.AnnData | None = None if dry_run else atac_mapped
    else:
        selected_df = select_da_ccre_windows(
            atac_half,
            lsi_source_atac=atac_half,
            ccre_classes=(),
            max_windows=config.max_windows,
            max_ccres_per_window=config.max_ccres_per_window,
            min_ccres_per_window=min(config.min_ccres_per_window, max(5, atac_half.n_vars // 4)),
            seed=seed,
        )
        out_atac = None if dry_run else atac_half

    if cache_file is not None:
        tmp_pq = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.tmp")
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            selected_df.to_parquet(tmp_pq, index=False)
            tmp_pq.replace(cache_file)
        except Exception as exc:
            tmp_pq.unlink(missing_ok=True)
            warnings.warn(
                f"Could not write window-selection prep cache ({type(exc).__name__}: {exc}); "
                "continuing uncached.",
                UserWarning,
                stacklevel=2,
            )

    return out_atac, selected_df, False


def _aggregate_setup1_tables(per_sample_df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and std across samples for every method in Setup 1."""
    numeric_cols = [c for c in per_sample_df.columns if c not in {"sample", "method", "strategy"}]
    rows: list[dict[str, Any]] = []
    method_order = list(dict.fromkeys(per_sample_df["method"].tolist()))
    for method in method_order:
        sub = per_sample_df[per_sample_df["method"] == method]
        row: dict[str, Any] = {
            "method": method,
            "strategy": str(sub["strategy"].iloc[0]),
            "n_samples": int(len(sub)),
        }
        for col in numeric_cols:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(vals.mean()) if len(vals) > 0 else float("nan")
            row[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def cluster_paired_multiome_wnn(
    rna: ad.AnnData,
    atac: ad.AnnData,
    *,
    sample_key: str | None = None,
    modality: ClusterModality = "wnn",
    resolution: float = 0.6,
    n_components: int = 20,
    n_neighbors: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, str]:
    """Cluster paired RNA+ATAC multiome cells using Muon WNN (or joint/single-modality fallback).

    Strictly computed on paired multiome measurements for unbiased post-hoc evaluation labels
    (never exposed to unpaired integration methods). When `sample_key` spans multiple samples,
    per-modality RNA PCA and ATAC LSI are batch-harmonized with Harmony prior to WNN graph
    construction so clusters capture shared biology rather than donor batch effects.

    Args:
        rna: Paired scRNA-seq `AnnData` (cells aligned to `atac`).
        atac: Paired scATAC-seq `AnnData` (cells aligned to `rna`).
        sample_key: Optional `.obs` column identifying samples/donors for multi-sample Harmony.
        modality: Clustering mode: `"wnn"` (Muon WNN, default), `"joint"` (L2-concatenated
            `[RNA PCA | ATAC LSI]`), `"rna"`, or `"atac"`.
        resolution: Leiden clustering resolution (default `0.6`).
        n_components: Number of PCA / LSI components per modality (default `20`).
        n_neighbors: Number of nearest neighbors for kNN / WNN graphs (default `20`).
        seed: Random seed for PCA, LSI, Harmony, and Leiden.

    Returns:
        Tuple `(cluster_labels, backend_used)` where `cluster_labels` is a 1D string object array
        of length `rna.n_obs` (`"wnn_0"`, `"wnn_1"`, ...) and `backend_used` identifies the exact
        clustering backend (`"muon_wnn"`, `"muon_wnn_harmony"`, `"joint_concat"`,
        `"joint_concat_fallback"`, `"rna_leiden"`, or `"atac_leiden"`).
    """
    n_obs = rna.n_obs
    k_nn = min(n_neighbors, max(3, n_obs - 1))
    sample_vec: np.ndarray | None = None
    if sample_key is not None and sample_key in rna.obs.columns:
        valid_s, clean_s = valid_label_mask(as_dataframe(rna.obs)[sample_key])
        if np.all(valid_s) and len(np.unique(clean_s)) >= 2:
            sample_vec = clean_s

    rna_emb: np.ndarray | None = None
    if modality in ("wnn", "joint", "rna"):
        rna_tmp = rna.copy()
        rna_tmp.X = as_csr_matrix(rna_tmp.X, dtype=np.float32)
        sc.pp.normalize_total(rna_tmp, target_sum=1e4)
        sc.pp.log1p(rna_tmp)
        n_hvg = min(2000, rna_tmp.n_vars)
        if n_hvg < rna_tmp.n_vars and rna_tmp.n_obs >= 20:
            sc.pp.highly_variable_genes(rna_tmp, n_top_genes=n_hvg, flavor="seurat", subset=True)
        n_pcs = max(2, min(n_components, rna_tmp.n_obs - 2, rna_tmp.n_vars - 2))
        sc.tl.pca(rna_tmp, n_comps=n_pcs, random_state=seed)
        rna_emb = l2_normalize_rows(np.asarray(rna_tmp.obsm["X_pca"], dtype=np.float64))
        if sample_vec is not None:
            with contextlib.suppress(ImportError):
                rna_emb = _harmonize_embedding_across_batches(
                    rna_emb, sample_vec, theta=2.0, seed=seed
                )

    atac_emb: np.ndarray | None = None
    if modality in ("wnn", "joint", "atac"):
        atac_emb = l2_normalize_rows(
            compute_atac_lsi_embedding(
                atac,
                n_components=max(2, min(n_components, atac.n_obs - 2, atac.n_vars - 2)),
                drop_first_component=True,
                seed=seed,
            )
        )
        if sample_vec is not None:
            with contextlib.suppress(ImportError):
                atac_emb = _harmonize_embedding_across_batches(
                    atac_emb, sample_vec, theta=2.0, seed=seed
                )

    # Primary gold-standard path: Muon Weighted Nearest Neighbors (Hao et al. 2021).
    if modality == "wnn" and rna_emb is not None and atac_emb is not None:
        try:
            md_mod = importlib.import_module("mudata")
            mu_mod = importlib.import_module("muon")
            rna_holder = ad.AnnData(
                X=np.zeros((n_obs, 1), dtype=np.float32),
                obs=pd.DataFrame(index=rna.obs_names.copy()),
            )
            rna_holder.obsm["X_pca"] = rna_emb.astype(np.float32)
            sc.pp.neighbors(
                rna_holder,
                n_neighbors=k_nn,
                use_rep="X_pca",
                metric="cosine",
                random_state=seed,
            )

            atac_holder = ad.AnnData(
                X=np.zeros((n_obs, 1), dtype=np.float32),
                obs=pd.DataFrame(index=rna.obs_names.copy()),
            )
            atac_holder.obsm["X_lsi"] = atac_emb.astype(np.float32)
            sc.pp.neighbors(
                atac_holder,
                n_neighbors=k_nn,
                use_rep="X_lsi",
                metric="cosine",
                random_state=seed,
            )

            mdata = md_mod.MuData({"rna": rna_holder, "atac": atac_holder})
            mu_mod.pp.neighbors(mdata, key_added="wnn", n_neighbors=k_nn, random_state=seed)
            sc.tl.leiden(
                mdata,
                neighbors_key="wnn",
                resolution=resolution,
                key_added="_wnn_leiden",
                flavor="igraph",
                n_iterations=2,
                directed=False,
                random_state=seed,
            )
            raw_ids = mdata.obs["_wnn_leiden"].astype(str).to_numpy()
            backend = "muon_wnn_harmony" if sample_vec is not None else "muon_wnn"
            return np.array([f"wnn_{cid}" for cid in raw_ids], dtype=object), backend
        except Exception as exc:
            warnings.warn(
                f"Muon WNN clustering unavailable ({type(exc).__name__}: {exc}); falling back to "
                "joint L2-normalized [RNA PCA | ATAC LSI] Leiden clustering.",
                UserWarning,
                stacklevel=2,
            )

    emb_parts = [e for e in (rna_emb, atac_emb) if e is not None]
    joint_emb = l2_normalize_rows(np.hstack(emb_parts)) if len(emb_parts) > 1 else emb_parts[0]
    holder = ad.AnnData(X=np.zeros((n_obs, 1), dtype=np.float32))
    holder.obsm["X_multiome"] = joint_emb
    sc.pp.neighbors(
        holder,
        n_neighbors=min(15, max(2, n_obs - 1)),
        use_rep="X_multiome",
        metric="cosine",
        random_state=seed,
    )
    sc.tl.leiden(
        holder,
        resolution=resolution,
        key_added="_multiome_leiden",
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=seed,
    )
    raw_ids = holder.obs["_multiome_leiden"].astype(str).to_numpy()
    prefix = "wnn" if modality == "wnn" else "cluster"
    backend = (
        "joint_concat_fallback"
        if modality == "wnn"
        else ("joint_concat" if modality == "joint" else f"{modality}_leiden")
    )
    return np.array([f"{prefix}_{cid}" for cid in raw_ids], dtype=object), backend


def _cluster_paired_multiome_labels(
    rna: ad.AnnData,
    atac: ad.AnnData,
    *,
    modality: ClusterModality = "wnn",
    resolution: float = 0.6,
    n_components: int = 20,
    seed: int = 42,
) -> np.ndarray:
    """Backward-compatible wrapper returning paired multiome cluster labels."""
    labels, _ = cluster_paired_multiome_wnn(
        rna,
        atac,
        modality=modality,
        resolution=resolution,
        n_components=n_components,
        seed=seed,
    )
    return labels


def compute_paired_wnn_gold_standard(
    rna_full: ad.AnnData,
    atac_full: ad.AnnData,
    rna_half_names: list[str],
    atac_half_names: list[str],
    *,
    sample_key: str | None = None,
    cell_type_key: str | None = None,
    wnn_cluster_key: str | None = None,
    rna_obs_eval: pd.DataFrame | None = None,
    atac_obs_eval: pd.DataFrame | None = None,
    n_components: int = 20,
    n_neighbors: int = 20,
    compute_umap: bool = True,
    seed: int = 42,
) -> PairedWNNGoldStandard:
    """Compute Paired Multiome WNN Gold-Standard reference embedding, UMAP, and ceiling metrics.

    Uses BOTH paired RNA PCA and full-genome ATAC LSI per cell via Muon WNN (`muon.pp.neighbors`
    and `muon.tl.umap`), with graceful fallback to L2-concatenated `[RNA PCA | ATAC LSI]` if
    `muon`/`mudata` is unavailable.
    """
    order = rna_half_names + atac_half_names
    n_a = len(rna_half_names)
    n_obs = len(order)
    k_nn = min(n_neighbors, max(3, n_obs - 1))

    rna_ord = rna_full[order].copy()
    atac_ord = atac_full[order].copy()

    sample_vec: np.ndarray | None = None
    if sample_key is not None and sample_key in rna_ord.obs.columns:
        valid_s, clean_s = valid_label_mask(as_dataframe(rna_ord.obs)[sample_key])
        if np.all(valid_s) and len(np.unique(clean_s)) >= 2:
            sample_vec = clean_s

    rna_tmp = rna_ord.copy()
    rna_tmp.X = as_csr_matrix(rna_tmp.X, dtype=np.float32)
    sc.pp.normalize_total(rna_tmp, target_sum=1e4)
    sc.pp.log1p(rna_tmp)
    n_hvg = min(2000, rna_tmp.n_vars)
    if n_hvg < rna_tmp.n_vars and n_obs >= 20:
        sc.pp.highly_variable_genes(rna_tmp, n_top_genes=n_hvg, flavor="seurat", subset=True)
    n_pcs = max(2, min(n_components, n_obs - 2, rna_tmp.n_vars - 2))
    sc.tl.pca(rna_tmp, n_comps=n_pcs, random_state=seed)
    rna_emb = l2_normalize_rows(np.asarray(rna_tmp.obsm["X_pca"], dtype=np.float64))
    if sample_vec is not None:
        with contextlib.suppress(ImportError):
            rna_emb = _harmonize_embedding_across_batches(rna_emb, sample_vec, theta=2.0, seed=seed)

    atac_emb = l2_normalize_rows(
        compute_atac_lsi_embedding(
            atac_ord,
            n_components=max(2, min(n_components, n_obs - 2, atac_ord.n_vars - 2)),
            drop_first_component=True,
            seed=seed,
        )
    )
    if sample_vec is not None:
        with contextlib.suppress(ImportError):
            atac_emb = _harmonize_embedding_across_batches(
                atac_emb, sample_vec, theta=2.0, seed=seed
            )

    umap_coords: np.ndarray | None = None
    backend = "joint_concat_fallback"
    joint_emb = l2_normalize_rows(np.hstack([rna_emb, atac_emb]))

    try:
        md_mod = importlib.import_module("mudata")
        mu_mod = importlib.import_module("muon")
        rna_h = ad.AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32),
            obs=pd.DataFrame(index=pd.Index(order)),
        )
        rna_h.obsm["X_pca"] = rna_emb.astype(np.float32)
        sc.pp.neighbors(
            rna_h, n_neighbors=k_nn, use_rep="X_pca", metric="cosine", random_state=seed
        )

        atac_h = ad.AnnData(
            X=np.zeros((n_obs, 1), dtype=np.float32),
            obs=pd.DataFrame(index=pd.Index(order)),
        )
        atac_h.obsm["X_lsi"] = atac_emb.astype(np.float32)
        sc.pp.neighbors(
            atac_h, n_neighbors=k_nn, use_rep="X_lsi", metric="cosine", random_state=seed
        )

        mdata = md_mod.MuData({"rna": rna_h, "atac": atac_h})
        mu_mod.pp.neighbors(mdata, key_added="wnn", n_neighbors=k_nn, random_state=seed)
        if compute_umap:
            mu_mod.tl.umap(mdata, neighbors_key="wnn", random_state=seed)
            umap_coords = np.asarray(mdata.obsm["X_umap"], dtype=np.float64)
        w_rna = np.asarray(mdata.obs["rna:mod_weight"], dtype=np.float64)[:, None]
        w_atac = np.asarray(mdata.obs["atac:mod_weight"], dtype=np.float64)[:, None]
        joint_emb = l2_normalize_rows(
            np.hstack(
                [
                    np.sqrt(np.clip(w_rna, 0.0, 1.0)) * rna_emb,
                    np.sqrt(np.clip(w_atac, 0.0, 1.0)) * atac_emb,
                ]
            )
        )
        backend = "muon_wnn_harmony" if sample_vec is not None else "muon_wnn"
    except Exception:
        if compute_umap:
            with contextlib.suppress(Exception):
                umap_mod = importlib.import_module("umap")
                reducer = umap_mod.UMAP(
                    n_neighbors=min(30, max(5, n_obs // 10)),
                    min_dist=0.3,
                    metric="cosine",
                    random_state=seed,
                )
                umap_coords = np.asarray(reducer.fit_transform(joint_emb), dtype=np.float64)

    emb_rna = joint_emb[:n_a]
    emb_atac = joint_emb[n_a:]

    rna_samples_arr = sample_vec[:n_a] if sample_vec is not None else None
    atac_samples_arr = sample_vec[n_a:] if sample_vec is not None else None

    def _eval_for_key(l_key: str | None) -> dict[str, float]:
        if (
            l_key is not None
            and rna_obs_eval is not None
            and atac_obs_eval is not None
            and l_key in rna_obs_eval.columns
            and l_key in atac_obs_eval.columns
        ):
            r_lbl = rna_obs_eval.loc[rna_half_names, l_key].to_numpy()
            a_lbl = atac_obs_eval.loc[atac_half_names, l_key].to_numpy()
        else:
            r_lbl, a_lbl = None, None
        ev = evaluate_disjoint_integration(
            emb_rna,
            emb_atac,
            rna_cell_types=r_lbl,
            atac_cell_types=a_lbl,
            rna_samples=rna_samples_arr,
            atac_samples=atac_samples_arr,
            gt_rna_a=rna_emb[:n_a],
            gt_rna_b=rna_emb[n_a:],
            gt_atac_a=atac_emb[:n_a],
            gt_atac_b=atac_emb[n_a:],
            method_name="Gold_Standard_WNN",
            strategy_group="0_GoldStandard",
            rna_cell_names=rna_half_names,
            atac_cell_names=atac_half_names,
            seed=seed,
        )
        return dict(ev.metrics)

    metrics_ct = _eval_for_key(cell_type_key)
    metrics_wnn = (
        _eval_for_key(wnn_cluster_key)
        if wnn_cluster_key is not None and wnn_cluster_key != cell_type_key
        else {}
    )
    return PairedWNNGoldStandard(
        emb_rna=emb_rna,
        emb_atac=emb_atac,
        umap_coords=umap_coords,
        rna_cell_names=rna_half_names,
        atac_cell_names=atac_half_names,
        metrics_cell_type=metrics_ct,
        metrics_wnn=metrics_wnn,
        backend=backend,
    )


def _build_dataset_summary_table(
    rna_full: ad.AnnData,
    atac_full: ad.AnnData,
    *,
    sample_key: str | None,
    cell_type_key: str | None,
    wnn_cluster_key: str | None,
    wnn_labels_all: np.ndarray | None,
    n_target_features: int,
) -> pd.DataFrame:
    """Build a tidy dataset-composition summary table (cell types, samples, WNN clusters)."""
    obs = as_dataframe(rna_full.obs)
    n_total = max(1, int(rna_full.n_obs))
    rows: list[dict[str, Any]] = [
        {
            "category": "overview",
            "label": "total_cells",
            "count": int(rna_full.n_obs),
            "fraction": 1.0,
        },
        {
            "category": "overview",
            "label": "n_rna_genes",
            "count": int(rna_full.n_vars),
            "fraction": float("nan"),
        },
        {
            "category": "overview",
            "label": "n_atac_peaks",
            "count": int(atac_full.n_vars),
            "fraction": float("nan"),
        },
        {
            "category": "overview",
            "label": "n_target_features",
            "count": int(n_target_features),
            "fraction": float("nan"),
        },
    ]
    if sample_key is not None and sample_key in obs.columns:
        vc_s = obs[sample_key].astype(str).value_counts()
        for lbl, cnt in vc_s.items():
            rows.append(
                {
                    "category": "sample",
                    "label": str(lbl),
                    "count": int(cnt),
                    "fraction": float(cnt) / n_total,
                }
            )
    if cell_type_key is not None and cell_type_key in obs.columns:
        valid_ct, clean_ct = valid_label_mask(obs[cell_type_key])
        if np.any(valid_ct):
            vc_ct = pd.Series(clean_ct[valid_ct]).value_counts()
            for lbl, cnt in vc_ct.items():
                rows.append(
                    {
                        "category": "cell_type",
                        "label": str(lbl),
                        "count": int(cnt),
                        "fraction": float(cnt) / n_total,
                    }
                )
    if wnn_cluster_key is not None and wnn_labels_all is not None:
        vc_w = pd.Series(wnn_labels_all).astype(str).value_counts()
        for lbl, cnt in vc_w.items():
            rows.append(
                {
                    "category": "wnn_cluster",
                    "label": str(lbl),
                    "count": int(cnt),
                    "fraction": float(cnt) / n_total,
                }
            )
    return pd.DataFrame(rows)


def _run_pipeline_ablations(
    split_all: DisjointMultiomeSplit,
    peaks_df: pd.DataFrame,
    *,
    config: BenchmarkConfig,
    predictor: BaseATACPredictor | None,
    sample_key: str | None,
    cell_type_key: str | None,
    pred_atac_half_a: ad.AnnData,
    k_sweep_preds: dict[int, ad.AnnData],
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    """Run paired Half-A ablations: soft-weight propagation, ATAC denoising, and optional K-sweep.

    Uses the paired RNA + withheld-ATAC of Half A solely for pipeline-design ablations (0 extra
    API calls for soft-weight and denoising ablations; optional K-sweep uses `k_sweep_preds`).
    """
    rna_a = split_all.rna_half
    atac_a_full = split_all.rna_half_heldout_atac
    keep_cells = rna_a.obs_names.intersection(pred_atac_half_a.obs_names)
    if len(keep_cells) < 12:
        return None, None, None
    rna_a = rna_a[keep_cells].copy()
    atac_a_full = atac_a_full[keep_cells].copy()
    pred_base = pred_atac_half_a[keep_cells].copy()

    # Map Half A ground-truth ATAC onto the exact same target peaks/cCREs.
    atac_a_ccre_raw = map_atac_to_ccres(
        atac_a_full, peaks_df, min_overlap_bp=config.min_overlap_bp, drop_empty_ccres=False
    )
    peak_ids = [pid for pid in peaks_df["peak_id"].tolist() if pid in atac_a_ccre_raw.var_names]
    if len(peak_ids) < 2:
        return None, None, None
    atac_a_ccre_raw = atac_a_ccre_raw[:, peak_ids].copy()
    pred_base = pred_base[:, peak_ids].copy()

    ct_col = cell_type_key if (cell_type_key and cell_type_key in rna_a.obs.columns) else None
    n_comp = min(config.n_components, max(2, rna_a.n_obs - 2), max(2, len(peak_ids) - 1))
    k_den = min(config.denoise_k, max(3, rna_a.n_obs - 1))

    # Build denoised Half-A target under default full-LSI gaussian t=2.
    atac_a_den = denoise_atac_wknn(
        atac_a_ccre_raw,
        lsi_source_atac=atac_a_full,
        batch_key=sample_key,
        k=k_den,
        n_steps=config.denoise_steps,
        kernel=config.denoise_kernel,
        library_norm=True,
        seed=config.seed,
    )

    def _extract_paired_row(
        pred_obj: ad.AnnData,
        atac_target: ad.AnnData,
        *,
        denoise_ga: bool,
    ) -> dict[str, float]:
        summ, _ = run_cross_modal_integration_benchmark(
            rna_a,
            atac_target,
            pred_obj,
            measured_atac_full=atac_a_full,
            cell_type_key=ct_col or "__no_cell_type__",
            n_components=n_comp,
            denoise_gene_activity=denoise_ga,
            seed=config.seed,
        )
        out: dict[str, float] = {}
        for m_key, pfx in (
            ("AG2_direct_on_ATAC_emb", "ag2_direct"),
            ("AG2_MNN_on_ATAC_emb", "ag2_mnn"),
            ("GeneActivity_MNN_on_RNA_emb", "ga_mnn"),
            ("Hybrid_AG2_plus_GeneActivity", "hybrid"),
        ):
            if m_key in summ.index:
                out[f"{pfx}_foscttm"] = float(summ.loc[m_key, "foscttm"])
                out[f"{pfx}_chord_dist"] = float(summ.loc[m_key, "rel_pair_dist_median"])
                if "within_ct_rel_dist_median" in summ.columns:
                    out[f"{pfx}_within_ct_dist"] = float(
                        summ.loc[m_key, "within_ct_rel_dist_median"]
                    )
                if "label_transfer_acc_rna2atac" in summ.columns:
                    out[f"{pfx}_lt_acc"] = float(summ.loc[m_key, "label_transfer_acc_rna2atac"])
        return out

    # 1. Denoising ablation (0 extra API calls).
    den_rows: list[dict[str, Any]] = []
    den_configs: list[tuple[str, ad.AnnData, bool]] = [
        ("raw_t0", atac_a_ccre_raw, False),
        (
            "local_gauss_t2",
            denoise_atac_wknn(
                atac_a_ccre_raw,
                lsi_source_atac=atac_a_ccre_raw,
                batch_key=sample_key,
                k=k_den,
                n_steps=2,
                kernel="gaussian",
                library_norm=True,
                seed=config.seed,
            ),
            True,
        ),
        (
            "fullLSI_gauss_t1",
            denoise_atac_wknn(
                atac_a_ccre_raw,
                lsi_source_atac=atac_a_full,
                batch_key=sample_key,
                k=k_den,
                n_steps=1,
                kernel="gaussian",
                library_norm=True,
                seed=config.seed,
            ),
            True,
        ),
        ("fullLSI_gauss_t2", atac_a_den, True),
        (
            "fullLSI_jacc_t2",
            denoise_atac_wknn(
                atac_a_ccre_raw,
                lsi_source_atac=atac_a_full,
                batch_key=sample_key,
                k=k_den,
                n_steps=2,
                kernel="jaccard",
                library_norm=True,
                seed=config.seed,
            ),
            True,
        ),
    ]
    for cond_name, target_obj, den_ga in den_configs:
        try:
            den_rows.append(
                {
                    "condition": cond_name,
                    **_extract_paired_row(pred_base, target_obj, denoise_ga=den_ga),
                }
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping denoising ablation condition {cond_name!r} ({type(exc).__name__}: {exc}).",
                UserWarning,
                stacklevel=2,
            )
    ablation_den_df = pd.DataFrame(den_rows).set_index("condition") if den_rows else None

    # 2. Soft-weight propagation ablation (0 extra API calls via shared cache).
    w_rows: list[dict[str, Any]] = []
    for w_method in config.ablation_weight_methods:
        try:
            if w_method == config.weight_method:
                pred_w = pred_base
            else:
                res_w = predict_per_sample(
                    rna_a,
                    peaks_df,
                    sample_key=sample_key,
                    gene_id_col=config.gene_id_col,
                    protocol=config.protocol,
                    target_k_per_sample=config.target_k_per_sample,
                    cells_per_metacell=config.cells_per_metacell,
                    min_k_per_sample=config.min_k_per_sample,
                    max_k_per_sample=config.max_k_per_sample,
                    min_cells_per_metacell=config.min_cells_per_metacell,
                    sampling=config.sampling,
                    weight_method=w_method,
                    top_m=config.top_m,
                    cache_dir=config.cache_dir,
                    predictor=predictor,
                    max_workers=config.max_workers,
                    dry_run=False,
                    seed=config.seed,
                )
                assert res_w.pred_atac is not None
                pred_w = res_w.pred_atac[keep_cells, peak_ids].copy()
            w_rows.append(
                {
                    "weight_method": w_method,
                    **_extract_paired_row(pred_w, atac_a_den, denoise_ga=True),
                }
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping soft-weight ablation {w_method!r} ({type(exc).__name__}: {exc}).",
                UserWarning,
                stacklevel=2,
            )
    ablation_w_df = pd.DataFrame(w_rows).set_index("weight_method") if w_rows else None

    # 3. Optional Metacell-K sweep ablation (precomputed in `k_sweep_preds`).
    k_rows: list[dict[str, Any]] = []
    for k_val in sorted(k_sweep_preds):
        try:
            pred_k = k_sweep_preds[k_val][keep_cells, peak_ids].copy()
            k_rows.append(
                {
                    "target_k": int(k_val),
                    **_extract_paired_row(pred_k, atac_a_den, denoise_ga=True),
                }
            )
        except Exception as exc:
            warnings.warn(
                f"Skipping K-sweep ablation K={k_val} ({type(exc).__name__}: {exc}).",
                UserWarning,
                stacklevel=2,
            )
    ablation_k_df = pd.DataFrame(k_rows).set_index("target_k") if k_rows else None
    return ablation_w_df, ablation_den_df, ablation_k_df


def _rescore_results_with_labels(
    results_dict: dict[str, DisjointIntegrationResult],
    *,
    rna_obs: pd.DataFrame,
    atac_obs: pd.DataFrame,
    label_key: str,
    sample_key: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Re-evaluate existing integrated embeddings against an alternate label column (0 extra compute)."""
    rows: list[dict[str, Any]] = []
    for method_name, res in results_dict.items():
        rna_labels = rna_obs.loc[res.rna_cell_names, label_key].to_numpy()
        atac_labels = atac_obs.loc[res.atac_cell_names, label_key].to_numpy()
        rna_samples = (
            rna_obs.loc[res.rna_cell_names, sample_key].astype(str).to_numpy()
            if sample_key is not None and sample_key in rna_obs.columns
            else None
        )
        atac_samples = (
            atac_obs.loc[res.atac_cell_names, sample_key].astype(str).to_numpy()
            if sample_key is not None and sample_key in atac_obs.columns
            else None
        )
        rescored = evaluate_disjoint_integration(
            res.emb_rna,
            res.emb_atac,
            rna_cell_types=rna_labels,
            atac_cell_types=atac_labels,
            rna_samples=rna_samples,
            atac_samples=atac_samples,
            method_name=method_name,
            strategy_group=res.strategy_group,
            rna_cell_names=res.rna_cell_names,
            atac_cell_names=res.atac_cell_names,
            seed=seed,
        )
        # Preserve exact label-free withheld-modality imputation metrics without recomputing SVD/PCA.
        merged_metrics = dict(rescored.metrics)
        for wf_key in (
            "withheld_atac_lsi_cos",
            "withheld_atac_lsi_cos_random",
            "withheld_atac_lsi_cos_gain",
            "withheld_rna_pca_cos",
            "withheld_rna_pca_cos_random",
            "withheld_rna_pca_cos_gain",
        ):
            if wf_key in res.metrics:
                merged_metrics[wf_key] = res.metrics[wf_key]
        rows.append({"method": method_name, "strategy": res.strategy_group, **merged_metrics})
    return add_scib_minmax_scores(pd.DataFrame(rows).set_index("method"))


def _expected_required_methods(
    cfg: BenchmarkConfig,
    *,
    has_gene_intervals: bool,
) -> set[str]:
    """Minimal method names required to accept a resumed Setup 1 / Setup 2 checkpoint."""
    required: set[str] = {"S2_AG2_SVD_Harmony"}
    if cfg.include_snapatac2:
        required.add("S2_AG2_Spectral_Harmony")
    if cfg.include_ot:
        required.add("S4_AG2_Sinkhorn_OT")
    if has_gene_intervals:
        required.add("S1_GA_CCA_Harmony")
        required.add("S3_Hybrid_CCA_SVD_Harmony")
        if cfg.include_glue:
            required.add("S4_GLUE")
    return required


def _csv_counts_match(df: pd.DataFrame, n_rna: int, n_atac: int) -> bool:
    """Verify checkpointed `n_rna_cells` / `n_atac_cells` columns match the active split."""
    if "n_rna_cells" in df.columns:
        vals_r = pd.to_numeric(df["n_rna_cells"], errors="coerce").dropna()
        if len(vals_r) == 0 or not np.all(np.round(vals_r.to_numpy()).astype(int) == n_rna):
            return False
    if "n_atac_cells" in df.columns:
        vals_a = pd.to_numeric(df["n_atac_cells"], errors="coerce").dropna()
        if len(vals_a) == 0 or not np.all(np.round(vals_a.to_numpy()).astype(int) == n_atac):
            return False
    return True


def _reconstruct_results_from_checkpoint(
    summary_df: pd.DataFrame,
    emb_npz_path: Path,
    *,
    n_rna: int,
    n_atac: int,
    rna_cell_names: list[str],
    atac_cell_names: list[str],
) -> dict[str, DisjointIntegrationResult] | None:
    """Reload `DisjointIntegrationResult` objects from a summary table + `.npz` embeddings file."""
    if not emb_npz_path.is_file():
        return None
    try:
        with np.load(emb_npz_path, allow_pickle=False) as zf:
            reconstructed: dict[str, DisjointIntegrationResult] = {}
            for method_name, row in summary_df.iterrows():
                m_str = str(method_name)
                k_r = f"{m_str}__rna"
                k_a = f"{m_str}__atac"
                if k_r not in zf.files or k_a not in zf.files:
                    return None
                emb_r = np.asarray(zf[k_r], dtype=np.float64)
                emb_a = np.asarray(zf[k_a], dtype=np.float64)
                if emb_r.ndim != 2 or emb_a.ndim != 2:
                    return None
                if emb_r.shape[0] != n_rna or emb_a.shape[0] != n_atac:
                    return None
                if emb_r.shape[1] != emb_a.shape[1]:
                    return None
                metrics_dict: dict[str, float] = {}
                for col, val in row.items():
                    if str(col) in {"strategy", "sample", "method"}:
                        continue
                    try:
                        fval = float(val)
                        if np.isfinite(fval):
                            metrics_dict[str(col)] = fval
                    except (TypeError, ValueError):
                        continue
                reconstructed[m_str] = DisjointIntegrationResult(
                    method_name=m_str,
                    strategy_group=str(row["strategy"]) if "strategy" in row.index else "other",
                    emb_rna=emb_r,
                    emb_atac=emb_a,
                    rna_cell_names=rna_cell_names,
                    atac_cell_names=atac_cell_names,
                    metrics=metrics_dict,
                )
            return reconstructed if reconstructed else None
    except Exception:
        return None


def _save_embeddings_npz_atomic(
    target_path: Path,
    results: dict[str, DisjointIntegrationResult],
) -> None:
    """Atomically write method embeddings (`<method>__rna` / `<method>__atac`) to `.npz`."""
    payload: dict[str, Any] = {}
    for method_name, res in results.items():
        payload[f"{method_name}__rna"] = res.emb_rna.astype(np.float32)
        payload[f"{method_name}__atac"] = res.emb_atac.astype(np.float32)
    tmp_path = target_path.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(tmp_path, **payload)
        tmp_path.replace(target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_resumed_setup1_samples(
    ckpt_dir: Path,
    sample_names: list[str],
    expected_counts: dict[str, tuple[int, int]],
    required_methods: set[str],
    *,
    require_raw: bool,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load validated per-sample Setup 1 checkpoint tables from `ckpt_dir`."""
    resumed_main: dict[str, pd.DataFrame] = {}
    resumed_raw: dict[str, pd.DataFrame] = {}
    resumed_wnn: dict[str, pd.DataFrame] = {}

    main_path = ckpt_dir / "setup1_per_sample.csv"
    if not main_path.is_file():
        return resumed_main, resumed_raw, resumed_wnn
    try:
        main_df = pd.read_csv(main_path)
    except Exception:
        return resumed_main, resumed_raw, resumed_wnn
    if "sample" not in main_df.columns or "method" not in main_df.columns:
        return resumed_main, resumed_raw, resumed_wnn

    raw_df: pd.DataFrame | None = None
    raw_path = ckpt_dir / "setup1_raw_per_sample.csv"
    if raw_path.is_file():
        with contextlib.suppress(Exception):
            cand_raw = pd.read_csv(raw_path)
            if "sample" in cand_raw.columns and "method" in cand_raw.columns:
                raw_df = cand_raw

    wnn_df: pd.DataFrame | None = None
    wnn_path = ckpt_dir / "setup1_wnn_per_sample.csv"
    if wnn_path.is_file():
        with contextlib.suppress(Exception):
            cand_wnn = pd.read_csv(wnn_path)
            if "sample" in cand_wnn.columns and "method" in cand_wnn.columns:
                wnn_df = cand_wnn

    for s_name in sample_names:
        sub = main_df[main_df["sample"].astype(str) == s_name].copy()
        if len(sub) == 0:
            continue
        present_methods = set(sub["method"].astype(str).tolist())
        if not required_methods.issubset(present_methods):
            continue
        n_r_exp, n_a_exp = expected_counts[s_name]
        if not _csv_counts_match(sub, n_r_exp, n_a_exp):
            continue
        if require_raw:
            if raw_df is None:
                continue
            sub_raw = raw_df[raw_df["sample"].astype(str) == s_name].copy()
            if len(sub_raw) == 0 or not _csv_counts_match(sub_raw, n_r_exp, n_a_exp):
                continue
            resumed_raw[s_name] = sub_raw
        resumed_main[s_name] = sub
        if wnn_df is not None:
            sub_wnn = wnn_df[wnn_df["sample"].astype(str) == s_name].copy()
            if len(sub_wnn) > 0:
                resumed_wnn[s_name] = sub_wnn

    return resumed_main, resumed_raw, resumed_wnn


def _load_resumed_setup2(
    ckpt_dir: Path,
    *,
    n_rna: int,
    n_atac: int,
    rna_cell_names: list[str],
    atac_cell_names: list[str],
    required_methods: set[str],
) -> tuple[pd.DataFrame, dict[str, DisjointIntegrationResult]] | None:
    """Load validated Setup 2 checkpoint summary + embeddings from `ckpt_dir`."""
    csv_path = ckpt_dir / "setup2_all_independent.csv"
    npz_path = ckpt_dir / "setup2_embeddings.npz"
    if not csv_path.is_file() or not npz_path.is_file():
        return None
    try:
        summary = pd.read_csv(csv_path, index_col=0)
    except Exception:
        return None
    summary.index.name = "method"
    present_methods = set(summary.index.astype(str).tolist())
    if not required_methods.issubset(present_methods):
        return None
    if not _csv_counts_match(summary, n_rna, n_atac):
        return None
    results = _reconstruct_results_from_checkpoint(
        summary,
        npz_path,
        n_rna=n_rna,
        n_atac=n_atac,
        rna_cell_names=rna_cell_names,
        atac_cell_names=atac_cell_names,
    )
    if results is None:
        return None
    return summary, results


def _slice_disjoint_split(
    split: DisjointMultiomeSplit,
    sample_key: str,
    sample_name: str,
) -> DisjointMultiomeSplit:
    """Extract a single-sample `DisjointMultiomeSplit` from a multi-sample split."""
    rna_mask = as_dataframe(split.rna_half.obs)[sample_key].astype(str).to_numpy() == sample_name
    atac_mask = as_dataframe(split.atac_half.obs)[sample_key].astype(str).to_numpy() == sample_name
    return DisjointMultiomeSplit(
        rna_half=split.rna_half[rna_mask].copy(),
        atac_half=split.atac_half[atac_mask].copy(),
        rna_half_heldout_atac=split.rna_half_heldout_atac[rna_mask].copy(),
        atac_half_heldout_rna=split.atac_half_heldout_rna[atac_mask].copy(),
    )


def run_multiome_benchmark(
    data: Any,
    atac: ad.AnnData | str | Path | None = None,
    *,
    config: BenchmarkConfig | None = None,
    predictor: BaseATACPredictor | None = None,
    ccres_df: pd.DataFrame | None = None,
    target_peaks_df: pd.DataFrame | None = None,
) -> MultiomeBenchmarkResult:
    """Run the generic single- or multi-sample disjoint 50/50 RNA-ATAC integration benchmark.

    Accepts either:
      1. A single `MuData` / `muon` object (in-memory or `.h5mu` path) passed as `data`, OR
      2. Two `AnnData` objects (in-memory or `.h5ad` paths) linked via `.obs_names`.

    When `config.sample_key` contains `>= 2` samples:
      - Metacell construction and AG2/Sequoia prediction run **strictly per sample**.
      - **Setup 1 (`"per_sample"`):** Benchmarks every sample independently and reports both
        per-sample metrics and cross-sample mean +/- std summaries.
      - **Setup 2 (`"all_independent"`):** Treats all `S` RNA halves and all `S` ATAC halves as
        `2S` independent batches, denoising each ATAC sample strictly within itself and running
        batch-aware Harmony (`2S` batches), GLUE (`use_batch`), and multi-batch scIB evaluation.

    Args:
        data: `MuData` object, `.h5mu` path, `(rna, atac)` tuple, or RNA `AnnData`/`.h5ad` path.
        atac: Optional ATAC `AnnData` or `.h5ad` path when `data` is RNA.
        config: Optional `BenchmarkConfig` controlling setups, window selection, metacells,
            denoising, integration methods, caching, and output saving.
        predictor: Optional custom `BaseATACPredictor` (e.g., `MockAlphaGenome2Predictor` or
            `SequoiaATACPredictor`). Defaults to live `AlphaGenome2Predictor`.
        ccres_df: Optional preloaded ENCODE cCRE DataFrame (avoids disk/network reload).

    Returns:
        `MultiomeBenchmarkResult` holding Setup 1, Setup 2, budget, and optional open-cCRE tables.
    """
    t_total = time.perf_counter()
    ensure_runtime_blas_cap()
    cfg = config if config is not None else BenchmarkConfig()
    active_log_path: Path | None
    if cfg.log_file is not None:
        active_log_path = Path(cfg.log_file)
    elif cfg.output_dir is not None and not cfg.dry_run:
        active_log_path = Path(cfg.output_dir) / "benchmark.log"
    else:
        active_log_path = None

    log_token = _ACTIVE_LOG_FILE.set(active_log_path)
    try:
        return _run_multiome_benchmark_body(
            data,
            atac,
            cfg=cfg,
            predictor=predictor,
            ccres_df=ccres_df,
            target_peaks_df=target_peaks_df,
            active_log_path=active_log_path,
            t_total=t_total,
        )
    finally:
        _ACTIVE_LOG_FILE.reset(log_token)


def _run_multiome_benchmark_body(
    data: Any,
    atac: ad.AnnData | str | Path | None,
    *,
    cfg: BenchmarkConfig,
    predictor: BaseATACPredictor | None,
    ccres_df: pd.DataFrame | None,
    target_peaks_df: pd.DataFrame | None,
    active_log_path: Path | None,
    t_total: float,
) -> MultiomeBenchmarkResult:
    """Internal implementation of `run_multiome_benchmark` wrapped by `_ACTIVE_LOG_FILE` scope."""
    v_log = bool(cfg.verbose)

    # Validate optional integration packages upfront before paying any API calls.
    if not cfg.dry_run:
        _validate_optional_integration_deps(cfg)

    if active_log_path is not None:
        _log_progress(
            f"Detailed logs (incl. scGLUE per-epoch output) -> {active_log_path}",
            enabled=v_log,
        )
    _log_progress("Loading paired multiome input...", enabled=v_log)
    rna_full, atac_full = load_multiome_input(
        data,
        atac,
        rna_mod_key=cfg.rna_mod_key,
        atac_mod_key=cfg.atac_mod_key,
        rna_counts_layer=cfg.rna_counts_layer,
        atac_counts_layer=cfg.atac_counts_layer,
        gene_id_col=cfg.gene_id_col,
        gene_annotation_path=cfg.gene_annotation_path,
        sample_key=cfg.sample_key,
        cell_type_key=cfg.cell_type_key,
    )

    obs_df = as_dataframe(rna_full.obs)
    active_sample_key: str | None = None
    if cfg.sample_key is not None:
        if cfg.sample_key not in obs_df.columns:
            raise KeyError(
                f"`sample_key={cfg.sample_key!r}` not found in `.obs` "
                f"(available: {list(obs_df.columns)})."
            )
        valid_s, clean_s = valid_label_mask(obs_df[cfg.sample_key])
        if not np.all(valid_s):
            n_bad = int((~valid_s).sum())
            raise ValueError(
                f"`sample_key={cfg.sample_key!r}` contains {n_bad} missing/NaN entry(ies); "
                "drop or fill missing sample IDs before running the benchmark."
            )
        rna_full.obs[cfg.sample_key] = clean_s
        atac_full.obs[cfg.sample_key] = clean_s
        sample_names = list(dict.fromkeys(clean_s.tolist()))
        if len(sample_names) >= 2:
            active_sample_key = cfg.sample_key
    else:
        sample_names = ["all"]

    # Resolve cell-type labels cleanly without throwing if absent.
    active_cell_type_key: str | None = None
    cell_type_source = "none"
    has_provided_ct = False
    if cfg.cell_type_key is not None and cfg.cell_type_key in obs_df.columns:
        non_null_ct = [
            str(v).strip()
            for v in obs_df[cfg.cell_type_key].dropna().tolist()
            if str(v).strip().lower() not in {"", "nan", "none", "<na>", "na", "null"}
        ]
        has_provided_ct = len(set(non_null_ct)) >= 2
    if has_provided_ct:
        active_cell_type_key = cfg.cell_type_key
        cell_type_source = "provided"
    else:
        if cfg.auto_cluster_single_sample and active_sample_key is None:
            auto_labels = _cluster_paired_multiome_labels(
                rna_full,
                atac_full,
                modality=cfg.auto_cluster_modality,
                resolution=cfg.auto_cluster_resolution,
                n_components=cfg.n_components,
                seed=cfg.seed,
            )
            n_auto_clusters = int(len(np.unique(auto_labels)))
            if n_auto_clusters >= 2:
                active_cell_type_key = "_auto_multiome_cluster"
                cell_type_source = "auto_multiome_leiden"
                rna_full.obs[active_cell_type_key] = auto_labels
                atac_full.obs[active_cell_type_key] = auto_labels
                warnings.warn(
                    f"No cell-type labels found (cell_type_key={cfg.cell_type_key!r}); "
                    f"generated {n_auto_clusters} joint RNA+ATAC multiome Leiden clusters "
                    f"(modality={cfg.auto_cluster_modality}, resolution={cfg.auto_cluster_resolution}) "
                    "as proxy labels for this single-sample dataset.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    "Auto-clustering produced fewer than 2 clusters; skipping cell-type "
                    "label-based metrics (computing label-free withheld-modality imputation "
                    "and iLISI mixing metrics only).",
                    UserWarning,
                    stacklevel=2,
                )
        else:
            extra_hint = (
                " Note: `auto_cluster_single_sample=True` only applies to single-sample datasets "
                "(disabled for multi-sample datasets to avoid confounding clusters with sample batch effects)."
                if cfg.auto_cluster_single_sample and active_sample_key is not None
                else (
                    " For single-sample datasets, you may optionally set "
                    "`auto_cluster_single_sample=True` (CLI: `--auto-cluster-cell-types`) to "
                    "cluster the paired multiome first."
                    if active_sample_key is None
                    else ""
                )
            )
            warnings.warn(
                f"Cell-type labels are unavailable (cell_type_key={cfg.cell_type_key!r} not found "
                "or <2 classes); skipping cell-type label-based metrics (label transfer, ASW_CT, "
                "cLISI, Leiden ARI/NMI, ASW_modality/batch, bio_score, scib_overall) and "
                f"evaluating on label-free metrics instead.{extra_hint}",
                UserWarning,
                stacklevel=2,
            )

    # Stratified 50/50 split per sample so Setup 1 and Setup 2 share identical cell partitions.
    n_cells_total = int(rna_full.n_obs)
    _log_progress(
        f"Loaded {n_cells_total:,} paired cells across {len(sample_names)} sample(s) "
        f"(cell_type={active_cell_type_key!r}, source={cell_type_source}); "
        f"splitting disjointly (atac_fraction={cfg.atac_fraction})...",
        enabled=v_log,
    )
    split_all = split_multiome_disjoint(
        rna_full,
        atac_full,
        atac_fraction=cfg.atac_fraction,
        stratify_key=active_cell_type_key,
        sample_key=active_sample_key,
        include_heldout=not cfg.dry_run,
        seed=cfg.seed,
    )
    if cfg.dry_run and not cfg.run_open_ccre_recovery:
        # Release full-dataset matrices immediately during dry-run to cut peak RAM in half.
        rna_full = ad.AnnData()
        atac_full = ad.AnnData()
        gc.collect()

    run_setup1 = "per_sample" in cfg.setups
    run_setup2 = ("all_independent" in cfg.setups) and (active_sample_key is not None)

    # Validate minimum cells per half upfront BEFORE paying any remote API calls.
    if split_all.rna_half.n_obs < 10 or split_all.atac_half.n_obs < 10:
        raise ValueError(
            f"Disjoint split produced too few cells (RNA half={split_all.rna_half.n_obs}, "
            f"ATAC half={split_all.atac_half.n_obs}; need >= 10 cells in each half)."
        )
    if run_setup1 and active_sample_key is not None:
        rna_s_vals = as_dataframe(split_all.rna_half.obs)[active_sample_key].astype(str).to_numpy()
        atac_s_vals = (
            as_dataframe(split_all.atac_half.obs)[active_sample_key].astype(str).to_numpy()
        )
        too_small = [
            f"{s_name} (RNA={int(np.sum(rna_s_vals == s_name))}, "
            f"ATAC={int(np.sum(atac_s_vals == s_name))})"
            for s_name in sample_names
            if int(np.sum(rna_s_vals == s_name)) < 10 or int(np.sum(atac_s_vals == s_name)) < 10
        ]
        if too_small:
            raise ValueError(
                "Setup 1 requires >= 10 cells in each disjoint half per sample (typically >= 20 "
                f"paired cells/sample at 50/50 split); undersized sample(s): {', '.join(too_small)}."
            )

    budget_frames: list[pd.DataFrame] = []
    shared_atac_mapped: ad.AnnData | None = None
    shared_peaks_df: pd.DataFrame | None = None
    shared_pred_res: PerSamplePredictionResult | None = None
    window_prep_cache_hits = 0

    need_shared = (
        target_peaks_df is not None
        or run_setup2
        or cfg.window_selection_mode == "shared_atac"
        or active_sample_key is None
    )
    if need_shared:
        if target_peaks_df is not None:
            parsed_targets = parse_peaks(target_peaks_df)
            primary_t = parsed_targets["chrom"].isin(GRCH38_CHROM_LENGTHS).to_numpy()
            if not np.any(primary_t):
                raise ValueError(
                    "`target_peaks_df` contains no peaks on primary GRCh38 chromosomes."
                )
            if not np.all(primary_t):
                n_drop_t = int((~primary_t).sum())
                warnings.warn(
                    f"Dropped {n_drop_t} non-primary-contig peak(s) from `target_peaks_df`.",
                    UserWarning,
                    stacklevel=2,
                )
            shared_peaks_df = parsed_targets.loc[primary_t].reset_index(drop=True)
            if not cfg.dry_run:
                shared_atac_mapped = map_atac_to_ccres(
                    split_all.atac_half,
                    shared_peaks_df,
                    min_overlap_bp=cfg.min_overlap_bp,
                    drop_empty_ccres=False,
                )
        else:
            shared_atac_mapped, shared_peaks_df, win_hit = _select_target_features_from_atac(
                split_all.atac_half,
                ccres_df=ccres_df,
                config=cfg,
                seed=cfg.seed,
                dry_run=cfg.dry_run,
            )
            if win_hit:
                window_prep_cache_hits += 1
            _log_progress(
                f"Target features ready: {len(shared_peaks_df):,} peaks/cCREs "
                f"({'prep_cache HIT' if win_hit else 'freshly selected'}).",
                enabled=v_log,
            )
        t_pred = time.perf_counter()
        _log_progress(
            f"Running per-sample {'dry-run budget planning' if cfg.dry_run else 'ATAC prediction'} "
            f"across {len(sample_names)} sample(s)...",
            enabled=v_log,
        )
        shared_pred_res = predict_per_sample(
            split_all.rna_half,
            shared_peaks_df,
            sample_key=active_sample_key,
            gene_id_col=cfg.gene_id_col,
            protocol=cfg.protocol,
            target_k_per_sample=cfg.target_k_per_sample,
            cells_per_metacell=cfg.cells_per_metacell,
            min_k_per_sample=cfg.min_k_per_sample,
            max_k_per_sample=cfg.max_k_per_sample,
            min_cells_per_metacell=cfg.min_cells_per_metacell,
            sampling=cfg.sampling,
            weight_method=cfg.weight_method,
            top_m=cfg.top_m,
            cache_dir=cfg.cache_dir,
            predictor=predictor,
            max_workers=cfg.max_workers,
            dry_run=cfg.dry_run,
            seed=cfg.seed,
        )
        b_shared = shared_pred_res.budget_table.copy()
        b_shared.insert(0, "scope", "shared_windows")
        budget_frames.append(b_shared)
        mc_hits_sh = (
            int(b_shared["prep_cache_hit"].astype(bool).sum())
            if "prep_cache_hit" in b_shared.columns
            else 0
        )
        _log_progress(
            f"Per-sample {'planning' if cfg.dry_run else 'prediction'} complete in "
            f"{time.perf_counter() - t_pred:.1f}s "
            f"(api_calls={shared_pred_res.api_calls_made}, api_cache_hits={shared_pred_res.cache_hits}, "
            f"metacell_prep_hits={mc_hits_sh}/{len(b_shared)}).",
            enabled=v_log,
        )

    # Optional per-sample window selection for Setup 1 (skipped when external target_peaks_df is given).
    per_sample_setup1_inputs: dict[str, tuple[DisjointMultiomeSplit, ad.AnnData, ad.AnnData]] = {}
    if (
        target_peaks_df is None
        and run_setup1
        and active_sample_key is not None
        and cfg.window_selection_mode == "per_sample_for_setup1"
    ):
        for s_idx, s_name in enumerate(sample_names):
            split_s = _slice_disjoint_split(split_all, active_sample_key, s_name)
            mapped_s, peaks_s, win_hit_s = _select_target_features_from_atac(
                split_s.atac_half,
                ccres_df=ccres_df,
                config=cfg,
                seed=cfg.seed + s_idx,
                dry_run=cfg.dry_run,
            )
            if win_hit_s:
                window_prep_cache_hits += 1
            pred_s_res = predict_per_sample(
                split_s.rna_half,
                peaks_s,
                sample_key=None,
                gene_id_col=cfg.gene_id_col,
                protocol=cfg.protocol,
                target_k_per_sample=cfg.target_k_per_sample,
                cells_per_metacell=cfg.cells_per_metacell,
                min_k_per_sample=cfg.min_k_per_sample,
                max_k_per_sample=cfg.max_k_per_sample,
                min_cells_per_metacell=cfg.min_cells_per_metacell,
                sampling=cfg.sampling,
                weight_method=cfg.weight_method,
                top_m=cfg.top_m,
                cache_dir=cfg.cache_dir,
                predictor=predictor,
                max_workers=cfg.max_workers,
                dry_run=cfg.dry_run,
                seed=cfg.seed + s_idx,
            )
            b_s = pred_s_res.budget_table.copy()
            b_s["sample"] = s_name
            b_s.insert(0, "scope", "setup1_per_sample_windows")
            budget_frames.append(b_s)
            if not cfg.dry_run and pred_s_res.pred_atac is not None and mapped_s is not None:
                selected_ids = peaks_s["peak_id"].tolist()
                per_sample_setup1_inputs[s_name] = (
                    split_s,
                    pred_s_res.pred_atac,
                    mapped_s[:, selected_ids].copy(),
                )

    # Optional Track (planned BEFORE dry_run return so budget_table includes open_ccre calls).
    open_pred_res: PerSamplePredictionResult | None = None
    if cfg.run_open_ccre_recovery:
        all_ccres = (
            ccres_df
            if ccres_df is not None
            else load_encode_ccres(
                version=cfg.encode_ccre_version,
                data_dir=cfg.encode_ccre_dir,
                ccre_classes=None,
            )
        )
        unbiased_df = select_unbiased_ccres(
            all_ccres,
            chroms=cfg.open_ccre_chroms,
            max_windows=cfg.open_ccre_max_windows,
            seed=cfg.seed,
        )
        open_pred_res = predict_per_sample(
            rna_full,
            unbiased_df,
            sample_key=active_sample_key,
            gene_id_col=cfg.gene_id_col,
            protocol=cfg.protocol,
            target_k_per_sample=cfg.target_k_per_sample,
            cells_per_metacell=cfg.cells_per_metacell,
            min_k_per_sample=cfg.min_k_per_sample,
            max_k_per_sample=cfg.max_k_per_sample,
            min_cells_per_metacell=cfg.min_cells_per_metacell,
            sampling=cfg.sampling,
            weight_method=cfg.weight_method,
            top_m=cfg.top_m,
            cache_dir=cfg.cache_dir,
            predictor=predictor,
            max_workers=cfg.max_workers,
            dry_run=cfg.dry_run,
            seed=cfg.seed,
        )
        b_open = open_pred_res.budget_table.copy()
        b_open.insert(0, "scope", "open_ccre")
        budget_frames.append(b_open)

    # Optional K-sweep ablation predictions (planned BEFORE dry_run return for budget accuracy).
    k_sweep_preds: dict[int, ad.AnnData] = {}
    if cfg.run_ablations and cfg.ablation_k_values and shared_peaks_df is not None:
        for k_val in sorted(set(cfg.ablation_k_values)):
            if k_val < 2:
                continue
            if (
                shared_pred_res is not None
                and cfg.target_k_per_sample is not None
                and int(k_val) == int(cfg.target_k_per_sample)
            ):
                if not cfg.dry_run and shared_pred_res.pred_atac is not None:
                    k_sweep_preds[int(k_val)] = shared_pred_res.pred_atac
                continue
            k_res = predict_per_sample(
                split_all.rna_half,
                shared_peaks_df,
                sample_key=active_sample_key,
                gene_id_col=cfg.gene_id_col,
                protocol=cfg.protocol,
                target_k_per_sample=int(k_val),
                cells_per_metacell=cfg.cells_per_metacell,
                min_k_per_sample=2,
                max_k_per_sample=max(cfg.max_k_per_sample, int(k_val)),
                min_cells_per_metacell=cfg.min_cells_per_metacell,
                sampling=cfg.sampling,
                weight_method=cfg.weight_method,
                top_m=cfg.top_m,
                cache_dir=cfg.cache_dir,
                predictor=predictor,
                max_workers=cfg.max_workers,
                dry_run=cfg.dry_run,
                seed=cfg.seed,
            )
            b_k = k_res.budget_table.copy()
            b_k.insert(0, "scope", f"ablation_k={k_val}")
            budget_frames.append(b_k)
            if not cfg.dry_run and k_res.pred_atac is not None:
                k_sweep_preds[int(k_val)] = k_res.pred_atac

    budget_table = pd.concat(budget_frames, ignore_index=True) if budget_frames else pd.DataFrame()
    metacell_prep_cache_hits = (
        int(budget_table["prep_cache_hit"].astype(bool).sum())
        if "prep_cache_hit" in budget_table.columns
        else 0
    )

    if cfg.dry_run:
        return MultiomeBenchmarkResult(
            config=cfg,
            samples=sample_names,
            budget_table=budget_table,
            metadata={
                "dry_run": True,
                "n_cells_total": n_cells_total,
                "n_rna_half": int(split_all.rna_half.n_obs),
                "n_atac_half": int(split_all.atac_half.n_obs),
                "n_samples": int(len(sample_names)),
                "planned_api_calls_total": int(budget_table["planned_api_calls"].sum())
                if "planned_api_calls" in budget_table.columns
                else 0,
                "window_prep_cache_hits": window_prep_cache_hits,
                "metacell_prep_cache_hits": metacell_prep_cache_hits,
            },
        )

    ckpt_dir = Path(cfg.output_dir) if cfg.output_dir is not None else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        budget_table.to_csv(ckpt_dir / "budget_summary.csv", index=False)

    rna_var_all = as_dataframe(split_all.rna_half.var)
    has_gene_intervals = "interval" in rna_var_all.columns and bool(
        rna_var_all["interval"].astype(str).str.contains(r"^chr[^:]+:\d+-\d+$", regex=True).sum()
        >= 5
    )
    required_resume_methods = _expected_required_methods(
        cfg, has_gene_intervals=has_gene_intervals
    )
    required_resume_base = required_resume_methods - {"S4_GLUE"}
    can_additive_glue = bool(cfg.include_glue and has_gene_intervals)
    if active_sample_key is not None:
        rna_s_arr = as_dataframe(split_all.rna_half.obs)[active_sample_key].astype(str).to_numpy()
        atac_s_arr = as_dataframe(split_all.atac_half.obs)[active_sample_key].astype(str).to_numpy()
        expected_s1_counts = {
            s_name: (int(np.sum(rna_s_arr == s_name)), int(np.sum(atac_s_arr == s_name)))
            for s_name in sample_names
        }
    else:
        expected_s1_counts = {
            sample_names[0]: (int(split_all.rna_half.n_obs), int(split_all.atac_half.n_obs))
        }

    # =========================================================================
    # SETUP 1: Benchmark every sample separately
    # =========================================================================
    setup1_per_sample: pd.DataFrame | None = None
    setup1_summary: pd.DataFrame | None = None
    setup1_results: dict[str, dict[str, DisjointIntegrationResult]] = {}
    setup1_raw_per_sample: pd.DataFrame | None = None
    setup1_raw_summary: pd.DataFrame | None = None
    resumed_s1_main: dict[str, pd.DataFrame] = {}
    resumed_s1_needs_glue: dict[str, pd.DataFrame] = {}
    resumed_s1_raw: dict[str, pd.DataFrame] = {}
    resumed_s1_wnn: dict[str, pd.DataFrame] = {}

    if run_setup1:
        if cfg.resume and ckpt_dir is not None:
            resumed_s1_main, resumed_s1_raw, resumed_s1_wnn = _load_resumed_setup1_samples(
                ckpt_dir,
                sample_names,
                expected_s1_counts,
                required_resume_methods,
                require_raw=bool(cfg.include_raw_atac and cfg.denoise_atac),
            )
            if can_additive_glue:
                remaining_for_glue = [s for s in sample_names if s not in resumed_s1_main]
                if remaining_for_glue:
                    glue_base, glue_raw, glue_wnn = _load_resumed_setup1_samples(
                        ckpt_dir,
                        remaining_for_glue,
                        expected_s1_counts,
                        required_resume_base,
                        require_raw=bool(cfg.include_raw_atac and cfg.denoise_atac),
                    )
                    resumed_s1_needs_glue.update(glue_base)
                    resumed_s1_raw.update(glue_raw)
                    resumed_s1_wnn.update(glue_wnn)

            if resumed_s1_main or resumed_s1_needs_glue:
                n_full_rem = len(sample_names) - len(resumed_s1_main) - len(resumed_s1_needs_glue)
                glue_note = (
                    f", {len(resumed_s1_needs_glue)} additive S4_GLUE-only"
                    if resumed_s1_needs_glue
                    else ""
                )
                _log_progress(
                    f"[Setup 1] Resumed {len(resumed_s1_main)}/{len(sample_names)} completed "
                    f"sample(s){glue_note} from {ckpt_dir / 'setup1_per_sample.csv'} "
                    f"({n_full_rem} full run(s) remaining).",
                    enabled=v_log,
                )
                # For single-sample resume, also reload setup1_embeddings.npz if present.
                if len(sample_names) == 1:
                    s0 = sample_names[0]
                    s0_src = resumed_s1_main.get(s0)
                    if s0_src is None:
                        s0_src = resumed_s1_needs_glue.get(s0)
                    if s0_src is not None:
                        s0_df = s0_src.set_index("method")
                        s0_res = _reconstruct_results_from_checkpoint(
                            s0_df,
                            ckpt_dir / "setup1_embeddings.npz",
                            n_rna=int(split_all.rna_half.n_obs),
                            n_atac=int(split_all.atac_half.n_obs),
                            rna_cell_names=split_all.rna_half.obs_names.astype(str).tolist(),
                            atac_cell_names=split_all.atac_half.obs_names.astype(str).tolist(),
                        )
                        if s0_res is not None:
                            setup1_results[s0] = s0_res

        s1_rows: list[pd.DataFrame] = []
        s1_raw_rows: list[pd.DataFrame] = []

        for s_idx, s_name in enumerate(sample_names):
            if s_name in resumed_s1_main:
                s1_rows.append(resumed_s1_main[s_name])
                if s_name in resumed_s1_raw:
                    s1_raw_rows.append(resumed_s1_raw[s_name])
                continue

            t_s1 = time.perf_counter()
            if s_name in per_sample_setup1_inputs:
                split_s, pred_s, atac_ccre_raw_s = per_sample_setup1_inputs[s_name]
            else:
                assert (
                    shared_pred_res is not None
                    and shared_pred_res.pred_atac is not None
                    and shared_atac_mapped is not None
                    and shared_peaks_df is not None
                )
                selected_ids = shared_peaks_df["peak_id"].tolist()
                if active_sample_key is not None:
                    split_s = _slice_disjoint_split(split_all, active_sample_key, s_name)
                    pred_keep = split_s.rna_half.obs_names.intersection(
                        shared_pred_res.pred_atac.obs_names
                    )
                    pred_s = shared_pred_res.pred_atac[pred_keep].copy()
                    atac_ccre_raw_s = shared_atac_mapped[
                        split_s.atac_half.obs_names, selected_ids
                    ].copy()
                else:
                    split_s = split_all
                    pred_s = shared_pred_res.pred_atac
                    atac_ccre_raw_s = shared_atac_mapped[:, selected_ids].copy()

            if s_name in resumed_s1_needs_glue:
                base_df_s = resumed_s1_needs_glue[s_name].copy()
                base_df_s = base_df_s[base_df_s["method"].astype(str) != "S4_GLUE"].copy()
                _log_progress(
                    f"[Setup 1 {s_idx + 1}/{len(sample_names)}] {s_name}: resuming "
                    f"{len(base_df_s)} existing method(s) and running S4_GLUE only "
                    f"({split_s.rna_half.n_obs:,} RNA + {split_s.atac_half.n_obs:,} ATAC cells)...",
                    enabled=v_log,
                )
                df_glue_s, res_glue_s = run_disjoint_glue_only(
                    split_s,
                    rna_obs_names=pred_s.obs_names,
                    atac_obs_names=atac_ccre_raw_s.obs_names,
                    cell_type_key=active_cell_type_key,
                    sample_key=None,
                    n_components=cfg.n_components,
                    glue_max_epochs=cfg.glue_max_epochs,
                    seed=cfg.seed + s_idx,
                )
                df_glue_out = df_glue_s.reset_index()
                df_glue_out.insert(0, "sample", s_name)
                merged_s = pd.concat([base_df_s, df_glue_out], ignore_index=True, sort=False)
                s1_rows.append(merged_s)
                if s_name in resumed_s1_raw:
                    s1_raw_rows.append(resumed_s1_raw[s_name])
                if s_name in setup1_results:
                    setup1_results[s_name]["S4_GLUE"] = res_glue_s
                else:
                    setup1_results[s_name] = {"S4_GLUE": res_glue_s}
                _log_progress(
                    f"[Setup 1 {s_idx + 1}/{len(sample_names)}] {s_name} (S4_GLUE only) done in "
                    f"{time.perf_counter() - t_s1:.1f}s.",
                    enabled=v_log,
                )
                if ckpt_dir is not None:
                    # Include remaining untouched resumed samples so checkpoint stays complete.
                    remaining_resumed = [
                        resumed_s1_main[r]
                        for r in sample_names[s_idx + 1 :]
                        if r in resumed_s1_main
                    ] + [
                        resumed_s1_needs_glue[r]
                        for r in sample_names[s_idx + 1 :]
                        if r in resumed_s1_needs_glue
                    ]
                    pd.concat([*s1_rows, *remaining_resumed], ignore_index=True, sort=False).to_csv(
                        ckpt_dir / "setup1_per_sample.csv", index=False
                    )
                continue

            _log_progress(
                f"[Setup 1 {s_idx + 1}/{len(sample_names)}] {s_name} "
                f"({split_s.rna_half.n_obs:,} RNA + {split_s.atac_half.n_obs:,} ATAC cells, "
                f"glue={cfg.include_glue})...",
                enabled=v_log,
            )

            if cfg.denoise_atac:
                atac_ccre_target_s = denoise_atac_wknn(
                    atac_ccre_raw_s,
                    lsi_source_atac=split_s.atac_half,
                    k=min(cfg.denoise_k, max(3, split_s.atac_half.n_obs - 1)),
                    n_steps=cfg.denoise_steps,
                    kernel=cfg.denoise_kernel,
                    library_norm=True,
                    seed=cfg.seed + s_idx,
                )
            else:
                atac_ccre_target_s = atac_ccre_raw_s

            df_s, res_s = run_disjoint_vertical_benchmark(
                split_s,
                pred_s,
                atac_ccre_target_s,
                cell_type_key=active_cell_type_key,
                sample_key=None,
                n_components=cfg.n_components,
                harmony_theta=cfg.harmony_theta,
                denoise_gene_activity=cfg.denoise_atac,
                include_snapatac2=cfg.include_snapatac2,
                include_ot=cfg.include_ot,
                include_glue=cfg.include_glue,
                glue_max_epochs=cfg.glue_max_epochs,
                seed=cfg.seed + s_idx,
            )
            setup1_results[s_name] = res_s
            df_s_out = df_s.reset_index()
            df_s_out.insert(0, "sample", s_name)
            s1_rows.append(df_s_out)

            if cfg.include_raw_atac and cfg.denoise_atac:
                df_raw_s, _ = run_disjoint_vertical_benchmark(
                    split_s,
                    pred_s,
                    atac_ccre_raw_s,
                    cell_type_key=active_cell_type_key,
                    sample_key=None,
                    n_components=cfg.n_components,
                    harmony_theta=cfg.harmony_theta,
                    denoise_gene_activity=False,
                    include_snapatac2=cfg.include_snapatac2,
                    include_ot=cfg.include_ot,
                    include_glue=False,
                    seed=cfg.seed + s_idx,
                )
                df_raw_out = df_raw_s.reset_index()
                df_raw_out.insert(0, "sample", s_name)
                s1_raw_rows.append(df_raw_out)

            _log_progress(
                f"[Setup 1 {s_idx + 1}/{len(sample_names)}] {s_name} done in "
                f"{time.perf_counter() - t_s1:.1f}s.",
                enabled=v_log,
            )
            # Incremental checkpoint save so partial Setup 1 progress is never lost.
            if ckpt_dir is not None:
                remaining_resumed = [
                    resumed_s1_main[r]
                    for r in sample_names[s_idx + 1 :]
                    if r in resumed_s1_main
                ] + [
                    resumed_s1_needs_glue[r]
                    for r in sample_names[s_idx + 1 :]
                    if r in resumed_s1_needs_glue
                ]
                pd.concat([*s1_rows, *remaining_resumed], ignore_index=True, sort=False).to_csv(
                    ckpt_dir / "setup1_per_sample.csv", index=False
                )

        setup1_per_sample = add_scib_minmax_scores(
            pd.concat(s1_rows, ignore_index=True, sort=False), group_col="sample"
        )
        setup1_summary = _aggregate_setup1_tables(setup1_per_sample)
        if s1_raw_rows:
            setup1_raw_per_sample = add_scib_minmax_scores(
                pd.concat(s1_raw_rows, ignore_index=True, sort=False), group_col="sample"
            )
            setup1_raw_summary = _aggregate_setup1_tables(setup1_raw_per_sample)
        if ckpt_dir is not None:
            setup1_per_sample.to_csv(ckpt_dir / "setup1_per_sample.csv", index=False)
            setup1_summary.to_csv(ckpt_dir / "setup1_summary.csv")
            if setup1_raw_per_sample is not None:
                setup1_raw_per_sample.to_csv(ckpt_dir / "setup1_raw_per_sample.csv", index=False)
            if setup1_raw_summary is not None:
                setup1_raw_summary.to_csv(ckpt_dir / "setup1_raw_summary.csv")
            _log_progress(f"Checkpointed Setup 1 tables to {ckpt_dir}", enabled=v_log)

    # =========================================================================
    # SETUP 2: Treat all S RNA halves and all S ATAC halves as 2S independent samples
    # =========================================================================
    setup2_summary: pd.DataFrame | None = None
    setup2_results: dict[str, DisjointIntegrationResult] = {}
    setup2_raw_summary: pd.DataFrame | None = None
    resumed_s2 = False

    if run_setup2:
        resumed_s2_loaded: tuple[pd.DataFrame, dict[str, DisjointIntegrationResult]] | None = None
        resumed_s2_base: tuple[pd.DataFrame, dict[str, DisjointIntegrationResult]] | None = None
        if cfg.resume and ckpt_dir is not None:
            resumed_s2_loaded = _load_resumed_setup2(
                ckpt_dir,
                n_rna=int(split_all.rna_half.n_obs),
                n_atac=int(split_all.atac_half.n_obs),
                rna_cell_names=split_all.rna_half.obs_names.astype(str).tolist(),
                atac_cell_names=split_all.atac_half.obs_names.astype(str).tolist(),
                required_methods=required_resume_methods,
            )
            if resumed_s2_loaded is None and can_additive_glue:
                resumed_s2_base = _load_resumed_setup2(
                    ckpt_dir,
                    n_rna=int(split_all.rna_half.n_obs),
                    n_atac=int(split_all.atac_half.n_obs),
                    rna_cell_names=split_all.rna_half.obs_names.astype(str).tolist(),
                    atac_cell_names=split_all.atac_half.obs_names.astype(str).tolist(),
                    required_methods=required_resume_base,
                )

        if resumed_s2_loaded is not None and ckpt_dir is not None:
            setup2_summary, setup2_results = resumed_s2_loaded
            setup2_summary = add_scib_minmax_scores(setup2_summary)
            resumed_s2 = True
            _log_progress(
                f"[Setup 2] Resumed {len(setup2_results)} method(s) from "
                f"{ckpt_dir / 'setup2_all_independent.csv'} & setup2_embeddings.npz.",
                enabled=v_log,
            )
            if cfg.include_raw_atac and cfg.denoise_atac:
                raw_s2_path = ckpt_dir / "setup2_raw_all_independent.csv"
                if raw_s2_path.is_file():
                    with contextlib.suppress(Exception):
                        cand_raw_s2 = pd.read_csv(raw_s2_path, index_col=0)
                        cand_raw_s2.index.name = "method"
                        if _csv_counts_match(
                            cand_raw_s2,
                            int(split_all.rna_half.n_obs),
                            int(split_all.atac_half.n_obs),
                        ):
                            setup2_raw_summary = cand_raw_s2
        elif resumed_s2_base is not None and ckpt_dir is not None:
            t_s2 = time.perf_counter()
            base_s2_df, base_s2_res = resumed_s2_base
            base_s2_df = base_s2_df.loc[base_s2_df.index.astype(str) != "S4_GLUE"].copy()
            base_s2_res.pop("S4_GLUE", None)
            _log_progress(
                f"[Setup 2] Resumed {len(base_s2_res)} existing method(s) from "
                f"{ckpt_dir / 'setup2_all_independent.csv'} & setup2_embeddings.npz; "
                f"running S4_GLUE only ({split_all.rna_half.n_obs:,} RNA + "
                f"{split_all.atac_half.n_obs:,} ATAC cells)...",
                enabled=v_log,
            )
            df_glue_s2, res_glue_s2 = run_disjoint_glue_only(
                split_all,
                rna_obs_names=(
                    shared_pred_res.pred_atac.obs_names
                    if shared_pred_res is not None and shared_pred_res.pred_atac is not None
                    else None
                ),
                atac_obs_names=(
                    shared_atac_mapped.obs_names if shared_atac_mapped is not None else None
                ),
                cell_type_key=active_cell_type_key,
                sample_key=active_sample_key,
                n_components=cfg.n_components,
                glue_max_epochs=cfg.glue_max_epochs,
                seed=cfg.seed,
            )
            setup2_summary = pd.concat([base_s2_df, df_glue_s2], sort=False)
            setup2_summary.index.name = "method"
            setup2_summary = add_scib_minmax_scores(setup2_summary)
            setup2_results = {**base_s2_res, "S4_GLUE": res_glue_s2}
            resumed_s2 = True
            _log_progress(
                f"[Setup 2] S4_GLUE additive resume done in {time.perf_counter() - t_s2:.1f}s "
                f"({len(setup2_results)} total methods).",
                enabled=v_log,
            )
            setup2_summary.to_csv(ckpt_dir / "setup2_all_independent.csv")
            _save_embeddings_npz_atomic(ckpt_dir / "setup2_embeddings.npz", setup2_results)
            _log_progress(
                f"Checkpointed merged Setup 2 table & embeddings to {ckpt_dir}", enabled=v_log
            )
            if cfg.include_raw_atac and cfg.denoise_atac:
                raw_s2_path = ckpt_dir / "setup2_raw_all_independent.csv"
                if raw_s2_path.is_file():
                    with contextlib.suppress(Exception):
                        cand_raw_s2 = pd.read_csv(raw_s2_path, index_col=0)
                        cand_raw_s2.index.name = "method"
                        if _csv_counts_match(
                            cand_raw_s2,
                            int(split_all.rna_half.n_obs),
                            int(split_all.atac_half.n_obs),
                        ):
                            setup2_raw_summary = cand_raw_s2
        else:
            t_s2 = time.perf_counter()
            assert (
                active_sample_key is not None
                and shared_pred_res is not None
                and shared_pred_res.pred_atac is not None
                and shared_atac_mapped is not None
                and shared_peaks_df is not None
            )
            _log_progress(
                f"[Setup 2] Integrating {2 * len(sample_names)} independent batches "
                f"({split_all.rna_half.n_obs:,} RNA + {split_all.atac_half.n_obs:,} ATAC cells, "
                f"ot={cfg.include_ot}, glue={cfg.include_glue})...",
                enabled=v_log,
            )
            selected_ids = shared_peaks_df["peak_id"].tolist()
            atac_ccre_raw_all = shared_atac_mapped[:, selected_ids].copy()

            # Denoise strictly per ATAC sample (block-diagonal transition matrix -> 0 cross-sample leakage).
            if cfg.denoise_atac:
                atac_ccre_target_all = denoise_atac_wknn(
                    atac_ccre_raw_all,
                    lsi_source_atac=split_all.atac_half,
                    batch_key=active_sample_key,
                    k=cfg.denoise_k,
                    n_steps=cfg.denoise_steps,
                    kernel=cfg.denoise_kernel,
                    library_norm=True,
                    seed=cfg.seed,
                )
            else:
                atac_ccre_target_all = atac_ccre_raw_all

            setup2_summary, setup2_results = run_disjoint_vertical_benchmark(
                split_all,
                shared_pred_res.pred_atac,
                atac_ccre_target_all,
                cell_type_key=active_cell_type_key,
                sample_key=active_sample_key,
                feature_scaling=cfg.feature_scaling,
                n_components=cfg.n_components,
                harmony_theta=cfg.harmony_theta,
                denoise_gene_activity=cfg.denoise_atac,
                include_snapatac2=cfg.include_snapatac2,
                include_ot=cfg.include_ot,
                include_glue=cfg.include_glue,
                glue_max_epochs=cfg.glue_max_epochs,
                seed=cfg.seed,
            )
            _log_progress(
                f"[Setup 2] Done in {time.perf_counter() - t_s2:.1f}s.",
                enabled=v_log,
            )
            if ckpt_dir is not None:
                setup2_summary.to_csv(ckpt_dir / "setup2_all_independent.csv")
                _save_embeddings_npz_atomic(ckpt_dir / "setup2_embeddings.npz", setup2_results)
                _log_progress(
                    f"Checkpointed Setup 2 table & embeddings to {ckpt_dir}", enabled=v_log
                )

            if cfg.include_raw_atac and cfg.denoise_atac:
                setup2_raw_summary, _ = run_disjoint_vertical_benchmark(
                    split_all,
                    shared_pred_res.pred_atac,
                    atac_ccre_raw_all,
                    cell_type_key=active_cell_type_key,
                    sample_key=active_sample_key,
                    feature_scaling=cfg.feature_scaling,
                    n_components=cfg.n_components,
                    harmony_theta=cfg.harmony_theta,
                    denoise_gene_activity=False,
                    include_snapatac2=cfg.include_snapatac2,
                    include_ot=cfg.include_ot,
                    include_glue=False,
                    seed=cfg.seed,
                )
                if ckpt_dir is not None:
                    setup2_raw_summary.to_csv(ckpt_dir / "setup2_raw_all_independent.csv")

    # =========================================================================
    # OPTIONAL TRACK: Unbiased Paired Multiome WNN Cluster-Label Evaluation
    # =========================================================================
    wnn_cluster_key: str | None = None
    wnn_cluster_backend: str | None = None
    wnn_labels_all: np.ndarray | None = None
    n_wnn_clusters = 0
    setup1_wnn_per_sample: pd.DataFrame | None = None
    setup1_wnn_summary: pd.DataFrame | None = None
    setup2_wnn_summary: pd.DataFrame | None = None
    gold_standard_wnn: PairedWNNGoldStandard | None = None

    rna_obs_eval = as_dataframe(split_all.rna_half.obs).copy()
    atac_obs_eval = as_dataframe(split_all.atac_half.obs).copy()

    if cfg.evaluate_wnn_clusters:
        t_wnn = time.perf_counter()
        _log_progress(
            f"[Paired WNN] Computing unbiased paired multiome WNN clusters & gold-standard "
            f"reference ({n_cells_total:,} cells)...",
            enabled=v_log,
        )
        with _redirect_noisy_block_to_log("Paired Multiome WNN clustering"):
            wnn_labels_all, wnn_cluster_backend = cluster_paired_multiome_wnn(
                rna_full,
                atac_full,
                sample_key=active_sample_key,
                modality="wnn",
                resolution=cfg.wnn_cluster_resolution,
                n_components=cfg.n_components,
                seed=cfg.seed,
            )
        n_wnn_clusters = int(len(np.unique(wnn_labels_all)))
        if n_wnn_clusters >= 2:
            wnn_cluster_key = "_wnn_cluster"
            wnn_series = pd.Series(wnn_labels_all, index=rna_full.obs_names)
            rna_obs_eval[wnn_cluster_key] = wnn_series.loc[rna_obs_eval.index].to_numpy()
            atac_obs_eval[wnn_cluster_key] = wnn_series.loc[atac_obs_eval.index].to_numpy()

            if run_setup1 and (setup1_results or resumed_s1_wnn):
                s1_wnn_rows: list[pd.DataFrame] = []
                for s_idx, s_name in enumerate(sample_names):
                    if s_name in resumed_s1_wnn and s_name not in setup1_results:
                        s1_wnn_rows.append(resumed_s1_wnn[s_name])
                        continue
                    res_s_wnn = setup1_results.get(s_name)
                    if not res_s_wnn:
                        continue
                    if active_sample_key is not None:
                        s_mask_full = (
                            as_dataframe(rna_full.obs)[active_sample_key].astype(str).to_numpy()
                            == s_name
                        )
                        wnn_s_labels, _ = cluster_paired_multiome_wnn(
                            rna_full[s_mask_full],
                            atac_full[s_mask_full],
                            sample_key=None,
                            modality="wnn",
                            resolution=cfg.wnn_cluster_resolution,
                            n_components=cfg.n_components,
                            seed=cfg.seed + s_idx,
                        )
                        if len(np.unique(wnn_s_labels)) < 2:
                            continue
                        wnn_s_series = pd.Series(
                            wnn_s_labels, index=rna_full.obs_names[s_mask_full]
                        )
                        s_rna_obs = rna_obs_eval.loc[
                            rna_obs_eval[active_sample_key].astype(str) == s_name
                        ].copy()
                        s_atac_obs = atac_obs_eval.loc[
                            atac_obs_eval[active_sample_key].astype(str) == s_name
                        ].copy()
                        s_rna_obs[wnn_cluster_key] = wnn_s_series.loc[s_rna_obs.index].to_numpy()
                        s_atac_obs[wnn_cluster_key] = wnn_s_series.loc[s_atac_obs.index].to_numpy()
                    else:
                        s_rna_obs = rna_obs_eval
                        s_atac_obs = atac_obs_eval

                    df_wnn_s = _rescore_results_with_labels(
                        res_s_wnn,
                        rna_obs=s_rna_obs,
                        atac_obs=s_atac_obs,
                        label_key=wnn_cluster_key,
                        sample_key=None,
                        seed=cfg.seed + s_idx,
                    )
                    df_wnn_out = df_wnn_s.reset_index()
                    df_wnn_out.insert(0, "sample", s_name)
                    if s_name in resumed_s1_wnn and s_name in resumed_s1_needs_glue:
                        # Merge newly scored S4_GLUE WNN row(s) with previously checkpointed methods.
                        prev_wnn = resumed_s1_wnn[s_name].copy()
                        new_methods = set(df_wnn_out["method"].astype(str).tolist())
                        prev_wnn = prev_wnn[~prev_wnn["method"].astype(str).isin(new_methods)]
                        df_wnn_out = pd.concat(
                            [prev_wnn, df_wnn_out], ignore_index=True, sort=False
                        )
                    s1_wnn_rows.append(df_wnn_out)

                if s1_wnn_rows:
                    setup1_wnn_per_sample = add_scib_minmax_scores(
                        pd.concat(s1_wnn_rows, ignore_index=True, sort=False), group_col="sample"
                    )
                    setup1_wnn_summary = _aggregate_setup1_tables(setup1_wnn_per_sample)

            if run_setup2 and setup2_results:
                setup2_wnn_summary = _rescore_results_with_labels(
                    setup2_results,
                    rna_obs=rna_obs_eval,
                    atac_obs=atac_obs_eval,
                    label_key=wnn_cluster_key,
                    sample_key=active_sample_key,
                    seed=cfg.seed,
                )

        # Compute Paired Multiome WNN Gold-Standard reference embedding, UMAP & ceiling metrics.
        try:
            with _redirect_noisy_block_to_log("Paired Multiome WNN Gold-Standard UMAP & ceiling"):
                gold_standard_wnn = compute_paired_wnn_gold_standard(
                    rna_full,
                    atac_full,
                    split_all.rna_half.obs_names.astype(str).tolist(),
                    split_all.atac_half.obs_names.astype(str).tolist(),
                    sample_key=active_sample_key,
                    cell_type_key=active_cell_type_key,
                    wnn_cluster_key=wnn_cluster_key,
                    rna_obs_eval=rna_obs_eval,
                    atac_obs_eval=atac_obs_eval,
                    n_components=cfg.n_components,
                    compute_umap=cfg.include_umap_in_report,
                    seed=cfg.seed,
                )
        except Exception as exc:
            warnings.warn(
                f"Paired WNN gold-standard reference failed ({type(exc).__name__}: {exc}); "
                "continuing without WNN gold-standard UMAP column.",
                UserWarning,
                stacklevel=2,
            )
        _log_progress(
            f"[Paired WNN] Done in {time.perf_counter() - t_wnn:.1f}s "
            f"({n_wnn_clusters} clusters, backend={wnn_cluster_backend}).",
            enabled=v_log,
        )

    dataset_summary = _build_dataset_summary_table(
        rna_full,
        atac_full,
        sample_key=active_sample_key,
        cell_type_key=active_cell_type_key,
        wnn_cluster_key=wnn_cluster_key,
        wnn_labels_all=wnn_labels_all,
        n_target_features=len(shared_peaks_df) if shared_peaks_df is not None else 0,
    )

    # =========================================================================
    # OPTIONAL TRACK: Pipeline Design Ablations (Soft Weights, Denoising, K-Sweep)
    # =========================================================================
    ablation_weight_df: pd.DataFrame | None = None
    ablation_den_df: pd.DataFrame | None = None
    ablation_k_df: pd.DataFrame | None = None
    if (
        cfg.run_ablations
        and shared_pred_res is not None
        and shared_pred_res.pred_atac is not None
        and shared_peaks_df is not None
    ):
        ablation_weight_df, ablation_den_df, ablation_k_df = _run_pipeline_ablations(
            split_all,
            shared_peaks_df,
            config=cfg,
            predictor=predictor,
            sample_key=active_sample_key,
            cell_type_key=active_cell_type_key or wnn_cluster_key,
            pred_atac_half_a=shared_pred_res.pred_atac,
            k_sweep_preds=k_sweep_preds,
        )

    # =========================================================================
    # OPTIONAL TRACK: Unbiased open-vs-closed ENCODE cCRE peak recovery
    # =========================================================================
    open_recovery: OpenCCRERecoveryResult | None = None
    if cfg.run_open_ccre_recovery and open_pred_res is not None:
        assert open_pred_res.pred_atac is not None
        open_ct_key = active_cell_type_key or wnn_cluster_key
        open_pred_obj = open_pred_res.pred_atac
        atac_open_obj = atac_full
        if (
            open_ct_key == wnn_cluster_key
            and wnn_cluster_key is not None
            and wnn_labels_all is not None
        ):
            wnn_full_s = pd.Series(wnn_labels_all, index=rna_full.obs_names)
            open_pred_obj = open_pred_obj.copy()
            atac_open_obj = atac_open_obj.copy()
            open_pred_obj.obs[wnn_cluster_key] = wnn_full_s.loc[open_pred_obj.obs_names].to_numpy()
            atac_open_obj.obs[wnn_cluster_key] = wnn_full_s.loc[atac_open_obj.obs_names].to_numpy()
        open_recovery = evaluate_open_ccre_recovery(
            open_pred_obj,
            atac_open_obj,
            min_overlap_bp=cfg.min_overlap_bp,
            cell_type_key=open_ct_key or "__no_cell_type__",
        )

    result = MultiomeBenchmarkResult(
        config=cfg,
        samples=sample_names,
        budget_table=budget_table,
        setup1_per_sample=setup1_per_sample,
        setup1_summary=setup1_summary,
        setup1_results=setup1_results,
        setup1_raw_per_sample=setup1_raw_per_sample,
        setup1_raw_summary=setup1_raw_summary,
        setup1_wnn_per_sample=setup1_wnn_per_sample,
        setup1_wnn_summary=setup1_wnn_summary,
        setup2_summary=setup2_summary,
        setup2_results=setup2_results,
        setup2_raw_summary=setup2_raw_summary,
        setup2_wnn_summary=setup2_wnn_summary,
        open_ccre_recovery=open_recovery,
        dataset_summary=dataset_summary,
        gold_standard_wnn=gold_standard_wnn,
        ablation_weight_methods=ablation_weight_df,
        ablation_denoising=ablation_den_df,
        ablation_k_sweep=ablation_k_df,
        rna_obs_eval=rna_obs_eval,
        atac_obs_eval=atac_obs_eval,
        metadata={
            "dry_run": False,
            "n_cells_total": int(rna_full.n_obs),
            "n_rna_half": int(split_all.rna_half.n_obs),
            "n_atac_half": int(split_all.atac_half.n_obs),
            "n_samples": int(len(sample_names)),
            "multi_sample": active_sample_key is not None,
            "active_cell_type_key": active_cell_type_key,
            "cell_type_source": cell_type_source,
            "wnn_cluster_key": wnn_cluster_key,
            "wnn_cluster_backend": wnn_cluster_backend,
            "n_wnn_clusters": n_wnn_clusters,
            "n_target_features": int(len(shared_peaks_df)) if shared_peaks_df is not None else 0,
            "total_api_calls_made": int(budget_table["api_calls_made"].sum())
            if "api_calls_made" in budget_table.columns
            else 0,
            "total_cache_hits": int(budget_table["cache_hits"].sum())
            if "cache_hits" in budget_table.columns
            else 0,
            "window_prep_cache_hits": window_prep_cache_hits,
            "metacell_prep_cache_hits": metacell_prep_cache_hits,
            "resumed": bool(cfg.resume),
            "resumed_setup1_samples": int(len(resumed_s1_main)),
            "resumed_setup1_additive_glue_samples": int(len(resumed_s1_needs_glue)),
            "resumed_setup2": bool(resumed_s2),
            "log_file": str(active_log_path) if active_log_path is not None else None,
            "elapsed_total_s": round(time.perf_counter() - t_total, 2),
        },
    )

    if cfg.output_dir is not None:
        _log_progress(
            f"Saving complete benchmark tables, embeddings, HTML report & slide figures to "
            f"{cfg.output_dir}...",
            enabled=v_log,
        )
        result.save(cfg.output_dir)
        _log_progress(
            f"All done in {time.perf_counter() - t_total:.1f}s.",
            enabled=v_log,
        )

    return result
