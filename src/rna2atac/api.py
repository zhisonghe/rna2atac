"""Notebook-first interactive Python API for RNA -> ATAC prediction (AlphaGenome 2 & Sequoia)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from alphagenome.models.v2 import dna_client

from rna2atac.ag2_client import (
    AlphaGenome2Predictor,
    BaseATACPredictor,
    MetacellPredictionResult,
    PeakAggMethod,
    ProtocolChoice,
)
from rna2atac.evaluate import (
    OpenCCRERecoveryResult,
    OpenScoreAgg,
    evaluate_open_ccre_recovery,
    evaluate_predictions,
)
from rna2atac.integrate import IntegrationResult, run_cross_modal_integration_benchmark
from rna2atac.intervals import (
    PackedWindow,
    estimate_api_budget,
    pack_peaks_into_intervals,
    parse_peaks,
)
from rna2atac.metacells import (
    MetacellResult,
    SamplingMethod,
    WeightMethod,
    build_metacells,
    compute_soft_weights,
)
from rna2atac.prep import PreparedRNA, prepare_rna_anndata
from rna2atac.propagate import PropagationScale, propagate_to_single_cells
from rna2atac.sequoia_client import SequoiaATACPredictor


class RNA2ATAC:
    """Interactive notebook-friendly workflow for scRNA-seq -> scATAC-seq prediction.

    Supports both **AlphaGenome 2** (`AlphaGenome2Predictor` / `MockAlphaGenome2Predictor`) and
    pretrained **Sequoia** Part 1 accessibility models (`SequoiaATACPredictor` /
    `MockSequoiaATACPredictor`) through a unified workflow.
    """

    def __init__(
        self,
        rna_adata: ad.AnnData,
        peaks: pd.DataFrame | Sequence[str] | Path | str,
        *,
        counts_layer: str | None = None,
        gene_id_col: str | None = None,
        protocol: ProtocolChoice | str | None = None,
        peak_agg: PeakAggMethod = "mean",
        cache_dir: str | Path | None = None,
        predictor: BaseATACPredictor | None = None,
        min_genes_per_cell: int = 1,
        n_top_genes: int = 2000,
        n_pcs: int = 30,
        n_neighbors: int = 15,
        seed: int = 42,
    ) -> None:
        self.peaks_df: pd.DataFrame = parse_peaks(peaks)
        require_ensembl_ids = predictor.requires_ensembl_ids if predictor is not None else True
        self.prepared: PreparedRNA = prepare_rna_anndata(
            rna_adata,
            counts_layer=counts_layer,
            gene_id_col=gene_id_col,
            require_ensembl_ids=require_ensembl_ids,
            min_genes_per_cell=min_genes_per_cell,
            n_top_genes=n_top_genes,
            n_pcs=n_pcs,
            n_neighbors=n_neighbors,
            random_state=seed,
        )
        default_proto: ProtocolChoice | str = (
            predictor.protocol if predictor is not None else "10x_scatac"
        )
        self.protocol: ProtocolChoice | str = protocol if protocol is not None else default_proto
        self.peak_agg: PeakAggMethod = peak_agg
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._predictor: BaseATACPredictor | None = predictor
        self.seed: int = seed

        if predictor is not None:
            if predictor.requires_windows and predictor.peak_agg != peak_agg:
                warnings.warn(
                    f"Custom predictor has peak_agg={predictor.peak_agg!r}, overriding peak_agg={peak_agg!r}.",
                    UserWarning,
                    stacklevel=2,
                )
            if self.cache_dir is not None and predictor.cache_dir != self.cache_dir:
                warnings.warn(
                    f"Custom predictor has cache_dir={predictor.cache_dir!r}, overriding cache_dir={self.cache_dir!r}.",
                    UserWarning,
                    stacklevel=2,
                )

        self.metacells: MetacellResult | None = None
        self.windows: list[PackedWindow] | None = None
        self.metacell_predictions: MetacellPredictionResult | None = None
        self.pred_atac: ad.AnnData | None = None
        self._propagation_scale: PropagationScale = "linear"

    @property
    def backend_name(self) -> str:
        """Active ATAC prediction backend name (`'alphagenome2'` or `'sequoia'`)."""
        return self._predictor.backend_name if self._predictor is not None else "alphagenome2"

    @property
    def analysis_adata(self) -> ad.AnnData:
        """Log-normalized AnnData holding PCA, kNN graph, and optional AG2 diagnostics."""
        return self.prepared.analysis_adata

    @property
    def raw_counts_adata(self) -> ad.AnnData:
        """Validated raw integer UMI count AnnData for AG2 or Sequoia conditioning."""
        return self.prepared.raw_counts_adata

    def _get_predictor(self) -> BaseATACPredictor:
        if self._predictor is None:
            self._predictor = AlphaGenome2Predictor(
                protocol=self.protocol,
                peak_agg=self.peak_agg,
                cache_dir=self.cache_dir,
            )
        return self._predictor

    def build_metacells(
        self,
        *,
        target_k: int = 20,
        max_cells_per_metacell: int | None = None,
        min_cells_per_metacell: int = 15,
        sampling: SamplingMethod = "core",
        weight_method: WeightMethod = "knn_diffusion",
        top_m: int | None = 4,
        diffusion_steps: int = 3,
        rbf_temperature: float = 1.0,
    ) -> RNA2ATAC:
        """Cluster scRNA-seq into ~`target_k` metacells and compute soft weights W.

        Invalidates any previously cached in-memory predictions (`metacell_predictions`, `pred_atac`).
        """
        enforce_ag2 = self._predictor.requires_ensembl_ids if self._predictor is not None else True
        effective_max_cells = (
            max_cells_per_metacell
            if max_cells_per_metacell is not None
            else (
                self._predictor.max_conditioning_cells
                if self._predictor is not None
                else dna_client.MAX_CONDITIONING_CELLS
            )
        )
        self.metacells = build_metacells(
            self.prepared.analysis_adata,
            self.prepared.raw_counts_adata,
            target_k=target_k,
            max_cells_per_metacell=effective_max_cells,
            min_cells_per_metacell=min_cells_per_metacell,
            sampling=sampling,
            weight_method=weight_method,
            top_m=top_m,
            diffusion_steps=diffusion_steps,
            rbf_temperature=rbf_temperature,
            enforce_ag2_limit=enforce_ag2,
            seed=self.seed,
        )
        self.prepared.analysis_adata.obs["metacell_id"] = pd.Categorical(
            self.metacells.labels, categories=self.metacells.metacell_names
        )
        # Invalidate stale predictions tied to previous metacells.
        self.metacell_predictions = None
        self.pred_atac = None
        return self

    def metacell_summary(self) -> pd.DataFrame:
        """Return a DataFrame summarizing cell counts and soft-weight mass per metacell."""
        if self.metacells is None:
            raise RuntimeError("Call `.build_metacells()` first.")
        return self.metacells.metadata.copy()

    def pack_windows(
        self,
        *,
        window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
        edge_margin: int = 32_768,
        allow_unknown_chroms: bool = False,
    ) -> RNA2ATAC:
        """Greedily pack target peaks into the minimal set of AlphaGenome 2 intervals.

        Invalidates any previously cached in-memory predictions (`metacell_predictions`, `pred_atac`).
        For peak-level backends like Sequoia (`requires_windows=False`), packing is optional.
        """
        self.windows = pack_peaks_into_intervals(
            self.peaks_df,
            window_length=window_length,
            edge_margin=edge_margin,
            allow_unknown_chroms=allow_unknown_chroms,
        )
        self.metacell_predictions = None
        self.pred_atac = None
        return self

    def budget_summary(self) -> pd.Series:
        """Inspect the prediction workload (AG2 remote API calls or Sequoia local peak batches)."""
        if self.metacells is None:
            raise RuntimeError("Call `.build_metacells()` first.")
        predictor = self._predictor
        if predictor is not None and not predictor.requires_windows:
            n_peaks = len(self.peaks_df)
            batch_size = getattr(predictor, "peak_batch_size", 256)
            return pd.Series(
                {
                    "backend": predictor.backend_name,
                    "n_metacells": len(self.metacells.metacell_names),
                    "n_peaks": n_peaks,
                    "peak_batch_size": int(batch_size),
                    "n_peak_batches": int(math.ceil(n_peaks / max(1, int(batch_size)))),
                    "total_api_calls": 0,
                },
                name="sequoia_budget",
            )
        active_windows = (
            self.windows if self.windows is not None else pack_peaks_into_intervals(self.peaks_df)
        )
        budget = estimate_api_budget(len(self.metacells.metacell_names), active_windows)
        return pd.Series(budget, name="ag2_budget")

    def encode_cells_diagnostic(
        self,
        *,
        max_cells: int | None = None,
        progress_bar: bool = True,
        max_workers: int = 4,
    ) -> np.ndarray:
        """Run AG2's fast scRNA autoencoder (`encode_cells`) to verify state separation.

        When `max_cells` is None (or `>= n_obs`), stores embeddings in
        `self.analysis_adata.obsm["X_ag2_rna"]`. When subsampling with `max_cells < n_obs`,
        stores sampled indices in `self.analysis_adata.uns["ag2_rna_sampled_indices"]`.
        """
        predictor = self._get_predictor()
        if not isinstance(predictor, AlphaGenome2Predictor):
            raise TypeError("`encode_cells_diagnostic` requires a live AlphaGenome2Predictor.")
        adata = self.raw_counts_adata
        if max_cells is not None and adata.n_obs > max_cells:
            rng = np.random.default_rng(self.seed)
            idx = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
            emb = predictor.encode_cells_diagnostic(
                adata[idx].copy(), progress_bar=progress_bar, max_workers=max_workers
            )
            self.analysis_adata.uns["ag2_rna_sampled_indices"] = idx
            return emb
        emb = predictor.encode_cells_diagnostic(
            adata, progress_bar=progress_bar, max_workers=max_workers
        )
        self.analysis_adata.obsm["X_ag2_rna"] = emb
        return emb

    def predict(
        self,
        *,
        protocol: ProtocolChoice | str | None = None,
        propagation_scale: PropagationScale = "linear",
        direct_single_cell: bool = False,
        smooth_tf_knn: bool = False,
        smooth_tf_steps: int = 1,
        show_progress: bool = True,
        max_workers: int = 1,
    ) -> ad.AnnData:
        """Run ATAC prediction (via AG2 or Sequoia) and return single-cell predicted ATAC `AnnData`.

        When `direct_single_cell=False` (default), predicts at the metacell level and propagates to
        single cells using soft-membership weights `W`. When `direct_single_cell=True` (supported by
        `SequoiaATACPredictor`), scores every single cell directly without metacell compression.
        """
        predictor = self._get_predictor()
        if protocol is not None:
            self.protocol = protocol
        self._propagation_scale = propagation_scale

        if direct_single_cell:
            if not isinstance(predictor, SequoiaATACPredictor):
                raise TypeError(
                    f"Predictor {predictor.predictor_id!r} does not support `direct_single_cell=True`. "
                    "Use a SequoiaATACPredictor (or MockSequoiaATACPredictor) for direct single-cell inference."
                )
            self.metacell_predictions = None
            self.pred_atac = predictor.predict_cells(
                self.raw_counts_adata,
                self.peaks_df,
                analysis_adata=self.analysis_adata,
                smooth_tf_knn=smooth_tf_knn,
                smooth_tf_steps=smooth_tf_steps,
                show_progress=show_progress,
            )
            return self.pred_atac

        if self.metacells is None:
            self.build_metacells()
        if predictor.requires_windows and self.windows is None:
            self.pack_windows()
        assert self.metacells is not None

        self.metacell_predictions = predictor.predict_metacell_peaks_all_channels(
            conditioning_adatas=self.metacells.conditioning_adatas,
            metacell_names=self.metacells.metacell_names,
            windows=self.windows or [],
            peaks_df=self.peaks_df,
            show_progress=show_progress,
            max_workers=max_workers,
        )
        return self.select_protocol(
            self.protocol, propagation_scale=propagation_scale, inplace=True
        )

    def track_metadata(self) -> pd.DataFrame:
        """Return the AG2 SC_ATAC track metadata DataFrame (all 5 protocol channels)."""
        if self.metacell_predictions is None:
            raise RuntimeError("Call `.predict()` first.")
        return self.metacell_predictions.track_metadata.copy()

    def select_protocol(
        self,
        protocol: ProtocolChoice | str,
        *,
        propagation_scale: PropagationScale | None = None,
        inplace: bool = True,
    ) -> ad.AnnData:
        """Switch the SC_ATAC protocol channel instantaneously using cached predictions (0 API calls).

        If `inplace=True` (default), updates `self.protocol` and `self.pred_atac`.
        """
        if self.metacell_predictions is None or self.metacells is None:
            raise RuntimeError("Call `.predict()` first.")
        scale = propagation_scale or self._propagation_scale
        mc_atac = self.metacell_predictions.select_protocol(protocol)
        out = propagate_to_single_cells(
            metacell_atac=mc_atac,
            weights=self.metacells.weights,
            peaks_df=self.peaks_df,
            cell_obs=self.raw_counts_adata.obs,
            metacell_names=self.metacells.metacell_names,
            metacell_labels=self.metacells.labels,
            scale=scale,
            protocol=str(protocol),
            weight_method=self.metacells.weight_method,
        )
        if inplace:
            self.protocol = protocol
            self._propagation_scale = scale
            self.pred_atac = out
        return out

    def repropagate(
        self,
        *,
        weight_method: WeightMethod = "knn_diffusion",
        top_m: int | None = 4,
        diffusion_steps: int = 3,
        rbf_temperature: float = 1.0,
        propagation_scale: PropagationScale | None = None,
        protocol: ProtocolChoice | str | None = None,
        inplace: bool = False,
    ) -> ad.AnnData:
        """Re-propagate cached metacell ATAC to single cells with a new soft-weight method (0 API calls).

        By default `inplace=False` (returns a new AnnData without mutating `self.pred_atac`).
        """
        if self.metacell_predictions is None or self.metacells is None:
            raise RuntimeError("Call `.predict()` first.")
        active_proto = protocol or self.protocol
        scale = propagation_scale or self._propagation_scale
        mc_atac = self.metacell_predictions.select_protocol(active_proto)

        new_weights = compute_soft_weights(
            self.prepared.analysis_adata,
            labels=self.metacells.labels,
            metacell_names=self.metacells.metacell_names,
            centroids_pca=self.metacells.centroids_pca,
            method=weight_method,
            top_m=top_m,
            diffusion_steps=diffusion_steps,
            rbf_temperature=rbf_temperature,
            random_state=self.seed,
        )
        out = propagate_to_single_cells(
            metacell_atac=mc_atac,
            weights=new_weights,
            peaks_df=self.peaks_df,
            cell_obs=self.raw_counts_adata.obs,
            metacell_names=self.metacells.metacell_names,
            metacell_labels=self.metacells.labels,
            scale=scale,
            protocol=str(active_proto),
            weight_method=weight_method,
        )
        if inplace:
            self.pred_atac = out
        return out

    def evaluate(
        self,
        true_atac: ad.AnnData,
        *,
        pred_atac: ad.AnnData | None = None,
        library_norm_true: bool = True,
    ) -> pd.Series:
        """Evaluate predicted scATAC against paired ground-truth scATAC."""
        target = pred_atac if pred_atac is not None else self.pred_atac
        if target is None:
            raise RuntimeError("Call `.predict()` first or pass `pred_atac`.")
        return pd.Series(
            evaluate_predictions(target, true_atac, library_norm_true=library_norm_true),
            name="metrics",
        )

    def evaluate_open_ccre_recovery(
        self,
        measured_atac: ad.AnnData,
        *,
        pred_atac: ad.AnnData | None = None,
        min_overlap_bp: int = 50,
        score_agg: OpenScoreAgg = "max_group",
        group_key: str = "metacell_id",
        cell_type_key: str = "cell_type",
        cell_type_ccre_classes: Sequence[str] | None = ("dELS",),
        min_ct_open_frac: float = 0.05,
        min_ct_fold_change: float = 2.0,
        min_ct_peaks: int = 10,
    ) -> OpenCCRERecoveryResult:
        """Evaluate open-vs-closed ENCODE cCRE peak recovery against measured called ATAC peaks."""
        target = pred_atac if pred_atac is not None else self.pred_atac
        if target is None:
            raise RuntimeError("Call `.predict()` first or pass `pred_atac`.")
        return evaluate_open_ccre_recovery(
            target,
            measured_atac,
            min_overlap_bp=min_overlap_bp,
            score_agg=score_agg,
            group_key=group_key,
            cell_type_key=cell_type_key,
            cell_type_ccre_classes=cell_type_ccre_classes,
            min_ct_open_frac=min_ct_open_frac,
            min_ct_fold_change=min_ct_fold_change,
            min_ct_peaks=min_ct_peaks,
        )

    def compare_weight_methods(
        self,
        true_atac: ad.AnnData,
        *,
        methods: Sequence[WeightMethod] = ("hard", "knn_diffusion", "gmm", "topk_rbf"),
        top_m: int | None = 4,
        diffusion_steps: int = 3,
        rbf_temperature: float = 1.0,
        propagation_scale: PropagationScale | None = None,
        protocol: ProtocolChoice | str | None = None,
        library_norm_true: bool = True,
    ) -> pd.DataFrame:
        """Benchmark multiple soft-clustering propagation schemes with zero extra API calls."""
        rows = []
        for method in methods:
            alt = self.repropagate(
                weight_method=method,
                top_m=top_m,
                diffusion_steps=diffusion_steps,
                rbf_temperature=rbf_temperature,
                propagation_scale=propagation_scale,
                protocol=protocol,
            )
            metrics = evaluate_predictions(alt, true_atac, library_norm_true=library_norm_true)
            rows.append({"weight_method": method, **metrics})
        return pd.DataFrame(rows).set_index("weight_method")

    def benchmark_integration(
        self,
        measured_atac_ccre: ad.AnnData,
        *,
        measured_atac_full: ad.AnnData | None = None,
        pred_atac: ad.AnnData | None = None,
        cell_type_key: str = "cell_type",
        n_components: int = 25,
        k_mnn: int = 20,
        k_anchor: int = 30,
        hybrid_ag2_weight: float = 0.5,
        denoise_gene_activity: bool = False,
    ) -> tuple[pd.DataFrame, dict[str, IntegrationResult]]:
        """Run the unpaired cross-modal integration benchmark (AG2 vs GeneActivity vs Hybrid)."""
        target = pred_atac if pred_atac is not None else self.pred_atac
        if target is None:
            raise RuntimeError("Call `.predict()` first or pass `pred_atac`.")
        return run_cross_modal_integration_benchmark(
            rna=self.raw_counts_adata,
            measured_atac_ccre=measured_atac_ccre,
            pred_atac_ccre=target,
            measured_atac_full=measured_atac_full,
            cell_type_key=cell_type_key,
            n_components=n_components,
            k_mnn=k_mnn,
            k_anchor=k_anchor,
            hybrid_ag2_weight=hybrid_ag2_weight,
            denoise_gene_activity=denoise_gene_activity,
            seed=self.seed,
        )

    def save(self, path: str | Path) -> Path:
        """Save the current single-cell predicted ATAC AnnData to `.h5ad`."""
        if self.pred_atac is None:
            raise RuntimeError("Call `.predict()` first.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.pred_atac.write_h5ad(out)
        return out

    def __repr__(self) -> str:
        n_cells, n_genes = self.raw_counts_adata.shape
        n_peaks = len(self.peaks_df)
        k_str = str(len(self.metacells.metacell_names)) if self.metacells else "not built"
        w_str = (
            str(len(self.windows))
            if self.windows
            else (
                "n/a"
                if self._predictor is not None and not self._predictor.requires_windows
                else "not packed"
            )
        )
        pred_str = "ready" if self.pred_atac is not None else "not run"
        return (
            f"RNA2ATAC(backend={self.backend_name!r}, cells={n_cells}, genes={n_genes}, "
            f"peaks={n_peaks}, metacells={k_str}, windows={w_str}, "
            f"protocol={self.protocol!r}, status={pred_str})"
        )
