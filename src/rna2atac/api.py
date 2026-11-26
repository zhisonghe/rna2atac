"""Notebook-first interactive Python API for RNA -> ATAC prediction via AlphaGenome 2."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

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
from rna2atac.evaluate import evaluate_predictions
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


class RNA2ATAC:
    """Interactive notebook-friendly workflow for scRNA-seq -> scATAC-seq prediction via AG2.

    Typical interactive usage in a Jupyter notebook::

        import rna2atac

        model = rna2atac.RNA2ATAC(
            rna_adata,
            peaks=peaks_df,
            counts_layer="counts",
            protocol="10x_scatac",
            cache_dir="cache/pbmc",
        )
        model.build_metacells(target_k=20, weight_method="knn_diffusion", top_m=4)
        model.metacell_summary()

        model.pack_windows()
        model.budget_summary()

        pred_atac = model.predict()
        model.track_metadata()

        # Switch protocol or soft-clustering method instantaneously (0 extra API calls):
        pred_10x_all = model.select_protocol("10x_scatac_all")
        pred_gmm = model.repropagate(weight_method="gmm", top_m=4)
        model.compare_weight_methods(true_atac)
    """

    def __init__(
        self,
        rna_adata: ad.AnnData,
        peaks: pd.DataFrame | Sequence[str] | Path | str,
        *,
        counts_layer: str | None = None,
        gene_id_col: str | None = None,
        protocol: ProtocolChoice | str = "10x_scatac",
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
        self.prepared: PreparedRNA = prepare_rna_anndata(
            rna_adata,
            counts_layer=counts_layer,
            gene_id_col=gene_id_col,
            min_genes_per_cell=min_genes_per_cell,
            n_top_genes=n_top_genes,
            n_pcs=n_pcs,
            n_neighbors=n_neighbors,
            random_state=seed,
        )
        self.protocol: ProtocolChoice | str = protocol
        self.peak_agg: PeakAggMethod = peak_agg
        self.cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._predictor: BaseATACPredictor | None = predictor
        self.seed: int = seed

        self.metacells: MetacellResult | None = None
        self.windows: list[PackedWindow] | None = None
        self.metacell_predictions: MetacellPredictionResult | None = None
        self.pred_atac: ad.AnnData | None = None
        self._propagation_scale: PropagationScale = "linear"

    @property
    def analysis_adata(self) -> ad.AnnData:
        """Log-normalized AnnData holding PCA, kNN graph, and optional AG2 diagnostics."""
        return self.prepared.analysis_adata

    @property
    def raw_counts_adata(self) -> ad.AnnData:
        """Validated raw integer UMI count AnnData with Ensembl IDs for AG2 conditioning."""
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
        max_cells_per_metacell: int = dna_client.MAX_CONDITIONING_CELLS,
        min_cells_per_metacell: int = 15,
        sampling: SamplingMethod = "core",
        weight_method: WeightMethod = "knn_diffusion",
        top_m: int | None = 4,
        diffusion_steps: int = 3,
        rbf_temperature: float = 1.0,
    ) -> RNA2ATAC:
        """Cluster scRNA-seq into ~`target_k` metacells and compute soft weights W."""
        self.metacells = build_metacells(
            self.prepared.analysis_adata,
            self.prepared.raw_counts_adata,
            target_k=target_k,
            max_cells_per_metacell=max_cells_per_metacell,
            min_cells_per_metacell=min_cells_per_metacell,
            sampling=sampling,
            weight_method=weight_method,
            top_m=top_m,
            diffusion_steps=diffusion_steps,
            rbf_temperature=rbf_temperature,
            seed=self.seed,
        )
        self.prepared.analysis_adata.obs["metacell_id"] = pd.Categorical(
            self.metacells.labels, categories=self.metacells.metacell_names
        )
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
    ) -> RNA2ATAC:
        """Greedily pack target peaks into the minimal set of AlphaGenome 2 intervals."""
        self.windows = pack_peaks_into_intervals(
            self.peaks_df,
            window_length=window_length,
            edge_margin=edge_margin,
        )
        return self

    def budget_summary(self) -> pd.Series:
        """Inspect the exact AlphaGenome 2 API call count before making live requests."""
        if self.metacells is None:
            raise RuntimeError("Call `.build_metacells()` first.")
        if self.windows is None:
            self.pack_windows()
        assert self.windows is not None
        budget = estimate_api_budget(len(self.metacells.metacell_names), self.windows)
        return pd.Series(budget, name="ag2_budget")

    def encode_cells_diagnostic(
        self,
        *,
        max_cells: int | None = None,
        progress_bar: bool = True,
        max_workers: int = 4,
    ) -> np.ndarray:
        """Run AG2's fast scRNA autoencoder (`encode_cells`) to verify state separation."""
        predictor = self._get_predictor()
        if not isinstance(predictor, AlphaGenome2Predictor):
            raise TypeError("`encode_cells_diagnostic` requires a live AlphaGenome2Predictor.")
        adata = self.raw_counts_adata
        if max_cells is not None and adata.n_obs > max_cells:
            rng = np.random.default_rng(self.seed)
            idx = np.sort(rng.choice(adata.n_obs, size=max_cells, replace=False))
            return predictor.encode_cells_diagnostic(
                adata[idx].copy(), progress_bar=progress_bar, max_workers=max_workers
            )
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
        show_progress: bool = True,
        max_workers: int = 1,
    ) -> ad.AnnData:
        """Run AG2 SC_ATAC prediction (cached across all 5 channels) and propagate to single cells."""
        if self.metacells is None:
            self.build_metacells()
        if self.windows is None:
            self.pack_windows()
        assert self.metacells is not None and self.windows is not None

        if protocol is not None:
            self.protocol = protocol
        self._propagation_scale = propagation_scale

        predictor = self._get_predictor()
        self.metacell_predictions = predictor.predict_metacell_peaks_all_channels(
            conditioning_adatas=self.metacells.conditioning_adatas,
            metacell_names=self.metacells.metacell_names,
            windows=self.windows,
            peaks_df=self.peaks_df,
            show_progress=show_progress,
            max_workers=max_workers,
        )
        return self.select_protocol(self.protocol, propagation_scale=propagation_scale)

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
    ) -> ad.AnnData:
        """Switch the SC_ATAC protocol channel instantaneously using cached predictions (0 API calls)."""
        if self.metacell_predictions is None or self.metacells is None:
            raise RuntimeError("Call `.predict()` first.")
        scale = propagation_scale or self._propagation_scale
        self.protocol = protocol
        self._propagation_scale = scale

        mc_atac = self.metacell_predictions.select_protocol(protocol)
        self.pred_atac = propagate_to_single_cells(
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
        return self.pred_atac

    def repropagate(
        self,
        *,
        weight_method: WeightMethod = "knn_diffusion",
        top_m: int | None = 4,
        diffusion_steps: int = 3,
        rbf_temperature: float = 1.0,
        propagation_scale: PropagationScale | None = None,
        protocol: ProtocolChoice | str | None = None,
    ) -> ad.AnnData:
        """Re-propagate cached metacell ATAC to single cells with a new soft-weight method (0 API calls)."""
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
        return propagate_to_single_cells(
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

    def evaluate(
        self,
        true_atac: ad.AnnData,
        *,
        pred_atac: ad.AnnData | None = None,
    ) -> pd.Series:
        """Evaluate predicted scATAC against paired ground-truth scATAC."""
        target = pred_atac if pred_atac is not None else self.pred_atac
        if target is None:
            raise RuntimeError("Call `.predict()` first or pass `pred_atac`.")
        return pd.Series(evaluate_predictions(target, true_atac), name="metrics")

    def compare_weight_methods(
        self,
        true_atac: ad.AnnData,
        *,
        methods: Sequence[WeightMethod] = ("hard", "knn_diffusion", "gmm", "topk_rbf"),
        top_m: int | None = 4,
        diffusion_steps: int = 3,
        protocol: ProtocolChoice | str | None = None,
    ) -> pd.DataFrame:
        """Benchmark multiple soft-clustering propagation schemes with zero extra API calls."""
        rows = []
        for method in methods:
            alt = self.repropagate(
                weight_method=method,
                top_m=top_m,
                diffusion_steps=diffusion_steps,
                protocol=protocol,
            )
            metrics = evaluate_predictions(alt, true_atac)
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
        w_str = str(len(self.windows)) if self.windows else "not packed"
        pred_str = "ready" if self.pred_atac is not None else "not run"
        return (
            f"RNA2ATAC(cells={n_cells}, ensembl_genes={n_genes}, peaks={n_peaks}, "
            f"metacells={k_str}, windows={w_str}, protocol={self.protocol!r}, status={pred_str})"
        )
