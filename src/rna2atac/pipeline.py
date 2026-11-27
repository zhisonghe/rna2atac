"""End-to-end functional pipeline helpers wrapping `RNA2ATAC`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import pandas as pd
from alphagenome.models.v2 import dna_client

from rna2atac.ag2_client import (
    AlphaGenome2Predictor,
    BaseATACPredictor,
    MetacellPredictionResult,
    PeakAggMethod,
    ProtocolChoice,
)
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


@dataclass
class PipelineResult:
    """Outputs of a complete RNA-to-ATAC prediction run."""

    prepared_rna: PreparedRNA
    metacells: MetacellResult
    peaks_df: pd.DataFrame
    windows: list[PackedWindow]
    budget: dict[str, int | float]
    pred_atac: ad.AnnData | None
    metacell_predictions: MetacellPredictionResult | None = None


def run_rna2atac_pipeline(
    rna_adata: ad.AnnData,
    peaks: pd.DataFrame | Sequence[str] | Path | str,
    *,
    predictor: BaseATACPredictor | None = None,
    protocol: ProtocolChoice | str | None = None,
    peak_agg: PeakAggMethod = "mean",
    counts_layer: str | None = None,
    gene_id_col: str | None = None,
    target_k: int = 20,
    max_cells_per_metacell: int | None = None,
    min_cells_per_metacell: int = 15,
    sampling: SamplingMethod = "core",
    weight_method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    rbf_temperature: float = 1.0,
    propagation_scale: PropagationScale = "linear",
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
    allow_unknown_chroms: bool = False,
    cache_dir: str | Path | None = None,
    max_workers: int = 1,
    show_progress: bool = True,
    dry_run: bool = False,
    seed: int = 42,
) -> PipelineResult:
    """Run the full human scRNA-seq -> ATAC prediction (AG2 or Sequoia) -> single-cell pipeline."""
    peaks_df = parse_peaks(peaks)
    active_protocol: ProtocolChoice | str = (
        protocol
        if protocol is not None
        else (predictor.protocol if predictor is not None else "10x_scatac")
    )
    require_ensembl = predictor.requires_ensembl_ids if predictor is not None else True
    requires_windows = predictor.requires_windows if predictor is not None else True
    effective_max_cells = (
        max_cells_per_metacell
        if max_cells_per_metacell is not None
        else (
            predictor.max_conditioning_cells
            if predictor is not None
            else dna_client.MAX_CONDITIONING_CELLS
        )
    )

    prepared = prepare_rna_anndata(
        rna_adata,
        counts_layer=counts_layer,
        gene_id_col=gene_id_col,
        require_ensembl_ids=require_ensembl,
        random_state=seed,
    )
    metacells = build_metacells(
        prepared.analysis_adata,
        prepared.raw_counts_adata,
        target_k=target_k,
        max_cells_per_metacell=effective_max_cells,
        min_cells_per_metacell=min_cells_per_metacell,
        sampling=sampling,
        weight_method=weight_method,
        top_m=top_m,
        diffusion_steps=diffusion_steps,
        rbf_temperature=rbf_temperature,
        enforce_ag2_limit=require_ensembl,
        seed=seed,
    )
    if requires_windows:
        windows = pack_peaks_into_intervals(
            peaks_df,
            window_length=window_length,
            edge_margin=edge_margin,
            allow_unknown_chroms=allow_unknown_chroms,
        )
        budget = estimate_api_budget(len(metacells.metacell_names), windows)
    else:
        windows = []
        budget = {
            "n_metacells": len(metacells.metacell_names),
            "n_windows": 0,
            "n_peaks": len(peaks_df),
            "total_api_calls": 0,
        }

    if dry_run:
        return PipelineResult(
            prepared_rna=prepared,
            metacells=metacells,
            peaks_df=peaks_df,
            windows=windows,
            budget=budget,
            pred_atac=None,
            metacell_predictions=None,
        )

    active_predictor = predictor or AlphaGenome2Predictor(
        protocol=active_protocol,
        peak_agg=peak_agg,
        cache_dir=cache_dir,
    )
    mc_preds = active_predictor.predict_metacell_peaks_all_channels(
        conditioning_adatas=metacells.conditioning_adatas,
        metacell_names=metacells.metacell_names,
        windows=windows,
        peaks_df=peaks_df,
        show_progress=show_progress,
        max_workers=max_workers,
    )
    metacell_atac = mc_preds.select_protocol(active_protocol)
    pred_atac = propagate_to_single_cells(
        metacell_atac=metacell_atac,
        weights=metacells.weights,
        peaks_df=peaks_df,
        cell_obs=prepared.raw_counts_adata.obs,
        metacell_names=metacells.metacell_names,
        metacell_labels=metacells.labels,
        scale=propagation_scale,
        protocol=str(active_protocol),
        weight_method=weight_method,
    )
    return PipelineResult(
        prepared_rna=prepared,
        metacells=metacells,
        peaks_df=peaks_df,
        windows=windows,
        budget=budget,
        pred_atac=pred_atac,
        metacell_predictions=mc_preds,
    )


def repropagate_with_method(
    result: PipelineResult,
    *,
    weight_method: WeightMethod,
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    rbf_temperature: float = 1.0,
    propagation_scale: PropagationScale = "linear",
    protocol: ProtocolChoice | str | None = None,
    seed: int = 42,
) -> ad.AnnData:
    """Swap soft-clustering weights (and optionally protocol) using cached metacell ATAC (0 API calls)."""
    if result.pred_atac is None:
        raise ValueError("Cannot repropagate a dry_run PipelineResult.")
    if protocol is not None and result.metacell_predictions is not None:
        mc_atac = result.metacell_predictions.select_protocol(protocol)
        active_proto = str(protocol)
    else:
        mc_atac = result.pred_atac.uns["rna2atac"]["metacell_atac"]
        active_proto = result.pred_atac.uns["rna2atac"]["protocol"]
    new_weights = compute_soft_weights(
        result.prepared_rna.analysis_adata,
        labels=result.metacells.labels,
        metacell_names=result.metacells.metacell_names,
        centroids_pca=result.metacells.centroids_pca,
        method=weight_method,
        top_m=top_m,
        diffusion_steps=diffusion_steps,
        rbf_temperature=rbf_temperature,
        random_state=seed,
    )
    return propagate_to_single_cells(
        metacell_atac=mc_atac,
        weights=new_weights,
        peaks_df=result.peaks_df,
        cell_obs=result.prepared_rna.raw_counts_adata.obs,
        metacell_names=result.metacells.metacell_names,
        metacell_labels=result.metacells.labels,
        scale=propagation_scale,
        protocol=active_proto,
        weight_method=weight_method,
    )
