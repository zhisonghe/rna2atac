"""End-to-end orchestration pipeline for RNA -> Metacell -> AG2 SC_ATAC -> Single-cell ATAC."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import anndata as ad
import pandas as pd
from alphagenome.models.v2 import dna_client

from rna2atac.ag2_client import (
    AlphaGenome2Predictor,
    BaseATACPredictor,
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


def run_rna2atac_pipeline(
    rna_adata: ad.AnnData,
    peaks: pd.DataFrame | Sequence[str] | Path | str,
    *,
    predictor: BaseATACPredictor | None = None,
    protocol: ProtocolChoice | str = "10x_scatac",
    peak_agg: PeakAggMethod = "mean",
    counts_layer: str | None = None,
    gene_id_col: str | None = None,
    target_k: int = 20,
    max_cells_per_metacell: int = dna_client.MAX_CONDITIONING_CELLS,
    min_cells_per_metacell: int = 15,
    sampling: SamplingMethod = "core",
    weight_method: WeightMethod = "knn_diffusion",
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    propagation_scale: PropagationScale = "linear",
    window_length: int = dna_client.SEQUENCE_LENGTH_1MB,
    edge_margin: int = 32_768,
    cache_dir: str | Path | None = None,
    dry_run: bool = False,
    seed: int = 42,
) -> PipelineResult:
    """Run the full human scRNA-seq -> AlphaGenome 2 SC_ATAC -> single-cell ATAC pipeline."""
    peaks_df = parse_peaks(peaks)
    prepared = prepare_rna_anndata(
        rna_adata,
        counts_layer=counts_layer,
        gene_id_col=gene_id_col,
        random_state=seed,
    )
    metacells = build_metacells(
        prepared.analysis_adata,
        prepared.raw_counts_adata,
        target_k=target_k,
        max_cells_per_metacell=max_cells_per_metacell,
        min_cells_per_metacell=min_cells_per_metacell,
        sampling=sampling,
        weight_method=weight_method,
        top_m=top_m,
        diffusion_steps=diffusion_steps,
        seed=seed,
    )
    windows = pack_peaks_into_intervals(
        peaks_df,
        window_length=window_length,
        edge_margin=edge_margin,
    )
    budget = estimate_api_budget(len(metacells.metacell_names), windows)

    if dry_run:
        return PipelineResult(
            prepared_rna=prepared,
            metacells=metacells,
            peaks_df=peaks_df,
            windows=windows,
            budget=budget,
            pred_atac=None,
        )

    active_predictor = predictor or AlphaGenome2Predictor(
        protocol=protocol,
        peak_agg=peak_agg,
        cache_dir=cache_dir,
    )
    metacell_atac = active_predictor.predict_metacell_peaks(
        conditioning_adatas=metacells.conditioning_adatas,
        metacell_names=metacells.metacell_names,
        windows=windows,
        peaks_df=peaks_df,
    )
    pred_atac = propagate_to_single_cells(
        metacell_atac=metacell_atac,
        weights=metacells.weights,
        peaks_df=peaks_df,
        cell_obs=prepared.raw_counts_adata.obs,
        metacell_names=metacells.metacell_names,
        metacell_labels=metacells.labels,
        scale=propagation_scale,
        protocol=str(active_predictor.protocol),
        weight_method=weight_method,
    )
    return PipelineResult(
        prepared_rna=prepared,
        metacells=metacells,
        peaks_df=peaks_df,
        windows=windows,
        budget=budget,
        pred_atac=pred_atac,
    )


def repropagate_with_method(
    result: PipelineResult,
    *,
    weight_method: WeightMethod,
    top_m: int | None = 4,
    diffusion_steps: int = 3,
    rbf_temperature: float = 1.0,
    propagation_scale: PropagationScale = "linear",
    seed: int = 42,
) -> ad.AnnData:
    """Swap the soft-clustering weight scheme using cached metacell ATAC with 0 extra API calls."""
    if result.pred_atac is None:
        raise ValueError("Cannot repropagate a dry_run PipelineResult.")
    mc_atac = result.pred_atac.uns["rna2atac"]["metacell_atac"]
    protocol = result.pred_atac.uns["rna2atac"]["protocol"]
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
        protocol=protocol,
        weight_method=weight_method,
    )
