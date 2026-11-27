"""Tests for the disjoint 50/50 vertical/diagonal RNA-ATAC integration benchmark."""

from __future__ import annotations

import numpy as np

import rna2atac
from rna2atac.ag2_client import MockAlphaGenome2Predictor
from rna2atac.disjoint_benchmark import (
    evaluate_disjoint_integration,
    run_disjoint_vertical_benchmark,
    split_multiome_disjoint,
)
from rna2atac.mock_data import generate_mock_multiome


def test_disjoint_split_and_four_strategy_benchmark_on_mock() -> None:
    """Verify zero barcode overlap and all 4 strategy families on synthetic paired multiome."""
    mock = generate_mock_multiome(n_cells=320, n_genes=140, n_peaks=60, seed=31)
    # Assign genomic gene intervals coupled to the same synthetic programs for GeneActivity.
    peaks_by_prog = {p: mock.peaks_df.iloc[p::5].reset_index(drop=True) for p in range(5)}
    mock.rna.var["interval"] = [
        f"{peaks_by_prog[min(4, g // 15)].iloc[g % len(peaks_by_prog[min(4, g // 15)])]['chrom']}:"
        f"{int(peaks_by_prog[min(4, g // 15)].iloc[g % len(peaks_by_prog[min(4, g // 15)])]['start'])}-"
        f"{int(peaks_by_prog[min(4, g // 15)].iloc[g % len(peaks_by_prog[min(4, g // 15)])]['end']) + 1000}"
        for g in range(mock.rna.n_vars)
    ]

    split = split_multiome_disjoint(
        mock.rna, mock.atac, atac_fraction=0.5, stratify_key="cell_type", seed=31
    )
    assert split.rna_half.n_obs == 160
    assert split.atac_half.n_obs == 160
    assert len(split.rna_half.obs_names.intersection(split.atac_half.obs_names)) == 0
    assert np.array_equal(
        split.rna_half.obs_names.to_numpy(),
        split.rna_half_heldout_atac.obs_names.to_numpy(),
    )

    # Half A RNA-only prediction via mock AG2 (zero Half B leakage).
    pred = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seed=31,
    )
    model = rna2atac.RNA2ATAC(split.rna_half, mock.peaks_df, predictor=pred, seed=31)
    pred_half_a = (
        model.build_metacells(target_k=6, min_cells_per_metacell=10)
        .pack_windows()
        .predict(show_progress=False)
    )

    # Half B ATAC-only denoising (zero Half A leakage).
    atac_b_den = rna2atac.denoise_atac_wknn(
        split.atac_half, k=15, n_steps=2, kernel="gaussian", n_lsi=10, seed=31
    )

    summary, results = run_disjoint_vertical_benchmark(
        split,
        pred_atac_half_a=pred_half_a,
        measured_atac_ccre_half_b=atac_b_den,
        n_components=10,
        denoise_gene_activity=True,
        include_snapatac2=True,
        include_ot=True,
        include_glue=False,
        seed=31,
    )
    expected_methods = {
        "S1_GA_CCA",
        "S1_GA_CCA_Harmony",
        "S1_GA_PCA_Harmony",
        "S2_AG2_SVD_Direct",
        "S2_AG2_SVD_Harmony",
        "S2_AG2_SVD_MNN",
        "S2_AG2_Spectral_SnapATAC2",
        "S2_AG2_Spectral_Harmony",
        "S3_Hybrid_CCA_SVD_Harmony",
        "S3_Hybrid_CCA_Spectral_Harmony",
        "S3_Hybrid_PostHarmony_Concat",
        "S4_GA_CCA_MNN",
        "S4_AG2_Sinkhorn_OT",
        "S4_Hybrid_Sinkhorn_OT",
    }
    assert expected_methods.issubset(set(summary.index))
    assert set(results.keys()) == set(summary.index)

    # All primary Harmony/Hybrid/Spectral methods should achieve strong cell-type transfer.
    for method_name in (
        "S1_GA_CCA_Harmony",
        "S2_AG2_SVD_Harmony",
        "S2_AG2_Spectral_Harmony",
        "S3_Hybrid_CCA_SVD_Harmony",
        "S3_Hybrid_CCA_Spectral_Harmony",
    ):
        assert summary.loc[method_name, "lt_acc_rna2atac"] > 0.70
        assert summary.loc[method_name, "withheld_atac_lsi_cos"] > 0.50
        assert 0.0 <= summary.loc[method_name, "scib_overall"] <= 1.0


def test_evaluate_disjoint_integration_mixing_and_bio_sanity() -> None:
    """Perfectly mixed clusters should score near 1.0; modality-separated embeddings score low."""
    rng = np.random.default_rng(7)
    centers = np.eye(4, 8) * 4.0
    cts = np.repeat(["A", "B", "C", "D"], 25)
    z_rna = np.vstack([centers[i // 25] + rng.normal(0, 0.25, size=8) for i in range(100)])
    z_atac_mixed = np.vstack([centers[i // 25] + rng.normal(0, 0.25, size=8) for i in range(100)])
    z_atac_shifted = z_atac_mixed + np.array([0, 0, 0, 0, 5.0, 5.0, 5.0, 5.0])

    res_good = evaluate_disjoint_integration(
        z_rna, z_atac_mixed, rna_cell_types=cts, atac_cell_types=cts, seed=7
    )
    res_shifted = evaluate_disjoint_integration(
        z_rna, z_atac_shifted, rna_cell_types=cts, atac_cell_types=cts, seed=7
    )
    assert res_good.metrics["lt_acc_rna2atac"] > 0.95
    assert res_good.metrics["ilisi_norm"] > 0.75
    assert res_good.metrics["asw_modality"] > 0.85
    assert res_good.metrics["scib_overall"] > res_shifted.metrics["scib_overall"] + 0.15
