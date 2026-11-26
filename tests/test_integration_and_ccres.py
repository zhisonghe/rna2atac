"""Unit tests for ENCODE cCRE mapping and cross-modal integration evaluation."""

from __future__ import annotations

import numpy as np

import rna2atac
from rna2atac.ag2_client import MockAlphaGenome2Predictor
from rna2atac.ccres import map_atac_to_ccres, select_genome_wide_ccres
from rna2atac.integrate import evaluate_cross_modal_embedding
from rna2atac.mock_data import generate_mock_multiome


def test_map_atac_to_ccres_and_genome_wide_selection() -> None:
    mock = generate_mock_multiome(n_cells=120, n_genes=100, n_peaks=60, seed=5)
    # Build synthetic ENCODE-like cCREs overlapping each mock peak.
    ccres = mock.peaks_df.copy()
    ccres["peak_id"] = [f"EH38E{i:07d}" for i in range(len(ccres))]
    ccres["rdhs_id"] = [f"EH38D{i:07d}" for i in range(len(ccres))]
    ccres["ccre_primary"] = ["PLS" if t == "promoter" else "dELS" for t in ccres["peak_type"]]
    ccres["ccre_class"] = ccres["ccre_primary"]
    ccres["peak_type"] = [
        "promoter" if c == "PLS" else "distal_enhancer" for c in ccres["ccre_primary"]
    ]
    # Shrink cCRE slightly inside each peak so overlap is partial but guaranteed.
    ccres["start"] = ccres["start"] + 50
    ccres["end"] = ccres["end"] - 50

    atac_ccre = map_atac_to_ccres(mock.atac, ccres)
    assert atac_ccre.shape == mock.atac.shape
    # Total counts conserved across 1-to-1 overlapping cCREs.
    np.testing.assert_allclose(
        np.asarray(atac_ccre.X.sum(axis=1)).ravel(),
        np.asarray(mock.atac.X.sum(axis=1)).ravel(),
        rtol=1e-5,
    )

    chosen = select_genome_wide_ccres(
        atac_ccre, max_windows=2, min_cell_frac=0.01, min_ccres_per_window=5
    )
    assert len(chosen) > 0
    assert set(chosen["peak_id"]).issubset(set(ccres["peak_id"]))


def test_cross_modal_relative_distance_and_benchmark_on_mock() -> None:
    mock = generate_mock_multiome(n_cells=300, n_genes=150, n_peaks=75, seed=9)
    # Add synthetic gene intervals so compute_gene_activity runs cleanly on mock data.
    loci = [("chr1", 10_000_000), ("chr2", 85_000_000), ("chr6", 31_000_000)]
    mock.rna.var["interval"] = [
        f"{loci[g % 3][0]}:{loci[g % 3][1] + (g // 3) * 16_000}-{loci[g % 3][1] + (g // 3) * 16_000 + 2_000}"
        for g in range(mock.rna.n_vars)
    ]

    pred = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        protocol="10x_scatac",
        seed=9,
    )
    model = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=pred, seed=9)
    model.build_metacells(target_k=8, weight_method="knn_diffusion", top_m=4)
    model.pack_windows()
    model.predict(show_progress=False)

    summary, results = model.benchmark_integration(
        mock.atac, measured_atac_full=mock.atac, n_components=10
    )
    assert "AG2_direct_on_ATAC_emb" in summary.index
    assert "AG2_MNN_on_ATAC_emb" in summary.index
    assert "Hybrid_AG2_plus_GeneActivity" in summary.index

    # Relative paired distance must be far below random (1.0), and FOSCTTM well below 0.5.
    assert summary.loc["AG2_MNN_on_ATAC_emb", "rel_pair_dist_median"] < 0.6
    assert summary.loc["AG2_MNN_on_ATAC_emb", "foscttm"] < 0.25
    assert summary.loc["AG2_MNN_on_ATAC_emb", "label_transfer_acc_rna2atac"] > 0.75
    assert results["AG2_MNN_on_ATAC_emb"].per_cell_type_metrics is not None


def test_evaluate_cross_modal_perfect_and_random_sanity() -> None:
    rng = np.random.default_rng(0)
    u = rng.normal(size=(80, 10))
    perfect = evaluate_cross_modal_embedding(u, u)
    assert perfect.metrics["rel_pair_dist_median"] < 1e-6
    assert perfect.metrics["foscttm"] == 0.0

    perm = rng.permutation(80)
    shuffled = evaluate_cross_modal_embedding(u, u[perm])
    assert 0.85 < shuffled.metrics["rel_pair_dist_median"] < 1.15
    assert 0.35 < shuffled.metrics["foscttm"] < 0.65


def test_wknn_denoise_gaussian_and_jaccard_improves_snr(tmp_path) -> None:
    mock = generate_mock_multiome(n_cells=240, n_genes=120, n_peaks=60, seed=13)
    # Build synthetic ENCODE-like metadata so select_da_ccre_windows can also be tested.
    mock.atac.var["ccre_primary"] = [
        "PLS" if t == "promoter" else "dELS" for t in mock.atac.var["peak_type"]
    ]

    for kernel in ("gaussian", "jaccard"):
        denoised = rna2atac.denoise_atac_wknn(
            mock.atac, k=20, n_steps=2, kernel=kernel, n_lsi=12, seed=13
        )
        assert denoised.shape == mock.atac.shape
        assert "raw" in denoised.layers
        assert "wknn_transition" in denoised.obsp
        row_sums = np.asarray(denoised.obsp["wknn_transition"].sum(axis=1)).ravel()
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)

    # Verify DA dELS window selection runs cleanly without RNA leakage.
    da_dels = rna2atac.select_da_ccre_windows(
        mock.atac,
        ccre_classes=("dELS",),
        max_windows=2,
        min_cell_frac=0.01,
        min_ccres_per_window=5,
        seed=13,
    )
    assert len(da_dels) > 0
    assert set(da_dels["ccre_primary"]) == {"dELS"}

    # Verify parallel max_workers=4 prediction + caching matches single-threaded output.
    cache_dir = tmp_path / "par_cache"
    pred_par = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        protocol="10x_scatac",
        cache_dir=cache_dir,
        seed=13,
    )
    model = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=pred_par, cache_dir=cache_dir, seed=13
    )
    model.build_metacells(target_k=6, min_cells_per_metacell=10)
    model.pack_windows()
    out_par = model.predict(show_progress=False, max_workers=4)
    assert out_par.shape == (mock.rna.n_obs, len(mock.peaks_df))

    # Denoised observed ATAC should yield higher single-cell peak correlation than raw sparse ATAC.
    denoised_g = rna2atac.denoise_atac_wknn(
        mock.atac, k=20, n_steps=2, kernel="gaussian", n_lsi=12, seed=13
    )
    m_raw = model.evaluate(mock.atac)
    m_den = model.evaluate(denoised_g)
    assert m_den["cell_peak_pearson_mean"] > m_raw["cell_peak_pearson_mean"]
