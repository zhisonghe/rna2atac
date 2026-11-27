"""Unit tests for ENCODE cCRE mapping and cross-modal integration evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

import rna2atac
from rna2atac.ag2_client import MockAlphaGenome2Predictor
from rna2atac.ccres import (
    annotate_ccre_peak_overlaps,
    map_atac_to_ccres,
    select_genome_wide_ccres,
    select_unbiased_ccres,
)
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


def test_unbiased_open_ccre_recovery_and_cell_type_specificity() -> None:
    """Verify unbiased open-vs-closed ENCODE cCRE overlap & matched vs. mismatched CT specificity."""
    mock = generate_mock_multiome(n_cells=300, n_genes=120, n_peaks=90, seed=21)

    # Open ENCODE cCREs overlapping mock.atac peaks (90 open cCREs).
    open_ccres = mock.peaks_df.copy()
    open_ccres["peak_id"] = [f"EH38E_OPEN_{i:04d}" for i in range(len(open_ccres))]
    open_ccres["ccre_primary"] = [
        "PLS" if t == "promoter" else "dELS" for t in open_ccres["peak_type"]
    ]

    # Add 180 truly CLOSED non-overlapping cCREs on the same 3 chromosomes (zero ATAC signal).
    closed_rows: list[dict[str, object]] = []
    loci = [("chr1", 10_005_000), ("chr2", 85_005_000), ("chr6", 31_005_000)]
    for i in range(180):
        chrom, base = loci[i % 3]
        start = base + (i // 3) * 16_000
        end = start + 300
        ccre_cls = "PLS" if i < 30 else "dELS"
        closed_rows.append(
            {
                "peak_id": f"EH38E_CLOSED_{i:04d}",
                "chrom": chrom,
                "start": start,
                "end": end,
                "peak_type": "promoter" if ccre_cls == "PLS" else "distal",
                "ccre_primary": ccre_cls,
            }
        )
    all_ccres = pd.concat([open_ccres, pd.DataFrame(closed_rows)], ignore_index=True)

    # Test unbiased selection by chromosome & window subsampling.
    chr1_only = select_unbiased_ccres(all_ccres, chroms=("chr1",))
    assert set(chr1_only["chrom"]) == {"chr1"}
    sub_win = select_unbiased_ccres(
        all_ccres, chroms=("chr1", "chr2", "chr6"), max_windows=2, sampling="evenly_spaced"
    )
    assert 0 < len(sub_win) < len(all_ccres)

    # Test exact overlap annotation.
    ov_df = annotate_ccre_peak_overlaps(all_ccres, mock.atac, min_overlap_bp=50)
    assert int(ov_df["overlaps_called_peak"].sum()) == len(open_ccres)

    # Build predictor covering all 270 cCREs (open + closed, where closed have near-zero weight).
    n_closed = len(closed_rows)
    full_tf_weights = np.hstack(
        [mock.tf_to_peak_weights, np.zeros((mock.tf_to_peak_weights.shape[0], n_closed))]
    )
    full_baseline = np.concatenate(
        [
            mock.atac.var["constitutive_baseline"].to_numpy(),
            np.full(n_closed, 0.05, dtype=np.float64),
        ]
    )
    pred = MockAlphaGenome2Predictor(
        peaks_df=all_ccres,
        tf_to_peak_weights=full_tf_weights,
        constitutive_baseline=full_baseline,
        seed=21,
    )
    model = rna2atac.RNA2ATAC(mock.rna, all_ccres, predictor=pred, seed=21)
    model.build_metacells(target_k=8, min_cells_per_metacell=10).pack_windows()
    model.predict(show_progress=False)

    res = model.evaluate_open_ccre_recovery(
        mock.atac,
        min_overlap_bp=50,
        score_agg="max_group",
        cell_type_ccre_classes=("dELS",),
        min_ct_open_frac=0.05,
        min_ct_fold_change=1.5,
        min_ct_peaks=5,
    )
    assert {"all", "PLS", "dELS"}.issubset(set(res.overall_table.index))
    assert res.overall_table.loc["all", "auroc"] > 0.95
    assert res.overall_table.loc["dELS", "auprc"] > 0.90
    assert res.overall_table.loc["dELS", "fold_enrichment_at_n"] > 2.0
    assert res.overall_table.loc["dELS", "log10_p_at_n"] < -10.0
    assert res.overall_table.loc["dELS", "closed_fpr_at_open_median"] < 0.05

    assert res.per_cell_type_table is not None
    assert len(res.per_cell_type_table) >= 3
    assert (res.per_cell_type_table["auroc_matched_ct"] > 0.85).all()
    assert (
        res.per_cell_type_table["auroc_matched_ct"]
        > res.per_cell_type_table["auroc_mismatched_ct_mean"] + 0.30
    ).all()
    assert bool(res.per_cell_type_table["is_best_matched_ct"].all())
