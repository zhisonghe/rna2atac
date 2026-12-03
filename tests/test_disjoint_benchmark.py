"""Tests for the disjoint 50/50 vertical/diagonal RNA-ATAC integration benchmark."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import rna2atac
from rna2atac.ag2_client import MockAlphaGenome2Predictor
from rna2atac.disjoint_benchmark import (
    evaluate_disjoint_integration,
    run_disjoint_vertical_benchmark,
    split_multiome_disjoint,
)
from rna2atac.mock_data import generate_mock_multiome

pytest.importorskip("harmonypy")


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


def test_partial_nan_cell_types_and_singleton_stratification() -> None:
    """Partial NaN labels are masked (never treated as 'nan' class); singletons don't break strat."""
    mock = generate_mock_multiome(n_cells=120, n_genes=60, n_peaks=30, seed=41)
    cts = mock.rna.obs["cell_type"].astype(object).to_numpy().copy()
    cts[0] = "RareSingleton"
    cts[1:6] = np.nan
    mock.rna.obs["cell_type"] = cts
    mock.atac.obs["cell_type"] = cts

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        split = split_multiome_disjoint(
            mock.rna, mock.atac, atac_fraction=0.5, stratify_key="cell_type", seed=41
        )
    assert any("singleton or missing stratification labels" in str(w.message) for w in caught)

    # All non-singleton classes remain cleanly stratified across halves.
    rna_vc = split.rna_half.obs["cell_type"].dropna().value_counts()
    atac_vc = split.atac_half.obs["cell_type"].dropna().value_counts()
    for ct_name in set(mock.rna.obs["cell_type"].dropna()) - {"RareSingleton"}:
        assert abs(int(rna_vc.get(ct_name, 0)) - int(atac_vc.get(ct_name, 0))) <= 1

    # Evaluating embeddings with partial NaN labels + ground-truth spaces computes gain over random.
    rng = np.random.default_rng(41)
    centers = np.eye(4, 8) * 4.0
    n_r, n_a = 80, 80
    gt_r = np.vstack([centers[i // 20] + rng.normal(0, 0.2, size=8) for i in range(n_r)])
    gt_a = np.vstack([centers[i // 20] + rng.normal(0, 0.2, size=8) for i in range(n_a)])
    lbl_r = np.array(np.repeat(["A", "B", "C", "D"], 20), dtype=object)
    lbl_a = np.array(np.repeat(["A", "B", "C", "D"], 20), dtype=object)
    lbl_r[:5] = np.nan
    lbl_a[:5] = None

    res = evaluate_disjoint_integration(
        gt_r,
        gt_a,
        rna_cell_types=lbl_r,
        atac_cell_types=lbl_a,
        gt_atac_a=gt_r,
        gt_atac_b=gt_a,
        gt_rna_a=gt_r,
        gt_rna_b=gt_a,
        seed=41,
    )
    assert res.metrics["lt_acc_rna2atac"] > 0.95
    assert "withheld_atac_lsi_cos_random" in res.metrics
    assert res.metrics["withheld_atac_lsi_cos_gain"] > 0.40
    assert res.metrics["withheld_rna_pca_cos_gain"] > 0.40


def test_large_cohort_landmark_sinkhorn_ot_and_subsampled_asw() -> None:
    """Verify Landmark Sinkhorn OT & stratified-subsampled ASW closely match exact computations."""
    from rna2atac.disjoint_benchmark import (
        _compute_batch_asw_per_cell_type,
        _sinkhorn_barycentric_align,
        _stratified_subsample_indices,
    )

    rng = np.random.default_rng(77)
    # 3 well-separated clusters across 300 RNA and 300 ATAC cells with a constant modality offset.
    centers = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    cts = np.repeat(["T", "B", "Mono"], 100)
    emb_atac = np.vstack([centers[i] + rng.normal(0.0, 0.08, (100, 4)) for i in range(3)])
    emb_rna = np.vstack(
        [
            centers[i] + np.array([0.0, 0.0, 0.0, 0.6]) + rng.normal(0.0, 0.08, (100, 4))
            for i in range(3)
        ]
    )

    # 1. Stratified subsampling preserves all classes and stays strictly <= max_cells.
    sub_idx = _stratified_subsample_indices(cts, max_cells=60, seed=77)
    assert len(sub_idx) <= 60
    assert set(cts[sub_idx].tolist()) == {"T", "B", "Mono"}

    # 2. Subsampled batch ASW stays finite in [0, 1] and close to exact ASW.
    joint_emb = np.vstack([emb_rna, emb_atac])
    mods = np.array(["RNA"] * 300 + ["ATAC"] * 300)
    cts_all = np.concatenate([cts, cts])
    asw_exact = _compute_batch_asw_per_cell_type(
        joint_emb, mods, cts_all, max_cells_per_ct=10_000, seed=77
    )
    asw_sub = _compute_batch_asw_per_cell_type(
        joint_emb, mods, cts_all, max_cells_per_ct=80, seed=77
    )
    assert 0.0 <= asw_sub <= 1.0
    assert abs(asw_sub - asw_exact) < 0.05

    # 3. Landmark Sinkhorn OT removes modality shift and matches exact OT high label-transfer accuracy.
    pytest.importorskip("ot")
    lm_r, lm_a = _sinkhorn_barycentric_align(
        emb_rna, emb_atac, reg=0.05, max_exact_cells=100, n_landmarks=30, seed=77
    )
    assert lm_r.shape == emb_rna.shape and lm_a.shape == emb_atac.shape
    assert np.allclose(np.linalg.norm(lm_r, axis=1), 1.0, atol=1e-6)
    res_lm = rna2atac.evaluate_disjoint_integration(
        lm_r, lm_a, rna_cell_types=cts, atac_cell_types=cts, seed=77
    )
    assert res_lm.metrics["lt_acc_rna2atac"] > 0.95
    assert res_lm.metrics["asw_modality"] > asw_exact + 0.30
    assert res_lm.metrics["ilisi_norm"] > 0.70


def test_matrix_free_cca_precomputed_lisi_and_blas_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify matrix-free Seurat CCA matches exact dense SVD, LISI reuse is exact, and BLAS guard works."""
    import os

    from sklearn.neighbors import NearestNeighbors

    from rna2atac._blas_guard import apply_default_thread_caps
    from rna2atac._matrix import l2_normalize_rows
    from rna2atac.disjoint_benchmark import _compute_lisi_scores, _compute_seurat_cca

    # 1. Matrix-free randomized SVD matches exact SVD of (Z1 @ Z2.T) / p.
    rng = np.random.default_rng(123)
    latent = rng.normal(0.0, 1.0, size=(80, 6))
    loadings = rng.normal(0.0, 1.0, size=(6, 40))
    z1 = latent @ loadings + rng.normal(0.0, 0.25, size=(80, 40))
    z2 = (
        rng.normal(0.0, 1.0, size=(95, 6)) @ loadings + rng.normal(0.0, 0.25, size=(95, 40))
    )
    u_mf, v_mf = _compute_seurat_cca(z1, z2, n_components=5, seed=123)
    assert u_mf.shape == (80, 5) and v_mf.shape == (95, 5)

    # Exact dense reference SVD.
    cross_exact = (np.clip(z1, -10.0, 10.0) @ np.clip(z2, -10.0, 10.0).T) / z1.shape[1]
    u_ref, s_ref, vt_ref = np.linalg.svd(cross_exact, full_matrices=False)
    sqrt_s = np.sqrt(np.maximum(s_ref[:5], 1e-8))[None, :]
    u_exact = l2_normalize_rows(u_ref[:, :5] * sqrt_s)
    v_exact = l2_normalize_rows(vt_ref[:5, :].T * sqrt_s)
    # Pairwise cosine Gram matrices are sign-invariant and must match closely.
    assert np.allclose(u_mf @ u_mf.T, u_exact @ u_exact.T, atol=1e-4)
    assert np.allclose(v_mf @ v_mf.T, v_exact @ v_exact.T, atol=1e-4)

    # 2. Precomputed kNN reuse in _compute_lisi_scores is bit-identical to standalone call.
    emb = l2_normalize_rows(np.vstack([u_mf, v_mf]))
    labels = np.array(["RNA"] * 80 + ["ATAC"] * 95)
    lisi_direct = _compute_lisi_scores(emb, labels, perplexity=15.0)
    k_nbrs = min(int(round(3.0 * 15.0)), len(emb) - 1)
    dists, idxs = NearestNeighbors(n_neighbors=k_nbrs + 1, metric="euclidean").fit(emb).kneighbors(emb)
    lisi_reused = _compute_lisi_scores(
        emb, labels, perplexity=15.0, precomputed_nbrs=(dists[:, 1:], idxs[:, 1:])
    )
    assert np.allclose(lisi_direct, lisi_reused, atol=1e-12)

    # 3. BLAS guard sets unset env vars without overwriting explicit user overrides.
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    cap = apply_default_thread_caps(max_threads=12)
    assert 1 <= cap <= 12
    assert os.environ["OPENBLAS_NUM_THREADS"] == str(cap)
    assert os.environ["OMP_NUM_THREADS"] == "4"


def test_add_scib_minmax_scores_single_and_per_sample() -> None:
    """Verify scIB min-max normalization matches Luecken et al. (0.6 Bio + 0.4 Mix) per table & per sample."""
    import pandas as pd

    df = pd.DataFrame(
        [
            {
                "method": "M_bio",
                "strategy": "2_ATACSpace",
                "lt_acc_rna2atac": 0.90,
                "lt_acc_atac2rna": 0.90,
                "lt_f1_rna2atac": 0.85,
                "lt_f1_atac2rna": 0.85,
                "asw_cell_type": 0.80,
                "clisi_norm": 0.98,
                "leiden_nmi": 0.80,
                "ilisi_norm": 0.10,
                "asw_modality": 0.60,
                "ilisi_batch_norm": 0.05,
                "asw_batch": 0.55,
            },
            {
                "method": "M_mix",
                "strategy": "4_Other",
                "lt_acc_rna2atac": 0.70,
                "lt_acc_atac2rna": 0.70,
                "lt_f1_rna2atac": 0.65,
                "lt_f1_atac2rna": 0.65,
                "asw_cell_type": 0.60,
                "clisi_norm": 0.90,
                "leiden_nmi": 0.60,
                "ilisi_norm": 0.50,
                "asw_modality": 0.90,
                "ilisi_batch_norm": 0.45,
                "asw_batch": 0.85,
            },
            {
                "method": "M_hyb",
                "strategy": "3_Hybrid",
                "lt_acc_rna2atac": 0.85,
                "lt_acc_atac2rna": 0.85,
                "lt_f1_rna2atac": 0.80,
                "lt_f1_atac2rna": 0.80,
                "asw_cell_type": 0.75,
                "clisi_norm": 0.96,
                "leiden_nmi": 0.75,
                "ilisi_norm": 0.40,
                "asw_modality": 0.825,
                "ilisi_batch_norm": 0.35,
                "asw_batch": 0.775,
            },
        ]
    ).set_index("method")

    out = rna2atac.add_scib_minmax_scores(df)
    # M_bio leads every Bio metric (bio_mm=1.0) and trails every Mix metric (mix_mm=0.0) -> 0.6.
    assert np.isclose(out.loc["M_bio", "bio_score_minmax"], 1.0)
    assert np.isclose(out.loc["M_bio", "mixing_score_minmax"], 0.0)
    assert np.isclose(out.loc["M_bio", "scib_overall_minmax"], 0.6)
    assert np.isclose(out.loc["M_bio", "scib_overall_batch_minmax"], 0.6)
    # M_mix trails every Bio metric (0.0) and leads every Mix metric (1.0) -> 0.4.
    assert np.isclose(out.loc["M_mix", "bio_score_minmax"], 0.0)
    assert np.isclose(out.loc["M_mix", "mixing_score_minmax"], 1.0)
    assert np.isclose(out.loc["M_mix", "scib_overall_minmax"], 0.4)
    # M_hyb is at 0.75 across every Bio & Mix metric -> 0.6*0.75 + 0.4*0.75 = 0.75.
    assert np.isclose(out.loc["M_hyb", "bio_score_minmax"], 0.75)
    assert np.isclose(out.loc["M_hyb", "mixing_score_minmax"], 0.75)
    assert np.isclose(out.loc["M_hyb", "scib_overall_minmax"], 0.75)
    assert np.isclose(out.loc["M_hyb", "scib_overall_batch_minmax"], 0.75)

    # Per-sample grouping scales strictly within each sample.
    s1 = df.reset_index().assign(sample="S1")
    s2 = df.reset_index().assign(sample="S2")
    s2["ilisi_norm"] = s2["ilisi_norm"] * 0.5
    per_sample = pd.concat([s1, s2], ignore_index=True)
    ps_mm = rna2atac.add_scib_minmax_scores(per_sample, group_col="sample")
    assert np.allclose(
        ps_mm[ps_mm["sample"] == "S1"]["scib_overall_minmax"].to_numpy(),
        ps_mm[ps_mm["sample"] == "S2"]["scib_overall_minmax"].to_numpy(),
    )


