"""Regression tests covering all engineering and statistical review findings."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from alphagenome.data import genome, track_data
from alphagenome.models.v2 import dna_client

import rna2atac
from rna2atac.ag2_client import MockAlphaGenome2Predictor, pool_all_channels_over_peaks
from rna2atac.ccres import map_atac_to_ccres
from rna2atac.integrate import evaluate_cross_modal_embedding
from rna2atac.intervals import pack_peaks_into_intervals, parse_peaks
from rna2atac.mock_data import generate_mock_multiome
from rna2atac.prep import prepare_rna_anndata


def test_collapsed_constant_embedding_gets_random_foscttm_not_zero() -> None:
    """Critical C1 regression: tied constant predictions must yield FOSCTTM=0.5, not 0.0."""
    rng = np.random.default_rng(42)
    u = rng.normal(size=(100, 8))
    v_collapsed = np.tile(np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), (100, 1))
    res = evaluate_cross_modal_embedding(u, v_collapsed)
    assert abs(res.metrics["foscttm"] - 0.5) < 0.05
    assert res.metrics["top5pct_recall"] < 0.15


def test_cache_key_isolates_different_metacell_contents_in_same_dir(tmp_path) -> None:
    """Critical #1 regression: same cache_dir + different target_k/sampling must not poison cache."""
    mock = generate_mock_multiome(n_cells=300, n_genes=120, n_peaks=45, seed=3)
    cache_dir = tmp_path / "shared_cache"

    p1 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        seed=3,
    )
    m1 = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=p1, cache_dir=cache_dir, seed=3)
    m1.build_metacells(target_k=6, min_cells_per_metacell=10, sampling="core")
    m1.pack_windows()
    m1.predict(show_progress=False)
    calls1 = p1.api_calls_made
    assert calls1 > 0

    # Different target_k in the SAME cache_dir -> must miss cache (0 stale hits).
    p2 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        seed=3,
    )
    m2 = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=p2, cache_dir=cache_dir, seed=3)
    m2.build_metacells(target_k=10, min_cells_per_metacell=10, sampling="core")
    m2.pack_windows()
    m2.predict(show_progress=False)
    assert p2.api_calls_made > 0
    assert p2.cache_hits == 0


def test_parallel_and_sequential_predictions_are_bit_identical(tmp_path) -> None:
    """Critical #2 regression: max_workers=4 must match max_workers=1 bit-for-bit."""
    mock = generate_mock_multiome(n_cells=240, n_genes=100, n_peaks=45, seed=5)
    p_seq = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "seq",
        seed=5,
    )
    p_par = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "par",
        seed=5,
    )
    m_seq = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=p_seq, cache_dir=tmp_path / "seq", seed=5
    )
    m_par = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=p_par, cache_dir=tmp_path / "par", seed=5
    )
    m_seq.build_metacells(target_k=6, min_cells_per_metacell=10).pack_windows()
    m_par.build_metacells(target_k=6, min_cells_per_metacell=10).pack_windows()

    out_seq = m_seq.predict(show_progress=False, max_workers=1)
    out_par = m_par.predict(show_progress=False, max_workers=4)
    np.testing.assert_array_equal(out_seq.X, out_par.X)

    # Re-running parallel hits 100% cache with 0 new calls.
    p_par2 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "par",
        seed=5,
    )
    m_par2 = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=p_par2, cache_dir=tmp_path / "par", seed=5
    )
    m_par2.build_metacells(target_k=6, min_cells_per_metacell=10).pack_windows()
    out_par2 = m_par2.predict(show_progress=False, max_workers=4)
    assert p_par2.api_calls_made == 0
    assert p_par2.cache_hits == int(m_par2.budget_summary()["total_api_calls"])
    np.testing.assert_array_equal(out_seq.X, out_par2.X)


def test_intervals_non_range_index_and_bounds_validation(tmp_path) -> None:
    """Critical #3 & Major #8 regressions: positional indices, bounds, BED headers, empty input."""
    df = pd.DataFrame(
        {
            "peak_id": ["pA", "pB"],
            "chrom": ["chr1", "chr1"],
            "start": [100_000, 200_000],
            "end": [100_500, 200_600],
        },
        index=[10, 99],  # non-RangeIndex!
    )
    wins = pack_peaks_into_intervals(df, window_length=dna_client.SEQUENCE_LENGTH_1MB)
    assert len(wins) == 1
    assert wins[0].peak_indices == (0, 1)  # positional indices, NOT (10, 99)

    # Out-of-bounds chromosome coordinate raises ValueError (never loops infinitely).
    bad_oob = pd.DataFrame({"chrom": ["chr1"], "start": [248_956_000], "end": [248_957_000]})
    with pytest.raises(ValueError, match="exceeding GRCh38 length"):
        pack_peaks_into_intervals(bad_oob, window_length=dna_client.SEQUENCE_LENGTH_1MB)

    # Empty input returns empty typed DataFrame and 0 windows.
    empty = parse_peaks([])
    assert list(empty.columns) == ["peak_id", "chrom", "start", "end"]
    assert pack_peaks_into_intervals(empty) == []

    # BED file with UCSC track/browser headers.
    bed = tmp_path / "test.bed"
    bed.write_text("browser position chr1:1000-2000\ntrack name=demo\n#comment\nchr1\t1000\t1500\n")
    parsed = parse_peaks(bed)
    assert len(parsed) == 1
    assert parsed.iloc[0]["start"] == 1000


def test_rna2atac_invalidates_stale_predictions_on_rebuild() -> None:
    """Critical #4 regression: calling build_metacells/pack_windows clears stale predictions."""
    mock = generate_mock_multiome(n_cells=200, n_genes=100, n_peaks=40, seed=6)
    pred = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seed=6,
    )
    model = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=pred, seed=6)
    model.build_metacells(target_k=5, min_cells_per_metacell=10).pack_windows()
    model.predict(show_progress=False)
    assert model.pred_atac is not None

    model.build_metacells(target_k=7, min_cells_per_metacell=10)
    assert model.pred_atac is None
    assert model.metacell_predictions is None
    with pytest.raises(RuntimeError, match="Call `.predict\\(\\)` first"):
        model.select_protocol("10x_scatac")


def test_pool_rejects_out_of_window_peak() -> None:
    """Major #7 regression: out-of-window peaks must raise ValueError, not silently clamp."""
    iv = genome.Interval(chromosome="chr1", start=1_000_000, end=1_016_384)
    meta = pd.DataFrame(MockAlphaGenome2Predictor.MOCK_PROTOCOLS)
    td = track_data.TrackData(
        values=np.ones((128, 5), dtype=np.float32),
        metadata=meta,
        resolution=128,
        interval=iv,
    )
    peaks_bad = pd.DataFrame({"chrom": ["chr1"], "start": [2_000_000], "end": [2_000_500]})
    with pytest.raises(ValueError, match="not contained in window"):
        pool_all_channels_over_peaks(td, peaks_bad, [0])


def test_duplicate_ensembl_warns_and_small_n_rejected() -> None:
    """Major #9 regression: duplicate Ensembl IDs warn & sum counts; <3 cells raises ValueError."""
    mock = generate_mock_multiome(n_cells=30, n_genes=20, n_peaks=10, seed=2)
    dup = mock.rna.copy()
    expected_sum = dup.X[:, 0].toarray().ravel() + dup.X[:, 1].toarray().ravel()
    names = list(dup.var_names)
    names[1] = names[0] + ".5"  # versioned duplicate of gene 0
    dup.var_names = names
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prep = prepare_rna_anndata(dup, n_pcs=5, n_neighbors=5)
    assert any("duplicate Ensembl" in str(w.message) for w in caught)
    assert prep.raw_counts_adata.n_vars == mock.rna.n_vars - 1
    np.testing.assert_array_equal(prep.raw_counts_adata.X[:, 0].toarray().ravel(), expected_sum)

    with pytest.raises(ValueError, match="at least 3 cells"):
        prepare_rna_anndata(mock.rna[:2].copy())


def test_grazing_1bp_ccre_overlap_rejected_by_default() -> None:
    """Major M4 regression: 1-bp grazing overlap should not capture 100% of peak counts."""
    mock = generate_mock_multiome(n_cells=40, n_genes=30, n_peaks=5, seed=4)
    # Build cCREs that only graze peak ends by 1 bp.
    ccres = mock.peaks_df.copy()
    ccres["peak_id"] = [f"EH38E{i:07d}" for i in range(len(ccres))]
    ccres["start"] = ccres["end"] - 1
    ccres["end"] = ccres["start"] + 250
    with pytest.raises(ValueError, match="No overlaps found"):
        map_atac_to_ccres(mock.atac, ccres)  # default min_overlap_bp=50 rejects 1-bp graze


def test_symmetric_denoised_gene_activity_benchmark() -> None:
    """Critical C2/C4 regression: denoise_gene_activity=True runs cleanly and symmetrically."""
    mock = generate_mock_multiome(n_cells=240, n_genes=120, n_peaks=60, seed=15)
    # Place each marker gene g (program g // 15) on a peak with the same biological program (p % 5)
    # so GeneActivity has genuine peak-gene coupling in the synthetic test.
    peaks_by_prog = {p: mock.peaks_df.iloc[p::5].reset_index(drop=True) for p in range(5)}
    intervals = []
    for g in range(mock.rna.n_vars):
        prog = min(4, g // 15)
        p_df = peaks_by_prog[prog]
        row = p_df.iloc[g % len(p_df)]
        intervals.append(f"{row['chrom']}:{int(row['start'])}-{int(row['end']) + 1000}")
    mock.rna.var["interval"] = intervals

    pred = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seed=15,
    )
    model = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=pred, seed=15)
    model.build_metacells(target_k=8, min_cells_per_metacell=10).pack_windows()
    model.predict(show_progress=False)

    atac_den = rna2atac.denoise_atac_wknn(
        mock.atac, k=20, n_steps=2, kernel="gaussian", n_lsi=12, seed=15
    )
    summ, _ = model.benchmark_integration(
        atac_den,
        measured_atac_full=mock.atac,
        n_components=10,
        denoise_gene_activity=True,
    )
    assert summ.loc["AG2_MNN_on_ATAC_emb", "foscttm"] < 0.25
    assert summ.loc["GeneActivity_MNN_on_RNA_emb", "foscttm"] < 0.25
    assert summ.loc["Hybrid_AG2_plus_GeneActivity", "foscttm"] < 0.20
    assert "cos_rel_pair_dist_median" in summ.columns


def test_mock_ag2_cache_invalidation_corrupt_recovery_and_worker_cancellation(tmp_path) -> None:
    """Verify mock AG2 seed/noise cache isolation, corrupt cache recovery, and fatal cancellation."""
    mock = generate_mock_multiome(n_cells=200, n_genes=100, n_peaks=40, seed=21)
    cache_dir = tmp_path / "ag2_hardening"

    p1 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        noise_std=0.02,
        seed=21,
    )
    m1 = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=p1, cache_dir=cache_dir, seed=21)
    m1.build_metacells(target_k=5, min_cells_per_metacell=10).pack_windows()
    m1.predict(show_progress=False)
    assert p1.api_calls_made > 0

    # Changing seed or noise_std in the same cache_dir must NOT reuse stale predictions.
    p2 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        noise_std=0.10,
        seed=21,
    )
    m2 = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=p2, cache_dir=cache_dir, seed=21)
    m2.build_metacells(target_k=5, min_cells_per_metacell=10).pack_windows()
    m2.predict(show_progress=False)
    assert p2.api_calls_made == p1.api_calls_made
    assert p2.cache_hits == 0

    # Corrupting cached .npz files triggers graceful warning + recomputation.
    npz_files = sorted(cache_dir.glob("*.npz"))
    assert len(npz_files) > 0
    for fpath in npz_files:
        fpath.write_bytes(b"corrupt_not_a_zip")
    p3 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        noise_std=0.02,
        seed=21,
    )
    m3 = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=p3, cache_dir=cache_dir, seed=21)
    m3.build_metacells(target_k=5, min_cells_per_metacell=10).pack_windows()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m3.predict(show_progress=False)
    assert p3.api_calls_made >= 1
    assert any("Corrupt or mismatched cache" in str(w.message) for w in caught)

    # Fatal worker error cancels queued tasks in ThreadPoolExecutor.
    call_counter = {"n": 0}

    class FailingMockPredictor(MockAlphaGenome2Predictor):
        def _predict_window_track(self, interval, conditioning_adata, condition_name):
            call_counter["n"] += 1
            raise RuntimeError("Fatal auth error")

    p_fail = FailingMockPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seed=21,
    )
    m_fail = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=p_fail, seed=21)
    m_fail.build_metacells(target_k=8, min_cells_per_metacell=8).pack_windows()
    planned = int(m_fail.budget_summary()["total_api_calls"])
    with pytest.raises(RuntimeError, match="Fatal auth error"):
        m_fail.predict(show_progress=False, max_workers=2)
    assert call_counter["n"] < planned


def test_budget_summary_non_mutation_scalar_peaks_chrm_and_validation() -> None:
    """Verify budget_summary non-mutation, scalar parse_peaks, chrM rejection, & guards."""
    # Scalar coordinate string parses without FileNotFoundError.
    single = parse_peaks("chr1:100-200")
    assert len(single) == 1
    assert single.iloc[0]["chrom"] == "chr1"
    assert int(single.iloc[0]["start"]) == 100
    assert int(single.iloc[0]["end"]) == 200

    # chrM peak is explicitly rejected by window packing rather than producing unclamped windows.
    mito_df = parse_peaks("chrM:100-500")
    with pytest.raises(ValueError, match="chrM"):
        pack_peaks_into_intervals(mito_df, window_length=dna_client.SEQUENCE_LENGTH_1MB)

    # budget_summary() does not mutate model.windows when windows is None.
    mock = generate_mock_multiome(n_cells=160, n_genes=80, n_peaks=30, seed=22)
    model = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, seed=22)
    model.build_metacells(target_k=4, min_cells_per_metacell=10)
    assert model.windows is None
    summary = model.budget_summary()
    assert int(summary["n_windows"]) >= 1
    assert model.windows is None

    # propagate_to_single_cells rejects non-finite inputs and unknown metacell labels.
    from rna2atac.propagate import propagate_to_single_cells

    bad_mc = np.zeros((2, len(mock.peaks_df)), dtype=np.float32)
    bad_mc[0, 0] = np.nan
    w = np.full((mock.rna.n_obs, 2), 0.5, dtype=np.float32)
    with pytest.raises(ValueError, match="NaN or infinite"):
        propagate_to_single_cells(bad_mc, w, mock.peaks_df, mock.rna.obs, ["mc_0", "mc_1"])

    good_mc = np.ones((2, len(mock.peaks_df)), dtype=np.float32)
    with pytest.raises(ValueError, match="not present in `metacell_names`"):
        propagate_to_single_cells(
            good_mc,
            w,
            mock.peaks_df,
            mock.rna.obs,
            ["mc_0", "mc_1"],
            metacell_labels=np.array(["mc_999"] * mock.rna.n_obs),
        )

    # annotate_pbmc_cell_types assigns Unknown (not CD14_Mono) when no PBMC markers exist.
    from rna2atac.datasets import annotate_pbmc_cell_types

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ct = annotate_pbmc_cell_types(mock.rna, seed=22)
    assert any("Unknown" in str(w.message) for w in caught)
    assert set(ct.astype(str)) == {"Unknown"}


def test_round2_hardening_protocol_contigs_weights_overflow_and_nan_labels() -> None:
    """Round-2 regressions: predictor protocol, unknown contigs, weights, int32 overflow, NaN CT."""
    mock = generate_mock_multiome(n_cells=120, n_genes=60, n_peaks=30, seed=29)

    # 1. RNA2ATAC(protocol=None) honors predictor.protocol rather than predictor.default_protocol.
    pred_share = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        protocol="share_seq",
        seed=29,
    )
    model = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=pred_share, seed=29)
    assert model.protocol == "share_seq"

    # 2. Unknown contigs are rejected by default and accepted only when allow_unknown_chroms=True.
    unk_df = parse_peaks("chrUn_demo:100-500")
    with pytest.raises(ValueError, match="Unsupported chromosome"):
        pack_peaks_into_intervals(unk_df, window_length=dna_client.SEQUENCE_LENGTH_1MB)
    wins_ok = pack_peaks_into_intervals(
        unk_df, window_length=dna_client.SEQUENCE_LENGTH_1MB, allow_unknown_chroms=True
    )
    assert len(wins_ok) == 1

    # 3. propagate_to_single_cells rejects negative weights and zero-sum rows.
    from rna2atac.propagate import propagate_to_single_cells

    mc_mat = np.ones((2, len(mock.peaks_df)), dtype=np.float32)
    neg_w = np.full((mock.rna.n_obs, 2), 0.5, dtype=np.float32)
    neg_w[0, 0] = -0.2
    with pytest.raises(ValueError, match="negative"):
        propagate_to_single_cells(mc_mat, neg_w, mock.peaks_df, mock.rna.obs, ["mc_0", "mc_1"])

    zero_w = np.full((mock.rna.n_obs, 2), 0.5, dtype=np.float32)
    zero_w[0, :] = 0.0
    with pytest.raises(ValueError, match="zero-sum"):
        propagate_to_single_cells(mc_mat, zero_w, mock.peaks_df, mock.rna.obs, ["mc_0", "mc_1"])

    # 4. Duplicate gene summation checks int32 overflow safely in int64.
    import scipy.sparse as sp

    overflow_rna = mock.rna[:10, :10].copy()
    x_ov = overflow_rna.X.toarray().astype(np.int64)
    x_ov[0, 0] = 2_000_000_000
    x_ov[0, 1] = 2_000_000_000
    overflow_rna.X = sp.csr_matrix(x_ov)
    vnames = list(overflow_rna.var_names)
    vnames[1] = vnames[0] + ".2"
    overflow_rna.var_names = vnames
    with pytest.raises(ValueError, match="int32 maximum"):
        prepare_rna_anndata(overflow_rna, n_pcs=3, n_neighbors=3)

    # 5. Singleton batch in denoise_atac_wknn keeps identity transition AND full multi-dim LSI.
    atac_sb = mock.atac[:21].copy()
    atac_sb.obs["batch"] = ["B1"] * 20 + ["B_single"]
    with warnings.catch_warnings(record=True) as caught_dn:
        warnings.simplefilter("always")
        dn = rna2atac.denoise_atac_wknn(atac_sb, batch_key="batch", k=5, n_steps=1, seed=29)
    assert dn.shape == atac_sb.shape
    assert dn.obsm["X_atac_lsi"].shape[1] > 1
    assert np.all(dn.obsm["X_atac_lsi"][-1] == 0.0)
    assert any("singleton batch" in str(w.message) for w in caught_dn)

    # 5b. propagate_to_single_cells cleanly rejects empty 0-cell input.
    with pytest.raises(ValueError, match="at least 1 cell"):
        propagate_to_single_cells(
            mc_mat,
            np.zeros((0, 2), dtype=np.float32),
            mock.peaks_df,
            mock.rna.obs.iloc[:0],
            ["mc_0", "mc_1"],
        )

    # 6. Partial NaN cell types are excluded from evaluate_cross_modal_embedding (no 'nan' class).
    rng = np.random.default_rng(29)
    emb = rng.normal(size=(40, 6))
    ct_partial = np.array(["A"] * 18 + ["B"] * 18 + [np.nan] * 4, dtype=object)
    res_cm = evaluate_cross_modal_embedding(emb, emb, cell_types=ct_partial)
    assert res_cm.per_cell_type_metrics is not None
    assert "nan" not in set(res_cm.per_cell_type_metrics.index.astype(str))
    assert set(res_cm.per_cell_type_metrics.index.astype(str)) == {"A", "B"}
