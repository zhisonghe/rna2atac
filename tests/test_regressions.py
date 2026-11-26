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
    assert p2.cache_hits < p2.api_calls_made + p2.cache_hits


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
    """Major #9 regression: duplicate Ensembl IDs emit warning; <3 cells raises ValueError."""
    mock = generate_mock_multiome(n_cells=30, n_genes=20, n_peaks=10, seed=2)
    dup = mock.rna.copy()
    names = list(dup.var_names)
    names[1] = names[0] + ".5"  # versioned duplicate of gene 0
    dup.var_names = names
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prep = prepare_rna_anndata(dup, n_pcs=5, n_neighbors=5)
    assert any("duplicate Ensembl" in str(w.message) for w in caught)
    assert prep.raw_counts_adata.n_vars == mock.rna.n_vars - 1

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
