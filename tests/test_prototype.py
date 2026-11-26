"""Unit and integration tests for the RNA-to-ATAC AlphaGenome 2 prototype."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from alphagenome.models.v2 import dna_client, gene_counts_condition

import rna2atac
from rna2atac.ag2_client import MockAlphaGenome2Predictor, select_sc_atac_track_indices
from rna2atac.intervals import pack_peaks_into_intervals, parse_peaks
from rna2atac.metacells import build_metacells
from rna2atac.mock_data import generate_mock_multiome
from rna2atac.prep import prepare_rna_anndata


def test_parse_and_greedy_pack_peaks_covers_all_once() -> None:
    peak_strs = [
        "chr1:100000-100500",
        "chr1:350000-350600",
        "chr1:1800000-1800700",
        "chr2-500000-500500",
    ]
    df = parse_peaks(peak_strs)
    assert list(df.columns[:4]) == ["peak_id", "chrom", "start", "end"]

    windows = pack_peaks_into_intervals(
        df, window_length=dna_client.SEQUENCE_LENGTH_1MB, edge_margin=32_768
    )
    assert len(windows) == 3

    seen: list[int] = []
    for w in windows:
        assert w.interval.width == dna_client.SEQUENCE_LENGTH_1MB
        for p_idx in w.peak_indices:
            row = df.iloc[p_idx]
            assert row["chrom"] == w.interval.chromosome
            assert row["start"] >= w.interval.start
            assert row["end"] <= w.interval.end
            seen.append(p_idx)
    assert sorted(seen) == list(range(len(df)))


def test_protocol_channel_selection_matches_live_ag2_channels() -> None:
    meta = pd.DataFrame(MockAlphaGenome2Predictor.MOCK_PROTOCOLS)
    assert list(select_sc_atac_track_indices(meta, "easy_sci_atac")) == [0]
    assert list(select_sc_atac_track_indices(meta, "share_seq")) == [1]
    assert list(select_sc_atac_track_indices(meta, "10x_scatac_bowtie2")) == [2]
    assert list(select_sc_atac_track_indices(meta, "10x_scatac")) == [3]
    assert list(select_sc_atac_track_indices(meta, "10x_scatac_cellranger")) == [3]
    assert list(select_sc_atac_track_indices(meta, "10x_scatac_all")) == [2, 3]
    assert list(select_sc_atac_track_indices(meta, "sci_atac")) == [4]
    assert list(select_sc_atac_track_indices(meta, "mean_all")) == [0, 1, 2, 3, 4]


def test_metacell_conditioning_validates_with_real_ag2_proto() -> None:
    mock = generate_mock_multiome(n_cells=400, n_genes=150, n_peaks=60, seed=7)
    prepared = prepare_rna_anndata(mock.rna, random_state=7)
    mc = build_metacells(
        prepared.analysis_adata,
        prepared.raw_counts_adata,
        target_k=8,
        max_cells_per_metacell=64,
        min_cells_per_metacell=10,
        weight_method="knn_diffusion",
        seed=7,
    )
    assert len(mc.metacell_names) >= 4
    row_sums = np.asarray(mc.weights.sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    for _, sub in mc.conditioning_adatas.items():
        assert 1 <= sub.n_obs <= 64
        proto = gene_counts_condition.from_anndata(sub)
        assert len(proto.cells) == sub.n_obs


def test_notebook_api_caching_protocol_switching_and_repropagation(tmp_path) -> None:
    mock = generate_mock_multiome(n_cells=450, n_genes=200, n_peaks=90, seed=11)
    cache_dir = tmp_path / "ag2_cache"

    # Run 1: populate multi-channel cache via notebook-first RNA2ATAC class
    pred1 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        protocol="10x_scatac",
        cache_dir=cache_dir,
        seed=11,
    )
    model = rna2atac.RNA2ATAC(
        mock.rna,
        mock.peaks_df,
        predictor=pred1,
        protocol="10x_scatac",
        cache_dir=cache_dir,
        seed=11,
    )
    model.build_metacells(target_k=10, weight_method="knn_diffusion", top_m=4)
    model.pack_windows()

    budget = model.budget_summary()
    assert budget["n_peaks"] == 90
    assert len(model.metacell_summary()) == budget["n_metacells"]

    pred_10x = model.predict(show_progress=False)
    assert pred1.api_calls_made == int(budget["total_api_calls"])
    assert pred1.cache_hits == 0
    assert len(model.track_metadata()) == 5
    assert (cache_dir / "sc_atac_track_metadata.csv").exists()

    # Instant protocol switching in memory -> 0 extra API calls!
    pred_share = model.select_protocol("share_seq")
    assert pred1.api_calls_made == int(budget["total_api_calls"])
    assert float(pred_share.X.mean()) < float(pred_10x.X.mean())

    # Fresh model instance hitting disk cache for a DIFFERENT protocol -> STILL 0 API calls!
    pred2 = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        protocol="10x_scatac_all",
        cache_dir=cache_dir,
        seed=11,
    )
    model2 = rna2atac.RNA2ATAC(
        mock.rna,
        mock.peaks_df,
        predictor=pred2,
        protocol="10x_scatac_all",
        cache_dir=cache_dir,
        seed=11,
    )
    model2.build_metacells(target_k=10, weight_method="knn_diffusion", top_m=4)
    model2.pack_windows()
    model2.predict(show_progress=False)
    assert pred2.api_calls_made == 0
    assert pred2.cache_hits == int(budget["total_api_calls"])

    # Compare all 4 soft-weight schemes with zero extra API calls
    comp = model.compare_weight_methods(mock.atac, top_m=4)
    assert list(comp.index) == ["hard", "knn_diffusion", "gmm", "topk_rbf"]
    for method in comp.index:
        assert comp.loc[method, "metacell_peak_pearson_mean"] > 0.65
        assert comp.loc[method, "metacell_peak_pearson_distal"] > 0.80
        assert comp.loc[method, "cell_peak_pearson_distal"] > 0.4
        assert comp.loc[method, "cell_type_top1_retrieval_acc"] >= 0.9


def test_non_integer_counts_rejected() -> None:
    mock = generate_mock_multiome(n_cells=60, n_genes=50, n_peaks=20, seed=1)
    bad = mock.rna.copy()
    bad.X = bad.X.astype(np.float32) * 0.37
    with pytest.raises(ValueError, match="raw integer UMI counts"):
        prepare_rna_anndata(bad)
