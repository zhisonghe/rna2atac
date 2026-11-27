"""Tests for the Sequoia Part 1 chromatin accessibility backend on mock data."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import rna2atac
from rna2atac.ag2_client import MockAlphaGenome2Predictor
from rna2atac.cli import build_parser
from rna2atac.mock_data import generate_mock_multiome
from rna2atac.pipeline import run_rna2atac_pipeline
from rna2atac.sequoia_client import (
    MockSequoiaAccessibilityModel,
    MockSequoiaATACPredictor,
    SequoiaATACPredictor,
    SequoiaModelBundle,
    extract_peak_one_hot_windows,
    extract_sequoia_tf_expression,
    load_sequoia_peak_embeddings,
    write_mock_genome_fasta,
)


def test_sequoia_metacell_workflow_and_integration_benchmark(tmp_path) -> None:
    """Sequoia drops straight into RNA2ATAC without requiring 1-Mb window packing."""
    mock = generate_mock_multiome(n_cells=300, n_genes=150, n_peaks=60, seed=11)
    cache_dir = tmp_path / "sequoia_cache"

    # Populate gene genomic intervals so GeneActivity baseline runs alongside Sequoia.
    peaks_by_prog = {p: mock.peaks_df.iloc[p::5].reset_index(drop=True) for p in range(5)}
    gene_intervals = []
    for g in range(mock.rna.n_vars):
        prog = min(4, g // 15)
        p_df = peaks_by_prog[prog]
        row = p_df.iloc[g % len(p_df)]
        gene_intervals.append(f"{row['chrom']}:{int(row['start'])}-{int(row['end']) + 1000}")
    mock.rna.var["interval"] = gene_intervals

    predictor = MockSequoiaATACPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=mock.rna,
        cache_dir=cache_dir,
        seed=11,
    )
    model = rna2atac.RNA2ATAC(
        mock.rna,
        mock.peaks_df,
        predictor=predictor,
        cache_dir=cache_dir,
        seed=11,
    )
    assert model.backend_name == "sequoia"
    assert model.protocol == "sequoia"
    assert "backend='sequoia'" in repr(model)

    model.build_metacells(target_k=8, min_cells_per_metacell=10, weight_method="knn_diffusion")
    budget = model.budget_summary()
    assert budget["backend"] == "sequoia"
    assert int(budget["total_api_calls"]) == 0
    assert int(budget["n_peaks"]) == len(mock.peaks_df)

    # Notice: no `.pack_windows()` needed for Sequoia.
    pred_atac = model.predict(show_progress=False)
    assert pred_atac.shape == mock.atac.shape
    assert model.windows is None
    assert predictor.api_calls_made == 1
    assert predictor.cache_hits == 0

    metrics = model.evaluate(mock.atac)
    assert metrics["cell_peak_pearson_mean"] > 0.35
    assert metrics["metacell_peak_pearson_mean"] > 0.60
    assert metrics["metacell_peak_pearson_distal"] > 0.75
    assert metrics["cell_type_top1_retrieval_acc"] >= 0.80

    # Zero-call repropagation & weight comparison work identically to AG2.
    cmp_df = model.compare_weight_methods(mock.atac, methods=("hard", "knn_diffusion", "gmm"))
    assert set(cmp_df.index) == {"hard", "knn_diffusion", "gmm"}
    assert predictor.api_calls_made == 1

    # Unpaired cross-modal integration benchmark works seamlessly with Sequoia predictions.
    atac_den = rna2atac.denoise_atac_wknn(
        mock.atac, k=20, n_steps=2, kernel="gaussian", n_lsi=12, seed=11
    )
    summary, _ = model.benchmark_integration(atac_den, n_components=10)
    assert summary.loc["AG2_MNN_on_ATAC_emb", "foscttm"] < 0.25
    assert summary.loc["AG2_MNN_on_ATAC_emb", "label_transfer_acc_rna2atac"] > 0.75


def test_sequoia_direct_single_cell_and_tf_knn_smoothing(tmp_path) -> None:
    """Sequoia supports native single-cell inference (with optional TF-kNN smoothing)."""
    mock = generate_mock_multiome(n_cells=250, n_genes=150, n_peaks=50, seed=12)
    cache_dir = tmp_path / "sc_cache"

    # Populate gene genomic intervals so GeneActivity baseline runs alongside Sequoia.
    peaks_by_prog = {p: mock.peaks_df.iloc[p::5].reset_index(drop=True) for p in range(5)}
    gene_intervals = []
    for g in range(mock.rna.n_vars):
        prog = min(4, g // 15)
        p_df = peaks_by_prog[prog]
        row = p_df.iloc[g % len(p_df)]
        gene_intervals.append(f"{row['chrom']}:{int(row['start'])}-{int(row['end']) + 1000}")
    mock.rna.var["interval"] = gene_intervals

    predictor = MockSequoiaATACPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=mock.rna,
        cache_dir=cache_dir,
        seed=12,
    )
    model = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=predictor, cache_dir=cache_dir, seed=12
    )

    pred_sc_raw = model.predict(direct_single_cell=True, smooth_tf_knn=False, show_progress=False)
    assert pred_sc_raw.shape == mock.atac.shape
    assert pred_sc_raw.uns["rna2atac"]["weight_method"] == "direct_single_cell"
    assert pred_sc_raw.uns["rna2atac"]["smooth_tf_knn"] is False

    pred_sc_smooth = model.predict(
        direct_single_cell=True,
        smooth_tf_knn=True,
        smooth_tf_steps=2,
        show_progress=False,
    )
    assert pred_sc_smooth.uns["rna2atac"]["smooth_tf_knn"] is True

    m_raw = model.evaluate(mock.atac, pred_atac=pred_sc_raw)
    m_smooth = model.evaluate(mock.atac, pred_atac=pred_sc_smooth)
    assert m_raw["cell_peak_pearson_mean"] > 0.35
    assert m_smooth["cell_peak_pearson_mean"] > 0.35
    assert m_smooth["cell_type_top1_retrieval_acc"] >= 0.80
    assert not np.allclose(pred_sc_raw.X, pred_sc_smooth.X)

    # AG2 predictor cleanly rejects direct_single_cell=True.
    ag2_pred = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seed=12,
    )
    ag2_model = rna2atac.RNA2ATAC(mock.rna, mock.peaks_df, predictor=ag2_pred, seed=12)
    with pytest.raises(TypeError, match="direct_single_cell"):
        ag2_model.predict(direct_single_cell=True, show_progress=False)


def test_sequoia_accepts_gene_symbol_only_anndata_and_handles_missing_tfs() -> None:
    """Sequoia does not require Ensembl IDs and handles case-insensitive / partial TF matches."""
    mock = generate_mock_multiome(n_cells=180, n_genes=120, n_peaks=40, seed=13)
    symbol_rna = mock.rna.copy()
    # Replace Ensembl var_names with plain gene symbols (lowercase for case-insensitivity check).
    symbol_rna.var_names = [s.lower() for s in symbol_rna.var["gene_symbol"].astype(str)]
    symbol_rna.var = pd.DataFrame(index=symbol_rna.var_names)

    # AG2 (default) rejects gene-symbol-only AnnData.
    with pytest.raises(ValueError, match="Ensembl gene IDs"):
        rna2atac.RNA2ATAC(symbol_rna, mock.peaks_df)

    # Sequoia accepts gene-symbol-only AnnData and warns cleanly on missing TFs.
    tf_list_with_missing = [f"MOCKG{i:03d}" for i in range(75)] + ["NONEXISTENT_TF"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tf_mat, missing = extract_sequoia_tf_expression(symbol_rna, tf_list_with_missing)
    assert missing == ["NONEXISTENT_TF"]
    assert tf_mat.shape == (symbol_rna.n_obs, len(tf_list_with_missing))
    assert np.all(tf_mat[:, -1] == 0.0)
    assert any("NONEXISTENT_TF" in str(w.message) for w in caught)

    # Zero TF overlap raises ValueError.
    with pytest.raises(ValueError, match="None of the"):
        extract_sequoia_tf_expression(symbol_rna, ["NO_MATCH_1", "NO_MATCH_2"])

    pred = MockSequoiaATACPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=symbol_rna,
        seed=13,
    )
    model = rna2atac.RNA2ATAC(symbol_rna, mock.peaks_df, predictor=pred, seed=13)
    out = model.build_metacells(target_k=6, min_cells_per_metacell=10).predict(show_progress=False)
    assert out.shape == mock.atac.shape


def test_sequoia_fasta_on_the_fly_sequence_backbone(tmp_path) -> None:
    """Exercise real pyfaidx FASTA window fetching + one-hot encoding + on-the-fly backbone."""
    mock = generate_mock_multiome(n_cells=220, n_genes=120, n_peaks=45, seed=14)
    # Shift synthetic peak coordinates to compact loci (< 100 kb) for a fast test FASTA.
    compact_peaks = mock.peaks_df.copy()
    compact_peaks["start"] = [1_000 + (i // 3) * 1_200 for i in range(len(compact_peaks))]
    compact_peaks["end"] = compact_peaks["start"] + 500
    compact_peaks["peak_id"] = [
        f"{r['chrom']}:{int(r['start'])}-{int(r['end'])}" for _, r in compact_peaks.iterrows()
    ]
    compact_atac = mock.atac.copy()
    compact_atac.var = compact_peaks.set_index("peak_id", drop=False)
    compact_atac.var["constitutive_baseline"] = mock.atac.var["constitutive_baseline"].to_numpy()

    fasta_path = write_mock_genome_fasta(
        compact_peaks,
        tmp_path / "mock_hg38.fa",
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seq_len=256,
        seed=14,
    )

    one_hot = extract_peak_one_hot_windows(compact_peaks, fasta_path, seq_len=256)
    assert one_hot.shape == (len(compact_peaks), 256, 4)
    assert one_hot.dtype == np.uint8
    assert np.all(one_hot.sum(axis=2) <= 1)

    pred = MockSequoiaATACPredictor(
        peaks_df=compact_peaks,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=mock.rna,
        genome_fasta=fasta_path,
        seq_len=256,
        noise_std=0.01,
        seed=14,
    )
    model = rna2atac.RNA2ATAC(mock.rna, compact_peaks, predictor=pred, seed=14)
    model.build_metacells(target_k=6, min_cells_per_metacell=10)
    out = model.predict(show_progress=False)
    assert out.shape == compact_atac.shape
    metrics = model.evaluate(compact_atac)
    assert metrics["metacell_peak_pearson_mean"] > 0.50
    assert metrics["cell_type_top1_retrieval_acc"] >= 0.80


def test_sequoia_npz_embeddings_motifs_and_joint_model_adapter(tmp_path) -> None:
    """Exercise .npz peak embeddings, standardization, tf_binding motifs, and JointModel adapter."""
    mock = generate_mock_multiome(n_cells=180, n_genes=120, n_peaks=35, seed=16)
    tf_names = [f"MOCKG{i:03d}" for i in range(75)]
    n_programs = mock.tf_to_peak_weights.shape[0]
    n_peaks = len(mock.peaks_df)

    # Save shuffled Sequoia-format peak embeddings .npz and motif .npz.
    perm = np.random.default_rng(16).permutation(n_peaks)
    coord_ids = np.array(
        [f"{r['chrom']}:{int(r['start'])}-{int(r['end'])}" for _, r in mock.peaks_df.iterrows()]
    )
    raw_emb = np.hstack(
        [
            mock.tf_to_peak_weights.T,
            mock.atac.var["constitutive_baseline"].to_numpy()[:, None],
        ]
    ).astype(np.float32)
    emb_path = tmp_path / "peak_embeddings.npz"
    np.savez(emb_path, ids=coord_ids[perm], embeddings=raw_emb[perm])

    loaded_emb = load_sequoia_peak_embeddings(emb_path, mock.peaks_df, standardize=False)
    np.testing.assert_allclose(loaded_emb, raw_emb)
    std_emb = load_sequoia_peak_embeddings(emb_path, mock.peaks_df, standardize=True)
    assert np.allclose(std_emb.mean(axis=0), 0.0, atol=1e-5)

    n_motifs = 12
    motif_mat = (
        np.random.default_rng(16).uniform(0.0, 2.0, size=(n_peaks, n_motifs)).astype(np.float32)
    )
    motifs_path = tmp_path / "motifs.npz"
    np.savez(
        motifs_path,
        peaks=coord_ids[perm],
        motifs=np.array([f"M{i:02d}" for i in range(n_motifs)]),
        M=motif_mat[perm],
    )

    tf_to_program = np.zeros((len(tf_names), n_programs), dtype=np.float32)
    for p in range(n_programs):
        tf_to_program[p * 15 : (p + 1) * 15, p] = 1.0 / 15.0
    motif_weights = np.random.default_rng(16).normal(0.0, 0.1, size=(n_motifs, len(tf_names)))

    acc_mod = MockSequoiaAccessibilityModel(
        tf_to_program,
        n_peaks=n_peaks,
        has_backbone=False,
        needs_motifs=True,
        motif_weights=motif_weights,
        seed=16,
    )
    tf_train, _ = extract_sequoia_tf_expression(mock.rna, tf_names)
    fake_joint_model = SimpleNamespace(
        accessibility=acc_mod,
        tf_mean=tf_train.mean(axis=0).astype(np.float32),
        tf_std=np.clip(tf_train.std(axis=0), 1e-2, None).astype(np.float32),
        d=SimpleNamespace(tf_names=tf_names),
        expression=SimpleNamespace(acc_log_lib_reference=np.float32(acc_mod.log_n_peaks)),
        data=SimpleNamespace(sequence=None),
        covariate_names=["donor_A", "donor_B"],
        options={"fusion": "film", "accessibility_tf_binding": True},
    )

    bundle = SequoiaModelBundle.from_joint_model(fake_joint_model)
    assert bundle.n_covariates == 2
    assert len(bundle.tf_names) == len(tf_names)

    # Missing motifs raises descriptive ValueError when needs_motifs=True.
    pred_no_motifs = SequoiaATACPredictor(model=fake_joint_model, peak_embeddings=emb_path)
    with pytest.raises(ValueError, match="needs_motifs=True"):
        pred_no_motifs.predict_cells(mock.rna, mock.peaks_df, show_progress=False)

    # With motifs .npz + covariates, prediction succeeds cleanly.
    # Note: MockSequoiaAccessibilityModel expects cell_emb width == len(tf_names), so test
    # covariate_names=[] for the forward pass.
    fake_joint_model.covariate_names = []
    pred_with_motifs = SequoiaATACPredictor(
        model=fake_joint_model,
        peak_embeddings=emb_path,
        motifs=motifs_path,
    )
    out = pred_with_motifs.predict_cells(mock.rna, mock.peaks_df, show_progress=False)
    assert out.shape == mock.atac.shape
    assert np.all(np.isfinite(out.X))


def test_sequoia_and_ag2_share_cache_dir_without_collision(tmp_path) -> None:
    """Sequoia and AG2 caches in the same directory stay isolated and hit 100% on replay."""
    mock = generate_mock_multiome(n_cells=200, n_genes=120, n_peaks=40, seed=17)
    shared_cache = tmp_path / "shared"

    ag2_pred = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=shared_cache,
        seed=17,
    )
    ag2_model = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=ag2_pred, cache_dir=shared_cache, seed=17
    )
    ag2_out = ag2_model.build_metacells(target_k=5, min_cells_per_metacell=10).predict(
        show_progress=False
    )

    sq_pred1 = MockSequoiaATACPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=mock.rna,
        cache_dir=shared_cache,
        seed=17,
    )
    sq_model1 = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=sq_pred1, cache_dir=shared_cache, seed=17
    )
    sq_out1 = sq_model1.build_metacells(target_k=5, min_cells_per_metacell=10).predict(
        show_progress=False
    )
    assert sq_pred1.api_calls_made == 1
    assert sq_pred1.cache_hits == 0
    assert list(shared_cache.glob("sc_atac_track_metadata*.csv"))
    assert (shared_cache / "sequoia_track_metadata.csv").exists()

    # Replay hits 100% cache with bit-identical output.
    sq_pred2 = MockSequoiaATACPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=mock.rna,
        cache_dir=shared_cache,
        seed=17,
    )
    sq_model2 = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=sq_pred2, cache_dir=shared_cache, seed=17
    )
    sq_out2 = sq_model2.build_metacells(target_k=5, min_cells_per_metacell=10).predict(
        show_progress=False
    )
    assert sq_pred2.api_calls_made == 0
    assert sq_pred2.cache_hits == 1
    np.testing.assert_array_equal(sq_out1.X, sq_out2.X)
    assert not np.allclose(ag2_out.X, sq_out1.X)

    # Switching metacell_tf_agg misses cache instead of returning stale mean_log1p predictions.
    sq_pb = MockSequoiaATACPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=mock.rna,
        metacell_tf_agg="pseudobulk",
        cache_dir=shared_cache,
        seed=17,
    )
    sq_model_pb = rna2atac.RNA2ATAC(
        mock.rna, mock.peaks_df, predictor=sq_pb, cache_dir=shared_cache, seed=17
    )
    sq_model_pb.build_metacells(target_k=5, min_cells_per_metacell=10).predict(show_progress=False)
    assert sq_pb.api_calls_made == 1
    assert sq_pb.cache_hits == 0


def test_sequoia_pipeline_cli_and_missing_torch_error(tmp_path) -> None:
    """Verify functional pipeline, CLI mock-demo --backend sequoia, and helpful ImportError."""
    mock = generate_mock_multiome(n_cells=180, n_genes=120, n_peaks=40, seed=18)
    pred = MockSequoiaATACPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        rna_for_stats=mock.rna,
        seed=18,
    )
    pipe_res = run_rna2atac_pipeline(
        mock.rna,
        mock.peaks_df,
        predictor=pred,
        target_k=6,
        min_cells_per_metacell=10,
        show_progress=False,
        seed=18,
    )
    assert pipe_res.pred_atac is not None
    assert pipe_res.pred_atac.shape == mock.atac.shape
    assert pipe_res.windows == []
    assert pipe_res.budget["total_api_calls"] == 0

    # CLI mock-demo --backend sequoia runs end-to-end and saves .h5ad.
    out_h5ad = tmp_path / "sequoia_mock.h5ad"
    parser = build_parser()
    args = parser.parse_args(
        [
            "mock-demo",
            "--backend",
            "sequoia",
            "--n-cells",
            "180",
            "--n-genes",
            "120",
            "--n-peaks",
            "40",
            "--target-k",
            "6",
            "--min-cells-per-metacell",
            "10",
            "--output",
            str(out_h5ad),
        ]
    )
    args.func(args)
    saved = ad.read_h5ad(out_h5ad)
    assert saved.shape == (180, 40)

    # Checkpoint loading raises a helpful ImportError (or FileNotFoundError if torch+sequoia installed).
    ckpt_pred = SequoiaATACPredictor(checkpoint_path=tmp_path / "nonexistent_model.pt")
    with pytest.raises((ImportError, FileNotFoundError)):
        ckpt_pred._ensure_bundle()


def test_sequoia_cache_invalidates_on_weights_embeddings_and_rejects_pickle(tmp_path) -> None:
    """Sequoia cache keys must hash weights, peak embeddings, and motifs, and reject pickled npz."""
    mock = generate_mock_multiome(n_cells=160, n_genes=120, n_peaks=35, seed=27)
    tf_names = [f"MOCKG{i:03d}" for i in range(75)]
    n_programs = mock.tf_to_peak_weights.shape[0]
    n_peaks = len(mock.peaks_df)
    cache_dir = tmp_path / "sq_cache"

    coord_ids = np.array(
        [f"{r['chrom']}:{int(r['start'])}-{int(r['end'])}" for _, r in mock.peaks_df.iterrows()],
        dtype=str,
    )
    raw_emb = np.hstack(
        [
            mock.tf_to_peak_weights.T,
            mock.atac.var["constitutive_baseline"].to_numpy()[:, None],
        ]
    ).astype(np.float32)

    # Pickled object array in .npz must be rejected (allow_pickle=False) with migration guidance.
    pickled_emb = tmp_path / "pickled_emb.npz"
    np.savez(pickled_emb, ids=coord_ids.astype(object), embeddings=raw_emb)
    with pytest.raises(ValueError, match="astype\\(str\\)"):
        load_sequoia_peak_embeddings(pickled_emb, mock.peaks_df)

    # Safe Unicode .npz loads cleanly.
    emb1 = tmp_path / "emb1.npz"
    emb2 = tmp_path / "emb2.npz"
    np.savez(emb1, ids=coord_ids, embeddings=raw_emb)
    np.savez(emb2, ids=coord_ids, embeddings=raw_emb * 1.5 + 0.1)

    tf_to_program = np.zeros((len(tf_names), n_programs), dtype=np.float32)
    for p in range(n_programs):
        tf_to_program[p * 15 : (p + 1) * 15, p] = 1.0 / 15.0
    tf_train, _ = extract_sequoia_tf_expression(mock.rna, tf_names)

    def _make_joint(seed_w: int) -> SimpleNamespace:
        acc_mod = MockSequoiaAccessibilityModel(
            tf_to_program,
            n_peaks=n_peaks,
            has_backbone=False,
            needs_motifs=False,
            seed=seed_w,
        )
        return SimpleNamespace(
            accessibility=acc_mod,
            tf_mean=tf_train.mean(axis=0).astype(np.float32),
            tf_std=np.clip(tf_train.std(axis=0), 1e-2, None).astype(np.float32),
            d=SimpleNamespace(tf_names=tf_names),
            expression=SimpleNamespace(acc_log_lib_reference=np.float32(acc_mod.log_n_peaks)),
            data=SimpleNamespace(sequence=None),
            covariate_names=[],
            options={},
        )

    jm1 = _make_joint(seed_w=1)
    p1 = SequoiaATACPredictor(model=jm1, peak_embeddings=emb1, cache_dir=cache_dir)
    out1 = p1.predict_cells(mock.rna, mock.peaks_df, show_progress=False)
    assert p1.api_calls_made == 1 and p1.cache_hits == 0

    # Same model + different peak embeddings -> MUST miss cache!
    p2 = SequoiaATACPredictor(model=jm1, peak_embeddings=emb2, cache_dir=cache_dir)
    out2 = p2.predict_cells(mock.rna, mock.peaks_df, show_progress=False)
    assert p2.api_calls_made == 1 and p2.cache_hits == 0
    assert not np.allclose(out1.X, out2.X)

    # Different model weights + same embeddings -> MUST miss cache!
    jm2 = _make_joint(seed_w=99)
    jm2.accessibility.tf_to_program = tf_to_program * 2.0
    p3 = SequoiaATACPredictor(model=jm2, peak_embeddings=emb1, cache_dir=cache_dir)
    p3.predict_cells(mock.rna, mock.peaks_df, show_progress=False)
    assert p3.api_calls_made == 1 and p3.cache_hits == 0

    # Manual SequoiaModelBundle auto-computes fingerprint and hashes norm stats into cache key.
    acc_manual = MockSequoiaAccessibilityModel(
        tf_to_program, n_peaks=n_peaks, has_backbone=False, needs_motifs=False, seed=7
    )
    b1 = SequoiaModelBundle(
        accessibility_model=acc_manual,
        tf_names=tuple(tf_names),
        tf_mean=tf_train.mean(axis=0).astype(np.float32),
        tf_std=np.clip(tf_train.std(axis=0), 1e-2, None).astype(np.float32),
        acc_log_lib_reference=float(acc_manual.log_n_peaks),
    )
    b2 = SequoiaModelBundle(
        accessibility_model=acc_manual,
        tf_names=tuple(tf_names),
        tf_mean=(tf_train.mean(axis=0) + 0.5).astype(np.float32),
        tf_std=np.clip(tf_train.std(axis=0), 1e-2, None).astype(np.float32),
        acc_log_lib_reference=float(acc_manual.log_n_peaks),
    )
    assert b1.model_fingerprint != "custom"
    assert b1.model_fingerprint != b2.model_fingerprint

    # Even if forced to share model_fingerprint, bundle_norm_digest isolates cache entries.
    b1.model_fingerprint = "forced_same"
    b2.model_fingerprint = "forced_same"
    pm1 = SequoiaATACPredictor(model=b1, peak_embeddings=emb1, cache_dir=tmp_path / "manual_c")
    pm2 = SequoiaATACPredictor(model=b2, peak_embeddings=emb1, cache_dir=tmp_path / "manual_c")
    pm1.predict_cells(mock.rna, mock.peaks_df, show_progress=False)
    pm2.predict_cells(mock.rna, mock.peaks_df, show_progress=False)
    assert pm1.api_calls_made == 1 and pm2.api_calls_made == 1 and pm2.cache_hits == 0
