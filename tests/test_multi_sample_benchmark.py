"""Tests for generic single-/multi-sample multiome benchmarking (MuData + dual AnnData)."""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from html.parser import HTMLParser
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import rna2atac

md = pytest.importorskip("mudata")
pytest.importorskip("harmonypy")


def _make_three_sample_mock_multiome(
    seed: int = 42,
) -> tuple[ad.AnnData, ad.AnnData, rna2atac.MockMultiomeData]:
    """Build a 3-sample synthetic human multiome with realistic donor batch shifts."""
    mock = rna2atac.generate_mock_multiome(n_cells=540, n_genes=180, n_peaks=90, seed=seed)
    rng = np.random.default_rng(seed + 100)

    # Assign 3 balanced samples across cell types.
    sample_names = np.array(["S1", "S2", "S3"])
    samples = np.empty(mock.rna.n_obs, dtype=object)
    cts = mock.rna.obs["cell_type"].astype(str).to_numpy()
    for ct in np.unique(cts):
        idx = np.flatnonzero(cts == ct)
        samples[idx] = sample_names[np.arange(len(idx)) % 3]

    rna = mock.rna.copy()
    atac = mock.atac.copy()
    rna.obs["sample"] = samples
    atac.obs["sample"] = samples

    # Attach synthetic gene intervals overlapping the mock peaks so GeneActivity & Hybrid run.
    peak_starts = mock.peaks_df["start"].to_numpy(dtype=np.int64)
    peak_ends = mock.peaks_df["end"].to_numpy(dtype=np.int64)
    peak_chroms = mock.peaks_df["chrom"].astype(str).to_numpy()
    gene_intervals = []
    for g_idx in range(rna.n_vars):
        p_idx = g_idx % len(mock.peaks_df)
        g_start = max(0, int(peak_starts[p_idx]) - 1_500)
        g_end = int(peak_ends[p_idx]) + 1_500
        gene_intervals.append(f"{peak_chroms[p_idx]}:{g_start}-{g_end}")
    rna.var["interval"] = gene_intervals

    # Inject mild sample-specific multiplicative shifts (integer counts preserved).
    rna_dense = rna.X.toarray().astype(np.float64)
    atac_dense = atac.X.toarray().astype(np.float64)
    for s_idx, s_name in enumerate(sample_names):
        mask = samples == s_name
        gene_shift = rng.lognormal(mean=0.0, sigma=0.22, size=(1, rna.n_vars))
        peak_shift = rng.lognormal(mean=0.0, sigma=0.22, size=(1, atac.n_vars))
        if s_idx > 0:
            rna_dense[mask] = np.round(rna_dense[mask] * gene_shift)
            atac_dense[mask] = np.round(atac_dense[mask] * peak_shift)
    rna.X = sp.csr_matrix(rna_dense.astype(np.int32))
    atac.X = sp.csr_matrix(atac_dense.astype(np.int32))
    return rna, atac, mock


def test_load_multiome_input_mudata_h5mu_and_two_anndatas(tmp_path: Path) -> None:
    """Verify both MuData/.h5mu and two AnnData/.h5ad inputs linked via .obs_names."""
    rna, atac, _ = _make_three_sample_mock_multiome(seed=7)

    # Strip chrom/start/end from atac.var (keeping only chr:start-end in var_names)
    # and stash raw counts into `.layers["counts"]` while putting dummy log values in `.X`.
    atac_minimal = ad.AnnData(
        X=sp.csr_matrix(np.log1p(atac.X.toarray()), dtype=np.float32),
        obs=pd.DataFrame(index=atac.obs_names.copy()),
        var=pd.DataFrame(index=atac.var_names.copy()),
    )
    atac_minimal.layers["counts"] = atac.X.copy()

    rna_minimal = ad.AnnData(
        X=sp.csr_matrix(np.log1p(rna.X.toarray()), dtype=np.float32),
        obs=pd.DataFrame(index=rna.obs_names.copy()),
        var=rna.var.drop(columns=["interval"]).copy(),
    )
    rna_minimal.layers["counts"] = rna.X.copy()

    # Format 1A: In-memory MuData with metadata stored on mdata.obs (common muon pattern).
    mdata = md.MuData({"GEX": rna_minimal, "ATAC": atac_minimal})
    mdata.obs["sample"] = rna.obs["sample"].to_numpy()
    mdata.obs["cell_type"] = rna.obs["cell_type"].to_numpy()

    # Write a gene annotation TSV to test automatic `rna.var["interval"]` recovery.
    annot_rows = []
    for gid, raw_iv in zip(rna.var_names, rna.var["interval"], strict=True):
        chrom, span = str(raw_iv).split(":")
        s_str, e_str = span.split("-")
        annot_rows.append(
            {"ensembl_id": gid, "chrom": chrom, "start": int(s_str), "end": int(e_str)}
        )
    annot_path = tmp_path / "genes.tsv"
    pd.DataFrame(annot_rows).to_csv(annot_path, sep="\t", index=False)

    r1, a1 = rna2atac.load_multiome_input(
        mdata,
        rna_counts_layer="counts",
        atac_counts_layer="counts",
        sample_key="sample",
        cell_type_key="cell_type",
        gene_annotation_path=annot_path,
    )
    assert np.array_equal(r1.obs_names.to_numpy(), a1.obs_names.to_numpy())
    assert "sample" in r1.obs.columns and "sample" in a1.obs.columns
    assert "cell_type" in r1.obs.columns and "cell_type" in a1.obs.columns
    assert {"chrom", "start", "end"}.issubset(a1.var.columns)
    assert "interval" in r1.var.columns
    assert np.allclose(r1.X.toarray(), rna.X.toarray())
    assert np.allclose(a1.X.toarray(), atac.X.toarray())

    # Format 1B: On-disk .h5mu file.
    h5mu_path = tmp_path / "mock_multiome.h5mu"
    mdata.write_h5mu(h5mu_path)
    r_mu, a_mu = rna2atac.load_multiome_input(
        h5mu_path,
        rna_counts_layer="counts",
        atac_counts_layer="counts",
        sample_key="sample",
        cell_type_key="cell_type",
    )
    assert r_mu.n_obs == rna.n_obs
    assert np.array_equal(r_mu.obs_names.to_numpy(), a_mu.obs_names.to_numpy())

    # Format 2: Two separate .h5ad files with reversed ATAC cell order, linked via .obs_names.
    rna_h5ad = tmp_path / "rna.h5ad"
    atac_h5ad = tmp_path / "atac.h5ad"
    rna.write_h5ad(rna_h5ad)
    atac[::-1].copy().write_h5ad(atac_h5ad)
    r2, a2 = rna2atac.load_multiome_input(
        rna_h5ad, atac_h5ad, sample_key="sample", cell_type_key="cell_type"
    )
    assert np.array_equal(r2.obs_names.to_numpy(), a2.obs_names.to_numpy())
    assert np.array_equal(r2.obs["sample"].to_numpy(), a2.obs["sample"].to_numpy())


def test_per_sample_denoise_transition_is_strictly_block_diagonal() -> None:
    """Verify `denoise_atac_wknn(..., batch_key=...)` has zero cross-sample diffusion edges."""
    _, atac, _ = _make_three_sample_mock_multiome(seed=11)
    denoised = rna2atac.denoise_atac_wknn(
        atac, batch_key="sample", k=12, n_steps=2, kernel="gaussian", seed=11
    )
    assert denoised.uns["wknn_denoise"]["batch_key"] == "sample"
    assert denoised.uns["wknn_denoise"]["n_batches"] == 3

    trans = denoised.obsp["wknn_transition"].tocoo()
    samples = atac.obs["sample"].astype(str).to_numpy()
    assert np.all(samples[trans.row] == samples[trans.col]), (
        "Found non-zero transition edge crossing sample boundaries!"
    )


def test_multi_sample_setup1_and_setup2_end_to_end_with_mudata(tmp_path: Path) -> None:
    """Verify per-sample AG2 isolation, Setup 1, Setup 2 (2S batches), cache reuse, and saving."""
    rna, atac, mock = _make_three_sample_mock_multiome(seed=42)
    mdata = md.MuData({"rna": rna, "atac": atac})
    mdata.obs["sample"] = rna.obs["sample"].to_numpy()
    mdata.obs["cell_type"] = rna.obs["cell_type"].to_numpy()

    # Spy subclass to prove every AG2 request contains cells from strictly ONE sample.
    observed_request_samples: list[set[str]] = []

    class SampleIsolationMockPredictor(rna2atac.MockAlphaGenome2Predictor):
        def _predict_window_track(self, interval, conditioning_adata, condition_name):
            req_samples = set(conditioning_adata.obs["sample"].astype(str).unique().tolist())
            observed_request_samples.append(req_samples)
            assert len(req_samples) == 1, f"Cross-sample conditioning leakage: {req_samples}"
            return super()._predict_window_track(interval, conditioning_adata, condition_name)

    cache_dir = tmp_path / "cache_v3"
    out_dir = tmp_path / "results"
    predictor = SampleIsolationMockPredictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        seed=42,
    )

    # 1. Dry-run first: zero API calls made, per-sample budget populated.
    dry_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample", "all_independent"),
        use_encode_ccres=False,
        max_windows=4,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        include_snapatac2=True,
        include_ot=True,
        include_glue=False,
        cache_dir=cache_dir,
        dry_run=True,
        seed=42,
    )
    dry_report = rna2atac.run_multiome_benchmark(mdata, config=dry_cfg, predictor=predictor)
    assert dry_report.metadata["dry_run"] is True
    assert len(dry_report.budget_table) == 3
    assert len(observed_request_samples) == 0
    assert dry_report.metadata["planned_api_calls_total"] > 0

    # 2. Full Setup 1 + Setup 2 run (shared_atac reuses AG2 calls 100% across both setups).
    full_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample", "all_independent"),
        window_selection_mode="shared_atac",
        use_encode_ccres=False,
        max_windows=4,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        denoise_atac=True,
        denoise_k=10,
        n_components=12,
        include_snapatac2=True,
        include_ot=True,
        include_glue=False,
        cache_dir=cache_dir,
        output_dir=out_dir,
        max_workers=2,
        seed=42,
    )
    report = rna2atac.run_multiome_benchmark(mdata, config=full_cfg, predictor=predictor)

    assert report.samples == ["S1", "S2", "S3"]
    assert len(observed_request_samples) == report.metadata["total_api_calls_made"]
    assert len(observed_request_samples) > 0

    # Setup 1 assertions.
    assert report.setup1_per_sample is not None
    assert report.setup1_summary is not None
    assert set(report.setup1_per_sample["sample"].unique()) == {"S1", "S2", "S3"}
    assert "S3_Hybrid_CCA_SVD_Harmony" in report.setup1_summary.index
    assert "S2_AG2_Spectral_Harmony" in report.setup1_summary.index
    assert int(report.setup1_summary.loc["S3_Hybrid_CCA_SVD_Harmony", "n_samples"]) == 3

    # Setup 2 (2S = 6 independent batches) assertions.
    assert report.setup2_summary is not None
    assert "S3_Hybrid_CCA_SVD_Harmony" in report.setup2_summary.index
    for col in ("ilisi_batch_norm", "asw_batch", "batch_mixing_score", "scib_overall_batch"):
        assert col in report.setup2_summary.columns
    assert float(report.setup2_summary.loc["S3_Hybrid_CCA_SVD_Harmony", "n_batches"]) == 6.0
    assert float(report.setup2_summary.loc["S3_Hybrid_CCA_SVD_Harmony", "lt_acc_rna2atac"]) > 0.70

    # Saved files check (including auto-generated self-contained HTML web report).
    for fname in (
        "budget_summary.csv",
        "setup1_per_sample.csv",
        "setup1_summary.csv",
        "setup2_all_independent.csv",
        "setup2_embeddings.npz",
        "benchmark_report.html",
        "metadata.json",
    ):
        assert (out_dir / fname).exists(), f"Missing output file {fname}"

    # Verify setup2_embeddings.npz loads safely with allow_pickle=False.
    with np.load(out_dir / "setup2_embeddings.npz", allow_pickle=False) as emb_npz:
        assert "rna_cell_names" in emb_npz
        assert "atac_cell_names" in emb_npz

    assert report.html_report_path == out_dir / "benchmark_report.html"
    html_text = (out_dir / "benchmark_report.html").read_text(encoding="utf-8")

    class _TagValidator(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.imgs = 0
            self.stack: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag == "img":
                self.imgs += 1
            if tag not in {"meta", "br", "hr", "img", "input", "link"}:
                self.stack.append(tag)

        def handle_endtag(self, tag: str) -> None:
            if self.stack and self.stack[-1] == tag:
                self.stack.pop()

    validator = _TagValidator()
    validator.feed(html_text)
    assert validator.stack == [], f"Unclosed HTML tags: {validator.stack}"
    assert validator.imgs == 5, (
        "Expected 5 embedded charts (Dataset Overview, Setup 1, Setup 2, Paired WNN Pareto, UMAP), "
        f"got {validator.imgs}"
    )
    for fig_name in (
        "fig_dataset_overview.png",
        "fig_setup1_pareto.png",
        "fig_setup2_pareto.png",
        "fig_disjoint_wnn_pareto.png",
        "fig_disjoint_umaps.png",
    ):
        assert (out_dir / "figures" / fig_name).exists(), f"Missing slide figure {fig_name}"
    assert "Setup 1" in html_text and "Setup 2" in html_text
    assert "data:image/png;base64," in html_text

    # 3. Replay on the same cache_dir -> 0 new API calls!
    observed_request_samples.clear()
    replay = rna2atac.run_multiome_benchmark(mdata, config=full_cfg, predictor=predictor)
    assert replay.metadata["total_api_calls_made"] == 0
    assert replay.metadata["total_cache_hits"] == report.metadata["total_api_calls_made"]
    assert len(observed_request_samples) == 0


def test_per_sample_windows_label_free_and_cli_dry_run(tmp_path: Path) -> None:
    """Verify per_sample_for_setup1 mode, label-free execution, and CLI --h5mu --dry-run."""
    rna, atac, mock = _make_three_sample_mock_multiome(seed=99)
    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "cache_ps",
        seed=99,
    )
    cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key=None,  # Label-free mode
        setups=("per_sample",),
        window_selection_mode="per_sample_for_setup1",
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=10,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=tmp_path / "cache_ps",
        seed=99,
    )
    report = rna2atac.run_multiome_benchmark(rna, atac, config=cfg, predictor=predictor)
    assert report.setup1_summary is not None
    assert "withheld_atac_lsi_cos_mean" in report.setup1_summary.columns
    assert "withheld_rna_pca_cos_mean" in report.setup1_summary.columns

    # Label-free HTML web report generation works cleanly without cell_type labels.
    lf_html_path = report.generate_html_report(tmp_path / "label_free_report.html")
    assert lf_html_path.exists()
    lf_html = lf_html_path.read_text(encoding="utf-8")
    assert "Withheld ATAC" in lf_html and "data:image/png;base64," in lf_html

    # CLI dry-run smoke test with .h5mu input.
    h5mu_path = tmp_path / "cli_multiome.h5mu"
    mdata = md.MuData({"rna": rna, "atac": atac})
    mdata.obs["sample"] = rna.obs["sample"].to_numpy()
    mdata.write_h5mu(h5mu_path)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rna2atac.cli",
            "benchmark",
            "--h5mu",
            str(h5mu_path),
            "--sample-key",
            "sample",
            "--cell-type-key",
            "none",
            "--no-encode-ccres",
            "--max-windows",
            "3",
            "--target-k-per-sample",
            "3",
            "--min-cells-per-metacell",
            "8",
            "--cache-dir",
            str(tmp_path / "cli_cache"),
            "--output-dir",
            str(tmp_path / "cli_out"),
            "--dry-run",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "Dry run complete" in proc.stdout
    assert "S1" in proc.stdout and "S2" in proc.stdout and "S3" in proc.stdout


def test_missing_cell_types_warns_skips_and_supports_single_sample_auto_clustering(
    tmp_path: Path,
) -> None:
    """Missing cell-type labels should warn (never throw) and support single-sample clustering."""
    rna, atac, mock = _make_three_sample_mock_multiome(seed=77)
    rna_no_ct = rna.copy()
    atac_no_ct = atac.copy()
    rna_no_ct.obs = rna_no_ct.obs.drop(columns=["cell_type"])
    atac_no_ct.obs = atac_no_ct.obs.drop(columns=["cell_type"])

    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "cache_noct",
        seed=77,
    )

    # 1. Multi-sample dataset with missing "cell_type" column + auto_cluster_single_sample=True:
    #    must NOT throw, must emit warning that cell-type metrics are skipped (single-sample only),
    #    and must still finish Setup 1 & Setup 2 with label-free metrics + HTML report.
    cfg_ms = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",  # deliberately absent from .obs
        auto_cluster_single_sample=True,
        setups=("per_sample", "all_independent"),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=10,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=tmp_path / "cache_noct",
        output_dir=tmp_path / "out_ms_noct",
        seed=77,
    )
    with warnings.catch_warnings(record=True) as caught_ms:
        warnings.simplefilter("always")
        rep_ms = rna2atac.run_multiome_benchmark(
            rna_no_ct, atac_no_ct, config=cfg_ms, predictor=predictor
        )
    ms_msgs = [str(w.message) for w in caught_ms]
    assert any("skipping cell-type label-based metrics" in m for m in ms_msgs)
    assert rep_ms.metadata["cell_type_source"] == "none"
    assert rep_ms.metadata["active_cell_type_key"] is None
    assert (
        rep_ms.setup1_summary is not None and "bio_score_mean" not in rep_ms.setup1_summary.columns
    )
    assert (
        rep_ms.setup2_summary is not None
        and "withheld_atac_lsi_cos" in rep_ms.setup2_summary.columns
    )
    ms_html = (tmp_path / "out_ms_noct" / "benchmark_report.html").read_text(encoding="utf-8")
    assert "Label-Free Mode" in ms_html

    # 2. Single-sample dataset without cell-type labels + auto_cluster_single_sample=True:
    #    clusters the paired multiome first and computes full label-based metrics + HTML report.
    s1_mask = rna_no_ct.obs["sample"].astype(str).to_numpy() == "S1"
    rna_s1 = rna_no_ct[s1_mask].copy()
    atac_s1 = atac_no_ct[s1_mask].copy()
    cfg_s1 = rna2atac.BenchmarkConfig(
        sample_key=None,
        cell_type_key="cell_type",  # absent
        auto_cluster_single_sample=True,
        auto_cluster_resolution=0.6,
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=10,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=tmp_path / "cache_noct",
        output_dir=tmp_path / "out_s1_autoclust",
        seed=77,
    )
    with warnings.catch_warnings(record=True) as caught_s1:
        warnings.simplefilter("always")
        rep_s1 = rna2atac.run_multiome_benchmark(
            rna_s1, atac_s1, config=cfg_s1, predictor=predictor
        )
    s1_msgs = [str(w.message) for w in caught_s1]
    assert any("joint RNA+ATAC multiome Leiden clusters" in m for m in s1_msgs)
    assert rep_s1.metadata["cell_type_source"] == "auto_multiome_leiden"
    assert rep_s1.setup1_summary is not None
    assert "bio_score_mean" in rep_s1.setup1_summary.columns
    assert "scib_overall_mean" in rep_s1.setup1_summary.columns
    s1_html = (tmp_path / "out_s1_autoclust" / "benchmark_report.html").read_text(encoding="utf-8")
    assert "Auto-Clustered Multiome Proxy Labels" in s1_html


def test_open_ccre_dry_run_budget_and_html_report_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify open_ccre dry-run budget accounting, HTML resilience, and rcParams non-mutation."""
    import json

    import matplotlib

    rna, atac, mock = _make_three_sample_mock_multiome(seed=55)
    # Build synthetic cCRE table matching mock peaks so run_open_ccre_recovery works offline.
    ccres_df = mock.peaks_df.copy()
    ccres_df["ccre_primary"] = "dELS"
    ccres_df["ccre_class"] = "dELS"
    open_chroms = tuple(sorted(ccres_df["chrom"].astype(str).unique().tolist()))

    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "cache_open",
        seed=55,
    )

    # 1. Dry-run with run_open_ccre_recovery=True MUST include scope='open_ccre' in budget_table.
    dry_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        run_open_ccre_recovery=True,
        open_ccre_chroms=open_chroms,
        open_ccre_max_windows=2,
        cache_dir=tmp_path / "cache_open",
        dry_run=True,
        seed=55,
    )
    dry_res = rna2atac.run_multiome_benchmark(
        rna, atac, config=dry_cfg, predictor=predictor, ccres_df=ccres_df
    )
    assert "open_ccre" in set(dry_res.budget_table["scope"].tolist())
    assert dry_res.metadata["planned_api_calls_total"] == int(
        dry_res.budget_table["planned_api_calls"].sum()
    )

    # 2. HTML report survives all-NaN ranking column, pd.NA, permuted method order, & keeps rcParams.
    rc_before = dict(matplotlib.rcParams)
    from rna2atac.disjoint_benchmark import DisjointIntegrationResult
    from rna2atac.report_html import generate_benchmark_html_report

    rng = np.random.default_rng(55)
    r_names = [f"r{i}" for i in range(20)]
    a_names = [f"a{i}" for i in range(20)]
    emb_r = rng.normal(size=(20, 6))
    emb_a = rng.normal(size=(20, 6))
    perm_r = rng.permutation(20)
    perm_a = rng.permutation(20)

    s1_sum = pd.DataFrame(
        {
            "strategy": ["1_GeneSpace", "2_ATACSpace"],
            "n_samples": [1, 1],
            "bio_score_mean": [np.nan, pd.NA],
            "mixing_score_mean": [0.5, 0.6],
            "scib_overall_mean": [np.nan, np.nan],
            "scib_overall_std": [np.nan, np.nan],
        },
        index=pd.Index(["S1_GA_CCA_Harmony", "S2_AG2_SVD_Harmony"], name="method"),
    )
    s1_ps = pd.DataFrame(
        {
            "sample": ["S1", "S1"],
            "method": ["S1_GA_CCA_Harmony", "S2_AG2_SVD_Harmony"],
            "strategy": ["1_GeneSpace", "2_ATACSpace"],
            "scib_overall": [np.nan, np.nan],
        }
    )
    res_map = {
        "S1_GA_CCA_Harmony": DisjointIntegrationResult(
            "S1_GA_CCA_Harmony", "1_GeneSpace", emb_r, emb_a, r_names, a_names, {}
        ),
        "S2_AG2_SVD_Harmony": DisjointIntegrationResult(
            "S2_AG2_SVD_Harmony",
            "2_ATACSpace",
            emb_r[perm_r],
            emb_a[perm_a],
            [r_names[i] for i in perm_r],
            [a_names[i] for i in perm_a],
            {},
        ),
    }
    fake_result = rna2atac.MultiomeBenchmarkResult(
        config=dry_cfg,
        samples=["S1"],
        budget_table=dry_res.budget_table,
        setup1_per_sample=s1_ps,
        setup1_summary=s1_sum,
        setup1_results={"S1": res_map},
        rna_obs_eval=pd.DataFrame({"cell_type": ["A"] * 10 + ["B"] * 10}, index=r_names),
        atac_obs_eval=pd.DataFrame({"cell_type": ["A"] * 10 + ["B"] * 10}, index=a_names),
        metadata={"dry_run": False, "n_cells_total": 40, "n_rna_half": 20, "n_atac_half": 20},
    )
    out_html = generate_benchmark_html_report(fake_result, tmp_path / "edge.html")
    assert out_html.exists()
    html_body = out_html.read_text(encoding="utf-8")
    assert "&lt;NA&gt;" not in html_body
    assert matplotlib.rcParams["axes.spines.top"] == rc_before["axes.spines.top"]

    # 3. save() preserves metadata.json & CSVs even if HTML report rendering raises.
    def _boom(*args, **kwargs):
        raise RuntimeError("simulated plot failure")

    monkeypatch.setattr(fake_result, "generate_html_report", _boom)
    save_dir = tmp_path / "resilient_save"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fake_result.save(save_dir, generate_html=True)
    assert any("HTML report generation failed" in str(w.message) for w in caught)
    assert (save_dir / "metadata.json").exists()
    assert (save_dir / "setup1_summary.csv").exists()
    meta_loaded = json.loads((save_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta_loaded["html_report"] is None


def test_round2_zero_umi_cell_small_sample_and_html_chart_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 0-UMI cell handling, pre-API small-sample guard, stratification fallback, & chart isolation."""
    import rna2atac.report_html as report_html_mod
    from rna2atac.disjoint_benchmark import split_multiome_disjoint

    rna, atac, mock = _make_three_sample_mock_multiome(seed=61)

    # 1. predict_per_sample warns and succeeds if a cell has 0 RNA UMIs (dropped in prep).
    rna_zero = rna[:120].copy()
    x_mod = rna_zero.X.toarray()
    x_mod[0, :] = 0
    rna_zero.X = sp.csr_matrix(x_mod)
    pred = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seed=61,
    )
    with warnings.catch_warnings(record=True) as caught_z:
        warnings.simplefilter("always")
        res_z = rna2atac.predict_per_sample(
            rna_zero,
            mock.peaks_df,
            sample_key="sample",
            target_k_per_sample=3,
            min_cells_per_metacell=5,
            predictor=pred,
            seed=61,
        )
    assert res_z.pred_atac is not None
    assert res_z.pred_atac.n_obs == 119
    assert any("filtered out during preprocessing" in str(w.message) for w in caught_z)

    # 2. Undersized sample (< 10 cells per half) fails upfront BEFORE paying any API calls.
    s1_idx = np.flatnonzero(rna.obs["sample"].astype(str).to_numpy() == "S1")[:40]
    s2_idx = np.flatnonzero(rna.obs["sample"].astype(str).to_numpy() == "S2")[:10]
    keep_tiny = np.concatenate([s1_idx, s2_idx])
    pred_fresh = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        seed=61,
    )
    tiny_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=2,
        target_k_per_sample=3,
        include_snapatac2=False,
        include_ot=False,
        seed=61,
    )
    with pytest.raises(ValueError, match="Setup 1 requires >= 10 cells"):
        rna2atac.run_multiome_benchmark(
            rna[keep_tiny].copy(), atac[keep_tiny].copy(), config=tiny_cfg, predictor=pred_fresh
        )
    assert pred_fresh.api_calls_made == 0

    # 3. Extreme atac_fraction with n_test < n_classes falls back cleanly instead of crashing.
    rna_str = rna[:20].copy()
    atac_str = atac[:20].copy()
    rna_str.obs["cell_type"] = np.repeat(["C0", "C1", "C2", "C3", "C4"], 4)
    atac_str.obs["cell_type"] = rna_str.obs["cell_type"].to_numpy()
    with warnings.catch_warnings(record=True) as caught_st:
        warnings.simplefilter("always")
        sp_out = split_multiome_disjoint(
            rna_str, atac_str, atac_fraction=0.1, stratify_key="cell_type", seed=61
        )
    assert sp_out.rna_half.n_obs + sp_out.atac_half.n_obs == 20
    assert any("falling back to uniform random split" in str(w.message) for w in caught_st)

    # 4. Per-chart error isolation: one failing chart does not prevent writing the HTML report.
    monkeypatch.setattr(
        report_html_mod,
        "_render_setup1_figure",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("s1 plot boom")),
    )
    minimal_s1 = pd.DataFrame(
        {"strategy": ["1_GeneSpace"], "n_samples": [1], "withheld_atac_lsi_cos_mean": [0.5]},
        index=pd.Index(["S1_GA_CCA_Harmony"], name="method"),
    )
    minimal_ps = pd.DataFrame(
        {
            "sample": ["S1"],
            "method": ["S1_GA_CCA_Harmony"],
            "strategy": ["1_GeneSpace"],
            "withheld_atac_lsi_cos": [0.5],
        }
    )
    rep_iso = rna2atac.MultiomeBenchmarkResult(
        config=tiny_cfg,
        samples=["S1"],
        budget_table=pd.DataFrame(),
        setup1_per_sample=minimal_ps,
        setup1_summary=minimal_s1,
        metadata={"dry_run": False, "n_cells_total": 40, "n_rna_half": 20, "n_atac_half": 20},
    )
    with warnings.catch_warnings(record=True) as caught_iso:
        warnings.simplefilter("always")
        iso_path = report_html_mod.generate_benchmark_html_report(rep_iso, tmp_path / "iso.html")
    assert iso_path.exists()
    assert any("Skipping Setup 1 figure" in str(w.message) for w in caught_iso)

    # 5. Direct predict_per_sample raises KeyError on missing/misspelled sample_key.
    with pytest.raises(KeyError, match="nonexistent_sample_col"):
        rna2atac.predict_per_sample(
            rna[:40].copy(),
            mock.peaks_df,
            sample_key="nonexistent_sample_col",
            predictor=pred_fresh,
            dry_run=True,
        )

    # 6. Whitespace-padded sample IDs & external target_peaks_df work even in per_sample_for_setup1.
    rna_pad = rna.copy()
    atac_pad = atac.copy()
    rna_pad.obs["sample"] = [f" {s} " for s in rna_pad.obs["sample"].astype(str)]
    atac_pad.obs["sample"] = [f" {s} " for s in atac_pad.obs["sample"].astype(str)]
    ext_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        setups=("per_sample",),
        window_selection_mode="per_sample_for_setup1",
        use_encode_ccres=False,
        max_windows=2,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        include_snapatac2=False,
        include_ot=False,
        dry_run=True,
        seed=61,
    )
    ext_res = rna2atac.run_multiome_benchmark(
        rna_pad,
        atac_pad,
        config=ext_cfg,
        predictor=pred_fresh,
        target_peaks_df=mock.peaks_df.iloc[:20].copy(),
    )
    assert ext_res.samples == ["S1", "S2", "S3"]
    assert set(ext_res.budget_table["scope"].tolist()) == {"shared_windows"}
    assert set(ext_res.budget_table["n_peaks"].tolist()) == {20}


def test_unbiased_paired_wnn_cluster_evaluation(tmp_path: Path) -> None:
    """Verify paired multiome WNN cluster evaluation runs alongside provided cell-type labels."""
    rna, atac, mock = _make_three_sample_mock_multiome(seed=51)

    # 1. Direct cluster_paired_multiome_wnn (single-sample and multi-sample Harmony-aligned).
    s1_mask = rna.obs["sample"].astype(str).to_numpy() == "S1"
    wnn_single, be_single = rna2atac.cluster_paired_multiome_wnn(
        rna[s1_mask], atac[s1_mask], sample_key=None, modality="wnn", resolution=0.6, seed=51
    )
    assert len(wnn_single) == int(s1_mask.sum())
    assert len(np.unique(wnn_single)) >= 2
    assert be_single in {"muon_wnn", "joint_concat_fallback"}

    wnn_multi, be_multi = rna2atac.cluster_paired_multiome_wnn(
        rna, atac, sample_key="sample", modality="wnn", resolution=0.6, seed=51
    )
    assert len(wnn_multi) == rna.n_obs
    assert len(np.unique(wnn_multi)) >= 2
    assert be_multi in {"muon_wnn_harmony", "joint_concat_fallback"}

    # 2. Full benchmark with evaluate_wnn_clusters=True produces BOTH provided and WNN tables + HTML.
    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "cache_wnn",
        seed=51,
    )
    out_dir = tmp_path / "out_wnn"
    cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        evaluate_wnn_clusters=True,
        wnn_cluster_resolution=0.6,
        setups=("per_sample", "all_independent"),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=10,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=tmp_path / "cache_wnn",
        output_dir=out_dir,
        generate_html_report=True,
        include_umap_in_report=False,
        seed=51,
    )
    report = rna2atac.run_multiome_benchmark(rna, atac, config=cfg, predictor=predictor)
    assert report.setup1_summary is not None
    assert report.setup2_summary is not None
    assert report.setup1_wnn_summary is not None
    assert report.setup2_wnn_summary is not None
    assert "scib_overall_mean" in report.setup1_wnn_summary.columns
    assert "scib_overall_batch" in report.setup2_wnn_summary.columns
    assert report.metadata["wnn_cluster_key"] == "_wnn_cluster"
    assert report.metadata["n_wnn_clusters"] >= 2
    assert (out_dir / "setup1_wnn_per_sample.csv").exists()
    assert (out_dir / "setup1_wnn_summary.csv").exists()
    assert (out_dir / "setup2_wnn_all_independent.csv").exists()
    emb_npz = np.load(out_dir / "setup2_embeddings.npz", allow_pickle=False)
    assert "rna_wnn_clusters" in emb_npz and "atac_wnn_clusters" in emb_npz
    html_text = (out_dir / "benchmark_report.html").read_text(encoding="utf-8")
    assert "Unbiased Paired Multiome WNN Cluster-Label Evaluation" in html_text

    # 3. evaluate_wnn_clusters=False cleanly skips WNN rescoring.
    cfg_no_wnn = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        evaluate_wnn_clusters=False,
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=10,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=tmp_path / "cache_wnn",
        generate_html_report=False,
        seed=51,
    )
    report_no = rna2atac.run_multiome_benchmark(rna, atac, config=cfg_no_wnn, predictor=predictor)
    assert report_no.setup1_wnn_summary is None
    assert report_no.setup2_wnn_summary is None
    assert report_no.metadata["wnn_cluster_key"] is None


def test_slide_ready_complete_benchmark_outputs_and_ablations(tmp_path: Path) -> None:
    """Verify a single benchmark run generates ALL tables & PNG figures needed for slide decks."""
    mock = rna2atac.generate_mock_multiome(n_cells=180, n_genes=160, n_peaks=90, seed=73)
    rna = mock.rna.copy()
    atac = mock.atac.copy()

    # Attach synthetic gene intervals overlapping mock peaks so GeneActivity + Hybrid run too.
    peak_starts = mock.peaks_df["start"].to_numpy(dtype=np.int64)
    peak_ends = mock.peaks_df["end"].to_numpy(dtype=np.int64)
    peak_chroms = mock.peaks_df["chrom"].astype(str).to_numpy()
    rna.var["interval"] = [
        f"{peak_chroms[g % len(mock.peaks_df)]}:"
        f"{max(0, int(peak_starts[g % len(mock.peaks_df)]) - 1500)}-"
        f"{int(peak_ends[g % len(mock.peaks_df)]) + 1500}"
        for g in range(rna.n_vars)
    ]

    # Build a synthetic ENCODE cCRE catalog covering both open peaks and closed decoy regions.
    open_chroms = tuple(sorted(mock.peaks_df["chrom"].astype(str).unique().tolist()))
    open_chrom = open_chroms[0]
    ccres_open = mock.peaks_df[["chrom", "start", "end", "peak_id"]].copy()
    ccres_open["ccre_class"] = "dELS"
    ccres_open["ccre_primary"] = np.where(np.arange(len(ccres_open)) % 8 == 0, "PLS", "dELS")
    max_end = int(ccres_open.loc[ccres_open["chrom"] == open_chrom, "end"].max())
    n_decoy = 30
    decoy_starts = max_end + 10_000 + np.arange(n_decoy) * 2_000
    ccres_closed = pd.DataFrame(
        {
            "chrom": [open_chrom] * n_decoy,
            "start": decoy_starts,
            "end": decoy_starts + 400,
            "peak_id": [f"decoy_ccre_{i}" for i in range(n_decoy)],
            "ccre_class": ["dELS"] * n_decoy,
            "ccre_primary": ["dELS"] * n_decoy,
        }
    )
    ccres_df = pd.concat([ccres_open, ccres_closed], ignore_index=True)

    # Extend mock predictor weights/baseline to cover decoy cCREs (closed baseline).
    n_tf = mock.tf_to_peak_weights.shape[0]
    ext_weights = np.hstack([mock.tf_to_peak_weights, np.zeros((n_tf, n_decoy), dtype=np.float64)])
    ext_base = np.concatenate(
        [
            mock.atac.var["constitutive_baseline"].to_numpy(dtype=np.float64),
            np.full(n_decoy, 0.02, dtype=np.float64),
        ]
    )
    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=ccres_df,
        tf_to_peak_weights=ext_weights,
        constitutive_baseline=ext_base,
        cache_dir=tmp_path / "cache_slides",
        seed=73,
    )

    # 1. Dry-run plans open_ccre AND ablation_k=... scopes cleanly.
    dry_cfg = rna2atac.BenchmarkConfig(
        sample_key=None,
        cell_type_key="cell_type",
        evaluate_wnn_clusters=True,
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=6,
        run_open_ccre_recovery=True,
        open_ccre_chroms=open_chroms,
        open_ccre_max_windows=None,
        run_ablations=True,
        ablation_k_values=(3, 4),
        cache_dir=tmp_path / "cache_slides",
        dry_run=True,
        seed=73,
    )
    dry_rep = rna2atac.run_multiome_benchmark(
        rna, atac, config=dry_cfg, predictor=predictor, ccres_df=ccres_df
    )
    scopes = set(dry_rep.budget_table["scope"].tolist())
    assert "open_ccre" in scopes
    assert "ablation_k=3" in scopes
    assert "ablation_k=4" not in scopes  # reuses primary K=4 without duplicate planning
    assert predictor.api_calls_made == 0

    # 2. Full slide-complete single-sample run with ablations, open-cCRE, WNN gold standard, & PNGs.
    out_dir = tmp_path / "out_slides"
    full_cfg = rna2atac.BenchmarkConfig(
        sample_key=None,
        cell_type_key="cell_type",
        evaluate_wnn_clusters=True,
        wnn_cluster_resolution=0.6,
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=6,
        denoise_k=10,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        run_open_ccre_recovery=True,
        open_ccre_chroms=open_chroms,
        open_ccre_max_windows=None,
        run_ablations=True,
        ablation_k_values=(3, 4),
        cache_dir=tmp_path / "cache_slides",
        output_dir=out_dir,
        generate_html_report=True,
        save_figures=True,
        include_umap_in_report=True,
        seed=73,
    )
    rep = rna2atac.run_multiome_benchmark(
        rna, atac, config=full_cfg, predictor=predictor, ccres_df=ccres_df
    )

    # All structured result attributes populated.
    assert rep.dataset_summary is not None and len(rep.dataset_summary) > 0
    assert rep.gold_standard_wnn is not None
    assert rep.gold_standard_wnn.umap_coords is not None
    assert rep.gold_standard_wnn.metrics_cell_type
    assert rep.gold_standard_wnn.metrics_wnn
    assert rep.open_ccre_recovery is not None
    assert rep.open_ccre_recovery.cross_ct_auroc_matrix is not None
    assert rep.open_ccre_recovery.cross_ct_auroc_matrix.shape[0] >= 2
    assert rep.ablation_weight_methods is not None and len(rep.ablation_weight_methods) == 4
    assert rep.ablation_denoising is not None and len(rep.ablation_denoising) == 5
    assert rep.ablation_k_sweep is not None and set(rep.ablation_k_sweep.index.tolist()) == {3, 4}

    # All slide-ready CSVs, single-sample embeddings (with Gold Standard WNN), & standalone PNGs saved.
    for fname in (
        "budget_summary.csv",
        "dataset_summary.csv",
        "gold_standard_wnn.csv",
        "setup1_summary.csv",
        "setup1_wnn_summary.csv",
        "setup1_embeddings.npz",
        "open_ccre_overall.csv",
        "open_ccre_per_cell_type.csv",
        "open_ccre_cross_ct_auroc.csv",
        "ablation_weight_methods.csv",
        "ablation_denoising.csv",
        "ablation_k_sweep.csv",
        "benchmark_report.html",
        "metadata.json",
    ):
        assert (out_dir / fname).exists(), f"Missing slide artifact {fname}"

    with np.load(out_dir / "setup1_embeddings.npz", allow_pickle=False) as emb_npz:
        assert "Gold_Standard_WNN__rna" in emb_npz
        assert "Gold_Standard_WNN__atac" in emb_npz
        assert "Gold_Standard_WNN__umap" in emb_npz
        assert "rna_cell_types" in emb_npz
        assert "rna_wnn_clusters" in emb_npz

    expected_figs = (
        "fig_dataset_overview.png",
        "fig_setup1_pareto.png",
        "fig_disjoint_wnn_pareto.png",
        "fig_disjoint_umaps.png",
        "fig_open_ccre_roc_pr.png",
        "fig_open_ccre_ct_specificity.png",
        "fig_ablations_k_and_weights.png",
        "fig_ablation_denoising.png",
    )
    for fig_name in expected_figs:
        fig_file = out_dir / "figures" / fig_name
        assert fig_file.exists() and fig_file.stat().st_size > 1000, f"Missing/empty {fig_name}"

    meta_doc = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert len(meta_doc["figures"]) >= len(expected_figs)

    html_text = (out_dir / "benchmark_report.html").read_text(encoding="utf-8")
    assert "Gold Standard Reference (Paired Multiome WNN" in html_text
    assert "Pipeline Design Ablations" in html_text
    assert "Cross-Cell-Type Differential Specificity" in html_text

    # 3. CLI flag parsing sanity for --run-ablations, --ablation-k-values, --no-save-figures.
    from rna2atac.cli import build_parser

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "benchmark",
            "--h5mu",
            "dummy.h5mu",
            "--run-ablations",
            "--ablation-k-values",
            "7,15,30",
            "--no-save-figures",
        ]
    )
    assert parsed.run_ablations is True
    assert parsed.ablation_k_values == "7,15,30"
    assert parsed.no_save_figures is True


def test_dry_run_prep_cache_reused_by_real_run_and_bit_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify --dry-run caches windows & metacells so the real run skips redundant prep bit-identically."""
    import rna2atac.benchmark_suite as bs_mod

    rna, atac, mock = _make_three_sample_mock_multiome(seed=83)
    cache_cached = tmp_path / "cache_with_dry_run"
    cache_fresh = tmp_path / "cache_fresh"

    pred_cached = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_cached,
        seed=83,
    )

    # 1. Dry-run populates <cache_dir>/prep_cache/ (windows + per-sample metacells) with 0 API calls.
    dry_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        evaluate_wnn_clusters=False,
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=cache_cached,
        generate_html_report=False,
        dry_run=True,
        seed=83,
    )
    dry_res = rna2atac.run_multiome_benchmark(rna, atac, config=dry_cfg, predictor=pred_cached)
    assert pred_cached.api_calls_made == 0
    assert dry_res.metadata["window_prep_cache_hits"] == 0
    assert dry_res.metadata["metacell_prep_cache_hits"] == 0
    prep_dir = cache_cached / "prep_cache"
    assert len(list(prep_dir.glob("da_windows_*.parquet"))) == 1
    assert len(list(prep_dir.glob("metacells_*.npz"))) == 3

    # 2. Subsequent real run MUST skip both select_da_ccre_windows AND RNA2ATAC.build_metacells!
    def _must_not_run_da(*args: object, **kwargs: object) -> object:
        raise AssertionError("select_da_ccre_windows should have been skipped via prep_cache!")

    def _must_not_run_mc(*args: object, **kwargs: object) -> object:
        raise AssertionError("RNA2ATAC.build_metacells should have been skipped via prep_cache!")

    monkeypatch.setattr(bs_mod, "select_da_ccre_windows", _must_not_run_da)
    monkeypatch.setattr(rna2atac.RNA2ATAC, "build_metacells", _must_not_run_mc)

    real_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        evaluate_wnn_clusters=False,
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=cache_cached,
        generate_html_report=False,
        dry_run=False,
        seed=83,
    )
    res_from_cache = rna2atac.run_multiome_benchmark(
        rna, atac, config=real_cfg, predictor=pred_cached
    )
    assert res_from_cache.metadata["window_prep_cache_hits"] == 1
    assert res_from_cache.metadata["metacell_prep_cache_hits"] == 3
    assert res_from_cache.setup1_summary is not None

    # 3. Restore real functions and confirm fresh uncached run matches bit-identically!
    monkeypatch.undo()
    pred_fresh = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_fresh,
        seed=83,
    )
    fresh_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        evaluate_wnn_clusters=False,
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        denoise_k=10,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        cache_dir=cache_fresh,
        generate_html_report=False,
        dry_run=False,
        seed=83,
    )
    res_fresh = rna2atac.run_multiome_benchmark(rna, atac, config=fresh_cfg, predictor=pred_fresh)
    assert res_fresh.setup1_summary is not None
    pd.testing.assert_frame_equal(res_from_cache.setup1_summary, res_fresh.setup1_summary)

    # 4. Changing max_windows invalidates window cache while still reusing metacell cache!
    changed_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        evaluate_wnn_clusters=False,
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=2,
        target_k_per_sample=3,
        min_cells_per_metacell=8,
        cache_dir=cache_cached,
        generate_html_report=False,
        dry_run=True,
        seed=83,
    )
    res_changed = rna2atac.run_multiome_benchmark(
        rna, atac, config=changed_cfg, predictor=pred_cached
    )
    assert res_changed.metadata["window_prep_cache_hits"] == 0
    assert res_changed.metadata["metacell_prep_cache_hits"] == 3


def test_ensembl_var_col_auto_detection_and_partial_valid_warning() -> None:
    """Verify auto-detection of Ensembl `.var` column & warning when genes lack valid Ensembl IDs."""
    from rna2atac.prep import prepare_raw_rna_counts, prepare_rna_anndata

    mock = rna2atac.generate_mock_multiome(n_cells=60, n_genes=40, n_peaks=30, seed=91)
    rna_sym = mock.rna.copy()

    # Replace var_names with gene symbols, stash Ensembl IDs in var['gene_id'],
    # and make 6 genes lack valid Ensembl IDs (NaN, empty string, non-ENSG symbol).
    orig_ens = rna_sym.var_names.astype(str).tolist()
    mixed_ens: list[object] = list(orig_ens)
    mixed_ens[0] = np.nan
    mixed_ens[1] = ""
    mixed_ens[2] = "NOT_AN_ENSEMBL_ID"
    mixed_ens[3] = None
    mixed_ens[4] = "MT-CO1"
    mixed_ens[5] = "NA"
    rna_sym.var["gene_id"] = mixed_ens
    rna_sym.var_names = pd.Index([f"SYM_{i}" for i in range(rna_sym.n_vars)])

    # 1. gene_id_col=None auto-detects var['gene_id'], warns about both auto-detection & dropped genes.
    with warnings.catch_warnings(record=True) as caught_auto:
        warnings.simplefilter("always")
        prep = prepare_rna_anndata(rna_sym, gene_id_col=None, n_pcs=5, n_neighbors=5)
    assert prep.raw_counts_adata.n_vars == 34
    assert all(g.startswith("ENSG") for g in prep.raw_counts_adata.var_names)
    msgs_auto = [str(w.message) for w in caught_auto]
    assert any("auto-detected" in m and "gene_id" in m for m in msgs_auto)
    assert any("34 / 40 genes" in m and "dropping 6" in m for m in msgs_auto)

    # 2. Explicit gene_id_col='gene_id' emits ONLY the dropped-gene warning (no auto-detect warning).
    with warnings.catch_warnings(record=True) as caught_exp:
        warnings.simplefilter("always")
        raw_exp = prepare_raw_rna_counts(rna_sym, gene_id_col="gene_id")
    assert raw_exp.n_vars == 34
    msgs_exp = [str(w.message) for w in caught_exp]
    assert not any("auto-detected" in m for m in msgs_exp)
    assert any("34 / 40 genes" in m and "dropping 6" in m for m in msgs_exp)

    # 3. Missing explicit gene_id_col raises a clear KeyError.
    with pytest.raises(KeyError, match="nonexistent_col"):
        prepare_raw_rna_counts(rna_sym, gene_id_col="nonexistent_col")


def test_dual_console_and_file_logging_redirects_noisy_loggers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify verbose third-party loggers (scglue/ignite) go to benchmark.log while console stays concise."""
    import logging
    import sys

    from rna2atac.cli import build_parser
    from rna2atac.disjoint_benchmark import (
        _ACTIVE_LOG_FILE,
        _log_progress,
        _redirect_noisy_block_to_log,
    )

    log_path = tmp_path / "benchmark.log"
    scglue_logger = logging.getLogger("scglue.test_dummy")
    scglue_logger.setLevel(logging.INFO)
    scglue_logger.propagate = False
    stream_handler = logging.StreamHandler(sys.stdout)
    scglue_logger.addHandler(stream_handler)

    try:
        tok = _ACTIVE_LOG_FILE.set(log_path)
        try:
            _log_progress("Starting sample 1/12")
            with _redirect_noisy_block_to_log("S4_GLUE training"):
                scglue_logger.info("[Epoch 40] train={'g_nll': 0.138}")
                print("Ignite Epoch[40] Complete", flush=True)
            _log_progress("Finished sample 1/12")
        finally:
            _ACTIVE_LOG_FILE.reset(tok)

        # Handler stream MUST be restored cleanly after exiting the context manager.
        assert stream_handler.stream is sys.stdout
    finally:
        scglue_logger.removeHandler(stream_handler)

    captured = capsys.readouterr()
    assert "Starting sample 1/12" in captured.out
    assert "Finished sample 1/12" in captured.out
    assert "[Epoch 40]" not in captured.out
    assert "Ignite Epoch[40]" not in captured.out

    file_text = log_path.read_text(encoding="utf-8")
    assert "Starting sample 1/12" in file_text
    assert "Finished sample 1/12" in file_text
    assert "[Epoch 40] train={'g_nll': 0.138}" in file_text
    assert "Ignite Epoch[40] Complete" in file_text

    # CLI --log-file flag parses cleanly.
    parsed = build_parser().parse_args(
        ["benchmark", "--h5mu", "x.h5mu", "--log-file", str(log_path)]
    )
    assert parsed.log_file == str(log_path)


def test_resume_skips_completed_setup1_and_setup2_and_renders_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `--resume` skips completed Setup 1 samples / Setup 2 and renders combined HTML report."""
    import rna2atac.benchmark_suite as bs
    from rna2atac.cli import build_parser

    # 0. CLI --resume flag parses cleanly.
    parsed = build_parser().parse_args(["benchmark", "--h5mu", "x.h5mu", "--resume"])
    assert parsed.resume is True

    rna, atac, mock = _make_three_sample_mock_multiome(seed=53)
    mdata = md.MuData({"rna": rna, "atac": atac})
    mdata.obs["sample"] = rna.obs["sample"].to_numpy()
    mdata.obs["cell_type"] = rna.obs["cell_type"].to_numpy()

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        seed=53,
    )

    # 1. Run Setup 1 only first (simulating a crash right after Setup 1 finished).
    cfg_s1_only = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample",),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        denoise_atac=True,
        denoise_k=8,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        evaluate_wnn_clusters=False,
        include_umap_in_report=False,
        save_figures=False,
        generate_html_report=False,
        cache_dir=cache_dir,
        output_dir=out_dir,
        seed=53,
    )
    res_s1 = rna2atac.run_multiome_benchmark(mdata, config=cfg_s1_only, predictor=predictor)
    assert res_s1.setup1_per_sample is not None
    assert (out_dir / "setup1_per_sample.csv").is_file()
    assert not (out_dir / "setup2_all_independent.csv").is_file()

    # Keep only 2 of the 3 samples in setup1_per_sample.csv to test partial Setup 1 resume!
    partial_df = res_s1.setup1_per_sample[
        res_s1.setup1_per_sample["sample"].astype(str).isin(["S1", "S2"])
    ].copy()
    partial_df.to_csv(out_dir / "setup1_per_sample.csv", index=False)

    # Spy on run_disjoint_vertical_benchmark to count exact calls during resume.
    calls: list[tuple[int, str | None]] = []
    orig_fn = bs.run_disjoint_vertical_benchmark

    def _spy_disjoint(*args: object, **kwargs: object) -> object:
        split_arg = args[0]
        calls.append((int(split_arg.rna_half.n_obs), kwargs.get("sample_key")))  # type: ignore[attr-defined, arg-type]
        return orig_fn(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(bs, "run_disjoint_vertical_benchmark", _spy_disjoint)

    # 2. Resume with setups=("per_sample", "all_independent"):
    #    - Must skip S1 and S2 (resumed from CSV),
    #    - Run ONLY S3 in Setup 1 + Setup 2 (2 total calls, not 4!),
    #    - Save setup2_embeddings.npz and render combined Setup 1 + Setup 2 HTML report!
    cfg_resume = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample", "all_independent"),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        denoise_atac=True,
        denoise_k=8,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        evaluate_wnn_clusters=False,
        include_umap_in_report=False,
        save_figures=False,
        generate_html_report=True,
        cache_dir=cache_dir,
        output_dir=out_dir,
        resume=True,
        seed=53,
    )
    res_r1 = rna2atac.run_multiome_benchmark(mdata, config=cfg_resume, predictor=predictor)
    assert res_r1.metadata["resumed"] is True
    assert res_r1.metadata["resumed_setup1_samples"] == 2
    assert res_r1.metadata["resumed_setup2"] is False
    # Exactly 2 calls: S3 (sample_key=None) + Setup 2 (sample_key='sample').
    assert len(calls) == 2
    assert calls[0][1] is None
    assert calls[1][1] == "sample"
    assert res_r1.setup1_per_sample is not None
    assert set(res_r1.setup1_per_sample["sample"].astype(str).unique()) == {"S1", "S2", "S3"}
    assert res_r1.setup1_summary is not None and res_r1.setup2_summary is not None
    assert (out_dir / "setup2_all_independent.csv").is_file()
    assert (out_dir / "setup2_embeddings.npz").is_file()
    assert (out_dir / "benchmark_report.html").is_file()
    html_text = (out_dir / "benchmark_report.html").read_text(encoding="utf-8")
    assert "Setup 1" in html_text and "Setup 2" in html_text

    # 3. Second resume pass: ALL 3 Setup 1 samples AND Setup 2 must be skipped (0 calls!).
    calls.clear()
    res_r2 = rna2atac.run_multiome_benchmark(mdata, config=cfg_resume, predictor=predictor)
    assert len(calls) == 0
    assert res_r2.metadata["resumed_setup1_samples"] == 3
    assert res_r2.metadata["resumed_setup2"] is True
    assert res_r2.setup2_summary is not None
    assert len(res_r2.setup2_results) == len(res_r2.setup2_summary)

    # 4. Guardrail: requesting an uncomputed strategy (include_ot=True) must NOT silently reuse
    #    a checkpoint lacking S4_AG2_Sinkhorn_OT.
    req_ot = bs._expected_required_methods(
        rna2atac.BenchmarkConfig(include_snapatac2=False, include_ot=True, include_glue=False),
        has_gene_intervals=True,
    )
    resumed_s1_ot, _, _ = bs._load_resumed_setup1_samples(
        out_dir,
        ["S1", "S2", "S3"],
        {"S1": (90, 90), "S2": (90, 90), "S3": (90, 90)},
        req_ot,
        require_raw=False,
    )
    assert resumed_s1_ot == {}


def test_resume_additive_glue_only_merges_into_existing_setup1_and_setup2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `--resume --include-glue` skips existing methods, runs ONLY S4_GLUE, and updates HTML."""
    import rna2atac.benchmark_suite as bs
    import rna2atac.disjoint_benchmark as db
    from rna2atac._matrix import l2_normalize_rows

    rna, atac, mock = _make_three_sample_mock_multiome(seed=61)
    mdata = md.MuData({"rna": rna, "atac": atac})
    mdata.obs["sample"] = rna.obs["sample"].to_numpy()
    mdata.obs["cell_type"] = rna.obs["cell_type"].to_numpy()

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "out"
    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=cache_dir,
        seed=61,
    )

    # 1. Initial complete run WITHOUT GLUE (both Setup 1 and Setup 2).
    base_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample", "all_independent"),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        denoise_atac=True,
        denoise_k=8,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        evaluate_wnn_clusters=False,
        include_umap_in_report=False,
        save_figures=False,
        generate_html_report=True,
        cache_dir=cache_dir,
        output_dir=out_dir,
        seed=61,
    )
    res_base = rna2atac.run_multiome_benchmark(mdata, config=base_cfg, predictor=predictor)
    assert res_base.setup1_summary is not None and "S4_GLUE" not in res_base.setup1_summary.index
    assert res_base.setup2_summary is not None and "S4_GLUE" not in res_base.setup2_summary.index
    n_base_methods = len(res_base.setup2_summary)

    # 2. Spy on full benchmark runner (must NOT be called!) and mock _run_scglue (fast deterministic).
    full_calls: list[object] = []
    glue_calls: list[tuple[int, int, str | None]] = []

    def _forbid_full(*args: object, **kwargs: object) -> object:
        full_calls.append((args, kwargs))
        raise AssertionError("run_disjoint_vertical_benchmark should not be called during additive GLUE resume!")

    def _fake_scglue(
        rna_half: object,
        atac_half: object,
        *,
        sample_key: str | None = None,
        latent_dim: int = 30,
        max_epochs: int = 80,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_r = int(rna_half.n_obs)  # type: ignore[attr-defined]
        n_a = int(atac_half.n_obs)  # type: ignore[attr-defined]
        glue_calls.append((n_r, n_a, sample_key))
        rng = np.random.default_rng(seed)
        return (
            l2_normalize_rows(rng.standard_normal((n_r, latent_dim))),
            l2_normalize_rows(rng.standard_normal((n_a, latent_dim))),
        )

    monkeypatch.setattr(bs, "run_disjoint_vertical_benchmark", _forbid_full)
    monkeypatch.setattr(db, "_run_scglue", _fake_scglue)

    # 3. Re-run with --resume --include-glue: must run ONLY S4_GLUE (3 Setup 1 samples + 1 Setup 2).
    glue_cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample", "all_independent"),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        denoise_atac=True,
        denoise_k=8,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=True,
        evaluate_wnn_clusters=False,
        include_umap_in_report=False,
        save_figures=False,
        generate_html_report=True,
        cache_dir=cache_dir,
        output_dir=out_dir,
        resume=True,
        seed=61,
    )
    res_glue = rna2atac.run_multiome_benchmark(mdata, config=glue_cfg, predictor=predictor)
    assert len(full_calls) == 0
    assert len(glue_calls) == 4  # 3 Setup 1 samples + 1 Setup 2
    assert [c[2] for c in glue_calls] == [None, None, None, "sample"]
    assert res_glue.metadata["resumed_setup1_additive_glue_samples"] == 3
    assert res_glue.metadata["resumed_setup2"] is True

    # Setup 1 & Setup 2 now contain ALL previous methods PLUS S4_GLUE.
    assert res_glue.setup1_summary is not None
    assert "S4_GLUE" in res_glue.setup1_summary.index
    assert len(res_glue.setup1_summary) == n_base_methods + 1
    assert res_glue.setup2_summary is not None
    assert "S4_GLUE" in res_glue.setup2_summary.index
    assert len(res_glue.setup2_summary) == n_base_methods + 1
    assert "S4_GLUE" in res_glue.setup2_results
    assert len(res_glue.setup2_results) == n_base_methods + 1

    # Persisted setup2_embeddings.npz & HTML report include S4_GLUE.
    with np.load(out_dir / "setup2_embeddings.npz", allow_pickle=False) as zf:
        assert "S4_GLUE__rna" in zf.files and "S4_GLUE__atac" in zf.files
    html_text = (out_dir / "benchmark_report.html").read_text(encoding="utf-8")
    assert "S4_GLUE" in html_text

    # 4. Running --resume --include-glue a second time skips EVERYTHING (0 GLUE calls, 0 full calls).
    glue_calls.clear()
    res_again = rna2atac.run_multiome_benchmark(mdata, config=glue_cfg, predictor=predictor)
    assert len(full_calls) == 0
    assert len(glue_calls) == 0
    assert res_again.metadata["resumed_setup1_samples"] == 3
    assert res_again.metadata["resumed_setup1_additive_glue_samples"] == 0
    assert res_again.metadata["resumed_setup2"] is True


def test_strategy_balanced_umap_flagships_and_report_only_regeneration(tmp_path: Path) -> None:
    """Verify S4 is always included in 5-slot UMAP flagships and report-only CLI works from disk."""
    from rna2atac.cli import build_parser
    from rna2atac.report_html import _pick_flagships

    # 1. With all 15 methods (including S4_GLUE), 5-slot selection covers S1, S2, S3, and S4_GLUE.
    all_15 = [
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
        "S4_GLUE",
    ]
    picked_with_glue = [m for m, _ in _pick_flagships(all_15, max_n=5)]
    assert picked_with_glue == [
        "S1_GA_CCA_Harmony",
        "S2_AG2_Spectral_Harmony",
        "S3_Hybrid_CCA_SVD_Harmony",
        "S3_Hybrid_CCA_Spectral_Harmony",
        "S4_GLUE",
    ]

    # 2. Without S4_GLUE, 5-slot selection falls back to S4_Hybrid_Sinkhorn_OT (never drops S4!).
    no_glue = [m for m in all_15 if m != "S4_GLUE"]
    picked_no_glue = [m for m, _ in _pick_flagships(no_glue, max_n=5)]
    assert picked_no_glue == [
        "S1_GA_CCA_Harmony",
        "S2_AG2_Spectral_Harmony",
        "S3_Hybrid_CCA_SVD_Harmony",
        "S3_Hybrid_CCA_Spectral_Harmony",
        "S4_Hybrid_Sinkhorn_OT",
    ]

    # 3. Save a benchmark run, then reload from disk via load_benchmark_result & CLI report-only!
    rna, atac, mock = _make_three_sample_mock_multiome(seed=71)
    mdata = md.MuData({"rna": rna, "atac": atac})
    mdata.obs["sample"] = rna.obs["sample"].to_numpy()
    mdata.obs["cell_type"] = rna.obs["cell_type"].to_numpy()
    out_dir = tmp_path / "saved_run"
    predictor = rna2atac.MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        cache_dir=tmp_path / "cache",
        seed=71,
    )
    cfg = rna2atac.BenchmarkConfig(
        sample_key="sample",
        cell_type_key="cell_type",
        setups=("per_sample", "all_independent"),
        use_encode_ccres=False,
        max_windows=3,
        target_k_per_sample=4,
        min_cells_per_metacell=8,
        denoise_atac=True,
        denoise_k=8,
        n_components=8,
        include_snapatac2=False,
        include_ot=False,
        include_glue=False,
        evaluate_wnn_clusters=False,
        include_umap_in_report=False,
        save_figures=False,
        generate_html_report=False,
        cache_dir=tmp_path / "cache",
        output_dir=out_dir,
        seed=71,
    )
    rna2atac.run_multiome_benchmark(mdata, config=cfg, predictor=predictor)
    assert not (out_dir / "benchmark_report.html").exists()

    reloaded = rna2atac.load_benchmark_result(out_dir)
    assert reloaded.setup1_summary is not None
    assert reloaded.setup2_summary is not None
    assert "scib_overall_minmax_mean" in reloaded.setup1_summary.columns
    assert "scib_overall_minmax" in reloaded.setup2_summary.columns
    assert len(reloaded.setup2_results) == len(reloaded.setup2_summary)
    assert reloaded.rna_obs_eval is not None and "cell_type" in reloaded.rna_obs_eval.columns
    assert "sample" in reloaded.rna_obs_eval.columns

    # Simulate legacy CSVs without *_minmax columns -> load_benchmark_result computes them on the fly!
    s2_legacy = pd.read_csv(out_dir / "setup2_all_independent.csv", index_col=0)
    s2_legacy.drop(columns=[c for c in s2_legacy.columns if "minmax" in c]).to_csv(
        out_dir / "setup2_all_independent.csv"
    )
    reloaded_legacy = rna2atac.load_benchmark_result(out_dir)
    assert reloaded_legacy.setup2_summary is not None
    assert "scib_overall_minmax" in reloaded_legacy.setup2_summary.columns

    # Test `rna2atac report --output-dir ...`
    parser = build_parser()
    rep_args = parser.parse_args(
        ["report", "--output-dir", str(out_dir), "--no-umap", "--report-title", "Regen Test"]
    )
    rep_args.func(rep_args)
    html_path = out_dir / "benchmark_report.html"
    assert html_path.is_file()
    html_text = html_path.read_text(encoding="utf-8")
    assert "Regen Test" in html_text
    assert "Setup 1" in html_text and "Setup 2" in html_text
    assert "scIB Min-Max Ranking" in html_text
    assert (out_dir / "figures" / "fig_scib_minmax_ranking.png").is_file()

    # Test `rna2atac benchmark --report-only --output-dir ...` (without needing --h5mu!).
    custom_html = tmp_path / "custom_only.html"
    bench_rep_args = parser.parse_args(
        [
            "benchmark",
            "--report-only",
            "--output-dir",
            str(out_dir),
            "--html-report",
            str(custom_html),
            "--no-umap",
            "--no-save-figures",
        ]
    )
    bench_rep_args.func(bench_rep_args)
    assert custom_html.is_file()



