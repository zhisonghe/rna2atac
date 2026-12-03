"""Command-line interface for the RNA-to-ATAC AlphaGenome 2 prototype."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import anndata as ad

from rna2atac.ag2_client import BaseATACPredictor, MockAlphaGenome2Predictor
from rna2atac.api import RNA2ATAC
from rna2atac.benchmark_suite import (
    BenchmarkConfig,
    BenchmarkSetup,
    load_benchmark_result,
    run_multiome_benchmark,
)
from rna2atac.mock_data import generate_mock_multiome
from rna2atac.sequoia_client import MockSequoiaATACPredictor


def _cmd_mock_demo(args: argparse.Namespace) -> None:
    print(f"Generating synthetic human multiome dataset (backend={args.backend})...")
    mock = generate_mock_multiome(
        n_cells=args.n_cells,
        n_genes=args.n_genes,
        n_peaks=args.n_peaks,
        seed=args.seed,
    )
    predictor: BaseATACPredictor
    if args.backend == "sequoia":
        protocol = args.protocol or "sequoia"
        predictor = MockSequoiaATACPredictor(
            peaks_df=mock.peaks_df,
            tf_to_peak_weights=mock.tf_to_peak_weights,
            constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
            rna_for_stats=mock.rna,
            protocol=protocol,
            cache_dir=args.cache_dir,
            seed=args.seed,
        )
    else:
        protocol = args.protocol or "10x_scatac"
        predictor = MockAlphaGenome2Predictor(
            peaks_df=mock.peaks_df,
            tf_to_peak_weights=mock.tf_to_peak_weights,
            constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
            protocol=protocol,
            cache_dir=args.cache_dir,
            seed=args.seed,
        )
    model = RNA2ATAC(
        mock.rna,
        mock.peaks_df,
        predictor=predictor,
        protocol=protocol,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    model.build_metacells(
        target_k=args.target_k,
        min_cells_per_metacell=args.min_cells_per_metacell,
        sampling=args.sampling,
        weight_method=args.weight_method,
        top_m=args.top_m,
    )
    if predictor.requires_windows:
        model.pack_windows()

    print("\n=== Budget Summary ===")
    print(json.dumps(model.budget_summary().to_dict(), indent=2))

    model.predict(show_progress=False, max_workers=args.max_workers)
    print(
        f"Mock predictor stats: backend={args.backend}, calls={predictor.api_calls_made}, "
        f"cache_hits={predictor.cache_hits}, protocol={protocol}"
    )

    print("\n=== Soft-Weight Method Comparison (Zero Extra API Calls) ===")
    summary_df = model.compare_weight_methods(mock.atac, top_m=args.top_m)
    cols = [
        c
        for c in [
            "cell_peak_pearson_mean",
            "cell_peak_pearson_distal",
            "cell_peak_pearson_promoter",
            "metacell_peak_pearson_mean",
            "metacell_top1_retrieval_acc",
            "cell_type_top1_retrieval_acc",
        ]
        if c in summary_df.columns
    ]
    print(summary_df[cols].to_string(float_format=lambda v: f"{v:.4f}"))

    if args.output:
        out_path = model.save(args.output)
        print(f"\nSaved predicted single-cell ATAC AnnData to {out_path}")


def _expand_path(raw: str | None) -> Path | None:
    """Expand leading `~` in optional CLI file or directory paths."""
    return Path(raw).expanduser() if raw is not None else None


def _cmd_predict(args: argparse.Namespace) -> None:
    if not args.dry_run and not args.output:
        raise SystemExit("Error: --output is required unless --dry-run is specified.")
    if args.target_k < 2:
        raise SystemExit("Error: --target-k must be >= 2.")
    if args.min_cells_per_metacell < 2:
        raise SystemExit("Error: --min-cells-per-metacell must be >= 2.")
    if args.max_workers < 1:
        raise SystemExit("Error: --max-workers must be >= 1.")

    rna = ad.read_h5ad(Path(args.rna_h5ad).expanduser())
    model = RNA2ATAC(
        rna,
        Path(args.peaks_bed).expanduser(),
        counts_layer=args.counts_layer,
        gene_id_col=args.gene_id_col,
        protocol=args.protocol,
        peak_agg=args.peak_agg,
        cache_dir=_expand_path(args.cache_dir),
        seed=args.seed,
    )
    model.build_metacells(
        target_k=args.target_k,
        min_cells_per_metacell=args.min_cells_per_metacell,
        sampling=args.sampling,
        weight_method=args.weight_method,
        top_m=args.top_m,
    )
    model.pack_windows(window_length=args.window_length, edge_margin=args.edge_margin)

    print("\n=== API Budget Summary ===")
    print(json.dumps(model.budget_summary().to_dict(), indent=2))
    if args.dry_run:
        print("Dry run complete (no AlphaGenome 2 API calls were made).")
        return

    model.predict(max_workers=args.max_workers)
    out_path = model.save(Path(args.output).expanduser())
    print(f"Saved predicted single-cell ATAC AnnData to {out_path}")


def _render_report_from_output_dir(
    output_dir: Path,
    *,
    html_report: Path | None = None,
    save_figures: bool = True,
    include_umap: bool = True,
    max_umap_cells: int = 8000,
    report_title: str | None = None,
    seed: int | None = None,
) -> None:
    """Reload saved CSVs + embeddings from `output_dir` and render only the HTML report & figures."""
    report = load_benchmark_result(output_dir)
    html_target = html_report if html_report is not None else (output_dir / "benchmark_report.html")
    figs_dir = (output_dir / "figures") if save_figures else None
    out_html = report.generate_html_report(
        html_target,
        title=report_title,
        include_umaps=include_umap,
        max_umap_cells=max_umap_cells,
        figures_dir=figs_dir,
        seed=seed,
    )
    meta_file = output_dir / "metadata.json"
    if meta_file.is_file():
        meta_json = json.loads(meta_file.read_text(encoding="utf-8"))
        meta_json["html_report"] = str(out_html)
        if report.figure_paths:
            meta_json["figures"] = {k: str(v) for k, v in report.figure_paths.items()}
        tmp_meta = meta_file.with_suffix(".json.tmp")
        try:
            tmp_meta.write_text(json.dumps(meta_json, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_file)
        except Exception:
            tmp_meta.unlink(missing_ok=True)
            raise
    print(f"Loaded saved benchmark outputs from {output_dir} (skipped benchmark execution).")
    print(f"Saved self-contained HTML web report to {out_html}")
    if report.figure_paths:
        fig_parent = next(iter(report.figure_paths.values())).parent
        print(f"Saved {len(report.figure_paths)} standalone slide PNG figure(s) to {fig_parent}")


def _cmd_report(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir).expanduser()
    _render_report_from_output_dir(
        out_dir,
        html_report=_expand_path(args.html_report),
        save_figures=not args.no_save_figures,
        include_umap=not args.no_umap,
        max_umap_cells=args.max_umap_cells,
        report_title=args.report_title,
        seed=args.seed,
    )


def _cmd_benchmark(args: argparse.Namespace) -> None:
    if args.report_only:
        if not args.output_dir:
            raise SystemExit("Error: --output-dir is required with --report-only.")
        _render_report_from_output_dir(
            Path(args.output_dir).expanduser(),
            html_report=_expand_path(args.html_report),
            save_figures=not args.no_save_figures,
            include_umap=not args.no_umap,
            report_title=args.report_title,
            seed=args.seed,
        )
        return

    if args.h5mu and (args.rna_h5ad or args.atac_h5ad):
        raise SystemExit("Error: pass either --h5mu OR (--rna-h5ad and --atac-h5ad), not both.")
    if not args.h5mu and not (args.rna_h5ad and args.atac_h5ad):
        raise SystemExit("Error: provide either --h5mu OR both --rna-h5ad and --atac-h5ad.")
    if not (0.0 < args.atac_fraction < 1.0):
        raise SystemExit("Error: --atac-fraction must be strictly between 0 and 1.")
    if args.max_windows < 1:
        raise SystemExit("Error: --max-windows must be >= 1.")
    if args.cells_per_metacell < 1:
        raise SystemExit("Error: --cells-per-metacell must be >= 1.")
    if args.min_k_per_sample < 2 or args.max_k_per_sample < args.min_k_per_sample:
        raise SystemExit("Error: require 2 <= --min-k-per-sample <= --max-k-per-sample.")
    if args.target_k_per_sample is not None and args.target_k_per_sample < 2:
        raise SystemExit("Error: --target-k-per-sample must be >= 2.")
    if args.min_cells_per_metacell < 2:
        raise SystemExit("Error: --min-cells-per-metacell must be >= 2.")
    if args.max_workers < 1:
        raise SystemExit("Error: --max-workers must be >= 1.")

    setups: tuple[BenchmarkSetup, ...]
    if args.setups == "both":
        setups = ("per_sample", "all_independent")
    elif args.setups == "per_sample":
        setups = ("per_sample",)
    else:
        setups = ("all_independent",)

    ccre_classes = tuple(c.strip() for c in args.ccre_classes.split(",") if c.strip())
    open_chroms = tuple(c.strip() for c in args.open_ccre_chroms.split(",") if c.strip())
    ablation_k_vals: tuple[int, ...] = ()
    if args.ablation_k_values:
        parsed_ks: list[int] = []
        for tok in args.ablation_k_values.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                kv = int(tok)
            except ValueError as exc:
                raise SystemExit(
                    f"Error: --ablation-k-values must be comma-separated integers >= 2 (got {tok!r})."
                ) from exc
            if kv < 2:
                raise SystemExit(
                    f"Error: every value in --ablation-k-values must be >= 2 (got {kv})."
                )
            parsed_ks.append(kv)
        ablation_k_vals = tuple(dict.fromkeys(parsed_ks))

    # Avoid double-rendering HTML when the user specifies an explicit --html-report path.
    auto_render_in_output_dir = (not args.no_html_report) and (args.html_report is None)

    cfg = BenchmarkConfig(
        sample_key=args.sample_key,
        cell_type_key=args.cell_type_key if args.cell_type_key != "none" else None,
        auto_cluster_single_sample=args.auto_cluster_cell_types,
        auto_cluster_modality=args.auto_cluster_modality,
        auto_cluster_resolution=args.auto_cluster_resolution,
        evaluate_wnn_clusters=not args.no_wnn_clusters,
        wnn_cluster_resolution=args.wnn_resolution,
        rna_mod_key=args.rna_mod_key,
        atac_mod_key=args.atac_mod_key,
        rna_counts_layer=args.rna_counts_layer,
        atac_counts_layer=args.atac_counts_layer,
        gene_id_col=args.gene_id_col,
        gene_annotation_path=_expand_path(args.gene_annotation),
        setups=setups,
        atac_fraction=args.atac_fraction,
        window_selection_mode=args.window_selection,
        use_encode_ccres=not args.no_encode_ccres,
        encode_ccre_dir=Path(args.encode_ccre_dir).expanduser(),
        ccre_classes=ccre_classes,
        max_windows=args.max_windows,
        max_ccres_per_window=args.max_ccres_per_window,
        target_k_per_sample=args.target_k_per_sample,
        cells_per_metacell=args.cells_per_metacell,
        min_k_per_sample=args.min_k_per_sample,
        max_k_per_sample=args.max_k_per_sample,
        min_cells_per_metacell=args.min_cells_per_metacell,
        sampling=args.sampling,
        weight_method=args.weight_method,
        top_m=args.top_m,
        protocol=args.protocol,
        denoise_atac=not args.no_denoise,
        include_raw_atac=args.include_raw_atac,
        feature_scaling=args.feature_scaling,
        n_components=args.n_components,
        harmony_theta=args.harmony_theta,
        include_snapatac2=not args.no_snapatac2,
        include_ot=not args.no_ot,
        include_glue=args.include_glue,
        glue_max_epochs=args.glue_max_epochs,
        run_open_ccre_recovery=args.run_open_ccre,
        open_ccre_chroms=open_chroms,
        open_ccre_max_windows=args.open_ccre_max_windows,
        run_ablations=args.run_ablations or bool(ablation_k_vals),
        ablation_k_values=ablation_k_vals,
        cache_dir=_expand_path(args.cache_dir),
        output_dir=_expand_path(args.output_dir),
        log_file=_expand_path(args.log_file),
        generate_html_report=auto_render_in_output_dir,
        save_figures=not args.no_save_figures,
        include_umap_in_report=not args.no_umap,
        report_title=args.report_title,
        max_workers=args.max_workers,
        dry_run=args.dry_run,
        resume=args.resume,
        seed=args.seed,
    )

    if args.h5mu:
        report = run_multiome_benchmark(Path(args.h5mu).expanduser(), config=cfg)
    else:
        report = run_multiome_benchmark(
            Path(args.rna_h5ad).expanduser(),
            Path(args.atac_h5ad).expanduser(),
            config=cfg,
        )

    print("\n=== Per-Sample Metacell & API Budget Summary ===")
    print(report.budget_table.to_string(index=False))
    if args.dry_run:
        print(
            f"\nDry run complete. Planned total AG2 API calls: "
            f"{report.metadata.get('planned_api_calls_total', 0)}"
        )
        if args.cache_dir:
            print(
                f"Saved selected windows & per-sample metacells to "
                f"{Path(args.cache_dir).expanduser() / 'prep_cache'} "
                "(reused automatically when running without --dry-run using the same --cache-dir)."
            )
        return

    if report.setup1_summary is not None:
        print(
            "\n=== Setup 1: Per-Sample Disjoint 50/50 Integration (Mean +/- Std across Samples) ==="
        )
        cols1 = [
            c
            for c in [
                "strategy",
                "n_samples",
                "withheld_atac_lsi_cos_mean",
                "withheld_rna_pca_cos_mean",
                "ilisi_norm_mean",
                "lt_f1_rna2atac_mean",
                "lt_f1_atac2rna_mean",
                "bio_score_mean",
                "mixing_score_mean",
                "scib_overall_mean",
                "scib_overall_std",
                "scib_overall_minmax_mean",
            ]
            if c in report.setup1_summary.columns
        ]
        print(report.setup1_summary[cols1].to_string(float_format=lambda v: f"{v:.4f}"))

    if report.setup2_summary is not None:
        print("\n=== Setup 2: All RNA & ATAC Samples Treated as Independent Batches ===")
        cols2 = [
            c
            for c in [
                "strategy",
                "withheld_atac_lsi_cos",
                "withheld_rna_pca_cos",
                "lt_f1_rna2atac",
                "lt_f1_atac2rna",
                "ilisi_norm",
                "ilisi_batch_norm",
                "asw_batch",
                "bio_score",
                "mixing_score",
                "batch_mixing_score",
                "scib_overall",
                "scib_overall_batch",
                "scib_overall_minmax",
                "scib_overall_batch_minmax",
            ]
            if c in report.setup2_summary.columns
        ]
        print(report.setup2_summary[cols2].to_string(float_format=lambda v: f"{v:.4f}"))

    if report.setup1_wnn_summary is not None:
        wnn_k = report.metadata.get("n_wnn_clusters", 0)
        wnn_be = report.metadata.get("wnn_cluster_backend", "wnn")
        print(
            f"\n=== Unbiased Paired WNN Cluster-Label Evaluation — Setup 1 "
            f"({wnn_k} clusters, {wnn_be}) ==="
        )
        cols_w1 = [
            c
            for c in [
                "strategy",
                "lt_f1_rna2atac_mean",
                "lt_f1_atac2rna_mean",
                "asw_cell_type_mean",
                "leiden_ari_mean",
                "bio_score_mean",
                "mixing_score_mean",
                "scib_overall_mean",
            ]
            if c in report.setup1_wnn_summary.columns
        ]
        print(report.setup1_wnn_summary[cols_w1].to_string(float_format=lambda v: f"{v:.4f}"))

    if report.setup2_wnn_summary is not None:
        wnn_k = report.metadata.get("n_wnn_clusters", 0)
        wnn_be = report.metadata.get("wnn_cluster_backend", "wnn")
        print(
            f"\n=== Unbiased Paired WNN Cluster-Label Evaluation — Setup 2 "
            f"({wnn_k} clusters, {wnn_be}) ==="
        )
        cols_w2 = [
            c
            for c in [
                "strategy",
                "lt_f1_rna2atac",
                "lt_f1_atac2rna",
                "asw_cell_type",
                "leiden_ari",
                "bio_score",
                "mixing_score",
                "scib_overall",
                "scib_overall_batch",
                "scib_overall_minmax",
                "scib_overall_batch_minmax",
            ]
            if c in report.setup2_wnn_summary.columns
        ]
        print(report.setup2_wnn_summary[cols_w2].to_string(float_format=lambda v: f"{v:.4f}"))

    if report.gold_standard_wnn is not None:
        gs = report.gold_standard_wnn
        print(f"\n=== Gold Standard Reference (Paired Multiome WNN, backend={gs.backend}) ===")
        if gs.metrics_cell_type and "scib_overall" in gs.metrics_cell_type:
            m_ct = gs.metrics_cell_type
            print(
                f"  Provided Labels : scIB={m_ct.get('scib_overall', float('nan')):.4f} | "
                f"Bio={m_ct.get('bio_score', float('nan')):.4f} | "
                f"iLISI={m_ct.get('ilisi_norm', float('nan')):.4f} | "
                f"F1={m_ct.get('lt_f1_rna2atac', float('nan')):.3f}/"
                f"{m_ct.get('lt_f1_atac2rna', float('nan')):.3f}"
            )
        if gs.metrics_wnn and "scib_overall" in gs.metrics_wnn:
            m_w = gs.metrics_wnn
            print(
                f"  Paired WNN Clus : scIB={m_w.get('scib_overall', float('nan')):.4f} | "
                f"Bio={m_w.get('bio_score', float('nan')):.4f} | "
                f"ARI={m_w.get('leiden_ari', float('nan')):.4f} | "
                f"F1={m_w.get('lt_f1_rna2atac', float('nan')):.3f}/"
                f"{m_w.get('lt_f1_atac2rna', float('nan')):.3f}"
            )

    if report.ablation_weight_methods is not None:
        print("\n=== Pipeline Ablation: Soft-Weight Propagation (0 Extra API Calls) ===")
        print(report.ablation_weight_methods.to_string(float_format=lambda v: f"{v:.4f}"))

    if report.ablation_denoising is not None:
        print("\n=== Pipeline Ablation: ATAC w-kNN Denoising (0 Extra API Calls) ===")
        print(report.ablation_denoising.to_string(float_format=lambda v: f"{v:.4f}"))

    if report.ablation_k_sweep is not None:
        print("\n=== Pipeline Ablation: Metacell Granularity (K) Sweep ===")
        print(report.ablation_k_sweep.to_string(float_format=lambda v: f"{v:.4f}"))

    if args.html_report and not args.no_html_report:
        try:
            custom_fig_dir = (
                Path(args.output_dir).expanduser() / "figures"
                if (args.output_dir and not args.no_save_figures)
                else None
            )
            html_path = report.generate_html_report(
                Path(args.html_report).expanduser(),
                figures_dir=custom_fig_dir,
            )
            print(f"\nSaved self-contained HTML web report to {html_path}")
            if args.output_dir:
                meta_file = Path(args.output_dir).expanduser() / "metadata.json"
                if meta_file.exists():
                    meta_doc = json.loads(meta_file.read_text(encoding="utf-8"))
                    meta_doc["html_report"] = str(html_path)
                    meta_doc["figures"] = {k: str(v) for k, v in report.figure_paths.items()}
                    tmp_meta = meta_file.with_name(f"{meta_file.name}.{os.getpid()}.tmp")
                    try:
                        tmp_meta.write_text(json.dumps(meta_doc, indent=2), encoding="utf-8")
                        tmp_meta.replace(meta_file)
                    except Exception:
                        tmp_meta.unlink(missing_ok=True)
                        raise
        except Exception as exc:
            print(
                f"\nWarning: HTML report generation failed ({type(exc).__name__}: {exc}); "
                "benchmark CSV tables and embeddings were preserved."
            )
    elif report.html_report_path is not None:
        print(f"\nSaved self-contained HTML web report to {report.html_report_path}")

    if report.figure_paths:
        fig_parent = next(iter(report.figure_paths.values())).parent
        print(f"Saved {len(report.figure_paths)} standalone slide PNG figure(s) to {fig_parent}")

    if args.output_dir:
        print(f"Saved full benchmark tables, metadata, and embeddings to {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rna2atac",
        description="Predict single-cell ATAC profiles from human scRNA-seq via AlphaGenome 2.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mock = sub.add_parser("mock-demo", help="Run end-to-end prototype demo on synthetic data.")
    p_mock.add_argument("--backend", default="ag2", choices=["ag2", "sequoia"])
    p_mock.add_argument("--n-cells", type=int, default=600)
    p_mock.add_argument("--n-genes", type=int, default=300)
    p_mock.add_argument("--n-peaks", type=int, default=120)
    p_mock.add_argument("--target-k", type=int, default=12)
    p_mock.add_argument("--min-cells-per-metacell", type=int, default=15)
    p_mock.add_argument("--sampling", default="core", choices=["core", "random"])
    p_mock.add_argument("--protocol", default=None)
    p_mock.add_argument(
        "--weight-method",
        default="knn_diffusion",
        choices=["knn_diffusion", "topk_rbf", "gmm", "hard"],
    )
    p_mock.add_argument("--top-m", type=int, default=4)
    p_mock.add_argument("--max-workers", type=int, default=1)
    p_mock.add_argument("--cache-dir", type=str, default=None)
    p_mock.add_argument("--output", type=str, default=None)
    p_mock.add_argument("--seed", type=int, default=42)
    p_mock.set_defaults(func=_cmd_mock_demo)

    p_pred = sub.add_parser("predict", help="Run RNA->ATAC prediction via live AlphaGenome 2 API.")
    p_pred.add_argument("--rna-h5ad", required=True, help="Path to human scRNA-seq .h5ad file.")
    p_pred.add_argument("--peaks-bed", required=True, help="Path to target peaks BED/TSV file.")
    p_pred.add_argument(
        "--output",
        default=None,
        help="Output path for predicted ATAC .h5ad (optional with --dry-run).",
    )
    p_pred.add_argument(
        "--counts-layer", default=None, help="Layer holding raw integer UMI counts."
    )
    p_pred.add_argument("--gene-id-col", default=None, help="Column in .var with Ensembl gene IDs.")
    p_pred.add_argument("--target-k", type=int, default=20, help="Target number of metacells.")
    p_pred.add_argument(
        "--min-cells-per-metacell",
        type=int,
        default=15,
        help="Minimum cells per metacell before kNN cluster merging (default: 15).",
    )
    p_pred.add_argument(
        "--sampling",
        default="core",
        choices=["core", "random"],
        help="How to pick <=256 conditioning cells per metacell: 'core' (nearest centroid) or 'random'.",
    )
    p_pred.add_argument(
        "--protocol",
        default="10x_scatac",
        help=(
            "SC_ATAC protocol channel ('10x_scatac' [cellranger, default], '10x_scatac_all', "
            "'10x_scatac_bowtie2', 'share_seq', 'easy_sci_atac', 'sci_atac', 'mean_all', or 'regex:...')."
        ),
    )
    p_pred.add_argument(
        "--peak-agg",
        default="mean",
        choices=["mean", "sum", "max"],
        help="Signal aggregation over bins inside each target peak (default: mean).",
    )
    p_pred.add_argument(
        "--weight-method",
        default="knn_diffusion",
        choices=["knn_diffusion", "topk_rbf", "gmm", "hard"],
        help="Soft cell-to-metacell propagation weight method (default: knn_diffusion).",
    )
    p_pred.add_argument(
        "--top-m",
        type=int,
        default=4,
        help="Max metacells contributing soft weight to each single cell (default: 4).",
    )
    p_pred.add_argument(
        "--window-length",
        type=int,
        default=1_048_576,
        help="AlphaGenome 2 genomic prediction window size in bp (default: 1048576).",
    )
    p_pred.add_argument(
        "--edge-margin",
        type=int,
        default=32_768,
        help="Minimum distance from window boundary to any packed peak in bp (default: 32768).",
    )
    p_pred.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Concurrent AG2 API worker threads (default: 1).",
    )
    p_pred.add_argument(
        "--cache-dir",
        default="cache/ag2_sc_atac",
        help="Content-addressed disk cache directory for AG2 predictions.",
    )
    p_pred.add_argument(
        "--dry-run", action="store_true", help="Estimate API budget without calling AG2."
    )
    p_pred.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_pred.set_defaults(func=_cmd_predict)

    p_bench = sub.add_parser(
        "benchmark",
        help="Run the generic single- or multi-sample disjoint 50/50 multiome integration benchmark.",
    )
    p_bench.add_argument("--h5mu", default=None, help="Path to a MuData/muon .h5mu multiome file.")
    p_bench.add_argument("--rna-h5ad", default=None, help="Path to scRNA-seq .h5ad file.")
    p_bench.add_argument("--atac-h5ad", default=None, help="Path to scATAC-seq .h5ad file.")
    p_bench.add_argument("--rna-mod-key", default=None, help="RNA modality key inside .h5mu.")
    p_bench.add_argument("--atac-mod-key", default=None, help="ATAC modality key inside .h5mu.")
    p_bench.add_argument(
        "--sample-key", default=None, help=".obs column identifying samples/donors."
    )
    p_bench.add_argument(
        "--cell-type-key",
        default="cell_type",
        help=".obs column with cell-type labels (if missing or 'none', label-based metrics are "
        "skipped with a warning unless --auto-cluster-cell-types is used on a single-sample dataset).",
    )
    p_bench.add_argument(
        "--auto-cluster-cell-types",
        action="store_true",
        help="When cell-type labels are absent on a single-sample dataset, cluster the paired "
        "multiome (RNA PCA + ATAC LSI Leiden) first to generate proxy cluster labels.",
    )
    p_bench.add_argument(
        "--auto-cluster-modality",
        default="wnn",
        choices=["wnn", "joint", "rna", "atac"],
        help="Modality/method used for --auto-cluster-cell-types (default: wnn via Muon WNN).",
    )
    p_bench.add_argument(
        "--auto-cluster-resolution",
        type=float,
        default=0.6,
        help="Leiden resolution for --auto-cluster-cell-types (default: 0.6).",
    )
    p_bench.add_argument(
        "--no-wnn-clusters",
        action="store_true",
        help="Disable unbiased Paired Multiome WNN cluster-label evaluation alongside provided labels.",
    )
    p_bench.add_argument(
        "--wnn-resolution",
        type=float,
        default=0.6,
        help="Leiden resolution for unbiased Paired Multiome WNN gold-standard clusters (default: 0.6).",
    )
    p_bench.add_argument(
        "--rna-counts-layer",
        default=None,
        help="RNA .layers key holding raw integer UMI counts (omit if RNA .X already holds raw counts).",
    )
    p_bench.add_argument(
        "--atac-counts-layer",
        default=None,
        help="ATAC .layers key holding raw peak/fragment counts (omit if ATAC .X already holds raw counts).",
    )
    p_bench.add_argument(
        "--gene-id-col",
        default=None,
        help="Column in RNA .var with human Ensembl IDs (ENSG...) when .var_names are gene symbols.",
    )
    p_bench.add_argument(
        "--gene-annotation",
        default=None,
        help="Optional GTF/GFF/BED/TSV file to populate rna.var['interval'] for GeneActivity/GLUE.",
    )
    p_bench.add_argument(
        "--setups",
        default="both",
        choices=["both", "per_sample", "all_independent"],
        help="Multi-sample benchmark setups to run (default: both).",
    )
    p_bench.add_argument(
        "--window-selection",
        default="shared_atac",
        choices=["shared_atac", "per_sample_for_setup1"],
        help="Reuse pooled Half-B ATAC windows across Setup 1 & 2 ('shared_atac', 50%% fewer calls) "
        "or select isolated windows per sample in Setup 1.",
    )
    p_bench.add_argument(
        "--atac-fraction",
        type=float,
        default=0.5,
        help="Fraction of cells assigned to the ATAC-only half in the disjoint split (default: 0.5).",
    )
    p_bench.add_argument(
        "--no-encode-ccres",
        action="store_true",
        help="Use native ATAC peaks instead of mapping onto universal ENCODE Registry V4 GRCh38 cCREs.",
    )
    p_bench.add_argument(
        "--encode-ccre-dir",
        default="data/encode_ccres",
        help="Cache directory for downloading/reading the ENCODE V4 GRCh38 cCRE catalog.",
    )
    p_bench.add_argument(
        "--ccre-classes",
        default="dELS",
        help="Comma-separated ENCODE cCRE classes to select for integration (default: dELS).",
    )
    p_bench.add_argument(
        "--max-windows",
        type=int,
        default=6,
        help="Max number of 1-Mb AlphaGenome 2 genomic windows selected across the genome "
        "(default: 6; total AG2 API calls = sum_s K_s * windows, scoring up to "
        "--max-ccres-per-window enhancers per 1-Mb window).",
    )
    p_bench.add_argument(
        "--max-ccres-per-window",
        type=int,
        default=150,
        help="Max target cCREs/peaks retained inside each selected 1-Mb genomic window (default: 150).",
    )
    p_bench.add_argument(
        "--target-k-per-sample",
        type=int,
        default=None,
        help="Fixed metacell count K per sample (default: None, auto-scaled via --cells-per-metacell).",
    )
    p_bench.add_argument(
        "--cells-per-metacell",
        type=int,
        default=80,
        help="Target RNA cells per metacell for adaptive K sizing when --target-k-per-sample is unset (default: 80).",
    )
    p_bench.add_argument(
        "--min-k-per-sample",
        type=int,
        default=8,
        help="Lower bound on adaptive metacells K per sample (default: 8).",
    )
    p_bench.add_argument(
        "--max-k-per-sample",
        type=int,
        default=30,
        help="Upper bound on adaptive metacells K per sample (default: 30).",
    )
    p_bench.add_argument(
        "--min-cells-per-metacell",
        type=int,
        default=15,
        help="Minimum cells per metacell before kNN cluster merging (default: 15).",
    )
    p_bench.add_argument(
        "--sampling",
        default="core",
        choices=["core", "random"],
        help="How to sample <=256 conditioning cells per metacell: 'core' (nearest centroid) or 'random'.",
    )
    p_bench.add_argument(
        "--weight-method",
        default="knn_diffusion",
        choices=["knn_diffusion", "topk_rbf", "gmm", "hard"],
        help="Soft cell-to-metacell propagation weight method (default: knn_diffusion).",
    )
    p_bench.add_argument(
        "--top-m",
        type=int,
        default=4,
        help="Max metacells contributing soft weight per single cell (default: 4).",
    )
    p_bench.add_argument(
        "--protocol",
        default="10x_scatac",
        help="AlphaGenome 2 SC_ATAC protocol channel (default: 10x_scatac).",
    )
    p_bench.add_argument(
        "--no-denoise",
        action="store_true",
        help="Disable ATAC-only weighted-kNN diffusion denoising prior to integration.",
    )
    p_bench.add_argument(
        "--include-raw-atac",
        action="store_true",
        help="Also run all integration strategies on raw un-denoised ATAC alongside denoised ATAC.",
    )
    p_bench.add_argument(
        "--feature-scaling",
        default="per_modality",
        choices=["per_modality", "per_batch"],
        help="Z-score feature scaling scope before SVD/CCA/Harmony (default: per_modality).",
    )
    p_bench.add_argument(
        "--n-components",
        type=int,
        default=20,
        help="Latent embedding dimensionality for PCA/LSI/CCA/SVD/Spectral (default: 20).",
    )
    p_bench.add_argument(
        "--harmony-theta",
        type=float,
        default=2.0,
        help="Harmony diversity clustering penalty theta (default: 2.0).",
    )
    p_bench.add_argument(
        "--no-snapatac2",
        action="store_true",
        help="Skip SnapATAC2 cosine spectral embedding methods.",
    )
    p_bench.add_argument(
        "--no-ot",
        action="store_true",
        help="Skip POT Sinkhorn Optimal Transport alignment methods.",
    )
    p_bench.add_argument(
        "--include-glue",
        action="store_true",
        help="Include Strategy 4 scglue (GLUE) neural baseline (slower; requires torch + scglue).",
    )
    p_bench.add_argument(
        "--glue-max-epochs",
        type=int,
        default=80,
        help="Max training epochs for GLUE when --include-glue is set (default: 80).",
    )
    p_bench.add_argument(
        "--run-open-ccre",
        action="store_true",
        help="Also run unbiased open-vs-closed ENCODE cCRE peak-overlap & cross-CT specificity benchmark.",
    )
    p_bench.add_argument(
        "--open-ccre-chroms",
        default="chr22",
        help="Comma-separated chromosomes for --run-open-ccre (default: chr22).",
    )
    p_bench.add_argument(
        "--open-ccre-max-windows",
        type=int,
        default=None,
        help="Optional cap on 1-Mb windows evaluated in --run-open-ccre (default: all windows on --open-ccre-chroms).",
    )
    p_bench.add_argument(
        "--run-ablations",
        action="store_true",
        help="Run paired Half-A soft-weight propagation and ATAC w-kNN denoising ablations (0 extra API calls).",
    )
    p_bench.add_argument(
        "--ablation-k-values",
        default="",
        help="Optional comma-separated metacell counts per sample for a K-sweep ablation (e.g. '7,15,30').",
    )
    p_bench.add_argument(
        "--cache-dir",
        default="cache/multiome_benchmark_v3",
        help="Content-addressed disk cache directory shared across samples/reruns (default: cache/multiome_benchmark_v3).",
    )
    p_bench.add_argument(
        "--output-dir",
        default="results/multiome_benchmark",
        help="Output directory for CSV tables, embeddings .npz, HTML report, and slide PNGs.",
    )
    p_bench.add_argument(
        "--log-file",
        default=None,
        help="Path for detailed execution log (scGLUE per-epoch output, Harmony, WNN). "
        "Defaults to <output-dir>/benchmark.log during real runs; console shows concise timestamped milestones.",
    )
    p_bench.add_argument(
        "--html-report",
        default=None,
        help="Optional custom path for the self-contained HTML web report "
        "(defaults to <output-dir>/benchmark_report.html).",
    )
    p_bench.add_argument(
        "--no-html-report",
        action="store_true",
        help="Skip generating the self-contained HTML web report.",
    )
    p_bench.add_argument(
        "--no-save-figures",
        action="store_true",
        help="Skip exporting standalone 220-DPI PNG slide figures into <output-dir>/figures/.",
    )
    p_bench.add_argument(
        "--no-umap",
        action="store_true",
        help="Skip computing UMAP plots inside the HTML web report.",
    )
    p_bench.add_argument("--report-title", default=None, help="Custom HTML web report title.")
    p_bench.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Concurrent AG2 API worker threads per sample (default: 4).",
    )
    p_bench.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview metacells, selected 1-Mb windows, and exact AG2 API call budget without making API calls.",
    )
    p_bench.add_argument(
        "--resume",
        action="store_true",
        help="Resume from completed Setup 1 sample checkpoints (setup1_per_sample.csv) and/or Setup 2 "
        "checkpoints (setup2_all_independent.csv + setup2_embeddings.npz) in --output-dir, skipping "
        "finished stages while still producing the full combined HTML report and figures. "
        "When combined with --include-glue against a non-GLUE checkpoint, runs ONLY S4_GLUE and "
        "merges it into existing Setup 1/2 results.",
    )
    p_bench.add_argument(
        "--report-only",
        action="store_true",
        help="Skip all data loading and benchmark runs; reload saved tables & embeddings from "
        "--output-dir and regenerate benchmark_report.html and standalone PNG figures only.",
    )
    p_bench.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_rep = sub.add_parser(
        "report",
        help="Regenerate HTML report & 220-DPI slide PNGs from an existing benchmark --output-dir.",
    )
    p_rep.add_argument(
        "--output-dir",
        required=True,
        help="Existing benchmark output directory containing CSV tables, embeddings .npz, and metadata.json.",
    )
    p_rep.add_argument(
        "--html-report",
        default=None,
        help="Optional custom path for the HTML web report (defaults to <output-dir>/benchmark_report.html).",
    )
    p_rep.add_argument(
        "--no-save-figures",
        action="store_true",
        help="Skip exporting standalone 220-DPI PNG slide figures into <output-dir>/figures/.",
    )
    p_rep.add_argument(
        "--no-umap",
        action="store_true",
        help="Skip computing UMAP plots inside the HTML web report.",
    )
    p_rep.add_argument(
        "--max-umap-cells",
        type=int,
        default=8000,
        help="Maximum cells subsampled per UMAP panel (default: 8000).",
    )
    p_rep.add_argument("--report-title", default=None, help="Custom HTML web report title.")
    p_rep.add_argument("--seed", type=int, default=None, help="Optional UMAP random seed override.")
    p_rep.set_defaults(func=_cmd_report)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
