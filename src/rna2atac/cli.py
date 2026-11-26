"""Command-line interface for the RNA-to-ATAC AlphaGenome 2 prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad

from rna2atac.ag2_client import MockAlphaGenome2Predictor
from rna2atac.api import RNA2ATAC
from rna2atac.mock_data import generate_mock_multiome


def _cmd_mock_demo(args: argparse.Namespace) -> None:
    print("Generating synthetic human multiome dataset...")
    mock = generate_mock_multiome(
        n_cells=args.n_cells,
        n_genes=args.n_genes,
        n_peaks=args.n_peaks,
        seed=args.seed,
    )
    predictor = MockAlphaGenome2Predictor(
        peaks_df=mock.peaks_df,
        tf_to_peak_weights=mock.tf_to_peak_weights,
        constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
        protocol=args.protocol,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    model = RNA2ATAC(
        mock.rna,
        mock.peaks_df,
        predictor=predictor,
        protocol=args.protocol,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    model.build_metacells(target_k=args.target_k, weight_method=args.weight_method, top_m=args.top_m)
    model.pack_windows()

    print("\n=== API Budget Summary ===")
    print(json.dumps(model.budget_summary().to_dict(), indent=2))

    model.predict(show_progress=False)
    print(
        f"Mock predictor stats: calls={predictor.api_calls_made}, cache_hits={predictor.cache_hits}, "
        f"protocol={args.protocol}"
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


def _cmd_predict(args: argparse.Namespace) -> None:
    rna = ad.read_h5ad(args.rna_h5ad)
    model = RNA2ATAC(
        rna,
        args.peaks_bed,
        counts_layer=args.counts_layer,
        gene_id_col=args.gene_id_col,
        protocol=args.protocol,
        cache_dir=args.cache_dir,
        seed=args.seed,
    )
    model.build_metacells(target_k=args.target_k, weight_method=args.weight_method, top_m=args.top_m)
    model.pack_windows(window_length=args.window_length)

    print("\n=== API Budget Summary ===")
    print(json.dumps(model.budget_summary().to_dict(), indent=2))
    if args.dry_run:
        print("Dry run complete (no AlphaGenome 2 API calls were made).")
        return

    model.predict()
    out_path = model.save(args.output)
    print(f"Saved predicted single-cell ATAC AnnData to {out_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rna2atac",
        description="Predict single-cell ATAC profiles from human scRNA-seq via AlphaGenome 2.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_mock = sub.add_parser("mock-demo", help="Run end-to-end prototype demo on synthetic data.")
    p_mock.add_argument("--n-cells", type=int, default=600)
    p_mock.add_argument("--n-genes", type=int, default=300)
    p_mock.add_argument("--n-peaks", type=int, default=120)
    p_mock.add_argument("--target-k", type=int, default=12)
    p_mock.add_argument(
        "--protocol",
        default="10x_scatac",
        choices=[
            "10x_scatac",
            "10x_scatac_cellranger",
            "10x_scatac_bowtie2",
            "10x_scatac_all",
            "share_seq",
            "easy_sci_atac",
            "sci_atac",
            "mean_all",
        ],
    )
    p_mock.add_argument(
        "--weight-method",
        default="knn_diffusion",
        choices=["knn_diffusion", "topk_rbf", "gmm", "hard"],
    )
    p_mock.add_argument("--top-m", type=int, default=4)
    p_mock.add_argument("--cache-dir", type=str, default=None)
    p_mock.add_argument("--output", type=str, default=None)
    p_mock.add_argument("--seed", type=int, default=42)
    p_mock.set_defaults(func=_cmd_mock_demo)

    p_pred = sub.add_parser("predict", help="Run RNA->ATAC prediction via live AlphaGenome 2 API.")
    p_pred.add_argument("--rna-h5ad", required=True, help="Path to human scRNA-seq .h5ad file.")
    p_pred.add_argument("--peaks-bed", required=True, help="Path to target peaks BED/TSV file.")
    p_pred.add_argument("--output", required=True, help="Output path for predicted ATAC .h5ad.")
    p_pred.add_argument("--counts-layer", default=None, help="Layer holding raw integer UMI counts.")
    p_pred.add_argument("--gene-id-col", default=None, help="Column in .var with Ensembl gene IDs.")
    p_pred.add_argument("--target-k", type=int, default=20, help="Target number of metacells.")
    p_pred.add_argument(
        "--protocol",
        default="10x_scatac",
        help=(
            "SC_ATAC protocol channel ('10x_scatac' [cellranger, default], '10x_scatac_all', "
            "'10x_scatac_bowtie2', 'share_seq', 'easy_sci_atac', 'sci_atac', 'mean_all', or 'regex:...')."
        ),
    )
    p_pred.add_argument(
        "--weight-method",
        default="knn_diffusion",
        choices=["knn_diffusion", "topk_rbf", "gmm", "hard"],
    )
    p_pred.add_argument("--top-m", type=int, default=4)
    p_pred.add_argument("--window-length", type=int, default=1_048_576)
    p_pred.add_argument("--cache-dir", default="cache/ag2_sc_atac")
    p_pred.add_argument("--dry-run", action="store_true", help="Estimate API budget without calling AG2.")
    p_pred.add_argument("--seed", type=int, default=42)
    p_pred.set_defaults(func=_cmd_predict)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
