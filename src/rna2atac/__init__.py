"""RNA-to-ATAC prediction prototype supporting AlphaGenome 2 and Sequoia backends."""

from rna2atac import _blas_guard as _blas_guard  # noqa: F401  # must precede numpy/scipy imports
from rna2atac.ag2_client import (
    AlphaGenome2Predictor,
    BaseATACPredictor,
    BaseWindowATACPredictor,
    MetacellPredictionResult,
    MockAlphaGenome2Predictor,
    select_sc_atac_track_indices,
)
from rna2atac.api import RNA2ATAC
from rna2atac.benchmark_suite import (
    BenchmarkConfig,
    MultiomeBenchmarkResult,
    PairedWNNGoldStandard,
    PerSamplePredictionResult,
    cluster_paired_multiome_wnn,
    compute_paired_wnn_gold_standard,
    load_benchmark_result,
    load_multiome_input,
    predict_per_sample,
    run_multiome_benchmark,
)
from rna2atac.ccres import (
    annotate_ccre_peak_overlaps,
    download_encode_ccres,
    load_encode_ccres,
    map_atac_to_ccres,
    select_da_ccre_windows,
    select_genome_wide_ccres,
    select_unbiased_ccres,
)
from rna2atac.datasets import (
    MultiomeDataset,
    annotate_pbmc_cell_types,
    download_10x_pbmc_h5,
    load_10x_multiome_pbmc,
    read_10x_multiome_h5,
    select_dense_pilot_peaks,
)
from rna2atac.denoise import (
    build_wknn_transition_matrix,
    compute_atac_lsi_embedding,
    denoise_atac_wknn,
    diffuse_matrix,
)
from rna2atac.disjoint_benchmark import (
    DisjointIntegrationResult,
    DisjointMultiomeSplit,
    add_scib_minmax_scores,
    evaluate_disjoint_integration,
    run_disjoint_vertical_benchmark,
    split_multiome_disjoint,
)
from rna2atac.evaluate import (
    OpenCCRERecoveryResult,
    evaluate_open_ccre_recovery,
    evaluate_predictions,
)
from rna2atac.integrate import (
    IntegrationResult,
    compute_gene_activity,
    evaluate_cross_modal_embedding,
    run_cross_modal_integration_benchmark,
)
from rna2atac.intervals import (
    PackedWindow,
    estimate_api_budget,
    pack_peaks_into_intervals,
    parse_peaks,
)
from rna2atac.metacells import MetacellResult, build_metacells, compute_soft_weights
from rna2atac.mock_data import MockMultiomeData, generate_mock_multiome
from rna2atac.pipeline import PipelineResult, repropagate_with_method, run_rna2atac_pipeline
from rna2atac.prep import PreparedRNA, prepare_rna_anndata
from rna2atac.propagate import PropagationScale, propagate_to_single_cells
from rna2atac.report_html import generate_benchmark_html_report
from rna2atac.sequoia_client import (
    MockSequoiaAccessibilityModel,
    MockSequoiaATACPredictor,
    SequoiaAccessibilityProtocol,
    SequoiaATACPredictor,
    SequoiaModelBundle,
    extract_peak_one_hot_windows,
    extract_sequoia_tf_expression,
    load_sequoia_motif_matrix,
    load_sequoia_peak_embeddings,
    smooth_tf_expression_knn,
    write_mock_genome_fasta,
)

__version__ = "0.1.0"

__all__ = [
    "RNA2ATAC",
    "AlphaGenome2Predictor",
    "BaseATACPredictor",
    "BaseWindowATACPredictor",
    "BenchmarkConfig",
    "DisjointIntegrationResult",
    "DisjointMultiomeSplit",
    "IntegrationResult",
    "MetacellPredictionResult",
    "MetacellResult",
    "MockAlphaGenome2Predictor",
    "MockMultiomeData",
    "MockSequoiaATACPredictor",
    "MockSequoiaAccessibilityModel",
    "MultiomeBenchmarkResult",
    "MultiomeDataset",
    "OpenCCRERecoveryResult",
    "PackedWindow",
    "PairedWNNGoldStandard",
    "PerSamplePredictionResult",
    "PipelineResult",
    "PreparedRNA",
    "PropagationScale",
    "SequoiaATACPredictor",
    "SequoiaAccessibilityProtocol",
    "SequoiaModelBundle",
    "add_scib_minmax_scores",
    "annotate_ccre_peak_overlaps",
    "annotate_pbmc_cell_types",
    "build_metacells",
    "build_wknn_transition_matrix",
    "cluster_paired_multiome_wnn",
    "compute_atac_lsi_embedding",
    "compute_gene_activity",
    "compute_paired_wnn_gold_standard",
    "compute_soft_weights",
    "denoise_atac_wknn",
    "diffuse_matrix",
    "download_10x_pbmc_h5",
    "download_encode_ccres",
    "estimate_api_budget",
    "evaluate_cross_modal_embedding",
    "evaluate_disjoint_integration",
    "evaluate_open_ccre_recovery",
    "evaluate_predictions",
    "extract_peak_one_hot_windows",
    "extract_sequoia_tf_expression",
    "generate_benchmark_html_report",
    "generate_mock_multiome",
    "load_10x_multiome_pbmc",
    "load_benchmark_result",
    "load_encode_ccres",
    "load_multiome_input",
    "load_sequoia_motif_matrix",
    "load_sequoia_peak_embeddings",
    "map_atac_to_ccres",
    "pack_peaks_into_intervals",
    "parse_peaks",
    "predict_per_sample",
    "prepare_rna_anndata",
    "propagate_to_single_cells",
    "read_10x_multiome_h5",
    "repropagate_with_method",
    "run_cross_modal_integration_benchmark",
    "run_disjoint_vertical_benchmark",
    "run_multiome_benchmark",
    "run_rna2atac_pipeline",
    "select_da_ccre_windows",
    "select_dense_pilot_peaks",
    "select_genome_wide_ccres",
    "select_sc_atac_track_indices",
    "select_unbiased_ccres",
    "smooth_tf_expression_knn",
    "split_multiome_disjoint",
    "write_mock_genome_fasta",
]
