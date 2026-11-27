# `rna2atac` Architecture, Submodule API Reference & File Linkage Guide

This document provides a complete reference for the `rna2atac` repository (`27` Python files total: `20` package submodules under `src/rna2atac/`, `1` standalone runner under `scripts/`, and `6` test suites under `tests/`):

- **Part 1:** Every submodule of `rna2atac` and every class, dataclass, protocol, method, and function defined inside it.
- **Part 2:** Every Python file in the repository and how it links to submodules, classes, and methods (upstream dependencies, downstream consumers, and end-to-end runtime call chains).

---

## High-Level Architecture & Dependency Graph

The package is organized into six clean architectural layers with no circular runtime dependencies (`report_html.py` uses `TYPE_CHECKING`-only type imports and is lazily imported from `MultiomeBenchmarkResult.generate_html_report`):

```mermaid
flowchart TD
    subgraph L0["Layer 0: Foundation"]
        M["_matrix.py"]
        IV["intervals.py"]
    end

    subgraph L1["Layer 1: Data, Features & Preprocessing"]
        PR["prep.py"]
        MC["metacells.py"]
        PP["propagate.py"]
        DN["denoise.py"]
        CC["ccres.py"]
        DS["datasets.py"]
        MK["mock_data.py"]
    end

    subgraph L2["Layer 2: Prediction Backends"]
        AG["ag2_client.py"]
        SQ["sequoia_client.py"]
    end

    subgraph L3["Layer 3: Evaluation & Integration"]
        EV["evaluate.py"]
        IN["integrate.py"]
        DJ["disjoint_benchmark.py"]
    end

    subgraph L4["Layer 4: High-Level Orchestration & Reporting"]
        AP["api.py (RNA2ATAC)"]
        PL["pipeline.py"]
        BS["benchmark_suite.py"]
        RH["report_html.py"]
    end

    subgraph L5["Layer 5: Entry Points & Facade"]
        INIT["__init__.py"]
        CLI["cli.py"]
        SCR["scripts/run_multiome_benchmark.py"]
    end

    PR --> M
    MC --> M
    PP --> M
    DN --> M
    MK --> M
    DS --> M
    DS --> IV
    CC --> M
    CC --> IV
    CC --> DN

    AG --> M
    AG --> IV
    SQ --> M
    SQ --> IV
    SQ --> AG

    EV --> M
    EV --> CC
    IN --> M
    IN --> DN
    IN --> IV
    DJ --> M
    DJ --> DN
    DJ --> IN
    DJ --> IV

    AP --> PR
    AP --> MC
    AP --> PP
    AP --> IV
    AP --> AG
    AP --> SQ
    AP --> EV
    AP --> IN

    PL --> PR
    PL --> MC
    PL --> PP
    PL --> IV
    PL --> AG

    BS --> M
    BS --> IV
    BS --> MC
    BS --> DN
    BS --> CC
    BS --> AG
    BS --> AP
    BS --> EV
    BS --> DJ
    BS --> RH

    CLI --> AP
    CLI --> BS
    CLI --> AG
    CLI --> SQ
    CLI --> MK
    SCR --> CLI
```

### Predictor Backend Class Hierarchy

```mermaid
classDiagram
    class BaseATACPredictor {
        <<abstract>>
        +backend_name: str
        +default_protocol: str
        +requires_windows: bool
        +requires_ensembl_ids: bool
        +max_conditioning_cells: int | None
        +supports_direct_single_cell: bool
        +predictor_id: str
        +extra_cache_params() dict
        +predict_metacell_peaks_all_channels()* MetacellPredictionResult
        +predict_metacell_peaks() ndarray
    }

    class BaseWindowATACPredictor {
        <<abstract>>
        +_predict_window_track()* TrackData
        +_metadata_cache_path() Path | None
        +_cache_path() Path | None
        +predict_metacell_peaks_all_channels() MetacellPredictionResult
    }

    class AlphaGenome2Predictor {
        +model_version: str | None
        +extra_cache_params() dict
        +encode_cells_diagnostic() ndarray
        +_ensure_client() DnaClient
        +_predict_window_track() TrackData
    }

    class MockAlphaGenome2Predictor {
        +MOCK_PROTOCOLS: tuple
        +extra_cache_params() dict
        +_infer_latent_program_from_rna() ndarray
        +_deterministic_call_rng() Generator
        +_predict_window_track() TrackData
    }

    class SequoiaATACPredictor {
        +predict_metacell_peaks_all_channels() MetacellPredictionResult
        +predict_cells() AnnData
        +_ensure_bundle() SequoiaModelBundle
        +_score_matrix() ndarray
        +_score_matrix_torch() ndarray
        +_score_matrix_numpy() ndarray
    }

    class MockSequoiaATACPredictor {
        +__init__()
    }

    BaseATACPredictor <|-- BaseWindowATACPredictor
    BaseWindowATACPredictor <|-- AlphaGenome2Predictor
    BaseWindowATACPredictor <|-- MockAlphaGenome2Predictor
    BaseATACPredictor <|-- SequoiaATACPredictor
    SequoiaATACPredictor <|-- MockSequoiaATACPredictor
```

---

## Part 1 — Submodules of `rna2atac` & Class / Method Reference

Below is every submodule inside `src/rna2atac/`, organized by layer, listing all classes, dataclasses, protocols, methods, and functions.

---

### 1.1 Package Facade — `rna2atac.__init__`
- **File:** [\_\_init\_\_.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/__init__.py) (`160` lines)
- **Role:** Public top-level namespace (`__version__ = "0.1.0"`) re-exporting `71` symbols in `__all__` from 17 submodules so users can write `import rna2atac; rna2atac.RNA2ATAC(...)` or `rna2atac.run_multiome_benchmark(...)`.
- **Classes / Functions defined directly:** None (pure re-export facade).

---

### 1.2 Layer 0 — Foundation Utilities

#### `rna2atac._matrix`
- **File:** [\_matrix.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py) (`127` lines)
- **Role:** Strictly typed matrix/table conversion, normalization, and label-validation primitives shared across the entire package.
- **Type aliases:** `Float64Array`, `Float32Array`, `Int64Array`
- **Functions:**
  - `as_csr_matrix(matrix, *, dtype=None, copy=False)` ([L22](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py#L22)) — Coerce dense/sparse/AnnData `.X` to `scipy.sparse.csr_matrix`.
  - `as_dense_float64(matrix)` ([L49](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py#L49)) — Convert sparse or dense matrix to contiguous 2D `float64` ndarray.
  - `as_dataframe(table)` ([L68](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py#L68)) — Narrow `.obs`/`.var` union types to concrete `pd.DataFrame`.
  - `l2_normalize_rows(matrix, *, eps=1e-9)` ([L75](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py#L75)) — Unit L2-normalize rows safely (zero rows stay finite).
  - `column_zscore(matrix, *, eps=1e-6)` ([L89](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py#L89)) — Per-column z-score (constant columns become `0.0`).
  - `valid_label_mask(raw_labels)` ([L111](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py#L111)) — Return `(valid_mask, cleaned_str_labels)` filtering out `NaN`, `None`, empty strings, and `"nan"`/`"none"`/`"<na>"` placeholders.

#### `rna2atac.intervals`
- **File:** [intervals.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py) (`414` lines)
- **Role:** Peak coordinate parsing (BED/TSV, DataFrame, or coordinate strings) and greedy minimal 1-Mb window packing for AlphaGenome 2.
- **Constants:** `GRCH38_CHROM_LENGTHS`, `_GRCH38_MITO_LENGTHS`, `SUPPORTED_WINDOW_LENGTHS`
- **Classes:**
  - `PackedWindow` (`@dataclass(frozen=True)`, [L61](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L61)) — Immutable genomic window (`window_id`, `interval: genome.Interval`, `peak_indices: tuple[int, ...]`).
    - `.n_peaks` (`@property`, [L75](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L75)) — Number of covered target peaks.
- **Public functions:**
  - `parse_peaks(peaks, *, deduplicate=True)` ([L118](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L118)) — Parse BED/TSV path, DataFrame, scalar coordinate string (`"chr1:100-200"`), or sequence of strings into standardized `(peak_id, chrom, start, end)`.
  - `pack_peaks_into_intervals(peaks_df, *, window_length=1_048_576, edge_margin=32_768, allow_unknown_chroms=False)` ([L257](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L257)) — Greedily cover every peak once with minimal AG2 windows using positional indices; rejects `chrM` and unknown contigs by default.
  - `estimate_api_budget(n_metacells, windows)` ([L400](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L400)) — Return dict of `n_metacells`, `n_windows`, `n_peaks`, `total_api_calls`.
- **Internal helpers:** `_empty_peaks_dataframe` ([L80](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L80)), `_validate_and_deduplicate_peaks` ([L92](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L92)), `_clamp_window_to_chrom` ([L240](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py#L240)).

---

### 1.3 Layer 1 — Data, Preprocessing, Metacells, Denoising & Feature Selection

#### `rna2atac.prep`
- **File:** [prep.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/prep.py) (`286` lines)
- **Role:** Raw integer UMI validation, Ensembl/symbol deduplication (summing counts across duplicate genes in `int64`), and Scanpy log-normalization / HVG / PCA / kNN preprocessing.
- **Classes:**
  - `PreparedRNA` (`@dataclass`, [L18](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/prep.py#L18)) — Holds aligned `analysis_adata` (log1p + PCA + kNN) and `raw_counts_adata` (`int32` CSR raw counts).
- **Public functions:**
  - `prepare_rna_anndata(adata, *, counts_layer=None, gene_id_col=None, require_ensembl_ids=True, min_genes_per_cell=1, n_top_genes=2000, n_pcs=30, n_neighbors=15, random_state=42)` ([L162](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/prep.py#L162)) — Validate raw UMI counts and gene IDs, build `PreparedRNA`.
- **Internal helpers:** `_extract_raw_umi_csr` ([L32](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/prep.py#L32)), `_resolve_unique_gene_ids` ([L73](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/prep.py#L73)).

#### `rna2atac.metacells`
- **File:** [metacells.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py) (`460` lines)
- **Role:** High-resolution Leiden clustering to target $K$ metacells, small-cluster kNN merging, conditioning cell sampling ($\le 256$ cells/metacell for AG2), and soft cell-to-metacell membership matrix $W$.
- **Type aliases:** `SamplingMethod`, `WeightMethod`
- **Classes:**
  - `MetacellResult` (`@dataclass`, [L22](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py#L22)) — Holds `labels`, `metacell_names`, `conditioning_adatas`, `weights` (row-stochastic `csr_matrix`), `weight_method`, `resolution`, `metadata`.
- **Public functions:**
  - `compute_soft_weights(analysis_adata, labels, metacell_names, *, method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0, seed=42)` ([L257](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py#L257)) — Build soft weight matrix $W$ via `"knn_diffusion"`, `"topk_rbf"`, `"gmm"`, or `"hard"`.
  - `build_metacells(analysis_adata, raw_counts_adata, *, target_k=20, max_cells_per_metacell=256, min_cells_per_metacell=15, sampling="core", weight_method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0, enforce_ag2_limit=True, seed=42)` ([L390](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py#L390)) — End-to-end Leiden clustering + merging + conditioning slicing + soft weights.
- **Internal helpers:** `_merge_small_clusters` ([L47](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py#L47)), `_run_leiden_to_target_k` ([L104](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py#L104)), `_select_conditioning_cells` ([L170](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py#L170)), `_sparsify_and_normalize_rows` ([L224](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py#L224)).

#### `rna2atac.propagate`
- **File:** [propagate.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/propagate.py) (`142` lines)
- **Role:** Propagate $(K \times P)$ metacell ATAC predictions to $(N \times P)$ single cells via $W$.
- **Type alias:** `PropagationScale` (`Literal["linear", "log1p"]`)
- **Public functions:**
  - `propagate_to_single_cells(metacell_atac, weights, peaks_df, cell_obs, metacell_names, *, metacell_labels=None, scale="linear", protocol="10x_scatac", weight_method="knn_diffusion")` ([L18](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/propagate.py#L18)) — Validate inputs/weights, compute $W \hat{A}$ (or $\mathrm{expm1}(W \log1p(\hat{A}))$), and return single-cell `AnnData` with `layers["log1p"]`, `layers["zscore"]`, `obsm["metacell_weights"]`, and `uns["rna2atac"]`.

#### `rna2atac.denoise`
- **File:** [denoise.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/denoise.py) (`416` lines)
- **Role:** Strictly ATAC-only TF-IDF/LSI embedding and weighted-kNN Markov diffusion denoising ($M^t X$), including block-diagonal per-sample denoising (`batch_key`) with zero cross-sample leakage.
- **Type alias:** `KernelType` (`Literal["gaussian", "jaccard"]`)
- **Public functions:**
  - `compute_atac_lsi_embedding(atac, *, n_components=30, drop_first_component=True, depth_corr_threshold=0.7, min_cells_per_peak=5, seed=42)` ([L31](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/denoise.py#L31)) — Signac/ArchR log-TF-IDF + TruncatedSVD, dropping depth-correlated LSI-1 using pre-filter library depth.
  - `build_wknn_transition_matrix(embedding, *, k=30, kernel="gaussian", ka=None, metric="cosine", symmetric=True, include_self=True)` ([L99](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/denoise.py#L99)) — Build row-stochastic Gaussian or SNN-Jaccard transition matrix $M$.
  - `diffuse_matrix(transition, matrix, *, n_steps=2)` ([L213](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/denoise.py#L213)) — Apply $M^t X$ via repeated sparse matmuls.
  - `denoise_atac_wknn(atac, *, lsi_source_atac=None, batch_key=None, k=30, n_steps=2, kernel="gaussian", ka=None, n_lsi=30, drop_first_lsi=True, library_norm=True, target_sum=1e4, seed=42)` ([L228](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/denoise.py#L228)) — Full ATAC-only denoising pipeline with per-sample block-diagonal support and singleton-batch protection.

#### `rna2atac.ccres`
- **File:** [ccres.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py) (`665` lines)
- **Role:** ENCODE GRCh38 Registry V4/V3 cCRE downloading, parquet caching, peak-to-cCRE projection, DA window selection, unbiased cCRE sampling, and peak-overlap annotation.
- **Type alias / Constants:** `CCREVersion`, `ENCODE_CCRE_URLS`
- **Public functions:**
  - `download_encode_ccres(version="v4", data_dir="data/encode_ccres", *, force=False)` ([L46](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L46)) — Download and cache official ENCODE SCREEN cCRE BED.
  - `load_encode_ccres(version="v4", data_dir="data/encode_ccres", *, ccre_classes=None)` ([L94](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L94)) — Parse into standardized DataFrame with parquet cache.
  - `map_atac_to_ccres(atac, ccres_df, *, min_overlap_bp=50, drop_empty_ccres=True)` ([L153](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L153)) — Sparse interval-overlap projection of peak-level scATAC onto ENCODE cCREs.
  - `select_genome_wide_ccres(atac_ccre, *, ccre_classes=..., max_windows=6, ...)` ([L312](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L312)) — Active genome-wide cCRE window selection.
  - `select_da_ccre_windows(atac_ccre, *, lsi_source_atac=None, ccre_classes=("dELS",), max_windows=6, ...)` ([L378](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L378)) — Unsupervised ATAC-only differentially accessible 1-Mb window selection.
  - `select_unbiased_ccres(ccres_df, *, chroms=("chr22",), max_windows=None, ...)` ([L527](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L527)) — Unbiased open+closed cCRE selection (zero ATAC filtering).
  - `annotate_ccre_peak_overlaps(ccres_df, measured_atac, *, min_overlap_bp=50)` ([L596](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L596)) — Binary $O(N \log M)$ peak-overlap ground-truth labeling.
- **Internal helpers:** `_classify_ccre_peak_type` ([L34](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L34)), `_enforce_max_windows` ([L286](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py#L286)).

#### `rna2atac.datasets`
- **File:** [datasets.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py) (`497` lines)
- **Role:** Public 10x Genomics Human Multiome PBMC (3k / 10k) downloader with HDF5 integrity checks, Cell Ranger ARC H5 reader, QC filtering, marker-panel cell-type annotation, and pilot peak selection.
- **Constants:** `PBMC_MULTIOME_URLS`, `PBMC_MARKER_PANELS`, `CANONICAL_PBMC_LOCI_GENES`
- **Classes:**
  - `MultiomeDataset` (`@dataclass`, [L67](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L67)) — Holds paired `rna`, `atac`, `h5_path`.
- **Public functions:**
  - `download_10x_pbmc_h5(variant="pbmc_3k", data_dir="data/pbmc_multiome", *, force=False)` ([L89](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L89)) — Atomic download + HDF5 `/matrix` integrity verification.
  - `read_10x_multiome_h5(h5_path)` ([L132](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L132)) — Parse Cell Ranger ARC H5 into paired `int32` CSR RNA + primary-chrom ATAC `AnnData`.
  - `load_10x_multiome_pbmc(variant="pbmc_3k", data_dir="data/pbmc_multiome", *, min_rna_counts=500, ...)` ([L263](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L263)) — Download, load, QC-filter (`%MT <= 20%`), and optionally annotate PBMC.
  - `annotate_pbmc_cell_types(rna, *, resolution=0.6, seed=42)` ([L318](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L318)) — Coarse RNA marker-panel cluster annotation (assigns `"Unknown"` if no markers match).
  - `select_dense_pilot_peaks(atac, rna, *, loci_genes=..., max_windows=10, ...)` ([L412](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L412)) — Select active peaks around canonical immune loci.
- **Internal helpers:** `_validate_10x_h5_integrity` ([L75](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L75)), `_annotate_promoter_vs_distal` ([L208](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py#L208)).

#### `rna2atac.mock_data`
- **File:** [mock_data.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/mock_data.py) (`174` lines)
- **Role:** Deterministic synthetic human paired scRNA + scATAC generator (with valid `ENSG...` IDs, GRCh38 peak coordinates, latent TF regulatory programs, and continuous trajectories) for offline demos and tests.
- **Classes:**
  - `MockMultiomeData` (`@dataclass`, [L16](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/mock_data.py#L16)) — Holds `rna`, `atac`, `peaks_df`, `latent_programs`, `tf_to_peak_weights`.
- **Public functions:**
  - `generate_mock_multiome(n_cells=600, n_genes=300, n_peaks=120, n_programs=5, seed=42)` ([L32](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/mock_data.py#L32)).

---

### 1.4 Layer 2 — Prediction Backends

#### `rna2atac.ag2_client`
- **File:** [ag2_client.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py) (`899` lines)
- **Role:** Abstract predictor base hierarchy, live AlphaGenome 2 gRPC client with retry/backoff/cancellation, thread-safe content-addressed `v3` disk caching (`allow_pickle=False`), protocol channel selection, and bit-identical offline mock predictor.
- **Type aliases:** `ProtocolChoice`, `PeakAggMethod`
- **Classes:**
  - `MetacellPredictionResult` (`@dataclass`, [L55](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L55)) — Raw `(K, P, C)` multi-channel scores, track metadata, metacell names, call & cache-hit counters.
    - `select_protocol(protocol)` ([L68](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L68)) — Collapse `(K, P, C)` to `(K, P)` instantaneously with 0 API calls.
  - `BaseATACPredictor(ABC)` ([L278](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L278)) — Common interface shared by AG2, Sequoia, and mocks.
    - `__init__` ([L288](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L288)), `predictor_id` (`@property`, [L311](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L311)), `extra_cache_params` ([L315](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L315)), `predict_metacell_peaks_all_channels` (`@abstractmethod`, [L320](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L320)), `predict_metacell_peaks` ([L332](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L332)).
  - `BaseWindowATACPredictor(BaseATACPredictor)` ([L354](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L354)) — Implements parallel/sequential `(metacell, window)` execution, atomic `.npz` cache read/write, corrupt-cache recovery, channel-count verification, and fatal-error worker cancellation.
    - `_predict_window_track` (`@abstractmethod`, [L358](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L358)), `_metadata_cache_path` ([L366](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L366)), `_cache_path` ([L387](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L387)), `predict_metacell_peaks_all_channels` ([L424](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L424)).
  - `AlphaGenome2Predictor(BaseWindowATACPredictor)` ([L631](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L631)) — Live AG2 API client (lazy thread-safe `dna_client.create`, exponential backoff on transient gRPC errors, optional `model_version`).
    - `__init__` ([L634](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L634)), `extra_cache_params` ([L655](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L655)), `_ensure_client` ([L658](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L658)), `encode_cells_diagnostic` ([L677](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L677)), `_predict_window_track` ([L691](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L691)).
  - `MockAlphaGenome2Predictor(BaseWindowATACPredictor)` ([L723](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L723)) — Offline 5-channel mock with deterministic per-call RNG.
    - `__init__` ([L779](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L779)), `extra_cache_params` ([L804](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L804)), `_infer_latent_program_from_rna` ([L812](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L812)), `_deterministic_call_rng` ([L830](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L830)), `_predict_window_track` ([L840](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L840)).
- **Public functions:**
  - `select_sc_atac_track_indices(track_metadata, protocol)` ([L115](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L115)) — Resolve protocol alias or regex to channel indices.
  - `pool_all_channels_over_peaks(track, peaks_df, peak_indices, *, agg="mean")` ([L204](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L204)) — Pool 128-bp binned `TrackData` over peak coordinates across all channels.
- **Internal helpers:** `_conditioning_content_digest` ([L77](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L77)), `_is_transient_error` ([L95](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L95)), `_format_track_descriptions` ([L107](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L107)), `_resolve_api_key` ([L612](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py#L612)).

#### `rna2atac.sequoia_client`
- **File:** [sequoia_client.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py) (`2009` lines)
- **Role:** Alternative local peak-level backend wrapping `quadbio/sequoia` Part 1 (`AccessibilityModel`), supporting both metacell workflows and native `direct_single_cell=True` (with optional kNN TF smoothing), precomputed `.npz` peak embeddings, on-the-fly FASTA one-hot backbones, TF-binding motifs, `v4` content-addressed caching, and offline mocks.
- **Classes:**
  - `SequoiaAccessibilityProtocol(Protocol)` (`@runtime_checkable`, [L73](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L73)) — Duck-typed model interface (`embed` [L81](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L81), `__call__` [L84](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L84)).
  - `SequoiaModelBundle` (`@dataclass`, [L141](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L141)) — Packages `accessibility_model`, `tf_names`, `tf_mean`, `tf_std`, `acc_log_lib_reference`, `seq_len`, `sequence_encoder`, `n_covariates`, and auto-computed `model_fingerprint`.
    - `__post_init__` ([L170](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L170)), `from_joint_model` (`@classmethod`, [L193](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L193)), `from_checkpoint` (`@classmethod`, [L250](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L250)).
  - `SequoiaATACPredictor(BaseATACPredictor)` ([L910](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L910)) — Drop-in Sequoia predictor (`requires_windows=False`, `requires_ensembl_ids=False`, `supports_direct_single_cell=True`).
    - Public methods: `__init__` ([L931](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L931)), `predict_metacell_peaks_all_channels` ([L1466](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1466)), `predict_cells` ([L1555](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1555)).
    - Internal methods: `_ensure_bundle` ([L995](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L995)), `_metadata_cache_path` ([L1074](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1074)), `_prepare_peak_features` ([L1077](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1077)), `_prepare_motif_matrix` ([L1131](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1131)), `_is_torch_module` ([L1146](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1146)), `_score_matrix` ([L1154](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1154)), `_score_matrix_numpy` ([L1199](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1199)), `_score_matrix_torch` ([L1263](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1263)), `_compute_metacell_tf_matrix` ([L1351](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1351)), `_cache_path` ([L1407](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1407)), `_load_valid_sequoia_cache` ([L1449](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1449)).
  - `MockSequoiaAccessibilityModel` ([L1669](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1669)) — Pure-NumPy mock model (`__init__` [L1680](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1680), `eval` [L1705](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1705), `embed` [L1709](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1709), `__call__` [L1733](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1733)).
  - `MockSequoiaATACPredictor(SequoiaATACPredictor)` ([L1796](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1796)) — Offline mock Sequoia predictor wired through the real `SequoiaATACPredictor` codepath (`__init__` [L1805](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1805)).
- **Public helper functions:**
  - `extract_peak_one_hot_windows(peaks_df, genome_fasta, *, seq_len=2114)` ([L543](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L543))
  - `load_sequoia_peak_embeddings(embeddings_source, peaks_df, *, standardize=False, standardize_stats_path=None)` ([L601](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L601))
  - `load_sequoia_motif_matrix(motifs_source, peaks_df)` ([L693](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L693))
  - `extract_sequoia_tf_expression(adata, tf_names, *, reference_library_size=None, ...)` ([L802](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L802))
  - `smooth_tf_expression_knn(tf_matrix, connectivities, *, n_steps=2)` ([L881](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L881))
  - `write_mock_genome_fasta(peaks_df, output_path, *, tf_to_peak_weights, ...)` ([L1926](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1926))
- **Internal helpers:** `_model_weights_digest` ([L96](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L96)), `_import_torch` ([L315](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L315)), `_import_sequoia_module` ([L326](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L326)), `_to_numpy_float32` ([L337](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L337)), `_json_safe` ([L344](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L344)), `_checkpoint_training_files_exist` ([L357](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L357)), `_checkpoint_fingerprint` ([L367](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L367)), `_resolve_tf_name_list` ([L383](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L383)), `_reconstruct_standalone_accessibility_bundle` ([L407](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L407)), `_canonical_peak_names` ([L530](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L530)), `_one_hot_dna` ([L537](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L537)), `_resolve_rna_gene_symbol_map` ([L751](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L751)), `_cell_library_sizes` ([L786](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L786)), `_array_digest` ([L1660](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py#L1660)).

---

### 1.5 Layer 3 — Evaluation & Integration Benchmarking

#### `rna2atac.evaluate`
- **File:** [evaluate.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py) (`592` lines)
- **Role:** Paired prediction fidelity metrics (single-cell/metacell Pearson & Spearman, symmetric top-1 retrieval) and unbiased open-vs-closed ENCODE cCRE peak recovery (AUROC, AUPRC, Prec@N, odds ratio, hypergeometric `log10_p`, subclass BH-FDR, and matched vs. mismatched cell-type control).
- **Type alias:** `OpenScoreAgg` (`Literal["max_group", "mean", "p95"]`)
- **Classes:**
  - `OpenCCRERecoveryResult` (`@dataclass`, [L31](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py#L31)) — Holds `overall_table`, `per_cell_type_table`, `ccre_scores_df`, `metadata`.
- **Public functions:**
  - `evaluate_predictions(pred_atac, true_atac, *, metacell_key="metacell_id", cell_type_key="cell_type", library_norm_true=True)` ([L108](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py#L108))
  - `evaluate_open_ccre_recovery(pred_atac, measured_atac, *, min_overlap_bp=50, score_agg="max_group", ...)` ([L292](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py#L292))
- **Internal helpers:** `_columnwise_correlations` ([L53](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py#L53)), `_pseudobulk_log1p_cpm` ([L71](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py#L71)), `_symmetric_top1_retrieval` ([L93](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py#L93)), `_binary_recovery_metrics` ([L223](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py#L223)).

#### `rna2atac.integrate`
- **File:** [integrate.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py) (`703` lines)
- **Role:** Paired-cell unpaired-integration diagnostics (tie-safe FOSCTTM, relative chord/cosine pairing distances, bidirectional kNN label transfer), Signac/ArchR-style `GeneActivity` calculation, and MNN anchor alignment.
- **Classes:**
  - `IntegrationResult` (`@dataclass`, [L32](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L32)) — Holds `method_name`, `ref_emb`, `qry_emb`, `cell_names`, `metrics`, `per_cell_rel_dist`, `per_cell_type_metrics`.
- **Public functions:**
  - `compute_gene_activity(atac, rna, *, upstream_bp=2_000, length_normalize=True)` ([L160](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L160))
  - `evaluate_cross_modal_embedding(ref_emb, qry_emb, *, cell_types=None, k_transfer=15, ...)` ([L292](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L292))
  - `run_cross_modal_integration_benchmark(rna, measured_atac_ccre, pred_atac_ccre, *, measured_atac_full=None, ...)` ([L485](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L485))
- **Internal helpers:** `_preprocess_shared_matrix` ([L55](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L55)), `_tfidf_zscore_matrix` ([L75](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L75)), `_mnn_anchor_align_to_ref` ([L85](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L85)), `_off_diagonal_row_medians` ([L282](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L282)), `_select_normalized_rna_hvgs` ([L455](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py#L455)).

#### `rna2atac.disjoint_benchmark`
- **File:** [disjoint_benchmark.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py) (`1453` lines)
- **Role:** Disjoint 50/50 vertical/diagonal integration benchmark across 4 strategy families (`GeneSpace` CCA/PCA+Harmony, `ATACSpace` SVD/SnapATAC2 Spectral ± Harmony/MNN, `Hybrid` concat+Harmony, and `Other` MNN / Sinkhorn OT / GLUE `scglue`) with single- and multi-sample ($2S$-batch) scIB + label-free withheld-modality scoring.
- **Classes:**
  - `DisjointMultiomeSplit` (`@dataclass`, [L63](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L63)) — Holds `rna_half`, `atac_half`, `rna_half_heldout_atac`, `atac_half_heldout_rna`.
  - `DisjointIntegrationResult` (`@dataclass`, [L80](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L80)) — Holds `method_name`, `strategy_group`, `emb_rna`, `emb_atac`, `rna_cell_names`, `atac_cell_names`, `metrics`.
- **Public functions:**
  - `split_multiome_disjoint(rna, atac, *, atac_fraction=0.5, stratify_key="cell_type", sample_key=None, seed=42)` ([L156](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L156))
  - `evaluate_disjoint_integration(emb_rna, emb_atac, *, rna_cell_types=None, atac_cell_types=None, rna_samples=None, atac_samples=None, gt_rna_a=None, gt_rna_b=None, gt_atac_a=None, gt_atac_b=None, ...)` ([L421](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L421))
  - `run_disjoint_vertical_benchmark(split, pred_atac_half_a, measured_atac_ccre_half_b, *, cell_type_key="cell_type", sample_key=None, ...)` ([L1026](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L1026))
- **Internal helpers:** `_split_indices_single_group` ([L92](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L92)), `_compute_lisi_scores` ([L244](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L244)), `_compute_batch_asw_per_cell_type` ([L301](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L301)), `_harmonize_embedding_across_batches` ([L319](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L319)), `_build_ground_truth_eval_spaces` ([L356](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L356)), `_run_harmony` ([L637](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L637)), `_compute_seurat_cca` ([L671](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L671)), `_dense_cosine_spectral_fallback` ([L693](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L693)), `_compute_snapatac2_spectral` ([L712](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L712)), `_sinkhorn_barycentric_align` ([L779](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L779)), `_build_glue_guidance_graph` ([L811](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L811)), `_zscore_per_batch` ([L887](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L887)), `_run_scglue` ([L902](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py#L902)).

---

### 1.6 Layer 4 — High-Level User APIs, Multi-Sample Suite & HTML Reporting

#### `rna2atac.api`
- **File:** [api.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py) (`544` lines)
- **Role:** Primary notebook-first stateful workflow class `RNA2ATAC` unifying preprocessing, metacell construction, window packing, budget inspection, AG2/Sequoia prediction, zero-call protocol/weight switching, evaluation, and saving.
- **Class:** `RNA2ATAC` ([L47](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L47))
  - **Properties:** `backend_name` ([L115](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L115)), `analysis_adata` ([L120](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L120)), `raw_counts_adata` ([L125](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L125)).
  - **Workflow & inspection methods:**
    - `__init__(rna_adata, peaks, *, counts_layer=None, gene_id_col=None, protocol=None, peak_agg="mean", cache_dir=None, predictor=None, ...)` ([L55](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L55))
    - `build_metacells(...)` ([L138](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L138)) — Chainable; builds metacells and clears stale predictions.
    - `metacell_summary()` ([L186](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L186)) — Per-metacell cell count and soft-weight mass table.
    - `pack_windows(*, window_length=..., edge_margin=..., allow_unknown_chroms=False)` ([L192](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L192)) — Chainable; packs AG2 intervals and clears stale predictions.
    - `budget_summary()` ([L214](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L214)) — Non-mutating API call / batch workload preview.
    - `encode_cells_diagnostic(...)` ([L239](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L239)) — AG2 scRNA autoencoder diagnostic.
    - `predict(*, max_workers=1, show_progress=True, propagation_scale="linear", direct_single_cell=False, smooth_tf_knn=False, ...)` ([L270](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L270)) — Runs metacell or direct single-cell (Sequoia) prediction.
    - `track_metadata()` ([L327](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L327)) — Protocol channel metadata table.
    - `select_protocol(protocol, *, propagation_scale=None, inplace=True)` ([L333](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L333)) — Zero-call protocol switching.
    - `repropagate(*, weight_method="knn_diffusion", top_m=4, ...)` ([L365](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L365)) — Zero-call soft-weight repropagation.
    - `evaluate(true_atac, *, pred_atac=None, ...)` ([L412](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L412)) — Calls `evaluate_predictions`.
    - `evaluate_open_ccre_recovery(measured_atac, *, pred_atac=None, ...)` ([L428](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L428)) — Calls `evaluate_open_ccre_recovery`.
    - `compare_weight_methods(true_atac, *, methods=..., ...)` ([L459](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L459)) — Zero-call comparison across soft-weight methods.
    - `benchmark_integration(measured_atac_ccre, *, measured_atac_full=None, ...)` ([L486](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L486)) — Calls `run_cross_modal_integration_benchmark`.
    - `save(output_path)` ([L517](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L517)) — Persists predicted `AnnData` to `.h5ad`.
    - `_get_predictor()` ([L129](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L129)), `__repr__()` ([L526](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py#L526)).

#### `rna2atac.pipeline`
- **File:** [pipeline.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/pipeline.py) (`222` lines)
- **Role:** Stateless functional pipeline alternative to `RNA2ATAC`.
- **Classes:**
  - `PipelineResult` (`@dataclass`, [L38](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/pipeline.py#L38)) — Holds `prepared_rna`, `metacells`, `peaks_df`, `windows`, `budget`, `pred_atac`, `metacell_predictions`.
- **Public functions:**
  - `run_rna2atac_pipeline(rna_adata, peaks, *, predictor=None, protocol=None, ...)` ([L50](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/pipeline.py#L50)) — One-shot functional run (`dry_run=True` supported).
  - `repropagate_with_method(result, *, weight_method="knn_diffusion", ...)` ([L181](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/pipeline.py#L181)) — Zero-call weight/protocol repropagation on a `PipelineResult`.

#### `rna2atac.benchmark_suite`
- **File:** [benchmark_suite.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py) (`1623` lines)
- **Role:** Generic single- and multi-sample scMultiome benchmark orchestrator supporting `MuData`/`.h5mu` and dual `AnnData`/`.h5ad` inputs, strict per-sample metacells & predictions, Setup 1 (`per_sample`), Setup 2 (`all_independent`, $2S$ batches), optional open-cCRE recovery, optional single-sample auto-clustering, disk saving, and HTML report generation.
- **Type aliases:** `BenchmarkSetup`, `WindowSelectionMode`
- **Classes:**
  - `BenchmarkConfig` (`@dataclass`, [L76](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L76)) — All 48 benchmark parameters (data keys, setups, ENCODE cCREs, metacell sizing, denoising, integration toggles, caching, report options).
  - `PerSamplePredictionResult` (`@dataclass`, [L136](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L136)) — Concatenated `pred_atac`, `budget_table`, call/cache totals, elapsed time.
  - `MultiomeBenchmarkResult` (`@dataclass`, [L148](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L148)) — Complete Setup 1, Setup 2, raw-ATAC, open-cCRE, budget, metadata, and report artifact holder.
    - `generate_html_report(output_path, *, title=None, include_umaps=None, max_umap_cells=8000, seed=None)` ([L168](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L168)) — Lazily calls `report_html.generate_benchmark_html_report`.
    - `save(output_dir, *, save_embeddings=True, generate_html=None)` ([L192](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L192)) — Writes CSV tables, `setup2_embeddings.npz` (safe Unicode `dtype=str`), `metadata.json` (written *before* HTML), and optional `benchmark_report.html`.
- **Public functions:**
  - `load_multiome_input(data, atac=None, *, rna_mod_key=None, atac_mod_key=None, rna_counts_layer=None, atac_counts_layer=None, gene_id_col=None, gene_annotation_path=None, sample_key=None, cell_type_key="cell_type")` ([L573](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L573)) — Loads and aligns `.h5mu`/`MuData` or two `.h5ad`/`AnnData` objects.
  - `predict_per_sample(rna_adata, peaks_df, *, sample_key=None, ...)` ([L718](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L718)) — Builds metacells and runs AG2/Sequoia strictly per sample.
  - `run_multiome_benchmark(data, atac=None, *, config=None, predictor=None, ccres_df=None, target_peaks_df=None)` ([L1054](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L1054)) — Full end-to-end single- or multi-sample benchmark runner.
- **Internal helpers:** `_resolve_mudata_mod_key` ([L291](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L291)), `_propagate_mudata_obs_column` ([L319](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L319)), `_normalize_chrom_name` ([L354](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L354)), `_validate_atac_counts` ([L364](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L364)), `_validate_optional_integration_deps` ([L388](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L388)), `_load_gene_intervals_from_annotation` ([L418](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L418)), `_ensure_atac_coordinates` ([L477](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L477)), `_ensure_rna_gene_intervals` ([L525](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L525)), `_resolve_sample_target_k` ([L697](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L697)), `_select_target_features_from_atac` ([L917](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L917)), `_aggregate_setup1_tables` ([L960](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L960)), `_cluster_paired_multiome_labels` ([L980](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L980)), `_slice_disjoint_split` ([L1038](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py#L1038)).

#### `rna2atac.report_html`
- **File:** [report_html.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py) (`1369` lines)
- **Role:** Self-contained offline HTML web report generator using OO `matplotlib.figure.Figure` + `FigureCanvasAgg` inside scoped `rc_context` (zero global state mutation), per-chart error isolation, base64-embedded PNG charts, UMAP grids, and atomic HTML writing.
- **Public functions:**
  - `generate_benchmark_html_report(report, output_path, *, title=None, include_umaps=True, max_umap_cells=8000, seed=42)` ([L782](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L782)).
- **Internal helpers:** `_import_matplotlib_tools` ([L67](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L67)), `_fig_to_data_uri` ([L79](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L79)), `_fmt_num` ([L87](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L87)), `_pick_flagships` ([L106](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L106)), `_render_setup1_figure` ([L121](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L121)), `_render_setup2_figure` ([L287](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L287)), `_render_umap_grid` ([L432](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L432)), `_rgba_to_hex` ([L655](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L655)), `_render_open_ccre_figure` ([L660](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L660)), `_df_to_html_table` ([L743](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py#L743)).

---

### 1.7 Layer 5 — CLI Entry Point

#### `rna2atac.cli`
- **File:** [cli.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py) (`514` lines)
- **Role:** Installed console script `rna2atac` (`pyproject.toml` `[project.scripts]`) exposing three subcommands: `mock-demo`, `predict`, and `benchmark`.
- **Public functions:**
  - `build_parser()` ([L320](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py#L320)) — Builds `argparse.ArgumentParser` with `mock-demo`, `predict`, and `benchmark` subparsers.
  - `main()` ([L507](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py#L507)) — Parses CLI args and dispatches to `args.func(args)`.
- **Command handlers / helpers:** `_cmd_mock_demo` ([L19](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py#L19)), `_expand_path` ([L97](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py#L97)), `_cmd_predict` ([L102](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py#L102)), `_cmd_benchmark` ([L143](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py#L143)).

---

## Part 2 — Every Python File & Cross-Module Linkage Map

### 2.1 Package Source Files (`src/rna2atac/*.py` — 20 files)

| File | Imports From (`rna2atac.*` -> Symbols Used) | Consumed By (Files Importing It) |
| :--- | :--- | :--- |
| [\_\_init\_\_.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/__init__.py) | Re-exports `71` public classes/functions from all submodules except `_matrix.py` and `cli.py` | All 6 `tests/*.py` files, notebooks, external user code |
| [\_matrix.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/_matrix.py) | *(Leaf module — no internal imports)* | `ag2_client.py`, `benchmark_suite.py`, `ccres.py`, `datasets.py`, `denoise.py`, `disjoint_benchmark.py`, `evaluate.py`, `integrate.py`, `metacells.py`, `mock_data.py`, `prep.py`, `propagate.py`, `sequoia_client.py` |
| [intervals.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/intervals.py) | *(Leaf module — no internal imports)* | `__init__.py`, `ag2_client.py`, `api.py`, `benchmark_suite.py`, `ccres.py`, `datasets.py`, `disjoint_benchmark.py`, `integrate.py`, `pipeline.py`, `sequoia_client.py`, `tests/test_prototype.py`, `tests/test_regressions.py` |
| [prep.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/prep.py) | `_matrix` (`Int64Array`, `as_csr_matrix`, `as_dataframe`) | `__init__.py`, `api.py`, `pipeline.py`, `tests/test_prototype.py`, `tests/test_regressions.py` |
| [metacells.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/metacells.py) | `_matrix` (`Float64Array`, `as_csr_matrix`, `as_dataframe`) | `__init__.py`, `api.py`, `benchmark_suite.py`, `pipeline.py`, `tests/test_prototype.py` |
| [propagate.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/propagate.py) | `_matrix` (`as_csr_matrix`, `column_zscore`) | `__init__.py`, `api.py`, `pipeline.py`, `tests/test_regressions.py` |
| [denoise.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/denoise.py) | `_matrix` (`Float32Array`, `Float64Array`, `as_csr_matrix`, `as_dataframe`, `as_dense_float64`, `l2_normalize_rows`) | `__init__.py`, `benchmark_suite.py`, `ccres.py`, `disjoint_benchmark.py`, `integrate.py`, tests (via `rna2atac.denoise_atac_wknn`) |
| [ccres.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ccres.py) | `_matrix` (`as_csr_matrix`, `as_dataframe`); `intervals` (`GRCH38_CHROM_LENGTHS`, `pack_peaks_into_intervals`); `denoise` (`compute_atac_lsi_embedding`) | `__init__.py`, `benchmark_suite.py`, `evaluate.py`, `tests/test_integration_and_ccres.py`, `tests/test_regressions.py` |
| [datasets.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/datasets.py) | `_matrix` (`as_csr_matrix`, `as_dataframe`, `as_dense_float64`); `intervals` (`GRCH38_CHROM_LENGTHS`, `pack_peaks_into_intervals`, `parse_peaks`) | `__init__.py`, `tests/test_regressions.py` |
| [mock_data.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/mock_data.py) | `_matrix` (`Float64Array`) | `__init__.py`, `cli.py`, all 6 `tests/*.py` files |
| [ag2_client.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/ag2_client.py) | `_matrix` (`Float32Array`, `Int64Array`, `as_csr_matrix`); `intervals` (`PackedWindow`) | `__init__.py`, `api.py`, `benchmark_suite.py`, `cli.py`, `pipeline.py`, `sequoia_client.py`, `tests/test_disjoint_benchmark.py`, `tests/test_integration_and_ccres.py`, `tests/test_prototype.py`, `tests/test_regressions.py`, `tests/test_sequoia_backend.py` |
| [sequoia_client.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/sequoia_client.py) | `_matrix` (`Float32Array`, `as_csr_matrix`, `as_dataframe`, `column_zscore`); `ag2_client` (`BaseATACPredictor`, `MetacellPredictionResult`, `ProtocolChoice`); `intervals` (`PackedWindow`) | `__init__.py`, `api.py`, `cli.py`, `tests/test_sequoia_backend.py` |
| [evaluate.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/evaluate.py) | `_matrix` (`Float64Array`, `as_csr_matrix`, `as_dataframe`, `as_dense_float64`, `column_zscore`, `l2_normalize_rows`, `valid_label_mask`); `ccres` (`annotate_ccre_peak_overlaps`, `map_atac_to_ccres`) | `__init__.py`, `api.py`, `benchmark_suite.py` |
| [integrate.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/integrate.py) | `_matrix` (`Float64Array`, `Int64Array`, `as_csr_matrix`, `as_dataframe`, `as_dense_float64`, `column_zscore`, `l2_normalize_rows`, `valid_label_mask`); `denoise` (`diffuse_matrix`); `intervals` (`GRCH38_CHROM_LENGTHS`) | `__init__.py`, `api.py`, `disjoint_benchmark.py`, `tests/test_integration_and_ccres.py`, `tests/test_regressions.py` |
| [disjoint_benchmark.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/disjoint_benchmark.py) | `_matrix` (`Float64Array`, `as_csr_matrix`, `as_dataframe`, `as_dense_float64`, `column_zscore`, `l2_normalize_rows`, `valid_label_mask`); `denoise` (`compute_atac_lsi_embedding`, `diffuse_matrix`); `integrate` (`_mnn_anchor_align_to_ref`, `_preprocess_shared_matrix`, `compute_gene_activity`); `intervals` (`GRCH38_CHROM_LENGTHS`) | `__init__.py`, `benchmark_suite.py`, `report_html.py` (`TYPE_CHECKING`), `tests/test_disjoint_benchmark.py`, `tests/test_multi_sample_benchmark.py` |
| [api.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/api.py) | `ag2_client` (`AlphaGenome2Predictor`, `BaseATACPredictor`, `MetacellPredictionResult`, `PeakAggMethod`, `ProtocolChoice`); `sequoia_client` (`SequoiaATACPredictor`); `prep` (`PreparedRNA`, `prepare_rna_anndata`); `metacells` (`MetacellResult`, `SamplingMethod`, `WeightMethod`, `build_metacells`, `compute_soft_weights`); `intervals` (`PackedWindow`, `estimate_api_budget`, `pack_peaks_into_intervals`, `parse_peaks`); `propagate` (`PropagationScale`, `propagate_to_single_cells`); `evaluate` (`OpenCCRERecoveryResult`, `OpenScoreAgg`, `evaluate_open_ccre_recovery`, `evaluate_predictions`); `integrate` (`IntegrationResult`, `run_cross_modal_integration_benchmark`) | `__init__.py`, `benchmark_suite.py`, `cli.py`, tests (via `rna2atac.RNA2ATAC`) |
| [pipeline.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/pipeline.py) | `ag2_client`, `intervals`, `metacells`, `prep`, `propagate` | `__init__.py`, `tests/test_sequoia_backend.py` |
| [benchmark_suite.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/benchmark_suite.py) | `_matrix`, `ag2_client` (`BaseATACPredictor`), `api` (`RNA2ATAC`), `ccres` (`CCREVersion`, `load_encode_ccres`, `map_atac_to_ccres`, `select_da_ccre_windows`, `select_unbiased_ccres`), `denoise` (`KernelType`, `compute_atac_lsi_embedding`, `denoise_atac_wknn`), `disjoint_benchmark` (`DisjointIntegrationResult`, `DisjointMultiomeSplit`, `run_disjoint_vertical_benchmark`, `split_multiome_disjoint`), `evaluate` (`OpenCCRERecoveryResult`, `evaluate_open_ccre_recovery`), `intervals` (`GRCH38_CHROM_LENGTHS`, `parse_peaks`), `metacells` (`SamplingMethod`, `WeightMethod`), `report_html` (`generate_benchmark_html_report`, lazy import) | `__init__.py`, `cli.py`, `report_html.py` (`TYPE_CHECKING`), `tests/test_multi_sample_benchmark.py` |
| [report_html.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/report_html.py) | `benchmark_suite` (`MultiomeBenchmarkResult`, `TYPE_CHECKING` only); `disjoint_benchmark` (`DisjointIntegrationResult`, `TYPE_CHECKING` only) | `__init__.py`, `benchmark_suite.py`, `tests/test_multi_sample_benchmark.py` |
| [cli.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/src/rna2atac/cli.py) | `ag2_client` (`BaseATACPredictor`, `MockAlphaGenome2Predictor`), `api` (`RNA2ATAC`), `benchmark_suite` (`BenchmarkConfig`, `BenchmarkSetup`, `run_multiome_benchmark`), `mock_data` (`generate_mock_multiome`), `sequoia_client` (`MockSequoiaATACPredictor`) | `scripts/run_multiome_benchmark.py`, `tests/test_sequoia_backend.py`, `tests/test_multi_sample_benchmark.py` (subprocess `-m rna2atac.cli`), installed `rna2atac` binary |

---

### 2.2 Standalone Scripts (`scripts/*.py` — 1 file)

| File | Purpose | Linked Submodules, Classes & Methods |
| :--- | :--- | :--- |
| [scripts/run_multiome_benchmark.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/scripts/run_multiome_benchmark.py) (`44` lines) | Standalone CLI wrapper equivalent to `rna2atac benchmark ...` (lets users run `python scripts/run_multiome_benchmark.py --h5mu ...` without repeating the `benchmark` subcommand). | Imports `build_parser` from `rna2atac.cli`, prepends `"benchmark"` to `sys.argv[1:]`, and invokes `args.func(args)` -> `_cmd_benchmark` -> `BenchmarkConfig` + `run_multiome_benchmark` -> `MultiomeBenchmarkResult.save` / `generate_html_report`. |

---

### 2.3 Test Suite Files (`tests/*.py` — 6 files, 40 test functions)

| File | Test Functions | Linked Submodules, Classes & Methods Covered |
| :--- | :--- | :--- |
| [tests/test_prototype.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/tests/test_prototype.py) (`156` lines, 5 tests) | Core prototype & AG2 proto validation tests (`parse_peaks`, `pack_peaks_into_intervals`, `select_sc_atac_track_indices`, `build_metacells`, `RNA2ATAC` caching/protocol switching/repropagation, non-integer rejection). | `rna2atac.RNA2ATAC`, `ag2_client` (`MockAlphaGenome2Predictor`, `select_sc_atac_track_indices`), `intervals` (`parse_peaks`, `pack_peaks_into_intervals`), `metacells` (`build_metacells`), `prep` (`prepare_rna_anndata`), `mock_data` (`generate_mock_multiome`). |
| [tests/test_integration_and_ccres.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/tests/test_integration_and_ccres.py) (`242` lines, 5 tests) | ENCODE cCRE mapping/window selection, paired cross-modal integration metrics, Gaussian/Jaccard wKNN denoising SNR gains, and unbiased open-cCRE recovery + cell-type specificity. | `rna2atac.RNA2ATAC`, `rna2atac.denoise_atac_wknn`, `rna2atac.select_da_ccre_windows`, `ccres` (`map_atac_to_ccres`, `select_genome_wide_ccres`, `select_unbiased_ccres`, `annotate_ccre_peak_overlaps`), `integrate` (`evaluate_cross_modal_embedding`), `ag2_client` (`MockAlphaGenome2Predictor`), `mock_data` (`generate_mock_multiome`). |
| [tests/test_disjoint_benchmark.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/tests/test_disjoint_benchmark.py) (`175` lines, 3 tests) | Zero-overlap 50/50 split, all 4 strategy families (`S1`–`S4`), mixing/bio sanity checks, partial `NaN` cell-type masking, singleton stratification, and random-baseline withheld-modality gain metrics. | `rna2atac.RNA2ATAC`, `rna2atac.denoise_atac_wknn`, `disjoint_benchmark` (`split_multiome_disjoint`, `evaluate_disjoint_integration`, `run_disjoint_vertical_benchmark`), `ag2_client` (`MockAlphaGenome2Predictor`), `mock_data` (`generate_mock_multiome`). |
| [tests/test_multi_sample_benchmark.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/tests/test_multi_sample_benchmark.py) (`753` lines, 7 tests + 1 fixture) | MuData/in-memory/`.h5mu` & dual `.h5ad` loading, block-diagonal per-sample denoising, strict per-sample AG2 conditioning isolation, Setup 1 + Setup 2 ($2S$ batches), HTML web report & UMAP grid validation, missing cell types + single-sample auto-clustering, `open_ccre` dry-run budget, per-chart error isolation, `KeyError` on missing `sample_key`, and external inductive `target_peaks_df`. | `benchmark_suite` (`BenchmarkConfig`, `MultiomeBenchmarkResult`, `load_multiome_input`, `predict_per_sample`, `run_multiome_benchmark`), `disjoint_benchmark` (`DisjointIntegrationResult`, `split_multiome_disjoint`), `report_html` (`generate_benchmark_html_report`), `denoise` (`denoise_atac_wknn`), `ag2_client` (`MockAlphaGenome2Predictor`), `mock_data` (`MockMultiomeData`, `generate_mock_multiome`), `cli` (via `python -m rna2atac.cli benchmark --dry-run`). |
| [tests/test_sequoia_backend.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/tests/test_sequoia_backend.py) (`560` lines, 8 tests) | Sequoia metacell & integration benchmark, `direct_single_cell=True` + TF-kNN smoothing, gene-symbol-only RNA + missing TFs, `pyfaidx` on-the-fly FASTA backbone, `.npz` peak embeddings + motifs + `JointModel` adapter, AG2/Sequoia shared-cache isolation, `v4` weight/embedding/norm-stats cache invalidation, `allow_pickle=False` migration error, functional pipeline, and `cli mock-demo --backend sequoia`. | `sequoia_client` (`SequoiaATACPredictor`, `MockSequoiaATACPredictor`, `MockSequoiaAccessibilityModel`, `SequoiaModelBundle`, `extract_peak_one_hot_windows`, `extract_sequoia_tf_expression`, `load_sequoia_peak_embeddings`, `write_mock_genome_fasta`), `rna2atac.RNA2ATAC`, `rna2atac.denoise_atac_wknn`, `ag2_client` (`MockAlphaGenome2Predictor`), `pipeline` (`run_rna2atac_pipeline`), `cli` (`build_parser`), `mock_data` (`generate_mock_multiome`). |
| [tests/test_regressions.py](file:///Users/hezhi/Documents/Works/RNA2ATAC4integration/tests/test_regressions.py) (`463` lines, 12 tests) | Dedicated regression tests for all Round 1–3 engineering & statistical audit findings: tie-safe FOSCTTM, content-addressed cache isolation, parallel/sequential bit-identity, corrupt `.npz` recovery, worker cancellation, non-mutating `budget_summary()`, `chrM` & unknown-contig guards, scalar `parse_peaks`, `int64`-safe duplicate gene summation, weight validation + 0-cell guard, singleton-batch multi-dim LSI, predictor protocol inheritance, missing PBMC markers (`"Unknown"`), 1-bp grazing cCRE rejection, and symmetric denoised `GeneActivity`. | `rna2atac.RNA2ATAC`, `rna2atac.denoise_atac_wknn`, `ag2_client` (`MockAlphaGenome2Predictor`, `pool_all_channels_over_peaks`), `ccres` (`map_atac_to_ccres`), `datasets` (`annotate_pbmc_cell_types`), `integrate` (`evaluate_cross_modal_embedding`), `intervals` (`parse_peaks`, `pack_peaks_into_intervals`), `prep` (`prepare_rna_anndata`), `propagate` (`propagate_to_single_cells`), `mock_data` (`generate_mock_multiome`). |

---

### 2.4 End-to-End Runtime Call Chains

#### Workflow A — Interactive RNA → ATAC Prediction (`RNA2ATAC` / `rna2atac predict`)
1. `cli._cmd_predict` (or notebook user) instantiates `api.RNA2ATAC(rna, peaks, ...)`.
   - Calls `intervals.parse_peaks` and `prep.prepare_rna_anndata` (using `_matrix.as_csr_matrix`, `_matrix.as_dataframe`).
2. `RNA2ATAC.build_metacells(...)` -> `metacells.build_metacells` -> `_run_leiden_to_target_k` -> `_merge_small_clusters` -> `_select_conditioning_cells` -> `compute_soft_weights`.
3. `RNA2ATAC.pack_windows(...)` -> `intervals.pack_peaks_into_intervals` (optional for Sequoia).
4. `RNA2ATAC.budget_summary()` -> `intervals.estimate_api_budget` (non-mutating).
5. `RNA2ATAC.predict(...)`:
   - **AlphaGenome 2 path:** `AlphaGenome2Predictor.predict_metacell_peaks_all_channels` (via `BaseWindowATACPredictor` thread pool + `.npz` cache + `pool_all_channels_over_peaks`) -> `MetacellPredictionResult.select_protocol` (`select_sc_atac_track_indices`) -> `propagate.propagate_to_single_cells`.
   - **Sequoia metacell path:** `SequoiaATACPredictor.predict_metacell_peaks_all_channels` (`_compute_metacell_tf_matrix` -> `_prepare_peak_features` -> `_score_matrix`) -> `propagate.propagate_to_single_cells`.
   - **Sequoia direct single-cell path (`direct_single_cell=True`):** `SequoiaATACPredictor.predict_cells` (`extract_sequoia_tf_expression` -> optional `smooth_tf_expression_knn` -> `_score_matrix`).

#### Workflow B — Generic Single-/Multi-Sample Benchmark & Web Report (`rna2atac benchmark` / `scripts/run_multiome_benchmark.py`)
1. `scripts/run_multiome_benchmark.py` -> `cli.build_parser` -> `cli._cmd_benchmark` -> constructs `benchmark_suite.BenchmarkConfig` and calls `benchmark_suite.run_multiome_benchmark(...)`.
2. `run_multiome_benchmark`:
   - Validates optional deps (`_validate_optional_integration_deps`).
   - Loads & aligns `.h5mu` or dual `.h5ad` via `load_multiome_input` (`_validate_atac_counts`, `_ensure_atac_coordinates`, `_ensure_rna_gene_intervals`).
   - Resolves `sample_key` & `cell_type_key` via `_matrix.valid_label_mask` (optionally running `_cluster_paired_multiome_labels` for unlabeled single-sample datasets).
   - Splits paired cells 50/50 per sample via `disjoint_benchmark.split_multiome_disjoint` and validates `>= 10` cells/half per sample before any API call.
   - Selects DA cCRE windows (`_select_target_features_from_atac` -> `ccres.load_encode_ccres`, `ccres.map_atac_to_ccres`, `ccres.select_da_ccre_windows`) or maps external `target_peaks_df`.
   - Runs strict per-sample metacell construction & prediction via `predict_per_sample` -> `api.RNA2ATAC` per sample.
   - Optionally plans/runs `open_ccre` track (`ccres.select_unbiased_ccres` -> `predict_per_sample` -> `evaluate.evaluate_open_ccre_recovery`).
   - **Setup 1 (`per_sample`):** For each sample, denoises Half-B ATAC (`denoise.denoise_atac_wknn`), runs `disjoint_benchmark.run_disjoint_vertical_benchmark` (which uses `integrate.compute_gene_activity`, `integrate._mnn_anchor_align_to_ref`, `denoise.diffuse_matrix`, Harmony, SnapATAC2, POT, GLUE, and `evaluate_disjoint_integration`), and aggregates mean ± SD via `_aggregate_setup1_tables`.
   - **Setup 2 (`all_independent`):** Denoises Half-B ATAC block-diagonally per sample (`denoise_atac_wknn(..., batch_key=sample_key)`), runs `run_disjoint_vertical_benchmark(..., sample_key=sample_key)` across all $2S$ batches.
   - Persists CSVs, `setup2_embeddings.npz`, `metadata.json`, and self-contained HTML web report via `MultiomeBenchmarkResult.save` -> `report_html.generate_benchmark_html_report`.
