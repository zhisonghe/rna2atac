# `rna2atac` — AlphaGenome 2 RNA → ATAC Prediction for Cross-Modal Integration

A notebook-first Python package for predicting single-cell chromatin accessibility (`scATAC-seq`) profiles from human `scRNA-seq` data using Google DeepMind's **AlphaGenome 2** (`alphagenome.models.v2`) expression conditioning (`cell_conditioning`), with universal **ENCODE Registry V4 GRCh38 cCRE** feature mapping, **ATAC-only weighted-kNN diffusion denoising**, and **unpaired cross-modal integration benchmarking**.

For full experimental history, design decisions, and PBMC 3k benchmark tables, see [`docs/progress_report.md`](docs/progress_report.md).

---

## Workflow Overview

1. **Preprocess & Validate (`prep.py`):** Verify raw integer UMI counts and unique human Ensembl IDs (`ENSG...`) required by AG2 `cell_conditioning`, while computing PCA + kNN graph on log-normalized RNA.
2. **Metacell Aggregation & Soft Weights (`metacells.py`):** Cluster scRNA-seq via high-resolution Leiden tuned to a target API budget $K$ (selecting up to 256 core cells per metacell) and build a sparse row-stochastic soft-membership matrix $W \in \mathbb{R}_{\ge 0}^{N \times K}$ (`knn_diffusion` default, plus `gmm`, `topk_rbf`, `hard`).
3. **Regulatory Vocabulary & Greedy Packing (`ccres.py`, `intervals.py`):** Map measured scATAC onto universal **ENCODE Registry V4 GRCh38 cCREs** (`dELS`, `pELS`, `PLS`), optionally select ATAC-differentially-accessible distal enhancers (`select_da_ccre_windows`), and pack them into the minimal number of 1-Mb AG2 genomic windows.
4. **AlphaGenome 2 `SC_ATAC` Prediction (`ag2_client.py`):** Query `OutputType.SC_ATAC` across `(metacell × window)` pairs in parallel (`max_workers`) with **protocol-agnostic 5-channel disk caching** (default protocol: `10x_scatac` = `scATAC-seq 10X` cellranger).
5. **Single-Cell Propagation & Integration (`propagate.py`, `denoise.py`, `integrate.py`):** Propagate metacell predictions back to single cells via $\hat{A}_{\text{cell}} = W \hat{A}_{\text{metacell}}$, optionally denoise observed scATAC with ATAC-only weighted-kNN diffusion (`cellmapper`/`HNOCA-tools` style), and benchmark unpaired cross-modal integration (same-cell relative distance on the ATAC embedding, FOSCTTM, label transfer, and Hybrid complementarity with Gene Activity).

---

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) (Python 3.11–3.12):

```bash
git clone <repo-url>
cd RNA2ATAC4integration
uv sync --python 3.12
```

### Using in Jupyter / VS Code Notebooks
Register or select the `.venv` Python interpreter (`.venv/bin/python`). To install `ipykernel` into the project environment if you launch Jupyter externally:

```bash
uv pip install ipykernel
.venv/bin/python -m ipykernel install --user --name rna2atac --display-name "Python (rna2atac)"
```

### AlphaGenome 2 API Key Setup
1. Register for an AlphaGenome API key (and review non-commercial terms) at [https://deepmind.google.com/science/alphagenome/](https://deepmind.google.com/science/alphagenome/).
2. Save your key safely to `~/.env` (typing hidden; **never commit `.env` or paste keys in code**):

```bash
printf "Enter ALPHAGENOME_API_KEY (typing hidden): " && read -s val && echo && echo "ALPHAGENOME_API_KEY=$val" >> "$HOME/.env" && echo "Saved."
```

`AlphaGenome2Predictor` automatically loads `ALPHAGENOME_API_KEY` from `~/.env` (or workspace `.env`) lazily on cache misses, so 100%-cached runs work offline without an API key.

---

## Quickstart (Interactive Notebook Python API)

### Example 1: Offline Quickstart on Synthetic Human Multiome (No API Key Needed)

```python
import rna2atac

# 1. Generate mock paired human multiome data (discrete + continuous states)
mock = rna2atac.generate_mock_multiome(n_cells=600, n_genes=300, n_peaks=120, seed=42)

# 2. Create offline mock predictor (runs real AG2 proto validation!)
mock_pred = rna2atac.MockAlphaGenome2Predictor(
    peaks_df=mock.peaks_df,
    tf_to_peak_weights=mock.tf_to_peak_weights,
    constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
    cache_dir="cache/mock_demo",
)

# 3. Run the interactive RNA2ATAC workflow
model = rna2atac.RNA2ATAC(
    mock.rna,
    peaks=mock.peaks_df,
    protocol="10x_scatac",
    cache_dir="cache/mock_demo",
    predictor=mock_pred,
)
model.build_metacells(target_k=12, weight_method="knn_diffusion", top_m=4)
model.pack_windows()
print(model.budget_summary())

pred_atac = model.predict()

# Switch protocol or soft-clustering weights instantaneously (0 extra API calls)
pred_share = model.select_protocol("share_seq")
model.compare_weight_methods(mock.atac)
```

### Example 2: Live AlphaGenome 2 on 10x PBMC 3k Multiome + ENCODE4 `dELS` + Integration Benchmark

```python
import rna2atac

# 1. Load public 10x PBMC 3k Multiome & ENCODE Registry V4 GRCh38 cCREs
ds = rna2atac.load_10x_multiome_pbmc(variant="pbmc_3k", data_dir="data/pbmc_multiome")
ccres = rna2atac.load_encode_ccres(version="v4", data_dir="data/encode_ccres")
atac_ccre = rna2atac.map_atac_to_ccres(ds.atac, ccres)

# 2. Select ATAC-differentially-accessible ENCODE4 distal enhancers (dELS, zero RNA leakage)
da_dels = rna2atac.select_da_ccre_windows(
    atac_ccre,
    lsi_source_atac=ds.atac,
    ccre_classes=("dELS",),
    max_windows=6,
    min_cell_frac=0.02,
    max_ccres_per_window=150,
)

# 3. Predict SC_ATAC from scRNA-seq via live AlphaGenome 2 (~80-100 cells/metacell)
model = rna2atac.RNA2ATAC(
    ds.rna,
    peaks=da_dels,
    protocol="10x_scatac",
    cache_dir="cache/pbmc3k_da_dels_k30",
)
model.build_metacells(target_k=30, min_cells_per_metacell=15, weight_method="knn_diffusion", top_m=4)
model.pack_windows()
print(model.budget_summary())      # Preview exact API call count before running

pred_atac = model.predict(max_workers=4)

# 4. Denoise measured scATAC (ATAC-only wKNN diffusion, CellMapper/HNOCA style) & benchmark integration
atac_dels_raw = atac_ccre[:, da_dels["peak_id"].tolist()].copy()
atac_dels_denoised = rna2atac.denoise_atac_wknn(
    atac_dels_raw,
    lsi_source_atac=ds.atac,
    k=30,
    n_steps=2,
    kernel="gaussian",
)

print(model.evaluate(atac_dels_denoised))
summary, results = model.benchmark_integration(
    measured_atac_ccre=atac_dels_denoised,
    measured_atac_full=ds.atac,
    n_components=20,
)
summary[["rel_pair_dist_median", "within_ct_rel_dist_median", "foscttm", "label_transfer_acc_rna2atac"]]
```

### Bonus: CLI Usage

```bash
# Offline mock benchmark
.venv/bin/rna2atac mock-demo --target-k 12 --protocol 10x_scatac

# Estimate live AG2 budget without making API calls
.venv/bin/rna2atac predict --rna-h5ad my_rna.h5ad --peaks-bed peaks.bed --output pred.h5ad --dry-run
```

---

## Comprehensive Python API Reference

### Primary Interactive Class: `rna2atac.RNA2ATAC`

```python
RNA2ATAC(
    rna_adata,
    peaks,
    *,
    counts_layer=None,
    gene_id_col=None,
    protocol="10x_scatac",
    peak_agg="mean",
    cache_dir=None,
    predictor=None,
    min_genes_per_cell=1,
    n_top_genes=2000,
    n_pcs=30,
    n_neighbors=15,
    seed=42,
)
```

| Parameter / Attribute / Method | Description |
| :--- | :--- |
| `rna_adata` | Human `anndata.AnnData` containing raw integer UMI counts (in `.X` or `counts_layer`) and Ensembl gene IDs (`ENSG...` in `.var_names` or `gene_id_col`). |
| `peaks` | Target regulatory regions: `DataFrame` (`chrom`, `start`, `end`), path to BED/TSV file, or sequence of `"chr1:start-end"` / `"chr1-start-end"` strings. |
| `protocol` | Live AG2 `SC_ATAC` protocol channel selector: **`"10x_scatac"`** / `"10x_scatac_cellranger"` *(default)*, `"10x_scatac_bowtie2"`, `"10x_scatac_all"`, `"share_seq"`, `"easy_sci_atac"`, `"sci_atac"`, `"mean_all"`, or `"regex:<pattern>"`. |
| `.analysis_adata` / `.raw_counts_adata` | Properties returning the log-normalized PCA/kNN `AnnData` and the validated raw integer CSR `AnnData` for AG2 conditioning. |
| `.build_metacells(target_k=20, max_cells_per_metacell=256, min_cells_per_metacell=15, sampling="core", weight_method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0)` | Runs binary-searched Leiden clustering, merges clusters `< min_cells_per_metacell`, subsamples up to 256 core (or random) cells per metacell, and builds sparse soft-membership matrix $W$. |
| `.metacell_summary()` | Returns a `DataFrame` of total cells, conditioning cells ($\le 256$), and soft-weight mass per metacell. |
| `.pack_windows(window_length=1_048_576, edge_margin=32_768)` | Greedily packs `peaks` into minimal AG2 windows (`16384`, `131072`, `524288`, or `1048576` bp) keeping flanking context margin. |
| `.budget_summary()` | Returns a `Series` (`n_metacells`, `n_windows`, `n_peaks`, `avg_peaks_per_window`, `total_api_calls`) prior to live inference. |
| `.encode_cells_diagnostic(max_cells=None, progress_bar=True, max_workers=4)` | Runs AG2's fast scRNA autoencoder (`DnaClient.encode_cells`, 0 DNA sequence calls) and stores embeddings in `.analysis_adata.obsm["X_ag2_rna"]`. |
| `.predict(protocol=None, propagation_scale="linear", show_progress=True, max_workers=1)` | Queries AG2 (or hits disk cache) across all 5 `SC_ATAC` channels, pools over target peaks, and propagates to single cells. Returns `AnnData` (`X`, `layers["log1p"]`, `layers["zscore"]`, `obsm["metacell_weights"]`, `uns["rna2atac"]`). |
| `.track_metadata()` | Returns the `DataFrame` of all 5 live AG2 `SC_ATAC` channels. |
| `.select_protocol(protocol, propagation_scale=None)` | Switches the active `SC_ATAC` channel using cached multi-channel predictions (**0 extra API calls**). |
| `.repropagate(weight_method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0, propagation_scale=None, protocol=None)` | Recomputes single-cell ATAC under a different soft-clustering weight scheme (**0 extra API calls**). |
| `.evaluate(true_atac, pred_atac=None)` | Returns a `Series` of per-peak correlations (cell & metacell, stratified by `peak_type`), metacell top-1 retrieval, and cell-type top-1 retrieval. |
| `.compare_weight_methods(true_atac, methods=("hard", "knn_diffusion", "gmm", "topk_rbf"), top_m=4, ...)` | Benchmarks propagation strategies side-by-side (**0 extra API calls**). |
| `.benchmark_integration(measured_atac_ccre, measured_atac_full=None, pred_atac=None, cell_type_key="cell_type", n_components=25, k_mnn=20, k_anchor=30, hybrid_ag2_weight=0.5)` | Runs the full unpaired cross-modal integration benchmark (`AG2_direct`, `AG2_MNN`, `GeneActivity_direct`, `GeneActivity_MNN`, `Hybrid`). Returns `(summary_df, dict[str, IntegrationResult])`. |
| `.save(path)` | Writes the current predicted single-cell ATAC `AnnData` to `.h5ad`. |

---

### Modular Low-Level API

#### Preprocessing & Metacells (`rna2atac.prep`, `rna2atac.metacells`, `rna2atac.propagate`)
* `prepare_rna_anndata(adata, counts_layer=None, gene_id_col=None, min_genes_per_cell=1, n_top_genes=2000, n_pcs=30, n_neighbors=15, random_state=42) -> PreparedRNA`
* `build_metacells(analysis_adata, raw_counts_adata, target_k=20, max_cells_per_metacell=256, min_cells_per_metacell=15, sampling="core", weight_method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0, seed=42) -> MetacellResult`
* `compute_soft_weights(analysis_adata, labels, metacell_names, centroids_pca, method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0, random_state=42) -> csr_matrix`
* `propagate_to_single_cells(metacell_atac, weights, peaks_df, cell_obs, metacell_names, metacell_labels=None, scale="linear", protocol="10x_scatac", weight_method="knn_diffusion") -> AnnData`

#### Genomic Intervals & AlphaGenome 2 Clients (`rna2atac.intervals`, `rna2atac.ag2_client`)
* `parse_peaks(peaks) -> DataFrame`
* `pack_peaks_into_intervals(peaks_df, window_length=1_048_576, edge_margin=32_768) -> list[PackedWindow]`
* `estimate_api_budget(n_metacells, windows) -> dict`
* `AlphaGenome2Predictor(api_key=None, protocol="10x_scatac", peak_agg="mean", cache_dir=None, max_retries=4, base_backoff_s=2.0, timeout=120.0)`
* `MockAlphaGenome2Predictor(peaks_df, tf_to_peak_weights, constitutive_baseline, protocol="10x_scatac", peak_agg="mean", cache_dir=None, resolution=128, noise_std=0.05, seed=42)`
* `select_sc_atac_track_indices(metadata, protocol="10x_scatac") -> ndarray`

#### ENCODE cCREs & ATAC Denoising (`rna2atac.ccres`, `rna2atac.denoise`)
* `download_encode_ccres(version="v4", data_dir="data/encode_ccres", force=False) -> Path`
* `load_encode_ccres(version="v4", data_dir="data/encode_ccres", ccre_classes=("PLS", "pELS", "dELS"), use_parquet_cache=True) -> DataFrame`
* `map_atac_to_ccres(atac, ccres_df, min_overlap_bp=1, drop_empty_ccres=True) -> AnnData`
* `select_genome_wide_ccres(atac_ccre, max_windows=12, window_length=1_048_576, edge_margin=32_768, min_cell_frac=0.02, max_ccres_per_window=150, ...) -> DataFrame`
* `select_da_ccre_windows(atac_ccre, lsi_source_atac=None, ccre_classes=("dELS",), max_windows=8, window_length=1_048_576, edge_margin=32_768, min_cell_frac=0.02, max_ccres_per_window=150, atac_cluster_resolution=0.6, seed=42) -> DataFrame`
* `compute_atac_lsi_embedding(atac, n_components=30, drop_first_component=True, depth_corr_threshold=0.7, seed=42) -> ndarray`
* `build_wknn_transition_matrix(embedding, k=30, kernel="gaussian", ka=None, metric="cosine", symmetric=True, include_self=True) -> csr_matrix`
* `diffuse_matrix(transition, x, n_steps=2) -> ndarray`
* `denoise_atac_wknn(atac, lsi_source_atac=None, k=30, n_steps=2, kernel="gaussian", ka=None, n_lsi=30, drop_first_lsi=True, seed=42) -> AnnData`

#### Cross-Modal Integration & Evaluation (`rna2atac.integrate`, `rna2atac.evaluate`)
* `compute_gene_activity(atac, rna, upstream_bp=2_000) -> AnnData`
* `evaluate_cross_modal_embedding(ref_emb, qry_emb, cell_types=None, k_transfer=15, method_name="integration", cell_names=None) -> IntegrationResult`
  * Key metrics: `rel_pair_dist_median`, `rel_pair_dist_mean`, `within_ct_rel_dist_median`, `foscttm`, `median_rank_pct`, `top5pct_recall`, `label_transfer_acc_rna2atac`, `label_transfer_macro_f1_rna2atac`, `label_transfer_acc_atac2rna`, `modality_mixing`, plus `per_cell_type_metrics` DataFrame.
* `run_cross_modal_integration_benchmark(rna, measured_atac_ccre, pred_atac_ccre, measured_atac_full=None, cell_type_key="cell_type", n_components=25, k_mnn=20, k_anchor=30, hybrid_ag2_weight=0.5, seed=42) -> tuple[DataFrame, dict[str, IntegrationResult]]`
* `evaluate_predictions(pred_atac, true_atac, metacell_key="metacell_id", cell_type_key="cell_type") -> dict[str, float]`

#### Datasets & Mock Generator (`rna2atac.datasets`, `rna2atac.mock_data`)
* `load_10x_multiome_pbmc(variant="pbmc_3k", data_dir="data/pbmc_multiome", min_rna_counts=500, max_rna_counts=25_000, min_atac_counts=500, max_atac_counts=100_000, annotate_cell_types=True) -> MultiomeDataset`
* `download_10x_pbmc_h5(variant="pbmc_3k", data_dir="data/pbmc_multiome", force=False) -> Path`
* `read_10x_multiome_h5(h5_path) -> MultiomeDataset`
* `annotate_pbmc_cell_types(rna, resolution=0.6, seed=42) -> Categorical`
* `select_dense_pilot_peaks(atac, rna, loci_genes=..., max_windows=10, ...) -> DataFrame`
* `generate_mock_multiome(n_cells=600, n_genes=300, n_peaks=120, seed=42) -> MockMultiomeData`

---

## Repository Structure

```text
RNA2ATAC4integration/
├── README.md
├── pyproject.toml
├── uv.lock
├── docs/
│   └── progress_report.md                 # Decisions, architecture notes, and benchmark logs
├── notebooks/
│   ├── 01_mock_quickstart.ipynb           # Offline quickstart on synthetic multiome
│   ├── 02_pbmc_multiome_pilot.ipynb       # Live PBMC 3k pilot across 10 immune loci
│   ├── 03_pbmc_ccre_integration.ipynb     # ENCODE4 cCRE unpaired integration benchmark
│   └── 04_pbmc_denoise_and_k_sweep.ipynb  # wKNN ATAC denoising + metacell-K sweep on dELS
├── src/rna2atac/
│   ├── api.py                             # Primary notebook-first RNA2ATAC class
│   ├── prep.py / metacells.py / propagate.py
│   ├── intervals.py / ag2_client.py
│   ├── ccres.py / denoise.py
│   ├── integrate.py / evaluate.py
│   ├── datasets.py / mock_data.py
│   └── pipeline.py / cli.py
└── tests/
    ├── test_prototype.py
    └── test_integration_and_ccres.py
```

---

## Running Tests

```bash
.venv/bin/pytest -v
```

---

## Data & API Terms
* **AlphaGenome 2 API:** Subject to Google DeepMind AlphaGenome terms ([https://deepmind.google.com/science/alphagenome/](https://deepmind.google.com/science/alphagenome/)).
* **ENCODE Registry V4 cCREs:** Subject to ENCODE data use policies ([https://www.encodeproject.org/help/rest-api/](https://www.encodeproject.org/help/rest-api/)).
* **10x Genomics PBMC Multiome:** Public demonstration datasets from 10x Genomics.
