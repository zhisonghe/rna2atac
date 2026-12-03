# `rna2atac` — RNA → ATAC Prediction for Cross-Modal Integration (AlphaGenome 2 & Sequoia)

A notebook-first Python package for predicting single-cell chromatin accessibility (`scATAC-seq`) profiles from human `scRNA-seq` data using either:
* **AlphaGenome 2** (`alphagenome.models.v2`, `AlphaGenome2Predictor`) expression conditioning (`cell_conditioning`), or
* **Sequoia** (`quadbio/sequoia`, `SequoiaATACPredictor`) Part 1 chromatin accessibility models (`AccessibilityModel` / `JointModel` checkpoints taking peak genomic sequences or embeddings + TF expression),

paired with universal **ENCODE Registry V4 GRCh38 cCRE** feature mapping, **ATAC-only weighted-kNN diffusion denoising**, and **unpaired cross-modal integration benchmarking**.

For full experimental history, design decisions, code-review hardening log, and PBMC 3k benchmark tables, see [`docs/progress_report.md`](docs/progress_report.md) and the self-contained visual HTML report [`docs/benchmark_report.html`](docs/benchmark_report.html).

---

## Workflow Overview

1. **Preprocess & Validate (`prep.py`):** Verify raw integer UMI counts and gene IDs (unique human Ensembl `ENSG...` IDs for AlphaGenome 2, or gene symbols / Ensembl IDs with `var["gene_symbol"]` for Sequoia), while computing PCA + kNN graph on log-normalized RNA.
2. **Metacell Aggregation & Soft Weights (`metacells.py`):** Cluster scRNA-seq via post-merge binary-searched Leiden clustering to a target budget $K$ (merging tiny clusters by RNA kNN connectivity; capped at $\le 256$ cells/metacell for AG2, uncapped for Sequoia) and build a sparse row-stochastic soft-membership matrix $W \in \mathbb{R}_{\ge 0}^{N \times K}$ (`knn_diffusion` default, plus fixed-mean QDA `gmm`, intra-cluster `topk_rbf`, and `hard`). *(Optional for Sequoia, which also supports direct single-cell prediction.)*
3. **Regulatory Vocabulary & Greedy Packing (`ccres.py`, `intervals.py`):** Map measured scATAC onto universal **ENCODE Registry V4 GRCh38 cCREs** (`dELS`, `pELS`, `PLS`, `min_overlap_bp=50`), select ATAC-differentially-accessible distal enhancers (`select_da_ccre_windows`, strictly ATAC-only), and—for AlphaGenome 2—pack them into the minimal number of 1-Mb windows.
4. **Chromatin Accessibility Prediction (`ag2_client.py` / `sequoia_client.py`):**
   * **AlphaGenome 2 (`AlphaGenome2Predictor`):** Query `OutputType.SC_ATAC` across `(metacell × window)` pairs in parallel (`max_workers`) with **thread-safe, content-addressed 5-channel disk caching** (default protocol: `10x_scatac` = `scATAC-seq 10X` cellranger).
   * **Sequoia (`SequoiaATACPredictor`):** Run a pretrained Sequoia Part 1 `AccessibilityModel` locally over target peaks (precomputed peak embeddings or on-the-fly `pyfaidx` FASTA one-hot windows + library-normalized `log1p` TF expression, plus optional `motifs`) at either metacell level or directly per single cell (`direct_single_cell=True`), with isolated content-addressed disk caching.
5. **Single-Cell Propagation & Integration (`propagate.py`, `denoise.py`, `integrate.py`):** Propagate metacell predictions back to single cells via $\hat{A}_{\text{cell}} = W \hat{A}_{\text{metacell}}$ (or use direct Sequoia single-cell predictions), optionally denoise measured scATAC (and symmetrically `GeneActivity`) with ATAC-only weighted-kNN diffusion (`cellmapper`/`HNOCA-tools` style), and benchmark unpaired cross-modal integration (linear chord relative distance, mid-rank tie-corrected FOSCTTM, label transfer, and Hybrid complementarity).

---

## Installation

This project uses [`uv`](https://docs.astral.sh/uv/) (Python 3.11–3.12):

```bash
git clone <repo-url>
cd RNA2ATAC4integration
uv sync --python 3.12
```

### Using in Jupyter / VS Code Notebooks
Select `.venv/bin/python` as your notebook kernel, or install the optional `notebooks` extra and register a Jupyter kernel:

```bash
uv sync --python 3.12 --extra notebooks
.venv/bin/python -m ipykernel install --user --name rna2atac --display-name "Python (rna2atac)"
```

### AlphaGenome 2 API Key Setup
1. Register for an AlphaGenome API key (and review non-commercial terms) at [https://deepmind.google.com/science/alphagenome/](https://deepmind.google.com/science/alphagenome/).
2. Save your key safely to `~/.env` with restricted file permissions (typing hidden; **never commit `.env` or paste keys in code**):

```bash
printf "Enter ALPHAGENOME_API_KEY (typing hidden): " && read -s val && echo && echo "ALPHAGENOME_API_KEY=$val" >> "$HOME/.env" && chmod 600 "$HOME/.env" && echo "Saved."
```

`AlphaGenome2Predictor` resolves `ALPHAGENOME_API_KEY` lazily on cache misses without mutating `os.environ` (precedence: explicit `api_key` → `os.environ` → workspace `.env` → `~/.env`), so 100%-cached notebooks run offline without an API key.

### Optional: Sequoia Backend Setup (`quadbio/sequoia`)
To run real pretrained Sequoia Part 1 accessibility checkpoints (`model.pt` saved by `sequoia.JointModel.save()`), install the optional `sequoia` extra together with `sequoia-sc` (offline mock testing with `MockSequoiaATACPredictor` requires no extra installation):

```bash
uv sync --python 3.12 --extra sequoia
uv pip install "git+https://github.com/quadbio/sequoia.git"
```

### Optional: Full Benchmark & HTML Web Report Environment (`integration` Extra)
To run the complete 4-strategy vertical/diagonal integration benchmark (`CCA`, `Harmony`, `SnapATAC2` spectral embedding, `POT` Sinkhorn Optimal Transport, `scglue` GLUE), load Muon/MuData `.h5mu` files, and automatically generate the self-contained HTML web report (with embedded Pareto charts and joint UMAP grids):

```bash
uv sync --python 3.12 --extra integration
```

*(Combine with `--extra notebooks` if you also want Jupyter kernel support, or `--extra sequoia` if benchmarking a pretrained Sequoia checkpoint.)*

---

## Benchmarking Any Human scMultiome Dataset & Generating the HTML Web Report

This guide walks through setting up the environment from scratch, preparing your own single- or multi-sample human scMultiome dataset, running the disjoint 50/50 integration benchmark (Setup 1 per-sample + Setup 2 all-independent batches), and generating a self-contained offline HTML web report (`benchmark_report.html`).

### Step 1 — Set Up the Environment & API Key

1. **Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (if not already installed)** and clone the repository:
   ```bash
   git clone https://github.com/zhisonghe/rna2atac.git
   cd rna2atac
   uv sync --python 3.12 --extra integration
   ```
   This installs Python 3.12 into `.venv/` along with `alphagenome`, `anndata`, `mudata`, `scanpy`, `harmonypy`, `snapatac2`, `pot`, `scglue`, `torch`, `matplotlib`, and `umap-learn`.
   *(Verify the environment with `.venv/bin/rna2atac --help`.)*
2. **Configure your AlphaGenome 2 API key** (stored locally with `chmod 600`; never committed to git):
   ```bash
   printf "Enter ALPHAGENOME_API_KEY (typing hidden): " && read -s val && echo && echo "ALPHAGENOME_API_KEY=$val" >> "$HOME/.env" && chmod 600 "$HOME/.env" && echo "Saved."
   ```
   *(On the first run with ENCODE cCREs enabled, `rna2atac` will also download and parquet-cache the GRCh38 ENCODE Registry V4 cCRE catalog into `data/encode_ccres/` automatically.)*

### Step 2 — Check Your Input scMultiome Data Requirements

The benchmark accepts **two native input formats**:
1. **A single Muon / `MuData` object** (`.h5mu` file or in-memory `mudata.MuData`), or
2. **Two `AnnData` objects** (`.h5ad` files or in-memory `anndata.AnnData`) linked by shared cell barcodes in **`.obs_names`**.

| Requirement | Expected Format | Override Flag / Config Option |
| :--- | :--- | :--- |
| **Modality keys (`.h5mu` only)** | Auto-detects `rna`/`RNA`/`GEX` and `atac`/`ATAC`/`peaks` inside `mdata.mod`. | `--rna-mod-key`, `--atac-mod-key` |
| **Raw integer counts (`.X` or `.layers`)** | **Required (not log-normalized):** non-negative integer UMI counts for RNA (whole-number floats accepted; non-integer values raise `ValueError`) and non-negative raw fragment/peak counts for ATAC (non-integer floats emit a `UserWarning`; negative/NaN values raise `ValueError`). | `.X` does **not** need to be raw counts: if `.X` stores log-normalized / TF-IDF values, pass `--rna-counts-layer <layer>` and/or `--atac-counts-layer <layer>` (or `rna_counts_layer` / `atac_counts_layer` in `BenchmarkConfig`, `counts_layer` in `RNA2ATAC`). |
| **RNA gene IDs (AG2)** | Human Ensembl gene IDs (`ENSG...`, version suffixes stripped automatically) in `rna.var_names` or in a `.var` column. | If `rna.var_names` are gene symbols, `rna2atac` auto-detects Ensembl `.var` columns (`gene_id`, `gene_ids`, `ensembl_id`, etc.) with a warning — or specify explicitly with `--gene-id-col <col>`. Genes lacking valid `ENSG...` IDs are dropped with a warning reporting the exact valid/dropped counts. |
| **ATAC peak coordinates** | GRCh38 `chrom`, `start`, `end` columns in `atac.var` **or** coordinate strings (`chr1:1000-1500` / `chr1-1000-1500`) in `atac.var_names` (auto-parsed). | Automatic; non-primary contigs are dropped with a warning. |
| **RNA gene intervals *(for Strategy 1 GeneActivity & Strategy 4 GLUE)*** | `rna.var["interval"]` (`"chr1:start-end"`) **or** `chrom`/`start`/`end` columns in `rna.var`. | If absent, pass `--gene-annotation genes.gtf` (GTF/GFF/BED/TSV) to map by Ensembl ID or symbol; otherwise Strategy 1 & GLUE are skipped gracefully. |
| **Sample / donor column *(optional)*** | `.obs` column identifying samples (on `mdata.obs` or either modality's `.obs`). | `--sample-key sample`. Omit for single-sample datasets. |
| **Cell-type labels *(optional)*** | `.obs` column used **only for post-hoc evaluation** (never exposed during integration). | `--cell-type-key cell_type`. Alongside any provided labels, unbiased **Paired Multiome WNN** clusters (`muon.pp.neighbors` + Leiden; disable with `--no-wnn-clusters`) are computed automatically as an annotation-independent benchmark reference. If the provided column is missing (or `--cell-type-key none`), provided-label metrics are **skipped cleanly with a warning** while label-free metrics and Paired WNN cluster metrics still run. For **single-sample** datasets without labels, pass `--auto-cluster-cell-types` (`--auto-cluster-modality wnn` default) to also use those clusters as primary labels. |

> **Why raw counts (and not log-normalized `.X`)?** AlphaGenome 2 `cell_conditioning`, `scglue`, `GeneActivity`, ATAC TF-IDF LSI, and internal RNA `normalize_total` + `log1p` all operate on raw counts (performing their own normalization internally). Keeping log-normalized matrices in `.X` is completely fine for **both `.h5mu`/`MuData` and paired `.h5ad`/`AnnData`** as long as raw counts are stored in a layer (e.g. `mdata.mod["rna"].layers["counts"]` / `mdata.mod["atac"].layers["counts"]`) and passed via `--rna-counts-layer counts --atac-counts-layer counts` — `load_multiome_input()` copies the specified layers into internal working copies without modifying your input files.

### Step 3 — Preview Metacell & AG2 API Budget (`--dry-run`, 0 API Calls)

Always run `--dry-run` first (with the **same `--cache-dir`** you plan to use for the real run) to verify input parsing, per-sample metacell counts, and exact AlphaGenome 2 API call budget before sending any remote requests. `--dry-run` automatically caches the ATAC-selected target windows and per-sample RNA metacells + soft weights under `<cache-dir>/prep_cache/`, so the subsequent real run **skips ATAC LSI/Leiden and RNA PCA/Leiden** completely and jumps straight to prediction:

```bash
# Format (1): Muon / MuData .h5mu file (multi-sample; omit --*-counts-layer if .X is already raw counts)
.venv/bin/rna2atac benchmark \
  --h5mu data/my_multiome.h5mu \
  --rna-counts-layer counts \
  --atac-counts-layer counts \
  --sample-key sample \
  --cell-type-key cell_type \
  --setups both \
  --max-windows 6 \
  --cells-per-metacell 80 \
  --cache-dir cache/my_multiome_v3 \
  --dry-run

# Format (2): Two .h5ad files linked via .obs_names (example with counts layer & gene_id column)
.venv/bin/rna2atac benchmark \
  --rna-h5ad data/my_rna.h5ad \
  --atac-h5ad data/my_atac.h5ad \
  --rna-counts-layer counts \
  --atac-counts-layer counts \
  --gene-id-col gene_ids \
  --gene-annotation data/gencode.v46.annotation.gtf \
  --sample-key donor \
  --cell-type-key cell_type \
  --setups both \
  --dry-run
```

> **Multi-sample behavior:** When `--sample-key` has $\ge 2$ samples, metacells and AG2 requests are generated **strictly per sample** (zero cross-sample cells in any AG2 conditioning set). Under the default `--window-selection shared_atac`, per-sample AG2 predictions are computed **once** and reused identically by **Setup 1 (`per_sample`)** and **Setup 2 (`all_independent`, $2S$ batches)** — cutting API calls in half. Pass `--window-selection per_sample_for_setup1` if you want separate per-sample window selection in Setup 1 (~2× API calls).

### Step 4 — Run the Benchmark & Generate the HTML Web Report

Remove `--dry-run` and specify `--cache-dir` and `--output-dir`. By default, the self-contained HTML web report is **automatically generated** at `<output-dir>/benchmark_report.html` (or customize the destination with `--html-report`):

```bash
# Multi-sample Muon .h5mu -> runs Setup 1 + Setup 2 + GLUE + generates HTML web report & slide PNGs
# (omit --rna-counts-layer / --atac-counts-layer if mdata.mod[...].X already holds raw counts)
.venv/bin/rna2atac benchmark \
  --h5mu data/my_multiome.h5mu \
  --rna-counts-layer counts \
  --atac-counts-layer counts \
  --sample-key sample \
  --cell-type-key cell_type \
  --setups both \
  --max-windows 6 \
  --cells-per-metacell 80 \
  --include-glue \
  --cache-dir cache/my_multiome_v3 \
  --output-dir results/my_multiome \
  --report-title "My Multiome Cohort — RNA→ATAC Integration Benchmark" \
  --max-workers 4

# Equivalent standalone script invocation (two .h5ad files; single-sample example)
.venv/bin/python scripts/run_multiome_benchmark.py \
  --rna-h5ad data/my_rna.h5ad \
  --atac-h5ad data/my_atac.h5ad \
  --cell-type-key cell_type \
  --include-glue \
  --cache-dir cache/my_single_sample_v3 \
  --output-dir results/my_single_sample \
  --html-report results/my_single_sample/custom_report.html \
  --max-workers 4
```

**Useful optional flags:**
* `--max-windows 6` (and `--max-ccres-per-window 150`) — maximum number of **1-Mb AlphaGenome 2 genomic windows** selected across the genome by ATAC-only differential enhancer density (`select_da_ccre_windows`). Each AG2 API call scores one 1-Mb window for one metacell (up to 150 enhancers per window), so **total AG2 API calls $= (\sum_s K_s) \times \text{windows}$** (default `6` ≈ 600–900 enhancers; increase to `8–12` for very complex multi-tissue atlases, or lower to `3–4` for fast pilot runs).
* `--wnn-resolution 0.6` / `--no-wnn-clusters` — controls unbiased **Paired Multiome WNN** gold-standard clustering (enabled by default: rescores every method's exact embeddings on paired WNN clusters, computes `gold_standard_wnn.csv`, and adds Column 1 `★ Gold Std (Paired WNN)` to the UMAP grid).
* `--auto-cluster-cell-types --auto-cluster-modality wnn --auto-cluster-resolution 0.6` — for **single-sample** datasets with no cell-type labels, clusters the paired multiome (`wnn` via Muon WNN default, or `joint`, `rna`, `atac` Leiden) prior to the 50/50 split as proxy primary labels.
* `--run-open-ccre --open-ccre-chroms chr22` — also runs the unbiased open-vs-closed ENCODE4 cCRE peak-overlap benchmark (adds ROC/PR curves, N×N cross-cell-type AUROC specificity heatmap, and class-stratified overlap tables).
* `--run-ablations` — runs paired Half-A **soft-weight propagation** (`hard`, `topk_rbf`, `gmm`, `knn_diffusion`) and **ATAC w-kNN denoising** (`raw_t0`, `local_gauss_t2`, `fullLSI_gauss_t1`, `fullLSI_gauss_t2`, `fullLSI_jacc_t2`) ablations at **0 extra AG2 API calls** via the shared cache.
* `--ablation-k-values 7,15,30` — runs an optional **metacell-granularity ($K$) sweep** ablation (planned upfront in `--dry-run`, automatically deduplicating any $K$ matching `--target-k-per-sample`).
* `--include-raw-atac` — additionally evaluates all strategies on raw un-denoised ATAC alongside symmetric ATAC-only $M^2$ denoised ATAC.
* `--target-k-per-sample 20` — fix the metacell count $K$ per sample instead of adaptive `--cells-per-metacell 80`.
* `--no-save-figures` — skip exporting standalone 220-DPI slide PNGs into `<output-dir>/figures/`.
* `--no-umap` — skip UMAP computation if you want faster HTML rendering on very large cohorts (otherwise UMAPs automatically subsample to at most 8,000 cells).
* `--no-html-report` — skip HTML report generation and write only CSV/NPZ/JSON outputs.
* Re-running with the same `--cache-dir` reuses 100% of cached AG2 predictions (**0 extra API calls**).

**Or run directly in Python / Jupyter (in-memory `MuData` or two `AnnData` objects):**
```python
import rna2atac

cfg = rna2atac.BenchmarkConfig(
    sample_key="sample",                 # None for single-sample datasets
    cell_type_key="cell_type",           # None for label-free evaluation
    rna_counts_layer="counts",           # None if mdata.mod["rna"].X already holds raw counts
    atac_counts_layer="counts",          # None if mdata.mod["atac"].X already holds raw counts
    setups=("per_sample", "all_independent"),
    window_selection_mode="shared_atac",
    max_windows=6,
    cells_per_metacell=80,
    include_glue=True,
    generate_html_report=True,           # Automatically writes <output_dir>/benchmark_report.html
    report_title="My Multiome Benchmark",
    cache_dir="cache/my_multiome_v3",
    output_dir="results/my_multiome",
    max_workers=4,
)

# Format (1): in-memory muon/MuData object or .h5mu path
report = rna2atac.run_multiome_benchmark(mdata, config=cfg)
# Format (2): two AnnData objects or .h5ad paths linked via .obs_names
# report = rna2atac.run_multiome_benchmark(rna_adata, atac_adata, config=cfg)

# Optionally regenerate the HTML report at another path or with custom options (0 extra API calls):
report.generate_html_report("results/my_multiome/report_no_umap.html", include_umaps=False)
```

### Step 5 — Inspect Outputs & Open the Web Report

Everything is saved under `--output-dir` (e.g. `results/my_multiome/`):

| Output File | Contents |
| :--- | :--- |
| **`benchmark_report.html`** | **Self-contained offline HTML web report** (KPI strip, dataset overview, Paired WNN Gold Standard ceiling, per-sample metacell/API budget, Setup 1 & Setup 2 tables, unbiased Paired WNN cluster evaluation, Bio-vs-Mixing Pareto plots, multi-row joint UMAP grid with Column 1 `★ Gold Std (Paired WNN)`, plus optional open-cCRE ROC/PR + cross-CT heatmap and pipeline design ablations). |
| **`figures/fig_*.png`** | **Standalone 220-DPI presentation-ready PNGs** (`fig_dataset_overview.png`, `fig_setup1_pareto.png`, `fig_setup2_pareto.png`, `fig_disjoint_wnn_pareto.png`, `fig_disjoint_umaps.png`, plus optional `fig_open_ccre_roc_pr.png`, `fig_open_ccre_ct_specificity.png`, `fig_ablations_k_and_weights.png`, `fig_ablation_denoising.png`). |
| `dataset_summary.csv` / `budget_summary.csv` | Cell-type, sample, and WNN-cluster composition counts/fractions + per-sample Half-A cell counts, metacell $K$, windows, planned calls, API calls made, and cache hits. |
| `gold_standard_wnn.csv` | Paired Multiome WNN ceiling metrics on provided labels and unbiased Paired WNN clusters. |
| `setup1_summary.csv` / `setup1_per_sample.csv` | Setup 1 per-sample metrics + cross-sample mean ± SD summary across all 4 strategy families. |
| `setup2_all_independent.csv` | Setup 2 multi-sample metrics treating all $S$ RNA and $S$ ATAC halves as $2S$ independent batches (`scIB_Mod` and `scIB_2S`). |
| `setup1_wnn_summary.csv` / `setup2_wnn_all_independent.csv` | Unbiased Paired Multiome WNN cluster-label evaluation across all methods (exact same integrated embeddings). |
| `setup1_embeddings.npz` / `setup2_embeddings.npz` | Integrated RNA & ATAC embeddings, `Gold_Standard_WNN__rna/atac/umap`, cell names, sample labels, cell types, and WNN cluster labels for downstream plotting. |
| `open_ccre_overall.csv` / `open_ccre_per_cell_type.csv` / `open_ccre_cross_ct_auroc.csv` | Written when `--run-open-ccre` is enabled (including the full N×N cross-cell-type differential openness AUROC matrix). |
| `ablation_weight_methods.csv` / `ablation_denoising.csv` / `ablation_k_sweep.csv` | Written when `--run-ablations` and/or `--ablation-k-values` are enabled. |
| `metadata.json` | Exact run configuration, sample list, figure paths, timing, and cache/call statistics. |

Open the generated report directly in any browser:
```bash
open results/my_multiome/benchmark_report.html       # macOS
# xdg-open results/my_multiome/benchmark_report.html # Linux

# Regenerate ONLY the HTML report & 220-DPI figures from an existing --output-dir
# (skips loading .h5mu/.h5ad and skips all benchmark computations):
uv run rna2atac report --output-dir results/my_multiome
# Equivalent via benchmark flag:
# uv run rna2atac benchmark --report-only --output-dir results/my_multiome
```

### Scaling to Large Multi-Sample Cohorts (50k–200k+ Cells)

`rna2atac benchmark` includes built-in memory and runtime guards for large cohorts:
- **Zero-copy loading & dry-run prep cache (`<cache-dir>/prep_cache/`):** When loading `.h5mu`/`.h5ad` from disk with matching barcodes, `load_multiome_input()` avoids duplicating full matrices and drops unused `.layers`/`.raw` immediately. Passing the same `--cache-dir` to `--dry-run` caches both ATAC-selected target windows (`da_windows_*.parquet`) and per-sample RNA metacells + soft weights (`metacells_*.npz`), so the subsequent real run skips ATAC LSI/Leiden and RNA PCA/Leiden completely.
- **Stratified-subsampled ASW (`silhouette_score` / `silhouette_samples`) & shared kNN LISI:** Automatically caps cell-type ASW at `10,000` stratified cells and per-cell-type batch/modality ASW at `4,000` cells per class (deterministic `seed`), and reuses one shared kNN graph across `iLISI`, `cLISI`, and cross-modal/batch kNN fractions.
- **Matrix-free CCA, Landmark Sinkhorn OT & automatic BLAS thread guard:** `_compute_seurat_cca()` uses matrix-free randomized SVD instead of materializing $N_1 \times N_2$ cross-covariance matrices (cutting 50k×50k CCA RAM from ~22 GB to ~50 MB). Above `4,000` cells, `_sinkhorn_barycentric_align()` switches to `MiniBatchKMeans` landmark OT (`<= 1,500` prototypes/modality, `< 60 MB` RAM), and SnapATAC2's fallback uses `TruncatedSVD` above `8,000` cells. Importing `rna2atac` also caps unset `OPENBLAS_NUM_THREADS`/`OMP_NUM_THREADS`/`RAYON_NUM_THREADS` to `<= 16` (respecting explicit user env vars) to prevent OpenBLAS thread-region segfaults on >64/128-core HPC nodes.
- **Live concise console logs + detailed log file (`--log-file`) + `--resume` (incl. additive `--include-glue`):** Prints concise timestamped `[HH:MM:SS] [rna2atac] ...` stage milestones to the screen (including when each Setup 1 sample, large Setup 2 method, or GLUE run starts and finishes), while routing verbose third-party output (scGLUE per-epoch logs, Ignite, Harmony, Muon WNN) to `<output-dir>/benchmark.log` (customizable via `--log-file`). Checkpoints `budget_summary.csv`, `setup1_per_sample.csv` (after every sample), `setup1_summary.csv`, `setup2_all_independent.csv`, and `setup2_embeddings.npz` incrementally to `--output-dir`. If a run is interrupted, re-running the same command with `--resume` skips already-completed Setup 1 samples and/or Setup 2 (validating cell counts and method sets) and builds the full combined HTML report and slide figures. If Setup 1 and/or Setup 2 already finished *without* GLUE, re-running with `--resume --include-glue` skips all existing non-GLUE methods, runs **only `S4_GLUE`** (checkpointed per sample), merges `S4_GLUE` into the existing Setup 1/2 tables and `setup2_embeddings.npz`, and regenerates the full HTML report and figures with GLUE included.
- **Controlling GLUE runtime (`--include-glue`):** On CPU with 100k+ cells across many samples, PyTorch `scglue` is by far the slowest step (~10–15 min per sample in Setup 1 + several hours in Setup 2). For faster runs, either omit `--include-glue` on initial passes, lower `--glue-max-epochs 40`, or run on a GPU node (all cached AG2 predictions are reused automatically with 0 extra API calls).

---

## Quickstart (Interactive Notebook Python API)

### Example 1: Offline Quickstart on Synthetic Human Multiome (No API Key Needed)

```python
import rna2atac

mock = rna2atac.generate_mock_multiome(n_cells=600, n_genes=300, n_peaks=120, seed=42)
mock_pred = rna2atac.MockAlphaGenome2Predictor(
    peaks_df=mock.peaks_df,
    tf_to_peak_weights=mock.tf_to_peak_weights,
    constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
    cache_dir="cache/mock_demo",
)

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

pred_atac = model.predict(max_workers=4)

# Switch protocol or soft-clustering weights instantaneously (0 extra API calls)
pred_share = model.select_protocol("share_seq", inplace=False)
model.compare_weight_methods(mock.atac)
```

### Example 2: Live AlphaGenome 2 on 10x PBMC 3k Multiome + ENCODE4 `dELS` + Symmetric Integration Benchmark

```python
import rna2atac

# 1. Load public 10x PBMC 3k Multiome (%MT<=20% QC) & ENCODE Registry V4 GRCh38 cCREs
ds = rna2atac.load_10x_multiome_pbmc(variant="pbmc_3k", data_dir="data/pbmc_multiome")
ccres = rna2atac.load_encode_ccres(version="v4", data_dir="data/encode_ccres")
atac_ccre = rna2atac.map_atac_to_ccres(ds.atac, ccres, min_overlap_bp=50)

# 2. Select ATAC-differentially-accessible ENCODE4 distal enhancers (dELS, zero RNA leakage)
da_dels = rna2atac.select_da_ccre_windows(
    atac_ccre,
    lsi_source_atac=ds.atac,
    ccre_classes=("dELS",),
    max_windows=6,
    min_cell_frac=0.005,
    min_cluster_open_frac=0.05,
    max_ccres_per_window=150,
)

# 3. Predict SC_ATAC from scRNA-seq via live AlphaGenome 2 (~80-100 cells/metacell)
model = rna2atac.RNA2ATAC(
    ds.rna,
    peaks=da_dels,
    protocol="10x_scatac",
    cache_dir="cache/pbmc3k_da_dels_v3",
)
model.build_metacells(target_k=30, min_cells_per_metacell=15, weight_method="knn_diffusion", top_m=4)
model.pack_windows()
print(model.budget_summary())      # Preview exact API call count before running

pred_atac = model.predict(max_workers=4)

# 4. Denoise measured scATAC (ATAC-only full-LSI wKNN diffusion) & run symmetric benchmark
atac_dels_raw = atac_ccre[:, da_dels["peak_id"].tolist()].copy()
atac_dels_denoised = rna2atac.denoise_atac_wknn(
    atac_dels_raw,
    lsi_source_atac=ds.atac,
    k=30,
    n_steps=2,
    kernel="gaussian",
    library_norm=True,
)

print(model.evaluate(atac_dels_denoised))
summary, results = model.benchmark_integration(
    measured_atac_ccre=atac_dels_denoised,
    measured_atac_full=ds.atac,
    n_components=20,
    denoise_gene_activity=True,    # Apply the exact same ATAC M^2 to GeneActivity
)
summary[["rel_pair_dist_median", "within_ct_rel_dist_median", "foscttm", "label_transfer_acc_rna2atac"]]
```

### Example 3: Sequoia Backend (Offline Mock & Pretrained Checkpoint)

```python
import rna2atac

# --- A. Offline mock validation (no PyTorch or Sequoia installation required) ---
mock = rna2atac.generate_mock_multiome(n_cells=600, n_genes=300, n_peaks=120, seed=42)
sq_mock = rna2atac.MockSequoiaATACPredictor(
    peaks_df=mock.peaks_df,
    tf_to_peak_weights=mock.tf_to_peak_weights,
    constitutive_baseline=mock.atac.var["constitutive_baseline"].to_numpy(),
    rna_for_stats=mock.rna,
    cache_dir="cache/sequoia_mock_demo",
)
model = rna2atac.RNA2ATAC(mock.rna, peaks=mock.peaks_df, predictor=sq_mock, cache_dir="cache/sequoia_mock_demo")

# Mode 1: Metacell workflow + soft-weight propagation (apples-to-apples with AG2; no 1-Mb packing needed)
pred_mc = model.build_metacells(target_k=12).predict()
model.compare_weight_methods(mock.atac)

# Mode 2: Native direct single-cell prediction with optional TF-kNN smoothing
pred_sc = model.predict(direct_single_cell=True, smooth_tf_knn=True)

# --- B. Real pretrained Sequoia checkpoint (when available) ---
# predictor = rna2atac.SequoiaATACPredictor(
#     checkpoint_path="runs/pbmc/model.pt",        # or model=loaded_joint_model
#     tf_names="processed/tfs_with_motif.txt",     # only needed if training files are not on disk
#     genome_fasta="/path/to/hg38.fa",             # for CrestedEncoder / AlphaGenomeEncoder models
#     # peak_embeddings="processed/peaks_ag.npz",  # or for SequenceEmbeddings models
#     # motifs="processed/motifs.npz",             # if accessibility_tf_binding=True
#     device="cuda",
#     cache_dir="cache/pbmc_sequoia",
# )
# model = rna2atac.RNA2ATAC(rna_adata, peaks=target_peaks, predictor=predictor)
# pred_atac = model.predict(direct_single_cell=True, smooth_tf_knn=True)
```

### Bonus: Other CLI Subcommands (`mock-demo` & `predict`)

*(For the full multiome benchmark & HTML report CLI guide, see [Benchmarking Any Human scMultiome Dataset & Generating the HTML Web Report](#benchmarking-any-human-scmultiome-dataset--generating-the-html-web-report) above.)*

```bash
# Offline mock benchmark (AlphaGenome 2 or Sequoia backend)
.venv/bin/rna2atac mock-demo --backend ag2 --target-k 12 --protocol 10x_scatac --max-workers 4
.venv/bin/rna2atac mock-demo --backend sequoia --target-k 12

# Estimate live AG2 budget without making API calls (--output is optional with --dry-run)
.venv/bin/rna2atac predict --rna-h5ad my_rna.h5ad --peaks-bed peaks.bed --dry-run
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
    protocol=None,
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
| `rna_adata` | Human `anndata.AnnData` with raw integer UMI counts (in `.X` or `counts_layer`). AlphaGenome 2 requires Ensembl gene IDs (`ENSG...` in `.var_names` or `gene_id_col`); Sequoia accepts either Ensembl-indexed AnnData (with `var["gene_symbol"]`) or gene-symbol-indexed AnnData. |
| `peaks` | Target regulatory regions: `DataFrame` (`chrom`, `start`, `end`), path to BED/TSV file, or sequence of `"chr1:start-end"` / `"chr1-start-end"` strings. |
| `protocol` | Channel selector. Defaults to `predictor.default_protocol`: **`"10x_scatac"`** / `"10x_scatac_cellranger"` for AG2 (also `"10x_scatac_bowtie2"`, `"10x_scatac_all"`, `"share_seq"`, `"easy_sci_atac"`, `"sci_atac"`, `"mean_all"`, or `"regex:<pattern>"`) and **`"sequoia"`** for Sequoia. |
| `predictor` | Optional `BaseATACPredictor` backend (`AlphaGenome2Predictor` default if `None`, `MockAlphaGenome2Predictor`, `SequoiaATACPredictor`, or `MockSequoiaATACPredictor`). |
| `.backend_name` | Active prediction backend name (`"alphagenome2"` or `"sequoia"`). |
| `.analysis_adata` / `.raw_counts_adata` | Properties returning the log-normalized PCA/kNN `AnnData` and the validated raw integer CSR `AnnData` for AG2 or Sequoia conditioning. |
| `.build_metacells(*, target_k=20, max_cells_per_metacell=None, min_cells_per_metacell=15, sampling="core", weight_method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0)` | Runs post-merge Leiden clustering, selects conditioning cells (`<= 256` default for AG2; uncapped default for Sequoia), builds sparse soft-membership matrix $W$, and invalidates any prior in-memory predictions. |
| `.metacell_summary()` | Returns a `DataFrame` with `n_cells_total`, `n_cells_conditioning`, and `total_soft_weight_mass` per metacell. |
| `.pack_windows(*, window_length=1_048_576, edge_margin=32_768)` | Greedily packs `peaks` into minimal AG2 windows (`16384`, `131072`, `524288`, or `1048576` bp) and invalidates prior in-memory predictions. Optional/unnecessary for Sequoia (`requires_windows=False`). |
| `.budget_summary()` | Returns a `Series` summarizing the prediction workload before inference (AG2 remote API call count, or Sequoia local peak-batch count with `total_api_calls=0`). |
| `.encode_cells_diagnostic(*, max_cells=None, progress_bar=True, max_workers=4)` | Runs AG2's fast scRNA autoencoder (`DnaClient.encode_cells`, AG2-only). Stores full embeddings in `.analysis_adata.obsm["X_ag2_rna"]` (or sampled indices in `.uns["ag2_rna_sampled_indices"]` when `max_cells < n_obs`). |
| `.predict(*, protocol=None, propagation_scale="linear", direct_single_cell=False, smooth_tf_knn=False, smooth_tf_steps=1, show_progress=True, max_workers=1)` | Runs AG2 or Sequoia prediction (with content-addressed v3 caching) and returns single-cell predicted ATAC `AnnData` (`X`, `layers["log1p"]`, `layers["zscore"]`, `uns["rna2atac"]`). With `direct_single_cell=True` (Sequoia only), scores every cell directly without metacells, optionally smoothing TF expression along the RNA kNN graph (`smooth_tf_knn=True`). |
| `.track_metadata()` | Returns the `DataFrame` of predicted track channels (5 channels for AG2; 1 channel for Sequoia). |
| `.select_protocol(protocol, *, propagation_scale=None, inplace=True)` | Switches the active `SC_ATAC` channel using cached multi-channel predictions (**0 extra API calls**). |
| `.repropagate(*, weight_method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0, propagation_scale=None, protocol=None, inplace=False)` | Recomputes single-cell ATAC under a different soft-clustering weight scheme (**0 extra API calls**). |
| `.evaluate(true_atac, *, pred_atac=None, library_norm_true=True)` | Returns a `Series` of per-peak correlations (cell & metacell, stratified by `peak_type`), `n_peaks_valid`, and symmetric metacell / cell-type top-1 retrieval. |
| `.evaluate_open_ccre_recovery(measured_atac, *, pred_atac=None, min_overlap_bp=50, score_agg="max_group", group_key="metacell_id", cell_type_key="cell_type", cell_type_ccre_classes=("dELS",), min_ct_open_frac=0.05, min_ct_fold_change=2.0, min_ct_peaks=10)` | Benchmarks unbiased open-vs-closed ENCODE cCRE recovery against measured called ATAC peaks (`overall_table` stratified by cCRE class + `per_cell_type_table` matched vs. mismatched negative controls). Returns `OpenCCRERecoveryResult`. |
| `.compare_weight_methods(true_atac, *, methods=("hard", "knn_diffusion", "gmm", "topk_rbf"), top_m=4, diffusion_steps=3, rbf_temperature=1.0, propagation_scale=None, protocol=None, library_norm_true=True)` | Benchmarks propagation strategies side-by-side (**0 extra API calls**). |
| `.benchmark_integration(measured_atac_ccre, *, measured_atac_full=None, pred_atac=None, cell_type_key="cell_type", n_components=25, k_mnn=20, k_anchor=30, hybrid_ag2_weight=0.5, denoise_gene_activity=False)` | Runs the unpaired cross-modal integration benchmark across 5 methods (`AG2_direct_on_ATAC_emb`, `AG2_MNN_on_ATAC_emb`, `GeneActivity_direct_on_RNA_emb`, `GeneActivity_MNN_on_RNA_emb`, `Hybrid_AG2_plus_GeneActivity`). Returns `(summary_df, dict[str, IntegrationResult])`. |
| `.save(path)` | Writes the current predicted single-cell ATAC `AnnData` to `.h5ad`. |

---

### Modular Low-Level API

All types below are exported directly from `rna2atac`:

#### Preprocessing, Metacells & Functional Pipeline (`prep`, `metacells`, `propagate`, `pipeline`)
* `prepare_rna_anndata(adata, *, counts_layer=None, gene_id_col=None, require_ensembl_ids=True, min_genes_per_cell=1, n_top_genes=2000, n_pcs=30, n_neighbors=15, random_state=42) -> PreparedRNA`
* `build_metacells(analysis_adata, raw_counts_adata, *, target_k=20, max_cells_per_metacell=256, min_cells_per_metacell=15, sampling="core", weight_method="knn_diffusion", top_m=4, diffusion_steps=3, rbf_temperature=1.0, enforce_ag2_limit=True, seed=42) -> MetacellResult`
* `compute_soft_weights(analysis_adata, labels, metacell_names, centroids_pca, *, method="knn_diffusion", top_m=4, diffusion_steps=3, diffusion_alpha=0.5, rbf_temperature=1.0, random_state=42) -> csr_matrix`
* `propagate_to_single_cells(metacell_atac, weights, peaks_df, cell_obs, metacell_names, *, metacell_labels=None, scale="linear", protocol="10x_scatac", weight_method="knn_diffusion") -> AnnData`
* `run_rna2atac_pipeline(rna_adata, peaks, *, predictor=None, protocol=None, ..., max_workers=1, dry_run=False, seed=42) -> PipelineResult`
* `repropagate_with_method(result, *, weight_method, top_m=4, diffusion_steps=3, rbf_temperature=1.0, propagation_scale="linear", protocol=None, seed=42) -> AnnData`

#### Genomic Intervals, AlphaGenome 2 & Sequoia Clients (`intervals`, `ag2_client`, `sequoia_client`)
* `parse_peaks(peaks) -> DataFrame`
* `pack_peaks_into_intervals(peaks_df, *, window_length=1_048_576, edge_margin=32_768) -> list[PackedWindow]`
* `estimate_api_budget(n_metacells, windows) -> dict`
* `BaseATACPredictor` / `BaseWindowATACPredictor` — shared predictor ABCs (`backend_name`, `default_protocol`, `requires_windows`, `requires_ensembl_ids`, `max_conditioning_cells`, `supports_direct_single_cell`).
* `AlphaGenome2Predictor(*, api_key=None, protocol="10x_scatac", peak_agg="mean", cache_dir=None, max_retries=4, base_backoff_s=2.0, timeout=120.0)`
* `MockAlphaGenome2Predictor(peaks_df, tf_to_peak_weights, constitutive_baseline, *, protocol="10x_scatac", peak_agg="mean", cache_dir=None, resolution=128, noise_std=0.05, seed=42)`
* `select_sc_atac_track_indices(metadata, protocol="10x_scatac") -> ndarray`
* `SequoiaATACPredictor(*, model=None, checkpoint_path=None, data=None, genome_fasta=None, peak_embeddings=None, standardize_embeddings=False, standardize_stats_path=None, motifs=None, tf_names=None, tf_mean=None, tf_std=None, acc_log_lib_reference=None, seq_len=None, gene_symbol_col=None, reference_library_size=None, metacell_tf_agg="mean_log1p", peak_batch_size=256, cell_chunk_size=2048, device=None, protocol="sequoia", cache_dir=None)`
  * Also exposes `.predict_cells(rna_adata, peaks_df, *, analysis_adata=None, smooth_tf_knn=False, smooth_tf_steps=1, show_progress=True) -> AnnData` for direct single-cell prediction without metacells.
* `SequoiaModelBundle.from_joint_model(joint_model)` / `SequoiaModelBundle.from_checkpoint(checkpoint_path, *, data=None, tf_names=None, device=None)`
* `MockSequoiaATACPredictor(...)` / `MockSequoiaAccessibilityModel(...)` — pure-NumPy offline Sequoia mock exercising the full adapter pipeline (precomputed embeddings, `pyfaidx` FASTA one-hot windows, TF-binding motifs, caching, metacell & single-cell inference).
* `extract_peak_one_hot_windows(peaks_df, genome_fasta, *, seq_len=2114) -> ndarray`
* `load_sequoia_peak_embeddings(embeddings_source, peaks_df, *, standardize=False, standardize_stats_path=None) -> ndarray`
* `load_sequoia_motif_matrix(motifs_source, peaks_df) -> ndarray`
* `extract_sequoia_tf_expression(rna_adata, tf_names, *, gene_symbol_col=None, reference_library_size=None) -> tuple[ndarray, list[str]]`
* `smooth_tf_expression_knn(tf_matrix, connectivities, *, n_steps=1, include_self=True) -> ndarray`
* `write_mock_genome_fasta(peaks_df, fasta_path, *, tf_to_peak_weights=None, constitutive_baseline=None, seq_len=256, seed=42) -> Path`

#### ENCODE cCREs & ATAC Denoising (`ccres`, `denoise`)
* `download_encode_ccres(version="v4", data_dir="data/encode_ccres", *, force=False) -> Path`
* `load_encode_ccres(version="v4", data_dir="data/encode_ccres", *, ccre_classes=("PLS", "pELS", "dELS"), use_parquet_cache=True) -> DataFrame`
* `map_atac_to_ccres(atac, ccres_df, *, min_overlap_bp=50, drop_empty_ccres=True) -> AnnData`
* `select_genome_wide_ccres(atac_ccre, *, max_windows=12, window_length=1_048_576, edge_margin=32_768, min_cell_frac=0.02, max_ccres_per_window=150, min_ccres_per_window=20, prefer_enhancers_and_promoters=True) -> DataFrame`
* `select_da_ccre_windows(atac_ccre, *, lsi_source_atac=None, ccre_classes=("dELS",), max_windows=8, window_length=1_048_576, edge_margin=32_768, min_cell_frac=0.005, min_cluster_open_frac=0.05, max_ccres_per_window=150, min_ccres_per_window=15, atac_cluster_resolution=0.6, seed=42) -> DataFrame`
* `select_unbiased_ccres(ccres_df, *, chroms=("chr22",), ccre_classes=None, max_windows=None, window_length=1_048_576, edge_margin=32_768, sampling="evenly_spaced", seed=42) -> DataFrame`
* `annotate_ccre_peak_overlaps(ccres_df, called_peaks, *, min_overlap_bp=50) -> DataFrame`
* `compute_atac_lsi_embedding(atac, *, n_components=30, drop_first_component=True, depth_corr_threshold=0.7, min_cells_per_peak=5, seed=42) -> ndarray`
* `build_wknn_transition_matrix(embedding, *, k=30, kernel="gaussian", ka=None, metric="cosine", symmetric=True, include_self=True) -> csr_matrix`
* `diffuse_matrix(transition, x, *, n_steps=2) -> ndarray`
* `denoise_atac_wknn(atac, *, lsi_source_atac=None, k=30, n_steps=2, kernel="gaussian", ka=None, n_lsi=30, drop_first_lsi=True, library_norm=True, target_sum=1e4, seed=42) -> AnnData`

#### Cross-Modal Integration, Generic Multi-Sample Benchmark & Evaluation (`integrate`, `disjoint_benchmark`, `benchmark_suite`, `evaluate`)
* `compute_gene_activity(atac, rna, *, upstream_bp=2_000, length_normalize=True) -> AnnData`
* `evaluate_cross_modal_embedding(ref_emb, qry_emb, *, cell_types=None, k_transfer=15, method_name="integration", cell_names=None) -> IntegrationResult`
  * Key metrics: `rel_pair_dist_median` (linear Euclidean chord distance ratio, `j != i`), `cos_rel_pair_dist_median`, `within_ct_rel_dist_median`, `foscttm` (symmetric mid-rank tie-corrected), `median_rank_pct`, `top5pct_recall`, `label_transfer_acc_rna2atac`, `label_transfer_macro_f1_rna2atac`, `label_transfer_acc_atac2rna`, `modality_mixing`, plus `per_cell_type_metrics`.
* `run_cross_modal_integration_benchmark(rna, measured_atac_ccre, pred_atac_ccre, *, measured_atac_full=None, cell_type_key="cell_type", n_components=25, k_mnn=20, k_anchor=30, hybrid_ag2_weight=0.5, denoise_gene_activity=False, seed=42) -> tuple[DataFrame, dict[str, IntegrationResult]]`
* `split_multiome_disjoint(rna, atac, *, atac_fraction=0.5, stratify_key="cell_type", sample_key=None, seed=42) -> DisjointMultiomeSplit` — stratified 50/50 split (per sample when `sample_key` is set) into disjoint RNA-only and ATAC-only cells with withheld-modality ground truth preserved strictly for post-hoc evaluation.
* `evaluate_disjoint_integration(emb_rna, emb_atac, *, rna_cell_types=None, atac_cell_types=None, rna_samples=None, atac_samples=None, gt_rna_a=None, gt_rna_b=None, gt_atac_a=None, gt_atac_b=None, ...) -> DisjointIntegrationResult` — scIB-style bio conservation + modality mixing (`ilisi_norm`, `asw_modality`, `scib_overall`) + multi-sample `2S`-batch mixing (`ilisi_batch_norm`, `asw_batch`, `scib_overall_batch`).
* `run_disjoint_vertical_benchmark(split, pred_atac_half_a, measured_atac_ccre_half_b, *, cell_type_key="cell_type", sample_key=None, feature_scaling="per_modality", n_components=25, denoise_gene_activity=True, include_snapatac2=True, include_ot=True, include_glue=False, ...) -> tuple[DataFrame, dict[str, DisjointIntegrationResult]]` — compares up to 15 integration pipelines across all 4 strategy families (`1_GeneSpace`, `2_ATACSpace`, `3_Hybrid`, `4_Other` incl. Sinkhorn OT & optional `scglue`, with `2S`-batch Harmony and `use_batch` GLUE when `sample_key` has `>= 2` samples).
* `load_multiome_input(data, atac=None, *, rna_mod_key=None, atac_mod_key=None, rna_counts_layer=None, atac_counts_layer=None, gene_id_col=None, gene_annotation_path=None, sample_key=None, cell_type_key="cell_type") -> tuple[AnnData, AnnData]` — loads paired RNA+ATAC from either a `MuData`/`.h5mu` object or two `AnnData`/`.h5ad` objects linked via `.obs_names`.
* `predict_per_sample(rna_adata, peaks_df, *, sample_key=None, target_k_per_sample=None, cells_per_metacell=80, ...) -> PerSamplePredictionResult` — builds metacells and runs AG2/Sequoia predictions strictly per sample with shared collision-proof v3 caching.
* `cluster_paired_multiome_wnn(rna, atac, *, sample_key=None, modality="wnn", resolution=0.6, n_components=20, n_neighbors=20, seed=42) -> tuple[ndarray, str]` — unbiased paired multiome Leiden clustering via Muon WNN (`muon.pp.neighbors`, with per-modality Harmony alignment for multi-sample cohorts and graceful joint-concat fallback).
* `compute_paired_wnn_gold_standard(rna_full, atac_full, rna_half_names, atac_half_names, ...) -> PairedWNNGoldStandard` — computes the paired RNA+ATAC WNN gold-standard embedding, `muon.tl.umap` coordinates, and ceiling metrics on both provided cell-type labels and unbiased WNN clusters.
* `run_multiome_benchmark(data, atac=None, *, config=BenchmarkConfig(...), predictor=None, ccres_df=None) -> MultiomeBenchmarkResult` — end-to-end generic single- or multi-sample benchmark running Setup 1 (`per_sample`), Setup 2 (`all_independent`), unbiased Paired WNN evaluation + gold standard, optional open-cCRE recovery, and optional pipeline design ablations, automatically saving CSVs, embeddings `.npz`, `metadata.json`, standalone 220-DPI slide PNGs (`figures/`), and a self-contained HTML web report (`benchmark_report.html`).
* `generate_benchmark_html_report(report, output_path, *, title=None, include_umaps=True, max_umap_cells=8000, figures_dir=None, seed=42) -> Path` — renders a self-contained offline HTML report (and optional standalone PNG figures in `figures_dir`) with KPI cards, dataset overview, Setup 1 & Setup 2 tables, unbiased Paired WNN evaluation, Pareto plots, multi-row joint UMAP grids (with Column 1 `★ Gold Std (Paired WNN)`), optional open-cCRE ROC/PR + cross-CT specificity heatmap, and pipeline design ablations.
* `evaluate_predictions(pred_atac, true_atac, *, metacell_key="metacell_id", cell_type_key="cell_type", library_norm_true=True) -> dict[str, float]`
* `evaluate_open_ccre_recovery(pred_atac, measured_atac, *, min_overlap_bp=50, score_agg="max_group", group_key="metacell_id", cell_type_key="cell_type", cell_type_ccre_classes=("dELS",), min_ct_open_frac=0.05, min_ct_fold_change=2.0, min_ct_peaks=10) -> OpenCCRERecoveryResult`

#### Datasets & Mock Generator (`datasets`, `mock_data`)
* `load_10x_multiome_pbmc(variant="pbmc_3k", data_dir="data/pbmc_multiome", *, min_rna_counts=500, max_rna_counts=25_000, max_pct_mt=20.0, min_atac_counts=500, max_atac_counts=100_000, annotate_cell_types=True) -> MultiomeDataset`
* `download_10x_pbmc_h5(variant="pbmc_3k", data_dir="data/pbmc_multiome", *, force=False) -> Path`
* `read_10x_multiome_h5(h5_path) -> MultiomeDataset`
* `annotate_pbmc_cell_types(rna, *, resolution=0.6, seed=42) -> Categorical`
* `select_dense_pilot_peaks(atac, rna, *, loci_genes=..., max_windows=10, ...) -> DataFrame`
* `generate_mock_multiome(*, n_cells=600, n_genes=300, n_peaks=120, seed=42) -> MockMultiomeData`

---

## Repository Structure

```text
RNA2ATAC4integration/
├── README.md
├── pyproject.toml
├── uv.lock
├── docs/
│   ├── progress_report.md                 # Decisions, review log, and benchmark tables
│   └── benchmark_report.html              # Self-contained HTML report with embedded PBMC 3k figures
├── notebooks/
│   ├── 01_mock_quickstart.ipynb           # Offline quickstart on synthetic multiome
│   ├── 02_pbmc_multiome_pilot.ipynb       # Live PBMC 3k pilot across 10 immune loci
│   ├── 03_pbmc_ccre_integration.ipynb     # ENCODE4 cCRE unpaired integration benchmark
│   └── 04_pbmc_denoise_and_k_sweep.ipynb  # wKNN ATAC denoising + metacell-K & sampling sweeps
├── scripts/
│   └── run_multiome_benchmark.py          # Standalone runner for generic single-/multi-sample benchmarks
├── src/rna2atac/
│   ├── _matrix.py                         # Shared typed sparse/dense matrix & normalization helpers
│   ├── api.py                             # Primary notebook-first RNA2ATAC class (AG2 + Sequoia)
│   ├── benchmark_suite.py                 # Generic single-/multi-sample benchmark API (MuData + AnnData)
│   ├── report_html.py                     # Self-contained HTML web report generator (Pareto + UMAPs)
│   ├── prep.py / metacells.py / propagate.py
│   ├── intervals.py / ag2_client.py       # Window packing + AlphaGenome 2 predictor & mock
│   ├── sequoia_client.py                  # Sequoia Part 1 accessibility predictor, loader & mock
│   ├── ccres.py / denoise.py
│   ├── integrate.py / disjoint_benchmark.py / evaluate.py
│   ├── datasets.py / mock_data.py
│   └── pipeline.py / cli.py
└── tests/
    ├── test_prototype.py
    ├── test_integration_and_ccres.py
    ├── test_disjoint_benchmark.py         # 4-strategy disjoint split integration & metric tests
    ├── test_multi_sample_benchmark.py     # Multi-sample Setup 1/2, MuData/.h5mu, isolation & CLI tests
    ├── test_regressions.py
    └── test_sequoia_backend.py            # Sequoia adapter, FASTA, motifs, cache & direct-SC tests
```

---

## Running Tests & Quality Checks

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests scripts
.venv/bin/mypy src/rna2atac
```

---

## Data & API Terms
* **AlphaGenome 2 API:** Subject to Google DeepMind AlphaGenome terms ([https://deepmind.google.com/science/alphagenome/](https://deepmind.google.com/science/alphagenome/)).
* **Sequoia (`quadbio/sequoia`):** Pretrained accessibility models are loaded via `sequoia-sc` ([https://github.com/quadbio/sequoia](https://github.com/quadbio/sequoia)).
* **ENCODE Registry V4 cCREs:** Subject to ENCODE data use policies ([https://www.encodeproject.org/help/rest-api/](https://www.encodeproject.org/help/rest-api/)).
* **10x Genomics PBMC Multiome:** Public demonstration datasets from 10x Genomics.
