# Progress Report & Design Decision Log — `RNA2ATAC4integration`

**Last updated:** 2026-11-26  
**Project goal:** Evaluate and build a reusable Python package around the **AlphaGenome 2 (AG2)** API to predict single-cell chromatin accessibility (`scATAC-seq`) profiles from human `scRNA-seq` data, and use those sequence-grounded predictions as a complementary bridge for **unpaired scRNA-seq ↔ scATAC-seq cross-modal integration**.

---

## 1. Scientific Motivation & Conceptual Framing

Unpaired ("diagonal") single-cell RNA–ATAC integration faces an unshared feature space (genes vs. peaks/regulatory elements). Existing paradigms bridge this gap in distinct ways:

| Paradigm | Direction / Mechanism | Core Limitation | Role of AG2 RNA → ATAC |
| :--- | :--- | :--- | :--- |
| **Gene Activity** (Signac, ArchR, Cicero) | ATAC → RNA (sum peaks over gene body + promoter) | Loses distal enhancers (10–500 kb), where most cell-state specificity lives. | Projects RNA directly into **native regulatory element / peak space**, modeling up to 1-Mb sequence context and distal enhancer opening. |
| **Feature-Graph Alignment** (GLUE, FigR) | Joint RNA + ATAC via prior regulatory graph | Prior graphs are typically static/context-agnostic (distance or bulk Hi-C). | Provides cell-state-specific regulatory priors and distal enhancer profiles zero-shot. |
| **Paired / Mosaic Models** (MultiVI, Cobolt, BABEL) | Paired multiome bridge cells or count-matrix translators | Requires paired cells (MultiVI) or is locked to training peak vocabularies (BABEL). | Sequence-grounded and **peak-agnostic**: predicts accessibility over arbitrary GRCh38 coordinates (including universal ENCODE cCREs) zero-shot without paired training data. |

**Core working hypothesis:** Predicting `scATAC` from `scRNA` via AlphaGenome 2 (`cell_conditioning` + `OutputType.SC_ATAC`) is **complementary** to ATAC-inferred gene activity (combining distal enhancer resolution in regulatory space with promoter/gene-body signal in gene space) and can also provide cell-state-specific priors for graph/contrastive integration.

---

## 2. Key Architectural & Methodological Decisions

### 2.1 Metacell Construction via High-Resolution Clustering (vs. SEACells / MetaCell)
* **Decision:** Use **high-resolution Leiden clustering** (binary-searched over `resolution` to hit a user-defined budget `target_k`) rather than dedicated metacell algorithms (SEACells, MetaCell).
* **Rationale:**
  * The practical bottleneck is the **AG2 API budget** ($K \times N_{\text{windows}}$). High-resolution clustering directly controls $K$ while preserving rare populations better than uniform k-means.
  * AG2 `cell_conditioning` accepts up to **`MAX_CONDITIONING_CELLS = 256`** raw integer UMI profiles per condition (with unique valid Ensembl `ENSG...` gene IDs).
  * **Safeguards implemented (`src/rna2atac/metacells.py`):**
    * Small clusters (`< min_cells_per_metacell`) are merged iteratively into their nearest PCA centroid to avoid noisy AG2 condition embeddings.
    * Large clusters (`> 256` cells) default to **`sampling="core"`** (selecting the 256 cells closest to the cluster centroid in PCA space) rather than purely random subsampling, reducing boundary/doublet contamination (`sampling="random"` via `gene_counts_condition.subsample` is also supported).

### 2.2 Single-Cell Propagation via Soft-Clustering Membership ($W$)
* **Decision:** Represent each single cell $i$ as a convex soft-membership combination over the $K$ metacell hallmarks:
  $$\hat{A}_{\text{cell}} = W \hat{A}_{\text{metacell}}, \quad W \in \mathbb{R}_{\ge 0}^{N \times K}, \quad \sum_{k=1}^K W_{ik} = 1$$
* **Rationale & Empirical Selection:**
  * Four pluggable weight builders were implemented (`knn_diffusion`, `gmm`, `topk_rbf`, `hard`), all swappable with **zero extra AG2 API calls** via `.repropagate()`.
  * On real human PBMC data, **`knn_diffusion` (default)** consistently outperformed `hard`, `gmm`, and `topk_rbf`. Diagonal `gmm` and Euclidean `topk_rbf` blur across curved, non-Gaussian lineage boundaries, whereas kNN-graph diffusion respects the RNA manifold geometry while smoothly interpolating within continuous states.
  * Both `linear` ($\mathbb{E}[A \mid x_i] = \sum_k P(k \mid x_i)\hat{A}_k$) and `log1p` propagation scales were tested and found nearly identical (`linear` kept as default; `log1p` and per-peak `zscore` layers are stored on the output `AnnData` to strip constitutive accessibility before integration).

### 2.3 AlphaGenome 2 Live API Discovery & Multi-Channel Caching
* **Live API verification (`alphagenome==2.0.0`):**
  * Confirmed `encode_cells` (~0.3s) and `predict_interval(OutputType.SC_ATAC)` (~0.45s for 16 kb; ~1.8s single-threaded / ~0.55s effective with `max_workers=4` for 1 Mb) at **1-bp resolution**.
  * **Important discovery:** Live AG2 `SC_ATAC` returns **5 protocol channels** and does **not** have a dedicated `10x Multiome` channel:
    1. `EasySci-ATAC` (`easy_sci`)
    2. `SHARE-seq` (`cellranger`)
    3. `scATAC-seq 10X` (`bowtie2`)
    4. `scATAC-seq 10X` (`cellranger`) → **default (`protocol="10x_scatac"`)**
    5. `sciATAC-seq` (`bowtie2`)
* **Engineering adaptations (`src/rna2atac/ag2_client.py`):**
  * **Protocol-agnostic multi-channel disk caching:** Each `(metacell, window)` API call pools and caches **all 5 protocol channels** as an atomic `.npz` file (plus `sc_atac_track_metadata.csv`), enabling instant protocol switching (`.select_protocol(...)`) with **0 extra API calls**.
  * **Direct bin indexing:** `pool_all_channels_over_peaks()` indexes track values directly in bin coordinates instead of `TrackData.slice_by_interval()`, avoiding `ValueError` when arbitrary peak widths are not divisible by track resolution.
  * **Lazy client initialization:** `AlphaGenome2Predictor` only loads `ALPHAGENOME_API_KEY` and opens a gRPC channel upon a cache miss, so 100%-cached notebooks run cleanly offline.
  * **Parallel execution:** Added thread-safe `max_workers` support (`ThreadPoolExecutor`) with exponential backoff retries (~4× throughput speedup).
  * **Offline mock fidelity:** `MockAlphaGenome2Predictor` mirrors the exact 5 live metadata channels and runs real `gene_counts_condition.from_anndata()` proto validation offline.

### 2.4 Notebook-First Python Package Design
* **Decision:** Center the UX on an interactive, stateful Python class `rna2atac.RNA2ATAC` (`src/rna2atac/api.py`) tailored for Jupyter notebooks, with the CLI (`src/rna2atac/cli.py`) retained as a lightweight wrapper.
* **Key workflow conveniences:** `.metacell_summary()`, `.budget_summary()` (pre-flight API call inspection before spending calls), `.encode_cells_diagnostic()`, `.track_metadata()`, zero-API-cost `.select_protocol()` and `.repropagate()`, `.compare_weight_methods()`, and `.benchmark_integration()`.

### 2.5 Universal ENCODE Registry V4 GRCh38 cCRE Feature Space
* **Decision:** Adopt **ENCODE Registry V4 GRCh38 cCREs** (`https://downloads.wenglab.org/Registry-V4/GRCh38-cCREs.bed`, `1,766,201` regulatory `PLS`/`pELS`/`dELS` elements) instead of dataset-specific called peaks (`src/rna2atac/ccres.py`).
* **Rationale & Evolution:**
  * Provides a universal, dataset-agnostic regulatory vocabulary (`EH38E...` IDs) with explicit biological annotations (`PLS` promoter, `pELS` proximal enhancer, `dELS` distal enhancer).
  * Implemented fast vectorized per-chromosome overlap projection (`map_atac_to_ccres`, ~1.9s on 98k PBMC peaks × 1.77M cCREs, no external `bedtools` dependency) and parquet caching (`data/encode_ccres/`).
  * **Critical refinement from benchmarking:** Ranking 1-Mb windows by naive Bernoulli variance `p*(1-p)` over all `PLS+pELS+dELS` over-selected gene-dense housekeeping chromosomes (`chr19`, `chr17`), filling 78% of the budget with constitutive promoters where cross-state $r \approx 0.43$. Replacing this with **`select_da_ccre_windows(..., ccre_classes=("dELS",))`**—which clusters measured ATAC alone (**zero RNA leakage**) and ranks 1-Mb windows by between-cluster F-ratio of **`dELS` distal enhancers**—dramatically improved both standalone AG2 accuracy and Hybrid complementarity.

### 2.6 Weighted-kNN Diffusion Denoising for Measured scATAC Benchmarking
* **Decision:** Implement CellMapper (`quadbio/cellmapper`) / HNOCA-tools (`devsystemslab/HNOCA-tools`) style **ATAC-only weighted-kNN diffusion denoising** (`src/rna2atac/denoise.py`).
* **Implementation:** Build a Signac/ArchR-style TF-IDF + SVD LSI embedding strictly from measured ATAC (`compute_atac_lsi_embedding`, dropping depth-correlated LSI-1) → construct a row-stochastic symmetric transition matrix $M$ (`gaussian` adaptive-bandwidth kernel or `jaccard` SNN overlap kernel) → diffuse $X_{\text{ATAC}}^{\text{denoised}} = M^t X_{\text{ATAC}}$ ($t \in \{1, 2, 3\}$).
* **Scientific safeguard:** Strictly ATAC-only (zero RNA leakage). Also added auto-matched normalization in `src/rna2atac/integrate.py` (`log1p` + per-cCRE z-score when measured ATAC is denoised, TF-IDF + z-score when raw sparse).

---

## 3. Summary of Implemented Modules & Notebooks

| Module / File | Role |
| :--- | :--- |
| `src/rna2atac/api.py` | Notebook-first stateful `RNA2ATAC` interface |
| `src/rna2atac/prep.py` | Raw integer UMI + Ensembl ID validation, normalization, PCA, kNN graph |
| `src/rna2atac/metacells.py` | High-res Leiden clustering, small-cluster merging, core/random sampling, soft weights $W$ |
| `src/rna2atac/intervals.py` | Peak/BED parser, greedy 1-Mb (or 500k/100k/16k) interval packing, API budget estimator |
| `src/rna2atac/ag2_client.py` | Live `AlphaGenome2Predictor` (lazy init, 5-channel cache, `max_workers`, retries) & `MockAlphaGenome2Predictor` |
| `src/rna2atac/propagate.py` | Metacell → single-cell propagation (`linear` / `log1p`) + `log1p` & `zscore` layers |
| `src/rna2atac/ccres.py` | ENCODE Registry V4/V3 GRCh38 cCRE loader, parquet cache, `map_atac_to_ccres`, `select_genome_wide_ccres`, `select_da_ccre_windows` |
| `src/rna2atac/denoise.py` | ATAC-only LSI + weighted-kNN transition matrix (`gaussian` / `jaccard`) + $M^t$ diffusion denoising |
| `src/rna2atac/integrate.py` | Unpaired integration benchmark (`AG2_direct`, `AG2_MNN`, `GeneActivity`, `Hybrid`), same-cell relative distance, within-CT relative distance, FOSCTTM, label transfer |
| `src/rna2atac/evaluate.py` | Per-peak (cell & metacell, stratified by class) Pearson/Spearman correlations & top-1 retrieval |
| `src/rna2atac/datasets.py` | Public 10x Genomics PBMC 3k/10k Multiome H5 downloader, reader, marker annotator, pilot loci selector |
| `src/rna2atac/mock_data.py` | Synthetic human paired multiome generator (discrete lineages + continuous T-cell activation trajectory) |
| `src/rna2atac/pipeline.py` & `cli.py` | Functional pipeline helpers and optional `rna2atac` CLI (`mock-demo`, `predict`) |
| `notebooks/01_mock_quickstart.ipynb` | Offline interactive quickstart on synthetic human multiome |
| `notebooks/02_pbmc_multiome_pilot.ipynb` | Live PBMC 3k Multiome pilot across 10 canonical immune loci (protocol & weight comparisons) |
| `notebooks/03_pbmc_ccre_integration.ipynb` | Unbiased genome-wide ENCODE4 cCRE unpaired integration benchmark |
| `notebooks/04_pbmc_denoise_and_k_sweep.ipynb` | Weighted-kNN ATAC denoising ablation + metacell-$K$ sweep on ATAC-DA ENCODE4 `dELS` |
| `tests/test_prototype.py` & `tests/test_integration_and_ccres.py` | 9 automated pytest tests covering all modules offline |

---

## 4. Empirical Benchmark Results (10x Genomics Human PBMC 3k Multiome, `2,654` QC-Filtered Cells)

### 4.1 Pilot 1 — Canonical PBMC Immune Loci (`597` Called Peaks: `393` Distal, `204` Promoter; `13` Metacells × `10` 1-Mb Windows = `130` Calls)
* **Best protocol:** `10x_scatac` (`scATAC-seq 10X` cellranger), `10x_scatac_bowtie2`, and `10x_scatac_all` tied at the top and clearly beat `share_seq` and `easy_sci_atac`:
  * `10x_scatac`: metacell $r = \mathbf{0.7414}$ (**distal $r = 0.7828$**, promoter $r = 0.6618$), single-cell $r = 0.1737$, metacell top-1 retrieval = `69.2%`, **cell-type top-1 retrieval = `100.0%` (7/7)**.
  * `share_seq` / `easy_sci_atac`: metacell $r = 0.7292 / 0.7286$, cell-type top-1 = `85.7%`.
* **Best soft-weight method:** `knn_diffusion` (`cell_r = 0.1737`, `mc_r = 0.7414`) beat `hard` (`0.1721`), `gmm` (`0.1666`), and `topk_rbf` (`0.1663`).

### 4.2 Pilot 2 — Unbiased Genome-Wide ENCODE4 cCREs (`1,800` `PLS`/`pELS`/`dELS` across `12` Windows = `0.4%` of Genome; `156` Calls)
* **Stratified accuracy:** `dELS` distal enhancers achieved **metacell $r = 0.6168$** (single-cell $r = 0.1564$) vs. `PLS` promoters ($0.4308$ / $0.0825$) and `pELS` ($0.4269$ / $0.0855$).
* **Complementarity confirmed:** Adding just `12 Mb` (`0.4%` of genome) of AG2-predicted cCREs (`w_AG2 = 0.25`) to **full-genome 98,290-peak Gene Activity** improved unpaired **FOSCTTM from `0.1585` → `0.1488`**.
* **Zero-API-call `dELS` ablation:** Filtering the `1,800` cCREs to **only the `401` `dELS` distal enhancers** improved standalone `AG2_direct` FOSCTTM (`0.2200 → 0.2030`) and Hybrid (`0.50`) RNA→ATAC label transfer (`68.9% → 73.0%`).

### 4.3 Pilot 3 — ATAC-DA ENCODE4 `dELS` (`877` Distal Enhancers across `6` Windows = `0.2%` of Genome) + Weighted-kNN Denoising + Metacell-$K$ Sweep

#### A. Effect of ATAC-Only Weighted-kNN Diffusion Denoising (`K = 30`, `k = 30` neighbors)
| Observed ATAC Target | Single-Cell $r$ ↑ | `AG2_direct` Rel. Dist ↓ | `AG2_direct` Within-CT Rel. Dist ↓ | `AG2_direct` FOSCTTM ↓ | `AG2_MNN` FOSCTTM ↓ | `AG2_direct` LT (RNA→ATAC) ↑ | `AG2_MNN` LT (ATAC→RNA) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_t0` | 0.2348 | 0.3802 | 0.9874 | 0.1643 | 0.1714 | 73.6% | 84.0% |
| `gaussian_t1` | 0.6957 | 0.1069 | 0.8299 | 0.0785 | 0.0697 | 92.1% | **95.4%** |
| **`gaussian_t2`** | **0.8053** | **0.0861** | **0.7778** | **0.0734** | **0.0652** | 92.4% | 92.5% |
| `gaussian_t3` | 0.8360 | 0.0750 | 0.7357 | 0.0714 | 0.0657 | 92.2% | 93.4% |
| `jaccard_t2` | 0.7962 | 0.0893 | 0.7914 | 0.0745 | 0.0665 | **93.0%** | 92.7% |

* Even on **100% raw un-denoised ATAC (`raw_t0`)**, just **6 Mb (`0.2%` of genome)** of ATAC-DA ENCODE4 `dELS` nearly matched full-genome 98k-peak Gene Activity on FOSCTTM (`0.1643` vs `0.1614`), and **Hybrid (`AG2 + GeneActivity`) beat BOTH** (`FOSCTTM = 0.1466`, RNA→ATAC label transfer `79.5%` vs `73.6%` AG2 / `77.9%` GA).
* With **ATAC-only wKNN diffusion (`gaussian_t2`)**, same-cell relative distance on the fixed ATAC embedding dropped to **`0.0429`** (`MNN`, **~23× closer than random**) and **within-cell-type relative distance** dropped to **`0.5089`** (**~2× closer than same-cell-type peers**), with `FOSCTTM = 0.0652` and `92–95%` label transfer.

#### B. Metacell-$K$ Scaling Curve (`6` ATAC-DA `dELS` Windows, `gaussian_t2` Denoised ATAC, `max_workers=4`)
| `target_k` (`actual_k`) | Live Calls | Wall Time | Denoised `cell_r` ↑ | `AG2_MNN` Rel. Dist ↓ | Within-CT Rel. Dist (`MNN`) ↓ | `AG2_MNN` FOSCTTM ↓ | `AG2_MNN` LT (RNA→ATAC) ↑ | Raw `Hybrid` FOSCTTM ↓ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `7` (`7`) | 42 | 26s | 0.7867 | 0.0868 | 0.9998 | 0.1436 | 83.0% | 0.1571 |
| `15` (`14`) | 84 | 51s | 0.7837 | 0.0509 | 0.6083 | 0.0701 | 91.7% | 0.1467 |
| **`30` (`29`)** | **174** | **92s** | **0.8053** | **0.0429** | **0.5089** | **0.0652** | **91.9%** | **0.1466** |
| `45` (`45`) | 270 | 149s | 0.8062 | 0.0418 | 0.4947 | 0.0645 | 92.0% | 0.1456 |

* **Practical guideline:** Target **`~80–100` cells per metacell** (elbow at `K ≈ 25–30` for ~2.7k PBMCs). Below `K = 15`, within-cell-type sub-states cannot be resolved; above `K = 30`, accuracy saturates while API cost grows linearly.

---

## 5. Open Questions & Suggested Next Steps

1. **Symmetric Denoised Hybrid Integration:** In Pilot 3, measured ATAC cCREs were denoised via $M^t$ while Gene Activity was kept raw; applying the same ATAC transition matrix $M^t$ to Gene Activity will give a strictly symmetric denoised comparison of `AG2` vs `GeneActivity` vs `Hybrid`.
2. **Harder Biological Regimes:** Benchmark on continuous developmental differentiation (e.g., BMMC hematopoiesis / brain organoids where chromatin priming occurs) and larger cohorts (`pbmc_10k`), plus test imbalanced cell-type proportions across RNA and ATAC.
3. **Integration Backends:** Benchmark using AG2-predicted `dELS` profiles directly with **GLUE** (state-aware regulatory guidance graph), **Harmony/Seurat CCA**, and **Optimal Transport (moscot / POT)**.
4. **Visualization Helpers:** Add notebook plotting utilities (`plot_atac_umap_overlay`, `plot_relative_distance_hist`, `plot_k_sweep_curve`) to `rna2atac`.
