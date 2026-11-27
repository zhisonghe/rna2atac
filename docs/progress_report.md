# Progress Report & Design Decision Log — `RNA2ATAC4integration`

**Last updated:** 2026-11-27  
**Project goal:** Evaluate and build a reusable Python package supporting **AlphaGenome 2 (AG2)** and **Sequoia** (`quadbio/sequoia` Part 1 chromatin accessibility models) to predict single-cell chromatin accessibility (`scATAC-seq`) profiles from human `scRNA-seq` data, and use those sequence-grounded predictions as a complementary bridge for **unpaired scRNA-seq ↔ scATAC-seq cross-modal integration**.

---

## 1. Scientific Motivation & Conceptual Framing

Unpaired ("diagonal") single-cell RNA–ATAC integration faces an unshared feature space (genes vs. peaks/regulatory elements). Existing paradigms bridge this gap in distinct ways:

| Paradigm | Direction / Mechanism | Core Limitation | Role of AG2 RNA → ATAC |
| :--- | :--- | :--- | :--- |
| **Gene Activity** (Signac, ArchR, Cicero) | ATAC → RNA (sum peaks over gene body + promoter) | Loses distal enhancers (10–500 kb), where much cell-state specificity lives. | Projects RNA directly into **native regulatory element / peak space**, modeling up to 1-Mb sequence context and distal enhancer opening. |
| **Feature-Graph Alignment** (GLUE, FigR) | Joint RNA + ATAC via prior regulatory graph | Prior graphs are typically static/context-agnostic (distance or bulk Hi-C). | Provides cell-state-specific regulatory priors and distal enhancer profiles without requiring paired multiome training data. |
| **Paired / Mosaic Models** (MultiVI, Cobolt, BABEL) | Paired multiome bridge cells or count-matrix translators | Requires paired cells (MultiVI) or is locked to training peak vocabularies (BABEL). | Sequence-grounded and **peak-agnostic**: predicts accessibility over arbitrary GRCh38 coordinates (including universal ENCODE cCREs) without peak harmonization. |

**Core working hypothesis:** Predicting `scATAC` from `scRNA` via AlphaGenome 2 (`cell_conditioning` + `OutputType.SC_ATAC`) is **complementary** to ATAC-inferred gene activity (combining distal enhancer resolution in regulatory space with promoter/gene-body signal in gene space) and can also provide cell-state-specific priors for graph/contrastive integration.

---

## 2. Key Architectural & Methodological Decisions

### 2.1 Metacell Construction via High-Resolution Clustering (vs. SEACells / MetaCell)
* **Decision:** Use **high-resolution Leiden clustering** (binary-searched on *post-merge* cluster count to hit a user-defined budget `target_k`) rather than dedicated metacell algorithms (SEACells, MetaCell).
* **Safeguards implemented (`src/rna2atac/metacells.py`):**
  * Small clusters (`< min_cells_per_metacell`) are merged iteratively into their strongest **RNA kNN graph neighbor cluster** (avoiding cross-lineage Euclidean centroid merges).
  * Large clusters (`> 256` cells, AG2's `MAX_CONDITIONING_CELLS` cap) support both `sampling="core"` (default) and `sampling="random"`; empirical ablation at `K=15` confirmed both perform identically (`raw_mc_r = 0.7324` vs `0.7322`).

### 2.2 Single-Cell Propagation via Soft-Clustering Membership ($W$)
* **Decision:** Represent each single cell $i$ as a convex soft-membership combination over the $K$ metacell hallmarks:
  $$\hat{A}_{\text{cell}} = W \hat{A}_{\text{metacell}}, \quad W \in \mathbb{R}_{\ge 0}^{N \times K}, \quad \sum_{k=1}^K W_{ik} = 1$$
* **Implementation & Audit Fixes (`src/rna2atac/metacells.py`):**
  * Four pluggable weight builders (`knn_diffusion`, `gmm`, `topk_rbf`, `hard`), all swappable with **0 extra API calls** via `.repropagate()`.
  * **`knn_diffusion` (default):** Degree-normalized random walk `(1 - alpha) * I + alpha * P_conn` on the RNA kNN graph (uniform self-retention independent of node degree).
  * **`gmm`:** Fixed-mean diagonal Gaussian posterior (QDA) strictly anchored to Leiden centroids `centroids_pca` (no EM centroid drift/swapping).
  * **`topk_rbf`:** Per-metacell intra-cluster spread `sigma_k` (median distance of cluster members to own centroid) instead of inter-lineage centroid distance.

### 2.3 AlphaGenome 2 Live API Discovery & Hardened Caching
* **Live API verification (`alphagenome==2.0.0`):**
  * Confirmed `encode_cells` (~0.3s) and `predict_interval(OutputType.SC_ATAC)` at **1-bp resolution** (~1.8s/1-Mb sequential; ~0.5s effective at `max_workers=4`).
  * Live AG2 `SC_ATAC` returns **5 protocol channels** (no separate `10x Multiome` channel): `EasySci-ATAC`, `SHARE-seq` (`cellranger`), `scATAC-seq 10X` (`bowtie2`), `scATAC-seq 10X` (`cellranger` — **default `protocol="10x_scatac"`**), and `sciATAC-seq`.
* **Engineering hardening (`src/rna2atac/ag2_client.py`):**
  * **Content-addressed v3 multi-channel cache:** Hashes predictor identity + conditioning cell SHA-256 content digest (barcodes, gene IDs, UMI counts) + genomic interval `(chrom, start, end)` + `peak_agg` + peak coords, caching all 5 channels atomically so protocol switching costs 0 API calls and reusing a `cache_dir` across different `target_k`/`sampling`/datasets never collides.
  * **Thread-safe parallel execution (`max_workers`):** Lock-guarded lazy client initialization using side-effect-free `dotenv.dotenv_values()` (precedence: explicit arg → `os.environ` → workspace `.env` → `~/.env`), atomic metadata CSV writes, and transient-only gRPC retries with jitter.
  * **Strict interval containment & direct bin indexing:** `pool_all_channels_over_peaks()` validates exact containment and indexes directly in bin coordinates.

### 2.4 Universal ENCODE Registry V4 GRCh38 cCRE Feature Space
* **Decision:** Adopt **ENCODE Registry V4 GRCh38 cCREs** (`1,766,201` regulatory `PLS`/`pELS`/`dELS` elements; `src/rna2atac/ccres.py`).
* **Key refinements:**
  * `map_atac_to_ccres` enforces `min_overlap_bp=50` (preventing 1-bp grazing peaks from capturing 100% weight) and scales weights by overlap fraction of each cCRE (`total weight <= 1.0` per peak).
  * `select_da_ccre_windows(..., ccre_classes=("dELS",))` clusters measured ATAC alone (**zero RNA leakage**), filters by **per-cluster open fraction** (`min_cluster_open_frac=0.05`, preserving rare cell-type enhancers), scores binary between-cluster variance ratio (`da_eta_sq`), and strictly enforces `<= max_windows`.

### 2.5 Weighted-kNN Diffusion Denoising & Fair Cross-Modal Integration Evaluation
* **ATAC-only denoising (`src/rna2atac/denoise.py`):** CellMapper / HNOCA-tools style ATAC-LSI → symmetric weighted-kNN transition matrix $M$ (`gaussian` or self-inclusive SNN `jaccard`) → library-normalized $M^t X$ diffusion.
* **Rigorous integration metrics (`src/rna2atac/integrate.py`):**
  * **Mid-rank tie-corrected FOSCTTM & `top5pct_recall`:** Penalizes tied identical metacell vectors properly (collapsed constant predictions score `FOSCTTM = 0.50`, not `0.00`).
  * **Linear Euclidean chord relative distance:** `||u_i - v_i||_2 / median_{j != i} ||u_i - v_j||_2` (excluding diagonal `j == i`, eliminating quadratic cosine-distance exaggeration; cosine ratio is also stored separately).
  * **Unhandicapped `GeneActivity` baseline:** Gene-length-normalized activity (`RPK`-like scaling), full-genome library-normalized HVG selection via `scanpy.pp.highly_variable_genes`, depth-correlated LSI-1 removal on raw ATAC SVD, deduplicated unique-anchor MNN correction, and `denoise_gene_activity=True` to apply the exact same ATAC $M^t$ operator symmetrically to `GeneActivity`.

---

## 3. Code Review & Hardening Log (2026-11-26)

Two independent reviews (Scientific/Statistical Rigor + Code/API Quality) identified and drove fixes for:
* **Scientific fixes:** Mid-rank tie correction in `FOSCTTM`/`top5pct_recall`; linear chord relative distance + off-diagonal median masking; fixed `GeneActivity` (gene-length norm + full-library HVG selection + symmetric `denoise_gene_activity=True`); raw ATAC LSI-1 depth filtering; fixed-mean QDA `gmm` & intra-cluster `topk_rbf`; library normalization before wKNN diffusion + self-inclusive SNN `jaccard`; per-cluster open-fraction filtering & `da_eta_sq` naming in `select_da_ccre_windows`; `min_overlap_bp=50` in `map_atac_to_ccres`; library-normalized pseudobulk `evaluate_predictions`; `%MT <= 20%` QC in `load_10x_multiome_pbmc`; `local6Mb` vs `fullLSI` denoising ablation and `core` vs `random` sampling ablation.
* **Engineering fixes:** Content-addressed v3 cache keys (fixing `mc_000` collisions); thread-safe `_ensure_client()`, deterministic per-call mock RNG, and atomic metadata CSV writes; positional-index + bounds/infinite-loop guards in `pack_peaks_into_intervals`; stale prediction invalidation in `RNA2ATAC.build_metacells()`/`.pack_windows()`; `alphagenome>=2.0.0` + direct deps (`h5py`, `pyarrow`, `tqdm`) in `pyproject.toml`; transient-only gRPC retries with jitter; strict containment check in `pool_all_channels_over_peaks`; 9 dedicated regression tests (`tests/test_regressions.py`, all `18/18` tests passing).
* **Python package readability & strict-typing pass (`python-pro` skill, commit `f309fed`):** Extracted shared typed sparse/dense matrix & normalization helpers (`src/rna2atac/_matrix.py`), refactored all source modules for descriptive self-documenting variable names, comprehensive Google-style docstrings (`Args`/`Returns`/`Raises`), `pathlib` paths, and modern Python 3.11+ typing (`X | None`, `collections.abc`), and enforced `ruff` + `mypy --strict` in `pyproject.toml` (`0` lint warnings, `0` mypy errors).

---

## 4. Empirical Benchmark Results (10x Genomics Human PBMC 3k Multiome)

### 4.1 Earlier Exploratory Pilots (Pre-Hardening Summary)
* **Pilot 1 (10 canonical PBMC immune loci, `597` called peaks, `13` metacells):** `10x_scatac` (`scATAC-seq 10X` cellranger) clearly outperformed `share_seq` and `easy_sci_atac` (`metacell r = 0.7414` overall; `0.7828` distal vs `0.6618` promoter), confirming `10x_scatac` as default. *(Caveat: 10x H5 `interval` is unstranded, so Pilot 1's promoter/distal split treated both 5' and 3' ends as TSS.)*
* **Pilot 2 (12 unbiased genome-wide ENCODE4 windows, `1,800` `PLS+pELS+dELS`):** `dELS` distal enhancers achieved much higher cross-state correlation (`mc_r = 0.6168`, `cell_r = 0.1564`) than constitutive `PLS` (`0.4308`) and `pELS` (`0.4269`), motivating `dELS`-focused ATAC-DA window selection.

### 4.2 Cleaned, Tie-Safe, Symmetric Benchmark (`2,605` QC-Filtered PBMCs with `%MT <= 20%`, `895` ATAC-DA ENCODE4 `dELS` across `6` 1-Mb Windows = `0.2%` of Genome)

All numbers below use **mid-rank tie-corrected FOSCTTM**, **linear Euclidean chord relative distance** (`1.0` = random, `0.20` = 5× closer in chord distance), **gene-length-normalized full-library-HVG `GeneActivity`**, and **collision-proof v3 cache** (`cache/pbmc3k_da_dels_v3`, `max_workers=4`).

#### Table 1 — Metacell-$K$ Sweep on RAW Un-Denoised ATAC
| `target_k` (`actual_k`) | `cell_r` ↑ | `mc_r` ↑ | `AG2_direct` Chord Rel. Dist ↓ | `AG2_direct` FOSCTTM ↓ | `AG2_MNN` FOSCTTM ↓ | **Full-Genome `GeneActivity_MNN` FOSCTTM** ↓ | `Hybrid` FOSCTTM ↓ | `AG2_MNN` LT ↑ | `GA_MNN` LT ↑ | `Hybrid` LT ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `7` (`7`) | 0.2224 | 0.7833 | 0.5898 | 0.1651 | 0.1691 | 0.0781 | 0.0955 | 73.9% | 89.3% | 86.7% |
| `15` (`15`) | 0.2256 | 0.7324 | 0.5978 | 0.1580 | 0.1618 | 0.0781 | 0.0941 | 75.1% | 89.3% | 87.0% |
| `30` (`30`) | 0.2316 | 0.6863 | 0.5873 | 0.1566 | 0.1617 | 0.0781 | 0.0948 | 77.0% | 89.3% | 87.1% |
| `45` (`45`) | 0.2317 | 0.6511 | 0.5877 | 0.1559 | 0.1613 | 0.0781 | 0.0945 | 77.3% | 89.3% | 87.4% |

*Honest takeaway on raw sparse ATAC:* Once `GeneActivity` is properly normalized, full-genome raw `GeneActivity_MNN` (`98,290` peaks, `FOSCTTM = 0.0781`) strongly outperforms raw 6-Mb AG2 (`895` peaks, `FOSCTTM = 0.1566`) because a cell has ~100× more raw fragments across 98k peaks than across 895 peaks.

#### Table 2 — Metacell-$K$ Sweep on SYMMETRIC Denoised ATAC + GeneActivity (`fullLSI_gauss_t2`, $M^2$ applied to BOTH)
| `target_k` (`actual_k`) | Calls (Time) | Neighborhood-Smoothed $r$ ↑ | `AG2_MNN` Chord Dist ↓ | Within-CT Chord Dist ↓ | `AG2_MNN` FOSCTTM ↓ | `GA_MNN` (Denoised) FOSCTTM ↓ | **`Hybrid` FOSCTTM** ↓ | `AG2_MNN` LT ↑ | `GA_MNN` LT ↑ | `Hybrid` LT ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `7` (`7`) | 42 (25s) | 0.7787 | 0.2576 | 0.9793 | 0.0963 | 0.0575 | 0.0590 | 89.5% | 94.6% | **95.2%** |
| `15` (`15`) | 90 (52s) | 0.7804 | 0.2043 | 0.7316 | 0.0659 | 0.0575 | **0.0534** | 94.1% | 94.6% | 95.1% |
| **`30` (`30`)** | **180 (91s)** | **0.8055** | **0.2007** | **0.6758** | **0.0621** | 0.0575 | **0.0523** | **95.4%** | 94.6% | 95.1% |
| `45` (`45`) | 270 (132s) | 0.8051 | 0.1970 | 0.6460 | 0.0604 | 0.0575 | **0.0518** | 95.2% | 94.6% | 94.9% |

*Key scientific finding:* Under **strictly symmetric ATAC-only denoising** (both `AG2` cCREs and `GeneActivity` diffused with the exact same ATAC $M^2$) and **mid-rank tie-corrected FOSCTTM**:
* Standalone 6-Mb `AG2_MNN` (`FOSCTTM = 0.0621`, `LT = 95.4%`, chord distance `0.201` ≈ **5.0× closer** than random, within-cell-type chord distance `0.676` ≈ **1.48× closer** than same-cell-type peers) rivals full-genome `GeneActivity_MNN` (`0.0575`, `LT = 94.6%`).
* **Symmetric `Hybrid (AG2 dELS + GeneActivity)` strictly outperforms BOTH (`FOSCTTM = 0.0523` at `K=30`, `0.0518` at `K=45`)**, confirming genuine distal-enhancer complementarity.
* Elbow sits around **`K ≈ 25–30`** (~80–100 cells/metacell on this PBMC cohort).

#### Table 3 — Denoising Graph Source & Kernel Ablation at `K = 30` (Symmetric `GeneActivity`)
| Observed ATAC Target | Smoothed $r$ ↑ | `AG2_MNN` Chord Dist ↓ | Within-CT Chord Dist ↓ | `AG2_MNN` FOSCTTM ↓ | `GA_MNN` FOSCTTM ↓ | `Hybrid` FOSCTTM ↓ | `AG2_MNN` LT ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `raw_t0` | 0.2316 | 0.5890 | 0.9714 | 0.1617 | 0.0781 | 0.0948 | 77.0% |
| `local6Mb_gauss_t2` *(6-Mb LSI only)* | 0.6334 | 0.4408 | 0.9844 | 0.1692 | 0.1433 | 0.1500 | 74.7% |
| `fullLSI_gauss_t1` *(full ATAC LSI, $t=1$)* | 0.6525 | 0.2431 | 0.7188 | 0.0684 | 0.0566 | 0.0540 | **95.4%** |
| **`fullLSI_gauss_t2`** *(full ATAC LSI, $t=2$)* | **0.8055** | **0.2007** | **0.6758** | **0.0621** | 0.0575 | **0.0523** | 95.4% |
| `fullLSI_jacc_t2` *(full ATAC LSI, SNN Jaccard)* | 0.7893 | 0.2045 | 0.6814 | 0.0633 | 0.0576 | 0.0533 | 95.2% |

*Crucial architectural takeaway:* A 6-Mb-only ATAC graph (`local6Mb_gauss_t2`) is too sparse to improve `FOSCTTM`. The winning practical strategy for unpaired integration is to **use the full measured scATAC dataset to build the ATAC-only diffusion operator $M$**, while querying AG2 only on a compact set of high-signal ENCODE4 `dELS` windows (6–12 Mb).

#### Table 4 — Fixed Soft-Weight Propagation Comparison at `K = 30` (`fullLSI_gauss_t2`, Symmetric GA, 0 Extra Calls)
| `weight_method` | Smoothed $r$ ↑ | `AG2_MNN` Chord Dist ↓ | Within-CT Chord Dist ↓ | `AG2_direct` FOSCTTM ↓ | `AG2_MNN` FOSCTTM ↓ | `Hybrid` FOSCTTM ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hard` | 0.8006 | 0.2639 | 0.8077 | 0.0741 | 0.0747 | 0.0562 |
| **`knn_diffusion` (default)** | **0.8055** | **0.2007** | **0.6758** | **0.0675** | **0.0621** | **0.0523** |
| `gmm` *(fixed-mean QDA)* | 0.8019 | 0.2098 | 0.7236 | 0.0704 | 0.0666 | 0.0535 |
| `topk_rbf` *(intra-cluster $\sigma_k$)* | 0.8019 | 0.2173 | 0.7215 | 0.0753 | 0.0674 | 0.0537 |

With mid-rank tie correction and fixed `gmm`/`topk_rbf`, **all three soft-clustering schemes decisively beat `hard` clustering** (especially on within-cell-type chord distance: `0.676–0.724` vs `0.808`), with `knn_diffusion` leading across every metric.

#### Table 5 — Conditioning Sampling Ablation at `K = 15` (`core` vs `random`)
`core` and `random` performed virtually identically (`raw_mc_r = 0.7324` vs `0.7322`; `den_fos_mnn = 0.0659` vs `0.0658`; `den_fos_hyb = 0.0534` vs `0.0533`).

### 4.3 Unbiased Open-vs-Closed ENCODE4 cCRE Recovery Across Entire `chr22` (`42,946` cCREs, Zero ATAC Pre-Filtering)

To complement active-enhancer correlation/integration benchmarks and directly measure **open-vs-closed chromatin specificity** (false-positive rate on inactive non-PBMC regulatory elements), we implemented `select_unbiased_ccres`, `annotate_ccre_peak_overlaps`, and `evaluate_open_ccre_recovery` (`src/rna2atac/ccres.py`, `src/rna2atac/evaluate.py`, `RNA2ATAC.evaluate_open_ccre_recovery`) and ran live AlphaGenome 2 across **all `42,946` ENCODE Registry V4 cCREs on `chr22`** (`40` 1-Mb windows × `10` Leiden metacells = `400` calls, `251.9s` at `max_workers=4`, cached in `cache/pbmc3k_chr22_all_ccres_v3`).

#### Table 6 — Tissue-Level Open-vs-Closed Peak Overlap on Unbiased `chr22` (`10x_scatac`, `score_agg="max_group"`, `min_overlap_bp=50`)
| cCRE Class | Total cCREs | Called Open (`%`) | AUPRC ↑ | AUROC ↑ | Prec@N (= Rec@N) ↑ | Fold Enr.@N ↑ | Odds Ratio@N ↑ | $\log_{10} p$ ↓ | Closed FPR @ Open Median ↓ | Spearman vs. ATAC Frac ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`all`** | **42,946** | **4,933 (11.5%)** | **0.7023** | **0.9308** | **64.2%** | **5.59×** | **36.8** | **−2,151.9** | **2.28%** | **0.4805** |
| **`dELS`** *(distal enhancers)* | **27,677** | **2,950 (10.7%)** | **0.6723** | **0.9287** | **62.8%** | **5.90×** | **36.5** | **−1,286.4** | **2.44%** | **0.4616** |
| `pELS` *(proximal enhancers)* | 6,821 | 1,239 (18.2%) | 0.6567 | 0.8786 | 61.1% | 3.36× | 16.6 | −332.9 | 5.25% | 0.5208 |
| `PLS` *(promoters)* | 1,113 | 599 (53.8%) | 0.9523 | 0.9460 | 88.3% | 1.64× | 47.9 | −151.9 | 1.56% | 0.8518 |
| `CA-CTCF` | 1,290 | 51 (4.0%) | 0.5051 | 0.9332 | 51.0% | 12.90× | 50.5 | −25.6 | 1.94% | 0.2927 |
| `CA-H3K4me3` | 1,082 | 29 (2.7%) | 0.3886 | 0.9199 | 44.8% | 16.73× | 52.7 | −14.1 | 3.23% | 0.2354 |
| `CA-TF` | 376 | 5 (1.3%) | 0.2765 | 0.9402 | 20.0% | 15.04× | 22.9 | −1.2 | 1.89% | 0.1748 |
| `CA` | 2,534 | 19 (0.7%) | 0.1885 | 0.8320 | 26.3% | 35.10× | 63.8 | −6.8 | 3.98% | 0.0995 |
| `TF` | 2,053 | 41 (2.0%) | 0.1075 | 0.7955 | 12.2% | 6.11× | 7.6 | −3.0 | 12.33% | 0.1435 |

*(Notes: `score_agg="mean"` on `dELS` yields slightly higher AUPRC `0.6909` / lower closed FPR `1.76%` while `max_group` achieves higher AUROC `0.9287` vs. `0.9163` and Spearman `0.4616` vs. `0.4505`. Across all 5 cached AG2 protocols, `10x_scatac` ranks highest on `all` AUPRC `0.7023` and `dELS` AUPRC `0.6723`, ahead of `share_seq` `0.6697`, `10x_scatac_bowtie2` `0.6691`, `easy_sci_atac` `0.6684`, and `sci_atac` `0.6639`.)*

#### Table 7 — Cell-Type-Specific `dELS` Peak Recovery on Unbiased `chr22` (`27,677` `dELS`, Matched vs. Mismatched Cell-Type Control)
Scoring each cell type's specific called `dELS` (`open_frac >= 0.05` and `FC >= 2.0` vs. other cell types) using cross-cell-type differential AG2 predictions ($\Delta \hat{A}_c = \bar{A}_c - \text{mean}_{c' \neq c}\bar{A}_{c'}$, stripping constitutive sequence-only openness):

| PBMC Cell Type | CT-Specific `dELS` | Matched AUPRC ↑ | Mismatched AUPRC (Ctrl) | Matched AUROC ↑ | Mismatched AUROC (Ctrl) | Prec@N ↑ | Fold Enr.@N ↑ | Odds Ratio@N ↑ | Best Match? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B_cell` | 325 | **0.5330** | 0.0160 | **0.9775** | 0.2749 | 52.9% | **45.1×** | **199.8** | **Yes** |
| `CD14_Mono` | 405 | **0.5036** | 0.0886 | **0.9815** | 0.3431 | 46.9% | **32.1×** | **111.2** | **Yes** |
| `CD16_Mono` | 323 | **0.4194** | 0.0835 | **0.9767** | 0.3504 | 40.3% | **34.5×** | **94.8** | **Yes** |
| `CD4_T` | 205 | **0.5393** | 0.0290 | **0.9911** | 0.2826 | 50.2% | **67.8×** | **271.0** | **Yes** |
| `CD8_T` | 165 | **0.5122** | 0.0714 | **0.9871** | 0.2905 | 50.3% | **84.4×** | **338.6** | **Yes** |
| `DC` | 541 | **0.4087** | 0.0782 | **0.9394** | 0.3588 | 41.8% | **21.4×** | **61.1** | **Yes** |
| `NK_cell` | 192 | **0.4968** | 0.0536 | **0.9622** | 0.2788 | 48.4% | **69.8×** | **259.9** | **Yes** |

*Key findings:*
* **7/7 PBMC lineages** achieve `is_best_matched_ct = True` with matched `AUROC = 0.939–0.991` (vs. `0.275–0.359` mismatched controls) and `21×–84×` top-$N$ fold enrichment over random `dELS`, demonstrating genuine RNA-conditioned lineage specificity rather than constitutive sequence-only bias.
* **Pure RNA-driven feature selection (zero ATAC peak calling):** Selecting the top `1,000` most variable `chr22` `dELS` purely from AG2 metacell predictions recovers **`799/1,000` (`79.9%`)** real called PBMC peaks (`7.5×` enrichment) and achieves **`95.7%` label transfer accuracy** (`AG2_MNN` chord distance `0.1868`, `FOSCTTM = 0.0800`; **`Hybrid` `FOSCTTM = 0.0555`, `LT = 95.2%`** vs. full-genome `GeneActivity_MNN` `0.0575`, `LT = 94.6%`).

### 4.4 Disjoint 50/50 Split RNA–ATAC Vertical/Diagonal Integration Benchmark (4 Strategy Families + GLUE)

To test genuine **unpaired vertical/diagonal integration** with **zero cell overlap and zero data leakage**, we implemented `src/rna2atac/disjoint_benchmark.py` (`split_multiome_disjoint`, `evaluate_disjoint_integration`, `run_disjoint_vertical_benchmark`) and installed optional integration backends (`harmonypy==2.1.0`, `snapatac2==2.10.0`, `pot==0.9.7.post1`, `torch==2.15.0`, `scglue==0.5.2`; declared under `[project.optional-dependencies] integration`).

**Strict leak-free protocol on PBMC 3k (`2,605` QC cells):**
* **Stratified 50/50 split (`seed=42`):** Half A = **`1,302` RNA-only cells** (measured ATAC withheld strictly for post-hoc evaluation); Half B = **`1,303` ATAC-only cells** (measured RNA withheld strictly for post-hoc evaluation).
* **ATAC-only feature selection:** `883` ENCODE4 `dELS` across `6` 1-Mb windows selected strictly on Half B (`select_da_ccre_windows`).
* **RNA-only AG2 prediction:** `K = 20` metacells built strictly on Half A → `120` live AG2 API calls (`cache/pbmc3k_disjoint_halfA_dels_v3`).
* **Evaluation metrics (no shared cell IDs used during integration):** scIB-style **Bio Conservation** (bidirectional kNN label-transfer accuracy & Macro-F1, `ASW_cell_type`, `cLISI`, Leiden `ARI`/`NMI`, and **label-free withheld-modality imputation cosine**: predicting Half A's withheld ATAC-LSI from Half B neighbors and Half B's withheld RNA-PCA from Half A neighbors) + **Modality Mixing** (`iLISI`, `ASW_modality`), combined into `scib_overall = 0.6 * bio_score + 0.4 * mixing_score`.

#### Table 8 — Disjoint 50/50 PBMC 3k Integration Across All 4 Strategy Families (Symmetric ATAC-Only $M^2$ Denoising + GLUE)
| Method | Strategy | RNA→ATAC Acc / F1 ↑ | ATAC→RNA Acc / F1 ↑ | ASW_CT ↑ | Leiden ARI / NMI ↑ | iLISI ↑ | ASW_Mod ↑ | Withheld ATAC / RNA Cos ↑ | Bio ↑ | Mix ↑ | **scIB Overall ↑** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S3_Hybrid_CCA_SVD_Harmony`** | 3_Hybrid | 95.2% / 0.929 | 94.8% / 0.915 | 0.735 | 0.517 / 0.745 | 0.200 | **0.846** | 0.880 / 0.895 | 0.870 | 0.523 | **0.7315 (#1)** |
| `S4_GLUE` | 4_Other | 80.7% / 0.626 | 89.9% / 0.737 | 0.619 | 0.468 / 0.653 | **0.521** | 0.828 | 0.845 / 0.808 | 0.761 | **0.675** | 0.7262 (#2) |
| **`S3_Hybrid_CCA_Spectral_Harmony`** | 3_Hybrid | 95.2% / 0.930 | 96.1% / 0.942 | 0.738 | **0.538 / 0.759** | 0.151 | 0.802 | **0.882 / 0.895** | **0.878 (#1)** | 0.476 | 0.7172 (#3) |
| `S3_Hybrid_PostHarmony_Concat` | 3_Hybrid | 95.1% / 0.928 | 96.1% / 0.940 | 0.739 | 0.507 / 0.746 | 0.145 | 0.804 | 0.882 / 0.895 | 0.875 | 0.474 | 0.7147 |
| `S1_GA_CCA_Harmony` | 1_GeneSpace | 94.8% / 0.922 | 92.0% / 0.863 | 0.700 | 0.512 / 0.720 | 0.105 | 0.732 | 0.866 / 0.893 | 0.849 | 0.418 | 0.6769 |
| `S1_GA_CCA` | 1_GeneSpace | 94.7% / 0.920 | 91.6% / 0.858 | 0.696 | 0.504 / 0.711 | 0.102 | 0.736 | 0.866 / 0.891 | 0.846 | 0.419 | 0.6749 |
| `S4_GA_CCA_MNN` | 4_Other | 94.3% / 0.916 | 92.1% / 0.861 | 0.701 | 0.523 / 0.732 | 0.075 | 0.664 | 0.866 / 0.891 | 0.851 | 0.369 | 0.6581 |
| **`S2_AG2_Spectral_Harmony`** | 2_ATACSpace | **95.2% / 0.936** | **97.6% / 0.969** | **0.814** | 0.210 / 0.605 | 0.004 | 0.683 | 0.877 / 0.880 | 0.867 | 0.343 | 0.6576 |
| `S4_Hybrid_Sinkhorn_OT` | 4_Other | 94.7% / 0.921 | 93.9% / 0.903 | 0.783 | 0.334 / 0.668 | 0.087 | 0.561 | 0.880 / 0.890 | 0.861 | 0.324 | 0.6462 |
| `S1_GA_PCA_Harmony` | 1_GeneSpace | 91.5% / 0.853 | 94.1% / 0.905 | 0.751 | 0.429 / 0.682 | 0.016 | 0.661 | 0.864 / 0.878 | 0.848 | 0.339 | 0.6442 |
| `S2_AG2_SVD_MNN` | 2_ATACSpace | 94.9% / 0.930 | 97.1% / 0.959 | 0.793 | 0.231 / 0.608 | 0.034 | 0.591 | 0.877 / 0.883 | 0.861 | 0.313 | 0.6417 |
| `S2_AG2_SVD_Harmony` | 2_ATACSpace | 94.6% / 0.929 | 96.2% / 0.949 | 0.799 | 0.219 / 0.604 | 0.000 | 0.553 | 0.880 / 0.882 | 0.859 | 0.276 | 0.6260 |
| `S2_AG2_Spectral_SnapATAC2` | 2_ATACSpace | 94.5% / 0.926 | **97.6% / 0.967** | 0.775 | 0.188 / 0.584 | 0.000 | 0.526 | 0.860 / 0.869 | 0.853 | 0.263 | 0.6171 |
| `S4_AG2_Sinkhorn_OT` | 4_Other | 94.4% / 0.925 | 95.9% / 0.942 | 0.797 | 0.188 / 0.594 | 0.000 | 0.517 | 0.879 / 0.873 | 0.855 | 0.258 | 0.6164 |
| `S2_AG2_SVD_Direct` | 2_ATACSpace | 94.9% / 0.930 | 96.0% / 0.946 | 0.788 | 0.240 / 0.612 | 0.000 | 0.498 | 0.874 / 0.878 | 0.858 | 0.249 | 0.6146 |

**Key scientific & geometric insights from the disjoint 50/50 benchmark:**
1. **Strategy 3 (`Hybrid Concat + Harmony`) wins overall:** `S3_Hybrid_CCA_SVD_Harmony` ranks #1 on `scib_overall` (`0.7315`) and #1 on `ASW_modality` (`0.846`), while `S3_Hybrid_CCA_Spectral_Harmony` ranks #1 on `bio_score` (`0.8777`), #1 on unsupervised clustering (`ARI=0.538`, `NMI=0.759`), and #1 on label-free withheld-modality imputation in *both* directions (`withheld_atac_lsi_cos=0.8817`, `withheld_rna_pca_cos=0.8953`).
2. **Strategy 2 (`S2_AG2_Spectral_Harmony` using native `snapatac2.tl.spectral` + Harmony)** achieves the **highest bidirectional label transfer (`95.2%` RNA→ATAC / Macro-F1 `0.936`; `97.6%` ATAC→RNA / Macro-F1 `0.969`) and highest `ASW_cell_type` (`0.814`)** of all 15 methods — using only `883` `dELS` across `6` 1-Mb windows. Crucially, feeding **rectified positive z-scores** `clip(z, 0, 6)` into `snapatac2.tl.spectral` keeps both modalities sparse, non-negative, and zero-anchored at peak baseline, avoiding both modality disconnection (raw `log1p`) and DC-offset swamping (`clip(z,-3,3)+3`).
3. **Why standalone AG2 has low local kNN `iLISI` (`0.00–0.03`) despite high `ASW_modality` (`0.68`) and top label transfer:** Metacell-propagated `W @ Â_mc` collapses intra-metacell variance onto a tight 20-vertex simplex, so Euclidean kNN (`k=90`) finds same-metacell RNA cells at near-zero distance before reaching ATAC cells. Concatenating `GA_CCA` (which preserves single-cell RNA spread) + `AG2` + Harmony solves this dispersion mismatch (`iLISI: 0.000 → 0.200`, `ASW_modality: 0.553 → 0.846`, `Leiden ARI: 0.219 → 0.538`).
4. **Comparison with `S4_GLUE` (`scglue==0.5.2`):** GLUE's adversarial discriminator delivers the highest local mixing (`iLISI = 0.521`, `ASW_modality = 0.828`, #2 `scib_overall = 0.7262`), but loses substantial biological fidelity on this `1,302 / 1,303`-cell split (`bio_score = 0.761`, `RNA→ATAC` Macro-F1 `0.626`, `withheld_rna_pca_cos = 0.808`) compared to `S3_Hybrid` (`bio_score = 0.878`, Macro-F1 `0.930`, `withheld_rna_pca_cos = 0.895`).
5. **Raw un-denoised ATAC trade-off (`disjoint_50_50_raw.csv`):** Without ATAC $M^2$ denoising, `S4_GA_CCA_MNN` (`scib=0.844`, `iLISI=0.887`) and `S1_GA_CCA_Harmony` (`scib=0.830`, `iLISI=0.834`) achieve much higher `iLISI` because both modalities retain matched single-cell noise dispersion, at the cost of significantly lower biological accuracy (`RNA→ATAC` Acc `86.6%–87.0%`, Macro-F1 `0.797–0.798`; `S3_Hybrid_CCA_Spectral_Harmony` still leads raw ATAC biological fidelity among hybrids with `Macro-F1 = 0.810 / 0.908` and `withheld_rna_pca_cos = 0.860`).

### 4.5 Generic & Multi-Sample Multiome Benchmark API and CLI (`benchmark_suite.py`)

To enable running the exact same benchmark cleanly on **any generic single- or multi-sample human multiome dataset**, we implemented `src/rna2atac/benchmark_suite.py` (`BenchmarkConfig`, `load_multiome_input`, `predict_per_sample`, `run_multiome_benchmark`, `MultiomeBenchmarkResult`), CLI subcommand `rna2atac benchmark`, and standalone script `scripts/run_multiome_benchmark.py`:
* **First-class input support:** Accepts either **(1) a single `MuData`/`muon` object** (in-memory or `.h5mu`, auto-detecting RNA/ATAC modality keys and propagating shared `mdata.obs` metadata) or **(2) two `AnnData` objects / `.h5ad` files linked via `.obs_names`**, with automatic peak coordinate parsing (`atac.var_names`), custom count layers, and optional GTF/BED gene interval loading.
* **Strict per-sample metacells & AG2 requests (`predict_per_sample`):** Builds Leiden metacells and sends AG2/Sequoia inference requests independently within every sample (with adaptive `cells_per_metacell` or fixed `target_k_per_sample` and `--dry-run` budget preview), guaranteeing zero cross-sample mixing inside conditioning sets and 100% cache reuse across Setup 1 and Setup 2 under `window_selection_mode="shared_atac"`.
* **Two multi-sample evaluation setups:**
  * **Setup 1 (`per_sample`):** Splits and benchmarks every sample independently, saving per-sample tables (`setup1_per_sample.csv`) and cross-sample mean ± std summaries (`setup1_summary.csv`).
  * **Setup 2 (`all_independent`):** Treats all `S` RNA halves and `S` ATAC halves as `2S` independent batches — using per-sample block-diagonal ATAC wKNN denoising (`denoise_atac_wknn(..., batch_key=sample_key)`), `2S`-batch Harmony (`sample__modality`), batch-aware HVG selection and `scglue` (`use_batch=sample_key`), batch-harmonized withheld ground-truth reference spaces, and both modality-level (`ilisi_norm`, `asw_modality`, `scib_overall`) and `2S`-batch (`ilisi_batch_norm`, `asw_batch`, `scib_overall_batch`) metrics.
* **Automatic self-contained HTML web report (`src/rna2atac/report_html.py`):** `generate_benchmark_html_report` / `report.generate_html_report(...)` (enabled by default in `BenchmarkConfig.generate_html_report=True`, controllable via `--html-report` / `--no-html-report` / `--no-umap`) renders a zero-dependency offline `.html` report containing KPI cards, per-sample metacell/API budget tables, Setup 1 & Setup 2 comparison tables, Pareto & Setup 1-vs-2 figures, 2-/3-row joint UMAP grids (colored by Modality, Sample/Donor, and Cell Type), and optional open-vs-closed ENCODE cCRE ROC/PR curves — supporting both labeled and label-free runs.
* **Graceful missing cell-type label handling & optional single-sample auto-clustering:** When `cell_type_key` is `None`, missing from `.obs`, or has `< 2` classes, the benchmark never throws — it emits a clear `UserWarning` explaining that label-based metrics are skipped and evaluates on label-free metrics (`withheld_atac_lsi_cos`, `withheld_rna_pca_cos`, `ilisi_norm`, `ilisi_batch_norm`, `cross_modal_knn_frac`). For single-sample datasets without labels, setting `auto_cluster_single_sample=True` (CLI: `--auto-cluster-cell-types --auto-cluster-resolution 0.6`) optionally performs joint `[RNA PCA | ATAC LSI]` Leiden clustering on the paired multiome before the 50/50 split to compute proxy cluster metrics (clearly flagged in both metadata and the HTML report).
* **Hardening & verification (`tests/test_multi_sample_benchmark.py`):** Added an exact dense cosine-Laplacian fallback in `_compute_snapatac2_spectral` for small/low-rank per-sample splits where ARPACK does not converge, and verified all multi-sample/MuData/HTML/missing-label/auto-clustering/CLI tests.

### 4.6 Tri-Agent Code Review Hardening Pass

Following independent read-only code reviews across the entire codebase by Claude Code, OpenAI Codex, and Kimi Code, we implemented a comprehensive engineering and statistical hardening pass:
* **Caching, Security & Concurrency (`ag2_client.py`, `sequoia_client.py`, `api.py`):**
  * Upgraded Sequoia cache keys (`v4`) to hash model weights (`state_dict`/NumPy buffers), TF normalization stats, peak-feature/FASTA digests, motif matrices, and `seq_len`, plus SHA-256 checkpoint file bytes; enforced `allow_pickle=False` across all `.npz` loaders and saves (`setup2_embeddings.npz` stored as Unicode `dtype=str`).
  * Added `extra_cache_params()` to `BaseATACPredictor` (preserving existing default `AlphaGenome2Predictor` `v3` PBMC disk caches) while scoping `model_version` on AG2 and `seed`/`noise_std`/`resolution`/weights on `MockAlphaGenome2Predictor`, with predictor-scoped track metadata CSVs.
  * Added corrupt/mismatched `.npz` cache detection + automatic recomputation with warning, cooperative `stop_event` + `executor.shutdown(wait=False, cancel_futures=True)` on fatal worker errors, per-chunk GPU tensor transfer in Sequoia `_score_matrix_torch` (preventing full-matrix VRAM OOM), and non-mutating `RNA2ATAC.budget_summary()`.
* **Benchmark Orchestration & Statistical Robustness (`benchmark_suite.py`, `disjoint_benchmark.py`, `denoise.py`, `evaluate.py`):**
  * Added upfront optional dependency validation (`harmonypy`, `snapatac2`, `ot`, `scglue`) before paying remote AG2 API calls, and planned `run_open_ccre_recovery` before `dry_run` returns so `scope="open_ccre"` rows are included in `budget_table` and total planned calls.
  * Masked partial `NaN`/missing cell-type labels cleanly (never treating `"nan"` as a class), preserved stratification for multi-cell classes when singleton classes exist, normalized un-denoised ATAC cCRE counts using full Half-B library totals (matching denoised CPM normalization), added random-kNN baseline calibrated withheld-modality cosine gain metrics (`withheld_*_cos_random`, `withheld_*_cos_gain`), added Benjamini–Hochberg `fdr_at_n` in `evaluate_open_ccre_recovery`, and returned `NaN` (not `0.0`) for single-sample Setup 1 standard deviations.
  * Added ATAC raw-count validation, Ensembl→UCSC chromosome normalization (`1..22,X,Y` → `chr*`), `auto_cluster_modality` (`joint`/`rna`/`atac`), duplicate gene count summation in `prep.py`, source-column alignment on duplicate 10x peaks and `"Unknown"` fallback on missing PBMC markers in `datasets.py`, scalar coordinate parsing + explicit `chrM` rejection in `intervals.py`, and finiteness/membership checks in `propagate.py`.
* **HTML Report, CLI & Packaging (`report_html.py`, `cli.py`, `pyproject.toml`):**
  * Replaced global `matplotlib.use("Agg")` + `plt.rcParams.update(...)` mutation with OO `Figure` + `FigureCanvasAgg` inside `matplotlib.rc_context(...)`; guarded all-`NaN` KPI ranking, `pd.NA` numeric conversion, and permuted per-method UMAP cell alignment; made HTML writes atomic and persisted `metadata.json` before HTML rendering so a plotting failure never loses finished results.
  * Added CLI argument bounds validation, `~` expansion, eliminated double HTML rendering when `--html-report` is specified, and declared `grpcio>=1.60.0` explicitly in `pyproject.toml`.
* **Verification:** Expanded regression test coverage to `40/40` passing tests (`0` ruff issues, `0` mypy strict errors across `20` source files), with `pytest.importorskip` guards for optional integration dependencies.
* **Round-2 follow-up hardening:** Resolved all remaining High/Medium findings from a second independent review round (Claude Code + OpenAI Codex + Kimi Code; `0` Critical findings): graceful handling of dropped 0-UMI cells in `predict_per_sample`, upfront pre-API minimum-sample-size and missing-`sample_key` validation, `RNA2ATAC` honoring `predictor.protocol`, auto-computed `SequoiaModelBundle` fingerprints + normalization-stat cache hashing + actionable `allow_pickle=False` migration errors, channel-count cache validation + path-safe cache filenames in `ag2_client.py`, shared `valid_label_mask` across `evaluate.py`/`integrate.py`/`disjoint_benchmark.py`, subclass-only BH-FDR, singleton-batch handling + pre-filter depth check in `denoise.py`, `int64`-safe duplicate gene summation in `prep.py`, weight non-negativity/row-sum validation in `propagate.py`, unknown-contig guard in `intervals.py`, HDF5 integrity check in `download_10x_pbmc_h5`, per-chart error isolation + `peak_type` fallback in `report_html.py`, and explicit scoping of transductive ATAC-only feature selection (with optional inductive `target_peaks_df`) and exploratory auto-clustered proxy labels.

---

## 5. Methodological Caveats & Next Steps

1. **Caveats to keep in mind for these PBMC 3k results:**
   * *PBMC training overlap:* Human PBMCs are well-represented in public genomics corpora likely seen during AlphaGenome 2 training (zero-shot w.r.t. paired multiome training and custom cCRE coordinates, not out-of-distribution tissue).
   * *RNA-derived coarse labels:* `annotate_pbmc_cell_types` derives 7 coarse labels from RNA marker panels; independent multimodal/Azimuth annotations + fine-grained subtypes (Naive vs Memory T/B, pDC vs cDC) are needed for stronger label-transfer claims.
   * *Matched modality proportions:* The 50/50 disjoint split eliminated cell-overlap and post-selection leakage, but stratified splitting still preserves matched cell-type proportions across RNA and ATAC (unlike imbalanced unpaired cohorts).
   * *Metacell-simplex dispersion & smoothed targets:* Metacell-propagated `W @ Â_mc` has tighter intra-cluster variance than single-cell RNA (depressing local Euclidean `iLISI` on standalone AG2 unless combined with `GA_CCA + Harmony`), and `smooth_r` under $M^2$ reflects neighborhood-level agreement (~100–300 effective ATAC neighbors).
2. **Recommended next experiments:**
   * **Cross-cohort & imbalanced-proportion stress test:** Select `dELS` windows on `pbmc_3k` and evaluate unseen `pbmc_10k`, plus downsample one lineage 5× in ATAC to test Harmony/GLUE/Hybrid robustness under severe composition shift.
   * **Harder biology:** Benchmark on continuous differentiation (e.g., BMMC hematopoiesis / brain organoids where chromatin priming precedes transcription).
   * **AG2-guided GLUE prior graph:** Replace static genomic-distance RNA–ATAC edges in GLUE with AG2-predicted cell-state-aware `dELS`–gene links, and benchmark direct single-cell Sequoia checkpoints (which avoid metacell-simplex compression) once trained on PBMCs.

---

## 6. Alternative Backend: Sequoia Part 1 Chromatin Accessibility Model (`quadbio/sequoia`)

### 6.1 API Inspection & Architectural Alignment
Following inspection of `quadbio/sequoia` (`sequoia.api.model.JointModel`, `sequoia.api.inference.InferenceMixin`, `sequoia.models.accessibility.AccessibilityModel`, `sequoia.api.sequence`, and `sequoia.utils.regulators`), we incorporated Sequoia's Part 1 chromatin accessibility model as a first-class drop-in alternative to AlphaGenome 2:

| Dimension | AlphaGenome 2 (`AlphaGenome2Predictor`) | Sequoia Part 1 (`SequoiaATACPredictor`) |
| :--- | :--- | :--- |
| **Granularity** | 1-Mb genomic intervals (`pack_peaks_into_intervals`) + remote gRPC API | Peak-level local PyTorch inference (no 1-Mb window packing required) |
| **Sequence input** | Internal GRCh38 reference sequence on AG2 server | Precomputed peak embeddings (`SequenceEmbeddings` `.npz`/array) **or** on-the-fly `ACGT` one-hot DNA windows from `genome_fasta` (`CrestedEncoder` 2,114 bp / `AlphaGenomeEncoder` 5,000 bp) |
| **RNA conditioning input** | Raw integer UMI counts on unique human Ensembl IDs (`ENSG...`), $\le 256$ cells/metacell | Library-normalized `log1p` TF expression on ordered TF gene symbols (`build_tf_expr` scaling + training `tf_mean`/`tf_std` z-scoring or `HillInput`), optional `motifs` when `accessibility.needs_motifs=True` |
| **Cell aggregation** | Metacells ($K$) + soft-membership propagation $W$ | Supports **both** metacell workflow (`mean_log1p` matching Sequoia `tf_knn` scale, or `pseudobulk`) **and** native `direct_single_cell=True` (with optional RNA kNN TF smoothing `smooth_tf_knn=True`) |
| **Output & caching** | 5 protocol channels (`sc_atac_track_metadata.csv`) | 1 `"sequoia"` accessibility channel (`sequoia_track_metadata.csv`, isolated content-addressed v3 `.npz` cache) |

### 6.2 Implementation Summary
1. **Generalized Predictor Hierarchy (`ag2_client.py`, `prep.py`, `metacells.py`):**
   * Split `BaseATACPredictor` (capability flags: `backend_name`, `default_protocol`, `requires_windows`, `requires_ensembl_ids`, `max_conditioning_cells`, `supports_direct_single_cell`) from `BaseWindowATACPredictor` (AG2 window-track loop), preserving 100% backwards compatibility.
   * Extended `prepare_rna_anndata(..., require_ensembl_ids=...)` and `build_metacells(..., max_cells_per_metacell=None, enforce_ag2_limit=...)` so Sequoia accepts both Ensembl-indexed (with `var["gene_symbol"]`) and gene-symbol-only `AnnData` inputs without AG2's 256-cell cap.
2. **Sequoia Backend (`sequoia_client.py`):**
   * `SequoiaModelBundle.from_joint_model(...)` and `SequoiaModelBundle.from_checkpoint(...)`: loads a saved `JointModel.save()` checkpoint via `JointModel.load` when original training files are present, or reconstructs standalone `AccessibilityModel` directly from `ckpt["options"]` + `ckpt["accessibility"]` + `ckpt["tf_mean"]` + `ckpt["tf_std"]` when a portable checkpoint is shared without the original training dataset.
   * Lazy imports for `torch` and `sequoia` (declared under optional `[project.optional-dependencies] sequoia` in `pyproject.toml`), so AG2-only environments remain lightweight.
   * Full mock validation suite (`MockSequoiaAccessibilityModel`, `MockSequoiaATACPredictor`, `write_mock_genome_fasta`, and `tests/test_sequoia_backend.py`) exercising precomputed `.npz` embeddings, `pyfaidx` FASTA one-hot window fetching, `tf_binding` motifs, `JointModel` duck-typing, AG2/Sequoia shared-directory cache isolation, metacell propagation, direct single-cell prediction (`smooth_tf_knn=True`), gene-symbol-only inputs, functional pipeline, and CLI (`rna2atac mock-demo --backend sequoia`).
   * *Pending real biological benchmark:* Once a pretrained Sequoia accessibility checkpoint (`model.pt`) for human PBMCs (or another shared multiome cohort) is available, drop `SequoiaATACPredictor(checkpoint_path=..., genome_fasta=...)` directly into `RNA2ATAC` to compare Sequoia vs. AlphaGenome 2 head-to-head on the exact same ENCODE4 cCRE integration benchmark.

### 6.3 Mock Validation & Quality Verification (Commit `ac6243a`)
* **Test suite (`tests/test_sequoia_backend.py` — 7 new tests, `25/25` total passing):**
  1. `RNA2ATAC` metacell workflow + soft-weight propagation + unpaired cross-modal integration benchmark (`MockSequoiaATACPredictor` without 1-Mb packing: `metacell_peak_pearson_distal > 0.75`, `cell_type_top1_retrieval_acc >= 0.80`, `FOSCTTM < 0.25`, `label_transfer_acc > 75%`).
  2. Native direct single-cell prediction (`direct_single_cell=True`) with and without RNA kNN TF smoothing (`smooth_tf_knn=True`), plus `TypeError` guard when invoked on AG2.
  3. Gene-symbol-only `AnnData` (no `ENSG...` IDs), case-insensitive TF matching, warning + zero-fill on missing TFs, and error on zero TF overlap.
  4. On-the-fly FASTA sequence backbone via real `pyfaidx` (`write_mock_genome_fasta` -> `extract_peak_one_hot_windows` `(P, 256, 4)` `uint8` -> `embed()` -> batched scoring).
  5. Shuffled `.npz` peak embeddings (`ids`, `embeddings`) + standardization, `.npz` motif scores (`needs_motifs=True`), and `SequoiaModelBundle.from_joint_model(...)` duck-typed adapter.
  6. Shared `cache_dir` isolation between AG2 (`sc_atac_track_metadata.csv`) and Sequoia (`sequoia_track_metadata.csv`), 100% cache hit on replay with bit-identical outputs, and proper cache miss when switching `metacell_tf_agg` (`"mean_log1p"` vs `"pseudobulk"`).
  7. Functional pipeline (`run_rna2atac_pipeline`), CLI (`rna2atac mock-demo --backend sequoia`), and helpful `ImportError` / `FileNotFoundError` on missing checkpoint dependencies.
* **Static analysis:** `ruff format` / `ruff check src tests` clean (`0` issues); `mypy src/rna2atac` (`strict = true`) clean across all `17` source files.
