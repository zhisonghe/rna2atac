"""Synthetic human paired scRNA-seq + scATAC-seq dataset for offline development."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from rna2atac._matrix import Float64Array


@dataclass
class MockMultiomeData:
    """Synthetic human paired multiome dataset with discrete and continuous immune states.

    Attributes:
        rna: Raw integer UMI count `AnnData` indexed by synthetic valid Ensembl IDs (`ENSG...`).
        atac: Paired sparse ATAC fragment count `AnnData` with GRCh38 peak coordinates.
        peaks_df: Peak metadata table (`peak_id`, `chrom`, `start`, `end`, `peak_type`).
        tf_to_peak_weights: Ground-truth regulatory loadings (`shape=(n_programs, n_peaks)`).
    """

    rna: ad.AnnData
    atac: ad.AnnData
    peaks_df: pd.DataFrame
    tf_to_peak_weights: Float64Array


def generate_mock_multiome(
    *,
    n_cells: int = 600,
    n_genes: int = 300,
    n_peaks: int = 120,
    seed: int = 42,
) -> MockMultiomeData:
    """Generate a synthetic human scRNA + paired scATAC dataset with valid Ensembl IDs.

    Simulates 5 PBMC-like immune programs: 3 discrete lineages (`B_cell`, `CD14_Mono`,
    `NK_cell`) plus 1 continuous activation gradient between `T_naive` and `T_activated`,
    so both hard-cluster and soft-membership interpolation can be benchmarked offline.

    Args:
        n_cells: Total number of simulated single cells.
        n_genes: Total number of simulated genes (assigned valid `ENSG...` IDs).
        n_peaks: Total number of simulated GRCh38 peaks across 3 clustered genomic loci.
        seed: Random generator seed for reproducibility.

    Returns:
        `MockMultiomeData` containing paired `rna`, `atac`, `peaks_df`, and regulatory weights.
    """
    rng = np.random.default_rng(seed)

    n_programs = 5
    program_names = ["B_cell", "CD14_Mono", "NK_cell", "T_naive", "T_activated"]
    cells_per_discrete_group = n_cells // n_programs

    latent_programs = np.zeros((n_cells, n_programs), dtype=np.float64)
    cell_type_labels: list[str] = []

    cursor = 0
    # Discrete immune lineages: B_cell (0), CD14_Mono (1), NK_cell (2).
    for program_idx in range(3):
        group_end = cursor + cells_per_discrete_group
        latent_programs[cursor:group_end, program_idx] = rng.uniform(
            0.8, 1.2, size=cells_per_discrete_group
        )
        latent_programs[cursor:group_end] += rng.uniform(
            0.0, 0.08, size=(cells_per_discrete_group, n_programs)
        )
        cell_type_labels.extend([program_names[program_idx]] * cells_per_discrete_group)
        cursor = group_end

    # Continuous activation gradient between T_naive (3) and T_activated (4).
    n_t_cells = n_cells - cursor
    activation_alpha = rng.uniform(0.0, 1.0, size=n_t_cells)
    latent_programs[cursor:, 3] = 1.0 - activation_alpha
    latent_programs[cursor:, 4] = activation_alpha
    latent_programs[cursor:] += rng.uniform(0.0, 0.06, size=(n_t_cells, n_programs))
    cell_type_labels.extend(
        ["T_naive" if alpha < 0.5 else "T_activated" for alpha in activation_alpha]
    )

    latent_programs /= latent_programs.sum(axis=1, keepdims=True)

    # Simulate scRNA-seq counts with program-specific TF/marker modules and valid Ensembl IDs.
    ensembl_ids = [f"ENSG{100000 + gene_idx:011d}" for gene_idx in range(n_genes)]
    genes_per_program = max(1, min(15, n_genes // n_programs))
    gene_loadings = rng.uniform(0.05, 0.25, size=(n_programs, n_genes))
    for program_idx in range(n_programs):
        module_start = program_idx * genes_per_program
        module_end = min(module_start + genes_per_program, n_genes)
        if module_end > module_start:
            gene_loadings[program_idx, module_start:module_end] = rng.uniform(
                2.5, 5.0, size=module_end - module_start
            )

    library_scales = rng.lognormal(mean=0.0, sigma=0.25, size=(n_cells, 1))
    expected_umi = (latent_programs @ gene_loadings) * library_scales * 4.0 + 0.08
    rna_counts = rng.poisson(expected_umi).astype(np.int32)

    # Ensure every cell has >= 1 non-zero gene (required by AG2 conditioning).
    empty_cells = np.flatnonzero(rna_counts.sum(axis=1) == 0)
    if empty_cells.size > 0:
        rna_counts[empty_cells, 0] = 1

    cell_barcodes = [f"cell_{cell_idx:04d}" for cell_idx in range(n_cells)]
    rna_obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(cell_type_labels),
            "t_activation_alpha": np.concatenate(
                [np.full(3 * cells_per_discrete_group, np.nan), activation_alpha]
            ),
        },
        index=cell_barcodes,
    )
    rna_var = pd.DataFrame(
        {"gene_symbol": [f"MOCKG{gene_idx:03d}" for gene_idx in range(n_genes)]},
        index=pd.Index(ensembl_ids, name="ensembl_id"),
    )
    rna_adata = ad.AnnData(X=sp.csr_matrix(rna_counts), obs=rna_obs, var=rna_var)

    # Place synthetic peaks across 3 clustered GRCh38 loci so 1-Mb windows pack tightly.
    genomic_loci = [("chr1", 10_000_000), ("chr2", 85_000_000), ("chr6", 31_000_000)]
    peak_records: list[dict[str, str | int]] = []
    peak_types: list[str] = []
    for peak_idx in range(n_peaks):
        chrom, locus_base = genomic_loci[peak_idx % len(genomic_loci)]
        offset_bp = (peak_idx // len(genomic_loci)) * 16_000 + int(rng.integers(0, 2_000))
        peak_start = locus_base + offset_bp
        peak_end = peak_start + int(rng.integers(400, 900))
        peak_type = "promoter" if peak_idx < n_peaks // 3 else "distal"
        peak_types.append(peak_type)
        peak_records.append(
            {
                "peak_id": f"{chrom}:{peak_start}-{peak_end}",
                "chrom": chrom,
                "start": peak_start,
                "end": peak_end,
                "peak_type": peak_type,
            }
        )
    peaks_df = pd.DataFrame(peak_records)

    # Promoters carry strong constitutive baseline + mild specificity;
    # distal enhancers carry low constitutive baseline + sharp cell-state specificity.
    tf_to_peak_weights = np.zeros((n_programs, n_peaks), dtype=np.float64)
    constitutive_baseline = np.zeros(n_peaks, dtype=np.float64)
    for peak_idx in range(n_peaks):
        target_program = peak_idx % n_programs
        if peak_types[peak_idx] == "promoter":
            constitutive_baseline[peak_idx] = rng.uniform(1.8, 3.0)
            tf_to_peak_weights[target_program, peak_idx] = rng.uniform(0.4, 1.2)
        else:
            constitutive_baseline[peak_idx] = rng.uniform(0.05, 0.25)
            tf_to_peak_weights[target_program, peak_idx] = rng.uniform(2.0, 4.5)

    atac_expected_rate = (
        constitutive_baseline[None, :] + latent_programs @ tf_to_peak_weights
    ) * 0.35
    atac_counts = rng.poisson(atac_expected_rate).astype(np.int32)

    atac_var = peaks_df.set_index("peak_id", drop=False)
    atac_var["constitutive_baseline"] = constitutive_baseline
    atac_adata = ad.AnnData(X=sp.csr_matrix(atac_counts), obs=rna_obs.copy(), var=atac_var)

    return MockMultiomeData(
        rna=rna_adata,
        atac=atac_adata,
        peaks_df=peaks_df,
        tf_to_peak_weights=tf_to_peak_weights,
    )
