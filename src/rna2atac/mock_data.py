"""Synthetic human paired scRNA-seq + scATAC-seq dataset for offline development."""

from __future__ import annotations

from dataclasses import dataclass

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


@dataclass
class MockMultiomeData:
    """Synthetic human multiome dataset with realistic discrete + continuous states."""

    rna: ad.AnnData
    atac: ad.AnnData
    peaks_df: pd.DataFrame
    tf_to_peak_weights: np.ndarray  # ground-truth regulatory coupling (n_latent, n_peaks)


def generate_mock_multiome(
    *,
    n_cells: int = 600,
    n_genes: int = 300,
    n_peaks: int = 120,
    seed: int = 42,
) -> MockMultiomeData:
    """Generate a mock human scRNA + paired scATAC dataset with valid Ensembl IDs & GRCh38 peaks.

    Simulates 5 PBMC-like immune states (4 discrete lineages + 1 continuous activation gradient
    between T_naive and T_activated) so both hard-cluster and soft-membership interpolation
    can be tested cleanly.
    """
    rng = np.random.default_rng(seed)

    # 5 latent biological programs: B, Mono, NK, T_naive, T_activated.
    n_programs = 5
    cell_types = ["B_cell", "CD14_Mono", "NK_cell", "T_naive", "T_activated"]
    n_per_group = n_cells // 5

    latent_z = np.zeros((n_cells, n_programs), dtype=np.float64)
    true_labels: list[str] = []

    idx = 0
    # Discrete states: B_cell, CD14_Mono, NK_cell
    for p_idx in range(3):
        end = idx + n_per_group
        latent_z[idx:end, p_idx] = rng.uniform(0.8, 1.2, size=n_per_group)
        latent_z[idx:end] += rng.uniform(0.0, 0.08, size=(n_per_group, n_programs))
        true_labels.extend([cell_types[p_idx]] * n_per_group)
        idx = end

    # Continuous trajectory between T_naive (3) and T_activated (4)
    n_t = n_cells - idx
    alpha = rng.uniform(0.0, 1.0, size=n_t)
    latent_z[idx:, 3] = 1.0 - alpha
    latent_z[idx:, 4] = alpha
    latent_z[idx:] += rng.uniform(0.0, 0.06, size=(n_t, n_programs))
    true_labels.extend(["T_naive" if a < 0.5 else "T_activated" for a in alpha])

    # Normalize rows of latent program activity.
    latent_z /= latent_z.sum(axis=1, keepdims=True)

    # --- Gene expression (valid human Ensembl IDs: ENSG00000000001 ...) ---
    gene_ids = [f"ENSG{100000 + g:011d}" for g in range(n_genes)]
    # Program-specific TF/marker modules; rest are housekeeping/noise.
    genes_per_prog = max(1, min(15, n_genes // n_programs))
    gene_loadings = rng.uniform(0.05, 0.25, size=(n_programs, n_genes))
    for p_idx in range(n_programs):
        start_g = p_idx * genes_per_prog
        end_g = min(start_g + genes_per_prog, n_genes)
        if end_g > start_g:
            gene_loadings[p_idx, start_g:end_g] = rng.uniform(2.5, 5.0, size=end_g - start_g)

    lib_sizes = rng.lognormal(mean=0.0, sigma=0.25, size=(n_cells, 1))
    expected_umi = (latent_z @ gene_loadings) * lib_sizes * 4.0 + 0.08
    rna_counts = rng.poisson(expected_umi).astype(np.int32)
    # Guarantee every cell has >= 1 nonzero count.
    zero_cells = np.where(rna_counts.sum(axis=1) == 0)[0]
    if len(zero_cells) > 0:
        rna_counts[zero_cells, 0] = 1

    cell_names = [f"cell_{i:04d}" for i in range(n_cells)]
    rna_obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(true_labels),
            "t_activation_alpha": np.concatenate([np.full(3 * n_per_group, np.nan), alpha]),
        },
        index=cell_names,
    )
    rna_var = pd.DataFrame(
        {"gene_symbol": [f"MOCKG{g:03d}" for g in range(n_genes)]},
        index=pd.Index(gene_ids, name="ensembl_id"),
    )
    rna = ad.AnnData(X=sp.csr_matrix(rna_counts), obs=rna_obs, var=rna_var)

    # --- Peaks on GRCh38 (clustered into 3 genomic loci across chr1, chr2, chr6) ---
    loci = [
        ("chr1", 10_000_000),
        ("chr2", 85_000_000),
        ("chr6", 31_000_000),
    ]
    peak_rows = []
    peak_types = []
    for p in range(n_peaks):
        chrom, base = loci[p % len(loci)]
        # Spread peaks over ~650 kb per locus so 1-Mb windows pack them tightly.
        offset = (p // len(loci)) * 16_000 + int(rng.integers(0, 2_000))
        start = base + offset
        end = start + int(rng.integers(400, 900))
        ptype = "promoter" if p < n_peaks // 3 else "distal"
        peak_types.append(ptype)
        peak_rows.append(
            {
                "peak_id": f"{chrom}:{start}-{end}",
                "chrom": chrom,
                "start": start,
                "end": end,
                "peak_type": ptype,
            }
        )
    peaks_df = pd.DataFrame(peak_rows)

    # Regulatory loadings: promoters have strong constitutive accessibility + mild specificity;
    # distal enhancers have low constitutive baseline + sharp cell-state specificity.
    tf_to_peak = np.zeros((n_programs, n_peaks), dtype=np.float64)
    constitutive = np.zeros(n_peaks, dtype=np.float64)
    for p in range(n_peaks):
        if peak_types[p] == "promoter":
            constitutive[p] = rng.uniform(1.8, 3.0)
            target_prog = p % n_programs
            tf_to_peak[target_prog, p] = rng.uniform(0.4, 1.2)
        else:
            constitutive[p] = rng.uniform(0.05, 0.25)
            target_prog = p % n_programs
            tf_to_peak[target_prog, p] = rng.uniform(2.0, 4.5)

    # Simulate realistic sparse scATAC fragment counts.
    atac_rate = (constitutive[None, :] + latent_z @ tf_to_peak) * 0.35
    atac_counts = rng.poisson(atac_rate).astype(np.int32)

    atac_var = peaks_df.set_index("peak_id", drop=False)
    atac_var["constitutive_baseline"] = constitutive
    atac = ad.AnnData(X=sp.csr_matrix(atac_counts), obs=rna_obs.copy(), var=atac_var)

    return MockMultiomeData(
        rna=rna,
        atac=atac,
        peaks_df=peaks_df,
        tf_to_peak_weights=tf_to_peak,
    )
