#!/usr/bin/env python3
"""Standalone runner for the generic single- or multi-sample multiome benchmark.

Supports both:
  1. A MuData/muon `.h5mu` file (`--h5mu path/to/multiome.h5mu`), and
  2. Two `.h5ad` files linked via `.obs_names` (`--rna-h5ad rna.h5ad --atac-h5ad atac.h5ad`).

Examples:
  # Dry-run budget preview on a multi-sample MuData file (0 AG2 API calls):
  .venv/bin/python scripts/run_multiome_benchmark.py \\
      --h5mu data/my_multiome.h5mu \\
      --sample-key sample \\
      --cell-type-key cell_type \\
      --setups both \\
      --dry-run

  # Full Setup 1 (per-sample) + Setup 2 (all-independent 2S batches) benchmark:
  .venv/bin/python scripts/run_multiome_benchmark.py \\
      --rna-h5ad data/my_rna.h5ad \\
      --atac-h5ad data/my_atac.h5ad \\
      --sample-key donor \\
      --cell-type-key cell_type \\
      --setups both \\
      --include-glue \\
      --cache-dir cache/my_dataset_v3 \\
      --output-dir results/my_dataset \\
      --max-workers 4
"""

from __future__ import annotations

import sys

from rna2atac.cli import build_parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args(["benchmark", *sys.argv[1:]])
    args.func(args)


if __name__ == "__main__":
    main()
