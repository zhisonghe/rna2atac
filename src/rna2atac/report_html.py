"""Self-contained HTML web report generator for generic single- and multi-sample benchmarks.

Renders publication-grade embedded PNG charts (Bio vs. Mixing Pareto frontiers, Setup 1 vs.
Setup 2 comparison bars, per-sample stability strips, multi-row joint UMAP grids colored by
modality / sample / cell type, and optional open-vs-closed ENCODE cCRE ROC/PR curves) and
interactive HTML tables with zero external CSS/JS dependencies.
"""

from __future__ import annotations

import base64
import html
import importlib
import io
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from rna2atac.benchmark_suite import MultiomeBenchmarkResult
    from rna2atac.disjoint_benchmark import DisjointIntegrationResult

_STRATEGY_STYLES: dict[str, tuple[str, str, str]] = {
    "1_GeneSpace": ("#0f766e", "o", "S1: Gene Space (GA + CCA/PCA)"),
    "2_ATACSpace": ("#2563eb", "^", "S2: ATAC Space (AG2 SVD/Spectral)"),
    "3_Hybrid": ("#059669", "s", "S3: Hybrid Concat + Harmony"),
    "4_Other": ("#d97706", "D", "S4: Other (MNN / OT / GLUE)"),
}

_FLAGSHIP_PREFERENCE: tuple[tuple[str, str], ...] = (
    ("S1_GA_CCA_Harmony", "S1: GA CCA+H"),
    ("S2_AG2_Spectral_Harmony", "S2: AG2 Spec+H"),
    ("S2_AG2_SVD_Harmony", "S2: AG2 SVD+H"),
    ("S3_Hybrid_CCA_SVD_Harmony", "S3: Hyb SVD+H"),
    ("S3_Hybrid_CCA_Spectral_Harmony", "S3: Hyb Spec+H"),
    ("S4_GLUE", "S4: GLUE"),
    ("S4_GA_CCA_MNN", "S4: GA MNN"),
    ("S4_Hybrid_Sinkhorn_OT", "S4: Hyb OT"),
)


_REPORT_RC_PARAMS: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def _import_matplotlib_tools() -> tuple[Any, Any, Any, Any] | None:
    """Lazily import OO matplotlib classes without mutating global backend or rcParams."""
    try:
        matplotlib = importlib.import_module("matplotlib")
        fig_mod = importlib.import_module("matplotlib.figure")
        agg_mod = importlib.import_module("matplotlib.backends.backend_agg")
        lines_mod = importlib.import_module("matplotlib.lines")
    except ImportError:
        return None
    return matplotlib, fig_mod.Figure, agg_mod.FigureCanvasAgg, lines_mod.Line2D


def _fig_to_data_uri(fig: Any, *, dpi: int = 200) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.clear()
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _fmt_num(val: Any, digits: int = 3, pct: bool = False) -> str:
    if val is None:
        return "—"
    try:
        if bool(pd.isna(val)):
            return "—"
    except (TypeError, ValueError):
        pass
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return html.escape(str(val))
    if not np.isfinite(fval):
        return "—"
    if pct:
        return f"{100.0 * fval:.1f}%"
    return f"{fval:.{digits}f}"


def _pick_flagships(available_methods: list[str], *, max_n: int = 5) -> list[tuple[str, str]]:
    """Select up to `max_n` diverse flagship methods covering all available strategies."""
    chosen: list[tuple[str, str]] = []
    avail_set = set(available_methods)
    for m_key, short_lbl in _FLAGSHIP_PREFERENCE:
        if m_key in avail_set:
            chosen.append((m_key, short_lbl))
        if len(chosen) >= max_n:
            break
    if not chosen:
        for m_key in available_methods[:max_n]:
            chosen.append((m_key, m_key[:18]))
    return chosen


def _render_setup1_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    setup1_summary: pd.DataFrame,
    setup1_per_sample: pd.DataFrame,
    n_samples: int,
) -> str:
    """Render 2-panel Setup 1 figure (Pareto scatter + per-sample stability or flagship bars)."""
    _, figure_cls, canvas_cls, _ = mpl_tools
    fig = figure_cls(figsize=(12.2, 4.5))
    canvas_cls(fig)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.30, "width_ratios": [1.05, 1.15]})

    has_bio = "bio_score_mean" in setup1_summary.columns
    if has_bio:
        x_col, y_col = "mixing_score_mean", "bio_score_mean"
        x_std_col, y_std_col = "mixing_score_std", "bio_score_std"
        x_label = "Modality Mixing Score ↑"
        y_label = "Bio Conservation Score ↑"
        rank_col = "scib_overall_mean"
        rank_col_ps = "scib_overall"
        panel_a_title = "A. Setup 1 Bio vs. Mixing (Mean +/- SD across Samples)"
    else:
        x_col, y_col = "ilisi_norm_mean", "withheld_atac_lsi_cos_mean"
        x_std_col, y_std_col = "ilisi_norm_std", "withheld_atac_lsi_cos_std"
        x_label = "Modality iLISI ↑"
        y_label = "Withheld ATAC-LSI Cosine ↑"
        rank_col = "withheld_atac_lsi_cos_mean"
        rank_col_ps = "withheld_atac_lsi_cos"
        panel_a_title = "A. Setup 1 Label-Free Imputation vs. Mixing"

    for strat, (col, marker, lbl) in _STRATEGY_STYLES.items():
        sub = setup1_summary[setup1_summary["strategy"] == strat]
        if len(sub) == 0:
            continue
        xv = pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=np.float64)
        yv = pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=np.float64)
        if n_samples >= 2 and x_std_col in sub.columns and y_std_col in sub.columns:
            ax1.errorbar(
                xv,
                yv,
                xerr=pd.to_numeric(sub[x_std_col], errors="coerce").to_numpy(dtype=np.float64),
                yerr=pd.to_numeric(sub[y_std_col], errors="coerce").to_numpy(dtype=np.float64),
                fmt="none",
                ecolor=col,
                alpha=0.35,
                lw=1.1,
                capsize=2.5,
                zorder=2,
            )
        ax1.scatter(
            xv,
            yv,
            c=col,
            marker=marker,
            s=68,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
            label=lbl,
        )

    # Annotate top 4 methods by rank_col cleanly.
    if rank_col in setup1_summary.columns:
        valid_rank = pd.to_numeric(setup1_summary[rank_col], errors="coerce").dropna()
        top_methods = setup1_summary.loc[valid_rank.sort_values(ascending=False).head(4).index]
        offsets = [(8, 8), (8, -14), (-8, 10), (-8, -14)]
        for (m_name, row), (dx, dy) in zip(top_methods.iterrows(), offsets, strict=False):
            px = float(pd.to_numeric(pd.Series([row[x_col]]), errors="coerce").iloc[0])
            py = float(pd.to_numeric(pd.Series([row[y_col]]), errors="coerce").iloc[0])
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            ha = "left" if dx >= 0 else "right"
            ax1.annotate(
                f"{str(m_name).replace('S3_Hybrid_', 'Hyb ').replace('S2_AG2_', 'AG2 ')}",
                (px, py),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=7.3,
                color="#0f172a",
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
            )

    ax1.set_xlabel(x_label)
    ax1.set_ylabel(y_label)
    ax1.set_title(panel_a_title)
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.4)

    # Panel B: Per-sample stability strip plot (if >=2 samples) or flagship metric bars (1 sample).
    flagships = _pick_flagships(setup1_summary.index.tolist(), max_n=6)
    x_pos = np.arange(len(flagships))
    if n_samples >= 2 and rank_col_ps in setup1_per_sample.columns:
        means = [float(setup1_summary.loc[m, rank_col]) for m, _ in flagships]
        stds = [
            float(setup1_summary.loc[m, f"{rank_col_ps}_std"])
            if f"{rank_col_ps}_std" in setup1_summary.columns
            else 0.0
            for m, _ in flagships
        ]
        bar_cols = [
            _STRATEGY_STYLES.get(str(setup1_summary.loc[m, "strategy"]), ("#475569", "o", ""))[0]
            for m, _ in flagships
        ]
        ax2.bar(x_pos, means, yerr=stds, color=bar_cols, alpha=0.35, width=0.58, capsize=3.5)
        samples_unique = list(dict.fromkeys(setup1_per_sample["sample"].astype(str).tolist()))
        sample_palette = ["#0f172a", "#dc2626", "#2563eb", "#059669", "#9333ea", "#ea580c"]
        for s_idx, s_name in enumerate(samples_unique):
            s_df = setup1_per_sample[setup1_per_sample["sample"].astype(str) == s_name].set_index(
                "method"
            )
            jitter = (s_idx - 0.5 * (len(samples_unique) - 1)) * 0.09
            ys = [
                float(s_df.loc[m, rank_col_ps]) if m in s_df.index else np.nan for m, _ in flagships
            ]
            ax2.scatter(
                x_pos + jitter,
                ys,
                color=sample_palette[s_idx % len(sample_palette)],
                s=36,
                zorder=4,
                label=s_name if len(samples_unique) <= 8 else None,
            )
        ax2.set_ylabel("scIB Overall ↑" if has_bio else "Withheld ATAC-LSI Cos ↑")
        ax2.set_title("B. Per-Sample Stability Across Flagship Methods")
        if len(samples_unique) <= 8:
            ax2.legend(
                loc="lower right",
                frameon=True,
                facecolor="white",
                edgecolor="#e2e8f0",
                fontsize=7.3,
                ncol=min(3, len(samples_unique)),
            )
    else:
        metric_specs = (
            [
                ("lt_f1_rna2atac_mean", "RNA→ATAC F1", "#2563eb"),
                ("lt_f1_atac2rna_mean", "ATAC→RNA F1", "#0ea5e9"),
                ("withheld_atac_lsi_cos_mean", "Withheld ATAC Cos", "#059669"),
                ("withheld_rna_pca_cos_mean", "Withheld RNA Cos", "#d97706"),
            ]
            if has_bio
            else [
                ("withheld_atac_lsi_cos_mean", "Withheld ATAC Cos", "#059669"),
                ("withheld_rna_pca_cos_mean", "Withheld RNA Cos", "#d97706"),
                ("ilisi_norm_mean", "Modality iLISI", "#2563eb"),
            ]
        )
        present_specs = [sp for sp in metric_specs if sp[0] in setup1_summary.columns]
        w = 0.78 / max(1, len(present_specs))
        for k, (col_name, lbl, color) in enumerate(present_specs):
            vals = [float(setup1_summary.loc[m, col_name]) for m, _ in flagships]
            offset = (k - 0.5 * (len(present_specs) - 1)) * w
            ax2.bar(x_pos + offset, vals, width=w, color=color, label=lbl, alpha=0.9)
        ax2.set_ylabel("Score ↑")
        ax2.set_title("B. Flagship Method Comparison (Setup 1)")
        ax2.legend(loc="upper center", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl.replace(": ", ":\n") for _, lbl in flagships], fontsize=8.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    return _fig_to_data_uri(fig)


def _render_setup2_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    setup2_summary: pd.DataFrame,
    setup1_summary: pd.DataFrame | None,
) -> str:
    """Render 2-panel Setup 2 figure (Bio vs. 2S-Batch Mixing + Setup 1 vs. Setup 2 comparison)."""
    _, figure_cls, canvas_cls, _ = mpl_tools
    fig = figure_cls(figsize=(12.2, 4.5))
    canvas_cls(fig)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.30, "width_ratios": [1.05, 1.15]})

    has_bio = "bio_score" in setup2_summary.columns
    has_batch_mix = "batch_mixing_score" in setup2_summary.columns
    if has_bio:
        x_col = "batch_mixing_score" if has_batch_mix else "mixing_score"
        y_col = "bio_score"
        rank_col = (
            "scib_overall_batch"
            if "scib_overall_batch" in setup2_summary.columns
            else "scib_overall"
        )
        x_label = "2S-Batch Mixing Score ↑" if has_batch_mix else "Modality Mixing Score ↑"
        y_label = "Bio Conservation Score ↑"
    else:
        x_col = "ilisi_batch_norm" if "ilisi_batch_norm" in setup2_summary.columns else "ilisi_norm"
        y_col = "withheld_atac_lsi_cos"
        rank_col = "withheld_atac_lsi_cos"
        x_label = (
            "2S-Batch iLISI ↑"
            if "ilisi_batch_norm" in setup2_summary.columns
            else "Modality iLISI ↑"
        )
        y_label = "Withheld ATAC-LSI Cosine ↑"

    for strat, (col, marker, lbl) in _STRATEGY_STYLES.items():
        sub = setup2_summary[setup2_summary["strategy"] == strat]
        if len(sub) == 0:
            continue
        ax1.scatter(
            pd.to_numeric(sub[x_col], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(sub[y_col], errors="coerce").to_numpy(dtype=np.float64),
            c=col,
            marker=marker,
            s=72,
            edgecolors="white",
            linewidths=0.85,
            zorder=3,
            label=lbl,
        )

    if rank_col in setup2_summary.columns:
        valid_rank2 = pd.to_numeric(setup2_summary[rank_col], errors="coerce").dropna()
        top_methods = setup2_summary.loc[valid_rank2.sort_values(ascending=False).head(4).index]
        offsets = [(8, 8), (8, -14), (-8, 10), (-8, -14)]
        for (m_name, row), (dx, dy) in zip(top_methods.iterrows(), offsets, strict=False):
            px = float(pd.to_numeric(pd.Series([row[x_col]]), errors="coerce").iloc[0])
            py = float(pd.to_numeric(pd.Series([row[y_col]]), errors="coerce").iloc[0])
            if not (np.isfinite(px) and np.isfinite(py)):
                continue
            ha = "left" if dx >= 0 else "right"
            ax1.annotate(
                f"{str(m_name).replace('S3_Hybrid_', 'Hyb ').replace('S2_AG2_', 'AG2 ')}",
                (px, py),
                textcoords="offset points",
                xytext=(dx, dy),
                ha=ha,
                fontsize=7.3,
                color="#0f172a",
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
            )

    ax1.set_xlabel(x_label)
    ax1.set_ylabel(y_label)
    ax1.set_title("A. Setup 2 Pareto Frontier (All 2S Independent Batches)")
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.4)

    # Panel B: Setup 1 (per-sample mean) vs Setup 2 (modality & 2S-batch scIB) comparison.
    flagships = _pick_flagships(setup2_summary.index.tolist(), max_n=6)
    x_pos = np.arange(len(flagships))
    series_list: list[tuple[str, list[float], str]] = []
    if setup1_summary is not None:
        s1_col = (
            "scib_overall_mean"
            if has_bio and "scib_overall_mean" in setup1_summary.columns
            else "withheld_atac_lsi_cos_mean"
        )
        if s1_col in setup1_summary.columns:
            series_list.append(
                (
                    "Setup 1 (Per-Sample Mean)",
                    [
                        float(setup1_summary.loc[m, s1_col])
                        if m in setup1_summary.index
                        else np.nan
                        for m, _ in flagships
                    ],
                    "#94a3b8",
                )
            )
    s2_mod_col = (
        "scib_overall"
        if has_bio and "scib_overall" in setup2_summary.columns
        else "withheld_atac_lsi_cos"
    )
    if s2_mod_col in setup2_summary.columns:
        series_list.append(
            (
                "Setup 2 (Modality scIB)" if has_bio else "Setup 2 (Withheld ATAC Cos)",
                [float(setup2_summary.loc[m, s2_mod_col]) for m, _ in flagships],
                "#2563eb",
            )
        )
    if has_bio and "scib_overall_batch" in setup2_summary.columns:
        series_list.append(
            (
                "Setup 2 (2S-Batch scIB)",
                [float(setup2_summary.loc[m, "scib_overall_batch"]) for m, _ in flagships],
                "#059669",
            )
        )
    elif "withheld_rna_pca_cos" in setup2_summary.columns:
        series_list.append(
            (
                "Setup 2 (Withheld RNA Cos)",
                [float(setup2_summary.loc[m, "withheld_rna_pca_cos"]) for m, _ in flagships],
                "#d97706",
            )
        )

    w = 0.74 / max(1, len(series_list))
    for k, (lbl, vals, col) in enumerate(series_list):
        offset = (k - 0.5 * (len(series_list) - 1)) * w
        ax2.bar(x_pos + offset, vals, width=w, color=col, label=lbl, alpha=0.92)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl.replace(": ", ":\n") for _, lbl in flagships], fontsize=8.0)
    ax2.set_ylabel("Score ↑")
    ax2.set_title("B. Setup 1 (Per-Sample) vs. Setup 2 (2S Independent Batches)")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.6)

    return _fig_to_data_uri(fig)


def _render_umap_grid(
    mpl_tools: tuple[Any, Any, Any, Any],
    results_dict: dict[str, DisjointIntegrationResult],
    summary_df: pd.DataFrame,
    *,
    rna_obs: pd.DataFrame | None,
    atac_obs: pd.DataFrame | None,
    sample_key: str | None,
    cell_type_key: str | None,
    max_cells: int = 8000,
    seed: int = 42,
) -> str | None:
    """Render a 1-, 2-, or 3-row UMAP grid (Modality, Sample, Cell Type) across flagship methods."""
    matplotlib, figure_cls, canvas_cls, line2d_cls = mpl_tools
    try:
        umap_mod = importlib.import_module("umap")
    except ImportError:
        return None

    flagships = _pick_flagships(list(results_dict.keys()), max_n=5)
    if not flagships:
        return None

    first_res = results_dict[flagships[0][0]]
    canon_rna_names = list(first_res.rna_cell_names)
    canon_atac_names = list(first_res.atac_cell_names)
    n_rna = len(canon_rna_names)
    n_atac = len(canon_atac_names)
    n_total = n_rna + n_atac
    if n_total < 12:
        return None

    rng = np.random.default_rng(seed)
    if n_total > max_cells:
        keep_idx = np.sort(rng.choice(n_total, size=max_cells, replace=False))
    else:
        keep_idx = np.arange(n_total)
    plot_order = rng.permutation(len(keep_idx))

    all_mod = np.array(["RNA (Half A)"] * n_rna + ["ATAC (Half B)"] * n_atac)[keep_idx]

    all_samples: np.ndarray | None = None
    if (
        sample_key is not None
        and rna_obs is not None
        and atac_obs is not None
        and sample_key in rna_obs.columns
        and sample_key in atac_obs.columns
    ):
        s_vec = np.concatenate(
            [
                rna_obs.loc[canon_rna_names, sample_key]
                .astype(object)
                .fillna("Unknown")
                .astype(str)
                .to_numpy(),
                atac_obs.loc[canon_atac_names, sample_key]
                .astype(object)
                .fillna("Unknown")
                .astype(str)
                .to_numpy(),
            ]
        )[keep_idx]
        if len(np.unique(s_vec)) >= 2:
            all_samples = s_vec

    all_cts: np.ndarray | None = None
    if (
        cell_type_key is not None
        and rna_obs is not None
        and atac_obs is not None
        and cell_type_key in rna_obs.columns
        and cell_type_key in atac_obs.columns
    ):
        ct_vec = np.concatenate(
            [
                rna_obs.loc[canon_rna_names, cell_type_key]
                .astype(object)
                .fillna("Unlabeled")
                .astype(str)
                .to_numpy(),
                atac_obs.loc[canon_atac_names, cell_type_key]
                .astype(object)
                .fillna("Unlabeled")
                .astype(str)
                .to_numpy(),
            ]
        )[keep_idx]
        if len(np.unique(ct_vec)) >= 2:
            all_cts = ct_vec

    row_specs: list[tuple[str, np.ndarray, dict[str, str], list[str]]] = []
    mod_colors = {"RNA (Half A)": "#2563eb", "ATAC (Half B)": "#f97316"}
    row_specs.append(("By Modality", all_mod, mod_colors, ["RNA (Half A)", "ATAC (Half B)"]))

    cmap_tab = matplotlib.colormaps["tab20"]
    if all_samples is not None:
        s_unique = list(dict.fromkeys(all_samples.tolist()))
        s_colors = {s: _rgba_to_hex(cmap_tab(i % 20)) for i, s in enumerate(s_unique)}
        row_specs.append(("By Sample", all_samples, s_colors, s_unique))
    if all_cts is not None:
        ct_unique = sorted(np.unique(all_cts).tolist())
        ct_colors = {c: _rgba_to_hex(cmap_tab(i % 20)) for i, c in enumerate(ct_unique)}
        row_specs.append(("By Cell Type", all_cts, ct_colors, ct_unique))

    n_rows = len(row_specs)
    n_cols = len(flagships)
    fig = figure_cls(figsize=(2.85 * n_cols, 2.75 * n_rows))
    canvas_cls(fig)
    axes = fig.subplots(
        n_rows,
        n_cols,
        gridspec_kw={"wspace": 0.14, "hspace": 0.28},
        squeeze=False,
    )

    n_neighbors = min(20, max(5, len(keep_idx) // 10))
    for col_idx, (m_key, m_lbl) in enumerate(flagships):
        res = results_dict[m_key]
        # Align each method's RNA and ATAC rows explicitly to canonical cell names.
        emb_r = res.emb_rna
        if list(res.rna_cell_names) != canon_rna_names:
            r_map = {name: idx for idx, name in enumerate(res.rna_cell_names)}
            emb_r = emb_r[[r_map[name] for name in canon_rna_names]]
        emb_a = res.emb_atac
        if list(res.atac_cell_names) != canon_atac_names:
            a_map = {name: idx for idx, name in enumerate(res.atac_cell_names)}
            emb_a = emb_a[[a_map[name] for name in canon_atac_names]]
        emb_all = np.vstack([emb_r, emb_a])[keep_idx].astype(np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reducer = umap_mod.UMAP(
                n_neighbors=n_neighbors,
                min_dist=0.35,
                metric="cosine",
                random_state=seed,
            )
            coords = np.asarray(reducer.fit_transform(emb_all), dtype=np.float32)

        row_stats = summary_df.loc[m_key] if m_key in summary_df.index else pd.Series(dtype=float)
        for row_idx, (row_lbl, labels_arr, color_map, _) in enumerate(row_specs):
            ax = axes[row_idx, col_idx]
            pt_cols = [color_map[v] for v in labels_arr[plot_order]]
            ax.scatter(
                coords[plot_order, 0],
                coords[plot_order, 1],
                c=pt_cols,
                s=3.5 if len(keep_idx) > 1000 else 6.5,
                alpha=0.62,
                linewidths=0,
                rasterized=True,
            )
            if row_idx == 0:
                ilisi_val = _fmt_num(row_stats.get("ilisi_norm"), 2)
                batch_str = (
                    f" | iLISI_B={_fmt_num(row_stats.get('ilisi_batch_norm'), 2)}"
                    if "ilisi_batch_norm" in row_stats
                    else ""
                )
                ax.set_title(
                    f"{m_lbl}\niLISI={ilisi_val}{batch_str}",
                    fontsize=8.3,
                    fontweight="bold",
                )
            elif row_idx == n_rows - 1 and "bio_score" in row_stats:
                ax.set_title(
                    f"Bio={_fmt_num(row_stats.get('bio_score'), 3)} | "
                    f"F1={_fmt_num(row_stats.get('lt_f1_rna2atac'), 2)}/"
                    f"{_fmt_num(row_stats.get('lt_f1_atac2rna'), 2)}",
                    fontsize=7.8,
                    color="#334155",
                    fontweight="normal",
                )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#e2e8f0")
            if col_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=9.0, fontweight="bold")

    # Compact legend for modality on top and last row on bottom.
    mod_handles = [
        line2d_cls(
            [0], [0], marker="o", color="w", markerfacecolor=mod_colors[k], markersize=6, label=k
        )
        for k in ["RNA (Half A)", "ATAC (Half B)"]
    ]
    fig.legend(
        handles=mod_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=8.4,
    )
    if n_rows >= 2:
        _, _, last_cmap, last_order = row_specs[-1]
        if len(last_order) <= 14:
            last_handles = [
                line2d_cls(
                    [0],
                    [0],
                    marker="o",
                    color="w",
                    markerfacecolor=last_cmap[k],
                    markersize=6,
                    label=k,
                )
                for k in last_order
            ]
            fig.legend(
                handles=last_handles,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.05),
                ncol=min(7, len(last_order)),
                frameon=False,
                fontsize=7.8,
            )

    return _fig_to_data_uri(fig, dpi=190)


def _rgba_to_hex(rgba: tuple[float, ...]) -> str:
    r, g, b = (int(round(255 * float(c))) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _render_open_ccre_figure(mpl_tools: tuple[Any, Any, Any, Any], open_res: Any) -> str:
    """Render ROC & Precision-Recall curves from an `OpenCCRERecoveryResult`."""
    from sklearn.metrics import (
        average_precision_score,
        precision_recall_curve,
        roc_auc_score,
        roc_curve,
    )

    _, figure_cls, canvas_cls, _ = mpl_tools
    df = open_res.ccre_scores_df
    fig = figure_cls(figsize=(11.2, 4.2))
    canvas_cls(fig)
    ax_roc, ax_pr = fig.subplots(1, 2, gridspec_kw={"wspace": 0.25})
    class_col = (
        "ccre_primary"
        if "ccre_primary" in df.columns
        else ("peak_type" if "peak_type" in df.columns else None)
    )
    class_palette = [
        ("all", "All cCREs", "#0f172a", 2.3, "-"),
        ("PLS", "PLS (Promoters)", "#059669", 1.9, "-"),
        ("dELS", "dELS (Distal Enh.)", "#2563eb", 2.1, "-"),
        ("pELS", "pELS (Proximal Enh.)", "#7c3aed", 1.7, "--"),
        ("CA-CTCF", "CA-CTCF", "#d97706", 1.6, "-."),
        ("promoter", "Promoter", "#059669", 1.9, "-"),
        ("distal", "Distal", "#2563eb", 2.1, "-"),
    ]
    for cls_key, lbl, color, lw, ls in class_palette:
        if cls_key == "all":
            sub = df
        elif class_col is not None:
            sub = df[df[class_col].astype(str) == cls_key]
        else:
            continue
        if len(sub) < 10:
            continue
        y = sub["overlaps_called_peak"].to_numpy(dtype=np.int32)
        if y.sum() == 0 or y.sum() == len(y):
            continue
        s = sub["pred_score"].to_numpy(dtype=np.float64)
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        ax_roc.plot(
            fpr,
            tpr,
            color=color,
            lw=lw,
            ls=ls,
            label=f"{lbl} (n={len(sub):,}) | AUC={roc_auc_score(y, s):.3f}",
        )
        ax_pr.plot(
            rec,
            prec,
            color=color,
            lw=lw,
            ls=ls,
            label=f"{lbl} | AP={average_precision_score(y, s):.3f}",
        )

    ax_roc.plot([0, 1], [0, 1], color="#cbd5e1", lw=1.1, ls="--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("A. Open-vs-Closed ENCODE cCRE ROC Curves")
    ax_roc.grid(linestyle=":", alpha=0.45)
    ax_roc.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.6
    )

    base_rate = float(df["overlaps_called_peak"].mean())
    ax_pr.axhline(base_rate, color="#cbd5e1", lw=1.1, ls="--", label=f"Baseline ({base_rate:.1%})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("B. Precision–Recall Curves")
    ax_pr.set_xlim(0, 1.0)
    ax_pr.set_ylim(0, 1.03)
    ax_pr.grid(linestyle=":", alpha=0.45)
    ax_pr.legend(
        loc="upper right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.6
    )
    return _fig_to_data_uri(fig)


def _df_to_html_table(
    df: pd.DataFrame,
    *,
    columns: list[tuple[str, str, int, bool]],
    highlight_index: str | None = None,
    include_index_header: str = "Method",
) -> str:
    """Render a styled numeric HTML table from `df` using `(col, label, digits, is_pct)` specs."""
    present_cols = [(c, lbl, dig, pct) for c, lbl, dig, pct in columns if c in df.columns]
    header_cells = [f"<th>{html.escape(include_index_header)}</th>"]
    for _, lbl, _, _ in present_cols:
        header_cells.append(f'<th class="num">{html.escape(lbl)}</th>')

    body_rows: list[str] = []
    for idx_val, row in df.iterrows():
        idx_str = str(idx_val)
        row_cls = (
            ' class="highlight"'
            if highlight_index is not None and idx_str == highlight_index
            else ""
        )
        cells = [f"<td><code>{html.escape(idx_str)}</code></td>"]
        for col, _, dig, pct in present_cols:
            raw_v = row[col]
            if col in {"strategy", "sample", "scope"}:
                cells.append(f"<td>{html.escape(str(raw_v))}</td>")
            else:
                cells.append(f'<td class="num">{_fmt_num(raw_v, digits=dig, pct=pct)}</td>')
        body_rows.append(f"<tr{row_cls}>{''.join(cells)}</tr>")

    return (
        '<div class="table-wrap"><table><thead><tr>'
        + "".join(header_cells)
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table></div>"
    )


def generate_benchmark_html_report(
    report: MultiomeBenchmarkResult,
    output_path: str | Path,
    *,
    title: str | None = None,
    include_umaps: bool = True,
    max_umap_cells: int = 8000,
    seed: int = 42,
) -> Path:
    """Generate a self-contained HTML web report from a `MultiomeBenchmarkResult`.

    Works for both single-sample and multi-sample runs (Setup 1 per-sample, Setup 2
    all-independent `2S` batches, labeled or label-free, and optional open-vs-closed ENCODE
    cCRE recovery). All charts are embedded as base64 PNG data URIs with zero external assets.

    Args:
        report: Completed `MultiomeBenchmarkResult` from `run_multiome_benchmark`.
        output_path: Destination `.html` file path.
        title: Optional custom page title (defaults to an informative auto-generated title).
        include_umaps: Render joint UMAP grids when `umap-learn` is available.
        max_umap_cells: Maximum cells subsampled for UMAP rendering on large cohorts.
        seed: Random seed for UMAP subsampling and layout.

    Returns:
        Resolved `Path` to the written `.html` report.
    """
    mpl_tools = _import_matplotlib_tools()
    cfg = report.config
    meta = report.metadata
    n_samples = len(report.samples)
    is_multi = n_samples >= 2

    page_title = (
        title
        or cfg.report_title
        or (
            f"rna2atac — Multi-Sample ({n_samples} Samples) Disjoint Integration Benchmark"
            if is_multi
            else "rna2atac — Single-Sample Disjoint RNA–ATAC Integration Benchmark"
        )
    )

    # Compute KPI strip values.
    kpis: list[tuple[str, str]] = [
        (
            f"{int(meta.get('n_cells_total', 0)):,}",
            f"Paired Multiome Cells ({n_samples} {'samples' if is_multi else 'sample'}; "
            f"{int(meta.get('n_rna_half', 0)):,} RNA / {int(meta.get('n_atac_half', 0)):,} ATAC)",
        ),
        (
            f"{int(meta.get('n_target_features', 0)):,}",
            f"Target Regulatory Features ({'ENCODE cCREs' if cfg.use_encode_ccres else 'Native Peaks'}, "
            f"{cfg.window_selection_mode})",
        ),
    ]

    best_s1_name: str | None = None
    if report.setup1_summary is not None and len(report.setup1_summary) > 0:
        rank1 = (
            "scib_overall_mean"
            if "scib_overall_mean" in report.setup1_summary.columns
            else "withheld_atac_lsi_cos_mean"
        )
        if rank1 in report.setup1_summary.columns:
            valid_s1 = pd.to_numeric(report.setup1_summary[rank1], errors="coerce").dropna()
            if len(valid_s1) > 0:
                best_s1_name = str(valid_s1.idxmax())
                best_s1_val = float(valid_s1.loc[best_s1_name])
                kpis.append(
                    (
                        _fmt_num(best_s1_val, 4),
                        f"Setup 1 #1 ({best_s1_name}) · "
                        f"{'Mean scIB' if 'scib' in rank1 else 'Withheld ATAC Cos'}",
                    )
                )

    best_s2_name: str | None = None
    if report.setup2_summary is not None and len(report.setup2_summary) > 0:
        rank2 = (
            "scib_overall_batch"
            if "scib_overall_batch" in report.setup2_summary.columns
            else (
                "scib_overall"
                if "scib_overall" in report.setup2_summary.columns
                else "withheld_atac_lsi_cos"
            )
        )
        if rank2 in report.setup2_summary.columns:
            valid_s2 = pd.to_numeric(report.setup2_summary[rank2], errors="coerce").dropna()
            if len(valid_s2) > 0:
                best_s2_name = str(valid_s2.idxmax())
                best_s2_val = float(valid_s2.loc[best_s2_name])
                kpis.append(
                    (
                        _fmt_num(best_s2_val, 4),
                        f"Setup 2 ({2 * n_samples} Batches) #1 ({best_s2_name})",
                    )
                )

    if (
        report.open_ccre_recovery is not None
        and "all" in report.open_ccre_recovery.overall_table.index
    ):
        ov_all = report.open_ccre_recovery.overall_table.loc["all"]
        kpis.append(
            (
                f"{_fmt_num(ov_all.get('auroc'), 3)} / {_fmt_num(ov_all.get('auprc'), 3)}",
                "Unbiased Open-vs-Closed ENCODE cCRE AUROC / AUPRC",
            )
        )

    # Render charts inside a scoped rc_context (zero global matplotlib state mutation).
    fig_s1_uri: str | None = None
    fig_s2_uri: str | None = None
    fig_umap_uri: str | None = None
    fig_open_uri: str | None = None
    umap_caption = ""
    active_ct_key = meta.get("active_cell_type_key", cfg.cell_type_key)
    ct_source = str(meta.get("cell_type_source", "provided" if active_ct_key else "none"))

    if mpl_tools is not None:
        matplotlib_mod = mpl_tools[0]
        with matplotlib_mod.rc_context(_REPORT_RC_PARAMS):
            if report.setup1_summary is not None and report.setup1_per_sample is not None:
                try:
                    fig_s1_uri = _render_setup1_figure(
                        mpl_tools, report.setup1_summary, report.setup1_per_sample, n_samples
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping Setup 1 figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.setup2_summary is not None:
                try:
                    fig_s2_uri = _render_setup2_figure(
                        mpl_tools, report.setup2_summary, report.setup1_summary
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping Setup 2 figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if include_umaps:
                try:
                    if report.setup2_results and report.setup2_summary is not None:
                        fig_umap_uri = _render_umap_grid(
                            mpl_tools,
                            report.setup2_results,
                            report.setup2_summary,
                            rna_obs=report.rna_obs_eval,
                            atac_obs=report.atac_obs_eval,
                            sample_key=cfg.sample_key,
                            cell_type_key=active_ct_key,
                            max_cells=max_umap_cells,
                            seed=seed,
                        )
                        umap_caption = (
                            f"Joint UMAP embeddings across all {2 * n_samples} independent "
                            "sample×modality batches (Setup 2), colored by modality, sample/donor, "
                            "and cell type."
                            if active_ct_key
                            else f"Joint UMAP embeddings across all {2 * n_samples} independent "
                            "sample×modality batches (Setup 2), colored by modality and "
                            "sample/donor (label-free mode)."
                        )
                    elif report.setup1_results and report.setup1_per_sample is not None:
                        first_sample = report.samples[0]
                        s_results = report.setup1_results.get(first_sample, {})
                        s_table = report.setup1_per_sample[
                            report.setup1_per_sample["sample"].astype(str) == first_sample
                        ].set_index("method")
                        if s_results:
                            fig_umap_uri = _render_umap_grid(
                                mpl_tools,
                                s_results,
                                s_table,
                                rna_obs=report.rna_obs_eval,
                                atac_obs=report.atac_obs_eval,
                                sample_key=None,
                                cell_type_key=active_ct_key,
                                max_cells=max_umap_cells,
                                seed=seed,
                            )
                            umap_caption = (
                                f"Joint UMAP embeddings for sample `{first_sample}` (Setup 1), "
                                "colored by modality and cell type."
                                if active_ct_key
                                else f"Joint UMAP embeddings for sample `{first_sample}` (Setup 1), "
                                "colored by modality (label-free mode)."
                            )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping UMAP figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.open_ccre_recovery is not None:
                try:
                    fig_open_uri = _render_open_ccre_figure(mpl_tools, report.open_ccre_recovery)
                except Exception as exc:
                    warnings.warn(
                        f"Skipping open-cCRE figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )

    # Build HTML sections.
    toc_links = ['<a href="#sec-overview">1. Overview &amp; Budget</a>']
    sections_html: list[str] = []

    # Section 1: Overview & Per-Sample Budget
    budget_cols = [
        ("scope", "Scope", 0, False),
        ("sample", "Sample", 0, False),
        ("n_rna_cells", "Half-A RNA Cells", 0, False),
        ("actual_k", "Metacells (K)", 0, False),
        ("n_peaks", "Target Peaks", 0, False),
        ("n_windows", "1-Mb Windows", 0, False),
        ("planned_api_calls", "Planned Calls", 0, False),
        ("api_calls_made", "API Calls Made", 0, False),
        ("cache_hits", "Cache Hits", 0, False),
    ]
    budget_table_html = (
        _df_to_html_table(
            report.budget_table.reset_index(drop=True),
            columns=budget_cols,
            include_index_header="#",
        )
        if len(report.budget_table) > 0
        else "<p>No prediction budget entries recorded.</p>"
    )
    ct_notice_html = ""
    if ct_source == "none":
        ct_notice_html = (
            '<div class="callout amber"><strong>Cell-Type Labels Unavailable (Label-Free Mode):</strong> '
            "Cell-type label-based metrics (label transfer, ASW<sub>CT</sub>, cLISI, Leiden ARI/NMI, "
            "ASW<sub>Mod</sub>/ASW<sub>2S</sub>, Bio, scIB) were skipped without error; methods are "
            "evaluated using label-free withheld-modality imputation cosine and iLISI mixing metrics.</div>"
        )
    elif ct_source == "auto_multiome_leiden":
        ct_notice_html = (
            '<div class="callout amber"><strong>Auto-Clustered Multiome Proxy Labels '
            "(Exploratory Single-Sample Mode):</strong> "
            "No external cell-type annotations were provided, so Leiden clustering "
            f"(<code>modality={html.escape(cfg.auto_cluster_modality)}</code>, "
            f"<code>resolution={cfg.auto_cluster_resolution}</code>) was run on the paired "
            "multiome prior to the 50/50 split. Treat label-based scores as exploratory proxy "
            "metrics and rely primarily on label-free withheld-modality imputation cosine and "
            "iLISI mixing for independent evaluation.</div>"
        )

    sections_html.append(
        f"""
<section class="card" id="sec-overview">
  <h2 class="section-title"><span class="sec-num">1</span>Dataset Overview &amp; Per-Sample Prediction Budget</h2>
  <p class="section-lead">
    Disjoint 50/50 cell split (zero cell overlap, zero RNA/label leakage) with transductive ATAC-only feature selection, per-sample metacell construction, and per-sample AG2/Sequoia inference.
  </p>
  <div class="callout">
    <strong>Run Configuration:</strong>
    Samples = <code>{html.escape(", ".join(report.samples))}</code> ·
    <code>sample_key={html.escape(str(cfg.sample_key))}</code> ·
    <code>cell_type_key={html.escape(str(active_ct_key))}</code> ({html.escape(ct_source)}) ·
    <code>window_selection_mode={html.escape(cfg.window_selection_mode)}</code> ·
    <code>denoise_atac={cfg.denoise_atac}</code> ·
    <code>feature_scaling={html.escape(cfg.feature_scaling)}</code> ·
    <code>elapsed={_fmt_num(meta.get("elapsed_total_s"), 1)}s</code>
  </div>
  {ct_notice_html}
  <h3>Per-Sample Metacell &amp; API Budget Summary</h3>
  {budget_table_html}
</section>
"""
    )

    # Section 2: Setup 1 (Per-Sample)
    if report.setup1_summary is not None:
        toc_links.append('<a href="#sec-setup1">2. Setup 1 (Per-Sample)</a>')
        s1_df = report.setup1_summary.copy()
        sort_s1 = (
            "scib_overall_mean"
            if "scib_overall_mean" in s1_df.columns
            else "withheld_atac_lsi_cos_mean"
        )
        if sort_s1 in s1_df.columns:
            s1_df = s1_df.sort_values(sort_s1, ascending=False)
        s1_cols = [
            ("strategy", "Strategy", 0, False),
            ("n_samples", "Samples", 0, False),
            ("lt_acc_rna2atac_mean", "RNA→ATAC Acc", 1, True),
            ("lt_f1_rna2atac_mean", "RNA→ATAC F1", 3, False),
            ("lt_acc_atac2rna_mean", "ATAC→RNA Acc", 1, True),
            ("lt_f1_atac2rna_mean", "ATAC→RNA F1", 3, False),
            ("withheld_atac_lsi_cos_mean", "Withheld ATAC Cos", 3, False),
            ("withheld_rna_pca_cos_mean", "Withheld RNA Cos", 3, False),
            ("ilisi_norm_mean", "iLISI", 3, False),
            ("asw_modality_mean", "ASW_Mod", 3, False),
            ("bio_score_mean", "Bio", 3, False),
            ("mixing_score_mean", "Mix", 3, False),
            ("scib_overall_mean", "scIB Mean ↑", 4, False),
            ("scib_overall_std", "scIB SD", 4, False),
        ]
        s1_table = _df_to_html_table(s1_df, columns=s1_cols, highlight_index=best_s1_name)
        s1_fig_html = (
            f'<figure class="chart"><img src="{fig_s1_uri}" alt="Setup 1 per-sample integration chart" />'
            f"<figcaption><strong>Figure 1 — Setup 1 Per-Sample Disjoint Integration.</strong> "
            f"Summary across {n_samples} {'samples (mean +/- SD)' if is_multi else 'sample'}.</figcaption></figure>"
            if fig_s1_uri
            else ""
        )
        per_sample_details = ""
        if is_multi and report.setup1_per_sample is not None:
            ps_cols = [
                ("sample", "Sample", 0, False),
                ("strategy", "Strategy", 0, False),
                ("lt_f1_rna2atac", "RNA→ATAC F1", 3, False),
                ("lt_f1_atac2rna", "ATAC→RNA F1", 3, False),
                ("withheld_atac_lsi_cos", "Withheld ATAC", 3, False),
                ("withheld_rna_pca_cos", "Withheld RNA", 3, False),
                ("ilisi_norm", "iLISI", 3, False),
                ("bio_score", "Bio", 3, False),
                ("mixing_score", "Mix", 3, False),
                ("scib_overall", "scIB", 4, False),
            ]
            ps_html = _df_to_html_table(
                report.setup1_per_sample.set_index("method"),
                columns=ps_cols,
                include_index_header="Method",
            )
            per_sample_details = (
                "<details><summary><strong>Expand full per-sample breakdown table "
                f"({len(report.setup1_per_sample)} rows)</strong></summary>{ps_html}</details>"
            )

        sections_html.append(
            f"""
<section class="card" id="sec-setup1">
  <h2 class="section-title"><span class="sec-num">2</span>Setup 1 — Per-Sample Disjoint 50/50 Integration</h2>
  <p class="section-lead">
    Each sample is split 50/50 (RNA-only vs. ATAC-only) and integrated independently, simulating matched-sample / split-suspension profiling.
  </p>
  {s1_table}
  {s1_fig_html}
  {per_sample_details}
</section>
"""
        )

    # Section 3: Setup 2 (All Independent 2S Batches)
    if report.setup2_summary is not None:
        toc_links.append('<a href="#sec-setup2">3. Setup 2 (2S Independent Batches)</a>')
        s2_df = report.setup2_summary.copy()
        sort_s2 = (
            "scib_overall_batch"
            if "scib_overall_batch" in s2_df.columns
            else ("scib_overall" if "scib_overall" in s2_df.columns else "withheld_atac_lsi_cos")
        )
        if sort_s2 in s2_df.columns:
            s2_df = s2_df.sort_values(sort_s2, ascending=False)
        s2_cols = [
            ("strategy", "Strategy", 0, False),
            ("lt_acc_rna2atac", "RNA→ATAC Acc", 1, True),
            ("lt_f1_rna2atac", "RNA→ATAC F1", 3, False),
            ("lt_acc_atac2rna", "ATAC→RNA Acc", 1, True),
            ("lt_f1_atac2rna", "ATAC→RNA F1", 3, False),
            ("withheld_atac_lsi_cos", "Withheld ATAC", 3, False),
            ("withheld_rna_pca_cos", "Withheld RNA", 3, False),
            ("ilisi_norm", "iLISI_Mod", 3, False),
            ("ilisi_batch_norm", "iLISI_2S", 3, False),
            ("asw_batch", "ASW_2S", 3, False),
            ("bio_score", "Bio", 3, False),
            ("batch_mixing_score", "Mix_2S", 3, False),
            ("scib_overall", "scIB_Mod ↑", 4, False),
            ("scib_overall_batch", "scIB_2S ↑", 4, False),
        ]
        s2_table = _df_to_html_table(s2_df, columns=s2_cols, highlight_index=best_s2_name)
        s2_fig_html = (
            f'<figure class="chart"><img src="{fig_s2_uri}" alt="Setup 2 multi-batch Pareto and Setup 1 vs Setup 2 comparison" />'
            f"<figcaption><strong>Figure 2 — Setup 2 All-Independent ({2 * n_samples} Batches) Performance &amp; Comparison with Setup 1.</strong></figcaption></figure>"
            if fig_s2_uri
            else ""
        )
        sections_html.append(
            f"""
<section class="card" id="sec-setup2">
  <h2 class="section-title"><span class="sec-num">3</span>Setup 2 — All RNA &amp; ATAC Samples as {2 * n_samples} Independent Batches</h2>
  <p class="section-lead">
    All {n_samples} RNA halves and {n_samples} ATAC halves are treated as {2 * n_samples} independent batches (per-sample ATAC denoising, {2 * n_samples}-batch Harmony, and batch-aware GLUE).
  </p>
  {s2_table}
  {s2_fig_html}
</section>
"""
        )

    # UMAP Visualization Section
    if fig_umap_uri is not None:
        toc_links.append('<a href="#sec-umap">UMAP Embeddings</a>')
        sections_html.append(
            f"""
<section class="card" id="sec-umap">
  <h2 class="section-title"><span class="sec-num">U</span>Joint Integrated UMAP Embeddings</h2>
  <p class="section-lead">{html.escape(umap_caption)}</p>
  <figure class="chart">
    <img src="{fig_umap_uri}" alt="Joint UMAP embeddings across flagship integration methods" />
    <figcaption><strong>Joint UMAP Grid.</strong> {html.escape(umap_caption)}</figcaption>
  </figure>
</section>
"""
        )

    # Optional Section: Open-vs-Closed ENCODE cCRE Peak Recovery
    if report.open_ccre_recovery is not None:
        toc_links.append('<a href="#sec-open-ccre">Open-vs-Closed cCRE Recovery</a>')
        ov_cols = [
            ("n_ccres", "Total cCREs", 0, False),
            ("n_called_open", "Called Open", 0, False),
            ("called_open_frac", "Open %", 1, True),
            ("auprc", "AUPRC ↑", 4, False),
            ("auroc", "AUROC ↑", 4, False),
            ("precision_at_n", "Prec@N ↑", 1, True),
            ("fold_enrichment_at_n", "Fold Enr.@N", 2, False),
            ("odds_ratio_at_n", "Odds Ratio", 1, False),
            ("closed_fpr_at_open_median", "Closed FPR ↓", 2, True),
        ]
        ov_html = _df_to_html_table(
            report.open_ccre_recovery.overall_table,
            columns=ov_cols,
            highlight_index="all",
            include_index_header="cCRE Class",
        )
        open_fig_html = (
            f'<figure class="chart"><img src="{fig_open_uri}" alt="Open-vs-closed ENCODE cCRE ROC and PR curves" />'
            "<figcaption><strong>Unbiased Open-vs-Closed ENCODE cCRE Recovery.</strong></figcaption></figure>"
            if fig_open_uri
            else ""
        )
        sections_html.append(
            f"""
<section class="card" id="sec-open-ccre">
  <h2 class="section-title"><span class="sec-num">C</span>Unbiased Open-vs-Closed ENCODE cCRE Peak Recovery</h2>
  <p class="section-lead">Evaluation of AG2/Sequoia predictions across unfiltered ENCODE cCREs against called ATAC peaks.</p>
  {ov_html}
  {open_fig_html}
</section>
"""
        )

    kpi_html = "".join(
        f'<div class="kpi"><div class="val">{html.escape(v)}</div>'
        f'<div class="lbl">{html.escape(lbl)}</div></div>'
        for v, lbl in kpis
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(page_title)}</title>
<style>
  :root {{
    --bg: #f8fafc; --surface: #ffffff; --text: #0f172a; --muted: #475569;
    --border: #e2e8f0; --accent: #2563eb; --emerald: #059669; --code-bg: #f1f5f9;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: var(--text); background: var(--bg); line-height: 1.6; font-size: 15px;
  }}
  header.hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 58%, #0f766e 100%);
    color: #f8fafc; padding: 2.6rem 2rem 2.2rem; border-bottom: 4px solid #38bdf8;
  }}
  .hero-inner {{ max-width: 1140px; margin: 0 auto; }}
  header.hero h1 {{ margin: 0 0 0.5rem; font-size: 1.95rem; font-weight: 800; }}
  .kpi-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 0.85rem; margin-top: 1.2rem;
  }}
  .kpi {{
    background: rgba(15, 23, 42, 0.42); border: 1px solid rgba(255,255,255,0.18);
    border-radius: 10px; padding: 0.85rem 1rem;
  }}
  .kpi .val {{ font-size: 1.38rem; font-weight: 800; color: #ffffff; }}
  .kpi .lbl {{ font-size: 0.78rem; color: #cbd5e1; margin-top: 0.2rem; }}
  nav.toc {{
    position: sticky; top: 0; z-index: 50; background: rgba(255,255,255,0.95);
    border-bottom: 1px solid var(--border); padding: 0.65rem 2rem;
  }}
  .toc-inner {{
    max-width: 1140px; margin: 0 auto; display: flex; flex-wrap: wrap; gap: 1.2rem;
    font-size: 0.86rem; font-weight: 600; align-items: center;
  }}
  .toc-inner a {{ color: var(--muted); text-decoration: none; }}
  .toc-inner a:hover {{ color: var(--accent); }}
  .toc-brand {{ color: var(--text); font-weight: 800; margin-right: auto; font-family: ui-monospace, monospace; }}
  main {{ max-width: 1140px; margin: 1.8rem auto 3.5rem; padding: 0 1.4rem; }}
  section.card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 1.9rem 2.1rem; margin-bottom: 1.8rem; box-shadow: 0 1px 3px rgba(15,23,42,0.04);
  }}
  h2.section-title {{
    margin: 0 0 0.35rem; font-size: 1.45rem; font-weight: 800; display: flex; align-items: center; gap: 0.6rem;
  }}
  .sec-num {{
    display: inline-flex; align-items: center; justify-content: center; width: 1.85rem; height: 1.85rem;
    border-radius: 8px; background: var(--accent); color: white; font-size: 0.9rem; font-weight: 800;
  }}
  .section-lead {{
    color: var(--muted); margin: 0 0 1.3rem; font-size: 0.96rem;
    border-bottom: 1px solid var(--border); padding-bottom: 0.85rem;
  }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85em;
    background: var(--code-bg); padding: 0.12em 0.35em; border-radius: 5px;
  }}
  .callout {{
    border-left: 4px solid var(--accent); background: #eff6ff; padding: 0.85rem 1.1rem;
    border-radius: 0 8px 8px 0; margin: 1rem 0 1.2rem; font-size: 0.92rem;
  }}
  .callout.amber {{
    border-left-color: #d97706; background: #fffbeb;
  }}
  .table-wrap {{
    overflow-x: auto; margin: 0.9rem 0 1.25rem; border: 1px solid var(--border); border-radius: 10px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; background: white; }}
  th {{
    background: #f1f5f9; color: #1e293b; font-weight: 700; text-align: left;
    padding: 0.6rem 0.72rem; border-bottom: 2px solid #cbd5e1; white-space: nowrap;
  }}
  td {{ padding: 0.52rem 0.72rem; border-bottom: 1px solid #e2e8f0; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f8fafc; }}
  tr.highlight td {{ background: #eff6ff; font-weight: 600; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  figure.chart {{
    margin: 1.2rem 0 1.4rem; border: 1px solid var(--border); border-radius: 12px;
    padding: 0.9rem 1rem 0.8rem; background: #ffffff;
  }}
  figure.chart img {{ width: 100%; height: auto; display: block; border-radius: 6px; }}
  figure.chart figcaption {{ margin-top: 0.65rem; font-size: 0.85rem; color: var(--muted); }}
  details {{ margin-top: 1rem; }}
  summary {{ cursor: pointer; color: var(--accent); padding: 0.35rem 0; }}
  footer {{
    max-width: 1140px; margin: 0 auto 2.5rem; padding: 0 1.4rem;
    color: var(--muted); font-size: 0.82rem; display: flex; justify-content: space-between;
  }}
</style>
</head>
<body>
<header class="hero">
  <div class="hero-inner">
    <h1>{html.escape(page_title)}</h1>
    <div class="kpi-strip">{kpi_html}</div>
  </div>
</header>
<nav class="toc">
  <div class="toc-inner">
    <span class="toc-brand">rna2atac benchmark</span>
    {"".join(toc_links)}
  </div>
</nav>
<main>
{"".join(sections_html)}
</main>
<footer>
  <div>Generated automatically by <code>rna2atac.generate_benchmark_html_report</code></div>
  <div><code>rna2atac</code> · Self-contained offline HTML report</div>
</footer>
</body>
</html>
"""

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    try:
        tmp_out.write_text(html_doc, encoding="utf-8")
        tmp_out.replace(out)
    except Exception:
        tmp_out.unlink(missing_ok=True)
        raise
    return out
