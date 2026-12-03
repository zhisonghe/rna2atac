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
    from rna2atac.benchmark_suite import MultiomeBenchmarkResult, PairedWNNGoldStandard
    from rna2atac.disjoint_benchmark import DisjointIntegrationResult

_STRATEGY_STYLES: dict[str, tuple[str, str, str]] = {
    "1_GeneSpace": ("#0f766e", "o", "S1: Gene Space (GA + CCA/PCA)"),
    "2_ATACSpace": ("#2563eb", "^", "S2: ATAC Space (AG2 SVD/Spectral)"),
    "3_Hybrid": ("#059669", "s", "S3: Hybrid Concat + Harmony"),
    "4_Other": ("#d97706", "D", "S4: Other (MNN / OT / GLUE)"),
}

_FLAGSHIP_PREFERENCE: tuple[tuple[str, str], ...] = (
    ("S1_GA_CCA_Harmony", "S1: GA CCA+H"),
    ("S1_GA_PCA_Harmony", "S1: GA PCA+H"),
    ("S1_GA_CCA", "S1: GA CCA"),
    ("S2_AG2_Spectral_Harmony", "S2: AG2 Spec+H"),
    ("S2_AG2_SVD_Harmony", "S2: AG2 SVD+H"),
    ("S2_AG2_SVD_Direct", "S2: AG2 SVD"),
    ("S3_Hybrid_CCA_SVD_Harmony", "S3: Hyb SVD+H"),
    ("S3_Hybrid_CCA_Spectral_Harmony", "S3: Hyb Spec+H"),
    ("S3_Hybrid_PostHarmony_Concat", "S3: Hyb PostH"),
    ("S4_GLUE", "S4: GLUE"),
    ("S4_Hybrid_Sinkhorn_OT", "S4: Hyb OT"),
    ("S4_AG2_Sinkhorn_OT", "S4: AG2 OT"),
    ("S4_GA_CCA_MNN", "S4: GA MNN"),
)

_FLAGSHIP_FAMILY_GROUPS: tuple[tuple[str, ...], ...] = (
    ("S1_GA_CCA_Harmony", "S1_GA_PCA_Harmony", "S1_GA_CCA"),
    ("S2_AG2_Spectral_Harmony", "S2_AG2_SVD_Harmony", "S2_AG2_SVD_Direct"),
    (
        "S3_Hybrid_CCA_SVD_Harmony",
        "S3_Hybrid_CCA_Spectral_Harmony",
        "S3_Hybrid_PostHarmony_Concat",
    ),
    ("S4_GLUE", "S4_Hybrid_Sinkhorn_OT", "S4_AG2_Sinkhorn_OT", "S4_GA_CCA_MNN"),
)

_FLAGSHIP_SECONDARY_ORDER: tuple[str, ...] = (
    "S3_Hybrid_CCA_Spectral_Harmony",
    "S2_AG2_SVD_Harmony",
    "S4_Hybrid_Sinkhorn_OT",
    "S4_GA_CCA_MNN",
    "S3_Hybrid_PostHarmony_Concat",
    "S1_GA_PCA_Harmony",
    "S4_AG2_Sinkhorn_OT",
    "S2_AG2_SVD_Direct",
    "S1_GA_CCA",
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


def _fig_to_data_uri(
    fig: Any,
    *,
    dpi: int = 220,
    save_path: Path | None = None,
) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.clear()
    raw_bytes = buf.getvalue()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = save_path.with_name(f"{save_path.name}.{os.getpid()}.tmp")
        try:
            tmp_path.write_bytes(raw_bytes)
            tmp_path.replace(save_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    b64 = base64.b64encode(raw_bytes).decode("ascii")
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
    """Select up to `max_n` strategy-balanced flagship methods covering S1, S2, S3, and S4."""
    avail_set = set(available_methods)
    label_map = dict(_FLAGSHIP_PREFERENCE)
    rank_map = {m_key: idx for idx, (m_key, _) in enumerate(_FLAGSHIP_PREFERENCE)}

    picked: list[str] = []
    # Pass 1: guarantee at least one flagship from each available strategy family (S1..S4).
    for family_candidates in _FLAGSHIP_FAMILY_GROUPS:
        for m_key in family_candidates:
            if m_key in avail_set:
                picked.append(m_key)
                break
        if len(picked) >= max_n:
            break

    # Pass 2: fill remaining slots with top secondary flagships (e.g. S3 Spec+H, S2 SVD+H).
    picked_set = set(picked)
    for m_key in _FLAGSHIP_SECONDARY_ORDER:
        if len(picked) >= max_n:
            break
        if m_key in avail_set and m_key not in picked_set:
            picked.append(m_key)
            picked_set.add(m_key)

    if not picked:
        return [(m_key, m_key[:18]) for m_key in available_methods[:max_n]]

    # Sort canonically by strategy family order S1 -> S2 -> S3 -> S4.
    picked.sort(key=lambda m: rank_map.get(m, len(rank_map)))
    return [(m_key, label_map.get(m_key, m_key[:18])) for m_key in picked]


def _render_setup1_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    setup1_summary: pd.DataFrame,
    setup1_per_sample: pd.DataFrame,
    n_samples: int,
    *,
    save_path: Path | None = None,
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

    return _fig_to_data_uri(fig, save_path=save_path)


def _render_setup2_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    setup2_summary: pd.DataFrame,
    setup1_summary: pd.DataFrame | None,
    *,
    save_path: Path | None = None,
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

    return _fig_to_data_uri(fig, save_path=save_path)


def _render_dataset_overview_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    report: MultiomeBenchmarkResult,
    *,
    save_path: Path | None = None,
) -> str | None:
    """Render a 2-panel dataset composition & feature-scale overview figure."""
    if report.dataset_summary is None or len(report.dataset_summary) == 0:
        return None
    ds = report.dataset_summary
    ct_df = ds[ds["category"] == "cell_type"].sort_values("count", ascending=True)
    wnn_df = ds[ds["category"] == "wnn_cluster"].sort_values("count", ascending=True)
    samp_df = ds[ds["category"] == "sample"].sort_values("count", ascending=True)
    ov_df = ds[ds["category"] == "overview"]

    left_df = ct_df if len(ct_df) > 0 else wnn_df
    left_title = (
        "A. Provided Cell-Type Composition"
        if len(ct_df) > 0
        else "A. Paired Multiome WNN Cluster Composition"
    )
    if len(left_df) == 0 and len(samp_df) == 0:
        return None

    matplotlib, figure_cls, canvas_cls, _ = mpl_tools
    cmap_tab = matplotlib.colormaps["tab20"]
    fig = figure_cls(figsize=(12.2, 4.4))
    canvas_cls(fig)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.36, "width_ratios": [1.2, 1.0]})

    if len(left_df) > 0:
        # Cap at top 18 labels for clean legibility on massive atlases.
        plot_left = left_df.tail(18)
        y_pos = np.arange(len(plot_left))
        counts = plot_left["count"].to_numpy(dtype=np.float64)
        fracs = plot_left["fraction"].to_numpy(dtype=np.float64)
        colors = [_rgba_to_hex(cmap_tab(i % 20)) for i in range(len(plot_left))]
        ax1.barh(y_pos, counts, color=colors, height=0.72, alpha=0.92, edgecolor="white")
        max_c = float(np.max(counts)) if len(counts) else 1.0
        for yi, cnt, frac in zip(y_pos, counts, fracs, strict=True):
            frac_txt = f" ({100.0 * frac:.1f}%)" if np.isfinite(frac) else ""
            ax1.text(
                cnt + 0.02 * max_c,
                yi,
                f"{int(cnt):,}{frac_txt}",
                va="center",
                fontsize=7.8,
                color="#1e293b",
            )
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(plot_left["label"].astype(str).tolist(), fontsize=8.2)
        ax1.set_xlim(0, max_c * 1.32)
        ax1.set_xlabel("Cells (Paired Multiome)")
        ax1.set_title(left_title)
        ax1.grid(axis="x", linestyle=":", alpha=0.45)
    else:
        ax1.axis("off")

    # Right panel: Multi-sample breakdown, or WNN clusters (if cell types on left), or dataset scale.
    if len(samp_df) >= 2:
        plot_s = samp_df.tail(18)
        y_s = np.arange(len(plot_s))
        cnt_s = plot_s["count"].to_numpy(dtype=np.float64)
        frac_s = plot_s["fraction"].to_numpy(dtype=np.float64)
        max_s = float(np.max(cnt_s)) if len(cnt_s) else 1.0
        ax2.barh(y_s, cnt_s, color="#2563eb", height=0.65, alpha=0.88)
        for yi, cnt, frac in zip(y_s, cnt_s, frac_s, strict=True):
            ax2.text(
                cnt + 0.02 * max_s,
                yi,
                f"{int(cnt):,} ({100.0 * frac:.1f}%)",
                va="center",
                fontsize=7.8,
                color="#1e293b",
            )
        ax2.set_yticks(y_s)
        ax2.set_yticklabels(plot_s["label"].astype(str).tolist(), fontsize=8.2)
        ax2.set_xlim(0, max_s * 1.35)
        ax2.set_xlabel("Cells per Sample / Donor")
        ax2.set_title(f"B. Sample / Donor Breakdown (S={len(samp_df)})")
        ax2.grid(axis="x", linestyle=":", alpha=0.45)
    elif len(ct_df) > 0 and len(wnn_df) > 0:
        plot_w = wnn_df.tail(18)
        y_w = np.arange(len(plot_w))
        cnt_w = plot_w["count"].to_numpy(dtype=np.float64)
        frac_w = plot_w["fraction"].to_numpy(dtype=np.float64)
        max_w = float(np.max(cnt_w)) if len(cnt_w) else 1.0
        ax2.barh(y_w, cnt_w, color="#0f766e", height=0.68, alpha=0.88)
        for yi, cnt, frac in zip(y_w, cnt_w, frac_w, strict=True):
            ax2.text(
                cnt + 0.02 * max_w,
                yi,
                f"{int(cnt):,} ({100.0 * frac:.1f}%)",
                va="center",
                fontsize=7.8,
                color="#1e293b",
            )
        ax2.set_yticks(y_w)
        ax2.set_yticklabels(plot_w["label"].astype(str).tolist(), fontsize=8.2)
        ax2.set_xlim(0, max_w * 1.35)
        ax2.set_xlabel("Cells per Unbiased Paired WNN Cluster")
        ax2.set_title(f"B. Paired Multiome WNN Clusters (K={len(wnn_df)})")
        ax2.grid(axis="x", linestyle=":", alpha=0.45)
    elif len(ov_df) > 0:
        lbl_map = {
            "total_cells": "Paired Cells",
            "n_rna_genes": "RNA Genes",
            "n_atac_peaks": "ATAC Peaks",
            "n_target_features": "Target Features",
        }
        ov_labels = [lbl_map.get(str(x), str(x)) for x in ov_df["label"].tolist()]
        ov_vals = np.maximum(ov_df["count"].to_numpy(dtype=np.float64), 1.0)
        y_o = np.arange(len(ov_labels))
        bar_cols = ["#0f766e", "#2563eb", "#7c3aed", "#d97706"][: len(ov_labels)]
        ax2.barh(y_o, ov_vals, color=bar_cols, height=0.58, alpha=0.9)
        ax2.set_xscale("log")
        for yi, val in zip(y_o, ov_vals, strict=True):
            ax2.text(val * 1.15, yi, f"{int(val):,}", va="center", fontsize=8.4, fontweight="bold")
        ax2.set_yticks(y_o)
        ax2.set_yticklabels(ov_labels, fontsize=8.5)
        ax2.set_xlim(1.0, float(np.max(ov_vals)) * 4.5)
        ax2.set_xlabel("Count (log scale)")
        ax2.set_title("B. Dataset Scale & Target Feature Space")
        ax2.grid(axis="x", linestyle=":", alpha=0.45)
    else:
        ax2.axis("off")

    return _fig_to_data_uri(fig, save_path=save_path)


def _render_wnn_pareto_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    wnn_df: pd.DataFrame,
    *,
    is_setup2: bool,
    gold_standard_wnn: PairedWNNGoldStandard | None = None,
    save_path: Path | None = None,
) -> str | None:
    """Render 2-panel Unbiased Paired WNN Cluster-Label Pareto + Flagship Metrics figure."""
    if len(wnn_df) == 0:
        return None
    if is_setup2:
        x_col = "batch_mixing_score" if "batch_mixing_score" in wnn_df.columns else "mixing_score"
        y_col = "bio_score"
        rank_col = (
            "scib_overall_batch" if "scib_overall_batch" in wnn_df.columns else "scib_overall"
        )
        f1_r2a, f1_a2r, ari_col = "lt_f1_rna2atac", "lt_f1_atac2rna", "leiden_ari"
        x_label = (
            "2S-Batch Mixing Score ↑"
            if x_col == "batch_mixing_score"
            else "Modality Mixing Score ↑"
        )
    else:
        x_col, y_col, rank_col = "mixing_score_mean", "bio_score_mean", "scib_overall_mean"
        f1_r2a, f1_a2r, ari_col = (
            "lt_f1_rna2atac_mean",
            "lt_f1_atac2rna_mean",
            "leiden_ari_mean",
        )
        x_label = "Modality Mixing Score ↑"

    if x_col not in wnn_df.columns or y_col not in wnn_df.columns:
        return None

    _, figure_cls, canvas_cls, _ = mpl_tools
    fig = figure_cls(figsize=(12.2, 4.5))
    canvas_cls(fig)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.30, "width_ratios": [1.05, 1.15]})

    for strat, (col, marker, lbl) in _STRATEGY_STYLES.items():
        sub = wnn_df[wnn_df["strategy"] == strat]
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

    # Overlay Gold Standard Paired WNN ceiling point if available.
    if gold_standard_wnn is not None and gold_standard_wnn.metrics_wnn:
        gs_m = gold_standard_wnn.metrics_wnn
        gs_x_key = (
            "batch_mixing_score" if (is_setup2 and "batch_mixing_score" in gs_m) else "mixing_score"
        )
        gs_x = gs_m.get(gs_x_key)
        gs_y = gs_m.get("bio_score")
        if gs_x is not None and gs_y is not None and np.isfinite(gs_x) and np.isfinite(gs_y):
            ax1.scatter(
                [gs_x],
                [gs_y],
                c="#f59e0b",
                marker="*",
                s=210,
                edgecolors="#78350f",
                linewidths=1.0,
                zorder=5,
                label="★ Gold Standard (Paired WNN)",
            )

    if rank_col in wnn_df.columns:
        valid_r = pd.to_numeric(wnn_df[rank_col], errors="coerce").dropna()
        top_m = wnn_df.loc[valid_r.sort_values(ascending=False).head(4).index]
        offsets = [(8, 8), (8, -14), (-8, 10), (-8, -14)]
        for (m_name, row), (dx, dy) in zip(top_m.iterrows(), offsets, strict=False):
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
    ax1.set_ylabel("Bio Conservation (Paired WNN Clusters) ↑")
    ax1.set_title("A. Unbiased Paired WNN Evaluation — Bio vs. Mixing")
    ax1.grid(linestyle=":", alpha=0.45)
    ax1.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.3)

    flagships = _pick_flagships(wnn_df.index.tolist(), max_n=6)
    x_pos = np.arange(len(flagships))
    metric_specs = [
        (f1_r2a, "RNA→ATAC F1", "#2563eb"),
        (f1_a2r, "ATAC→RNA F1", "#0ea5e9"),
        (ari_col, "Leiden ARI", "#7c3aed"),
        (y_col, "Bio Score", "#059669"),
    ]
    present = [sp for sp in metric_specs if sp[0] in wnn_df.columns]
    w = 0.78 / max(1, len(present))
    for k, (col_name, lbl, color) in enumerate(present):
        vals = [float(wnn_df.loc[m, col_name]) for m, _ in flagships]
        offset = (k - 0.5 * (len(present) - 1)) * w
        ax2.bar(x_pos + offset, vals, width=w, color=color, label=lbl, alpha=0.9)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([lbl.replace(": ", ":\n") for _, lbl in flagships], fontsize=8.0)
    ax2.set_ylabel("Score ↑")
    ax2.set_title("B. Flagship Performance on Unbiased Paired WNN Clusters")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(
        loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2, fontsize=7.5
    )

    return _fig_to_data_uri(fig, save_path=save_path)


def _render_scib_minmax_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    setup1_summary: pd.DataFrame | None,
    setup2_summary: pd.DataFrame | None,
    *,
    save_path: Path | None = None,
) -> str | None:
    """Render scIB min-max normalized ranking chart (`0.6*Bio_MM + 0.4*Mix_MM`) with raw refs."""
    _, figure_cls, canvas_cls, _ = mpl_tools

    panels: list[tuple[str, pd.DataFrame, str, str, str, str]] = []
    if (
        setup1_summary is not None
        and "scib_overall_minmax_mean" in setup1_summary.columns
        and "bio_score_minmax_mean" in setup1_summary.columns
        and "mixing_score_minmax_mean" in setup1_summary.columns
    ):
        panels.append(
            (
                "Setup 1 (Per-Sample Mean) — scIB Min-Max Ranking",
                setup1_summary,
                "bio_score_minmax_mean",
                "mixing_score_minmax_mean",
                "scib_overall_minmax_mean",
                "scib_overall_mean",
            )
        )
    if setup2_summary is not None:
        if (
            "scib_overall_batch_minmax" in setup2_summary.columns
            and "bio_score_minmax" in setup2_summary.columns
            and "batch_mixing_score_minmax" in setup2_summary.columns
        ):
            panels.append(
                (
                    "Setup 2 (2S Independent Batches) — scIB Min-Max Ranking",
                    setup2_summary,
                    "bio_score_minmax",
                    "batch_mixing_score_minmax",
                    "scib_overall_batch_minmax",
                    "scib_overall_batch",
                )
            )
        elif (
            "scib_overall_minmax" in setup2_summary.columns
            and "bio_score_minmax" in setup2_summary.columns
            and "mixing_score_minmax" in setup2_summary.columns
        ):
            panels.append(
                (
                    "Setup 2 (Modality) — scIB Min-Max Ranking",
                    setup2_summary,
                    "bio_score_minmax",
                    "mixing_score_minmax",
                    "scib_overall_minmax",
                    "scib_overall",
                )
            )

    if not panels:
        return None

    n_panels = len(panels)
    max_rows = max(len(p[1]) for p in panels)
    fig_h = max(4.2, 0.34 * max_rows + 1.4)
    fig = figure_cls(figsize=(6.8 * n_panels, fig_h), constrained_layout=True)
    canvas_cls(fig)
    axes = [fig.add_subplot(1, n_panels, idx + 1) for idx in range(n_panels)]

    for ax, (panel_title, df_src, bio_col, mix_col, tot_col, raw_col) in zip(
        axes, panels, strict=True
    ):
        valid_df = df_src.dropna(subset=[tot_col]).sort_values(tot_col, ascending=True)
        if len(valid_df) == 0:
            ax.set_axis_off()
            continue
        y_pos = np.arange(len(valid_df))
        bio_part = 0.6 * pd.to_numeric(valid_df[bio_col], errors="coerce").to_numpy(dtype=float)
        mix_part = 0.4 * pd.to_numeric(valid_df[mix_col], errors="coerce").to_numpy(dtype=float)
        tot_vals = pd.to_numeric(valid_df[tot_col], errors="coerce").to_numpy(dtype=float)
        raw_vals = (
            pd.to_numeric(valid_df[raw_col], errors="coerce").to_numpy(dtype=float)
            if raw_col in valid_df.columns
            else np.full(len(valid_df), np.nan)
        )

        ax.barh(y_pos, bio_part, color="#059669", alpha=0.88, height=0.68, label="0.6 × Bio (MM)")
        ax.barh(
            y_pos,
            mix_part,
            left=bio_part,
            color="#d97706",
            alpha=0.88,
            height=0.68,
            label="0.4 × Mix (MM)",
        )
        for yi, tv, rv in zip(y_pos, tot_vals, raw_vals, strict=True):
            lbl = f" {tv:.3f} (raw {rv:.3f})" if np.isfinite(rv) else f" {tv:.3f}"
            ax.text(float(tv), float(yi), lbl, va="center", ha="left", fontsize=7.6, color="#0f172a")

        ax.set_yticks(y_pos)
        ax.set_yticklabels([str(m) for m in valid_df.index], fontsize=8.0)
        ax.set_xlim(0.0, max(1.26, float(np.nanmax(tot_vals)) + 0.30))
        ax.set_xlabel("scIB Min-Max Overall Score (0.6·Bio_MM + 0.4·Mix_MM) ↑")
        ax.set_title(panel_title, fontsize=10.5)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.legend(
            loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.6
        )

    return _fig_to_data_uri(fig, save_path=save_path)


def _render_umap_grid(
    mpl_tools: tuple[Any, Any, Any, Any],
    results_dict: dict[str, DisjointIntegrationResult],
    summary_df: pd.DataFrame,
    *,
    rna_obs: pd.DataFrame | None,
    atac_obs: pd.DataFrame | None,
    sample_key: str | None,
    cell_type_key: str | None,
    wnn_cluster_key: str | None = None,
    gold_standard_wnn: PairedWNNGoldStandard | None = None,
    wnn_summary_df: pd.DataFrame | None = None,
    max_cells: int = 8000,
    seed: int = 42,
    save_path: Path | None = None,
) -> str | None:
    """Render a multi-row UMAP grid (Modality, Sample, Cell Type, Paired WNN) across flagships.

    When `gold_standard_wnn` is provided and aligned to the plotted cells, prepends Column 0
    (`★ Gold Standard (Paired WNN)`) framed in amber/gold so viewers can directly separate real
    biological subpopulations from cross-modal integration artifacts.
    """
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

    # Check whether the Paired WNN Gold Standard covers the exact canonical RNA + ATAC cells.
    has_gold_col = False
    gold_coords_full: np.ndarray | None = None
    if gold_standard_wnn is not None:
        gs_r_set = set(gold_standard_wnn.rna_cell_names)
        gs_a_set = set(gold_standard_wnn.atac_cell_names)
        if set(canon_rna_names).issubset(gs_r_set) and set(canon_atac_names).issubset(gs_a_set):
            gs_all_names = list(gold_standard_wnn.rna_cell_names) + list(
                gold_standard_wnn.atac_cell_names
            )
            gs_name_to_idx = {name: i for i, name in enumerate(gs_all_names)}
            canon_order = canon_rna_names + canon_atac_names
            gs_perm = [gs_name_to_idx[name] for name in canon_order]
            if gold_standard_wnn.umap_coords is not None and gold_standard_wnn.umap_coords.shape[
                0
            ] == len(gs_all_names):
                gold_coords_full = gold_standard_wnn.umap_coords[gs_perm].astype(np.float32)
                has_gold_col = True
            else:
                gs_emb_all = np.vstack([gold_standard_wnn.emb_rna, gold_standard_wnn.emb_atac])[
                    gs_perm
                ].astype(np.float32)
                gold_coords_full = gs_emb_all
                has_gold_col = True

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

    all_wnn: np.ndarray | None = None
    if (
        wnn_cluster_key is not None
        and wnn_cluster_key != cell_type_key
        and rna_obs is not None
        and atac_obs is not None
        and wnn_cluster_key in rna_obs.columns
        and wnn_cluster_key in atac_obs.columns
    ):
        wnn_vec = np.concatenate(
            [
                rna_obs.loc[canon_rna_names, wnn_cluster_key]
                .astype(object)
                .fillna("Unlabeled")
                .astype(str)
                .to_numpy(),
                atac_obs.loc[canon_atac_names, wnn_cluster_key]
                .astype(object)
                .fillna("Unlabeled")
                .astype(str)
                .to_numpy(),
            ]
        )[keep_idx]
        if len(np.unique(wnn_vec)) >= 2:
            all_wnn = wnn_vec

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
    if all_wnn is not None:
        wnn_unique = sorted(np.unique(all_wnn).tolist())
        wnn_colors = {c: _rgba_to_hex(cmap_tab(i % 20)) for i, c in enumerate(wnn_unique)}
        row_specs.append(("By Paired WNN", all_wnn, wnn_colors, wnn_unique))

    col_entries: list[tuple[str, str, bool]] = []
    if has_gold_col:
        col_entries.append(("__GOLD_WNN__", "★ Gold Std (Paired WNN)", True))
    for m_key, m_lbl in flagships:
        col_entries.append((m_key, m_lbl, False))

    n_rows = len(row_specs)
    n_cols = len(col_entries)
    fig = figure_cls(figsize=(2.85 * n_cols, 2.75 * n_rows))
    canvas_cls(fig)
    axes = fig.subplots(
        n_rows,
        n_cols,
        gridspec_kw={"wspace": 0.14, "hspace": 0.30},
        squeeze=False,
    )

    n_neighbors = min(20, max(5, len(keep_idx) // 10))
    for col_idx, (m_key, m_lbl, is_gold) in enumerate(col_entries):
        if is_gold and gold_standard_wnn is not None and gold_coords_full is not None:
            if gold_standard_wnn.umap_coords is not None and gold_coords_full.shape[1] == 2:
                coords = gold_coords_full[keep_idx]
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    reducer = umap_mod.UMAP(
                        n_neighbors=n_neighbors,
                        min_dist=0.35,
                        metric="cosine",
                        random_state=seed,
                    )
                    coords = np.asarray(
                        reducer.fit_transform(gold_coords_full[keep_idx]), dtype=np.float32
                    )
            row_stats_ct = pd.Series(gold_standard_wnn.metrics_cell_type, dtype=float)
            row_stats_wnn = pd.Series(gold_standard_wnn.metrics_wnn, dtype=float)
            row_stats = row_stats_ct if len(row_stats_ct) > 0 else row_stats_wnn
        else:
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

            row_stats = (
                summary_df.loc[m_key] if m_key in summary_df.index else pd.Series(dtype=float)
            )
            row_stats_wnn = (
                wnn_summary_df.loc[m_key]
                if wnn_summary_df is not None and m_key in wnn_summary_df.index
                else pd.Series(dtype=float)
            )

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
                    color="#b45309" if is_gold else "#0f172a",
                )
            elif row_lbl == "By Cell Type" and "bio_score" in row_stats:
                ax.set_title(
                    f"Bio={_fmt_num(row_stats.get('bio_score'), 3)} | "
                    f"F1={_fmt_num(row_stats.get('lt_f1_rna2atac'), 2)}/"
                    f"{_fmt_num(row_stats.get('lt_f1_atac2rna'), 2)}",
                    fontsize=7.6,
                    color="#92400e" if is_gold else "#334155",
                    fontweight="normal",
                )
            elif row_lbl == "By Paired WNN":
                w_bio = row_stats_wnn.get("bio_score", row_stats_wnn.get("bio_score_mean"))
                w_f1r = row_stats_wnn.get(
                    "lt_f1_rna2atac", row_stats_wnn.get("lt_f1_rna2atac_mean")
                )
                w_f1a = row_stats_wnn.get(
                    "lt_f1_atac2rna", row_stats_wnn.get("lt_f1_atac2rna_mean")
                )
                if w_bio is not None and np.isfinite(float(w_bio)):
                    ax.set_title(
                        f"WNN Bio={_fmt_num(w_bio, 3)} | "
                        f"F1={_fmt_num(w_f1r, 2)}/{_fmt_num(w_f1a, 2)}",
                        fontsize=7.6,
                        color="#92400e" if is_gold else "#334155",
                        fontweight="normal",
                    )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color("#f59e0b" if is_gold else "#e2e8f0")
                sp.set_linewidth(1.8 if is_gold else 0.8)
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

    return _fig_to_data_uri(fig, dpi=200, save_path=save_path)


def _rgba_to_hex(rgba: tuple[float, ...]) -> str:
    r, g, b = (int(round(255 * float(c))) for c in rgba[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _render_open_ccre_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    open_res: Any,
    *,
    save_path: Path | None = None,
) -> str:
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
    return _fig_to_data_uri(fig, save_path=save_path)


def _render_open_ccre_ct_specificity_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    open_res: Any,
    *,
    save_path: Path | None = None,
) -> str | None:
    """Render N×N cross-cell-type AUROC heatmap + matched-budget Fold Enrichment bars."""
    mat = getattr(open_res, "cross_ct_auroc_matrix", None)
    ov_df = getattr(open_res, "overall_table", None)
    has_mat = isinstance(mat, pd.DataFrame) and mat.shape[0] >= 2 and mat.shape[1] >= 2
    has_enr = (
        isinstance(ov_df, pd.DataFrame)
        and "fold_enrichment_at_n" in ov_df.columns
        and len(ov_df) >= 1
    )
    if not has_mat and not has_enr:
        return None

    _, figure_cls, canvas_cls, _ = mpl_tools
    if has_mat and has_enr:
        fig = figure_cls(figsize=(12.4, 4.6))
        canvas_cls(fig)
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.34, "width_ratios": [1.18, 1.0]})
    else:
        fig = figure_cls(figsize=(6.8, 4.5))
        canvas_cls(fig)
        ax_only = fig.subplots(1, 1)
        ax1 = ax_only if has_mat else None
        ax2 = ax_only if has_enr else None

    if has_mat and ax1 is not None:
        assert isinstance(mat, pd.DataFrame)
        arr = mat.to_numpy(dtype=np.float64)
        vmin = float(np.nanmin(arr)) if np.any(np.isfinite(arr)) else 0.25
        vmax = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else 0.90
        vmin = min(vmin, 0.35)
        vmax = max(vmax, 0.75)
        im = ax1.imshow(arr, cmap="RdYlBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        n_r, n_c = arr.shape
        ax1.set_xticks(np.arange(n_c))
        ax1.set_yticks(np.arange(n_r))
        ax1.set_xticklabels([str(c) for c in mat.columns], rotation=35, ha="right", fontsize=7.6)
        ax1.set_yticklabels([str(r) for r in mat.index], fontsize=7.8)
        ax1.set_xlabel("Predicted Cell Type (AG2)")
        ax1.set_ylabel("Measured Differential ATAC Cell Type")
        ax1.set_title("A. Cross-Cell-Type Differential Openness AUROC")
        if n_r <= 12 and n_c <= 12:
            mid_v = 0.5 * (vmin + vmax)
            for r_i in range(n_r):
                for c_i in range(n_c):
                    v = arr[r_i, c_i]
                    if not np.isfinite(v):
                        continue
                    txt_col = "white" if abs(v - mid_v) > 0.28 * (vmax - vmin) else "#0f172a"
                    ax1.text(
                        c_i,
                        r_i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7.0 if n_r <= 9 else 6.0,
                        fontweight="bold" if r_i == c_i else "normal",
                        color=txt_col,
                    )
        fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03, label="AUROC")

    if has_enr and ax2 is not None:
        assert isinstance(ov_df, pd.DataFrame)
        sub_ov = ov_df[pd.to_numeric(ov_df["fold_enrichment_at_n"], errors="coerce").notna()].copy()
        if len(sub_ov) > 0:
            sub_ov = sub_ov.iloc[:10]
            y_pos = np.arange(len(sub_ov))
            fe_vals = pd.to_numeric(sub_ov["fold_enrichment_at_n"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            prec_vals = (
                pd.to_numeric(sub_ov["precision_at_n"], errors="coerce").to_numpy(dtype=np.float64)
                if "precision_at_n" in sub_ov.columns
                else np.full(len(sub_ov), np.nan)
            )
            bar_cols = [
                "#0f172a" if str(idx) == "all" else ("#059669" if str(idx) == "PLS" else "#2563eb")
                for idx in sub_ov.index
            ]
            ax2.barh(y_pos, fe_vals, color=bar_cols, height=0.62, alpha=0.90)
            ax2.axvline(1.0, color="#94a3b8", ls="--", lw=1.1, label="Random (1.0×)")
            max_fe = float(np.nanmax(fe_vals)) if len(fe_vals) else 2.0
            for yi, fe, pr in zip(y_pos, fe_vals, prec_vals, strict=True):
                pr_txt = f" (Prec@N={100.0 * pr:.1f}%)" if np.isfinite(pr) else ""
                ax2.text(
                    fe + 0.03 * max_fe,
                    yi,
                    f"{fe:.2f}×{pr_txt}",
                    va="center",
                    fontsize=7.8,
                    color="#1e293b",
                )
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels([str(i) for i in sub_ov.index], fontsize=8.3)
            ax2.invert_yaxis()
            ax2.set_xlim(0, max(2.0, max_fe * 1.48))
            ax2.set_xlabel("Matched-Budget Top-N Fold Enrichment ↑")
            ax2.set_title(
                "B. Matched-Budget Enrichment by cCRE Class"
                if has_mat
                else "Matched-Budget Enrichment by cCRE Class"
            )
            ax2.grid(axis="x", linestyle=":", alpha=0.45)
            ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    return _fig_to_data_uri(fig, save_path=save_path)


def _render_ablations_k_and_weights_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    k_df: pd.DataFrame | None,
    w_df: pd.DataFrame | None,
    *,
    save_path: Path | None = None,
) -> str | None:
    """Render Metacell-K sweep and Soft-Weight Propagation ablation panels."""
    has_k = k_df is not None and len(k_df) >= 2
    has_w = w_df is not None and len(w_df) >= 2
    if not has_k and not has_w:
        return None

    _, figure_cls, canvas_cls, _ = mpl_tools
    fig = figure_cls(figsize=(12.2, 4.3))
    canvas_cls(fig)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.30})

    if has_k and k_df is not None:
        ks = [int(k) for k in k_df.index.tolist()]
        for col, lbl, color, marker in (
            ("ag2_direct_foscttm", "AG2 Direct", "#2563eb", "o"),
            ("ag2_mnn_foscttm", "AG2 + MNN", "#0ea5e9", "^"),
            ("hybrid_foscttm", "Hybrid (AG2 + GA)", "#059669", "s"),
        ):
            if col in k_df.columns:
                vals = pd.to_numeric(k_df[col], errors="coerce").to_numpy(dtype=np.float64)
                ax1.plot(ks, vals, marker=marker, color=color, lw=2.0, markersize=6.5, label=lbl)
        ax1.set_xticks(ks)
        ax1.set_xlabel("Metacells per Sample (K)")
        ax1.set_ylabel("FOSCTTM ↓ (lower is better)")
        ax1.set_title("A. Metacell Granularity (K) Sweep")
        ax1.grid(linestyle=":", alpha=0.45)
        ax1.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.8)
    elif has_w and w_df is not None:
        x_w = np.arange(len(w_df))
        methods_w = [str(m) for m in w_df.index.tolist()]
        bar_specs = [
            ("ag2_direct_foscttm", "AG2 Direct FOSCTTM ↓", "#2563eb"),
            ("ag2_mnn_foscttm", "AG2+MNN FOSCTTM ↓", "#0ea5e9"),
            ("hybrid_foscttm", "Hybrid FOSCTTM ↓", "#059669"),
        ]
        present_b = [sp for sp in bar_specs if sp[0] in w_df.columns]
        bw = 0.76 / max(1, len(present_b))
        for i, (col, lbl, color) in enumerate(present_b):
            vals = pd.to_numeric(w_df[col], errors="coerce").to_numpy(dtype=np.float64)
            ax1.bar(
                x_w + (i - 0.5 * (len(present_b) - 1)) * bw,
                vals,
                width=bw,
                color=color,
                label=lbl,
                alpha=0.90,
            )
        ax1.set_xticks(x_w)
        ax1.set_xticklabels(methods_w, fontsize=8.3)
        ax1.set_ylabel("FOSCTTM ↓ (lower is better)")
        ax1.set_title("A. Soft-Weight Propagation — FOSCTTM")
        ax1.grid(axis="y", linestyle=":", alpha=0.45)
        ax1.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.6)

    if has_w and w_df is not None:
        x_w = np.arange(len(w_df))
        methods_w = [str(m) for m in w_df.index.tolist()]
        dist_specs = [
            ("ag2_direct_chord_dist", "Overall Pair Chord Dist ↓", "#7c3aed"),
            ("ag2_direct_within_ct_dist", "Within-CT Chord Dist ↓", "#059669"),
            ("ag2_direct_foscttm", "AG2 Direct FOSCTTM ↓", "#2563eb"),
        ]
        present_d = [sp for sp in dist_specs if sp[0] in w_df.columns]
        bw = 0.76 / max(1, len(present_d))
        for i, (col, lbl, color) in enumerate(present_d):
            vals = pd.to_numeric(w_df[col], errors="coerce").to_numpy(dtype=np.float64)
            ax2.bar(
                x_w + (i - 0.5 * (len(present_d) - 1)) * bw,
                vals,
                width=bw,
                color=color,
                label=lbl,
                alpha=0.90,
            )
        ax2.set_xticks(x_w)
        ax2.set_xticklabels(methods_w, fontsize=8.3)
        ax2.set_ylabel("Distance / FOSCTTM ↓ (lower is better)")
        ax2.set_title("B. Soft-Weight Propagation Ablation (0 Extra API Calls)")
        ax2.grid(axis="y", linestyle=":", alpha=0.45)
        ax2.legend(loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", fontsize=7.5)
    else:
        ax2.axis("off")

    return _fig_to_data_uri(fig, save_path=save_path)


def _render_denoising_ablation_figure(
    mpl_tools: tuple[Any, Any, Any, Any],
    den_df: pd.DataFrame | None,
    *,
    save_path: Path | None = None,
) -> str | None:
    """Render 2-panel ATAC w-kNN Denoising Ablation figure (FOSCTTM + Chord Dist / LT Acc)."""
    if den_df is None or len(den_df) < 2:
        return None

    _, figure_cls, canvas_cls, _ = mpl_tools
    fig = figure_cls(figsize=(12.2, 4.3))
    canvas_cls(fig)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"wspace": 0.32})

    x_pos = np.arange(len(den_df))
    cond_labels = [str(c).replace("_", "\n") for c in den_df.index.tolist()]
    foscttm_specs = [
        ("ag2_direct_foscttm", "AG2 Direct", "#2563eb"),
        ("ag2_mnn_foscttm", "AG2 + MNN", "#0ea5e9"),
        ("ga_mnn_foscttm", "GA + MNN", "#94a3b8"),
        ("hybrid_foscttm", "Hybrid (AG2+GA)", "#059669"),
    ]
    present_f = [sp for sp in foscttm_specs if sp[0] in den_df.columns]
    bw = 0.78 / max(1, len(present_f))
    for i, (col, lbl, color) in enumerate(present_f):
        vals = pd.to_numeric(den_df[col], errors="coerce").to_numpy(dtype=np.float64)
        ax1.bar(
            x_pos + (i - 0.5 * (len(present_f) - 1)) * bw,
            vals,
            width=bw,
            color=color,
            label=lbl,
            alpha=0.90,
        )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(cond_labels, fontsize=7.8)
    ax1.set_ylabel("FOSCTTM ↓ (lower is better)")
    ax1.set_title("A. ATAC Denoising Impact on Cross-Modal FOSCTTM")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(
        loc="best", frameon=True, facecolor="white", edgecolor="#e2e8f0", ncol=2, fontsize=7.4
    )

    # Panel B: Median Pair Chord Distance (↓) and optional RNA->ATAC Label Transfer Accuracy (↑).
    if "ag2_direct_chord_dist" in den_df.columns:
        chord_v = pd.to_numeric(den_df["ag2_direct_chord_dist"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        l1 = ax2.plot(
            x_pos,
            chord_v,
            marker="o",
            color="#dc2626",
            lw=2.1,
            markersize=6.5,
            label="AG2 Direct Chord Dist ↓",
        )
        ax2.set_ylabel("Median Pair Chord Dist ↓", color="#dc2626")
        ax2.tick_params(axis="y", labelcolor="#dc2626")
    else:
        l1 = []

    l2 = []
    if "ag2_direct_lt_acc" in den_df.columns and den_df["ag2_direct_lt_acc"].notna().any():
        ax2_r = ax2.twinx()
        lt_v = pd.to_numeric(den_df["ag2_direct_lt_acc"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        l2 = ax2_r.plot(
            x_pos,
            100.0 * lt_v,
            marker="s",
            color="#059669",
            lw=2.1,
            markersize=6.2,
            ls="--",
            label="RNA→ATAC Label Acc (%) ↑",
        )
        ax2_r.set_ylabel("Label Transfer Accuracy (%) ↑", color="#059669")
        ax2_r.tick_params(axis="y", labelcolor="#059669")
        ax2_r.spines["top"].set_visible(False)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cond_labels, fontsize=7.8)
    ax2.set_title("B. Denoising Effect on Alignment Tightness & Accuracy")
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    all_lines = l1 + l2
    if all_lines:
        ax2.legend(
            all_lines,
            [ln.get_label() for ln in all_lines],
            loc="best",
            frameon=True,
            facecolor="white",
            edgecolor="#e2e8f0",
            fontsize=7.6,
        )

    return _fig_to_data_uri(fig, save_path=save_path)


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
    figures_dir: str | Path | None = None,
    seed: int = 42,
) -> Path:
    """Generate a self-contained HTML web report from a `MultiomeBenchmarkResult`.

    Works for both single-sample and multi-sample runs (Setup 1 per-sample, Setup 2
    all-independent `2S` batches, labeled or label-free, unbiased Paired WNN cluster evaluation,
    optional open-vs-closed ENCODE cCRE recovery, and optional pipeline design ablations).
    All charts are embedded as base64 PNG data URIs with zero external assets, and when
    `figures_dir` is provided, every slide-ready PNG is also saved standalone under `figures_dir`
    and recorded in `report.figure_paths`.

    Args:
        report: Completed `MultiomeBenchmarkResult` from `run_multiome_benchmark`.
        output_path: Destination `.html` file path.
        title: Optional custom page title (defaults to an informative auto-generated title).
        include_umaps: Render joint UMAP grids when `umap-learn` is available.
        max_umap_cells: Maximum cells subsampled for UMAP rendering on large cohorts.
        figures_dir: Optional directory where standalone 220-DPI PNG slide figures are saved.
        seed: Random seed for UMAP subsampling and layout.

    Returns:
        Resolved `Path` to the written `.html` report.
    """
    mpl_tools = _import_matplotlib_tools()
    cfg = report.config
    meta = report.metadata
    n_samples = len(report.samples)
    is_multi = n_samples >= 2
    fig_dir_path = Path(figures_dir) if figures_dir is not None else None

    def _target_png(filename: str) -> Path | None:
        return (fig_dir_path / filename) if fig_dir_path is not None else None

    def _record_fig(key: str, uri: str | None, target: Path | None) -> str | None:
        if uri is not None and target is not None and target.exists():
            report.figure_paths[key] = target
        return uri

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
    fig_ds_uri: str | None = None
    fig_s1_uri: str | None = None
    fig_s2_uri: str | None = None
    fig_mm_uri: str | None = None
    fig_wnn_uri: str | None = None
    fig_umap_uri: str | None = None
    fig_open_uri: str | None = None
    fig_open_ct_uri: str | None = None
    fig_abl_kw_uri: str | None = None
    fig_abl_den_uri: str | None = None
    umap_caption = ""
    active_ct_key = meta.get("active_cell_type_key", cfg.cell_type_key)
    ct_source = str(meta.get("cell_type_source", "provided" if active_ct_key else "none"))

    if mpl_tools is not None:
        matplotlib_mod = mpl_tools[0]
        with matplotlib_mod.rc_context(_REPORT_RC_PARAMS):
            if report.dataset_summary is not None:
                try:
                    t_ds = _target_png("fig_dataset_overview.png")
                    fig_ds_uri = _record_fig(
                        "dataset_overview",
                        _render_dataset_overview_figure(mpl_tools, report, save_path=t_ds),
                        t_ds,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping dataset overview figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.setup1_summary is not None and report.setup1_per_sample is not None:
                try:
                    t_s1 = _target_png("fig_setup1_pareto.png")
                    fig_s1_uri = _record_fig(
                        "setup1_pareto",
                        _render_setup1_figure(
                            mpl_tools,
                            report.setup1_summary,
                            report.setup1_per_sample,
                            n_samples,
                            save_path=t_s1,
                        ),
                        t_s1,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping Setup 1 figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.setup2_summary is not None:
                try:
                    t_s2 = _target_png("fig_setup2_pareto.png")
                    fig_s2_uri = _record_fig(
                        "setup2_pareto",
                        _render_setup2_figure(
                            mpl_tools,
                            report.setup2_summary,
                            report.setup1_summary,
                            save_path=t_s2,
                        ),
                        t_s2,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping Setup 2 figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.setup1_summary is not None or report.setup2_summary is not None:
                try:
                    t_mm = _target_png("fig_scib_minmax_ranking.png")
                    mm_uri = _render_scib_minmax_figure(
                        mpl_tools,
                        report.setup1_summary,
                        report.setup2_summary,
                        save_path=t_mm,
                    )
                    if mm_uri is not None:
                        fig_mm_uri = _record_fig("scib_minmax_ranking", mm_uri, t_mm)
                except Exception as exc:
                    warnings.warn(
                        f"Skipping scIB min-max ranking figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            wnn_plot_df = (
                report.setup2_wnn_summary
                if report.setup2_wnn_summary is not None
                else report.setup1_wnn_summary
            )
            if wnn_plot_df is not None:
                try:
                    t_wnn = _target_png("fig_disjoint_wnn_pareto.png")
                    fig_wnn_uri = _record_fig(
                        "disjoint_wnn_pareto",
                        _render_wnn_pareto_figure(
                            mpl_tools,
                            wnn_plot_df,
                            is_setup2=(report.setup2_wnn_summary is not None),
                            gold_standard_wnn=report.gold_standard_wnn,
                            save_path=t_wnn,
                        ),
                        t_wnn,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping Paired WNN Pareto figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if include_umaps:
                wnn_col_key = meta.get("wnn_cluster_key")
                try:
                    t_umap = _target_png("fig_disjoint_umaps.png")
                    if report.setup2_results and report.setup2_summary is not None:
                        fig_umap_uri = _record_fig(
                            "disjoint_umaps",
                            _render_umap_grid(
                                mpl_tools,
                                report.setup2_results,
                                report.setup2_summary,
                                rna_obs=report.rna_obs_eval,
                                atac_obs=report.atac_obs_eval,
                                sample_key=cfg.sample_key,
                                cell_type_key=active_ct_key,
                                wnn_cluster_key=wnn_col_key,
                                gold_standard_wnn=report.gold_standard_wnn,
                                wnn_summary_df=report.setup2_wnn_summary,
                                max_cells=max_umap_cells,
                                seed=seed,
                                save_path=t_umap,
                            ),
                            t_umap,
                        )
                        umap_caption = (
                            f"Joint UMAP embeddings across all {2 * n_samples} independent "
                            "sample×modality batches (Setup 2) alongside the Paired Multiome WNN "
                            "Gold Standard (Column 1, amber border), colored by modality, "
                            "sample/donor, cell type, and unbiased paired WNN clusters."
                            if active_ct_key
                            else f"Joint UMAP embeddings across all {2 * n_samples} independent "
                            "sample×modality batches (Setup 2) alongside the Paired Multiome WNN "
                            "Gold Standard (Column 1, amber border), colored by modality, "
                            "sample/donor, and unbiased paired WNN clusters."
                        )
                    elif report.setup1_results and report.setup1_per_sample is not None:
                        first_sample = report.samples[0]
                        s_results = report.setup1_results.get(first_sample, {})
                        s_table = report.setup1_per_sample[
                            report.setup1_per_sample["sample"].astype(str) == first_sample
                        ].set_index("method")
                        s_wnn_table = (
                            report.setup1_wnn_per_sample[
                                report.setup1_wnn_per_sample["sample"].astype(str) == first_sample
                            ].set_index("method")
                            if report.setup1_wnn_per_sample is not None
                            else report.setup1_wnn_summary
                        )
                        if s_results:
                            fig_umap_uri = _record_fig(
                                "disjoint_umaps",
                                _render_umap_grid(
                                    mpl_tools,
                                    s_results,
                                    s_table,
                                    rna_obs=report.rna_obs_eval,
                                    atac_obs=report.atac_obs_eval,
                                    sample_key=None,
                                    cell_type_key=active_ct_key,
                                    wnn_cluster_key=wnn_col_key,
                                    gold_standard_wnn=report.gold_standard_wnn,
                                    wnn_summary_df=s_wnn_table,
                                    max_cells=max_umap_cells,
                                    seed=seed,
                                    save_path=t_umap,
                                ),
                                t_umap,
                            )
                            umap_caption = (
                                f"Joint UMAP embeddings for sample `{first_sample}` (Setup 1) "
                                "alongside the Paired Multiome WNN Gold Standard (Column 1, amber "
                                "border), colored by modality, cell type, and unbiased paired WNN clusters."
                                if active_ct_key
                                else f"Joint UMAP embeddings for sample `{first_sample}` (Setup 1) "
                                "alongside the Paired Multiome WNN Gold Standard (Column 1, amber "
                                "border), colored by modality and unbiased paired WNN clusters."
                            )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping UMAP figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.open_ccre_recovery is not None:
                try:
                    t_open = _target_png("fig_open_ccre_roc_pr.png")
                    fig_open_uri = _record_fig(
                        "open_ccre_roc_pr",
                        _render_open_ccre_figure(
                            mpl_tools, report.open_ccre_recovery, save_path=t_open
                        ),
                        t_open,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping open-cCRE figure due to plotting error ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
                try:
                    t_open_ct = _target_png("fig_open_ccre_ct_specificity.png")
                    fig_open_ct_uri = _record_fig(
                        "open_ccre_ct_specificity",
                        _render_open_ccre_ct_specificity_figure(
                            mpl_tools, report.open_ccre_recovery, save_path=t_open_ct
                        ),
                        t_open_ct,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping open-cCRE CT-specificity figure due to plotting error "
                        f"({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.ablation_k_sweep is not None or report.ablation_weight_methods is not None:
                try:
                    t_kw = _target_png("fig_ablations_k_and_weights.png")
                    fig_abl_kw_uri = _record_fig(
                        "ablations_k_and_weights",
                        _render_ablations_k_and_weights_figure(
                            mpl_tools,
                            report.ablation_k_sweep,
                            report.ablation_weight_methods,
                            save_path=t_kw,
                        ),
                        t_kw,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping K-sweep/soft-weight ablation figure ({type(exc).__name__}: {exc}).",
                        UserWarning,
                        stacklevel=2,
                    )
            if report.ablation_denoising is not None:
                try:
                    t_den = _target_png("fig_ablation_denoising.png")
                    fig_abl_den_uri = _record_fig(
                        "ablation_denoising",
                        _render_denoising_ablation_figure(
                            mpl_tools, report.ablation_denoising, save_path=t_den
                        ),
                        t_den,
                    )
                except Exception as exc:
                    warnings.warn(
                        f"Skipping denoising ablation figure ({type(exc).__name__}: {exc}).",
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

    ds_fig_html = (
        f'<figure class="chart"><img src="{fig_ds_uri}" alt="Dataset composition and feature overview" />'
        "<figcaption><strong>Dataset Overview.</strong> Cell-type / WNN-cluster composition and sample/scale breakdown.</figcaption></figure>"
        if fig_ds_uri
        else ""
    )
    gs_notice_html = ""
    if report.gold_standard_wnn is not None:
        gs_m_ct = report.gold_standard_wnn.metrics_cell_type
        gs_m_w = report.gold_standard_wnn.metrics_wnn
        parts: list[str] = []
        if gs_m_ct and "scib_overall" in gs_m_ct:
            parts.append(
                f"Provided Labels: scIB={_fmt_num(gs_m_ct.get('scib_overall'), 4)}, "
                f"Bio={_fmt_num(gs_m_ct.get('bio_score'), 4)}, "
                f"iLISI={_fmt_num(gs_m_ct.get('ilisi_norm'), 3)}, "
                f"F1={_fmt_num(gs_m_ct.get('lt_f1_rna2atac'), 3)}/{_fmt_num(gs_m_ct.get('lt_f1_atac2rna'), 3)}"
            )
        if gs_m_w and "scib_overall" in gs_m_w:
            parts.append(
                f"Paired WNN Clusters: scIB={_fmt_num(gs_m_w.get('scib_overall'), 4)}, "
                f"Bio={_fmt_num(gs_m_w.get('bio_score'), 4)}, "
                f"ARI={_fmt_num(gs_m_w.get('leiden_ari'), 3)}, "
                f"F1={_fmt_num(gs_m_w.get('lt_f1_rna2atac'), 3)}/{_fmt_num(gs_m_w.get('lt_f1_atac2rna'), 3)}"
            )
        if parts:
            gs_notice_html = (
                '<div class="callout"><strong>★ Gold Standard Reference (Paired Multiome WNN, '
                f"<code>{html.escape(report.gold_standard_wnn.backend)}</code>):</strong> "
                + " · ".join(parts)
                + "</div>"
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
  {gs_notice_html}
  {ds_fig_html}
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
            ("scib_overall_mean", "scIB Raw ↑", 4, False),
            ("scib_overall_std", "scIB SD", 4, False),
            ("bio_score_minmax_mean", "Bio (MM)", 3, False),
            ("mixing_score_minmax_mean", "Mix (MM)", 3, False),
            ("scib_overall_minmax_mean", "scIB (MM) ↑", 4, False),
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
                ("scib_overall", "scIB Raw", 4, False),
                ("scib_overall_minmax", "scIB (MM)", 4, False),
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
            ("bio_score_minmax", "Bio (MM)", 3, False),
            ("batch_mixing_score_minmax", "Mix_2S (MM)", 3, False),
            ("scib_overall_minmax", "scIB_Mod (MM) ↑", 4, False),
            ("scib_overall_batch_minmax", "scIB_2S (MM) ↑", 4, False),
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
    All {n_samples} RNA halves and {n_samples} ATAC halves are treated as {2 * n_samples} independent batches (per-sample ATAC denoising, {2 * n_samples}-batch Harmony, and batch-aware GLUE). Both raw intrinsic [0, 1] and scIB-style cross-method min-max normalized (<code>MM</code>) summaries are reported.
  </p>
  {s2_table}
  {s2_fig_html}
</section>
"""
        )

    # scIB Min-Max Normalized Ranking Section
    if fig_mm_uri is not None:
        toc_links.append('<a href="#sec-scib-minmax">scIB Min-Max Ranking</a>')
        sections_html.append(
            f"""
<section class="card" id="sec-scib-minmax">
  <h2 class="section-title"><span class="sec-num">M</span>scIB Min-Max Normalized Ranking (Luecken et al. Convention)</h2>
  <p class="section-lead">
    Following standard <code>scib-metrics</code> practice, each component metric (Bio: bidirectional Acc, Macro-F1, ASW_CT, cLISI, NMI; Mixing: iLISI, ASW_Mod/Batch) is min-max scaled to [0, 1] across the benchmarked methods (within each sample for Setup 1, then averaged across samples) before applying <code>0.6 × Bio (MM) + 0.4 × Mix (MM)</code>. Raw intrinsic [0, 1] scIB scores are shown in parentheses for reference.
  </p>
  <figure class="chart">
    <img src="{fig_mm_uri}" alt="scIB min-max normalized ranking across benchmarked methods" />
    <figcaption><strong>scIB Min-Max Normalized Overall Ranking.</strong> Equalizes dynamic range across metrics; excludes the paired multiome WNN reference from min/max bounds.</figcaption>
  </figure>
</section>
"""
        )

    # Optional Section: Unbiased Paired Multiome WNN Cluster-Label Evaluation
    if report.setup1_wnn_summary is not None or report.setup2_wnn_summary is not None:
        toc_links.append('<a href="#sec-wnn">Paired WNN Cluster Eval</a>')
        wnn_k = int(meta.get("n_wnn_clusters", 0))
        wnn_backend = str(meta.get("wnn_cluster_backend", "wnn"))
        wnn_blocks: list[str] = []

        if report.setup1_wnn_summary is not None:
            w1_df = report.setup1_wnn_summary.copy()
            if "scib_overall_mean" in w1_df.columns:
                w1_df = w1_df.sort_values("scib_overall_mean", ascending=False)
            best_w1 = str(w1_df.index[0]) if len(w1_df) > 0 else None
            w1_cols = [
                ("strategy", "Strategy", 0, False),
                ("n_samples", "Samples", 0, False),
                ("lt_acc_rna2atac_mean", "RNA→ATAC Acc", 1, True),
                ("lt_f1_rna2atac_mean", "RNA→ATAC F1", 3, False),
                ("lt_acc_atac2rna_mean", "ATAC→RNA Acc", 1, True),
                ("lt_f1_atac2rna_mean", "ATAC→RNA F1", 3, False),
                ("asw_cell_type_mean", "ASW_WNN", 3, False),
                ("leiden_ari_mean", "ARI", 3, False),
                ("leiden_nmi_mean", "NMI", 3, False),
                ("ilisi_norm_mean", "iLISI", 3, False),
                ("asw_modality_mean", "ASW_Mod", 3, False),
                ("bio_score_mean", "Bio", 3, False),
                ("mixing_score_mean", "Mix", 3, False),
                ("scib_overall_mean", "scIB (WNN) ↑", 4, False),
                ("scib_overall_minmax_mean", "scIB (WNN MM) ↑", 4, False),
            ]
            w1_html = _df_to_html_table(w1_df, columns=w1_cols, highlight_index=best_w1)
            wnn_blocks.append(
                f"<h3>Setup 1 (Per-Sample) — Evaluated on Paired WNN Clusters</h3>{w1_html}"
            )

        if report.setup2_wnn_summary is not None:
            w2_df = report.setup2_wnn_summary.copy()
            sort_w2 = (
                "scib_overall_batch" if "scib_overall_batch" in w2_df.columns else "scib_overall"
            )
            if sort_w2 in w2_df.columns:
                w2_df = w2_df.sort_values(sort_w2, ascending=False)
            best_w2 = str(w2_df.index[0]) if len(w2_df) > 0 else None
            w2_cols = [
                ("strategy", "Strategy", 0, False),
                ("lt_acc_rna2atac", "RNA→ATAC Acc", 1, True),
                ("lt_f1_rna2atac", "RNA→ATAC F1", 3, False),
                ("lt_acc_atac2rna", "ATAC→RNA Acc", 1, True),
                ("lt_f1_atac2rna", "ATAC→RNA F1", 3, False),
                ("asw_cell_type", "ASW_WNN", 3, False),
                ("leiden_ari", "ARI", 3, False),
                ("ilisi_norm", "iLISI_Mod", 3, False),
                ("ilisi_batch_norm", "iLISI_2S", 3, False),
                ("bio_score", "Bio", 3, False),
                ("mixing_score", "Mix", 3, False),
                ("scib_overall", "scIB_Mod (WNN) ↑", 4, False),
                ("scib_overall_batch", "scIB_2S (WNN) ↑", 4, False),
                ("scib_overall_minmax", "scIB_Mod (MM) ↑", 4, False),
                ("scib_overall_batch_minmax", "scIB_2S (MM) ↑", 4, False),
            ]
            w2_html = _df_to_html_table(w2_df, columns=w2_cols, highlight_index=best_w2)
            wnn_blocks.append(
                f"<h3>Setup 2 ({2 * n_samples} Independent Batches) — Evaluated on Paired WNN Clusters</h3>{w2_html}"
            )

        wnn_fig_html = (
            f'<figure class="chart"><img src="{fig_wnn_uri}" alt="Unbiased Paired WNN cluster-label Pareto and flagship comparison" />'
            "<figcaption><strong>Unbiased Paired Multiome WNN Cluster-Label Evaluation.</strong> "
            "Bio conservation vs. modality/batch mixing and flagship F1/ARI comparison scored against paired WNN clusters.</figcaption></figure>"
            if fig_wnn_uri
            else ""
        )

        sections_html.append(
            f"""
<section class="card" id="sec-wnn">
  <h2 class="section-title"><span class="sec-num">W</span>Unbiased Paired Multiome WNN Cluster-Label Evaluation</h2>
  <p class="section-lead">
    Complementing provided annotations, every method's exact integrated embedding is also scored against unbiased Leiden clusters derived from the paired RNA+ATAC multiome gold standard (<code>backend={html.escape(wnn_backend)}</code>, <code>{wnn_k}</code> clusters, <code>resolution={cfg.wnn_cluster_resolution}</code>; never exposed during integration).
  </p>
  {"".join(wnn_blocks)}
  {wnn_fig_html}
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
            "<figcaption><strong>Unbiased Open-vs-Closed ENCODE cCRE Recovery (ROC &amp; PR Curves).</strong></figcaption></figure>"
            if fig_open_uri
            else ""
        )
        per_ct_html = ""
        if (
            report.open_ccre_recovery.per_cell_type_table is not None
            and len(report.open_ccre_recovery.per_cell_type_table) > 0
        ):
            pct_cols = [
                ("n_ct_specific_peaks", "CT-Specific Open", 0, False),
                ("auroc_matched_ct", "Matched CT AUROC ↑", 4, False),
                ("auroc_mismatched_ct_mean", "Mismatched Mean", 4, False),
                ("auprc_matched_ct", "Matched AUPRC ↑", 4, False),
                ("auprc_mismatched_ct_mean", "Mismatched AUPRC", 4, False),
                ("precision_at_n", "Prec@N ↑", 1, True),
                ("fold_enrichment_at_n", "Fold Enr.@N", 2, False),
            ]
            per_ct_html = (
                "<h3>Per-Cell-Type Differential Openness Specificity (Matched vs. Mismatched Negative Control)</h3>"
                + _df_to_html_table(
                    report.open_ccre_recovery.per_cell_type_table,
                    columns=pct_cols,
                    include_index_header="Cell Type",
                )
            )
        open_ct_fig_html = (
            f'<figure class="chart"><img src="{fig_open_ct_uri}" alt="Cross-cell-type differential AUROC heatmap and fold enrichment" />'
            "<figcaption><strong>Cross-Cell-Type Differential Specificity &amp; Matched-Budget Enrichment.</strong> "
            "Diagonal dominance confirms transcriptome-conditioned cell-type specificity rather than constitutive DNA openness.</figcaption></figure>"
            if fig_open_ct_uri
            else ""
        )
        sections_html.append(
            f"""
<section class="card" id="sec-open-ccre">
  <h2 class="section-title"><span class="sec-num">C</span>Unbiased Open-vs-Closed ENCODE cCRE Peak Recovery</h2>
  <p class="section-lead">Evaluation of AG2/Sequoia predictions across unfiltered ENCODE cCREs against called ATAC peaks.</p>
  {ov_html}
  {open_fig_html}
  {per_ct_html}
  {open_ct_fig_html}
</section>
"""
        )

    # Optional Section: Pipeline Design Ablations (Metacell K, Soft Weights, ATAC Denoising)
    if (
        report.ablation_weight_methods is not None
        or report.ablation_denoising is not None
        or report.ablation_k_sweep is not None
    ):
        toc_links.append('<a href="#sec-ablations">Pipeline Ablations</a>')
        abl_blocks: list[str] = []
        abl_cols = [
            ("ag2_direct_foscttm", "AG2 Direct FOSCTTM ↓", 4, False),
            ("ag2_mnn_foscttm", "AG2+MNN FOSCTTM ↓", 4, False),
            ("ga_mnn_foscttm", "GA+MNN FOSCTTM ↓", 4, False),
            ("hybrid_foscttm", "Hybrid FOSCTTM ↓", 4, False),
            ("ag2_direct_chord_dist", "AG2 Chord Dist ↓", 4, False),
            ("ag2_direct_within_ct_dist", "Within-CT Dist ↓", 4, False),
            ("ag2_direct_lt_acc", "RNA→ATAC Acc ↑", 1, True),
        ]
        if report.ablation_k_sweep is not None and len(report.ablation_k_sweep) > 0:
            abl_blocks.append(
                "<h3>Metacell Granularity (K) Sweep</h3>"
                + _df_to_html_table(
                    report.ablation_k_sweep, columns=abl_cols, include_index_header="Target K"
                )
            )
        if report.ablation_weight_methods is not None and len(report.ablation_weight_methods) > 0:
            abl_blocks.append(
                "<h3>Soft-Weight Propagation Ablation (0 Extra API Calls)</h3>"
                + _df_to_html_table(
                    report.ablation_weight_methods,
                    columns=abl_cols,
                    include_index_header="Weight Method",
                )
            )
        if fig_abl_kw_uri:
            abl_blocks.append(
                f'<figure class="chart"><img src="{fig_abl_kw_uri}" alt="Metacell K sweep and soft-weight propagation ablation" />'
                "<figcaption><strong>Metacell Granularity &amp; Soft-Weight Propagation Ablations.</strong></figcaption></figure>"
            )
        if report.ablation_denoising is not None and len(report.ablation_denoising) > 0:
            abl_blocks.append(
                "<h3>ATAC w-kNN Denoising Ablation (0 Extra API Calls)</h3>"
                + _df_to_html_table(
                    report.ablation_denoising,
                    columns=abl_cols,
                    include_index_header="Denoising Condition",
                )
            )
        if fig_abl_den_uri:
            abl_blocks.append(
                f'<figure class="chart"><img src="{fig_abl_den_uri}" alt="ATAC denoising ablation across kernels and diffusion steps" />'
                "<figcaption><strong>ATAC w-kNN Denoising Ablation.</strong></figcaption></figure>"
            )
        sections_html.append(
            f"""
<section class="card" id="sec-ablations">
  <h2 class="section-title"><span class="sec-num">A</span>Pipeline Design Ablations (Paired Half-A Diagnostic)</h2>
  <p class="section-lead">
    Paired Half-A ablation study quantifying the impact of metacell granularity (K), soft-membership weight propagation, and full-genome ATAC w-kNN denoising.
  </p>
  {"".join(abl_blocks)}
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
