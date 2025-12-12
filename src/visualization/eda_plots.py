"""
EDA plotting utilities for Real Estate Investment Advisor.

Each function:
- Accepts a DataFrame (or will load the processed dataset if none provided)
- Returns a matplotlib.figure.Figure object
- Optionally saves the figure to a plots directory under artifacts (defensive)
- Is defensive about missing columns and falls back gracefully
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Safe imports for project context
try:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mtick
    import seaborn as sns  # optional; used if available
    from src.utils.logger import get_logger
    from src.config import settings
    from src.data.load_data import load_processed_data
except Exception:
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import matplotlib.pyplot as plt  # type: ignore
    import matplotlib.ticker as mtick  # type: ignore
    try:
        import seaborn as sns  # type: ignore
    except Exception:
        sns = None  # type: ignore

    from src.utils.logger import get_logger  # type: ignore
    from src.config import settings  # type: ignore
    from src.data.load_data import load_processed_data  # type: ignore

logger = get_logger(__name__)

# Ensure a non-interactive backend for headless runs
try:
    plt.switch_backend("agg")
except Exception:
    pass


def _resolve_plots_dir() -> Path:
    """
    Return a Path for saving plots.

    Strategy:
    - If settings.artifacts has attribute 'plots_dir' and it's Path-like, use it.
    - Else if settings.artifacts has 'base_dir', use base_dir / "plots".
    - Else fall back to project_root / "artifacts" / "plots".
    """
    # Use attribute if present
    art = getattr(settings, "artifacts", None)
    if art is not None:
        # prefer explicit plots_dir
        plots_dir = getattr(art, "plots_dir", None)
        if plots_dir:
            return Path(plots_dir)

        # fallback to base_dir under artifacts
        base = getattr(art, "base_dir", None)
        if base:
            return Path(base) / "plots"

    # final fallback to a sensible default under project root
    project_root = Path(__file__).resolve().parents[2]
    return project_root / "artifacts" / "plots"


def _ensure_plots_dir() -> Path:
    p = _resolve_plots_dir()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save_fig(fig: "plt.Figure", name: str) -> Path:
    plots_dir = _ensure_plots_dir()
    out_path = plots_dir / name
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    logger.info("Saved plot to %s", out_path)
    return out_path


def _load_df_if_none(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None:
        logger.info("No DataFrame provided — loading processed dataset.")
        df = load_processed_data()
    return df


def plot_price_trend_by_city(
    df: Optional[pd.DataFrame] = None,
    city_col: str = "City",
    price_col: str = "Price_in_Lakhs",
    top_n: int = 10,
    save: bool = False,
) -> Optional["plt.Figure"]:
    df = _load_df_if_none(df)

    if city_col not in df.columns or price_col not in df.columns:
        logger.warning("plot_price_trend_by_city: Missing columns %s or %s", city_col, price_col)
        return None

    agg = df.groupby(city_col)[price_col].median().sort_values(ascending=False)
    top_cities = agg.head(top_n).index.tolist()

    df_top = df[df[city_col].isin(top_cities)].copy()
    median_by_city = df_top.groupby(city_col)[price_col].median().loc[top_cities]

    fig, ax = plt.subplots(figsize=(max(6, top_n * 0.6), 5))
    bars = ax.barh(median_by_city.index[::-1], median_by_city.values[::-1])
    ax.set_xlabel(f"Median {price_col}")
    ax.set_title(f"Median {price_col} by City (top {top_n})")
    ax.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))

    for bar in bars:
        w = bar.get_width()
        ax.text(w + (0.01 * w if w != 0 else 0.1), bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center")

    fig.tight_layout()

    if save:
        _save_fig(fig, f"price_trend_by_city_top{top_n}.png")
    return fig


def plot_area_vs_return_scatter(
    df: Optional[pd.DataFrame] = None,
    price_col: str = "Price_in_Lakhs",
    area_col: str = "Size_in_SqFt",
    return_col: str = "Annual_Growth_Rate",
    color_by: Optional[str] = None,
    save: bool = False,
) -> Optional["plt.Figure"]:
    df = _load_df_if_none(df)

    if area_col not in df.columns or price_col not in df.columns:
        logger.warning("plot_area_vs_return_scatter: Missing %s or %s", area_col, price_col)
        return None

    fig, ax = plt.subplots(figsize=(8, 6))
    x = df[area_col]
    y = df[price_col]

    if return_col in df.columns:
        sizes = (np.abs(df[return_col].fillna(0)) + 0.01) * 200
    else:
        sizes = 40

    if color_by and color_by in df.columns:
        if sns is not None:
            sns.scatterplot(data=df, x=area_col, y=price_col, hue=color_by, size=sizes if isinstance(sizes, (list, np.ndarray)) else None, ax=ax, palette="tab10", legend="brief")
        else:
            ax.scatter(x, y, s=sizes, alpha=0.7)
    else:
        ax.scatter(x, y, s=sizes, alpha=0.6)

    ax.set_xlabel(area_col)
    ax.set_ylabel(price_col)
    ax.set_title(f"{price_col} vs {area_col}")
    ax.grid(True)
    fig.tight_layout()

    if save:
        _save_fig(fig, f"area_vs_price_scatter.png")
    return fig


def plot_correlation_heatmap(
    df: Optional[pd.DataFrame] = None,
    numeric_only: bool = True,
    figsize: tuple[int, int] = (10, 8),
    save: bool = False,
) -> Optional["plt.Figure"]:
    df = _load_df_if_none(df)
    if numeric_only:
        df_num = df.select_dtypes(include=[np.number])
    else:
        df_num = df.copy().apply(pd.to_numeric, errors="coerce").select_dtypes(include=[np.number])

    if df_num.shape[1] == 0:
        logger.warning("plot_correlation_heatmap: No numeric columns to plot.")
        return None

    corr = df_num.corr()
    fig, ax = plt.subplots(figsize=figsize)
    if sns is not None:
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", ax=ax, cbar_kws={"shrink": 0.6})
    else:
        cax = ax.matshow(corr, cmap="coolwarm")
        fig.colorbar(cax)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticks(range(len(corr.index)))
        ax.set_yticklabels(corr.index)

    ax.set_title("Correlation Heatmap")
    fig.tight_layout()

    if save:
        _save_fig(fig, "correlation_heatmap.png")
    return fig


def plot_crime_vs_investment_boxplot(
    df: Optional[pd.DataFrame] = None,
    crime_col: str = "Crime_Rate",
    investment_col: str = "Good_Investment",
    save: bool = False,
) -> Optional["plt.Figure"]:
    df = _load_df_if_none(df)

    if crime_col not in df.columns:
        logger.warning("plot_crime_vs_investment_boxplot: Missing crime column %s", crime_col)
        return None

    if investment_col not in df.columns:
        logger.warning("plot_crime_vs_investment_boxplot: Missing investment column %s; creating from thresholds.", investment_col)
        if "Price_per_SqFt" in df.columns:
            median_pps = df["Price_per_SqFt"].median()
            df[investment_col] = (df["Price_per_SqFt"] <= 1.1 * median_pps).astype(int)
        else:
            logger.warning("Cannot derive investment label; aborting boxplot.")
            return None

    df_plot = df[[crime_col, investment_col]].dropna()
    df_plot["investment_label"] = df_plot[investment_col].map({0: "Not Good", 1: "Good"}).fillna("Unknown")

    fig, ax = plt.subplots(figsize=(8, 6))
    if sns is not None:
        sns.boxplot(x="investment_label", y=crime_col, data=df_plot, ax=ax)
    else:
        groups = df_plot.groupby("investment_label")[crime_col].apply(list)
        labels = list(groups.index)
        data = [groups[label] for label in labels]
        ax.boxplot(data, labels=labels)

    ax.set_title(f"Crime Rate by Investment Label")
    ax.set_xlabel("")
    ax.set_ylabel(crime_col)
    fig.tight_layout()

    if save:
        _save_fig(fig, "crime_vs_investment_boxplot.png")
    return fig


def plot_location_price_heatmap(
    df: Optional[pd.DataFrame] = None,
    city_col: str = "City",
    price_col: str = "Price_in_Lakhs",
    agg: str = "median",
    save: bool = False,
) -> Optional["plt.Figure"]:
    df = _load_df_if_none(df)

    if city_col not in df.columns or price_col not in df.columns:
        logger.warning("plot_location_price_heatmap: Missing %s or %s", city_col, price_col)
        return None

    agg_funcs = {"median": np.median, "mean": np.mean}
    if agg not in agg_funcs:
        agg = "median"

    grouped = df.groupby(city_col)[price_col].agg(agg_funcs[agg]).sort_values(ascending=True)
    values = grouped.values.reshape(-1, 1)

    fig, ax = plt.subplots(figsize=(6, max(6, len(grouped) * 0.25)))
    im = ax.imshow(values, aspect="auto", cmap="YlOrRd")
    ax.set_yticks(np.arange(len(grouped)))
    ax.set_yticklabels(grouped.index)
    ax.set_xticks([])

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(f"{agg.title()} {price_col}")

    ax.set_title(f"{agg.title()} {price_col} by {city_col}")
    fig.tight_layout()

    if save:
        _save_fig(fig, f"location_price_heatmap_{agg}.png")
    return fig


# CLI demo
if __name__ == "__main__":
    logger.info("Running eda_plots self-test...")

    try:
        df_proc = load_processed_data()
    except Exception as exc:
        logger.exception("Failed to load processed dataset for EDA plots: %s", exc)
        df_proc = None

    try:
        figs = []
        figs.append(plot_price_trend_by_city(df_proc, top_n=8, save=True))
        figs.append(plot_area_vs_return_scatter(df_proc, save=True))
        figs.append(plot_correlation_heatmap(df_proc, save=True))
        figs.append(plot_crime_vs_investment_boxplot(df_proc, save=True))
        figs.append(plot_location_price_heatmap(df_proc, save=True))
        logger.info("EDA plots self-test finished. Generated %d figures.", sum(1 for f in figs if f is not None))
    except Exception as exc:
        logger.exception("EDA plots self-test failed: %s", exc)
