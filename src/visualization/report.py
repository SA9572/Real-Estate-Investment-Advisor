"""
Report generation utilities for Real Estate Investment Advisor.

Creates PDF and/or HTML reports that combine:
 - model metrics (classification & regression)
 - EDA visualizations (from src.visualization.eda_plots)
 - sample data statistics

Main functions:
 - generate_pdf_report(title, metrics, figures, output_path)
 - generate_html_report(title, metrics, figures, output_path)
 - generate_full_report(df, cls_metrics, reg_metrics, figures, filename_prefix, save_pdf=True, save_html=True)

Behavior:
 - Saves artifacts under settings.artifacts.reports_dir (fallback if missing)
 - Uses matplotlib.backends.backend_pdf.PdfPages for PDF creation
 - Uses Jinja2 for HTML templating if available; otherwise generates a simple HTML
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import base64
import io
import json

# Safe imports for project context
try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from src.utils.logger import get_logger
    from src.config import settings
    from src.utils.io_utils import save_json, save_dataframe
    from src.visualization.eda_plots import (
        plot_price_trend_by_city,
        plot_area_vs_return_scatter,
        plot_correlation_heatmap,
        plot_crime_vs_investment_boxplot,
        plot_location_price_heatmap,
    )
    from src.models.evaluation import classification_metrics, regression_metrics, to_serializable
except Exception:
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib.backends.backend_pdf import PdfPages  # type: ignore

    from src.utils.logger import get_logger  # type: ignore
    from src.config import settings  # type: ignore
    from src.utils.io_utils import save_json, save_dataframe  # type: ignore
    from src.visualization.eda_plots import (  # type: ignore
        plot_price_trend_by_city,
        plot_area_vs_return_scatter,
        plot_correlation_heatmap,
        plot_crime_vs_investment_boxplot,
        plot_location_price_heatmap,
    )
    from src.models.evaluation import classification_metrics, regression_metrics, to_serializable  # type: ignore

logger = get_logger(__name__)


def _resolve_reports_dir() -> Path:
    art = getattr(settings, "artifacts", None)
    if art is not None:
        reports_dir = getattr(art, "reports_dir", None)
        if reports_dir:
            p = Path(reports_dir)
            p.mkdir(parents=True, exist_ok=True)
            return p
        base = getattr(art, "base_dir", None)
        if base:
            p = Path(base) / "reports"
            p.mkdir(parents=True, exist_ok=True)
            return p
    # fallback
    project_root = Path(__file__).resolve().parents[2]
    p = project_root / "artifacts" / "reports"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150)
    buf.seek(0)
    data = buf.read()
    buf.close()
    return data


def _encode_png_base64(fig) -> str:
    data = _fig_to_png_bytes(fig)
    return base64.b64encode(data).decode("utf-8")


def generate_pdf_report(
    title: str,
    metrics: Dict[str, Any],
    figures: List[Any],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Create a PDF report with a title page, metrics JSON, and attached figures.

    - title: report title
    - metrics: dict of various metrics (serializable)
    - figures: list of matplotlib Figure objects (can include None)
    - output_path: optional path; otherwise use reports_dir/title_timestamp.pdf
    """
    reports_dir = _resolve_reports_dir()

    if output_path is None:
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        safe_title = "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in title)[:80].strip()
        output_path = reports_dir / f"{safe_title}_{timestamp}.pdf"

    logger.info("Generating PDF report at %s", output_path)

    # Ensure matplotlib figure creation uses non-interactive backend
    try:
        with PdfPages(output_path) as pdf:
            # Title page
            fig_title = plt.figure(figsize=(11.69, 8.27))  # A4 landscape inches
            fig_title.clf()
            ax = fig_title.add_subplot(111)
            ax.axis("off")
            ax.text(0.5, 0.6, title, fontsize=22, ha="center")
            ax.text(0.5, 0.45, f"Generated: {datetime.utcnow().isoformat()}Z", fontsize=10, ha="center")
            pdf.savefig(fig_title)
            plt.close(fig_title)

            # Metrics page(s)
            fig_metrics = plt.figure(figsize=(11.69, 8.27))
            fig_metrics.clf()
            ax = fig_metrics.add_subplot(111)
            ax.axis("off")
            metrics_str = json.dumps(metrics, indent=2, default=to_serializable)
            # Put text; wrap to reasonable width
            ax.text(0.01, 0.99, "Metrics", fontsize=16, weight="bold", va="top")
            ax.text(0.01, 0.95, metrics_str, fontsize=8, va="top", family="monospace")
            pdf.savefig(fig_metrics)
            plt.close(fig_metrics)

            # Figures
            for fig in figures:
                if fig is None:
                    continue
                try:
                    pdf.savefig(fig)
                    plt.close(fig)
                except Exception:
                    # If fig is not a Matplotlib Figure, try converting from PNG bytes
                    try:
                        buf = io.BytesIO(_fig_to_png_bytes(fig))
                        tmp_fig = plt.figure(figsize=(8.27, 11.69))
                        tmp_ax = tmp_fig.add_subplot(111)
                        tmp_ax.axis("off")
                        img = plt.imread(buf)
                        tmp_ax.imshow(img)
                        pdf.savefig(tmp_fig)
                        plt.close(tmp_fig)
                        buf.close()
                    except Exception as exc:
                        logger.exception("Failed to render a figure into PDF: %s", exc)

    except Exception as exc:
        logger.exception("Failed to create PDF report: %s", exc)
        raise

    logger.info("PDF report saved: %s", output_path)
    return output_path


def generate_html_report(
    title: str,
    metrics: Dict[str, Any],
    figures: List[Any],
    output_path: Optional[Path] = None,
) -> Path:
    """
    Create a simple HTML report embedding metrics and base64-encoded PNGs of figures.

    Uses jinja2 if available for nicer templating; otherwise builds HTML manually.
    """
    reports_dir = _resolve_reports_dir()

    if output_path is None:
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        safe_title = "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in title)[:80].strip()
        output_path = reports_dir / f"{safe_title}_{timestamp}.html"

    logger.info("Generating HTML report at %s", output_path)

    # Prepare metric JSON
    metrics_json = json.dumps(metrics, indent=2, default=to_serializable)

    # Prepare embedded images
    images_html_parts = []
    for i, fig in enumerate(figures):
        if fig is None:
            continue
        try:
            b64 = _encode_png_base64(fig)
            images_html_parts.append(f'<h3>Figure {i+1}</h3><img src="data:image/png;base64,{b64}" style="max-width:100%;height:auto"/>')
        except Exception:
            logger.exception("Failed to encode figure %d for HTML report", i)

    # Try using jinja2 template if present
    try:
        from jinja2 import Template  # type: ignore

        template_str = """
        <!doctype html>
        <html>
        <head><meta charset="utf-8"><title>{{ title }}</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            pre { background: #f6f8fa; padding: 10px; border-radius: 6px; }
            img { border: 1px solid #ddd; margin-bottom: 20px; }
        </style>
        </head>
        <body>
            <h1>{{ title }}</h1>
            <p>Generated: {{ generated }}</p>
            <h2>Metrics</h2>
            <pre>{{ metrics_json }}</pre>
            <h2>Figures</h2>
            {% for img_html in images_html_parts %}
                <div class="figure">{{ img_html|safe }}</div>
            {% endfor %}
        </body>
        </html>
        """
        tpl = Template(template_str)
        html = tpl.render(
            title=title,
            generated=datetime.utcnow().isoformat() + "Z",
            metrics_json=metrics_json,
            images_html_parts=images_html_parts,
        )
    except Exception:
        # Fallback manual HTML
        html_parts = [
            "<!doctype html><html><head><meta charset='utf-8'><title>{}</title></head><body>".format(title),
            f"<h1>{title}</h1>",
            f"<p>Generated: {datetime.utcnow().isoformat()}Z</p>",
            "<h2>Metrics</h2>",
            f"<pre>{metrics_json}</pre>",
            "<h2>Figures</h2>",
        ]
        html_parts.extend(images_html_parts)
        html_parts.append("</body></html>")
        html = "\n".join(html_parts)

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html)
    except Exception as exc:
        logger.exception("Failed to write HTML report to %s: %s", output_path, exc)
        raise

    logger.info("HTML report saved: %s", output_path)
    return output_path


def generate_full_report(
    df,
    cls_metrics: Optional[Dict[str, Any]] = None,
    reg_metrics: Optional[Dict[str, Any]] = None,
    filename_prefix: str = "real_estate_report",
    save_pdf: bool = True,
    save_html: bool = True,
) -> Dict[str, Path]:
    """
    Orchestrate building a full report:
      - compute missing metrics if not provided
      - create a set of EDA figures (price trend, scatter, heatmap, etc)
      - produce PDF and/or HTML reports and save metrics JSON

    Returns:
      dict with keys 'pdf' (Path) and 'html' (Path) depending on what was saved.
    """
    reports_dir = _resolve_reports_dir()

    # Compute metrics if not provided (do not error if no labels available)
    metrics_output = {}
    if cls_metrics is None:
        cls_metrics = {}
    if reg_metrics is None:
        reg_metrics = {}

    # Generate EDA figures (best-effort; pass df)
    figs = []
    try:
        figs.append(plot_price_trend_by_city(df, top_n=8, save=False))
    except Exception:
        logger.exception("plot_price_trend_by_city failed")

    try:
        figs.append(plot_area_vs_return_scatter(df, save=False))
    except Exception:
        logger.exception("plot_area_vs_return_scatter failed")

    try:
        figs.append(plot_correlation_heatmap(df, save=False))
    except Exception:
        logger.exception("plot_correlation_heatmap failed")

    try:
        figs.append(plot_crime_vs_investment_boxplot(df, save=False))
    except Exception:
        logger.exception("plot_crime_vs_investment_boxplot failed")

    try:
        figs.append(plot_location_price_heatmap(df, save=False))
    except Exception:
        logger.exception("plot_location_price_heatmap failed")

    # Consolidate metrics
    combined_metrics = {
        "classification": cls_metrics,
        "regression": reg_metrics,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }

    # Save metrics JSON
    metrics_path = reports_dir / f"{filename_prefix}_metrics.json"
    try:
        save_json(combined_metrics, metrics_path)
        logger.info("Saved combined metrics to %s", metrics_path)
    except Exception:
        logger.exception("Failed to save combined metrics JSON")

    out_paths: Dict[str, Path] = {}

    title = "Real Estate Investment Advisor Report"

    if save_pdf:
        try:
            pdf_path = generate_pdf_report(title=title, metrics=combined_metrics, figures=[f for f in figs if f is not None], output_path=None)
            out_paths["pdf"] = pdf_path
        except Exception:
            logger.exception("Failed to generate PDF report")

    if save_html:
        try:
            html_path = generate_html_report(title=title, metrics=combined_metrics, figures=[f for f in figs if f is not None], output_path=None)
            out_paths["html"] = html_path
        except Exception:
            logger.exception("Failed to generate HTML report")

    # Optionally save a small sample of the dataframe
    try:
        sample_path = reports_dir / f"{filename_prefix}_sample.csv"
        save_dataframe(df.head(200), sample_path, index=False)
        out_paths["sample_csv"] = sample_path
        logger.info("Saved sample dataframe to %s", sample_path)
    except Exception:
        logger.exception("Failed to save sample dataframe")

    return out_paths


# ---------------------------
# CLI self-test
# ---------------------------

if __name__ == "__main__":
    logger.info("Running report.py self-test...")

    try:
        # load processed dataset if possible
        try:
            from src.data.load_data import load_processed_data

            df = load_processed_data()
        except Exception:
            df = None

        # attempt to compute metrics if labels present
        cls_metrics = {}
        reg_metrics = {}
        if df is not None:
            if "Good_Investment" in df.columns and "Future_Price_5Y" in df.columns:
                try:
                    # small eval on first 100 rows as a demo
                    sample = df.head(200)
                    if {"Good_Investment"}.issubset(sample.columns):
                        # dummy classification metrics against itself to demo
                        y_true = sample["Good_Investment"].to_numpy()
                        y_pred = sample["Good_Investment"].to_numpy()
                        _, cls_metrics = classification_metrics(y_true, y_pred)
                    if {"Future_Price_5Y"}.issubset(sample.columns):
                        y_true_r = sample["Future_Price_5Y"].to_numpy()
                        y_pred_r = sample["Future_Price_5Y"].to_numpy()
                        _, reg_metrics = regression_metrics(y_true_r, y_pred_r)
                except Exception:
                    logger.exception("Failed to compute demo metrics")

        out = generate_full_report(df, cls_metrics=cls_metrics, reg_metrics=reg_metrics, filename_prefix="demo_report", save_pdf=True, save_html=True)
        logger.info("Report self-test produced outputs: %s", out)
    except Exception as exc:
        logger.exception("report.py self-test failed: %s", exc)
