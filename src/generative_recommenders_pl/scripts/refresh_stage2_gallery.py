"""Refresh the complete gallery of Stage 2 plots from saved summaries."""
import argparse
import html
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from reportlab.graphics import renderPDF, renderSVG

from generative_recommenders_pl.scripts.plot_controlled_robustness import (
    LEGACY_ORDER,
    METRIC_LABELS,
    build_charts,
    chart,
    metric_title,
    timestamp_series,
)
from generative_recommenders_pl.scripts.plot_masking_robustness import build_masking_charts
from generative_recommenders_pl.scripts.plot_tail_sensitivity import build_tail_figures
from generative_recommenders_pl.scripts.plot_timestamp_robustness import comparison_chart


def collect_figures(directory):
    figures = {Path(name): drawing for name, drawing in build_charts(directory).items()}
    masking, _ = build_masking_charts(directory)
    figures.update({Path("masking") / name: drawing for name, drawing in masking.items()})

    summary = pd.read_csv(directory / "summary_legacy_positions.csv")
    times = summary.loc[
        (summary.perturbation_type == "timestamp_only") & (summary.mask_mode == "fixed_original")
    ]
    for metric in METRIC_LABELS:
        domain = (0, 1) if metric == "topk_overlap" else (0, 100) if metric == "top1_changed" else None
        figures[Path("timestamps") / f"timestamp_legacy_{metric}"] = chart(
            times,
            metric=metric,
            x_column="position_label",
            x_values=LEGACY_ORDER,
            x_labels=["first", "25%", "50%", "75%", "last"],
            series=timestamp_series(),
            title=metric_title(metric, "изменение только времени"),
            x_title="Position in history",
            domain=domain,
        )

    averaged = pd.read_csv(directory / "plots/timestamps/averaged_impact_summary.csv")
    for metric in METRIC_LABELS:
        figures[Path("timestamps") / f"averaged_impact_{metric}"] = comparison_chart(averaged, metric)

    tail = pd.read_csv(directory / "plots/tail_sensitivity/tail_impact_summary.csv")
    figures.update({
        Path("tail_sensitivity") / name: drawing
        for name, drawing in build_tail_figures(tail).items()
    })
    return figures


def render_gallery(figures, output, staging, executable):
    cards = []
    for relative, drawing in figures.items():
        prefix = staging / relative
        prefix.parent.mkdir(parents=True, exist_ok=True)
        svg, pdf = prefix.with_suffix(".svg"), prefix.with_suffix(".pdf")
        renderSVG.drawToFile(drawing, str(svg))
        svg_text = svg.read_text(encoding="utf-8")
        svg_text = svg_text.replace("font-family: StudyRegular", "font-family: Arial, DejaVu Sans, sans-serif")
        svg_text = svg_text.replace(
            "font-family: StudyBold", "font-family: Arial, DejaVu Sans, sans-serif; font-weight: bold",
        )
        svg.write_text(svg_text, encoding="utf-8")

        renderPDF.drawToFile(drawing, str(pdf))
        try:
            subprocess.run(
                [executable, "-r", "180", "-singlefile", "-png", str(pdf), str(prefix)],
                check=True, capture_output=True,
            )
        except subprocess.CalledProcessError as error:
            details = error.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"pdftoppm failed for {relative}: {details}") from error
        title = next(item.text for item in drawing.contents if getattr(item, "fontName", None) == "StudyBold")
        label = html.escape(title)
        cards.append(f'<section><h2>{label}</h2><img src="{relative.as_posix()}.svg" alt="{label}"></section>')

    for path in output.rglob("*.html"):
        if path.is_relative_to(staging) or path == output / "stage2_plots.html":
            continue
        original = path.read_text(encoding="utf-8")
        updated = original
        for old in (
            "Вертикальные интервалы: точечные 95%-е доверительные интервалы, bootstrap по пользователям (5000 повторов). ",
            "Вертикальные отрезки: 95%-е интервалы, bootstrap по 500 пользователям, 5000 повторов. ",
            "Вертикальные отрезки - 95%-е интервалы средних.",
        ):
            updated = updated.replace(old, "Числа у точек показывают средние значения метрик. ")
        if updated != original:
            staged_html = staging / path.relative_to(output)
            staged_html.parent.mkdir(parents=True, exist_ok=True)
            staged_html.write_text(updated, encoding="utf-8")

    gallery = (
        '<!doctype html><html lang="ru"><meta charset="utf-8"><title>Все графики второго этапа</title>'
        '<style>body{font-family:Arial,sans-serif;background:#f8fafc;color:#17212b;margin:30px}'
        'main{max-width:1200px;margin:auto}section{background:white;border:1px solid #d8e0ea;'
        'padding:20px;margin:20px 0}img{width:100%;height:auto}h2{font-size:17px}</style>'
        '<main><h1>Все графики второго этапа</h1><p>Значения подписаны у каждой точки. '
        'JS показана с множителем 1000, доли смен Top-1 выражены в процентах. '
        'Разности долей выражены в процентных пунктах.</p>'
        + "".join(cards) + "</main></html>"
    )
    (staging / "stage2_plots.html").write_text(gallery, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/robustness/stage2"))
    parser.add_argument("--pdftoppm", default="pdftoppm", help="Path to the Poppler pdftoppm executable")
    args = parser.parse_args()
    executable = shutil.which(args.pdftoppm)
    if not executable:
        parser.error("pdftoppm not found. Install Poppler or pass --pdftoppm PATH.")

    directory = args.input_dir.resolve()
    output = directory / "plots"
    figures = collect_figures(directory)
    with TemporaryDirectory(prefix=".gallery-", dir=output) as temporary:
        staging = Path(temporary)
        render_gallery(figures, output, staging, executable)
        for path in sorted(staging.rglob("*")):
            if path.is_file():
                destination = output / path.relative_to(staging)
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.replace(destination)
    print(f"Updated {len(figures)} Stage 2 figures in SVG, PDF and PNG, and refreshed the HTML gallery.")


if __name__ == "__main__":
    main()
