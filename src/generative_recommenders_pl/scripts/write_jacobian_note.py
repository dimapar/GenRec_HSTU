"""Build the Stage 4 PDF from its editable Markdown source."""
import argparse
from functools import partial
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph

from generative_recommenders_pl.scripts.write_controlled_note import (
    MathCanvas, MathRenderer, markdown_story,
)

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "outputs/robustness/stage4/jacobian_predictivity_note.md"


def export_note(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output:
        raise ValueError("Markdown source and PDF destination must differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("." + output.stem + ".tmp.pdf")
    title = next(line.lstrip("# ").strip() for line in source.read_text(encoding="utf-8").splitlines()
                 if line.startswith("# "))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("StudyRegular", 8)
        canvas.setFillColor(colors.HexColor("#58697a"))
        canvas.drawString(44, 24, "HSTU / MovieLens 1M / четвёртый этап")
        canvas.drawRightString(A4[0] - 44, 24, f"Страница {document.page}")
        canvas.restoreState()

    document = SimpleDocTemplate(str(temporary), pagesize=A4,
        leftMargin=44, rightMargin=44, topMargin=40, bottomMargin=42, title=title)
    renderer = MathRenderer()
    try:
        story = markdown_story(source, renderer)
        for block in story:
            if isinstance(block, Paragraph):
                text = block.getPlainText().strip()
                if text.startswith("Таблица ") or text.endswith(":"):
                    block.keepWithNext = True
        document.build(story,
            onFirstPage=footer, onLaterPages=footer,
            canvasmaker=partial(MathCanvas, math_assets=renderer.assets))
        temporary.replace(output)
    finally:
        renderer.close()
        temporary.unlink(missing_ok=True)
    print(f"Exported {source} to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    export_note(args.input, args.output or args.input.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
