"""Export the editable stage2 Markdown note to PDF without rewriting its source.

Supports headings, paragraphs, emphasis, links, lists, fenced examples, tables,
PNG/JPEG images, and LaTeX formulas delimited by \\( \\) or \\[ \\].
SVG links use a neighbouring PNG made by the plotting script.
Use <!-- pagebreak --> in Markdown to request an explicit page break.
"""
import argparse
import hashlib
import html
import re
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    Image, KeepTogether, XPreformatted, Flowable,
)
from generative_recommenders_pl.scripts.plot_controlled_robustness import register_fonts



class MathRenderer:
    """Typeset TeX with STIX fonts and retain vector glyphs for PDF output."""

    def __init__(self):
        self.assets = {}
        self.cache = {}
        self.parser = None
        self.temporary = None

    def expression(self, latex, size, display=False):
        key = (latex, float(size), display)
        if key in self.cache:
            return self.cache[key]
        if self.parser is None:
            try:
                from matplotlib.mathtext import MathTextParser
            except ImportError as error:
                raise RuntimeError(
                    "LaTeX formulas require matplotlib; install the project's [pdf] extra"
                ) from error
            self.parser = MathTextParser("path")
            self.temporary = tempfile.TemporaryDirectory(prefix="hstu-pdf-math-")
        from matplotlib.font_manager import FontProperties
        from PIL import Image as PillowImage

        latex = " ".join(latex.splitlines())
        # Matplotlib requires braces around shorthand fraction arguments.
        latex = re.sub(r"\\tfrac\b", r"\\frac", latex)
        latex = re.sub(r"\\(d?frac)\s*([0-9])\s*([0-9])",
                       lambda match: "\\" + match[1] + "{" + match[2] + "}{" + match[3] + "}", latex)
        if display:
            latex = re.sub(r"\\frac\b", r"\\dfrac", latex)
        latex = re.sub(r"(?<=[A-Za-z0-9}\]])(?=\\(?:ln|exp)\b)",
                       lambda match: r"\,", latex)
        try:
            vector = self.parser.parse(
                "$" + latex + "$", dpi=72,
                prop=FontProperties(size=size, math_fontfamily="stix"),
            )
        except ValueError as error:
            raise ValueError(f"Cannot typeset LaTeX expression {latex!r}: {error}") from error
        for font, _, _, _, _ in vector.glyphs:
            name = self.font_name(font)
            if name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(name, font.fname))
        # The placeholder reserves exact inline geometry. MathCanvas replaces
        # its drawing with vector glyphs, so it is never rasterized in the PDF.
        path = Path(self.temporary.name) / f"math_{len(self.assets)}.png"
        PillowImage.new("RGBA", (1, 1), (0, 0, 0, 0)).save(path)
        self.assets[str(path)] = vector
        self.cache[key] = (path, vector)
        return path, vector

    @staticmethod
    def font_name(font):
        digest = hashlib.sha256(str(font.fname).encode()).hexdigest()[:12]
        return "MathSTIX_" + digest

    def inline(self, latex, size):
        path, vector = self.expression(latex, size * 1.15)
        return (
            f'<img src="{html.escape(str(path), quote=True)}" '
            f'width="{vector.width}" height="{vector.height}" '
            f'valign="{-vector.depth}"/>'
        )

    def close(self):
        if self.temporary is not None:
            self.temporary.cleanup()


def draw_math(canvas, vector, x, y, width=None, height=None):
    width = vector.width if width is None else width
    height = vector.height if height is None else height
    canvas.saveState()
    try:
        canvas.translate(x, y)
        canvas.scale(width / vector.width, height / vector.height)
        canvas.translate(0, vector.depth)
        for font, size, codepoint, left, baseline in vector.glyphs:
            canvas.setFont(MathRenderer.font_name(font), size)
            canvas.drawString(left, baseline, chr(codepoint))
        for left, bottom, rect_width, rect_height in vector.rects:
            canvas.rect(left, bottom, rect_width, rect_height, fill=1, stroke=0)
    finally:
        canvas.restoreState()


class MathCanvas(Canvas):
    def __init__(self, *args, math_assets, **kwargs):
        super().__init__(*args, **kwargs)
        self.math_assets = math_assets

    def drawImage(self, image, x, y, width=None, height=None, *args, **kwargs):
        key = str(getattr(image, "fileName", image))
        vector = self.math_assets.get(key)
        if vector is None:
            return super().drawImage(image, x, y, width, height, *args, **kwargs)
        draw_math(self, vector, x, y, width, height)
        return vector.width, vector.height


class DisplayMath(Flowable):
    def __init__(self, latex, renderer):
        super().__init__()
        _, self.vector = renderer.expression(latex, 16, display=True)
        self.hAlign = "CENTER"

    def wrap(self, available_width, available_height):
        self.scale = min(1, (available_width - 12) / self.vector.width)
        self.width = available_width
        self.height = self.vector.height * self.scale + 18
        return self.width, self.height

    def draw(self):
        width = self.vector.width * self.scale
        height = self.vector.height * self.scale
        draw_math(self.canv, self.vector, (self.width-width)/2, 9, width, height)


def math_inline_rule(state, silent):
    """Recognize \( ... \) before CommonMark consumes its backslashes."""
    start = state.pos
    if not state.src.startswith(r"\(", start):
        return False
    end = state.src.find(r"\)", start+2)
    if end < 0:
        return False
    if not silent:
        token = state.push("math_inline", "math", 0)
        token.content = state.src[start+2:end].strip()
    state.pos = end+2
    return True


def math_block_rule(state, start_line, end_line, silent):
    """Recognize display \[ ... \] without changing fenced code."""
    start = state.bMarks[start_line] + state.tShift[start_line]
    first = state.src[start:state.eMarks[start_line]]
    if state.sCount[start_line] - state.blkIndent > 3 or not first.startswith(r"\["):
        return False
    pieces = []
    for line in range(start_line, end_line):
        offset = state.bMarks[line] + state.tShift[line]
        content = state.src[offset:state.eMarks[line]]
        if line == start_line:
            content = content[2:]
        closing = content.find(r"\]")
        if closing >= 0:
            if content[closing+2:].strip():
                return False
            pieces.append(content[:closing])
            if silent:
                return True
            token = state.push("math_block", "math", 0)
            token.block = True
            token.content = "\n".join(pieces).strip()
            token.map = [start_line, line+1]
            state.line = line+1
            return True
        pieces.append(content)
    return False


def markdown_parser():
    parser = MarkdownIt("commonmark").enable("table")
    parser.inline.ruler.before("escape", "math_inline", math_inline_rule)
    parser.block.ruler.before("paragraph", "math_block", math_block_rule)
    return parser



def inline(children, math_renderer=None, font_size=10):
    result = []
    for token in children or []:
        kind = token.type
        if kind == "text":
            result.append(html.escape(token.content))
        elif kind == "math_inline":
            if math_renderer is None:
                raise ValueError("A renderer is required for inline mathematics")
            result.append(math_renderer.inline(token.content, font_size))
        elif kind == "code_inline":
            result.append('<font color="#173f6b">' + html.escape(token.content) + '</font>')
        elif kind in ("strong_open", "strong_close", "em_open", "em_close"):
            result.append({"strong_open": "<b>", "strong_close": "</b>", "em_open": "<i>", "em_close": "</i>"}[kind])
        elif kind == "link_open":
            result.append('<a href="' + html.escape(token.attrGet("href"), quote=True) + '" color="#2563eb">')
        elif kind == "link_close":
            result.append('</a>')
        elif kind == "html_inline" and token.content.strip().lower() in ("<br>", "<br/>", "<br />"):
            result.append("<br/>")
        elif kind in ("softbreak", "hardbreak"):
            result.append(' ' if kind == "softbreak" else '<br/>')
        else:
            raise ValueError(f"Unsupported inline Markdown: {kind}")
    return ''.join(result)


def markdown_story(source, math_renderer=None):
    register_fonts()
    math_renderer = math_renderer or MathRenderer()
    navy = colors.HexColor("#173f6b")
    body = ParagraphStyle("Body", fontName="StudyRegular", fontSize=10, leading=14, spaceAfter=7)
    headings = {level: ParagraphStyle(f"H{level}", parent=body, fontName="StudyBold", fontSize=size,
                                      leading=size + 4, textColor=navy, spaceBefore=12, spaceAfter=7,
                                      keepWithNext=True)
                for level, size in ((1, 19), (2, 14), (3, 11.5), (4, 10.5))}
    caption = ParagraphStyle("Caption", parent=body, fontSize=8.5, leading=11, textColor=colors.HexColor("#58697a"), spaceAfter=8)
    cell = ParagraphStyle("Cell", parent=body, fontSize=8, leading=10.5, spaceAfter=0)
    code = ParagraphStyle("Code", parent=body, fontSize=9, leading=12)
    tokens = markdown_parser().parse(source.read_text(encoding="utf-8"))
    story, index, list_stack = [], 0, []
    while index < len(tokens):
        token = tokens[index]
        kind = token.type
        if kind == "heading_open":
            level = min(int(token.tag[1:]), 4)
            story.append(Paragraph(inline(tokens[index + 1].children, math_renderer,
                                          headings[level].fontSize), headings[level]))
            index += 3
            continue
        if kind == "paragraph_open":
            children = tokens[index + 1].children or []
            if len(children) == 1 and children[0].type == "image":
                image_token = children[0]
                image_path = (source.parent / image_token.attrGet("src")).resolve()
                if image_path.suffix.lower() == '.svg':
                    image_path = image_path.with_suffix('.png')
                if image_path.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
                    raise ValueError(f"Unsupported image: {image_path}")
                if not image_path.exists():
                    raise FileNotFoundError(f"Note image missing: {image_path}; run the plotting script first")
                image = Image(str(image_path))
                image._restrictSize(A4[0] - 88, 300)
                story.append(KeepTogether([image, Paragraph(html.escape(image_token.content), caption)]))
            else:
                text = inline(children, math_renderer, body.fontSize)
                if list_stack:
                    current_list = list_stack[-1]
                    if current_list['ordered']:
                        text = str(current_list['next']) + '. ' + text
                        current_list['next'] += 1
                    else:
                        text = '- ' + text
                story.append(Paragraph(text, body))
            index += 3
            continue
        if kind == 'math_block':
            story.append(DisplayMath(token.content, math_renderer))
        elif kind in ('bullet_list_open', 'ordered_list_open'):
            list_stack.append({'ordered': kind == 'ordered_list_open',
                               'next': int(token.attrGet('start') or 1)})
        elif kind in ('bullet_list_close', 'ordered_list_close'):
            list_stack.pop()
        elif kind == 'fence':
            code_box = Table([[XPreformatted(html.escape(token.content.rstrip()), code)]], colWidths=[A4[0] - 88])
            code_box.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#eef4fa')),
                                          ('BOX', (0, 0), (-1, -1), .5, colors.HexColor('#c6d3e1')),
                                          ('LEFTPADDING', (0, 0), (-1, -1), 8),
                                          ('TOPPADDING', (0, 0), (-1, -1), 8),
                                          ('BOTTOMPADDING', (0, 0), (-1, -1), 8)]))
            story.extend([code_box, Spacer(1, 8)])
        elif kind == 'table_open':
            rows, row = [], []
            index += 1
            while tokens[index].type != 'table_close':
                item = tokens[index]
                if item.type == 'tr_open':
                    row = []
                elif item.type == 'inline':
                    row.append(Paragraph(inline(item.children, math_renderer, cell.fontSize), cell))
                elif item.type == 'tr_close':
                    rows.append(row)
                index += 1
            width = A4[0] - 88
            columns = len(rows[0])
            widths = [width / columns] * columns
            if columns == 4 and rows[0][0].getPlainText().strip().lower() == 'позиция':
                widths = [52] + [(width - 52) / 3] * 3
            if columns == 5:
                widths = [72, 72] + [(width - 144) / 3] * 3
            padding = 2 if any('<br/>' in paragraph.text for row in rows for paragraph in row) else 5
            table = Table(rows, colWidths=widths, repeatRows=1, hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e2e8f0')),
                                       ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f3f6f9')]),
                                       ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                       ('GRID', (0, 0), (-1, -1), .35, colors.HexColor('#c6d3e1')),
                                       ('TOPPADDING', (0, 0), (-1, -1), padding),
                                       ('BOTTOMPADDING', (0, 0), (-1, -1), padding)]))
            story.append(table)
            following = tokens[index + 1] if index + 1 < len(tokens) else None
            if following is not None and not (following.type == 'html_block' and following.content.strip() == '<!-- pagebreak -->'):
                story.append(Spacer(1, 8))
        elif kind == 'html_block':
            if token.content.strip() == '<!-- pagebreak -->':
                story.append(PageBreak())
            elif not token.content.strip().startswith('<!--'):
                raise ValueError('Only HTML comments are supported in the Markdown note')
        elif kind == 'hr':
            story.append(Spacer(1, 12))
        elif kind not in ('list_item_open', 'list_item_close', 'blockquote_open', 'blockquote_close'):
            raise ValueError(f"Unsupported Markdown block: {kind}")
        index += 1
    return story


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=Path('outputs/robustness/stage2'))
    parser.add_argument('--input', type=Path, help='Markdown source; default: INPUT_DIR/controlled_note.md')
    parser.add_argument('--output', type=Path, help='PDF destination; default: SOURCE_STEM_draft.pdf')
    args = parser.parse_args()
    source = (args.input or args.input_dir / 'controlled_note.md').resolve()
    output = (args.output or source.with_name(source.stem + '_draft.pdf')).resolve()
    if source == output:
        raise ValueError('Markdown source and PDF destination must differ')
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name('.' + output.stem + '.tmp.pdf')
    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont('StudyRegular', 8)
        canvas.setFillColor(colors.HexColor('#58697a'))
        canvas.drawString(44, 24, 'HSTU / MovieLens 1M / второй этап')
        canvas.drawRightString(A4[0] - 44, 24, f'Страница {document.page}')
        canvas.restoreState()
    document = SimpleDocTemplate(str(temporary), pagesize=A4, leftMargin=44, rightMargin=44,
                                 topMargin=40, bottomMargin=42, title=next((line.lstrip('# ').strip() for line in source.read_text(encoding='utf-8').splitlines() if line.startswith('#')), source.stem))
    math_renderer = MathRenderer()
    try:
        story = markdown_story(source, math_renderer)
        def canvas_factory(*args, **kwargs):
            return MathCanvas(*args, math_assets=math_renderer.assets, **kwargs)
        document.build(story, onFirstPage=footer, onLaterPages=footer,
                       canvasmaker=canvas_factory)
        if hashlib.sha256(source.read_bytes()).hexdigest() != before:
            raise RuntimeError('Markdown changed during PDF export; retry with the current source')
        temporary.replace(output)
    finally:
        math_renderer.close()
        temporary.unlink(missing_ok=True)
    print(f'Exported {source} to {output}; Markdown source unchanged.')


if __name__ == '__main__':
    main()
