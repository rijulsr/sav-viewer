"""Output document (blocks of tables / charts / logs) and its exporters."""

import base64
import html
import io
import re
from dataclasses import dataclass, field

from . import charts

NUM_RE = re.compile(r"^-?\d*\.\d+$|^-?\d+$")


@dataclass
class Item:
    kind: str                      # table | chart | log | text | error | title
    title: str = ""
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    footnotes: list = field(default_factory=list)
    stub: int = 1                  # number of leading label columns in a table
    text: str = ""
    spec: dict = None
    hidden_rows: set = field(default_factory=set)
    data: tuple = None             # the data it was made from: (weak reference, version)

    def visible_rows(self):
        return [r for i, r in enumerate(self.rows) if i not in self.hidden_rows]

    # ----- pivot-table operations -----
    def transpose(self):
        rows = self.visible_rows()
        labels = [" / ".join(str(c) for c in r[:self.stub] if str(c)) for r in rows]
        corner = " / ".join(str(c) for c in self.columns[:self.stub] if str(c))
        new_cols = [corner] + labels
        new_rows = []
        for j, col in enumerate(self.columns[self.stub:], start=self.stub):
            new_rows.append([col] + [r[j] if j < len(r) else "" for r in rows])
        self.columns, self.rows, self.stub, self.hidden_rows = new_cols, new_rows, 1, set()

    def set_decimals(self, d):
        def fix(c):
            s = str(c)
            if NUM_RE.match(s) and "." in s:
                return f"{float(s):.{d}f}"
            return c
        self.rows = [r[:self.stub] + [fix(c) for c in r[self.stub:]] for r in self.rows]

    def as_text(self):
        rows = [list(map(str, self.columns))] + [list(map(str, r)) for r in self.visible_rows()]
        ncol = max(len(r) for r in rows)
        rows = [r + [""] * (ncol - len(r)) for r in rows]
        w = [max(len(r[j]) for r in rows) for j in range(ncol)]
        lines = [self.title, "-" * min(120, sum(w) + 2 * ncol)]
        for i, r in enumerate(rows):
            lines.append("  ".join(c.ljust(w[j]) if j < self.stub else c.rjust(w[j])
                                   for j, c in enumerate(r)))
            if i == 0:
                lines.append("-" * min(120, sum(w) + 2 * ncol))
        lines += [f"  {f}" for f in self.footnotes]
        return "\n".join(lines)


@dataclass
class Block:
    name: str
    syntax: str = ""
    items: list = field(default_factory=list)

    def table(self, title, columns, rows, footnotes=None, stub=1):
        it = Item("table", title, list(columns), [list(r) for r in rows],
                  list(footnotes or []), stub)
        self.items.append(it)
        return it

    def chart(self, spec):
        it = Item("chart", spec.get("title") or "Chart", spec=spec)
        self.items.append(it)
        return it

    def text(self, title, text):
        self.items.append(Item("text", title, text=text))

    def error(self, text):
        self.items.append(Item("error", "Error", text=text))


class OutputDoc:
    def __init__(self):
        self.blocks = []
        self.listeners = []

    def new_block(self, name, syntax=""):
        b = Block(name, syntax)
        self.blocks.append(b)
        return b

    def notify(self, block):
        for fn in self.listeners:
            fn(block)

    def clear(self):
        self.blocks = []


# ---------------------------------------------------------------- exporters
def _png(spec, dpi=200):
    return _picture(spec, dpi)[0]


def _picture(spec, dpi=200):
    """PNG data and the size of the chart in inches."""
    fig = charts.render(spec)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    return buf.getvalue(), fig.get_figwidth(), fig.get_figheight()


def export_html(doc, path, include_log=True):
    css = """body{font-family:Segoe UI,Arial,sans-serif;margin:24px;color:#222}
h2{font-size:17px;border-bottom:2px solid #3E6FB0;padding-bottom:3px;margin-top:28px}
h3{font-size:14px;margin:16px 0 6px}
table{border-collapse:collapse;font-size:12.5px;margin-bottom:4px}
th,td{border:1px solid #c8cfd8;padding:3px 8px}
th{background:#eef2f7;font-weight:600}
td.n{text-align:right;font-variant-numeric:tabular-nums}td.s{background:#f7f9fb}
.fn{font-size:11.5px;color:#555;margin:2px 0 12px}
pre.log{background:#f4f4f4;padding:6px 10px;font-size:12px;color:#555}
.err{color:#b00020}"""
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>Output</title>"
           f"<style>{css}</style></head><body>"]
    for b in doc.blocks:
        out.append(f"<h2>{html.escape(b.name)}</h2>")
        if include_log and b.syntax:
            out.append(f"<pre class='log'>{html.escape(b.syntax)}</pre>")
        for it in b.items:
            out.append(_html_item(it))
    out.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def _html_item(it):
    e = html.escape
    if it.kind == "table":
        h = [f"<h3>{e(it.title)}</h3><table><tr>"]
        h += [f"<th>{e(str(c))}</th>" for c in it.columns] + ["</tr>"]
        for r in it.visible_rows():
            h.append("<tr>" + "".join(
                f"<td class='{'s' if j < it.stub else 'n'}'>{e(str(c))}</td>"
                for j, c in enumerate(r)) + "</tr>")
        h.append("</table>")
        h += [f"<div class='fn'>{e(f)}</div>" for f in it.footnotes]
        return "".join(h)
    if it.kind == "chart":
        png, w, _h = _picture(it.spec)
        data = base64.b64encode(png).decode()
        return f"<p><img src='data:image/png;base64,{data}' alt='{e(it.title, quote=True)}' style='width:{w * 96:.0f}px;max-width:100%'></p>"
    if it.kind == "error":
        return f"<p class='err'>{e(it.text)}</p>"
    return f"<h3>{e(it.title)}</h3><pre>{e(it.text)}</pre>"


def export_text(doc, path, include_log=True):
    parts = []
    for b in doc.blocks:
        parts.append(f"\n===== {b.name} =====")
        if include_log and b.syntax:
            parts.append(b.syntax)
        for it in b.items:
            if it.kind == "table":
                parts.append("\n" + it.as_text())
            elif it.kind == "chart":
                parts.append(f"\n[Chart: {it.title}]")
            else:
                parts.append(f"\n{it.title}\n{it.text}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def export_word(doc, path, include_log=False):
    import docx
    from docx.shared import Inches, Pt
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10)
    for b in doc.blocks:
        d.add_heading(b.name, level=1)
        if include_log and b.syntax:
            p = d.add_paragraph(b.syntax)
            p.runs[0].font.name = "Consolas"
        for it in b.items:
            if it.kind == "table":
                d.add_heading(it.title, level=3)
                rows = it.visible_rows()
                t = d.add_table(rows=len(rows) + 1, cols=len(it.columns))
                t.style = "Table Grid"
                for j, c in enumerate(it.columns):
                    cell = t.cell(0, j)
                    cell.text = str(c)
                    cell.paragraphs[0].runs[0].bold = True
                for i, r in enumerate(rows, start=1):
                    for j, c in enumerate(r[:len(it.columns)]):
                        t.cell(i, j).text = str(c)
                for fn in it.footnotes:
                    d.add_paragraph(fn).runs[0].italic = True
            elif it.kind == "chart":
                png, w, h = _picture(it.spec)
                d.add_picture(io.BytesIO(png), width=Inches(w * min(1, 6 / w, 8.5 / h)))
            else:
                d.add_paragraph(it.text)
    d.save(path)


def export_excel(doc, path):
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = "Output"
    r = 1
    bold, head = Font(bold=True, size=12), PatternFill("solid", fgColor="EEF2F7")
    for b in doc.blocks:
        ws.cell(r, 1, b.name).font = Font(bold=True, size=14)
        r += 2
        for it in b.items:
            if it.kind == "table":
                ws.cell(r, 1, it.title).font = bold
                r += 1
                for j, c in enumerate(it.columns, start=1):
                    cell = ws.cell(r, j, str(c))
                    cell.font, cell.fill = Font(bold=True), head
                r += 1
                for row in it.visible_rows():
                    for j, c in enumerate(row, start=1):
                        s = str(c)
                        ws.cell(r, j, float(s) if NUM_RE.match(s) else s)
                    r += 1
                for fn in it.footnotes:
                    ws.cell(r, 1, fn).font = Font(italic=True, size=9)
                    r += 1
                r += 1
            elif it.kind == "chart":
                png, w, h = _picture(it.spec)
                img = XLImage(io.BytesIO(png))
                img.width, img.height = w * 96, h * 96
                ws.add_image(img, f"A{r}")
                r += int(h * 96 / 20) + 3
            else:
                ws.cell(r, 1, it.text)
                r += 2
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 22
    wb.save(path)


def export_pdf(doc, path):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure
    with PdfPages(path) as pdf:
        for b in doc.blocks:
            for it in b.items:
                if it.kind == "chart":
                    fig = charts.render(it.spec, size=(8.27, 5.5), block=b.name)
                    pdf.savefig(fig)
                elif it.kind == "table":
                    rows = it.visible_rows()
                    for start in range(0, max(1, len(rows)), 40):
                        chunk = rows[start:start + 40]
                        fig = Figure(figsize=(8.27, 11.69))
                        ax = fig.add_subplot(111)
                        ax.axis("off")
                        ax.set_title(f"{b.name} — {it.title}", fontsize=10, loc="left")
                        cells = [[str(c) for c in r] + [""] * (len(it.columns) - len(r))
                                 for r in chunk] or [[""] * len(it.columns)]
                        tab = ax.table(cellText=cells, colLabels=[str(c) for c in it.columns],
                                       loc="upper left", cellLoc="right")
                        tab.auto_set_font_size(False)
                        tab.set_fontsize(7)
                        tab.auto_set_column_width(list(range(len(it.columns))))
                        if it.footnotes and start + 40 >= len(rows):
                            ax.text(0, -0.02, "\n".join(it.footnotes), fontsize=7,
                                    transform=ax.transAxes, va="top")
                        pdf.savefig(fig)
