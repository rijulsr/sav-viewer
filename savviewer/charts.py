"""Chart specs -> matplotlib figures. A spec holds its own (already aggregated) data,
so a chart can be re-drawn after editing without going back to the dataset.

render(spec) returns a figure with some extras used by the interactive view (chartview.py):
    fig.arrange()   fits titles, legend and category labels to the current size and zoom
    fig.hits        what is under the pointer: objects with find(px, py) -> Found or None
    fig.parts       title and axis-title texts, by spec key
    fig.legend_keys [(legend entry artists, series name)] for switching series on and off
"""

import functools
import logging
import math
import os
import re
from dataclasses import dataclass, field

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from matplotlib.textpath import TextToPath
from matplotlib.ticker import Formatter, LogLocator, MaxNLocator, NullFormatter, NullLocator
from scipy import stats

# The order of the standard colours keeps neighbours apart for colour-blind readers too.
PALETTE = ["#257DE0", "#F47230", "#00B894", "#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647"]
_BLUES = ["#84B9F3", "#6AABF1", "#519CED", "#338CED", "#257DE0", "#2370CD", "#1B64BE", "#1757AC", "#0F4A96", "#0E3D7E"]
_GREYS = ["#4D4D4D", "#A6A6A6", "#737373", "#C9C9C9"]
PALETTES = ["Standard", "Shades of blue", "Greys with patterns (for print)"]
COLORS = {"Blue": "#257DE0", "Orange": "#F47230", "Green": "#008A17", "Teal": "#00B894", "Red": "#EC4647",
          "Purple": "#6A4CE2", "Pink": "#EE7FAC", "Yellow": "#F2A600", "Grey": "#7F7F7F", "Dark blue": "#0F4A96"}
CHART_TYPES = ["Bar", "Clustered bar", "Stacked bar", "Line", "Pie", "Histogram", "Scatter", "Boxplot", "Error bar"]
SIZES = {"Small": (5.0, 3.4), "Normal": (6.8, 4.4), "Large": (9.0, 5.8), "Wide": (10.5, 4.4)}

INK, INK2, GRID, AXIS, RED = "#191919", "#5C5C5C", "#E7E7E7", "#C2C2C2", "#D03B3B"
HALO = [withStroke(linewidth=2.5, foreground="white")]
HATCHES = ["", "////", "....", "\\\\\\\\", "xxxx", "----"]
MARKERS = ["o", "^", "s", "D", "v", "P", "X", "*"]
DASHES = ["-", (0, (5, 2)), (0, (1.5, 1.5)), (0, (6, 2, 1.5, 2))]

STYLE = {}      # the user's choices for all new charts (kept in the settings file)
STYLE_KEYS = ("palette", "color", "font_size", "grid", "legend", "size", "data_labels")
failures = []   # charts that could not be drawn for an unknown reason (looked at by the tests)


# ---------------------------------------------------------------- fonts and numbers
def _use_fonts():
    have = {f.name for f in font_manager.fontManager.ttflist}
    wanted = ["Segoe UI", "Helvetica Neue", "Noto Sans", "DejaVu Sans",       # then other scripts
              "Nirmala UI", "Microsoft YaHei", "Yu Gothic", "Malgun Gothic", "PingFang SC", "Hiragino Sans",
              "Apple SD Gothic Neo", "Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Sans Devanagari", "Arial Unicode MS"]
    matplotlib.rcParams["font.family"] = [f for f in wanted if f in have] or ["sans-serif"]
    matplotlib.rcParams["axes.unicode_minus"] = True


logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
_use_fonts()
_paths = TextToPath()


@functools.lru_cache(maxsize=20000)
def _width(text, size, bold=False):
    """Width of one line of text in points."""
    prop = font_manager.FontProperties(size=size, weight="semibold" if bold else "normal")
    return _paths.get_text_width_height_descent(text, prop, ismath=False)[0]


def num(v, decimals=None):
    """A number for people: 1,234  0.052  12.35"""
    if v is None or not np.isfinite(v):
        return "–"
    if decimals is not None:
        return f"{v:,.{decimals}f}"
    if float(v).is_integer() and abs(v) < 1e15:
        return f"{int(v):,}"
    if abs(v) >= 1e15 or abs(v) < 1e-4:
        return f"{v:.3g}"
    d = max(0, 3 - int(math.floor(math.log10(abs(v)))))
    s = f"{v:,.{min(d, 6)}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


class Numbers(Formatter):
    """Axis numbers with thousands separators, never with a separate multiplier like 1e7."""
    def format_ticks(self, values):
        v = np.asarray(values, float)
        if not len(v):
            return []
        top, step = np.abs(v).max(), np.min(np.diff(np.unique(v))) if len(np.unique(v)) > 1 else 0
        unit, tail = 1, ""
        if top >= 1e15 or (step and step < 1e-6):
            return [f"{x:.3g}" for x in v]
        for size, letter in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
            if top >= size:
                unit, tail = size, letter
                break
        step /= unit
        d = 0
        while step and d < 8 and abs(round(step, d) - step) > step * 1e-6:
            d += 1
        return [(f"{x / unit:,.{d}f}" + (tail if x else "")).replace("-", "\N{MINUS SIGN}") for x in v]

    def __call__(self, x, pos=None):
        return num(x)


def _tint(color, share):
    """The colour mixed with white."""
    r = np.array(matplotlib.colors.to_rgb(color))
    return matplotlib.colors.to_hex(1 - (1 - r) * share)


def _on(color):
    """Readable text colour on a filled area."""
    r, g, b = matplotlib.colors.to_rgb(color)
    return "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.62 else "#0B0B0B"


# ---------------------------------------------------------------- what the pointer can find
@dataclass
class Found:
    distance: float
    head: str                                   # first line of the tooltip
    rows: list = field(default_factory=list)    # (colour or None, value, name)
    shape: tuple = ()                           # ("dot", x, y, r) ("poly", [(x, y)...]) ("cross", x, y0, y1, dots)
    case: int = None                            # case number in the data


class Dots:
    """Single points: the nearest one within reach."""
    def __init__(self, ax, x, y, text, cases=None, reach=14, r=6):
        self.ax, self.x, self.y = ax, np.asarray(x, float), np.asarray(y, float)
        self.text, self.cases, self.reach, self.r = text, cases, reach, r

    def find(self, px, py):
        if not len(self.x) or not self.ax.bbox.contains(px, py):
            return None
        p = self.ax.transData.transform(np.column_stack([self.x, self.y]))
        d = np.hypot(p[:, 0] - px, p[:, 1] - py)
        d[~np.isfinite(d)] = np.inf
        i = int(d.argmin())
        k = self.ax.figure.dpi / 100
        if d[i] > self.reach * k:
            return None
        head, rows = self.text(i)
        case = self.cases[i] if self.cases is not None and i < len(self.cases) else None
        if case is not None:
            head = f"Case {case}" + (f" · {head}" if head else "")
        return Found(d[i], head, rows, ("dot", *p[i], self.r * k), case)


class Shapes:
    """Filled shapes: bars, slices, boxes. slack widens the target of thin ones."""
    def __init__(self, ax, patches, text, slack=2):
        self.ax, self.patches, self.text, self.slack = ax, patches, text, slack

    def find(self, px, py):
        if not self.ax.bbox.padded(4).contains(px, py):
            return None
        for i, p in enumerate(self.patches):
            box = p.get_window_extent()
            if box.width == 0 and box.height == 0 or not box.padded(self.slack).contains(px, py):
                continue
            path = p.get_path().transformed(p.get_transform())
            if p.__class__.__name__ == "Wedge" and not path.contains_point((px, py)):
                continue
            head, rows = self.text(i)
            corners = path.to_polygons(closed_only=False)
            return Found(0, head, rows, ("poly", corners[0] if corners else box.corners()[[0, 1, 3, 2]]))
        return None


class Cross:
    """Lines over a shared x-axis: a vertical guide with the value of every series."""
    def __init__(self, ax, series, head):
        self.ax, self.series, self.head = ax, [(n, c, np.asarray(x, float), np.asarray(y, float), s)
                                               for n, c, x, y, s in series if len(x)], head

    def find(self, px, py):
        if not self.series or not self.ax.bbox.contains(px, py):
            return None
        tr = self.ax.transData
        x = tr.inverted().transform((px, py))[0]
        allx = np.unique(np.concatenate([s[2] for s in self.series]))
        lo, hi = self.ax.get_xlim()
        allx = allx[(allx >= min(lo, hi)) & (allx <= max(lo, hi))]
        if not len(allx):
            return None
        at = allx[np.abs(allx - x).argmin()]
        rows, dots = [], []
        for name, color, xs, ys, step in self.series:
            i = int(np.searchsorted(xs, at, side="right")) - 1 if step else int(np.abs(xs - at).argmin())
            if i < 0 or (not step and xs[i] != at) or not np.isfinite(ys[i]):
                continue
            rows.append((color, num(ys[i]), name))
            dots.append((*tr.transform((at, ys[i])), color))
        if not rows:
            return None
        gap = min(abs(d[1] - py) for d in dots)
        return Found(20 + min(gap, 1), self.head(at), rows, ("cross", dots[0][0], self.ax.bbox.y0, self.ax.bbox.y1, dots))


# ---------------------------------------------------------------- category labels that never overlap
_NUMERIC = re.compile(r"^[-+]?[\d.,]+%?$|^\d{4}[-/.]\d{1,2}([-/.]\d{1,2})?$|^\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}$")


def _wrap(text, size, room, lines):
    """The text in at most so many lines of the given width in points, or None if it cannot."""
    words, out, cur = re.findall(r"\S+?[/\-](?=\w{3})|\S+\s*|\s+", text), [], ""
    for w in words:
        if cur and _width((cur + w).rstrip(), size) > room:
            out.append(cur.rstrip())
            cur = ""
        cur += w
    out.append(cur.rstrip())
    return "\n".join(out) if len(out) <= lines and all(_width(t, size) <= room for t in out) else None


def _shorten(text, size, room):
    if _width(text, size) <= room:
        return text
    while text and _width(text + "…", size) > room:
        text = text[:-1]
    return text.rstrip() + "…"


def _shorten_all(texts, size, room):
    """Shortened texts that still differ: a beginning that several of them share is left out."""
    out = [_shorten(t, size, room) for t in texts]
    for short in {o for o, t in zip(out, texts) if o != t and out.count(o) > 1}:
        same = [i for i, o in enumerate(out) if o == short]
        shared = os.path.commonprefix([texts[i] for i in same])
        cut = shared.rfind(" ") + 1 or len(shared)          # from the start of the word that differs
        for i in same:
            if cut > 4 and texts[i][cut:]:
                head = texts[i][:min(6, cut)].rstrip() + "…"
                head = head if _width(head, size) < room * 0.4 else "…"
                out[i] = head + _shorten(texts[i][cut:], size, room - _width(head, size))
    return out


class Categories:
    """Labels of a category axis; fit() chooses a layout for the present size and zoom."""
    def __init__(self, ax, which, labels, at=None, angle=None, size=9, all_or_none=False):
        self.ax, self.which, self.labels = ax, which, [str(t).replace("\n", " ") for t in labels]
        self.at = np.arange(len(self.labels), dtype=float) if at is None else np.asarray(at, float)
        self.angle, self.size, self.all_or_none = angle, size, all_or_none
        self.numeric = bool(self.labels) and all(_NUMERIC.match(t.strip()) for t in self.labels if t.strip())
        self.hidden = False
        self.show([], [])

    def show(self, at, labels, angle=0, size=None, ticks=False):
        axis = self.ax.xaxis if self.which == "x" else self.ax.yaxis
        axis.set_minor_locator(NullLocator())
        kw = dict(fontsize=size or self.size, color=INK2)
        if self.which == "x":
            slanted = angle not in (0, 90)
            kw.update(rotation=angle, ha="right" if slanted else "center", va="center" if angle == 90 else "top",
                      rotation_mode="anchor" if slanted else "default")
            if angle == 90:
                kw["va"] = "top"
        self.ax.tick_params(axis=self.which, which="major", length=3 if ticks else 0, pad=4)
        axis.set_ticks(at, labels, **kw)

    def fit(self):
        ax, pt = self.ax, 72 / self.ax.figure.dpi
        lo, hi = sorted(ax.get_xlim() if self.which == "x" else ax.get_ylim())
        seen = [i for i, p in enumerate(self.at) if lo <= p <= hi]
        self.hidden = False
        if not seen:
            return self.show([], [])
        at, text = self.at[seen], [self.labels[i] for i in seen]
        ends = ax.transData.transform([(at[0],) * 2, (at[-1],) * 2])[:, 0 if self.which == "x" else 1]
        axis_len = (ax.bbox.width if self.which == "x" else ax.bbox.height) * pt
        slot = abs(ends[1] - ends[0]) * pt / (len(at) - 1) if len(at) > 1 else axis_len
        (self._fit_x if self.which == "x" else self._fit_y)(at, text, slot)

    def _fit_x(self, at, text, slot):
        size, line = self.size, self.size * 1.3
        widest = max(_width(t, size) for t in text)
        limit = max(60, self.ax.figure.get_figheight() * 72 * 0.34)       # longest slanted label
        if self.angle is None:
            if widest <= slot - 5:
                return self.show(at, text)
            if not self.numeric:
                wrapped = [_wrap(t, size, slot - 5, 3) for t in text]
                if None not in wrapped:
                    return self.show(at, wrapped)
                if slot >= line * 1.2:
                    return self.show(at, _shorten_all(text, size, limit * 1.3), 45)
            angle = 0 if self.numeric else 90
        else:
            angle = self.angle
        need = {0: widest + 9, 90: line * 0.95}.get(angle, line * 1.2)
        short = text if angle == 0 else _shorten_all(text, size, limit if angle == 90 else limit * 1.3)
        if angle == 0 and not self.numeric:     # asked for: shorten rather than overlap
            return self.show(at, [_wrap(t, size, slot - 5, 3) or _shorten(t, size, max(slot - 5, 12)) for t in text]) \
                if slot >= 24 else self._thin(at, text, slot, widest + 9, 0)
        self._thin(at, short, slot, need, angle)

    def _thin(self, at, text, slot, need, angle):
        """Every k-th label, at round numbers if the labels are numbers."""
        k = max(1, math.ceil(need / max(slot, 1e-9)))
        if k == 1:
            return self.show(at, text, angle)
        k = next((n for n in (2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000) if n >= k), k) \
            if not any("-" in t[1:] or "/" in t for t in text) else next((n for n in (2, 3, 6, 12, 24, 36, 60, 120) if n >= k), k)
        start = 0
        try:
            v = [float(t.replace(",", "")) for t in text]
            if all(b - a == 1 for a, b in zip(v, v[1:])):
                start = next(i for i, x in enumerate(v) if x % k == 0)
        except (ValueError, StopIteration):
            pass
        self.show(at[start::k], text[start::k], angle, ticks=True)

    def _fit_y(self, at, text, slot):
        size, room = self.size, self.ax.figure.get_figwidth() * 72 * 0.34
        while size > 6.5 and slot < size * 1.15:
            size -= 0.5
        if slot >= size * 1.15:
            lines = max(1, int(slot / (size * 1.3)))
            return self.show(at, [_wrap(t, size, room, min(lines, 3)) or _shorten(t, size, room) for t in text], size=size)
        if self.all_or_none:
            self.hidden = True
            return self.show([], [])
        k = math.ceil(self.size * 1.3 / max(slot, 1e-9))
        self.show(at[::k], [_shorten(t, self.size, room) for t in text[::k]], ticks=True)


# ---------------------------------------------------------------- figure frame: title, note, legend
def _legend_columns(entries, size, room):
    widest = max(_width(e["text"], size) for e in entries) + 34
    return max(1, min(len(entries), int(room // widest)))


def _arrange(fig):
    """Title, note and legend get the space they need; the plot gets the rest."""
    dpi = fig.dpi
    wpt, hpt = fig.get_figwidth() * 72, fig.get_figheight() * 72
    pad = 8
    for t in fig.frame:
        t.remove()
    fig.frame = []
    top, right, bottom, left = pad, pad, pad - 3, pad - 2
    fs = fig.fs
    title, note = fig.heading
    if fig.block:
        fig.frame.append(fig.text(pad / wpt, 1 - top / hpt, fig.block, fontsize=8, color=INK2, va="top"))
        top += 14
    fig.parts.pop("title", None)
    if title:
        lines = (_wrap(title, fs + 3, (wpt - 2 * pad) * 0.94, 99) or _shorten(title, fs + 3, wpt - 2 * pad)).split("\n")
        t = fig.text(pad / wpt, 1 - top / hpt, "\n".join(lines[:3]), fontsize=fs + 3, fontweight="semibold", color=INK,
                     va="top", ha="left", linespacing=1.2)
        fig.frame.append(t)
        fig.parts["title"] = t
        top += (fs + 3) * 1.22 * min(len(lines), 3) + 3
    if note:
        text = _wrap(note, fs, wpt - 2 * pad, 99) or note
        fig.frame.append(fig.text(pad / wpt, 1 - top / hpt, text, fontsize=fs, color=INK2, va="top", linespacing=1.25))
        top += fs * 1.3 * (text.count("\n") + 1) + 2
    fig.legend_keys = []
    entries, where = fig.entries, fig.legend_at
    if entries and where != "None":
        size = fs if len(entries) <= 16 else max(6.5, fs - 1.5)
        heads = fig.legend_title
        if where == "Automatic":
            widest = max(_width(e["text"], size) for e in entries)
            where = "Right" if widest < wpt * 0.24 or len(entries) > 8 else "Bottom"
        handles = [e["handle"] for e in entries]
        if where == "Right":
            texts = [_wrap(e["text"], size, wpt * 0.24, 3) or _shorten(e["text"], size, wpt * 0.24) for e in entries]
            per = max(4, int((hpt - top - 20) / (size * 1.55)))
            cols, loc = math.ceil(len(entries) / per), "upper right"
            anchor = (1 - pad / 2 / wpt, 1 - (top + 2) / hpt)
        else:
            texts = [_shorten(e["text"], size, wpt - 60) for e in entries]
            cols = _legend_columns([dict(e, text=t) for e, t in zip(entries, texts)], size, wpt - 2 * pad)
            loc = "upper left" if where == "Top" else "lower left"
            anchor = ((pad - 4) / wpt, 1 - top / hpt) if where == "Top" else ((pad - 4) / wpt, 2 / hpt)
        kw = dict(ncols=cols, fontsize=size, title=heads or None, title_fontsize=size, frameon=False, labelcolor=INK2,
                  borderpad=0.2, handlelength=1.6, handletextpad=0.6, columnspacing=1.4, labelspacing=0.45,
                  alignment="left", borderaxespad=0)
        host = fig.axes[0] if where == "Inside" else fig
        if where == "Inside":
            leg = host.legend(handles, texts, loc="best", **{**kw, "frameon": True, "framealpha": 0.9, "edgecolor": GRID,
                                                            "borderpad": 0.5, "borderaxespad": 0.6, "ncols": 1})
        else:
            leg = fig.legend(handles, texts, loc=loc, bbox_to_anchor=anchor, bbox_transform=fig.transFigure, **kw)
        leg.get_title().set_color(INK)
        for e, h, t in zip(entries, leg.legend_handles, leg.get_texts()):
            if e.get("off"):
                h.set_alpha(0.25)
                t.set_alpha(0.45)
            if e.get("name") is not None:
                fig.legend_keys.append(((h, t), e["name"]))
        fig.frame.append(leg)
        if where != "Inside":
            box = leg.get_window_extent(fig.canvas.get_renderer())
            if where == "Right":
                right += box.width * 72 / dpi + 8
            elif where == "Top":
                top += box.height * 72 / dpi + 4
            else:
                bottom += box.height * 72 / dpi + 4
    fig.get_layout_engine().set(rect=(left / wpt, bottom / hpt, max(0.2, 1 - (left + right) / wpt),
                                      max(0.2, 1 - (top + bottom) / hpt)), w_pad=0, h_pad=0.03, wspace=0, hspace=0)
    for c in fig.categories:
        c.show([], [])
    fig.draw_without_rendering()
    for c in fig.categories:
        c.fit()
    if fig.categories:
        fig.draw_without_rendering()
        for c in fig.categories:        # long labels on the other axis change the room there is
            c.fit()
    _drop_overlaps(fig)


def _drop_overlaps(fig):
    """Hides value labels that would touch another one or stick out of their own bar segment.
    A label can have other places to try (t.places) and a shape it must fit in (t.inside)."""
    if not fig.value_labels:
        return
    if fig.categories:
        fig.draw_without_rendering()
    kept, r = np.zeros((0, 4)), fig.canvas.get_renderer()
    for t in fig.value_labels:
        t.set_visible(len(fig.value_labels) <= 3000)
        if not t.get_visible():
            continue
        inside = getattr(t, "inside", None)
        for place in getattr(t, "places", None) or [None]:
            if place:
                (dx, dy), ha, va = place
                t.xyann = (dx, dy)
                t.set(ha=ha, va=va)
            b = t.get_window_extent(r)
            free = not len(kept) or not ((b.x0 < kept[:, 2] + 1) & (b.x1 > kept[:, 0] - 1)
                                         & (b.y0 < kept[:, 3]) & (b.y1 > kept[:, 1])).any()
            if free and inside is not None:
                box = inside.get_window_extent(r)
                free = b.width <= box.width - 3 and b.height <= box.height
            if free:
                kept = np.vstack([kept, [b.x0, b.y0, b.x1, b.y1]])
                break
        t.set_visible(bool(free))


# ---------------------------------------------------------------- public functions
def has_data(spec):
    """False when there is nothing to draw, e.g. every value is missing."""
    def any_finite(vals):
        v = np.asarray(list(vals), dtype=float)
        return bool(np.isfinite(v).any())
    t = spec["type"]
    if t in ("bar", "line", "pie"):
        ok = bool(spec["cats"]) and any(any_finite(vals) for _, vals in spec["series"])
        return ok and (t != "pie" or float(np.nansum(np.asarray(spec["series"][0][1], dtype=float))) > 0)
    if t in ("hist", "qq"):
        return any_finite(spec["values"])
    if t in ("scatter", "box"):
        return any(any_finite(g[1]) for g in spec["groups"])
    if t == "errorbar":
        return any_finite(spec["means"])
    return True


def _message(text, size, dpi=100):
    fig = _figure(size or SIZES["Normal"], 9, dpi)
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=10, color=INK2, wrap=True)
    fig.arrange = lambda: None
    return fig


def _figure(size, fs, dpi=100):
    fig = Figure(figsize=size, dpi=dpi, layout="constrained")
    FigureCanvasAgg(fig)
    fig.fs, fig.heading, fig.block, fig.entries = fs, ("", ""), "", []
    fig.legend_at, fig.legend_title, fig.frame, fig.legend_keys = "Automatic", None, [], []
    fig.categories, fig.value_labels, fig.hits, fig.parts, fig.home = [], [], [], {}, []
    fig.arrange = lambda: _arrange(fig)
    return fig


def option(spec, key, default=None):
    """The chart's own setting, else the user's setting for all charts, else the default."""
    v = spec.get(key)
    if v is None:
        v = STYLE.get(key)
    return default if v is None else v


def render(spec, size=None, block="", dpi=100, exact=False):
    """Figure for a chart specification; a figure with a short message if there is nothing to draw.
    Charts with many rows get higher than size, unless exact is set."""
    try:
        if has_data(spec):
            return Drawing(spec, size, block, dpi, exact).fig
        text = "There are no valid data to plot."
    except Exception as e:  # noqa: BLE001 - a chart must not stop the rest of the output
        failures.append(e)
        text = f"This chart could not be drawn with these data.\n({type(e).__name__}: {e})"
    return _message(text, size, dpi)


def series_names(spec):
    """Names of the series that have their own colour, in order."""
    t = spec["type"]
    if t in ("bar", "line"):
        return [str(n) for n, _ in spec["series"]]
    if t == "pie":
        return [str(c) for c in spec["cats"]]
    if t in ("scatter",):
        return [str(g[0]) for g in spec["groups"]]
    if t == "lines":
        return [str(s.get("name") or "") for s in spec["series"]]
    return []


def table(spec):
    """The numbers behind a chart: (headings, rows)."""
    t, x, y = spec["type"], spec.get("xlabel") or "", spec.get("ylabel") or "Value"
    if t in ("bar", "line", "pie"):
        many = len(spec["series"]) > 1
        return [x or "Category"] + [str(n) if many else (y if t != "pie" else "Value") for n, _ in spec["series"]], \
            [[c] + [v[i] for _, v in spec["series"]] for i, c in enumerate(spec["cats"])]
    if t in ("hist", "qq"):
        return [x or "Value"], [[v] for v in spec["values"]]
    if t == "scatter":
        return [spec.get("legend_title") or "Group", x or "X", y], \
            [[g[0], a, b] for g in spec["groups"] for a, b in zip(g[1], g[2])]
    if t == "box":
        return [x or "Group", y], [[g[0], v] for g in spec["groups"] for v in g[1]]
    if t == "errorbar":
        return [x or "Category", "Mean", "Lower", "Upper"], [list(r) for r in zip(spec["cats"], spec["means"], spec["lo"], spec["hi"])]
    if t == "lines":
        rows = [["Observed", a, b] for a, b in zip(*spec["points"])] if spec.get("points") else []
        return ["Series", x or "X", y], rows + [[s.get("name") or "", a, b] for s in spec["series"] for a, b in zip(s["x"], s["y"])]
    if t == "biplot":
        return ["Set", "Point", x, y], [[n, *r] for n, k in zip(spec["names"], ("rows", "cols")) for r in zip(*spec[k])]
    if t == "forest":
        fn = math.exp if spec.get("exp") else float
        return ["Study", "Estimate", "Lower", "Upper"], \
            [[a, fn(b), fn(c), fn(d)] for a, b, c, d in zip(spec["labels"], spec["est"], spec["lo"], spec["hi"])]
    if t == "control":
        lab = spec.get("x") or range(1, len(spec["y"]) + 1)
        return [x or "Case", y, "Center", "LCL", "UCL"], [list(r) for r in zip(lab, spec["y"], spec["center"], spec["lcl"], spec["ucl"])]
    if t == "acf":
        return [x or "Lag", y, "Lower limit", "Upper limit"], [list(r) for r in zip(spec["lags"], spec["values"], spec["lower"], spec["upper"])]
    if t == "dendrogram":
        return ["Cluster 1", "Cluster 2", "Distance", "Cases"], [list(r) for r in np.asarray(spec["linkage"], float).tolist()]
    return [], []


# ---------------------------------------------------------------- drawing
class Drawing:
    def __init__(self, spec, size=None, block="", dpi=100, exact=False):
        self.spec = s = self.ordered(spec)
        self.kind = s["type"]
        self.fs = float(option(s, "font_size", 9))
        self.flip = s.get("orientation") == "h" and self.kind in ("bar", "box", "errorbar")
        self.fig = fig = _figure(size if exact else self.figure_size(size), self.fs, dpi)
        self.ax = ax = fig.add_subplot(111)
        self.hidden = set(s.get("hidden") or [])
        self.note = []
        self.decimals = None
        self.color = option(s, "color") or self.palette(1)[0]
        fig.block = block
        fig.legend_at = option(s, "legend", "Automatic")
        fig.legend_title = s.get("legend_title")
        ax.tick_params(length=0, pad=4, labelsize=self.fs, labelcolor=INK2)
        for side in ax.spines:
            ax.spines[side].set_visible(side == "bottom")
            ax.spines[side].set_color(AXIS)
        ax.set_axisbelow(True)
        self.value_axis = "x" if self.flip else "y"
        self.grid_axes = self.value_axis
        getattr(self, "draw_" + self.kind)(ax)
        if self.kind != "pie":
            self.finish_axes(ax)
        note = " · ".join(self.note) if option(s, "summary", True) else ""
        fig.heading = (s.get("title") or "", s.get("subtitle") or note)
        fig.home = [(ax.get_xlim(), ax.get_ylim())]
        fig.arrange()

    # ---- preparation
    @staticmethod
    def ordered(spec):
        """A copy with the categories in the chosen order."""
        s, how = dict(spec), spec.get("order")
        t = s["type"]
        if not how or t not in ("bar", "line", "pie", "box", "errorbar"):
            return s
        cats = [str(g[0]) for g in s["groups"]] if t == "box" else [str(c) for c in s["cats"]]
        if how == "name":
            key = [[(0, float(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"(\d+)", c.lower()) if p] for c in cats]
        else:
            if t == "box":
                v = [np.nanmedian(g[1]) if len(g[1]) else np.nan for g in s["groups"]]
            elif t == "errorbar":
                v = s["means"]
            else:
                v = np.nansum(np.array([list(vals) for _, vals in s["series"]], float), axis=0)
            v = np.nan_to_num(np.asarray(v, float), nan=-np.inf)
            key = list(-v if how == "largest" else v)
        idx = sorted(range(len(cats)), key=lambda i: key[i])
        pick = lambda seq: [seq[i] for i in idx]  # noqa: E731
        if t == "box":
            s["groups"] = pick(s["groups"])
            if s.get("cases"):
                s["cases"] = pick(s["cases"])
        elif t == "errorbar":
            s.update({k: pick(s[k]) for k in ("cats", "means", "lo", "hi")})
        else:
            s["cats"], s["series"] = pick(s["cats"]), [(n, pick(list(v))) for n, v in s["series"]]
        return s

    def figure_size(self, size):
        s = self.spec
        if size is None:
            chosen = option(s, "size", "Normal")
            size = SIZES.get(chosen, SIZES["Normal"]) if isinstance(chosen, str) else tuple(chosen)
            if not isinstance(chosen, str):
                return size
        w, h = size
        rows = 0
        if self.flip:
            n = len(s["groups"] if self.kind == "box" else s["cats"])
            k = len(s["series"]) if self.kind == "bar" and not s.get("stacked") else 1
            rows = n * max(0.26, 0.13 * k)
        elif self.kind == "forest":
            rows = len(s["labels"]) * 0.24
        elif self.kind == "dendrogram":
            rows = (len(s["linkage"]) + 1) * 0.155
        return w, max(h, min(rows + 1.3, 12))

    def palette(self, n):
        name = option(self.spec, "palette", "Standard")
        if name == "Shades of blue":
            return [_BLUES[round(i * (len(_BLUES) - 1) / max(n - 1, 1))] if n > 1 else PALETTE[0] for i in range(n)]
        base = _GREYS if name.startswith("Greys") else PALETTE
        return [base[i % len(base)] for i in range(n)]

    def looks(self, names):
        """Colour, pattern, marker and dash of each series; a series keeps its look when others are hidden."""
        n = len(names)
        own = self.spec.get("series_colors") or {}
        grey = option(self.spec, "palette", "").startswith("Greys")
        out = []
        for i, (name, c) in enumerate(zip(names, self.palette(n))):
            again = i // (len(_GREYS) if grey else len(PALETTE))
            out.append({"color": own.get(name) or (self.color if n == 1 else c),
                        "hatch": HATCHES[(i if grey else again) % len(HATCHES)] or None,
                        "marker": MARKERS[i % len(MARKERS)] if n > 3 or grey else "o",
                        "dash": DASHES[(i if grey else again) % len(DASHES)], "off": name in self.hidden})
        return out

    def entry(self, text, look, kind, name=None):
        if kind == "patch":
            h = Patch(facecolor=look["color"], hatch=look.get("hatch"), edgecolor="white", linewidth=0)
        elif kind == "dot":
            h = Line2D([], [], ls="none", marker=look.get("marker", "o"), color=look["color"], ms=6)
        else:
            h = Line2D([], [], color=look["color"], ls=look.get("dash", "-"), lw=2, marker=look.get("show_marker"), ms=5)
        self.fig.entries.append({"text": text or "(no name)", "handle": h, "off": look.get("off"), "name": name})

    # ---- axes
    def finish_axes(self, ax):
        s, flip = self.spec, self.flip
        for key, side in (("xlabel", "y" if flip else "x"), ("ylabel", "x" if flip else "y")):
            text = s.get(key)
            if text:
                axis = ax.xaxis if side == "x" else ax.yaxis
                room = (self.fig.get_figwidth() if side == "x" else self.fig.get_figheight()) * 72 * (0.8 if side == "x" else 0.7)
                axis.set_label_text(_wrap(str(text), self.fs, room, 3) or _shorten(str(text), self.fs, room), fontsize=self.fs, color=INK2)
                axis.labelpad = 6
                self.fig.parts[key] = axis.label
        numeric = [a for a in "xy" if not any(c.which == a for c in self.fig.categories)]
        for a in numeric:
            axis = ax.xaxis if a == "x" else ax.yaxis
            value = a == self.value_axis or a == "y"
            lo, hi = (s.get("ymin"), s.get("ymax")) if value else (s.get("xmin"), s.get("xmax"))
            if s.get("ylog" if value else "xlog") and self.kind not in ("forest", "acf", "dendrogram"):
                if self.smallest(a) > 0:
                    (ax.set_xscale if a == "x" else ax.set_yscale)("log")
                else:
                    self.note.append("No log scale: some values are zero or negative")
            log = (ax.get_xscale() if a == "x" else ax.get_yscale()) == "log"
            if lo is not None or hi is not None:
                now = ax.get_xlim() if a == "x" else ax.get_ylim()
                new = [now[0] if lo is None or (log and lo <= 0) else lo, now[1] if hi is None else hi]
                if new[0] < new[1]:
                    (ax.set_xlim if a == "x" else ax.set_ylim)(*new)
            if log:
                span = np.log10(max(now_ := (ax.get_xlim() if a == "x" else ax.get_ylim()))) - np.log10(max(min(now_), 1e-300))
                axis.set_major_locator(LogLocator(subs=(1, 2, 5) if span < 2.5 else (1,), numticks=12))
                axis.set_minor_formatter(NullFormatter())
                axis.set_minor_locator(NullLocator())
                axis.set_major_formatter(lambda x, pos=None: num(x))
            else:
                axis.set_major_locator(MaxNLocator(nbins=9 if a == "x" else 7, steps=[1, 2, 2.5, 5, 10],
                                                   integer=getattr(self, "whole_" + a, False), min_n_ticks=3))
                axis.set_major_formatter(Numbers())
        grid = option(s, "grid", True)
        if grid:
            which = "xy" if grid == "both" else self.grid_axes
            for a in which:
                ax.grid(True, axis=a, color=GRID, lw=0.8)
        if s.get("ref") is not None:
            self.guide(ax, float(s["ref"]), s.get("ref_label"))

    def smallest(self, a):
        vals = []
        for h in self.fig.hits:
            if isinstance(h, Dots):
                vals.append(h.x if a == "x" else h.y)
            elif isinstance(h, Cross):
                vals += [q[2] if a == "x" else q[3] for q in h.series]
        vals += [np.asarray(getattr(self, "values", []), float)] if a == self.value_axis or self.kind == "hist" else []
        v = np.concatenate([np.ravel(x) for x in vals]) if vals else np.array([0.0])
        v = v[np.isfinite(v)]
        return v.min() if len(v) else 0

    def guide(self, ax, value, label=None):
        """A dashed reference line across the plot, with its name and value."""
        text = f"{label} {num(value)}" if label else num(value)
        kw = dict(color=INK2, lw=1.3, ls=(0, (5, 3)), zorder=2.5)
        note = dict(fontsize=self.fs - 1, color=INK2, textcoords="offset points", annotation_clip=False,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8), zorder=6)
        if self.flip or self.kind == "forest":
            ax.axvline(value, **kw)
            ax.annotate(text, (value, 1), xycoords=("data", "axes fraction"), xytext=(3, -2), va="top", **note)
        else:
            ax.axhline(value, **kw)
            ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(-2, 2), ha="right", va="bottom", **note)

    def categories(self, ax, labels, which=None, at=None, **kw):
        which = which or ("y" if self.flip else "x")
        self.fig.categories.append(Categories(ax, which, labels, at, self.spec.get("label_angle"), self.fs, **kw))
        n = len(labels)
        if at is None:
            if which == "x":
                ax.set_xlim(-0.6, n - 0.4)
            else:
                ax.set_ylim(n - 0.4, -0.6)

    def bar_width(self, n):
        """Share of the space of a category; never wider than about 60 pixels unless asked for."""
        if self.spec.get("bar_width"):
            return min(1.0, max(0.05, float(self.spec["bar_width"])))
        room = (self.fig.get_figheight() * 0.7 if self.flip else self.fig.get_figwidth() * 0.82) * 100 / max(n, 1)
        return min(0.78, 62 / room)

    def label_text(self, v):
        """A value label; all labels of a chart get the same number of decimals."""
        d = self.spec.get("label_decimals")
        if d is None and self.decimals is None:
            s = self.spec
            vals = [float(x) for x in (s["means"] if self.kind == "errorbar" else [x for _, w in s["series"] for x in w] if "series" in s else [])
                    if x is not None and np.isfinite(x)]
            top = max(map(abs, vals), default=0)
            whole = all(x.is_integer() for x in vals)
            self.decimals = 0 if whole or not top else min(6, max(0, 3 - math.floor(math.log10(top))))
        return num(v, self.decimals if d is None else d)

    # ---- bar and line
    def shown_series(self):
        series = [(str(n), np.array([np.nan if x is None else x for x in v], float)) for n, v in self.spec["series"]]
        looks = self.looks([n for n, _ in series])
        return [(n, v, k) for (n, v), k in zip(series, looks)]

    def draw_bar(self, ax):
        s, cats = self.spec, [str(c) for c in self.spec["cats"]]
        series = self.shown_series()
        for name, _, look in series:
            if len(series) > 1:
                self.entry(name, look, "patch", name)
        vis = [q for q in series if not q[2]["off"]]
        n, stacked = len(cats), s.get("stacked")
        pos, k = np.arange(n), len(vis)
        full = {name: v for name, v, _ in vis}
        total = np.nansum([np.abs(v) for v in full.values()], axis=0) if k else np.zeros(n)
        if stacked == "percent":
            vis = [(name, np.divide(100 * np.nan_to_num(v), total, out=np.zeros(n), where=total > 0), look) for name, v, look in vis]
            self.spec["ylabel"] = "Percent"
        width = self.bar_width(n) if stacked or k == 1 else (s.get("bar_width") or min(0.84, 0.3 * k + 0.2))
        each = width if stacked else width / max(k, 1)
        up, down = np.zeros(n), np.zeros(n)
        patches, info = [], []
        labels_on = option(s, "data_labels")
        if labels_on is None:
            labels_on = n * (1 if stacked else k) <= 8 and not stacked
        draw = ax.barh if self.flip else ax.bar
        for i, (name, v, look) in enumerate(vis):
            v0 = np.nan_to_num(v)
            at = pos if stacked else pos - width / 2 + each * (i + 0.5)
            base = np.where(v0 >= 0, up, down) if stacked else np.zeros(n)
            kw = {"left" if self.flip else "bottom": base, "height" if self.flip else "width": each}
            thin = each * n > 0 and n * (1 if stacked else k) > 60
            bars = draw(at, v0, color=look["color"], hatch=look["hatch"], edgecolor="white",
                        linewidth=0 if thin else 1.0, zorder=2, **kw)
            if stacked:
                up, down = np.where(v0 >= 0, up + v0, up), np.where(v0 < 0, down + v0, down)
            patches += list(bars)
            info += [(name, c, v[j], full[name][j], total[j], look["color"]) for j, c in enumerate(cats)]
            if labels_on:
                for j in range(n):
                    if np.isfinite(v[j]) and (v[j] or not stacked):
                        self.bar_label(ax, at[j], base[j], v[j], stacked, look["color"], bars[j])
        self.values = np.concatenate([v for _, v, _ in vis]) if k else np.zeros(1)
        y = s.get("ylabel") or "Value"

        def text(i):
            name, cat, v, raw, tot, color = info[i]
            many = len(series) > 1
            rows = [(color if many else None, num(raw) if stacked == "percent" else num(v), name if many else y)]
            if stacked == "percent":
                rows.append((None, f"{v:.1f}%", f"of {num(tot)}"))
            elif re.match(r"(?i)(count|frequency)", y):
                whole = np.nansum(full[name]) if not many or not stacked else tot
                if whole:
                    rows.append((None, f"{100 * raw / whole:.1f}%", f"of {name}" if many and not stacked else "of total"))
            return cat, rows
        self.fig.hits.append(Shapes(ax, patches, text))
        ax.axvline(0, color=AXIS, lw=1, zorder=2.2) if self.flip else ax.axhline(0, color=AXIS, lw=1, zorder=2.2)
        if self.flip:
            ax.spines["bottom"].set_visible(False)
        self.categories(ax, cats)
        setattr(self, "whole_" + self.value_axis, bool(np.all(np.mod(np.nan_to_num(self.values), 1) == 0)) and stacked != "percent")
        if stacked == "percent":
            (ax.set_xlim if self.flip else ax.set_ylim)(0, 100)
        else:
            (ax.margins)(**{self.value_axis: 0.08})

    def bar_label(self, ax, at, base, v, stacked, color, bar=None):
        end = base + v
        if stacked:
            xy, off, ha, va, col = ((base + v / 2, at) if self.flip else (at, base + v / 2)), (0, 0), "center", "center", _on(color)
        elif self.flip:
            xy, off, ha, va, col = (end, at), (3 if v >= 0 else -3, 0), "left" if v >= 0 else "right", "center", INK
        else:
            xy, off, ha, va, col = (at, end), (0, 2 if v >= 0 else -2), "center", "bottom" if v >= 0 else "top", INK
        text = f"{v:.{self.spec.get('label_decimals') or 0}f}%" if stacked == "percent" else self.label_text(v)
        t = ax.annotate(text, xy, textcoords="offset points", xytext=off, ha=ha, va=va, fontsize=self.fs - 0.5, color=col, zorder=5,
                        path_effects=None if stacked else HALO)
        t.inside = bar if stacked else None
        self.fig.value_labels.append(t)

    def draw_line(self, ax):
        s, cats = self.spec, [str(c) for c in self.spec["cats"]]
        series, x = self.shown_series(), np.arange(len(cats))
        dots = len(cats) <= 30
        shown = []
        for name, v, look in series:
            look["show_marker"] = look["marker"] if dots else None
            if len(series) > 1:
                self.entry(name, look, "line", name)
            if look["off"]:
                continue
            ax.plot(x, v, color=look["color"], ls=look["dash"], lw=s.get("line_width") or 2, zorder=3, solid_capstyle="round",
                    solid_joinstyle="round", marker=look["show_marker"], ms=7, mec="white", mew=1.2)
            shown.append((name, look["color"], x, v, False))
            if option(s, "data_labels", len(cats) * len(series) <= 8):
                for xi, vi in zip(x, v):
                    if np.isfinite(vi):
                        self.fig.value_labels.append(ax.annotate(self.label_text(vi), (xi, vi), textcoords="offset points", xytext=(0, 7),
                                                                 ha="center", va="bottom", fontsize=self.fs - 0.5, color=INK, zorder=5))
        self.values = np.concatenate([q[3] for q in shown]) if shown else np.zeros(1)
        y = s.get("ylabel") or "Value"
        if len(series) == 1:
            shown = [(y, *q[1:]) for q in shown]
        self.fig.hits.append(Cross(ax, shown, lambda at: cats[int(round(at))]))
        self.categories(ax, cats)
        ax.margins(y=0.12)

    def draw_pie(self, ax):
        s, cats = self.spec, [str(c) for c in self.spec["cats"]]
        vals = np.nan_to_num(np.asarray(s["series"][0][1], dtype=float)).clip(0)
        looks, share = self.looks(cats), 100 * vals / vals.sum()
        direct = len(cats) <= 6 and share[vals > 0].min() >= 4 and option(s, "legend", "Automatic") == "Automatic"
        out = ax.pie(vals, colors=[k["color"] for k in looks], startangle=90, counterclock=False, radius=1,
                     labels=[_wrap(c, self.fs, 110, 3) or _shorten(c, self.fs, 110) for c in cats] if direct else None,
                     labeldistance=1.08, textprops={"fontsize": self.fs, "color": INK2},
                     wedgeprops={"edgecolor": "white", "linewidth": 1.5, **({"width": 0.42} if s.get("donut") else {})})
        wedges = out[0] if isinstance(out, tuple) else out.wedges
        d = s.get("label_decimals")
        for w, k, p, v in zip(wedges, looks, share, vals):
            w.set_hatch(k["hatch"])
            if p >= 4.5 and not k["hatch"] and option(s, "data_labels", True):
                a, r = math.radians((w.theta1 + w.theta2) / 2), 0.79 if s.get("donut") else 0.68
                ax.text(r * math.cos(a), r * math.sin(a), f"{p:.{1 if d is None else d}f}%", ha="center", va="center",
                        fontsize=self.fs, color=_on(k["color"]))
        if not direct:
            for c, k, p in zip(cats, looks, share):
                self.entry(f"{c}  {p:.1f}%", k, "patch")
        ax.set_aspect("equal")
        self.fig.hits.append(Shapes(ax, wedges, lambda i: (cats[i], [(looks[i]["color"], num(vals[i]), "Value"), (None, f"{share[i]:.1f}%", "of total")])))

    # ---- distributions
    def bins(self, v):
        """Round bin limits; whole numbers with a small range get a bar each."""
        lo, hi, k = v.min(), v.max(), self.spec.get("bins")
        if k:
            return np.histogram_bin_edges(v, bins=int(k))
        if lo == hi:
            return np.array([lo - 0.5, lo + 0.5])
        if np.all(np.mod(v, 1) == 0) and hi - lo <= 24:
            return np.arange(lo - 0.5, hi + 1)
        raw = np.diff(np.histogram_bin_edges(v, bins="auto")[:2])[0]
        raw = max(raw, (hi - lo) / 60)
        ten = 10 ** math.floor(math.log10(raw))
        w = min((m * ten for m in (1, 2, 2.5, 5, 10)), key=lambda c: abs(math.log(c / raw)))
        if np.all(np.mod(v, 1) == 0):
            w = max(1, round(w))
        first = math.floor(lo / w)
        return np.arange(first, math.floor(hi / w) + 2) * w

    def draw_hist(self, ax):
        s = self.spec
        v = np.asarray(s["values"], dtype=float)
        v = v[np.isfinite(v)]
        edges = self.bins(v)
        n, _, bars = ax.hist(v, bins=edges, color=self.color, edgecolor="white", linewidth=1 if len(edges) < 80 else 0, zorder=2)
        mean, sd = v.mean(), v.std(ddof=1) if len(v) > 1 else 0
        if s.get("normal") and sd > 0:
            xs = np.linspace(edges[0], edges[-1], 240)
            ax.plot(xs, stats.norm.pdf(xs, mean, sd) * len(v) * np.diff(edges[:2])[0], color=INK, lw=1.6, zorder=3)
        if s.get("mean_line"):
            ax.axvline(mean, color=INK2, lw=1.3, ls=(0, (5, 3)), zorder=4)
        if option(s, "data_labels", False):
            for x, k in zip((edges[:-1] + edges[1:]) / 2, n):
                if k:
                    self.bar_label(ax, x, 0, k, False, self.color)
        self.note += [f"Mean = {mean:,.2f}", f"Std. Dev. = {sd:,.3f}", f"N = {len(v):,}"]
        self.whole_y = True
        self.values = v
        ints = np.all(np.mod(v, 1) == 0) and np.isclose(np.diff(edges[:2])[0], 1)
        self.fig.hits.append(Shapes(ax, list(bars), lambda i: (
            num(edges[i] + 0.5) if ints else f"{num(edges[i])} to {num(edges[i + 1])}",
            [(None, num(n[i]), "cases"), (None, f"{100 * n[i] / len(v):.1f}%", "of total")])))
        self.spec["ylabel"] = s.get("ylabel") or "Frequency"
        ax.margins(y=0.06)

    def draw_box(self, ax):
        s = self.spec
        names, cases = [str(g[0]) for g in s["groups"]], s.get("cases")
        data = [np.asarray(g[1], float) for g in s["groups"]]
        shown = [i for i, d in enumerate(data) if len(d)]
        width = s.get("bar_width") or min(0.55, self.bar_width(len(names)))
        bp = ax.boxplot([data[i] for i in shown], positions=shown, whis=1.5, patch_artist=True, showfliers=False, widths=width,
                        orientation="horizontal" if self.flip else "vertical", showmeans=bool(s.get("means")),
                        manage_ticks=False, medianprops={"color": INK, "linewidth": 2, "solid_capstyle": "butt"},
                        boxprops={"facecolor": _tint(self.color, 0.35), "edgecolor": self.color, "linewidth": 1.4},
                        whiskerprops={"color": self.color, "linewidth": 1.4}, capprops={"color": self.color, "linewidth": 1.4},
                        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": INK, "markersize": 5})
        info, far = [], []
        for i in shown:
            d = data[i]
            q1, med, q3 = np.percentile(d, [25, 50, 75])
            iqr = q3 - q1
            inside = d[(d >= q1 - 1.5 * iqr) & (d <= q3 + 1.5 * iqr)]
            info.append((names[i], [(None, num(med), "median"), (None, f"{num(q1)} to {num(q3)}", "middle half"),
                                    (None, f"{num(inside.min())} to {num(inside.max())}", "whiskers"),
                                    (None, num(d.mean()), "mean"), (None, f"{len(d):,}", "cases")]))
            out = np.where((d < q1 - 1.5 * iqr) | (d > q3 + 1.5 * iqr))[0]
            extreme = (d < q1 - 3 * iqr) | (d > q3 + 3 * iqr)
            far += [(i, d[j], bool(extreme[j]), cases[i][j] if cases else None, j) for j in out]
        if s.get("points"):
            rng = np.random.default_rng(0)
            for i in shown:
                d = np.delete(data[i], [q[4] for q in far if q[0] == i])
                at = i + rng.uniform(-0.3, 0.3, len(d)) * width
                xy = (d, at) if self.flip else (at, d)
                ax.scatter(*xy, s=12, color=self.color, alpha=max(0.15, min(0.6, 60 / len(data[i]))), lw=0, zorder=3)
        for ext, mark, size in ((False, "o", 22), (True, "*", 48)):
            sel = [q for q in far if q[2] is ext]
            if sel:
                a, b = [q[0] for q in sel], [q[1] for q in sel]
                ax.scatter(*((b, a) if self.flip else (a, b)), s=size, marker=mark, facecolor="white" if not ext else self.color,
                           edgecolor=self.color, linewidth=1.2, zorder=4)
        if far:
            a, b = [q[0] for q in far], [q[1] for q in far]
            x, y = (b, a) if self.flip else (a, b)
            self.fig.hits.append(Dots(ax, x, y, lambda k: (names[far[k][0]], [(None, num(far[k][1]), "extreme value" if far[k][2] else "outlier")]),
                                      [q[3] for q in far] if cases else None))
            if cases and len(far) <= 15 and option(s, "case_labels", True):
                for q, xx, yy in zip(far, x, y):
                    self.fig.value_labels.append(ax.annotate(str(q[3]), (xx, yy), textcoords="offset points", fontsize=self.fs - 1.5, color=INK2,
                                                             xytext=(0, 6) if self.flip else (6, 0), va="bottom" if self.flip else "center",
                                                             ha="center" if self.flip else "left"))
        self.fig.hits.append(Shapes(ax, bp["boxes"], lambda i: info[i]))
        self.values = np.concatenate([data[i] for i in shown])
        self.categories(ax, names)
        ax.margins(**{self.value_axis: 0.06})

    def draw_errorbar(self, ax):
        s, cats = self.spec, [str(c) for c in self.spec["cats"]]
        m, lo, hi = (np.asarray(s[k], float) for k in ("means", "lo", "hi"))
        x, err = np.arange(len(cats)), [m - lo, hi - m]
        kw = dict(fmt="none", ecolor=self.color, capsize=5, elinewidth=s.get("line_width") or 2, capthick=2, zorder=3)
        ax.errorbar(*((m, x) if self.flip else (x, m)), **{"xerr" if self.flip else "yerr": err}, **kw)
        ax.scatter(*((m, x) if self.flip else (x, m)), s=62, color=self.color, edgecolor="white", linewidth=1.5, zorder=4)
        if option(s, "data_labels", False):
            for a, v in zip(x, m):
                self.fig.value_labels.append(ax.annotate(self.label_text(v), (v, a) if self.flip else (a, v), textcoords="offset points",
                                                         xytext=(0, 8) if self.flip else (9, 0), va="bottom" if self.flip else "center",
                                                         ha="center" if self.flip else "left", fontsize=self.fs - 0.5, color=INK))
        px, py = (m, x) if self.flip else (x, m)
        self.fig.hits.append(Dots(ax, px, py, lambda i: (cats[i], [(None, num(m[i]), "mean"), (None, f"{num(lo[i])} to {num(hi[i])}", "interval")]), reach=26))
        self.values = np.r_[lo, hi]
        self.categories(ax, cats)
        ax.margins(**{self.value_axis: 0.08})

    def dots(self, ax, x, y, look, n, **kw):
        """Points that stay readable from ten to a hundred thousand."""
        size = self.spec.get("marker_size") or (34 if n < 150 else 24 if n < 600 else 14 if n < 3000 else 6)
        alpha = self.spec.get("alpha") or (0.85 if n < 150 else 0.6 if n < 600 else 0.4 if n < 3000 else 0.2)
        ax.scatter(x, y, s=size, alpha=alpha, color=look["color"], marker=look["marker"], zorder=3,
                   edgecolor="white" if n < 600 else "none", linewidth=0.6 if n < 600 else 0, **kw)

    def draw_scatter(self, ax):
        s = self.spec
        groups = [(str(g[0]), np.asarray(g[1], float), np.asarray(g[2], float)) for g in s["groups"]]
        looks, many = self.looks([g[0] for g in groups]), len(groups) > 1
        cases, n = s.get("cases"), sum(len(g[1]) for g in groups)
        xl, yl = s.get("xlabel") or "x", s.get("ylabel") or "y"
        vis = []
        for i, ((name, x, y), look) in enumerate(zip(groups, looks)):
            if many:
                self.entry(name, look, "dot", name)
            if look["off"]:
                continue
            vis.append((name, x, y, look))
            self.dots(ax, x, y, look, n)
            self.fig.hits.append(Dots(ax, x, y, lambda k, name=name, x=x, y=y, look=look: (
                name if many else "", [(look["color"] if many else None, num(x[k]), xl), (None, num(y[k]), yl)]), cases[i] if cases else None))
        if s.get("fit") and vis:
            how = "linear" if s["fit"] is True else s["fit"]
            parts = [(q[0], q[1], q[2], q[3]["color"]) for q in vis] if s.get("fit_groups") and many else \
                [("", np.concatenate([q[1] for q in vis]), np.concatenate([q[2] for q in vis]), INK)]
            for name, x, y, color in parts:
                self.fit_line(ax, name, x, y, color, how)
        if s.get("refline") is not None:
            ax.axhline(s["refline"], color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=2)
        self.grid_axes = "xy"
        ax.margins(0.04)

    def fit_line(self, ax, name, x, y, color, how):
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        if len(x) < 3 or np.ptp(x) == 0:
            return
        gx = np.linspace(x.min(), x.max(), 120)
        tag = f"{name}: " if name else ""
        if how == "smooth":
            k, gy = max(3, int(0.6 * len(x))), np.zeros(len(gx))
            for i, g in enumerate(gx):
                d = np.abs(x - g)
                w = np.sqrt(np.clip(1 - (d / max(np.partition(d, k - 1)[k - 1] * 1.0001, 1e-300)) ** 3, 0, None) ** 3)
                c = np.linalg.lstsq(np.column_stack([w, w * (x - g)]), w * y, rcond=None)[0]
                gy[i] = c[0]
            self.note.append(f"{tag}smooth line (LOESS, 60 %)")
        else:
            deg = 2 if how == "quadratic" else 1
            c = np.polyfit(x, y, deg)
            gy, res = np.polyval(c, gx), y - np.polyval(c, x)
            r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean())) if np.ptp(y) else float("nan")
            sign = lambda v: f"{'−' if v < 0 else '+'} {num(abs(v))}"  # noqa: E731
            self.note.append(f"{tag}y = {num(c[-1])} {sign(c[-2])}x" + (f" {sign(c[0])}x²" if deg == 2 else "") + f",  R² = {r2:.3f}")
            if self.spec.get("band") and len(x) > deg + 2:
                X, G = np.vander(x, deg + 1), np.vander(gx, deg + 1)
                se = np.sqrt((res @ res) / (len(x) - deg - 1) * np.einsum("ij,jk,ik->i", G, np.linalg.pinv(X.T @ X), G))
                t = stats.t.ppf(0.975, len(x) - deg - 1)
                ax.fill_between(gx, gy - t * se, gy + t * se, color=color, alpha=0.14, lw=0, zorder=2.5)
        ax.plot(gx, gy, color=color, lw=self.spec.get("line_width") or 2, zorder=4)

    def draw_qq(self, ax):
        s = self.spec
        v = np.asarray(s["values"], float)
        v = np.sort(v[np.isfinite(v)])
        n = len(v)
        expected = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))       # Blom plotting positions
        if n > 1 and v.std() > 0:
            ax.plot(v, (v - v.mean()) / v.std(ddof=1), color=INK, lw=1.4, zorder=2.5)
        self.dots(ax, v, expected, {"color": self.color, "marker": "o"}, n)
        self.fig.hits.append(Dots(ax, v, expected, lambda i: ("", [(None, num(v[i]), "observed"), (None, num(expected[i]), "expected normal")])))
        self.spec["ylabel"] = s.get("ylabel") or "Expected Normal"
        self.note.append("Points close to the line suggest a normal distribution")
        self.grid_axes = "xy"

    # ---- curves
    def draw_lines(self, ax):
        s = self.spec
        series = s["series"]
        names = [str(q.get("name") or "") for q in series]
        looks = self.looks(names)
        if s.get("points"):
            px, py = (np.asarray(q, float) for q in s["points"])
            if series and len(series) == 1 and not s.get("series_colors") and not s.get("color"):
                looks[0]["color"] = PALETTE[1]
            self.dots(ax, px, py, {"color": self.color, "marker": "o"}, len(px))
            xl, yl = s.get("xlabel") or "x", s.get("ylabel") or "y"
            self.fig.hits.append(Dots(ax, px, py, lambda i: ("", [(None, num(px[i]), xl), (None, num(py[i]), yl)])))
            if series:
                self.entry("Observed", {"color": self.color, "marker": "o"}, "dot")
        shown, rising = [], True
        for q, name, look in zip(series, names, looks):
            x, y = list(q["x"]), list(q["y"])
            dots = q.get("marker") and len(x) <= 40
            look["show_marker"] = look["marker"] if dots else None
            if len(series) > 1 or s.get("points"):
                self.entry(name, look, "line", name if len(series) > 1 else None)
            if look["off"]:
                continue
            kw = dict(color=look["color"], ls=look["dash"], lw=s.get("line_width") or 2, zorder=3.5)
            if q.get("step"):
                if q.get("xmax") is not None and x and q["xmax"] > x[-1]:
                    x.append(q["xmax"])
                    y.append(y[-1])
                ax.step(x, y, where="post", **kw)
            else:
                ax.plot(x, y, marker=look["show_marker"], ms=7, mec="white", mew=1.2, solid_joinstyle="round", **kw)
            if q.get("marks") and len(q["marks"][0]):
                ax.plot(q["marks"][0], q["marks"][1], "+", color=look["color"], ms=8, mew=1.4, zorder=4)
            rising &= all(b > a for a, b in zip(x, x[1:])) or bool(q.get("step"))
            shown.append((name, look["color"], x, y, bool(q.get("step"))))
        if any(q.get("marks") and len(q["marks"][0]) for q in series):
            self.note.append("+ marks censored cases")
        xl, yl = s.get("xlabel") or "x", s.get("ylabel") or "y"
        if rising and shown and not s.get("points"):
            if len(shown) == 1:
                shown = [(yl, *shown[0][1:])]
            self.fig.hits.append(Cross(ax, shown, lambda at: f"{xl}: {num(at)}"))
        else:
            for name, color, x, y, _ in shown:
                self.fig.hits.append(Dots(ax, x, y, lambda i, name=name, x=x, y=y, color=color: (
                    name if len(series) > 1 or s.get("points") else "", [(None, num(x[i]), xl), (None, num(y[i]), yl)]), reach=30))
        if s.get("diag"):
            ax.plot([0, 1], [0, 1], color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=2)
        xs = np.concatenate([np.asarray(q["x"], float) for q in series]) if series else np.zeros(1)
        self.whole_x = bool(any(q.get("marker") for q in series) and np.all(np.mod(xs[np.isfinite(xs)], 1) == 0))
        if s.get("hline") is not None:
            ax.axhline(s["hline"], color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=2)
        self.grid_axes = "xy"
        if s.get("square"):
            ax.set_xlim(-0.01, 1.01)
            ax.set_ylim(-0.01, 1.01)
            ax.set_aspect("equal", anchor="W")

    def draw_biplot(self, ax):
        s = self.spec
        looks = self.looks([str(n) for n in s["names"]])
        ax.axhline(0, color=AXIS, lw=1, zorder=1)
        ax.axvline(0, color=AXIS, lw=1, zorder=1)
        for key, look, mark in (("rows", looks[0], "o"), ("cols", looks[1], "^")):
            labs, xs, ys = s[key]
            name = str(s["names"][0 if key == "rows" else 1])
            look["marker"] = mark
            self.entry(name, look, "dot", name)
            if look["off"]:
                continue
            ax.scatter(xs, ys, color=look["color"], marker=mark, s=46, edgecolor="white", linewidth=0.8, zorder=3)
            for lab, x, y in zip(labs, xs, ys):
                t = ax.annotate(str(lab), (x, y), fontsize=self.fs, color=INK, xytext=(5, 4), textcoords="offset points", path_effects=HALO)
                t.places = [((5, 4), "left", "bottom"), ((5, -4), "left", "top"), ((-5, 4), "right", "bottom"), ((-5, -4), "right", "top"),
                            ((0, 8), "center", "bottom"), ((0, -8), "center", "top")]
                self.fig.value_labels.append(t)
            self.fig.hits.append(Dots(ax, xs, ys, lambda i, labs=labs, xs=xs, ys=ys, name=name: (
                f"{name}: {labs[i]}", [(None, num(xs[i]), s.get("xlabel") or "x"), (None, num(ys[i]), s.get("ylabel") or "y")])))
        self.grid_axes = "xy"
        ax.margins(0.12)

    def draw_forest(self, ax):
        s, labels = self.spec, self.spec["labels"]
        n = len(labels)
        ys = np.arange(n, dtype=float)
        est, lo, hi = (np.asarray(s[k], float) for k in ("est", "lo", "hi"))
        if s.get("exp"):
            est, lo, hi = np.exp(est), np.exp(lo), np.exp(hi)
            ax.set_xscale("log")
        wts = s.get("weights") or [None] * n
        k = n - 1
        ax.hlines(ys[:k], lo[:k], hi[:k], color=self.color, lw=1.8, zorder=3)
        ax.scatter(est[:k], ys[:k], s=[24 + 3 * (w or 0) for w in wts[:k]], marker="s", color=self.color, edgecolor="white", linewidth=0.8, zorder=4)
        ax.fill([lo[k], est[k], hi[k], est[k]], [ys[k], ys[k] + 0.32, ys[k], ys[k] - 0.32], color=INK, zorder=3)
        ref = s.get("ref_null", s.get("ref", 0.0))
        ax.axvline(np.exp(ref) if s.get("exp") else ref, color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=2)
        self.spec = dict(s, ref=None)
        texts = [f"{e:.2f} [{a:.2f}, {b:.2f}]" for e, a, b in zip(est, lo, hi)]
        self.categories(ax, labels, "y", ys)
        ax.set_ylim(n - 0.4, -0.6)
        side = ax.secondary_yaxis("right")
        side.spines["right"].set_visible(False)
        side.tick_params(length=0, labelsize=self.fs, labelcolor=INK2)
        side.set_yticks(ys, texts)
        self.fig.hits.append(Dots(ax, est, ys, lambda i: (labels[i], [(None, f"{est[i]:.3f}", "estimate"), (None, f"{lo[i]:.3f} to {hi[i]:.3f}", "interval")]
                                                          + ([(None, f"{wts[i]:.1f}%", "weight")] if wts[i] else [])), reach=30))
        self.grid_axes = "x"

    def draw_control(self, ax):
        s = self.spec
        y = np.asarray(s["y"], float)
        x, labels = np.arange(len(y)), [str(t) for t in (s.get("x") or range(1, len(y) + 1))]
        limits = [("UCL", s["ucl"], INK2, (0, (5, 3))), ("Center", s["center"], INK2, "-"), ("LCL", s["lcl"], INK2, (0, (5, 3)))]
        for name, v, color, dash in limits:
            v = np.asarray(v, float)
            ax.step(x, v, where="mid", color=color, lw=1.3, ls=dash, zorder=2.5)
            ax.annotate(f"{name} {num(round(float(v[-1]), 3))}", (1, v[-1]), xycoords=("axes fraction", "data"), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=self.fs - 1, color=INK2, annotation_clip=False)
        ax.plot(x, y, color=self.color, lw=s.get("line_width") or 1.5, marker="o" if len(y) <= 250 else None, ms=5, mec="white", mew=0.8, zorder=3)
        bad = list(s.get("flag") or [])
        if bad:
            ax.scatter(x[bad], y[bad], s=60, marker="D", color=RED, edgecolor="white", linewidth=1, zorder=4)
            self.note.append(f"{len(bad)} point{'s break' if len(bad) > 1 else ' breaks'} a control rule (red diamonds)")
        self.note.append(f"Limits at {s.get('sigmas', 3):g} sigma")
        flags = set(bad)
        self.fig.hits.append(Dots(ax, x, y, lambda i: (f"{s.get('xlabel') or 'Case'} {labels[i]}", [(None, num(y[i]), s.get("ylabel") or "value"),
                                  (None, f"{num(round(float(s['lcl'][i]), 4))} to {num(round(float(s['ucl'][i]), 4))}", "limits")]
                                  + ([(RED, "Rule violation", "")] if i in flags else [])), reach=20))
        self.categories(ax, labels)
        ax.set_xlim(-0.02 * len(y) - 0.3, len(y) - 0.7 + 0.02 * len(y))
        ax.margins(y=0.08)

    def draw_acf(self, ax):
        s = self.spec
        lags, v = np.asarray(s["lags"], float), np.asarray(s["values"], float)
        bars = ax.bar(lags, v, width=0.5 if len(lags) < 40 else 0.8, color=self.color, zorder=2)
        for k in ("upper", "lower"):
            ax.plot(lags, s[k], color=INK2, lw=1.2, ls=(0, (5, 3)), zorder=3)
        ax.axhline(0, color=AXIS, lw=1, zorder=2.2)
        ax.set_ylim(-1.05, 1.05)
        self.note.append("Dashed lines: confidence limits")
        self.whole_x = True
        self.fig.hits.append(Shapes(ax, list(bars), lambda i: (f"Lag {lags[i]:g}", [(None, num(round(v[i], 4)), s.get("ylabel") or "value"),
                             (None, f"{num(round(s['lower'][i], 4))} to {num(round(s['upper'][i], 4))}", "limits")]), slack=6))

    def draw_dendrogram(self, ax):
        from scipy.cluster.hierarchy import dendrogram
        s = self.spec
        Z = np.asarray(s["linkage"], float)
        out = dendrogram(Z, no_plot=True)
        for y, x in zip(out["icoord"], out["dcoord"]):
            ax.plot(x, y, color=self.color, lw=1.3, zorder=3, solid_joinstyle="miter")
        labels = s.get("labels") or [str(i + 1) for i in range(len(Z) + 1)]
        names = [str(labels[i]) for i in out["leaves"]]
        at = 5 + 10 * np.arange(len(names))
        self.categories(ax, names, "y", at, all_or_none=True)
        ax.set_ylim(at[-1] + 7, -2)
        ax.set_xlim(0, max(Z[:, 2].max() * 1.04, 1e-12))
        joins = [(x[1], (y[1] + y[2]) / 2) for y, x in zip(out["icoord"], out["dcoord"])]
        self.fig.hits.append(Dots(ax, [j[0] for j in joins], [j[1] for j in joins], lambda i: ("Clusters joined", [(None, num(joins[i][0]), "distance")])))
        self.spec = dict(s, xlabel="Rescaled Distance Cluster Combine" if s.get("rescale") else (s.get("ylabel") or "Distance"), ylabel=None)
        self.grid_axes = "x"
