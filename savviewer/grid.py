"""Spreadsheet grid: a canvas that draws only the visible cells, so empty sheets look like a sheet and
large files scroll quickly. What the cells mean is up to a model (see dataview.py)."""

import csv
import io
import math
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

from .platform_ui import GRID_SIZE, IS_MAC, IS_WIN, UI, accel_variants, bind_right_click, bind_wheel

LINE, HEAD, HEAD_LINE, HEAD_SEL = "#D9DCE1", "#F1F3F6", "#C3C8CF", "#CFE0F7"
SEL, BLUE, TEXT, DIM = "#E4EEFC", "#1F5FBF", "#1B1B1B", "#A3A8AF"
PAD = 5
MIN_ROWS, MORE_ROWS, MORE_COLS = 100, 50, 10


class GridModel:
    """What a Grid needs to know about its data. Rows and columns count from 0."""
    fixed_cols = False      # True: only the model's own columns exist
    stretch = ()            # columns that share leftover width (fixed_cols only)
    grid = None

    def shape(self):
        return 0, 0

    def header(self, c):
        """(text, is a real column)"""
        return "", False

    def block(self, r0, r1, c0, c1):
        """Texts of the existing cells in rows r0..r1-1 and columns c0..c1-1."""
        return []

    def right_aligned(self, c):
        return False

    def dim_rows(self, r0, r1):
        """Rows to grey out (unselected cases)."""
        return set()

    def width_key(self, c):
        return c

    def auto_width(self, c, grid):
        return grid.chars(9)

    def editor(self, r, c, typed):
        """dict(text=…, choices=None|list, fixed=bool) to edit in place, or None if handled or not editable."""
        return None

    def commit(self, r, c, text):
        """Store what was typed; False keeps the editor open."""
        return True

    def clear(self, r0, r1, c0, c1):
        pass

    def delete_whole(self, mode):
        pass

    def copy_text(self, r0, r1, c0, c1):
        return self.block(r0, r1 + 1, c0, c1 + 1)

    def paste(self, r, c, rows):
        """Returns (rows, columns) covered, or None."""
        return None

    def menu(self, kind, r, c, event):
        pass

    def header_double(self, c):
        pass

    def selected(self):
        pass


def table_from_text(text):
    """Clipboard text (cells split by tabs, lines by newlines; Excel quotes cells that contain either)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if text.endswith("\n"):
        text = text[:-1]
    if '"' in text:
        try:
            rows = list(csv.reader(io.StringIO(text), delimiter="\t", strict=True))
            return [r or [""] for r in rows]
        except csv.Error:
            pass
    return [line.split("\t") for line in text.split("\n")]


def text_from_table(rows):
    def cell(t):
        return '"' + t.replace('"', '""') + '"' if any(x in t for x in '\t\n"') else t
    return "\n".join("\t".join(cell(t) for t in r) for r in rows)


class Grid(ttk.Frame):
    def __init__(self, parent, model):
        super().__init__(parent)
        self.model = model
        model.grid = self
        self.font = tkfont.Font(self, family=UI, size=GRID_SIZE)
        self.bold = tkfont.Font(self, family=UI, size=GRID_SIZE, weight="bold")
        self.rh = self.font.metrics("linespace") + 2 * PAD - 2
        self.hh = self.bold.metrics("linespace") + 2 * PAD
        self._wide = max(1, self.font.measure("W"))
        self._digit = max(1, self.font.measure("0"))
        self._cache = {}
        self.top = self.left = 0
        self.cur = self.anc = (0, 0)
        self.mode = "cells"            # cells | rows | cols | all
        self.user_w, self._auto_w = {}, {}
        self._cols = []                # [(column, x, width)] as last drawn
        self._rw = self.chars(5)
        self._job = self._drag = self._drag_job = None
        self._ed = None
        self._busy = False
        self._tab_from = None
        self.on_touch = lambda: None   # called when the user clicks or starts typing

        self.cv = cv = tk.Canvas(self, bg="#FFFFFF", highlightthickness=0, takefocus=1, cursor="arrow")
        self.ys = ttk.Scrollbar(self, orient="vertical", command=self._yview)
        self.xs = ttk.Scrollbar(self, orient="horizontal", command=self._xview)
        cv.grid(row=0, column=0, sticky="nsew")
        self.ys.grid(row=0, column=1, sticky="ns")
        self.xs.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self._bind()

    # ================================================================ measuring
    def chars(self, n):
        return int(n * self._digit) + 2 * PAD

    def measure(self, text, bold=False):
        key = (text, bold)
        w = self._cache.get(key)
        if w is None:
            if len(self._cache) > 20000:
                self._cache.clear()
            w = self._cache[key] = (self.bold if bold else self.font).measure(text)
        return w

    def fit(self, text, width, number=False, bold=False):
        """Text shortened to fit; a number that does not fit is shown as ### rather than cut."""
        if "\n" in text or "\r" in text:
            text = " ".join(text.split())
        text = text[:300]
        if len(text) * self._wide <= width or self.measure(text, bold) <= width:
            return text
        if number:
            return "#" * max(1, width // max(1, self.measure("#")))
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.measure(text[:mid] + "…", bold) <= width:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo] + "…"

    def col_width(self, c):
        key = self.model.width_key(c)
        if key in self.user_w:
            return self.user_w[key]
        if key not in self._auto_w:
            self._auto_w[key] = self.model.auto_width(c, self)
        return self._auto_w[key]

    def width_for(self, header, texts, least=8, most=34):
        """Column width that shows the heading and the given texts, within limits (in digits)."""
        w = self.measure(header, True)
        for t in texts:
            w = max(w, self.measure(t[:80]))
        return max(self.chars(least), min(self.chars(most), w + 2 * PAD + 3))

    def _extent(self):
        """Rows and columns the scroll bars cover: the data plus some empty space to type in."""
        nr, nc = self.model.shape()
        rows = max(MIN_ROWS, nr + MORE_ROWS, self.cur[0] + 2)
        cols = nc if self.model.fixed_cols else max(30, nc + MORE_COLS, self.cur[1] + 2)
        return rows, cols

    def _full_rows(self):
        return max(1, (self.cv.winfo_height() - self.hh) // self.rh)

    def _layout_cols(self, W):
        nc = self.model.shape()[1]
        out, x, c = [], self._rw, self.left
        while x < W and not (self.model.fixed_cols and c >= nc):
            w = self.col_width(c)
            out.append((c, x, w))
            x += w
            c += 1
        spare = W - x
        grow = [i for i, (c, _, _) in enumerate(out) if c in self.model.stretch and
                self.model.width_key(c) not in self.user_w]
        if self.model.fixed_cols and spare > 0 and self.left == 0 and grow:
            x = self._rw
            for i, (c, _, w) in enumerate(out):
                w += spare // len(grow) if i in grow else 0
                out[i] = (c, x, w)
                x += w
        return out

    # ================================================================ drawing
    def redraw(self):
        if self._job is None:
            self._job = self.after_idle(self._draw)

    def refresh(self, reset=False):
        """The data changed: drop cached widths, keep the cursor where it is (reset: back to the start)."""
        if not self._busy:
            self.close_editor()
        self._auto_w.clear()
        if reset:
            self.top = self.left = 0
            self.cur = self.anc = (0, 0)
            self.mode = "cells"
            self.user_w.clear()
        if self.model.fixed_cols:
            last = max(0, self.model.shape()[1] - 1)
            self.cur, self.anc = (self.cur[0], min(self.cur[1], last)), (self.anc[0], min(self.anc[1], last))
        self.model.selected()
        self.redraw()

    def _draw(self):
        self._job = None
        cv = self.cv
        W, H = cv.winfo_width(), cv.winfo_height()
        if W < 10 or H < 10:
            return
        nr, nc = self.model.shape()
        r1 = self.top + math.ceil((H - self.hh) / self.rh)
        self._rw = self.chars(max(4, len(f"{r1:,}")) + 1)
        self._cols = cols = self._layout_cols(W)
        x1 = cols[-1][1] + cols[-1][2] if cols else self._rw
        rows = range(self.top, r1)
        sr0, sr1, sc0, sc1 = self.selection()
        whole_r, whole_c = self.mode in ("cols", "all"), self.mode in ("rows", "all")

        def row_in(r):
            return whole_r or sr0 <= r <= sr1

        def col_in(c):
            return whole_c or sc0 <= c <= sc1

        def y(r):
            return self.hh + (r - self.top) * self.rh
        cv.delete("all")
        # selected area; the cursor cell itself stays white, as in other spreadsheets
        ry = [r for r in rows if row_in(r)]
        cx = [(x, w) for c, x, w in cols if col_in(c)]
        if ry and cx and (self.mode != "cells" or self.cur != self.anc):
            cv.create_rectangle(cx[0][0], y(ry[0]), cx[-1][0] + cx[-1][1], y(ry[-1]) + self.rh, fill=SEL, width=0)
            for c, x, w in cols:
                if c == self.cur[1] and self.cur[0] in rows:
                    cv.create_rectangle(x, y(self.cur[0]), x + w, y(self.cur[0]) + self.rh, fill="#FFFFFF", width=0)
        # headings
        cv.create_rectangle(0, 0, W, self.hh, fill=HEAD, width=0)
        cv.create_rectangle(0, 0, self._rw, H, fill=HEAD, width=0)
        for c, x, w in cols:
            if col_in(c):
                cv.create_rectangle(x, 0, x + w, self.hh, fill=HEAD_SEL, width=0)
        for r in ry:
            cv.create_rectangle(0, y(r), self._rw, y(r) + self.rh, fill=HEAD_SEL, width=0)
        # cell lines
        for r in rows:
            cv.create_line(self._rw, y(r) + self.rh, x1, y(r) + self.rh, fill=LINE)
            cv.create_line(0, y(r) + self.rh, self._rw, y(r) + self.rh, fill=HEAD_LINE)
        for c, x, w in cols:
            cv.create_line(x + w, self.hh, x + w, H, fill=LINE)
            cv.create_line(x + w, 0, x + w, self.hh, fill=HEAD_LINE)
        cv.create_line(0, self.hh, max(x1, W), self.hh, fill=HEAD_LINE)
        cv.create_line(self._rw, 0, self._rw, H, fill=HEAD_LINE)
        # texts
        for c, x, w in cols:
            text, real = self.model.header(c)
            cv.create_text(x + w // 2, self.hh // 2, text=self.fit(text, w - 2 * PAD, bold=real),
                           font=self.bold if real else self.font, fill=TEXT if real else DIM)
        dim = self.model.dim_rows(self.top, min(r1, nr))
        for r in rows:
            ym = y(r) + self.rh // 2
            cv.create_text(self._rw - PAD, ym, text=f"{r + 1:,}", anchor="e", font=self.font,
                           fill=TEXT if r < nr and r not in dim else DIM)
            if r in dim:
                cv.create_line(PAD, y(r) + self.rh - 3, self._rw - PAD, y(r) + 3, fill=DIM)
        data = [t for t in cols if t[0] < nc]
        if data and self.top < nr:
            block = self.model.block(self.top, min(r1, nr), data[0][0], data[-1][0] + 1)
            right = [self.model.right_aligned(c) for c, _, _ in data]
            for r, line in enumerate(block, self.top):
                fill, ym = DIM if r in dim else TEXT, y(r) + self.rh // 2
                for (c, x, w), text, num in zip(data, line, right):
                    if text:
                        cv.create_text(x + w - PAD if num else x + PAD, ym, anchor="e" if num else "w", fill=fill,
                                       text=self.fit(text, w - 2 * PAD, num), font=self.font)
        # cursor
        for c, x, w in cols:
            if c == self.cur[1] and self.cur[0] in rows:
                cv.create_rectangle(x, y(self.cur[0]), x + w, y(self.cur[0]) + self.rh, outline=BLUE, width=2)
        total_r, total_c = self._extent()
        vis_r = self._full_rows()
        total_r = max(total_r, self.top + vis_r)
        self.ys.set(self.top / total_r, min(1, (self.top + vis_r) / total_r))
        vis_c = max(1, sum(1 for _, x, w in cols if x + w <= W))
        total_c = max(total_c, self.left + vis_c, 1)
        self.xs.set(self.left / total_c, min(1, (self.left + vis_c) / total_c))
        self._place_editor()

    # ================================================================ scrolling
    def scroll_to(self, top=None, left=None):
        rows, cols = self._extent()
        if top is not None:
            self.top = max(0, min(int(top), max(0, rows - self._full_rows())))
        if left is not None:
            if self.model.fixed_cols:
                room = self.cv.winfo_width() - self._rw
                last = cols - 1
                while last > 0 and sum(self.col_width(c) for c in range(last - 1, cols)) <= room:
                    last -= 1
                self.left = max(0, min(int(left), last))
            else:
                self.left = max(0, min(int(left), cols - 1))
        self.redraw()

    def _yview(self, op, value, what=None):
        if op == "moveto":
            self.scroll_to(top=round(float(value) * max(self._extent()[0], self.top + self._full_rows())))
        else:
            self.scroll_to(top=self.top + int(value) * (self._full_rows() - 1 if what == "pages" else 1))

    def _xview(self, op, value, what=None):
        if op == "moveto":
            self.scroll_to(left=round(float(value) * self._extent()[1]))
        else:
            self.scroll_to(left=self.left + int(value) * (max(1, len(self._cols) - 1) if what == "pages" else 1))

    def _wheel(self, n, horizontal, _event):
        if horizontal:
            self.scroll_to(left=self.left + n)
        else:
            self.scroll_to(top=self.top + n * 3)
        return "break"

    def see(self, r, c):
        full = self._full_rows()
        if r < self.top:
            self.top = r
        elif r >= self.top + full:
            self.top = r - full + 1
        if c < self.left:
            self.left = c
        else:
            room = self.cv.winfo_width() - self._rw
            while self.left < c and sum(self.col_width(k) for k in range(self.left, c + 1)) > room:
                self.left += 1

    # ================================================================ selection
    def selection(self):
        """First and last row, first and last column of the selected area."""
        (r, c), (ar, ac) = self.cur, self.anc
        nr, nc = self.model.shape()
        r0, r1, c0, c1 = min(r, ar), max(r, ar), min(c, ac), max(c, ac)
        if self.mode in ("rows", "all"):
            c0, c1 = 0, max(0, nc - 1)
        if self.mode in ("cols", "all"):
            r0, r1 = 0, max(0, nr - 1)
        return r0, r1, c0, c1

    def rows_selected(self):
        """Existing rows touched by the selection."""
        r0, r1, _, _ = self.selection()
        return list(range(r0, min(r1 + 1, self.model.shape()[0])))

    def cols_selected(self):
        _, _, c0, c1 = self.selection()
        return list(range(c0, min(c1 + 1, self.model.shape()[1])))

    def select(self, r, c, mode="cells", extend=False, see=True):
        r, c = max(0, r), max(0, c)
        if self.model.fixed_cols:
            c = min(c, max(0, self.model.shape()[1] - 1))
        self.cur = (r, c)
        if not extend:
            self.anc = self.cur
        self.mode = mode
        if see:
            self.see(self.top if mode == "cols" else r, self.left if mode == "rows" else c)
        self.model.selected()
        self.redraw()

    def select_all(self):
        self.anc = (0, 0)
        self.cur = tuple(max(0, n - 1) for n in self.model.shape())
        self.mode = "all"
        self.model.selected()
        self.redraw()

    def move(self, dr, dc, extend=False):
        self.select(self.cur[0] + dr, self.cur[1] + dc, extend=extend)

    def jump(self, dr, dc, extend=False):
        """Ctrl+arrow: to the first or last case / variable."""
        nr, nc = self.model.shape()
        r, c = self.cur
        if dr:
            r = 0 if dr < 0 else max(nr - 1, 0)
        if dc:
            c = 0 if dc < 0 else max(nc - 1, 0)
        self.select(r, c, extend=extend)

    # ================================================================ mouse
    def hit(self, x, y):
        """('corner'|'col'|'row'|'cell'|'edge'|'none', row, column); 'edge' is a column border to drag."""
        r = self.top + max(0, (y - self.hh) // self.rh)
        if y < self.hh:
            for c, cx, w in self._cols:
                if abs(x - (cx + w)) <= 4:
                    return "edge", r, c
        if x < self._rw:
            return ("corner" if y < self.hh else "row"), r, self.left
        for c, cx, w in self._cols:
            if cx <= x < cx + w:
                return ("col" if y < self.hh else "cell"), r, c
        return "none", r, self._cols[-1][0] if self._cols else 0

    def _press(self, e):
        self.on_touch()
        if not self.finish_edit():
            return "break"
        self.cv.focus_set()
        self._tab_from = None
        kind, r, c = self.hit(e.x, e.y)
        shift = bool(e.state & 0x1)
        self._drag = (kind, r, c, e.x)
        if kind == "edge":
            self._drag = (kind, c, self.col_width(c) if not self.model.stretch else
                          next(w for k, _, w in self._cols if k == c), e.x)
        elif kind == "corner":
            self.select_all()
        elif kind in ("row", "col"):
            mode = kind + "s"
            self.select(r if kind == "row" else 0, c if kind == "col" else 0, mode,
                        extend=shift and self.mode == mode, see=False)
        elif kind == "cell":
            self.select(r, c, extend=shift)
        return "break"

    def _motion(self, e):
        self.cv.config(cursor="sb_h_double_arrow" if self.hit(e.x, e.y)[0] == "edge" else "arrow")

    def _dragging(self, e):
        if self._drag_job:
            self.after_cancel(self._drag_job)
            self._drag_job = None
        if not self._drag:
            return
        kind = self._drag[0]
        if kind == "edge":
            _, c, w, x0 = self._drag
            self.user_w[self.model.width_key(c)] = max(self.chars(2), w + e.x - x0)
            self.redraw()
            return
        if kind not in ("cell", "row", "col"):
            return
        W, H = self.cv.winfo_width(), self.cv.winfo_height()
        down = 1 if e.y > H else (-1 if e.y < self.hh and kind != "col" else 0)
        across = 1 if e.x > W else (-1 if e.x < self._rw and kind != "row" else 0)
        if down or across:
            self.scroll_to(self.top + down if down else None, self.left + across if across else None)
            self._draw()
            self._drag_job = self.after(60, lambda: self._dragging(e))
        _, r, c = self.hit(min(max(e.x, self._rw + 1), W - 1), min(max(e.y, self.hh + 1), H - 1))
        to = (r, c) if kind == "cell" else ((r, self.cur[1]) if kind == "row" else (self.cur[0], c))
        if to != self.cur:
            self.select(*to, mode={"cell": "cells", "row": "rows", "col": "cols"}[kind], extend=True, see=False)

    def _release(self, _e):
        if self._drag_job:
            self.after_cancel(self._drag_job)
            self._drag_job = None
        self._drag = None

    def _double(self, e):
        kind, r, c = self.hit(e.x, e.y)
        if kind == "cell":
            self.select(r, c)
            self.begin_edit()
        elif kind == "col":
            self.model.header_double(c)
        elif kind == "edge":
            self.user_w.pop(self.model.width_key(c), None)
            self._auto_w.pop(self.model.width_key(c), None)
            self.redraw()
        return "break"

    def _context(self, e):
        self.on_touch()
        if not self.finish_edit():
            return "break"
        self.cv.focus_set()
        kind, r, c = self.hit(e.x, e.y)
        r0, r1, c0, c1 = self.selection()
        if kind == "row" and not (self.mode in ("rows", "all") and r0 <= r <= r1):
            self.select(r, 0, "rows", see=False)
        elif kind in ("col", "edge"):
            kind = "col"
            if not (self.mode in ("cols", "all") and c0 <= c <= c1):
                self.select(0, c, "cols", see=False)
        elif kind == "cell" and not (r0 <= r <= r1 and c0 <= c <= c1):
            self.select(r, c)
        self.model.menu(kind, r, c, e)
        return "break"

    # ================================================================ keyboard
    def _bind(self):
        cv = self.cv
        cv.bind("<Configure>", lambda e: self.redraw())
        cv.bind("<Button-1>", self._press)
        cv.bind("<B1-Motion>", self._dragging)
        cv.bind("<ButtonRelease-1>", self._release)
        cv.bind("<Double-1>", self._double)
        cv.bind("<Motion>", self._motion)
        bind_right_click(cv, self._context)
        bind_wheel(cv, self._wheel)

        def key(seqs, fn):
            for s in seqs:
                for v in accel_variants(s):
                    try:
                        cv.bind(v, lambda e, fn=fn: (fn(), "break")[1])
                    except tk.TclError:  # key name unknown on this platform
                        pass
        for name, dr, dc in (("Up", -1, 0), ("Down", 1, 0), ("Left", 0, -1), ("Right", 0, 1)):
            key([f"<{name}>"], lambda dr=dr, dc=dc: self.move(dr, dc))
            key([f"<Shift-{name}>"], lambda dr=dr, dc=dc: self.move(dr, dc, True))
            key([f"<Control-{name}>"], lambda dr=dr, dc=dc: self.jump(dr, dc))
            key([f"<Control-Shift-{name}>"], lambda dr=dr, dc=dc: self.jump(dr, dc, True))
        key(["<Prior>"], lambda: self.page(-1))
        key(["<Next>"], lambda: self.page(1))
        key(["<Home>"], lambda: self.jump(0, -1))
        key(["<End>"], lambda: self.jump(0, 1))
        key(["<Control-Home>"], lambda: self.select(0, 0))
        key(["<Control-End>"], lambda: self.jump(1, 1))
        key(["<Return>", "<KP_Enter>"], self._enter)
        key(["<Shift-Return>"], lambda: self.move(-1, 0))
        key(["<Tab>"], lambda: self._tab(1))
        key(["<Shift-Tab>", "<ISO_Left_Tab>"], lambda: self._tab(-1))
        key(["<F2>"], self.begin_edit)
        key(["<Delete>", "<BackSpace>"], self.clear_selection)
        key(["<<SelectAll>>", "<Control-a>"], self.select_all)
        key(["<<Copy>>"], self.copy)
        key(["<<Cut>>"], self.cut)
        key(["<<Paste>>"], self.paste)
        cv.bind("<Key>", self._typed)

    def page(self, d):
        n = max(1, self._full_rows() - 1)
        self.top = max(0, self.top + d * n)
        self.move(d * n, 0)

    def _tab(self, d):
        if self._tab_from is None:
            self._tab_from = self.cur[1]
        r, c = self.cur
        last = self.model.shape()[1] - 1
        if self.model.fixed_cols and d > 0 and c >= last:
            self.select(r + 1, 0)
        elif d < 0 and c == 0 and r > 0 and last >= 0:
            self.select(r - 1, last)
        else:
            self.move(0, d)

    def _enter(self):
        """Down; after entering a line with Tab, to the start of the next line."""
        c = self.cur[1] if self._tab_from is None else self._tab_from
        self._tab_from = None
        self.select(self.cur[0] + 1, c)

    def _typed(self, e):
        if not e.char or not e.char.isprintable():
            return None
        ctrl = bool(e.state & 0x4)
        if IS_MAC:
            other = bool(e.state & 0x8)                    # Command
        elif IS_WIN:
            alt = bool(e.state & 0x20000)
            ctrl, other = ctrl and not alt, alt and not ctrl  # Ctrl+Alt is AltGr, which types characters
        else:
            other = bool(e.state & 0x8)                    # Alt
        if ctrl or other:
            return None
        self.begin_edit(e.char)
        return "break"

    # ================================================================ editing
    def cell_box(self, r, c):
        if not self.top <= r <= self.top + self._full_rows():
            return None
        for k, x, w in self._cols:
            if k == c:
                return x, self.hh + (r - self.top) * self.rh, w, self.rh
        return None

    def begin_edit(self, typed=None):
        """Edit the cursor cell; `typed` (a key just pressed) replaces the old content."""
        if not self.finish_edit():
            return
        self.on_touch()
        r, c = self.cur
        self.see(r, c)
        self._draw()
        spec = self.model.editor(r, c, typed)
        if not spec:
            return
        choices = spec.get("choices")
        if choices:
            ed = ttk.Combobox(self.cv, values=choices, font=self.font,
                              state="readonly" if spec.get("fixed") else "normal")
            ed.set(spec["text"])
        else:
            ed = ttk.Entry(self.cv, font=self.font)
            ed.insert(0, spec["text"])
        self._ed, self._ed_at, self._ed_old = ed, (r, c), spec["text"]
        if typed and not spec.get("fixed"):
            ed.delete(0, "end")
            ed.insert(0, typed)
        ed.icursor("end")
        ed.xview_moveto(1)
        self._place_editor()
        ed.focus_set()

        def leave(move):
            return lambda e: (self.finish_edit(move), "break")[1]
        ed.bind("<Return>", leave("enter"))
        ed.bind("<KP_Enter>", leave("enter"))
        ed.bind("<Tab>", leave("tab"))
        ed.bind("<Shift-Tab>", leave("back"))
        ed.bind("<Escape>", lambda e: (self.close_editor(), self.cv.focus_set(), "break")[2])
        for s in accel_variants("<Control-z>"):  # undo while typing means: forget what was typed
            ed.bind(s, lambda e: (self.close_editor(), self.cv.focus_set(), "break")[2])
        if choices:
            ed.bind("<<ComboboxSelected>>", lambda e: self.finish_edit("stay"))
            if not typed:
                self.after_idle(self._open_list, ed)
        else:
            ed.bind("<Up>", leave("up"))
            ed.bind("<Down>", leave("down"))
            if typed:
                ed.bind("<Left>", leave("left"))
                ed.bind("<Right>", leave("right"))
        ed.bind("<FocusOut>", lambda e: self.after(20, self._focus_left, ed))

    def _open_list(self, ed):
        if ed is self._ed:
            try:
                ed.tk.call("ttk::combobox::Post", ed)
            except tk.TclError:
                pass

    def _focus_left(self, ed):
        """Store the entry when the user goes elsewhere in the program, but not when its own drop-down
        list opens or another program comes to the front."""
        if ed is not self._ed or self._busy:
            return
        focus = str(self.tk.call("focus"))
        if not focus or focus.startswith(str(ed)):
            return
        if not self.finish_edit(refocus=False) and not ed.winfo_viewable():
            self.close_editor()

    def _place_editor(self):
        if self._ed is None:
            return
        box = self.cell_box(*self._ed_at)
        if box is None:
            self._ed.place_forget()
            return
        x, y, w, h = box
        want = max(w, min(self.measure(self._ed.get()) + 6 * PAD, self.chars(40)),
                   self.chars(14) if isinstance(self._ed, ttk.Combobox) else 0)
        self._ed.place(x=x, y=y - 1, width=min(want, max(60, self.cv.winfo_width() - x)) + 1, height=h + 2)

    def close_editor(self):
        """Drop the editor without storing anything."""
        ed, self._ed = self._ed, None
        if ed is not None:
            ed.destroy()

    def finish_edit(self, move=None, refocus=True):
        """Store what is being typed. False if it was not accepted (the editor stays open)."""
        ed = self._ed
        if ed is None:
            return True
        if self._busy:
            return False
        text, (r, c) = ed.get(), self._ed_at
        if text != self._ed_old:
            self._busy = True
            try:
                ok = self.model.commit(r, c, text)
            finally:
                self._busy = False
            if not ok:
                if self._ed is ed:
                    ed.focus_set()
                    ed.selection_range(0, "end")
                return False
        self.close_editor()
        if refocus:
            self.cv.focus_set()
        step = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}.get(move)
        if move == "enter":
            self._enter()
        elif move in ("tab", "back"):
            self._tab(1 if move == "tab" else -1)
        elif step:
            self.move(*step)
        else:
            self.redraw()
        return True

    # ================================================================ clear, copy, paste
    def clear_selection(self):
        if not self.finish_edit():
            return
        nr, nc = self.model.shape()
        r0, r1, c0, c1 = self.selection()
        if self.mode in ("rows", "cols"):
            self.model.delete_whole(self.mode)
        elif r0 < nr and c0 < nc:
            self.model.clear(r0, min(r1, nr - 1), c0, min(c1, nc - 1))

    def copy(self, heading=False):
        if not self.finish_edit():
            return False
        nr, nc = self.model.shape()
        r0, r1, c0, c1 = self.selection()
        if r0 >= nr or c0 >= nc:
            return False
        c1 = min(c1, nc - 1)
        rows = self.model.copy_text(r0, min(r1, nr - 1), c0, c1)
        if heading:
            rows = [[self.model.header(c)[0] for c in range(c0, c1 + 1)]] + rows
        self.clipboard_clear()
        self.clipboard_append(text_from_table(rows))
        return True

    def cut(self):
        if self.copy():
            nr, nc = self.model.shape()
            r0, r1, c0, c1 = self.selection()
            self.model.clear(r0, min(r1, nr - 1), c0, min(c1, nc - 1))

    def clipboard_table(self):
        try:
            text = self.clipboard_get()
        except tk.TclError:  # empty, or not text
            return None
        return table_from_text(text) if text else None

    def paste(self):
        if not self.finish_edit():
            return
        rows = self.clipboard_table()
        if not rows:
            return
        r0, r1, c0, c1 = self.selection()
        if len(rows) == 1 and len(rows[0]) == 1 and (r0, c0) != (r1, c1):  # one value into the whole selection
            rows = [rows[0] * (c1 - c0 + 1) for _ in range(r1 - r0 + 1)]
        done = self.model.paste(r0, c0, rows)
        if done:
            self.anc, self.cur, self.mode = (r0, c0), (r0 + done[0] - 1, c0 + done[1] - 1), "cells"
            self.model.selected()
            self.redraw()
