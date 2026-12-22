"""Interactive charts: ChartView shows a chart with tooltips, zooming, a clickable legend and a menu of
quick changes; ChartEditor edits a copy of a chart next to a live preview."""

import copy
import io
import math
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np

from . import charts
from .platform_ui import IS_MAC, IS_WIN, UI, bind_right_click, copy_picture, ui_scale

BG = "white"
HINT = "Point for values · drag to zoom · double-click to edit · right-click for more"

# Chart types that show the same numbers and can be changed into each other: name -> settings
FAMILY = {
    "Bars": {"type": "bar", "orientation": None, "stacked": None},
    "Horizontal bars": {"type": "bar", "orientation": "h", "stacked": None},
    "Stacked bars": {"type": "bar", "orientation": None, "stacked": "stack"},
    "Stacked to 100 %": {"type": "bar", "orientation": None, "stacked": "percent"},
    "Horizontal, stacked to 100 %": {"type": "bar", "orientation": "h", "stacked": "percent"},
    "Line": {"type": "line", "orientation": None, "stacked": None},
    "Pie": {"type": "pie", "donut": False, "orientation": None, "stacked": None},
    "Ring": {"type": "pie", "donut": True, "orientation": None, "stacked": None},
}
ORDERS = {"As in the data": None, "Largest first": "largest", "Smallest first": "smallest", "By name": "name"}
LEGENDS = ["Automatic", "Right", "Bottom", "Top", "Inside", "None"]
FITS = {"None": False, "Straight line": "linear", "Curve (quadratic)": "quadratic", "Smooth (LOESS)": "smooth"}


def family(spec):
    """Names of the chart types this chart can be changed into."""
    if spec["type"] not in ("bar", "line", "pie"):
        return []
    values = [v for _, vals in spec["series"] for v in vals if v is not None and v == v]
    parts = bool(values) and min(values) >= 0 and not str(spec.get("ylabel") or "").startswith(("Mean", "Median"))
    many = len(spec["series"]) > 1
    return [n for n, k in FAMILY.items() if (not k.get("stacked") or (many and parts)) and (k["type"] != "pie" or (parts and not many))]


def current_type(spec):
    for name, k in FAMILY.items():
        if all((spec.get(key) or None) == (v or None) for key, v in k.items()):
            return name
    return ""


class ChartView(tk.Frame):
    """A chart. commands: extra menu entries [(label, function)]; on_change is called after each edit."""
    def __init__(self, master, spec, on_change=None, on_edit=None, on_case=None, commands=(), fill=False):
        super().__init__(master, bg=BG)
        self.spec, self.on_change, self.on_edit, self.on_case = spec, on_change, on_edit, on_case
        self.commands, self.fill = commands, fill
        self.px = ui_scale(self)
        self.press = self.under = self._job = self._note = self.menu = None
        self.zoomed = False
        self.small, self.bold = tkfont.Font(self, family=UI, size=9), tkfont.Font(self, family=UI, size=9, weight="bold")
        self._bar()
        self.widget = w = tk.Canvas(self, highlightthickness=0, bg=BG)
        self.item = w.create_image(0, 0, anchor="nw")
        w.pack(fill="both" if fill else "none", expand=fill, anchor="w")
        self._events(w)
        self.fig = None
        self.redraw()

    # ---------------- layout
    def _bar(self):
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", anchor="w")
        self.links = {}

        def link(text, fn, show=True):
            w = tk.Label(bar, text=text, font=self.small, fg="#1B64BE", bg=BG, cursor="hand2", padx=6, pady=2)
            w.bind("<Button-1>", lambda e: fn())
            w.bind("<Enter>", lambda e: w.config(bg="#E8F1FC"))
            w.bind("<Leave>", lambda e: w.config(bg=BG))
            if show:
                w.pack(side="left")
            self.links[text] = w
        if self.on_edit:
            link("Edit chart", self.on_edit)
            link("Enlarge", self.enlarge)
        link("Copy", self.copy_image)
        link("Save image", self.save_image)
        link("Reset zoom", self.reset, show=False)
        self.hint = tk.Label(bar, text="", font=self.small, fg="#707070", bg=BG, width=1, anchor="w")
        self.hint.pack(side="left", padx=8, fill="x", expand=True)     # takes the room that is left, never more

    def redraw(self):
        """Draws the chart anew after a change of its settings. The zoom stays if the axes are the same."""
        old, dpi = self.fig, 100 * self.px
        self.fig = fig = charts.render(self.spec, self._size() if self.fill else None, dpi=dpi, exact=self.fill)
        if self.zoomed and fig.home and fig.home == old.home:
            fig.axes[0].set_xlim(old.axes[0].get_xlim())
            fig.axes[0].set_ylim(old.axes[0].get_ylim())
            fig.arrange()
        else:
            self.zoomed = False
            self.links["Reset zoom"].pack_forget()
        self._clear()
        self.paint()
        if not self.fill:
            self.widget.config(width=self.photo.width(), height=self.photo.height())

    def paint(self):
        self.fig.canvas.draw()
        rgb = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
        # Tk reads this plain format by itself; Pillow's own link to Tk is missing from some packaged programs
        self.photo = tk.PhotoImage(master=self, format="ppm", data=b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes())
        self.widget.itemconfig(self.item, image=self.photo)

    def _events(self, w):
        for seq, fn in (("<Motion>", self._motion), ("<Leave>", self._leave), ("<ButtonPress-1>", self._down),
                        ("<B1-Motion>", self._drag), ("<ButtonRelease-1>", self._up), ("<Double-Button-1>", self._double)):
            w.bind(seq, fn, add="+")
        bind_right_click(w, self._menu)
        if self.fill:
            w.bind("<Configure>", lambda e: self._later(self._refit, 40))
        for seq in ("<Control-MouseWheel>",) + (("<Command-MouseWheel>",) if IS_MAC else ()):
            w.bind(seq, lambda e: self._wheel(e, 1 if e.delta > 0 else -1))
        if not IS_WIN and not IS_MAC:
            w.bind("<Control-Button-4>", lambda e: self._wheel(e, 1))
            w.bind("<Control-Button-5>", lambda e: self._wheel(e, -1))

    def _size(self):
        self.update_idletasks()
        w, h = self.widget.winfo_width(), self.widget.winfo_height()
        return (max(w, 300) / 100 / self.px, max(h, 220) / 100 / self.px) if w > 50 and h > 50 else charts.SIZES["Normal"]

    def destroy(self):
        for job in (self._job, self._note):         # a timer must not outlive its window
            if job:
                self.after_cancel(job)
        self._job = self._note = None
        super().destroy()

    def _later(self, fn, ms):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(ms, lambda: (setattr(self, "_job", None), fn()))

    def _refit(self):
        size = self._size()
        if tuple(np.round(size, 3)) != tuple(np.round(self.fig.get_size_inches(), 3)):
            self.fig.set_size_inches(size)
            self.refit()

    def refit(self):
        """New positions for labels and legend after a change of size or zoom."""
        self._clear()
        self.fig.arrange()
        self.paint()

    # ---------------- pointer
    def _pos(self, e):
        return e.x, self.fig.bbox.height - e.y

    def _clear(self):
        self.widget.delete("tip")

    def _legend_at(self, px, py):
        for artists, name in self.fig.legend_keys:
            boxes = [a.get_window_extent(self.fig.canvas.get_renderer()) for a in artists]
            if min(b.x0 for b in boxes) - 3 <= px <= max(b.x1 for b in boxes) + 3 and \
                    min(b.y0 for b in boxes) - 3 <= py <= max(b.y1 for b in boxes) + 3:
                return name
        return None

    def _part_at(self, px, py):
        for key, text in self.fig.parts.items():
            if text.get_window_extent(self.fig.canvas.get_renderer()).padded(3).contains(px, py):
                return key
        return None

    def find(self, px, py):
        hits = [h for h in (hit.find(px, py) for hit in self.fig.hits) if h]
        return min(hits, key=lambda h: h.distance) if hits else None

    def _motion(self, e):
        if self.press:
            return
        px, py = self._pos(e)
        self.hint.config(text=HINT if not self.zoomed else "Ctrl + wheel zooms · Shift + drag moves the view")
        self._clear()
        self.under = None
        name = self._legend_at(px, py)
        if name is not None:
            self.widget.config(cursor="hand2")
            off = name in (self.spec.get("hidden") or [])
            return self._tip(e.x, e.y, f"Click to {'show' if off else 'hide'} {name or 'this series'}", [])
        self.widget.config(cursor="hand2" if self._part_at(px, py) else "")
        self.under = found = self.find(px, py)
        if found:
            self._mark(found.shape)
            self._tip(e.x, e.y, found.head, found.rows)

    def _leave(self, _e=None):
        self._clear()
        self.hint.config(text="")

    def _mark(self, shape):
        c, h = self.widget, self.fig.bbox.height
        if not shape:
            return
        if shape[0] == "dot":
            _, x, y, r = shape
            c.create_oval(x - r, h - y - r, x + r, h - y + r, outline=charts.INK, width=2 * self.px, tags="tip")
        elif shape[0] == "poly":
            pts = [v for x, y in shape[1] for v in (x, h - y)]
            if len(pts) >= 6:
                c.create_polygon(pts, outline=charts.INK, fill="", width=1.6 * self.px, tags="tip")
        else:
            _, x, y0, y1, dots = shape
            c.create_line(x, h - y0, x, h - y1, fill="#9A9A9A", tags="tip")
            r = 4.5 * self.px
            for dx, dy, color in dots:
                c.create_oval(dx - r, h - dy - r, dx + r, h - dy + r, outline="white", fill=color, width=1.5, tags="tip")

    def _tip(self, x, y, head, rows):
        """A small box beside the pointer: value first, then its name."""
        c, k = self.widget, self.px
        cut = lambda t, n: t if len(t) <= n else t[:n - 1] + "…"  # noqa: E731
        more = len(rows) - 14
        rows = [(col, str(v), cut(str(n), 40)) for col, v, n in rows[:14]] + ([(None, "", f"and {more} more")] if more > 0 else [])
        head = cut(str(head), 60)
        line, pad = self.small.metrics("linespace") + 2, 7 * k
        keys = 16 * k if any(r[0] for r in rows) else 0
        values = max([self.bold.measure(r[1]) for r in rows], default=0)
        width = max([self.small.measure(head)] + [keys + values + 8 * k + self.small.measure(r[2]) for r in rows]) + 2 * pad
        height = line * (len(rows) + bool(head)) + 2 * pad - 2
        x0 = x + 14 * k if x + 14 * k + width < c.winfo_width() else max(2, x - 14 * k - width)
        y0 = min(max(2, y - height - 8 * k), max(2, c.winfo_height() - height - 2))
        c.create_rectangle(x0 + 2, y0 + 2, x0 + width + 2, y0 + height + 2, fill="#DDDDDD", outline="", tags="tip")
        c.create_rectangle(x0, y0, x0 + width, y0 + height, fill="white", outline="#B5B5B5", tags="tip")
        ty = y0 + pad - 1
        if head:
            c.create_text(x0 + pad, ty, text=head, font=self.small, fill=charts.INK2, anchor="nw", tags="tip")
            ty += line
        for color, value, name in rows:
            if color:
                c.create_line(x0 + pad, ty + line / 2, x0 + pad + 11 * k, ty + line / 2, fill=color, width=3 * k, tags="tip")
            c.create_text(x0 + pad + keys, ty, text=value, font=self.bold, fill=charts.INK, anchor="nw", tags="tip")
            c.create_text(x0 + pad + keys + values + 8 * k, ty, text=name, font=self.small, fill=charts.INK2, anchor="nw", tags="tip")
            ty += line

    # ---------------- zoom
    def _can_zoom(self):
        return bool(self.fig.home) and self.spec["type"] != "pie"

    def _axis_free(self, a):
        """Charts with bars zoom along their categories only, so that the bars keep their starting point."""
        if self.spec["type"] == "bar":
            return a == ("y" if self.spec.get("orientation") == "h" else "x")
        return a == "x" or self.spec["type"] not in ("hist", "acf")

    def _down(self, e):
        self._clear()
        px, py = self._pos(e)
        self.press = (e.x, e.y, bool(e.state & 1), self._legend_at(px, py))
        if self._can_zoom():
            ax = self.fig.axes[0]
            self.start = (ax.get_xlim(), ax.get_ylim())

    def _drag(self, e):
        if not self.press or not self._can_zoom() or self.press[3] is not None:
            return
        x0, y0, shift, _ = self.press
        ax = self.fig.axes[0]
        if shift:
            (bx, by), h = ax.bbox.size, self.fig.bbox.height
            for a, d, size, lim, setter in (("x", x0 - e.x, bx, self.start[0], ax.set_xlim), ("y", e.y - y0, by, self.start[1], ax.set_ylim)):
                scale = ax.get_xscale() if a == "x" else ax.get_yscale()
                if self._axis_free(a) and scale == "linear" and h:
                    step = d / size * (lim[1] - lim[0])
                    setter(lim[0] + step, lim[1] + step)
            self._show_zoomed()
            return self._later(self.paint, 15)
        self.widget.delete("tip")
        self.widget.create_rectangle(x0, y0, e.x, e.y, outline=charts.PALETTE[0], width=1.5, dash=(4, 3), tags="tip")

    def _up(self, e):
        press, self.press = self.press, None
        if not press:
            return
        x0, y0, shift, name = press
        self._clear()
        if name is not None:
            if self._legend_at(*self._pos(e)) == name:
                self.toggle(name)
            return
        w, h = abs(e.x - x0), abs(e.y - y0)
        if shift and self._can_zoom():
            return self._later(self.refit, 1)       # labels and lines for the new part
        if not self._can_zoom() or max(w, h) < 12 * self.px:
            return
        ax, H = self.fig.axes[0], self.fig.bbox.height
        inv = ax.transData.inverted()
        (xa, ya), (xb, yb) = inv.transform((min(x0, e.x), H - max(y0, e.y))), inv.transform((max(x0, e.x), H - min(y0, e.y)))
        box = 12 * self.px
        self.zoom((xa, xb) if w >= box else None, (ya, yb) if h >= box else None)

    def zoom(self, x=None, y=None):
        """Shows only this part of the axes, within the original limits."""
        ax = self.fig.axes[0]
        for a, lim, home in (("x", x, self.fig.home[0][0]), ("y", y, self.fig.home[0][1])):
            if lim is None or not self._axis_free(a):
                continue
            lo, hi = max(min(lim), min(home)), min(max(lim), max(home))
            if [c for c in self.fig.categories if c.which == a]:
                least = 10 if self.spec["type"] == "dendrogram" else 1
                if hi - lo < least:
                    mid = (hi + lo) / 2
                    lo, hi = mid - least / 2, mid + least / 2
            if hi > lo and math.isfinite(hi - lo):
                (ax.set_xlim if a == "x" else ax.set_ylim)(*((lo, hi) if home[0] < home[1] else (hi, lo)))
        self._show_zoomed()
        self.refit()

    def _show_zoomed(self):
        ax = self.fig.axes[0]
        self.zoomed = (ax.get_xlim(), ax.get_ylim()) != self.fig.home[0]
        w = self.links["Reset zoom"]
        if self.zoomed:
            w.pack(side="left", before=self.hint)
        else:
            w.pack_forget()

    def _wheel(self, e, direction):
        if not self._can_zoom():
            return "break"
        ax, (px, py) = self.fig.axes[0], self._pos(e)
        new = []
        for i, (a, f0, f1) in enumerate((("x", ax.bbox.x0, ax.bbox.x1), ("y", ax.bbox.y0, ax.bbox.y1))):
            at, half = min(max((px, py)[i], f0), f1), 1 / 1.25 if direction > 0 else 1.25
            ends = [at + (f0 - at) * half, at + (f1 - at) * half]
            inv = ax.transData.inverted()
            new.append(tuple(inv.transform((v, py) if a == "x" else (px, v))[i] for v in ends))
        self.zoom(*new)
        return "break"

    def reset(self):
        if self.fig.home:
            ax = self.fig.axes[0]
            ax.set_xlim(self.fig.home[0][0])
            ax.set_ylim(self.fig.home[0][1])
            self._show_zoomed()
            self.refit()

    # ---------------- changes
    def change(self, **settings):
        self.spec.update(settings)
        self.redraw()
        if self.on_change:
            self.on_change()

    def toggle(self, name):
        """Hides or shows a series; the last visible one stays."""
        hidden = list(self.spec.get("hidden") or [])
        names = [n for _, n in self.fig.legend_keys]
        if name in hidden:
            hidden.remove(name)
        elif len(set(names) - set(hidden)) > 1:
            hidden.append(name)
        else:
            return self.bell()
        self.change(hidden=hidden)

    def _double(self, e):
        px, py = self._pos(e)
        self.press = None
        if self._legend_at(px, py) is not None:
            return self._down(e)                    # two quick clicks on the legend are two clicks
        if not self.on_edit:
            return
        found = self.find(px, py)
        if found and found.case is not None and self.on_case:
            return self.on_case(found.case)
        self.on_edit(self._part_at(px, py))

    def _menu(self, e):
        self._clear()
        if self.menu:
            self.menu.destroy()
        s, m, found = self.spec, tk.Menu(self, tearoff=0), self.find(*self._pos(e))
        self._vars = []

        def sub(label, options, current, fn):
            v, sm = tk.StringVar(value=str(current)), tk.Menu(m, tearoff=0)
            self._vars.append(v)
            for text in options:
                sm.add_radiobutton(label=text, value=text, variable=v, command=lambda text=text: fn(text))
            m.add_cascade(label=label, menu=sm)
            return sm

        def check(label, key, default=False):
            v = tk.BooleanVar(value=bool(charts.option(s, key, default)))
            self._vars.append(v)
            m.add_checkbutton(label=label, variable=v, command=lambda: self.change(**{key: v.get()}))
        if found and found.case is not None and self.on_case:
            m.add_command(label=f"Go to case {found.case} in the data", command=lambda: self.on_case(found.case))
            m.add_separator()
        if self.on_edit:
            m.add_command(label="Edit chart…", command=self.on_edit)
            m.add_command(label="Enlarge", command=self.enlarge)
            m.add_separator()
        t, kinds = s["type"], family(s)
        if len(kinds) > 1:
            sub("Chart type", kinds, current_type(s), lambda k: self.change(**FAMILY[k]))
        if t in ("bar", "line", "pie", "box", "errorbar"):
            sub("Order", ORDERS, {v: k for k, v in ORDERS.items()}.get(s.get("order")), lambda k: self.change(order=ORDERS[k]))
        if t in ("box", "errorbar"):
            v = tk.BooleanVar(value=s.get("orientation") == "h")
            self._vars.append(v)
            m.add_checkbutton(label="Horizontal", variable=v, command=lambda: self.change(orientation="h" if v.get() else None))
        names = charts.series_names(s)
        if len(names) <= 1 or t in ("box", "hist", "qq"):
            sm = sub("Colour", charts.COLORS, {v: k for k, v in charts.COLORS.items()}.get(charts.option(s, "color"), "Blue"),
                     lambda k: self.change(color=charts.COLORS[k]))
            sm.add_separator()
            sm.add_command(label="More colours…", command=self._pick_color)
        else:
            sub("Colours", charts.PALETTES, charts.option(s, "palette", "Standard"), lambda k: self.change(palette=k, series_colors=None))
        if self.fig.entries:
            sub("Legend", LEGENDS, charts.option(s, "legend", "Automatic"), lambda k: self.change(legend=k))
        if t == "scatter":
            now = {True: "linear"}.get(s.get("fit"), s.get("fit") or False)
            sub("Fit line", FITS, {v: k for k, v in FITS.items()}.get(now), lambda k: self.change(fit=FITS[k]))
        if t in ("bar", "line", "pie", "hist", "errorbar"):
            check("Show values", "data_labels", bool(self.fig.value_labels) or t == "pie")
        if t == "hist":
            check("Normal curve", "normal")
        if t == "box":
            check("Show every case", "points")
        if t != "pie":
            check("Grid lines", "grid", True)
        m.add_separator()
        m.add_command(label="Copy image", command=self.copy_image)
        m.add_command(label="Copy data", command=self.copy_data)
        m.add_command(label="Save image as…", command=self.save_image)
        if self.zoomed:
            m.add_command(label="Reset zoom", command=self.reset)
        for label, fn in self.commands:
            m.add_separator()
            m.add_command(label=label, command=fn)
        self.menu = m
        m.tk_popup(e.x_root, e.y_root)

    def _pick_color(self):
        c = colorchooser.askcolor(charts.option(self.spec, "color") or charts.PALETTE[0], parent=self, title="Chart colour")[1]
        if c:
            self.change(color=c)

    # ---------------- output
    def picture(self, dpi=200):
        """The chart as now shown (with zoom) as PNG data."""
        buf = io.BytesIO()
        fig = charts.render(self.spec, tuple(self.fig.get_size_inches()))
        if self.zoomed:
            fig.axes[0].set_xlim(self.fig.axes[0].get_xlim())
            fig.axes[0].set_ylim(self.fig.axes[0].get_ylim())
            fig.arrange()
        fig.savefig(buf, format="png", dpi=dpi)
        return buf.getvalue()

    def _say(self, text):
        def clear():
            self._note = None
            if self.hint.cget("text") == text:
                self.hint.config(text="")
        self.hint.config(text=text)
        if self._note:
            self.after_cancel(self._note)
        self._note = self.after(4000, clear)

    def copy_image(self):
        if copy_picture(self.picture()):
            self._say("Copied. Paste it into Word, PowerPoint or an e-mail.")
        else:
            messagebox.showinfo("Copy", "This computer does not let SAV Viewer copy pictures. Use Save image instead.", parent=self)

    def copy_data(self):
        heads, rows = charts.table(self.spec)
        text = "\n".join("\t".join("" if v is None or v != v else str(v).replace("\t", " ") for v in r) for r in [heads, *rows])
        self.clipboard_clear()
        self.clipboard_append(text)
        self._say("Data copied. Paste it into a spreadsheet.")

    def save_image(self):
        p = filedialog.asksaveasfilename(parent=self, defaultextension=".png", initialfile="chart.png",
                                         filetypes=[("PNG picture", "*.png"), ("SVG drawing", "*.svg"), ("PDF", "*.pdf")])
        if not p:
            return
        try:
            if p.lower().endswith(".png"):
                with open(p, "wb") as f:
                    f.write(self.picture(300))
            else:
                charts.render(self.spec, tuple(self.fig.get_size_inches())).savefig(p)
        except (OSError, ValueError) as e:
            return messagebox.showerror("Save image", f"The image could not be saved.\n\n{e}", parent=self)
        self._say("Saved.")

    def enlarge(self):
        w = tk.Toplevel(self)
        w.title(self.spec.get("title") or "Chart")
        width, height = int(self.winfo_screenwidth() * 0.75), int(self.winfo_screenheight() * 0.75)
        w.geometry(f"{width}x{height}+{(self.winfo_screenwidth() - width) // 2}+{(self.winfo_screenheight() - height) // 3}")
        w.minsize(420, 320)
        w.configure(bg=BG)
        w.update_idletasks()
        big = ChartView(w, self.spec, on_change=self._from_big, fill=True, on_case=self.on_case)
        big.pack(fill="both", expand=True, padx=10, pady=8)
        w.bind("<Escape>", lambda e: w.destroy())
        w.focus_set()
        self.big = big
        return big

    def _from_big(self):
        if self.winfo_exists():
            self.redraw()
            if self.on_change:
                self.on_change()


# ==================================================================== editor
class ChartEditor(tk.Toplevel):
    """Every option of a chart beside a live preview. on_apply() is called when the changes are accepted."""
    def __init__(self, parent, spec, on_apply, original=None, part=None):
        super().__init__(parent)
        self.title("Edit chart")
        self.transient(parent)
        k = ui_scale(self)
        self.target, self.on_apply, self.original = spec, on_apply, original or spec
        self.spec = copy.deepcopy(spec)
        w, h = min(int(1120 * k), self.winfo_screenwidth() - 60), min(int(660 * k), self.winfo_screenheight() - 120)
        self.geometry(f"{w}x{h}+{max(0, (self.winfo_screenwidth() - w) // 2)}+{max(0, (self.winfo_screenheight() - h) // 3)}")
        self.minsize(int(760 * k), int(480 * k))
        foot = ttk.Frame(self, padding=(10, 6))
        foot.pack(side="bottom", fill="x")
        ttk.Button(foot, text="OK", command=self.ok).pack(side="right", padx=3)
        ttk.Button(foot, text="Cancel", command=self.destroy).pack(side="right", padx=3)
        ttk.Button(foot, text="Undo all changes", command=self.start_over).pack(side="left", padx=3)
        ttk.Button(foot, text="Use this style for new charts", command=self.keep_style).pack(side="left", padx=3)
        self.said = ttk.Label(foot, foreground="#555")
        self.said.pack(side="left", padx=8)
        self.side = ttk.Frame(self, width=int(370 * k), padding=(0, 8, 10, 0))
        self.side.pack(side="right", fill="y")
        self.side.pack_propagate(False)
        self.v, self._job = {}, None
        self.update_idletasks()
        self.view = ChartView(self, self.spec, on_change=self.build, fill=True)
        self.view.pack(side="left", fill="both", expand=True, padx=10, pady=8)
        self.book = None
        self.build()
        self.bind("<Escape>", lambda e: self.destroy())
        if part in self.v:
            self.focus_entry(part)

    # ---------------- controls
    def build(self):
        """The option pages for the present chart type."""
        at = self.book.index("current") if self.book else 0
        if self.book:
            self.book.destroy()
        self.v, self.entries = {}, {}
        self.book = ttk.Notebook(self.side)
        self.book.pack(fill="both", expand=True)
        s, t = self.spec, self.spec["type"]
        cats = t in ("bar", "line", "box", "errorbar")
        numeric_x = t in ("scatter", "hist", "qq", "lines", "biplot")
        p = self.page("Text")
        self.entry(p, "title", "Title")
        self.entry(p, "subtitle", "Line under the title", hint="Leave empty for the automatic summary.")
        self.check(p, "summary", "Show the automatic summary", True)
        if t != "pie":
            self.entry(p, "xlabel", "Category axis title" if cats else "Horizontal axis title")
            self.entry(p, "ylabel", "Value axis title" if cats else "Vertical axis title")
        if self.view.fig.entries:
            self.entry(p, "legend_title", "Legend title")
        self.slider(p, "font_size", "Text size", 7, 16, 9, whole=True)

        p = self.page("Style")
        kinds = family(s)
        if len(kinds) > 1:
            self.combo(p, "_type", "Chart type", {n: n for n in kinds}, current_type(s), lambda n: self.set_many(FAMILY[n]))
        if t in ("box", "errorbar"):
            self.combo(p, "orientation", "Direction", {"Vertical": None, "Horizontal": "h"})
        names = [n for n in charts.series_names(s)]
        if len(names) > 1:
            self.combo(p, "palette", "Colours", {n: n for n in charts.PALETTES}, charts.option(s, "palette", "Standard"),
                       lambda n: self.set_many({"palette": n, "series_colors": None}))
            self.series_color(p, names)
        else:
            self.main_color(p)
        self.combo(p, "size", "Size in the output", {n: n for n in charts.SIZES}, charts.option(s, "size", "Normal"))
        if t in ("bar", "box"):
            self.slider(p, "bar_width", "Width of the " + ("bars" if t == "bar" else "boxes"), 0.1, 1.0, 0.6)
        if t in ("line", "lines", "errorbar", "control", "scatter"):
            self.slider(p, "line_width", "Line thickness", 0.5, 5, 2)
        if t in ("scatter", "qq") or s.get("points") and t == "lines":
            self.slider(p, "marker_size", "Point size", 4, 120, 30)
            self.slider(p, "alpha", "Point opacity", 0.05, 1.0, 0.7)
        if self.view.fig.entries or t == "pie":
            self.combo(p, "legend", "Legend", {n: n for n in LEGENDS}, charts.option(s, "legend", "Automatic"))

        p = self.page("Data")
        if cats or t == "pie":
            self.combo(p, "order", "Order", ORDERS)
        if t in ("bar", "line", "pie", "hist", "errorbar"):
            self.check(p, "data_labels", "Show values", bool(self.view.fig.value_labels) or t == "pie")
            self.combo(p, "label_decimals", "Decimals of values", {"Automatic": None, "0": 0, "1": 1, "2": 2, "3": 3})
        if t == "hist":
            self.check(p, "normal", "Normal curve")
            self.check(p, "mean_line", "Line at the mean")
            self.slider(p, "bins", "Number of bars", 3, 60, 12, whole=True)
        if t == "scatter":
            self.combo(p, "fit", "Fit line", FITS, {v: k for k, v in FITS.items()}.get({True: "linear"}.get(s.get("fit"), s.get("fit") or False)))
            if len(s["groups"]) > 1:
                self.check(p, "fit_groups", "A line for each group")
            self.check(p, "band", "95 % confidence band of the line")
        if t == "box":
            self.check(p, "points", "Show every case as a dot")
            self.check(p, "means", "Mark the mean")
            if s.get("cases"):
                self.check(p, "case_labels", "Case numbers of outliers", True)
        if len(names) > 1 and t in ("bar", "line", "scatter", "lines"):
            self.shown(p, names)
        if not p.winfo_children():
            self.book.forget(p)

        if t != "pie":
            p = self.page("Axes")
            grids = {"Automatic": True, "Both directions": "both", "None": False}
            self.combo(p, "grid", "Grid lines", grids, {v: k for k, v in grids.items()}.get(charts.option(s, "grid", True), "Automatic"))
            if cats or t in ("control", "dendrogram", "forest"):
                self.combo(p, "label_angle", "Category labels", {"Automatic": None, "Horizontal": 0, "Slanted": 45, "Upright": 90})
            if t not in ("forest", "dendrogram"):
                self.limits(p, "Value axis" if cats else "Vertical axis", "ymin", "ymax")
                if t not in ("acf",):
                    self.check(p, "ylog", "Logarithmic value axis" if cats else "Logarithmic vertical axis")
            if numeric_x:
                self.limits(p, "Horizontal axis", "xmin", "xmax")
                self.check(p, "xlog", "Logarithmic horizontal axis")
            if t not in ("forest", "dendrogram"):
                self.number(p, "ref", "Reference line at")
                self.entry(p, "ref_label", "Name of the reference line")
        self.book.select(min(at, self.book.index("end") - 1))

    def page(self, name):
        f = ttk.Frame(self.book, padding=12)
        f.columnconfigure(0, weight=1)
        self.book.add(f, text=name)
        return f

    def set(self, key, value):
        self.spec[key] = value
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(180, self.draw)

    def set_many(self, settings):
        self.spec.update(settings)
        self.view.redraw()
        self.build()

    def draw(self):
        self._job = None
        if self.winfo_exists():
            self.view.redraw()

    def entry(self, p, key, label, hint=None):
        ttk.Label(p, text=label).grid(sticky="w", pady=(6, 0))
        v = self.v[key] = tk.StringVar(value=self.spec.get(key) or "")
        e = self.entries[key] = ttk.Entry(p, textvariable=v)
        e.grid(sticky="we")
        if hint:
            ttk.Label(p, text=hint, foreground="#666").grid(sticky="w")
        v.trace_add("write", lambda *_: self.set(key, v.get()))

    def check(self, p, key, label, default=False):
        v = self.v[key] = tk.BooleanVar(value=bool(charts.option(self.spec, key, default)))
        ttk.Checkbutton(p, text=label, variable=v, command=lambda: self.set(key, v.get())).grid(sticky="w", pady=(8, 0))

    def combo(self, p, key, label, options, current=None, fn=None):
        ttk.Label(p, text=label).grid(sticky="w", pady=(8, 0))
        if current is None:
            current = {repr(v): n for n, v in options.items()}.get(repr(self.spec.get(key)), next(iter(options)))
        v = self.v[key] = tk.StringVar(value=current)
        c = ttk.Combobox(p, textvariable=v, values=list(options), state="readonly")
        c.grid(sticky="we")
        c.bind("<<ComboboxSelected>>", lambda e: fn(v.get()) if fn else self.set(key, options[v.get()]))

    def slider(self, p, key, label, lo, hi, default, whole=False):
        now = charts.option(self.spec, key)
        text = lambda x: f"{label}: {x:.0f}" if whole else f"{label}: {x:.2g}" if hi <= 10 else f"{label}: {x:.0f}"  # noqa: E731
        lab = ttk.Label(p, text=text(now) if now is not None else f"{label}: automatic")
        lab.grid(sticky="w", pady=(8, 0))
        v = self.v[key] = tk.DoubleVar(value=now if now is not None else default)

        def moved(_x):
            x = round(v.get()) if whole else round(v.get(), 2)
            lab.config(text=text(x))
            self.set(key, x)
        row = ttk.Frame(p)
        row.grid(sticky="we")
        ttk.Scale(row, from_=lo, to=hi, variable=v, command=moved).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Auto", width=5, command=lambda: (v.set(default), self.set(key, None), lab.config(text=f"{label}: automatic"))) \
            .pack(side="left", padx=(6, 0))

    def _number(self, parent, key, width=10):
        now = self.spec.get(key)
        v = self.v[key] = tk.StringVar(value="" if now is None else f"{now:.12g}")
        e = ttk.Entry(parent, textvariable=v, width=width)

        def typed(*_):
            text = v.get().strip().replace("−", "-")
            if text.count(",") == 1 and "." not in text:
                text = text.replace(",", ".")
            try:
                x = float(text) if text else None
            except ValueError:
                return
            if x is None or math.isfinite(x):
                self.set(key, x)
        v.trace_add("write", typed)
        return e

    def number(self, p, key, label):
        ttk.Label(p, text=label).grid(sticky="w", pady=(8, 0))
        self._number(p, key).grid(sticky="w")

    def limits(self, p, label, lo, hi):
        ttk.Label(p, text=f"{label}: from – to (empty = automatic)").grid(sticky="w", pady=(8, 0))
        row = ttk.Frame(p)
        row.grid(sticky="w")
        self._number(row, lo).pack(side="left")
        ttk.Label(row, text=" – ").pack(side="left")
        self._number(row, hi).pack(side="left")

    def _swatch(self, parent, get, put):
        b = tk.Button(parent, width=4, relief="solid", borderwidth=1, bg=get(), activebackground=get(), cursor="hand2")

        def pick():
            c = colorchooser.askcolor(get(), parent=self, title="Colour")[1]
            if c:
                put(c)
                b.config(bg=c, activebackground=c)
        b.config(command=pick)
        return b

    def main_color(self, p):
        ttk.Label(p, text="Colour").grid(sticky="w", pady=(8, 0))
        row = ttk.Frame(p)
        row.grid(sticky="we")
        get = lambda: charts.option(self.spec, "color") or charts.PALETTE[0]  # noqa: E731
        sw = self._swatch(row, get, lambda c: (self.set("color", c), v.set("Own colour")))
        sw.pack(side="right")
        v = self.v["color"] = tk.StringVar(value={x: n for n, x in charts.COLORS.items()}.get(get(), "Own colour"))
        c = ttk.Combobox(row, textvariable=v, values=list(charts.COLORS), state="readonly")
        c.pack(side="left", fill="x", expand=True, padx=(0, 6))
        c.bind("<<ComboboxSelected>>", lambda e: (self.set("color", charts.COLORS[v.get()]), sw.config(bg=charts.COLORS[v.get()])))

    def series_color(self, p, names):
        ttk.Label(p, text="Colour of one part").grid(sticky="w", pady=(8, 0))
        row = ttk.Frame(p)
        row.grid(sticky="we")
        v = self.v["_series"] = tk.StringVar(value=names[0])

        def get():
            d = charts.Drawing.__new__(charts.Drawing)
            d.spec, d.hidden, d.color = self.spec, set(), charts.PALETTE[0]
            return d.looks(names)[names.index(v.get())]["color"]
        sw = self._swatch(row, get, lambda c: self.set("series_colors", {**(self.spec.get("series_colors") or {}), v.get(): c}))
        sw.pack(side="right")
        c = ttk.Combobox(row, textvariable=v, values=names, state="readonly")
        c.pack(side="left", fill="x", expand=True, padx=(0, 6))
        c.bind("<<ComboboxSelected>>", lambda e: sw.config(bg=get(), activebackground=get()))

    def shown(self, p, names):
        hidden = set(self.spec.get("hidden") or [])
        ttk.Label(p, text="Shown (you can also click the legend):").grid(sticky="w", pady=(12, 0))
        if len(names) <= 10:
            on = {n: tk.BooleanVar(value=n not in hidden) for n in names}
            self.v["_shown"] = on

            def ticked(n):
                if not any(v.get() for v in on.values()):       # something has to stay
                    on[n].set(True)
                    return self.bell()
                self.set("hidden", [m for m in names if not on[m].get()])
            for n in names:
                ttk.Checkbutton(p, text=n if len(n) < 46 else n[:45] + "…", variable=on[n], command=lambda n=n: ticked(n)).grid(sticky="w")
            return
        box = tk.Listbox(p, selectmode="multiple", height=12, exportselection=False)
        box.grid(sticky="we")
        for i, n in enumerate(names):
            box.insert("end", n or "(no name)")
            if n not in hidden:
                box.selection_set(i)

        def chosen(_e):
            keep = {names[i] for i in box.curselection()}
            if keep:
                self.set("hidden", [n for n in names if n not in keep])
        box.bind("<<ListboxSelect>>", chosen)

    def focus_entry(self, key):
        if key in self.entries:
            self.update_idletasks()
            self.entries[key].focus_set()
            self.entries[key].selection_range(0, "end")

    # ---------------- finish
    def destroy(self):
        if self._job:
            self.after_cancel(self._job)
            self._job = None
        super().destroy()

    def ok(self):
        self.target.clear()
        self.target.update(self.spec)
        self.on_apply()
        self.destroy()

    def start_over(self):
        self.spec.clear()
        self.spec.update(copy.deepcopy(self.original))
        self.view.redraw()
        self.build()

    def keep_style(self):
        for k in charts.STYLE_KEYS:
            if self.spec.get(k) is not None:
                charts.STYLE[k] = self.spec[k]
        self.said.config(text="New charts will use these colours, sizes and legend.")
        app = self.nametowidget(".")
        if hasattr(app, "save_settings"):
            app.save_settings()
