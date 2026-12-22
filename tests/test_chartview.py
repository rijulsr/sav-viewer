"""Charts in the Output window: pointer, zoom, legend, menu, editor. The window is invisible.
Run with:  python tests/test_chartview.py"""

import copy
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import ui
from ui import pump
from test_charts import specs

from savviewer import charts, chartview
from savviewer.chartview import ChartEditor, ChartView

TMP = Path(tempfile.mkdtemp())
a = ui.make(focus=False)
tk.Menu.tk_popup = lambda self, *_a, **_k: None         # a real menu would wait for a click
pictures = []
chartview.copy_picture = lambda png: pictures.append(png) or True       # leaves the real clipboard alone
ALL = specs()
specs = lambda: ALL  # noqa: E731 - the same numbers every time
PART = [a for a in sys.argv[1:] if "/" in a]
KINDS = ["bar grouped", "line", "pie", "hist", "scatter", "box", "errorbar", "lines", "survival", "forest", "qq", "biplot", "bar"]
if PART:                    # "1/2" on the command line: the first half of the chart types
    KINDS = KINDS[int(PART[0].split("/")[0]) - 1::int(PART[0].split("/")[1])]


def window():
    w = tk.Toplevel(a)
    w.attributes("-alpha", 0)
    w.geometry("900x640+20+20")
    return w


def view(spec, **k):
    v = ChartView(window(), copy.deepcopy(spec), **k)
    v.pack(fill="both", expand=True)
    pump(a, 80)
    return v


def at(v, px, py):
    return {"x": int(round(px)), "y": int(round(v.fig.bbox.height - py))}


def data_point(v, x, y):
    return at(v, *v.fig.axes[0].transData.transform((x, y)))


def double(v, p):
    for _ in range(2):
        v.widget.event_generate("<ButtonPress-1>", **p)
        v.widget.event_generate("<ButtonRelease-1>", **p)


def drag(v, p, q, state=0):
    v.widget.event_generate("<ButtonPress-1>", **p, state=state)
    for f in (.3, .7, 1):
        v.widget.event_generate("<B1-Motion>", x=int(p["x"] + f * (q["x"] - p["x"])), y=int(p["y"] + f * (q["y"] - p["y"])), state=state | 256)
    v.widget.event_generate("<ButtonRelease-1>", **q, state=state | 256)
    pump(a, 60)


def tip(v):
    return [v.widget.itemcget(i, "text") for i in v.widget.find_withtag("tip") if v.widget.type(i) == "text"]


def test_tooltip():
    s = specs()["scatter"]
    v = view(s)
    x, y = s["groups"][1][1][4], s["groups"][1][2][4]
    v.widget.event_generate("<Motion>", **data_point(v, x, y))
    got = tip(v)
    assert got[0].startswith("Case 45 · Clinic B") and got[1] == charts.num(x), got
    v.widget.event_generate("<Leave>")
    assert not v.widget.find_withtag("tip")
    for name in KINDS:                      # everywhere on every chart, also outside and at the edges
        v = view(specs()[name])
        W, H = v.widget.winfo_width(), v.widget.winfo_height()
        for i in range(0, 11):
            for j in range(0, 11):
                v.widget.event_generate("<Motion>", x=W * i // 10, y=H * j // 10)
                b = v.widget.bbox("tip")
                assert not b or (b[0] >= -3 and b[2] <= W + 5), (name, "the tooltip sticks out", b, W)
        v.winfo_toplevel().destroy()


def test_zoom():
    v = view(specs()["scatter"])
    home = v.fig.home[0]
    drag(v, data_point(v, 1, .5), data_point(v, 3, 2))
    (x0, x1), (y0, y1) = v.fig.axes[0].get_xlim(), v.fig.axes[0].get_ylim()
    assert abs(x0 - 1) < .05 and abs(x1 - 3) < .05 and abs(y0 - .5) < .05 and abs(y1 - 2) < .05, (x0, x1, y0, y1)
    assert v.links["Reset zoom"].winfo_manager()
    drag(v, at(v, 400, 300), at(v, 340, 300), state=1)          # Shift + drag moves the view
    assert v.fig.axes[0].get_xlim()[0] > x0 + .05
    v.change(grid=False)                                        # the zoom survives a change of style
    assert v.zoomed
    v.reset()
    assert (v.fig.axes[0].get_xlim(), v.fig.axes[0].get_ylim()) == home and not v.links["Reset zoom"].winfo_manager()
    v.zoom((-1e9, 1e9), (-1e9, 1e9))                            # never beyond the data
    assert (v.fig.axes[0].get_xlim(), v.fig.axes[0].get_ylim()) == home
    v = view(specs()["bar"])
    low = v.fig.axes[0].get_ylim()
    drag(v, data_point(v, 1.6, 10), data_point(v, 5.4, 30))
    assert v.fig.axes[0].get_ylim() == low and abs(v.fig.axes[0].get_xlim()[0] - 1.6) < .05, "bars must keep their base"
    for name in KINDS:
        v = view(specs()[name])
        for d in (1, 1, 1, -1, 1, -1, -1, -1, -1):
            v._wheel(type("E", (), {"x": 300, "y": 200}), d)
        drag(v, {"x": 200, "y": 150}, {"x": 330, "y": 260})
        v.reset()
        v.winfo_toplevel().destroy()


def test_legend():
    changed = []
    v = view(specs()["bar grouped"], on_change=lambda: changed.append(1))

    def click(name):
        t = next(art[1] for art, n in v.fig.legend_keys if n == name).get_window_extent()
        p = at(v, (t.x0 + t.x1) / 2, (t.y0 + t.y1) / 2)
        v.widget.event_generate("<Motion>", **p)
        assert "Click to" in tip(v)[0]
        v.widget.event_generate("<ButtonPress-1>", **p)
        v.widget.event_generate("<ButtonRelease-1>", **p)
        a.update()
    click("Treatment B")
    assert v.spec["hidden"] == ["Treatment B"] and changed
    click("Treatment A"), click("Treatment C"), click("Treatment D")
    assert len(v.spec["hidden"]) == 3, "one series has to stay"
    click("Treatment B")
    assert "Treatment B" not in v.spec["hidden"]


def test_menu():
    """Every entry of the right-click menu on every chart."""
    def run(m):
        for i in range((m.index("end") if m.index("end") is not None else -1) + 1):
            kind = m.type(i)
            if kind == "cascade":
                yield from run(m.nametowidget(m.entrycget(i, "menu")))
            elif kind != "separator" and m.entrycget(i, "label") != "More colours…":
                yield m, i
    n, edits = 0, []
    for name in KINDS:
        v = view(specs()[name], on_edit=lambda part=None: edits.append(part), on_case=edits.append)
        v._menu(type("E", (), {"x": 300, "y": 200, "x_root": 0, "y_root": 0}))
        count = len(list(run(v.menu)))
        for k in range(count):
            v.spec.clear()
            v.spec.update(copy.deepcopy(specs()[name]))
            v.redraw()
            v._menu(type("E", (), {"x": 300, "y": 200, "x_root": 0, "y_root": 0}))
            m, i = list(run(v.menu))[k]
            m.invoke(i)
            a.update()
            n += 1
            assert not ui.errors and not charts.failures, (name, m.entrycget(i, "label"), ui.errors, charts.failures)
        v.winfo_toplevel().destroy()
    assert pictures and pictures[0][:4] == b"\x89PNG" and ui.clip["text"].count("\n") > 3
    print(f"      {n} menu entries")


def controls(w):
    for c in w.winfo_children():
        yield c
        yield from controls(c)


def test_editor():
    """Every control of the editor on every chart type."""
    n = 0
    for name in KINDS:
        spec = copy.deepcopy(specs()[name])
        before, done = copy.deepcopy(spec), []
        ed = ChartEditor(window(), spec, lambda: done.append(1))
        ed.attributes("-alpha", 0)
        pump(a, 60)
        for tab in range(ed.book.index("end")):
            ed.start_over()
            ed.book.select(tab)
            a.update()
            for k in range(len([c for c in controls(ed.book.nametowidget(ed.book.tabs()[tab]))])):
                a.update()
                every = list(controls(ed.book.nametowidget(ed.book.tabs()[tab])))      # a choice can rebuild the page
                if k >= len(every):
                    break
                c, old = every[k], copy.deepcopy(ed.spec)
                assert c.winfo_ismapped(), (name, tab, c)
                assert c.winfo_y() + c.winfo_height() <= c.master.winfo_height() + 2, (name, ed.book.tab(tab, "text"), "does not fit", c)
                if isinstance(c, ttk.Combobox):
                    c.set(c["values"][-1])
                    c.event_generate("<<ComboboxSelected>>")
                elif isinstance(c, ttk.Entry):
                    c.delete(0, "end")
                    c.insert(0, "12")
                elif isinstance(c, (ttk.Checkbutton, ttk.Button)):
                    c.invoke()
                elif isinstance(c, ttk.Scale):
                    c.set((c.cget("from") + c.cget("to")) / 2)
                else:
                    continue
                n += 1
                if ed._job:
                    ed.after_cancel(ed._job)
                    ed.draw()
                assert not ui.errors and not charts.failures, (name, old, ed.spec, ui.errors, charts.failures)
        assert spec == before, "the chart changed before OK"
        ed.start_over()
        assert {k: v for k, v in ed.spec.items() if v is not None} == {k: v for k, v in before.items() if v is not None}
        ed.v["title"].set("New title")
        ed.ok()
        assert spec["title"] == "New title" and done == [1]
    print(f"      {n} controls")


def test_output_window():
    a.open_sample()
    a.run_syntax("GRAPH /SCATTERPLOT(BIVAR)=marker1 WITH marker3 BY group.\nGRAPH /BAR(GROUPED)=COUNT BY stage BY sex.")
    o = a.outwin
    o.attributes("-alpha", 0)
    a.update()

    def views(w):
        for c in w.winfo_children():
            if isinstance(c, ChartView):
                yield c
            yield from views(c)
    v, b = views(o)
    s = v.spec
    p = data_point(v, s["groups"][0][1][5], s["groups"][0][2][5])
    double(v, p)            # a double-click on a point shows its case
    a.update()
    assert a.data_grid.cur[0] == s["cases"][0][5] - 1, (a.data_grid.cur, s["cases"][0][5])
    a.ds.df = a.ds.df.iloc[:3].reset_index(drop=True)
    a.ds.version += 1
    v.on_case(200)
    assert "no case 200" in ui.asked[-1][1]
    t = b.fig.parts["title"].get_window_extent()
    double(b, at(b, (t.x0 + t.x1) / 2, (t.y0 + t.y1) / 2))
    pump(a, 120)
    ed = o.editor
    assert ed.winfo_exists()
    ed.v["title"].set("Patients by stage")
    ed.ok()
    assert "Patients by stage" in [o.outline.item(c, "text") for n in o.outline.get_children() for c in o.outline.get_children(n)]
    big = b.enlarge()
    pump(a, 120)
    big.toggle("Male")
    assert b.spec["hidden"] == ["Male"] and len(b.fig.axes[0].patches) == 4
    size = big.fig.get_size_inches()[0]
    big.winfo_toplevel().geometry("700x500")
    pump(a, 200)
    assert big.fig.get_size_inches()[0] < size and big.photo.width() == big.widget.winfo_width()
    big.winfo_toplevel().destroy()
    for ext in ("png", "svg", "pdf"):
        chartview.filedialog.asksaveasfilename = lambda ext=ext, **k: str(TMP / f"c.{ext}")
        b.save_image()
        assert (TMP / f"c.{ext}").stat().st_size > 3000
    o._edit_chart(next(it for blk in a.doc.blocks for it in blk.items if it.spec is b.spec), b)
    ed = o.editor
    o.rebuild()                                                 # the chart is drawn again while its editor is open
    ed.v["title"].set("Changed later")
    ed.ok()
    assert [x.spec["title"] for x in views(o)][1] == "Changed later"
    a.open_sample()
    views(o).__next__().on_case(3)
    assert "other data" in ui.asked[-1][1]
    a.run_syntax("GRAPH /SCATTERPLOT(BIVAR)=marker1 WITH marker3.\nSORT CASES BY age.")
    before = len(ui.asked)
    list(views(o))[-1].on_case(3)
    assert "Go there anyway" in ui.asked[-1][1] and len(ui.asked) == before + 1


if __name__ == "__main__":
    chosen = [x for x in sys.argv[1:] if "/" not in x]
    ui.run([(k, f) for k, f in list(globals().items()) if k.startswith("test_") and (not chosen or k[5:] in chosen)])
