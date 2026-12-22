"""Every chart type with ordinary, awkward and random settings: nothing may fail, overlap or stick out.
Run with:  python tests/test_charts.py             (or parts at the same time:  test_charts.py options 1/3)"""

import copy
import sys
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from savviewer import charts
from savviewer.output import OutputDoc
from savviewer.sample import write_sample
from savviewer.syntax import Engine

PART, PARTS = 0, 1          # "2/3" on the command line runs the second third of the long tests
R = np.random.default_rng(5)
TOWNS = ["Amsterdam-Noord", "Rotterdam Centrum", "Utrecht", "Den Haag / Scheveningen", "Eindhoven", "Groningen", "Tilburg",
         "Almere", "Breda", "Nijmegen", "Apeldoorn", "Haarlem", "Enschede", "Arnhem"]


def some(n, low=1, high=90):
    return R.integers(low, high, n).tolist()


def bars(cats, series=1, **more):
    return dict({"type": "bar", "cats": list(cats), "series": [(f"Treatment {'ABCDEFGHIJKL'[k]}", some(len(cats))) for k in range(series)],
                 "title": "Count by place of residence", "xlabel": "Place of residence", "ylabel": "Count", "legend_title": "Study arm"}, **more)


def specs():
    long = [f"A very long answer category number {i} that goes on and on" for i in range(18)]
    pts = [(f"Clinic {c}", R.normal(k, 1, 40).tolist(), R.normal(k % 3, 1, 40).tolist()) for k, c in enumerate("ABCDE")]
    box = [(t, R.lognormal(3, .6, 60).tolist()) for t in TOWNS]
    x = list(range(1, 25))
    return {
        "bar": bars(TOWNS), "bar numbers": bars(range(18, 90)), "bar very many": bars(range(400)), "bar long": bars(long),
        "bar dates": bars([f"20{y:02d}-{m:02d}" for y in range(3, 12) for m in range(1, 13)]), "bar one": bars(["All"]),
        "bar grouped": bars(["Strongly disagree", "Disagree", "Neither agree nor disagree", "Agree", "Strongly agree"], 4),
        "bar negative": bars(TOWNS[:6], series=1) | {"series": [("Change", [-4, 3, -2.5, 6, 0, None])]},
        "bar scripts": bars(["Женщины", "男性", "महिला", "여성", "Ελλάδα", "$x_1$", "50 %", "a_b^c", "", " "]),
        "line": bars(TOWNS, type="line"), "line many": bars(range(1950, 2024), 12, type="line"),
        "pie": bars(TOWNS[:5], type="pie"), "pie many": bars(TOWNS, type="pie"), "pie tiny": bars(TOWNS[:6], type="pie") | {"series": [("Count", [900, 1, 1, 2, 1, 1])]},
        "hist": {"type": "hist", "values": R.lognormal(3, .5, 400).tolist(), "title": "Income", "xlabel": "Income", "normal": True},
        "hist same": {"type": "hist", "values": [5.0] * 20, "title": "Same", "xlabel": "v"},
        "hist ages": {"type": "hist", "values": some(300, 18, 95), "title": "Age", "xlabel": "Age"},
        "qq": {"type": "qq", "values": R.normal(0, 1, 90).tolist(), "title": "Q-Q", "xlabel": "Observed", "ylabel": "Expected"},
        "scatter": {"type": "scatter", "groups": pts, "cases": [list(range(k * 40 + 1, k * 40 + 41)) for k in range(5)], "title": "Clinics", "xlabel": "Dose", "ylabel": "Response"},
        "scatter big": {"type": "scatter", "groups": [("", R.normal(5e7, 1e7, 20000).tolist(), R.normal(0, 1e-5, 20000).tolist())], "title": "Large", "xlabel": "x", "ylabel": "y"},
        "scatter one": {"type": "scatter", "groups": [("", [3.0], [4.0])], "title": "One", "xlabel": "x", "ylabel": "y", "fit": True},
        "box": {"type": "box", "groups": box, "cases": [list(range(k * 60 + 1, k * 60 + 61)) for k in range(14)], "title": "Score", "xlabel": "Town", "ylabel": "Score"},
        "box two": {"type": "box", "groups": [("Case", [1.0, 2, 3, 40]), ("Control", []), ("Other", [2.0])], "title": "Few", "xlabel": "", "ylabel": "Score"},
        "errorbar": {"type": "errorbar", "cats": TOWNS, "means": [50 + i for i in range(14)], "lo": [46 + i for i in range(14)], "hi": [55 + i for i in range(14)], "title": "Mean", "xlabel": "Town", "ylabel": "95% CI"},
        "lines": {"type": "lines", "series": [{"name": f"Set {k}", "x": x, "y": R.normal(k, 1, 24).tolist(), "marker": k % 2 == 0} for k in range(10)], "title": "Ten", "xlabel": "Step", "ylabel": "Mean"},
        "survival": {"type": "lines", "series": [{"name": n, "x": x, "y": np.linspace(1, e, 24).tolist(), "step": True} for n, e in (("Case", .3), ("Control", .6))], "title": "Survival", "xlabel": "Months", "ylabel": "Cumulative survival"},
        "forest": {"type": "forest", "labels": [f"Study {t}" for t in TOWNS] + ["Overall"], "est": R.normal(-.3, .3, 15).tolist(), "lo": [-1.0] * 15, "hi": [.6] * 15, "weights": some(14) + [None], "ref": 0.0, "exp": True, "title": "Forest", "xlabel": "Odds ratio"},
        "biplot": {"type": "biplot", "rows": [["Never", "Sometimes", "Often"], [-.8, -.2, .3], [.2, -.3, -.1]], "cols": [["Tea", "Coffee"], [-.79, .25], [.2, -.12]], "names": ["Frequency", "Drink"], "title": "Points", "xlabel": "Dimension 1", "ylabel": "Dimension 2"},
    }


CHOICES = {
    "orientation": [None, "h"], "stacked": [None, "stack", "percent"], "order": [None, "name", "largest", "smallest"], "palette": list(charts.PALETTES),
    "color": ["#884422", None], "legend": ["Automatic", "Right", "Bottom", "Top", "Inside", "None"], "grid": [True, False, "both"],
    "data_labels": [True, False], "label_decimals": [None, 0, 3], "label_angle": [None, 0, 45, 90], "font_size": [7, 9, 13, 16],
    "size": list(charts.SIZES), "summary": [True, False], "subtitle": ["", "A longer line under the title that has to fit in the chart " * 3],
    "ymin": [None, 0, 10], "ymax": [None, 60], "ylog": [False, True], "xlog": [False, True], "xmin": [None, 2], "xmax": [None, 40], "bar_width": [None, .1, 1.0],
    "line_width": [None, 5], "marker_size": [None, 100], "alpha": [None, .3], "donut": [True, False], "bins": [None, 3, 60], "normal": [True, False],
    "mean_line": [True, False], "points": [True, False], "means": [True, False], "fit": [False, True, "linear", "quadratic", "smooth"],
    "fit_groups": [True, False], "band": [True, False], "case_labels": [True, False], "ref": [None, 20], "ref_label": ["", "Target"],
    "title": ["", "Short", "A very long chart title that certainly needs more than one line at this size " * 2], "xlabel": ["", "A long axis title " * 12],
}
DATA_KEYS = {"errorbar": {"means"}, "lines": {"points"}, "forest": {"ref"}}


def draw(spec, **more):
    before = len(charts.failures)
    given = copy.deepcopy(spec)
    fig = charts.render(spec, **more)
    fig.canvas.draw()
    if len(charts.failures) > before:
        raise charts.failures[-1]
    assert repr(spec) == repr(given), "drawing changed the chart's settings"
    return fig


def boxes(fig, texts):
    r = fig.canvas.get_renderer()
    return [(t.get_text(), t.get_window_extent(r)) for t in texts if t.get_visible() and t.get_text().strip()]


def mine(items):
    return [x for i, x in enumerate(items) if i % PARTS == PART]


problems = []


def check_layout(fig, name):
    try:
        _check_layout(fig, name)
    except AssertionError as e:
        problems.append(e.args[0])


def report():
    found = problems[:]
    del problems[:]
    assert not found, f"{len(found)} layout problems\n" + "\n".join(map(str, found[:25]))


def _check_layout(fig, name):
    """Text stays inside the picture; axis labels, value labels, title and legend do not cover each other."""
    ax, r = fig.axes[0], fig.canvas.get_renderer()
    W, H = fig.bbox.size
    for axis, side in ((ax.xaxis, 0), (ax.yaxis, 1)):
        lo, hi = sorted(axis.get_view_interval())
        lab = [t for at, t in zip(axis.get_majorticklocs(), axis.get_majorticklabels()) if lo <= at <= hi and t.get_text().strip()]
        got = boxes(fig, lab)
        for text, b in got:
            assert b.x0 > -3 and b.y0 > -3 and b.x1 < W + 3 and b.y1 < H + 3, (name, "outside the picture", text, b)
        slanted = side == 0 and lab and lab[0].get_rotation() % 90 != 0
        # slanted labels run side by side, so the space between their starting points counts
        got.sort(key=lambda q: q[1].y0 if side else q[1].x1 if slanted else q[1].x0)
        for (ta, a), (tb, b) in zip(got, got[1:]):
            if slanted:
                gap = (b.x1 - a.x1) * np.sin(np.pi / 4) - lab[0].get_fontsize() * fig.dpi / 72 * 0.95
            else:
                gap = b.x0 - a.x1 if side == 0 else b.y0 - a.y1
            assert gap > -1, (name, "axis labels overlap", ta, tb, round(gap, 1))
    vals = boxes(fig, fig.value_labels)
    for i, (ta, a) in enumerate(vals):
        for tb, b in vals[i + 1:]:
            assert min(a.x1, b.x1) - max(a.x0, b.x0) < 1 or min(a.y1, b.y1) - max(a.y0, b.y0) < 1, (name, "values overlap", ta, tb)
    for leg in fig.legends:
        b, plot = leg.get_window_extent(r), ax.get_tightbbox(r)
        assert min(b.x1, plot.x1) - max(b.x0, plot.x0) < 6 or min(b.y1, plot.y1) - max(b.y0, plot.y0) < 6, (name, "legend covers the plot", b, plot)
    if "title" in fig.parts:
        t = fig.parts["title"].get_window_extent(r)
        assert t.x1 <= W + 2 and t.y0 >= ax.bbox.y1 - 4, (name, "title", t, ax.bbox)
    assert ax.bbox.width > W * .15 and ax.bbox.height > H * .12, (name, "too little room for the plot", ax.bbox, W, H)


def test_layout():
    """Automatic settings at several sizes, also as on a screen with large text."""
    for name, s in mine(specs().items()):
        for size, dpi in ((None, 100), ((12, 7), 100), ((4.2, 3.2), 100), (None, 200)):
            check_layout(draw(s, size=size, dpi=dpi), f"{name} {size} {dpi}")
    report()


def test_shortened_labels_differ():
    for size in (None, (4.2, 3.2)):
        fig = draw(specs()["bar long"], size=size)
        got = [t.get_text() for t in fig.axes[0].get_xticklabels() if t.get_text()]
        assert len(got) == len(set(got)) and len(got) > 5, got


def test_options():
    """One option at a time on every chart."""
    base = {k: v for k, v in specs().items() if k in ("bar grouped", "line", "pie", "hist", "scatter", "box", "errorbar", "lines", "forest", "qq", "biplot")}
    n = 0
    for name, s in base.items():
        for key, values in mine(CHOICES.items()):
            if key in DATA_KEYS.get(s["type"], ()):
                continue
            for v in values:
                fig = draw(dict(s, **{key: v}))
                n += 1
                if key in ("orientation", "stacked", "order", "legend", "label_decimals", "data_labels", "subtitle", "title", "bins"):
                    check_layout(fig, f"{name} {key}={v}")
    print(f"      {n} charts")
    report()


def test_random(n=160):
    """Many options at once must never fail."""
    every = list(specs().items())
    for _ in range(n):
        name, s = every[R.integers(len(every))]
        if name in ("scatter big", "bar very many"):
            continue
        s = dict(s)
        for key in R.choice(list(CHOICES), 9, replace=False):
            if key not in DATA_KEYS.get(s["type"], ()):
                s[str(key)] = CHOICES[key][R.integers(len(CHOICES[key]))]
        names = charts.series_names(s)
        if len(names) > 1:
            s["hidden"] = [names[0]]
            s["series_colors"] = {names[-1]: "#123456"}
        try:
            draw(s)
        except Exception as e:
            raise AssertionError((name, {k: v for k, v in s.items() if k in CHOICES})) from e


def test_pointer():
    """The pointer finds what is under it, with the right numbers and case."""
    s = specs()
    fig = draw(s["bar grouped"])
    bar = fig.axes[0].patches[6].get_window_extent()
    f = [h.find((bar.x0 + bar.x1) / 2, bar.y0 + 3) for h in fig.hits]
    f = [x for x in f if x][0]
    assert f.head == "Disagree" and f.rows[0][1:] == (str(s["bar grouped"]["series"][1][1][1]), "Treatment B"), f
    fig = draw(s["scatter"])
    p = fig.axes[0].transData.transform((s["scatter"]["groups"][2][1][7], s["scatter"]["groups"][2][2][7]))
    best = min((h for h in (h.find(*p) for h in fig.hits) if h), key=lambda h: h.distance)
    assert best.case == 88 and best.distance < 1e-6 and "Clinic C" in best.head, best
    fig = draw(s["survival"])
    ax = fig.axes[0]
    f = fig.hits[0].find(*ax.transData.transform((12, .5)))
    assert [r[2] for r in f.rows] == ["Case", "Control"], f
    for name, spec in s.items():
        fig = draw(spec)
        for px, py in R.uniform(0, 1, (40, 2)) * fig.bbox.size:
            for h in fig.hits:
                h.find(px, py)
        heads, rows = charts.table(spec)
        assert rows and all(len(r) == len(heads) for r in rows), name


def test_colours_and_hiding():
    """A series keeps its colour when others are hidden; the legend still lists all of them."""
    s = specs()["bar grouped"]
    colour = lambda fig, name: [h.get_facecolor() for (h, _), n in fig.legend_keys if n == name][0][:3]  # noqa: E731
    a, b = draw(s), draw(dict(s, hidden=["Treatment A", "Treatment C"]))
    assert len(b.legend_keys) == 4 and len(b.axes[0].patches) == 10
    assert colour(a, "Treatment D") == colour(b, "Treatment D")


def test_fit_line_text():
    x = np.arange(30.0)
    s = {"type": "scatter", "groups": [("", x.tolist(), (12345.6 - .0789 * x).tolist())], "fit": "linear", "title": "Line", "xlabel": "x", "ylabel": "y"}
    text = " ".join(t.get_text() for t in draw(s).texts)
    assert "y = 12,346 \N{MINUS SIGN} 0.0789x" in text and "e+" not in text, text


def test_no_data():
    for s in ({"type": "bar", "cats": [], "series": []}, {"type": "hist", "values": [None, float("nan")]}, {"type": "scatter", "groups": []},
              {"type": "pie", "cats": ["a"], "series": [("n", [0])]}, {"type": "box", "groups": [("a", [])]}):
        assert "no valid data" in draw(s).texts[0].get_text(), s


def test_commands():
    """Charts from commands: stacked bars and case numbers, also with weights and a filter."""
    import tempfile
    from savviewer.data import Dataset
    p = Path(tempfile.mkdtemp()) / "s.sav"
    write_sample(p)
    ds, doc = Dataset.open(p), OutputDoc()
    Engine(lambda: ds, doc).run("GRAPH /BAR(STACK)=COUNT BY stage BY sex.\nCOMPUTE f = age > 50.\nFILTER BY f.\n"
                                "GRAPH /SCATTERPLOT(BIVAR)=marker1 WITH marker3 BY group.\nGRAPH /BOXPLOT=marker1 BY stage.\n"
                                "EXAMINE VARIABLES=marker1 BY group /PLOT BOXPLOT.")
    got = [it.spec for b in doc.blocks for it in b.items if it.kind == "chart"]
    assert [s["type"] for s in got] == ["bar", "scatter", "box", "box"], [s["type"] for s in got]
    assert got[0]["stacked"] == "stack"
    for (_, x, _y), cases in zip(got[1]["groups"], got[1]["cases"]):
        assert len(x) == len(cases) and all(ds.df["marker1"].iloc[c - 1] == v and ds.df["age"].iloc[c - 1] > 50 for c, v in zip(cases, x))
    for s in got[2:]:
        for (_, v), cases in zip(s["groups"], s["cases"]):
            assert len(v) == len(cases) and all(ds.df["marker1"].iloc[c - 1] == a for c, a in zip(cases, v))


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    part = [a for a in sys.argv[1:] if "/" in a]
    if part:
        PART, PARTS = int(part[0].split("/")[0]) - 1, int(part[0].split("/")[1])
        R = np.random.default_rng(PART)
    bad, chosen = 0, [a for a in sys.argv[1:] if "/" not in a]
    for name, fn in [(k, f) for k, f in list(globals().items()) if k.startswith("test_") and (not chosen or k[5:] in chosen)]:
        try:
            fn()
            print("ok  ", name, flush=True)
        except Exception:  # noqa: BLE001 - report every failure
            bad += 1
            print("FAIL", name, flush=True)
            traceback.print_exc(file=sys.stdout)
    print(f"{bad} failed" if bad else "all passed")
    sys.exit(bool(bad))
