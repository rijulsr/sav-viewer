"""Uses the Data View and Variable View with real key presses and clicks.  python tests/test_grid.py
The window is invisible, but it needs the keyboard focus for about 15 seconds."""

import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import ui
from ui import answers, asked, click, clip, keys, make, pump

from savviewer import dialogs as D
from savviewer.data import Dataset, Var

TMP = Path(tempfile.mkdtemp())
a = make()
g, vg = a.data_grid, a.var_grid


def fresh(df=None, **labels):
    ds = Dataset(df)
    for n, v in labels.items():
        ds.vars[n].values = v
    a._set_dataset(ds)
    a.hide_welcome()
    a.focus_force()
    g.cv.focus_force()
    a.update()


def test_empty_sheet_shows_cells():
    assert a._welcome_fr is not None, "welcome card at the start"
    lines = [i for i in g.cv.find_all() if g.cv.type(i) == "line"]
    texts = [g.cv.itemcget(i, "text") for i in g.cv.find_all() if g.cv.type(i) == "text"]
    assert len(lines) > 50 and texts.count("var") > 10 and "1" in texts and "20" in texts
    click(a, g, 4, 2)
    assert a._welcome_fr is None and g.cur == (4, 2), "clicking a cell closes the card and selects the cell"
    assert len([i for i in vg.cv.find_all()]) >= 0
    a.nb.select(1)
    a.update()
    texts = [vg.cv.itemcget(i, "text") for i in vg.cv.find_all() if vg.cv.type(i) == "text"]
    assert "Name" in texts and "Measure" in texts and "15" in texts, "empty rows in the Variable View"


def test_type_numbers_down():
    fresh()
    keys(a, "5", "<Return>", "6.5", "<Return>", "7", "<Return>")
    assert a.ds.df.iloc[:, 0].tolist() == [5, 6.5, 7] and g.cur == (3, 0), (a.ds.df, g.cur)
    assert a.title().endswith("*")


def test_type_rows_with_tab():
    fresh()
    keys(a, "1", "<Tab>", "34", "<Tab>", "Anna", "<Return>", "2", "<Tab>", "41", "<Tab>", "Ben", "<Return>")
    assert a.ds.df.values.tolist() == [[1, 34, "Anna"], [2, 41, "Ben"]], a.ds.df
    assert g.cur == (2, 0)


def test_arrows_leave_a_cell_being_typed():
    fresh()
    keys(a, "1", "<Right>", "2", "<Down>", "3", "<Left>", "4", "<Up>")
    assert a.ds.df.values.tolist() == [[1, 2], [4, 3]] and g.cur == (0, 0), (a.ds.df, g.cur)


def test_save_while_typing():
    fresh(pd.DataFrame({"x": [1.0, 2.0]}))
    a.ds.path = TMP / "s.sav"
    keys(a, "9")
    keys(a, "<Control-s>")
    assert Dataset.open(a.ds.path).df["x"].tolist() == [9, 2]


def test_undo():
    fresh(pd.DataFrame({"x": [1.0, 2.0]}))
    keys(a, "9", "<Return>")
    keys(a, "8", "<Control-z>")
    assert g._ed is None and a.ds.df["x"].tolist() == [9, 2], "Ctrl+Z while typing only drops the typing"
    keys(a, "<Control-z>")
    assert a.ds.df["x"].tolist() == [1, 2]
    keys(a, "7", "<Escape>")
    assert a.ds.df["x"].tolist() == [1, 2]


def test_edit_keeps_digits():
    fresh(pd.DataFrame({"x": [1.23456, 2.0]}))
    assert a.ds.vars["x"].format == "F8.2"
    keys(a, "<F2>")
    assert g._ed.get() == "1.23456"
    keys(a, "<Return>")
    assert a.ds.df["x"][0] == 1.23456 and not a.undo_stack


def test_text_in_number_column():
    fresh()
    keys(a, "5", "<Return>")
    answers.append(False)
    keys(a, "abc", "<Return>")
    assert g._ed is not None and a.ds.df.iloc[:, 0].tolist() == [5], "No keeps the entry open"
    keys(a, "<Return>")
    assert a.ds.df.iloc[:, 0].tolist() == ["5", "abc"]
    fresh(pd.DataFrame({"x": [1.0]}))
    keys(a, "abc", "<Return>")
    assert "Entry not accepted" in asked[-1][0] and a.ds.df["x"][0] == 1 and not a.undo_stack
    keys(a, "<Escape>")


def test_select_clear_copy_paste():
    fresh(pd.DataFrame({"x": [1.0, 2.0, 3.0], "s": ["a", "b", "c"]}))
    keys(a, "<Shift-Down>", "<Shift-Right>")
    assert g.selection() == (0, 1, 0, 1) and "2 × 2" in a.cell_name.cget("text")
    keys(a, "<Control-c>")
    assert clip["text"] == "1\ta\n2\tb", clip
    keys(a, "<Delete>")
    assert a.ds.df["s"].tolist() == ["", "", "c"] and np.isnan(a.ds.df["x"][0]) and a.ds.df["x"][2] == 3
    g.select(2, 0)
    keys(a, "<Control-v>")
    assert a.ds.df["x"][2:].tolist() == [1, 2] and a.ds.df["s"][2:].tolist() == ["a", "b"], a.ds.df
    clip["text"] = "7"
    g.select(0, 0)
    g.select(3, 0, extend=True)
    keys(a, "<Control-v>")
    assert a.ds.df["x"].tolist() == [7] * 4
    keys(a, "<Control-x>")
    assert a.ds.df["x"].isna().all() and clip["text"] == "7\n7\n7\n7"


def test_paste_from_spreadsheet():
    fresh()
    clip["text"] = 'id\tage\tCity name\r\n1\t34\t"New\r\nYork"\r\n2\t41,5\tRome\r\n'
    answers.append(True)
    keys(a, "<Control-v>")
    assert "heading" in asked[-1][1]
    assert a.ds.names == ["id", "age", "City_name"] and a.ds.df["age"].tolist() == [34, 41.5], a.ds.df
    assert a.ds.df["City_name"][0] == "New\nYork" and a.ds.vars["City_name"].label == "City name"
    keys(a, "<Control-z>")
    assert not a.ds.names


def test_headings():
    fresh(pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0], "z": [5.0, 6.0]}))
    c, x, w = g._cols[1]
    g.cv.event_generate("<Button-1>", x=x + w // 2, y=5)
    g.cv.event_generate("<ButtonRelease-1>", x=x + w // 2, y=5)
    a.update()
    assert g.mode == "cols" and g.cols_selected() == [1]
    keys(a, "<Delete>")
    assert a.ds.names == ["x", "z"] and "Delete y?" in asked[-1][1]
    keys(a, "<Control-z>")
    assert a.ds.names == ["x", "y", "z"]
    g.cv.event_generate("<Button-1>", x=x + w, y=5)
    g.cv.event_generate("<B1-Motion>", x=x + w + 50, y=5)
    g.cv.event_generate("<ButtonRelease-1>", x=x + w + 50, y=5)
    a.update()
    assert g._cols[1][2] == w + 50, "dragging a heading border changes the width"
    g.cv.event_generate("<Button-1>", x=5, y=g.hh + 5)
    a.update()
    assert g.mode == "rows" and g.rows_selected() == [0]
    keys(a, "<Delete>")
    assert len(a.ds.df) == 1 and a.ds.df["x"][0] == 2


def test_insert():
    fresh(pd.DataFrame({"x": [1.0, 2.0], "s": ["a", "b"]}))
    g.select(1, 1)
    a.insert_case()
    assert a.ds.df["s"].tolist() == ["a", "", "b"] and g.cur == (1, 1)
    a.insert_variable()
    assert a.ds.names == ["x", "VAR00001", "s"] and g.cur == (1, 1)
    fresh()
    a.insert_case()
    assert a.ds.df.shape == (1, 1)


def test_value_label_list():
    fresh(pd.DataFrame({"sex": [1.0, 2.0]}), sex={1.0: "Male", 2.0: "Female"})
    a.show_labels.set(True)
    a.render_page()
    g.select(0, 0)
    click(a, g, 0, 0)
    click(a, g, 0, 0)  # twice at once is a double click
    pump(a, 400)
    assert g._ed is not None, "the list of labels stays open"
    g._ed.set("Female")
    g._ed.event_generate("<<ComboboxSelected>>")
    a.update()
    assert a.ds.df["sex"][0] == 2 and g._ed is None
    a.show_labels.set(False)
    a.render_page()


def test_click_elsewhere_stores():
    fresh(pd.DataFrame({"x": [1.0, 2.0]}))
    keys(a, "9")
    click(a, g, 1, 0)
    assert a.ds.df["x"][0] == 9 and g.cur == (1, 0)
    keys(a, "8")
    a.nb.select(1)
    pump(a)
    assert a.ds.df["x"][1] == 8, "switching tabs stores the entry"
    a.nb.select(0)
    pump(a)
    keys(a, "abc")
    a.nb.select(1)
    pump(a)
    assert a.nb.index("current") == 0 and g._ed is not None, "an entry that does not fit brings you back"
    keys(a, "<Escape>")


def test_variable_view():
    fresh()
    a.nb.select(1)
    vg.cv.focus_force()
    a.update()
    keys(a, "age", "<Return>", "sex", "<Return>")
    assert a.ds.names == ["age", "sex"] and vg.cur == (2, 0), (a.ds.names, vg.cur)
    vg.select(6, 0)
    keys(a, "my income", "<Return>")
    assert a.ds.names[2] == "my_income" and a.ds.vars["my_income"].label == "my income" and vg.cur == (3, 0)
    vg.select(0, 0)
    keys(a, "years", "<Return>")
    assert a.ds.names == ["years", "sex", "my_income"], "rename"
    vg.select(1, 0)
    keys(a, "years", "<Return>")
    assert "already exists" in asked[-1][1] and a.ds.names[1] == "sex"
    keys(a, "<Escape>")
    vg.select(0, 4)
    keys(a, "Age in years", "<Return>")
    assert a.ds.vars["years"].label == "Age in years"
    vg.select(0, 3)
    keys(a, "0", "<Return>")
    assert a.ds.vars["years"].format == "F8.0"
    vg.select(0, 3)
    keys(a, "x", "<Return>")
    assert "whole number" in asked[-1][1]
    keys(a, "<Escape>")
    vg.select(0, 7)
    keys(a, "<F2>")
    pump(a, 300)
    vg._ed.set("Ordinal")
    vg._ed.event_generate("<<ComboboxSelected>>")
    a.update()
    assert a.ds.vars["years"].measure == "ordinal"


def test_variable_dialogs():
    fresh(pd.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]}))
    a.nb.select(1)
    vg.cv.focus_force()
    for col, cls, act in [(5, D.ValueLabelsDialog, lambda w: (w.val.set("1"), w.lab.set("Yes"), w.ok())),
                          (6, D.MissingDialog, lambda w: (w.mode.set("discrete"), w.d[0].set("9"), w.ok())),
                          (1, D.TypeDialog, lambda w: (w.t.set("string"), w.on_ok("string"), w.destroy()))]:
        if col == 1:
            vg.select(0, 5)
            vg.select(0, 6, extend=True)
            vg.copy()
            vg.select(1, 5)
            vg.paste()
        vg.select(0, col)
        vg.begin_edit()
        a.update()
        w = [k for k in a.winfo_children() if isinstance(k, cls)][0]
        act(w)
        a.update()
    assert a.ds.vars["x"].type == "string" and a.ds.df["x"].tolist() == ["1", "2"], a.ds.df
    v = a.ds.vars["y"]
    assert v.values == {1.0: "Yes"} and v.missing == [{"lo": 9.0, "hi": 9.0}], "copied labels and missing values"


def test_filter_and_find():
    fresh(pd.DataFrame({"x": np.arange(300.0), "f": np.arange(300) % 2.0}))
    a.ds.filter_var = "f"
    assert g.model.dim_rows(0, 4) == {0, 2}
    g.redraw()
    a.show_case(250, 0)
    a.update()
    assert g.cur == (250, 0) and g.cell_box(250, 0) is not None, "the case is scrolled into view"


def test_large_file_is_quick():
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(200_000, 60)), columns=[f"v{i}" for i in range(60)])
    fresh(df)
    t = time.perf_counter()
    for i in range(20):
        g.scroll_to(top=i * 9000)
        g._draw()
    draw = (time.perf_counter() - t) / 20
    t = time.perf_counter()
    g.select(100_000, 5)
    keys(a, "1", "<Return>")
    edit = time.perf_counter() - t
    t = time.perf_counter()
    a.undo()
    back = time.perf_counter() - t
    print(f"      200,000 x 60: draw {draw * 1000:.0f} ms, edit {edit * 1000:.0f} ms, undo {back * 1000:.0f} ms")
    assert draw < .15 and edit < 1.5 and back < 1


def test_stop_button():
    fresh(pd.DataFrame({"x": np.random.default_rng(0).normal(size=300), "g": np.arange(300) % 3.0}))
    a._work = None
    real, state = a.engine.tick, {"clicks": 0}

    def slow():
        time.sleep(.05)
        if a._work:
            a._work["start"] -= 1       # pretend a second has passed
        real()
        if a._work and a._work["win"] is not None and not state["clicks"]:
            state["clicks"] = 1
            [b for b in a._work["win"].winfo_children()[0].winfo_children() if b.winfo_class() == "TButton"][0].invoke()
    a.engine.tick = slow
    a.run_syntax("BOOTSTRAP /SAMPLING METHOD=SIMPLE /CRITERIA CILEVEL=95 CITYPE=PERCENTILE NSAMPLES=1000.\nDESCRIPTIVES x.")
    a.engine.tick = real
    texts = [it.text for b in a.doc.blocks for it in b.items if it.kind == "error"]
    assert state["clicks"] and "stopped before" in texts[-1] and a.ds.names == ["x", "g"], (state, texts, a.ds.names)
    if a.outwin is not None:
        a.outwin.destroy()
    a.focus_force()


def test_random_use():
    rng = np.random.default_rng(7)
    fresh(pd.DataFrame({"n": np.arange(8.0), "s": list("abcdefgh"), "d": pd.date_range("2024-01-01", periods=8)}),
          n={1.0: "one"})
    a.ds.vars["n"] = Var("n", "numeric", "F8.2", values={1.0: "one", 2.0: "two"})
    pool = ["5", "abc", "1,5", "2024-03-04", " ", "<Return>", "<Tab>", "<Up>", "<Down>", "<Left>", "<Right>", "<Shift-Down>",
            "<Shift-Right>", "<Control-Right>", "<Control-Down>", "<Home>", "<End>", "<Prior>", "<Next>", "<F2>", "<Escape>",
            "<Delete>", "<Control-c>", "<Control-v>", "<Control-x>", "<Control-z>", "<Control-a>", "<Control-l>",
            "<Shift-Tab>", "<BackSpace>"]
    end = time.time() + 12
    n = 0
    trail = []
    while time.time() < end:
        n += 1
        cg = a.current_grid()
        k = rng.integers(0, 12)
        if k == 0:
            what = ("click", int(rng.integers(0, 1100)), int(rng.integers(0, 500)),
                    int(rng.integers(1, 3)))
            for _ in range(what[3]):
                cg.cv.event_generate("<Button-1>", x=what[1], y=what[2])
                cg.cv.event_generate("<ButtonRelease-1>", x=what[1], y=what[2])
        elif k == 1:
            what = ("do", ["insert_case", "insert_variable", "undo", "delete_cases", "delete_variables"][rng.integers(0, 5)])
            if a.finish_edits():
                getattr(a, what[1])()
        elif k == 2 and rng.random() < .3:
            what = ("tab", int(rng.integers(0, 2)))
            a.nb.select(what[1])
        else:
            what = ("key", pool[rng.integers(0, len(pool))])
            if a.tk.call("focus"):
                keys(a, what[1])
        trail.append(what)
        a.update()
        for w in [w for w in a.winfo_children() if w.winfo_class() == "Toplevel"]:
            w.destroy()
        ds = a.ds
        assert not ui.errors, (trail[-6:], ui.errors[0])
        assert list(ds.vars) == list(ds.df.columns), (trail[-6:], list(ds.vars), list(ds.df.columns))
        assert all(v.name == c for c, v in ds.vars.items()) and list(ds.df.index) == list(range(len(ds.df))), trail[-6:]
        for c, v in ds.vars.items():
            kind = ds.df[c].dtype.kind
            assert kind == {"numeric": "f", "date": "M", "string": "O"}[v.type] or (v.type, kind) == ("numeric", "i"), \
                (trail[-6:], c, v, ds.df[c].dtype)
    a.current_grid().close_editor()
    p = TMP / "random.sav"
    if a.ds.names:
        a.ds.save(p)
        assert Dataset.open(p).df.shape == a.ds.df.shape
    print(f"      {n} random actions")


if __name__ == "__main__":
    ui.run([(k, f) for k, f in list(globals().items()) if k.startswith("test_")])
