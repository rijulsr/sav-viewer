"""Data entry, pasting, date/number reading, type changes and file round trips.
Run with:  python tests/test_data_entry.py"""

import datetime as dt
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import pandas as pd
import pyreadstat

from savviewer.data import Dataset, NeedsText, Var, parse_date, parse_number

TMP = Path(tempfile.mkdtemp())
ts = pd.Timestamp


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    return False


def test_numbers():
    for t, v in {"5": 5, "1,5": 1.5, "0,234": .234, "1,234": 1234, "1,234,567.5": 1234567.5, "1.234,5": 1234.5,
                 "1 234,5": 1234.5, "-3.2": -3.2, "\u22123": -3, "1e3": 1000, ".5": .5, " 7 ": 7}.items():
        assert parse_number(t) == v, (t, parse_number(t))
    assert np.isnan(parse_number(".")) and np.isnan(parse_number(""))
    for t in ("abc", "inf", "nan", "1_000", "1 2", "12a", "1,2,3", "--1"):
        assert raises(ValueError, parse_number, t), t


def test_dates():
    d = ts("2024-03-04")
    for t in ("2024-03-04", "2024/3/4", "04/03/2024", "4 Mar 2024", "04-Mar-2024", "4.3.2024"):
        assert parse_date(t) == d, (t, parse_date(t))
    assert parse_date("03/04/2024", monthfirst=True) == d
    assert parse_date("2024-03-04 10:30") == ts("2024-03-04 10:30")
    for t in ("5", "march", "2024", "03/2024", "99/99/2024"):
        assert raises(ValueError, parse_date, t), t
    ds = Dataset(pd.DataFrame({"d": [d]}))
    for f in ("DATE11", "ADATE10", "DATETIME20", "SDATE10", "EDATE10"):
        ds.vars["d"].format = f
        shown = ds.format_value("d", d)
        assert ds.parse_value("d", shown) == d, (f, shown, ds.parse_value("d", shown))


def test_type_into_empty_sheet():
    ds = Dataset()
    ds.enter(0, 0, "5")
    assert ds.names == ["VAR00001"] and ds.df.iloc[0, 0] == 5 and ds.format_value("VAR00001", 5.0) == "5"
    ds.enter(1, 0, "5.25")
    assert ds.format_value("VAR00001", 5.25) == "5.25", "decimals follow what is typed"
    ds.enter(3, 2, "Anna")
    assert ds.df.shape == (4, 3) and ds.vars["VAR00003"].type == "string"
    assert ds.df["VAR00003"].tolist() == ["", "", "", "Anna"]
    ds.enter(0, 1, "2024-03-04")
    assert ds.vars["VAR00002"].type == "date" and ds.df["VAR00002"][0] == ts("2024-03-04")
    ds.enter(0, 2, "A much longer name than eight letters")
    assert ds.vars["VAR00003"].width == 37
    assert raises(NeedsText, ds.enter, 2, 0, "abc") and ds.vars["VAR00001"].type == "numeric"
    ds.enter(2, 0, "abc", to_text=True)
    assert ds.df["VAR00001"].tolist() == ["5", "5.25", "abc", ""], ds.df["VAR00001"].tolist()
    p = TMP / "typed.sav"
    ds.save(p)
    b = Dataset.open(p)
    assert b.df["VAR00003"][0] == "A much longer name than eight letters" and b.vars["VAR00002"].type == "date"


def test_enter_existing():
    ds = Dataset(pd.DataFrame({"i": [1, 2], "s": ["a", "b"]}),
                 {"i": Var("i", "numeric", "F8.0", values={1.0: "Yes", 2.0: "No"}), "s": Var("s", "string", "A8")})
    ds.enter(0, 0, "no", use_labels=True)
    assert ds.df["i"][0] == 2
    ds.enter(0, 0, "7.5")
    assert ds.df["i"][0] == 7.5 and ds.vars["i"].format == "F8.0", "format of a file variable is not touched"
    assert raises(ValueError, ds.enter, 9, 0, "x") and len(ds.df) == 2, "invalid entry adds no cases"
    ds.enter(3, 1, "z")
    assert ds.df["s"].tolist() == ["a", "b", "", "z"] and np.isnan(ds.df["i"][3])
    ds.clear_cells(0, 99, 0, 1)
    assert ds.df["i"].isna().all() and (ds.df["s"] == "").all()


def test_paste():
    ds = Dataset()
    bad = ds.paste(0, 0, [["id", "Blood pressure (mmHg)", "visit", "name"], ["1", "120,5", "2024-03-04", "Al"],
                          ["2", "80", "", "Bo"]], header=True)
    assert bad == 0 and ds.names == ["id", "Blood_pressure__mmHg_", "visit", "name"], ds.names
    assert [v.type for v in ds.vars.values()] == ["numeric", "numeric", "date", "string"]
    assert ds.vars["Blood_pressure__mmHg_"].label == "Blood pressure (mmHg)"
    assert ds.df["Blood_pressure__mmHg_"].tolist() == [120.5, 80] and pd.isna(ds.df["visit"][1])
    assert ds.paste(1, 0, [["9", "x"], ["10"]]) == 1
    assert ds.df["id"].tolist() == [1, 9, 10] and np.isnan(ds.df["Blood_pressure__mmHg_"][1])
    assert len(ds.df) == 3 and ds.df["name"].tolist() == ["Al", "Bo", ""]


def test_rows_columns_undo():
    ds = Dataset(pd.DataFrame({"a": [1, 2], "s": ["x", "y"]}))
    snap = ds.snapshot()
    ds.insert_rows(1)
    assert ds.df["s"].tolist() == ["x", "", "y"] and np.isnan(ds.df["a"][1])
    ds.new_var(at=1)
    assert ds.names == ["a", "VAR00001", "s"] and list(ds.vars) == ds.names
    ds.enter(0, 0, "99")
    ds.restore(snap)
    assert ds.names == ["a", "s"] and ds.df["a"].tolist() == [1, 2], "undo gives the old values back"
    ds.enter(0, 0, "50")
    assert snap[0]["a"].tolist() == [1, 2], "the undo copy is not changed by later edits"


def test_change_type():
    ds = Dataset(pd.DataFrame({"x": [5.5, 6.25, np.nan]}), {"x": Var("x", "numeric", "F8.0")})
    ds.set_type("x", "string")
    assert ds.df["x"].tolist() == ["5.5", "6.25", ""], ds.df["x"].tolist()
    ds.set_type("x", "numeric")
    assert ds.df["x"][:2].tolist() == [5.5, 6.25]
    ds = Dataset(pd.DataFrame({"x": ["04/03/2024", "2024-03-04", "5 Mar 2024", "?"]}))
    ds.set_type("x", "date")
    assert ds.df["x"][:3].tolist() == [ts("2024-03-04")] * 2 + [ts("2024-03-05")] and pd.isna(ds.df["x"][3])
    ds.set_type("x", "numeric")
    ds.set_type("x", "date")
    assert ds.df["x"][0] == ts("2024-03-04"), "date -> numeric -> date"
    ds = Dataset(pd.DataFrame({"x": [20240304.0, np.nan]}))
    ds.set_type("x", "date")
    assert ds.df["x"][0] == ts("2024-03-04")


def test_formats_survive_saving():
    df = pd.DataFrame({"d": [ts("2024-03-04"), pd.NaT], "a": [ts("2024-03-04"), pd.NaT],
                       "t": [ts("2024-03-04 10:30"), pd.NaT], "clock": [dt.time(8, 15), None],
                       "n": [1.5, np.nan], "s": ["x", ""]})
    p, p2 = TMP / "f.sav", TMP / "f2.sav"
    fm = {"d": "DATE11", "a": "ADATE10", "t": "DATETIME20", "clock": "TIME8", "n": "F8.1"}
    pyreadstat.write_sav(df, str(p), variable_format=fm)
    ds = Dataset.open(p)
    assert ds.df["clock"][0] == 8 * 3600 + 15 * 60, "times are seconds"
    ds.enter(1, 3, "09:45")
    ds.save(p2)
    b = Dataset.open(p2)
    assert {c: b.vars[c].format for c in fm} == fm, {c: b.vars[c].format for c in fm}
    assert b.format_value("clock", b.df["clock"][0]).startswith("08:15"), b.df["clock"].tolist()
    assert b.format_value("clock", b.df["clock"][1]).startswith("09:45"), b.df["clock"].tolist()


def test_rare_time_formats():
    sec = 13928889600.0  # 4 March 2024
    p = TMP / "r.sav"
    for fmt, x, shown in [("DTIME10", 93909.0, "1 02:05:09"), ("TIME8", 93909.0, "26:05:09"), ("QYR6", sec, "1 Q 2024"),
                          ("MOYR8", sec, "Mar 2024"), ("WKYR10", sec, "10 WK 2024"), ("EDATE10", sec, "04.03.2024"),
                          ("SDATE10", sec, "2024/03/04"), ("WKDAY3", 2.0, "2")]:
        pyreadstat.write_sav(pd.DataFrame({"x": [x, np.nan]}), str(p), variable_format={"x": fmt})
        ds = Dataset.open(p)
        assert ds.format_value("x", ds.df["x"][0]) == shown, (fmt, ds.format_value("x", ds.df["x"][0]))
        ds.save(p)
        raw, meta = pyreadstat.read_sav(str(p), disable_datetime_conversion=True)
        assert raw["x"][0] == x and meta.original_variable_types["x"] == fmt, (fmt, raw["x"][0], meta.original_variable_types)
    ds.vars["x"].format = "TIME8"
    assert ds.parse_value("x", "26:05:09") == 93909 and raises(ValueError, ds.parse_value, "x", "5:99")


def test_rename():
    ds = Dataset(pd.DataFrame({"a": [1.0], "b": [2.0], "c": [3.0]}))
    ds.filter_var, ds.weight_var, ds.split = "b", "b", ["b"]
    ds.rename_var("b", "age")
    assert ds.names == ["a", "age", "c"] == list(ds.vars) and ds.vars["age"].name == "age"
    assert (ds.filter_var, ds.weight_var, ds.split) == ("age", "age", ["age"])
    ds.rename_var("age", "AGE")
    assert ds.names == ["a", "AGE", "c"], "changing only upper/lower case is allowed"
    assert raises(ValueError, ds.rename_var, "AGE", "c") and raises(ValueError, ds.rename_var, "AGE", "my age")


def test_text_files():
    p = TMP / "a.csv"
    p.write_text("id,flag,Blood pressure\n1,True,120\n2,False,\n", encoding="utf-8")
    ds = Dataset.open(p)
    assert ds.df["flag"].tolist() == ["True", "False"] and ds.vars["Blood_pressure"].label == "Blood pressure"
    assert ds.format_value("flag", next(ds.df.itertuples(index=False))[1]) == "True"
    p.write_text("score;Größe;town\n1,5;1.234,5;Köln\n2;7;\n", encoding="utf-8")
    ds = Dataset.open(p)
    assert ds.df.iloc[:, 0].tolist() == [1.5, 2] and ds.df.iloc[:, 1].tolist() == [1234.5, 7], ds.df
    x = TMP / "a.xlsx"
    pd.DataFrame({"mix": [1234567, "unknown", 2.5], "when": pd.to_datetime(["2024-03-04 10:30"] * 3)}).to_excel(x, index=False)
    ds = Dataset.open(x)
    assert ds.df["mix"].tolist() == ["1234567", "unknown", "2.5"] and ds.vars["when"].format == "DATETIME20"


def test_separators():
    n = float("nan")
    for text, names, rows, *ext in [
        ("age\n5\n6\n", ["age"], [[5], [6]]), ("y\n50.1\n51.25\n", ["y"], [[50.1], [51.25]]),
        ("name\nanna\nbob\n", ["name"], [["anna"], ["bob"]]), ("full name\nAnna Bell\nBob Dean\n", ["full_name"], [["Anna Bell"], ["Bob Dean"]]),
        ("y\n1,5\n2,5\n", ["y"], [[1.5], [2.5]]), ("y\n1\n\n3\n", ["y"], [[1], [n], [3]]),
        ("a;b\n1,5;2\n3,25;4\n", ["a", "b"], [[1.5, 2], [3.25, 4]]), ("a\tb\n1\t2\n", ["a", "b"], [[1, 2]]),
        ("a|b\n1|2\n", ["a", "b"], [[1, 2]]), ("id,note\n1,a;b;c\n2,d;e;f\n", ["id", "note"], [[1, "a;b;c"], [2, "d;e;f"]]),
        ('a,b\n"x, y",2\n"z\nw",4\n', ["a", "b"], [["x, y", 2], ["z\nw", 4]]), ("\ufeffa,b\n1,2\n", ["a", "b"], [[1, 2]]),
        ("a,b\n1,2,\n3,4,\n", ["a", "b"], [[1, 2], [3, 4]]), ("a,b\n1,2\n3,4,5\n", ["a", "b", "Unnamed__2"], [[1, 2, n], [3, 4, 5]]),
        ("a,b,c\n1,,\n,,3\n", ["a", "b", "c"], [[1, n, n], [n, n, 3]]), ("sep=;\na;b\n1;2\n", ["a", "b"], [[1, 2]]),
        ("a b\n1 2\n3 4\n", ["a", "b"], [[1, 2], [3, 4]], ".txt"), ("a,b\r\n1,2\r\n", ["a", "b"], [[1, 2]]),
    ]:
        p = TMP / f"s{(ext or ['.csv'])[0]}"
        p.write_bytes(text.encode("utf-8"))
        ds = Dataset.open(p)
        got = ds.df.values.tolist()
        same = len(got) == len(rows) and all(x == y or (x != x and y != y) for g, r in zip(got, rows) for x, y in zip(g, r))
        assert ds.names == names and same, (text, ds.names, got)
    p.write_text("a,b\n" + "1,2\n" * 5000 + "1,2,3,4\n", encoding="utf-8")
    ds = Dataset.open(p)
    assert ds.df.shape == (5001, 4) and ds.df.iloc[-1].tolist() == [1, 2, 3, 4], ds.df.tail(2)
    p.write_text("first name,first name\na,b\n", encoding="utf-8")
    assert len(set(Dataset.open(p).names)) == 2
    for enc in ("cp1252", "utf-16", "utf-8"):
        p.write_bytes("name;v\nJosé;1\nMüller;2\n".encode(enc))
        assert Dataset.open(p).df["name"].tolist() == ["José", "Müller"], enc


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    bad = 0
    for name, fn in [(k, f) for k, f in list(globals().items()) if k.startswith("test_")]:
        try:
            fn()
            print("ok  ", name)
        except Exception:  # noqa: BLE001 - report every failure
            bad += 1
            print("FAIL", name)
            traceback.print_exc()
    print(f"{bad} failed" if bad else "all passed")
    sys.exit(bool(bad))
