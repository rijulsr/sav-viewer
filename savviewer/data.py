"""Dataset model: data + variable dictionary (labels, value labels, measures), file I/O, missing values."""

import copy
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadstat

FMT_RE = re.compile(r"^([A-Z]+)(\d+)(?:\.(\d+))?$")
NUMERIC_FMTS = {"F", "COMMA", "DOT", "DOLLAR", "PCT", "N", "E"}
DATE_FMTS = {"DATE", "ADATE", "EDATE", "SDATE", "JDATE", "DATETIME", "TIME", "DTIME",
             "QYR", "MOYR", "WKYR", "WKDAY", "MONTH", "YMDHMS", "DATETIMEMS"}
MEASURES = ("nominal", "ordinal", "scale")

# Display options (Edit > Options)
OPTIONS = {"var_display": "labels",   # labels | names | both
           "val_display": "labels"}   # labels | values | both

OPEN_TYPES = [("All supported", "*.sav *.zsav *.por *.csv *.txt *.dat *.tsv *.xlsx *.xls *.dta"),
              ("Statistics data", "*.sav *.zsav *.por"), ("Excel", "*.xlsx *.xls"),
              ("Text / CSV", "*.csv *.txt *.dat *.tsv"), ("Stata", "*.dta"), ("All files", "*.*")]
SAVE_TYPES = [("Statistics data", "*.sav"), ("Compressed statistics data", "*.zsav"), ("Excel", "*.xlsx"),
              ("CSV", "*.csv")]


@dataclass
class Var:
    name: str
    type: str = "numeric"            # numeric | string | date
    format: str = "F8.2"
    label: str = ""
    values: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)   # [{'lo':..,'hi':..}]
    measure: str = "scale"

    @property
    def decimals(self):
        m = FMT_RE.match(self.format or "")
        if m and m.group(1) in NUMERIC_FMTS:
            return int(m.group(3) or 0)
        return None

    @property
    def width(self):
        m = FMT_RE.match(self.format or "")
        return int(m.group(2)) if m else 8

    def set_format(self, width=None, decimals=None):
        m = FMT_RE.match(self.format or "")
        kind = m.group(1) if m else ("A" if self.type == "string" else "F")
        w = width if width is not None else self.width
        if self.type == "string":
            self.format = f"A{w}"
        elif kind in NUMERIC_FMTS:
            d = decimals if decimals is not None else (self.decimals or 0)
            self.format = f"{kind}{w}.{d}"
        else:
            self.format = f"{kind}{w}"


def num_key(v):
    """Normalise a value-label key / data value for dict lookup."""
    if isinstance(v, (int, np.integer)):
        return float(v)
    return v


def infer_var(name, s: pd.Series) -> Var:
    if pd.api.types.is_datetime64_any_dtype(s):
        return Var(name, "date", "DATE11", measure="scale")
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        vals = s.dropna()
        ints = bool(len(vals)) and np.all(np.mod(vals, 1) == 0)
        meas = "nominal" if vals.nunique() <= 10 else "scale"
        return Var(name, "numeric", f"F8.{0 if ints else 2}", measure=meas)
    width = int(s.dropna().astype(str).str.len().max() or 8) if s.notna().any() else 8
    return Var(name, "string", f"A{max(1, width)}", measure="nominal")


def valid_name(name: str) -> bool:
    return bool(re.match(r"^[A-Za-z@#$][A-Za-z0-9_.@#$]{0,63}$", name)) and not name.endswith(".")


def clean_name(name, existing):
    base = re.sub(r"[^A-Za-z0-9_.@#$]", "_", str(name).strip()) or "V"
    if not re.match(r"[A-Za-z@#$]", base[0]):
        base = "V" + base
    base = base.rstrip(".")[:60]
    out, i = base, 1
    while out.upper() in existing:
        i += 1
        out = f"{base}_{i}"
    existing.add(out.upper())
    return out


class Dataset:
    def __init__(self, df=None, vars=None, path=None):
        self.df = df if df is not None else pd.DataFrame()
        self.vars = vars if vars is not None else {c: infer_var(c, self.df[c]) for c in self.df}
        self.path = Path(path) if path else None
        self.file_label = ""
        self.filter_var = None
        self.weight_var = None
        self.split = []
        self.split_mode = "LAYERED"
        self.dirty = False
        self.version = 0
        self.source = self.path

    # ---------------- I/O ----------------
    @classmethod
    def open(cls, path, sheet=0):
        path = Path(path)
        ext = path.suffix.lower()
        if ext in (".sav", ".zsav"):
            df, meta = pyreadstat.read_sav(str(path), user_missing=True,
                                           dates_as_pandas_datetime=True)
            return cls._from_meta(df, meta, path)
        if ext == ".por":
            df, meta = pyreadstat.read_por(str(path), dates_as_pandas_datetime=True)
            return cls._from_meta(df, meta, path)
        if ext == ".dta":
            df, meta = pyreadstat.read_dta(str(path), user_missing=True,
                                           dates_as_pandas_datetime=True)
            return cls._from_meta(df, meta, path)
        if ext in (".xlsx", ".xls", ".xlsm"):
            df = pd.read_excel(path, sheet_name=sheet)
        elif ext == ".tsv":
            df = pd.read_csv(path, sep="\t")
        else:
            df = pd.read_csv(path, sep=None, engine="python")
        existing = set()
        df.columns = [clean_name(c, existing) for c in df.columns]
        ds = cls(df, None, path)
        ds.path = path if ext in (".sav", ".zsav") else None
        ds.source = path
        return ds

    @classmethod
    def _from_meta(cls, df, meta, path):
        vars = {}
        labels = meta.column_names_to_labels or {}
        for c in df.columns:
            fmt = meta.original_variable_types.get(c, "") or ""
            rtype = meta.readstat_variable_types.get(c, "double")
            m = FMT_RE.match(fmt)
            kind = m.group(1) if m else ""
            if rtype == "string":
                vtype = "string"
                df[c] = df[c].astype(object)
            elif kind in DATE_FMTS or pd.api.types.is_datetime64_any_dtype(df[c]):
                vtype = "date"
            else:
                vtype = "numeric"
            meas = (meta.variable_measure or {}).get(c, "unknown")
            if meas not in MEASURES:
                meas = "nominal" if vtype == "string" else "scale"
            vals = {num_key(k): v for k, v in (meta.variable_value_labels or {}).get(c, {}).items()}
            miss = list((meta.missing_ranges or {}).get(c, []) or [])
            vars[c] = Var(c, vtype, fmt or ("A8" if vtype == "string" else "F8.2"),
                          labels.get(c) or "", vals, miss, meas)
        ds = cls(df, vars, path)
        ds.file_label = getattr(meta, "file_label", "") or ""
        return ds

    def save(self, path):
        path = Path(path)
        ext = path.suffix.lower()
        df = self.df.copy()
        if ext in (".sav", ".zsav"):
            for c, v in self.vars.items():
                if v.type == "string":
                    df[c] = df[c].where(df[c].notna(), "").astype(str)
            miss = {}
            for c, v in self.vars.items():
                if v.missing:
                    miss[c] = [r["lo"] if r["lo"] == r["hi"] else {"lo": r["lo"], "hi": r["hi"]}
                               for r in v.missing]
            pyreadstat.write_sav(
                df, str(path), file_label=self.file_label or None,
                compress=(ext == ".zsav"),
                column_labels=[self.vars[c].label or None for c in df.columns],
                variable_value_labels={c: v.values for c, v in self.vars.items() if v.values},
                missing_ranges=miss or None,
                variable_measure={c: v.measure for c, v in self.vars.items()
                                  if v.measure in MEASURES},
                variable_format={c: v.format for c, v in self.vars.items()
                                 if v.type == "numeric" and v.format})
            self.path = path
        elif ext in (".xlsx", ".xls"):
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False, encoding="utf-8-sig")
        self.dirty = False

    # ---------------- state / undo ----------------
    def snapshot(self):
        return (self.df.copy(), copy.deepcopy(self.vars), self.filter_var,
                list(self.split), self.split_mode, self.weight_var)

    def restore(self, snap):
        df, vars, self.filter_var, split, self.split_mode = snap[:5]
        self.weight_var = snap[5] if len(snap) > 5 else None
        self.df, self.vars, self.split = df.copy(), copy.deepcopy(vars), list(split)
        self.dirty = True

    # ---------------- variables ----------------
    @property
    def names(self):
        return list(self.df.columns)

    def find(self, name):
        """Case-insensitive variable lookup; returns the real name or None."""
        if name in self.vars:
            return name
        up = name.upper()
        for c in self.df.columns:
            if c.upper() == up:
                return c
        return None

    def add_var(self, name, series, var: Var = None, after=None):
        if self.find(name):
            raise ValueError(f"Variable {name} already exists")
        if not valid_name(name):
            raise ValueError(f"Invalid variable name: {name}")
        s = pd.Series(series, index=self.df.index) if not isinstance(series, pd.Series) else series
        if after and after in self.df.columns:
            self.df.insert(self.df.columns.get_loc(after) + 1, name, s)
        else:
            self.df[name] = s
        self.vars[name] = var or infer_var(name, self.df[name])
        self.vars[name].name = name
        self.dirty = True

    def rename_var(self, old, new):
        if old == new:
            return
        if not valid_name(new):
            raise ValueError(f"Invalid variable name: {new}")
        if self.find(new) and self.find(new) != old:
            raise ValueError(f"Variable {new} already exists")
        self.df = self.df.rename(columns={old: new})
        v = self.vars.pop(old)
        v.name = new
        self.vars = {(new if k == old else k): (v if k == old else self.vars[k])
                     for k in list(self.df.columns)}
        if self.filter_var == old:
            self.filter_var = new
        if self.weight_var == old:
            self.weight_var = new
        self.split = [new if s == old else s for s in self.split]
        self.dirty = True

    def delete_var(self, name):
        self.df = self.df.drop(columns=[name])
        self.vars.pop(name, None)
        if self.filter_var == name:
            self.filter_var = None
        if self.weight_var == name:
            self.weight_var = None
        self.split = [s for s in self.split if s != name]
        self.dirty = True

    def set_type(self, name, vtype):
        v = self.vars[name]
        s = self.df[name]
        if vtype == v.type:
            return
        if vtype == "string":
            self.df[name] = s.map(lambda x: "" if _isna(x) else self.format_value(name, x))
            v.format = f"A{max(1, int(self.df[name].str.len().max() or 8))}"
            v.values = {str(self.format_value(name, k)): l for k, l in v.values.items()}
            v.missing = []
            v.measure = "nominal"
        elif vtype == "numeric":
            self.df[name] = pd.to_numeric(s, errors="coerce") if v.type != "date" else \
                (s - pd.Timestamp("1582-10-14")).dt.total_seconds()
            v.format = "F8.2"
            v.values = {float(k): l for k, l in v.values.items() if _isnum(k)}
            v.missing = []
        elif vtype == "date":
            self.df[name] = pd.to_datetime(s, errors="coerce", dayfirst=True)
            v.format, v.values, v.missing = "DATE11", {}, []
        v.type = vtype
        self.dirty = True

    # ---------------- missing values / selection ----------------
    def missing_mask(self, col, df=None):
        s = (self.df if df is None else df)[col]
        m = s.isna()
        v = self.vars.get(col)
        if v and v.missing:
            if v.type == "string":
                for r in v.missing:
                    m = m | (s.astype(str).str.rstrip() == str(r["lo"]).rstrip())
            elif v.type == "numeric":
                sn = pd.to_numeric(s, errors="coerce")
                for r in v.missing:
                    m = m | ((sn >= r["lo"]) & (sn <= r["hi"]))
        return m

    def clean(self, col, df=None):
        """Values with user- and system-missing replaced by NaN."""
        s = (self.df if df is None else df)[col]
        return s.mask(self.missing_mask(col, df))

    def numeric(self, col, df=None):
        s = self.clean(col, df)
        if self.vars[col].type == "string":
            raise ValueError(f"{col} is a string variable; a numeric variable is required")
        return pd.to_numeric(s, errors="coerce") if self.vars[col].type == "numeric" else s

    def active_mask(self):
        if self.filter_var and self.filter_var in self.df:
            f = pd.to_numeric(self.df[self.filter_var], errors="coerce")
            return f.fillna(0) != 0
        return pd.Series(True, index=self.df.index)

    def active(self):
        return self.df.loc[self.active_mask()]

    def case_weights(self, df=None):
        """Usable case weights: missing, zero and negative weights count as 0."""
        d = self.df if df is None else df
        if not self.weight_var or self.weight_var not in d:
            return pd.Series(1.0, index=d.index)
        w = pd.to_numeric(d[self.weight_var], errors="coerce")
        return w.where(w > 0, 0.0).fillna(0.0)

    def weighted(self, d):
        """Apply frequency weights by replicating each case round(weight) times.
        The original row label is kept in the '__row__' column."""
        if not self.weight_var or self.weight_var not in d:
            return d
        reps = np.round(self.case_weights(d)).astype(int).to_numpy()
        out = d.iloc[np.repeat(np.arange(len(d)), reps)].copy()
        out["__row__"] = d.index.to_numpy().repeat(reps)
        return out.reset_index(drop=True)

    def weight_note(self):
        """Footnote for weighted output, or None."""
        if not self.weight_var or self.weight_var not in self.df:
            return None
        w = self.case_weights(self.active())
        note = f"Cases weighted by {self.var_label(self.weight_var)} (weighted N = {w.sum():,.2f})."
        if not np.allclose(w, np.round(w)):
            note += " Non-integer weights were rounded to the nearest whole number."
        return note

    def groups(self):
        """Yield (description, frame) for each split-file group of the active cases."""
        d = self.weighted(self.active())
        if not self.split:
            yield None, d
            return
        for key, g in d.groupby([d[c] for c in self.split], dropna=False, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            desc = ", ".join(f"{self.var_label(c)} = {self.value_label(c, k)}"
                             for c, k in zip(self.split, key))
            yield desc, g

    # ---------------- labels / formatting ----------------
    def var_label(self, col, mode=None):
        mode = mode or OPTIONS["var_display"]
        lab = self.vars[col].label if col in self.vars else ""
        if mode == "names" or not lab:
            return col
        if mode == "both":
            return f"{lab} [{col}]"
        return lab

    def value_label(self, col, val, mode=None):
        mode = mode or OPTIONS["val_display"]
        if _isna(val):
            return "System missing"
        txt = self.format_value(col, val)
        if mode == "values":
            return txt
        labels = self.vars[col].values if col in self.vars else {}
        lab = labels.get(num_key(val)) if labels else None
        if lab is None and isinstance(val, str):
            lab = labels.get(val.rstrip())
        if lab is None:
            return txt
        return f"{txt} {lab}" if mode == "both" else str(lab)

    def format_value(self, col, val):
        if _isna(val):
            return ""
        v = self.vars.get(col)
        if isinstance(val, pd.Timestamp):
            if v and v.format.startswith("DATETIME"):
                return val.strftime("%d-%b-%Y %H:%M:%S")
            if v and v.format.startswith("ADATE"):
                return val.strftime("%m/%d/%Y")
            return val.strftime("%d-%b-%Y")
        if isinstance(val, (float, np.floating, int, np.integer)):
            d = v.decimals if v else None
            if d is None:
                return f"{val:g}"
            return f"{val:.{d}f}"
        return str(val)

    def parse_value(self, col, text, use_labels=False):
        """Convert text typed into the Data Editor to a stored value."""
        v = self.vars[col]
        text = text.strip()
        if use_labels:
            for k, lab in v.values.items():
                if str(lab) == text:
                    return k
        if v.type == "string":
            return text
        if text == "":
            return pd.NaT if v.type == "date" else np.nan
        if v.type == "date":
            return pd.to_datetime(text, dayfirst=True)
        return float(text.replace(",", ""))


def _isna(x):
    try:
        return x is None or (not isinstance(x, str) and pd.isna(x))
    except (TypeError, ValueError):
        return False


def _isnum(x):
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False


def is_float(x):
    return isinstance(x, (float, np.floating)) and not math.isnan(x)
