"""Dataset model: data + variable dictionary (labels, value labels, measures), file I/O, missing values."""

import io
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
DATE_FMTS = {"DATE", "ADATE", "EDATE", "SDATE", "JDATE", "DATETIME",
             "QYR", "MOYR", "WKYR", "YMDHMS", "DATETIMEMS"}
TIME_FMTS = {"TIME", "DTIME"}        # durations: kept as seconds, so they can be analysed and may pass 24 h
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
    auto: bool = False               # created by typing: type and decimals still follow what is entered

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


def exp(x):
    """math.exp, but infinity instead of an error for estimates that run away (e.g. separated groups)."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def num_key(v):
    """Normalise a value-label key / data value for dict lookup."""
    if isinstance(v, (int, np.integer)):
        return float(v)
    return v


# ---------------- reading typed / pasted / text values ----------------
_PLAIN_NUM = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")
_ISO_DATE = re.compile(r"\d{4}([-/.])\d{1,2}\1\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?)?")
_NAMED_DATE = re.compile(r"\d{1,2}[-/. ][A-Za-z]{3,9}\.?[-/. ]\d{4}( \d{1,2}:\d{2}(:\d{2})?)?")


def parse_number(text):
    """Number typed by a person. Accepts 1234.5, 1,234.5, 1.234,5, 1 234,5 and 1,5 (decimal comma);
    blank or '.' is missing. Raises ValueError for anything else."""
    t = str(text).strip().replace("\u2212", "-").replace("\u00a0", " ").replace("\u202f", " ")
    if t in ("", "."):
        return np.nan
    if re.fullmatch(r"[-+]?[1-9]\d{0,2}(,\d{3})+(\.\d*)?", t):
        t = t.replace(",", "")
    elif re.fullmatch(r"[-+]?[1-9]\d{0,2}(\.\d{3})+,\d+", t):
        t = t.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"[-+]?[1-9]\d{0,2}( \d{3})+([.,]\d+)?", t):
        t = t.replace(" ", "").replace(",", ".")
    elif re.fullmatch(r"[-+]?\d*,\d+", t):
        t = t.replace(",", ".")
    if not _PLAIN_NUM.fullmatch(t):
        raise ValueError(f"'{text}' is not a number")
    return float(t)


def parse_date(text, monthfirst=False):
    """Date typed by a person. Year-first dates are read as year-month-day; otherwise the day comes
    first unless the variable shows month/day/year. Raises ValueError when it is not a full date."""
    t = str(text).strip()
    if t in ("", "."):
        return pd.NaT
    if _ISO_DATE.fullmatch(t):
        return pd.Timestamp(re.sub(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})",
                                   lambda m: f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}", t))
    if len([x for x in re.split(r"[-/., T]+", t) if x]) < 3:
        raise ValueError(f"'{text}' is not a complete date")
    return pd.to_datetime(t, dayfirst=not monthfirst)


def seconds_text(x, days=False):
    """Seconds -> '26:05:09' (or '1 02:05:09' with days)."""
    sign, x = ("-" if x < 0 else ""), abs(float(x))
    whole = int(x)
    d, rest = divmod(whole, 86400) if days else (0, whole)
    frac = f"{x - whole:.2f}"[1:] if round(x - whole, 2) else ""
    return f"{sign}{f'{d} ' if days else ''}{rest // 3600:02d}:{rest // 60 % 60:02d}:{rest % 60:02d}{frac}"


def parse_seconds(text):
    m = re.fullmatch(r"(-)?(?:(\d+) )?(\d+):([0-5]?\d)(?::([0-5]?\d(?:\.\d+)?))?", text.strip())
    if not m:
        raise ValueError(f"'{text}' is not a time (hours:minutes:seconds)")
    v = int(m[2] or 0) * 86400 + int(m[3]) * 3600 + int(m[4]) * 60 + float(m[5] or 0)
    return -v if m[1] else v


def _is_clear_date(t):
    return bool(_ISO_DATE.fullmatch(t) or _NAMED_DATE.fullmatch(t))


def n_decimals(x, most=6):
    """Decimals needed to show x in full (at most `most`)."""
    t = f"{x:.12g}"
    return min(most, len(t.split(".")[1])) if "." in t and "e" not in t else 0


def date_format(s):
    """DATE11, or DATETIME20 when any value has a time of day (which DATE11 would hide)."""
    v = s.dropna()
    return "DATETIME20" if len(v) and (v != v.dt.normalize()).any() else "DATE11"


def column_from_text(texts):
    """Typed or pasted text for a new variable -> (kind, values, format): numbers if every entry is a
    number, dates if every entry is an unmistakable date, text otherwise."""
    texts = ["" if t is None else str(t).strip() for t in texts]
    filled = [t for t in texts if t not in ("", ".")]
    if filled:
        try:
            nums = [parse_number(t) for t in texts]
            return "numeric", nums, f"F8.{max(n_decimals(x) for x in nums if x == x)}"
        except ValueError:
            pass
        if all(_is_clear_date(t) for t in filled):
            try:
                vals = [parse_date(t) for t in texts]
                return "date", vals, date_format(pd.Series(pd.to_datetime(vals)))
            except ValueError:
                pass
        return "string", texts, f"A{max(8, max(len(t) for t in texts))}"
    return "numeric", [np.nan] * len(texts), "F8.2"


class NeedsText(ValueError):
    """Text was entered into a numeric variable that could be changed to a text variable."""


def infer_var(name, s: pd.Series) -> Var:
    if pd.api.types.is_datetime64_any_dtype(s):
        return Var(name, "date", date_format(s), measure="scale")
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


def _kind(fmt):
    m = FMT_RE.match(fmt or "")
    return m.group(1) if m else ""


def read_text(path):
    """A data frame from a delimited text file, and whether its numbers have a decimal comma."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        enc = "utf-16"
    else:
        enc = "utf-8-sig"
        try:
            raw.decode(enc)
        except UnicodeDecodeError:      # saved by an older Windows program
            enc = "cp1252"
    text = raw.decode(enc, errors="replace").replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text.strip():
        raise ValueError("This file is empty.")
    first, _, rest = text.partition("\n")
    m = re.fullmatch(r"sep=(.)", first.strip(), re.I)       # a hint that Excel understands
    if m:
        text = rest
    plain = re.sub(r'"(?:[^"]|"")*"', '""', text[:200_000]).split("\n")
    lines = [ln for ln in plain[:200 if len(text) <= 200_000 else -1] if ln.strip()][:200] or [""]
    best, sep = (0, 0), None
    for c in ",;\t|":
        n = lines[0].count(c)
        if n:
            best, sep = max((best, sep), ((sum(ln.count(c) == n for ln in lines), n), c), key=lambda b: b[0])
    if m:
        sep = m[1]
    elif sep is None and Path(path).suffix.lower() != ".csv":     # columns separated by spaces
        widths = {len(ln.split()) for ln in lines}
        if len(lines) > 1 and len(widths) == 1 and widths != {1}:
            sep = r"\s+"
    kw = dict(sep=sep or "\0", index_col=False, skip_blank_lines=sep is not None, low_memory=False)
    head = list(pd.read_csv(io.StringIO(text), nrows=0, **kw).columns)
    fields, extra = max(len(ln.split()) if sep == r"\s+" else ln.count(sep) + 1 for ln in lines) if sep else 1, []
    for attempt in range(2):            # rows can be longer than the heading
        extra = [f"Unnamed: {k}" for k in range(len(head), fields)]
        try:
            df = pd.read_csv(io.StringIO(text), header=None, skiprows=1, names=head + extra, **kw)
            break
        except pd.errors.ParserError:
            if attempt or sep in (None, r"\s+"):
                raise
            fields = max(ln.count(sep) + 1 for ln in re.sub(r'"(?:[^"]|"")*"', '""', text).split("\n"))
    empty = [c for c in extra if df[c].isna().all()]        # only a separator at the end of the lines
    return df.drop(columns=empty), sep == ";" or (sep is None and '"' not in text)


def _tidy_text(s, decimal_comma=False):
    """Column from a text or Excel file: True/False and mixed entries become text, a column of decimal-comma
    numbers from a semicolon-separated file becomes numeric."""
    if pd.api.types.is_bool_dtype(s):
        return s.map({True: "True", False: "False"}).astype(object)
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return s
    if decimal_comma:
        filled = s.dropna().astype(str).str.strip()
        if len(filled) and filled.str.fullmatch(r"[-+]?(\d+|\d{1,3}(\.\d{3})+)(,\d+)?").all():
            return s.map(lambda x: np.nan if _isna(x) else
                         float(str(x).strip().replace(".", "").replace(",", "."))).astype(float)

    def txt(x):
        if _isna(x):
            return ""
        if isinstance(x, (float, np.floating)):
            return f"{x:.15g}"
        if isinstance(x, pd.Timestamp) or hasattr(x, "isoformat"):
            return x.isoformat(" ").replace(" 00:00:00", "") if hasattr(x, "hour") and hasattr(x, "year") else x.isoformat()
        return str(x)
    return s.map(txt).astype(object)


# pandas 3 copies lazily (copy-on-write), so undo steps cost no memory until something changes
_LAZY_COPY = int(pd.__version__.split(".")[0]) >= 3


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
        read = {".sav": pyreadstat.read_sav, ".zsav": pyreadstat.read_sav, ".por": pyreadstat.read_por,
                ".dta": pyreadstat.read_dta}.get(ext)
        if read:
            kw = {} if ext == ".por" else {"user_missing": True}
            df, meta = read(str(path), dates_as_pandas_datetime=True, **kw)
            times = [c for c in df.columns if _kind(meta.original_variable_types.get(c)) in TIME_FMTS]
            if times:  # as clock times these would lose whole days
                raw, _ = read(str(path), usecols=times, disable_datetime_conversion=True, **kw)
                df[times] = raw[times].astype(float)
            return cls._from_meta(df, meta, path)
        if ext in (".xlsx", ".xls", ".xlsm"):
            df = pd.read_excel(path, sheet_name=sheet)
            decimal_comma = False
        else:
            df, decimal_comma = read_text(path)
        existing = set()
        heads = [str(c) for c in df.columns]
        df.columns = [clean_name(c, existing) for c in df.columns]
        for i, c in enumerate(df.columns):
            df[c] = _tidy_text(df[c], decimal_comma=decimal_comma)
        ds = cls(df, None, path)
        for c, h in zip(ds.names, heads):
            if h != c and not h.startswith("Unnamed:"):
                ds.vars[c].label = re.sub(r"\.\d+$", "", h) if re.sub(r"\.\d+$", "", h) in heads else h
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
                if pd.api.types.is_numeric_dtype(df[c]):  # quarter, month and week formats
                    df[c] = numbers_to_dates(df[c])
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
                                 if v.type in ("numeric", "date") and v.format})
            self.path = path
        elif ext in (".xlsx", ".xls"):
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False, encoding="utf-8-sig")
        self.dirty = False

    # ---------------- state / undo ----------------
    def snapshot(self):
        return (self.df.copy(deep=not _LAZY_COPY), copy.deepcopy(self.vars), self.filter_var,
                list(self.split), self.split_mode, self.weight_var)

    def restore(self, snap):
        df, vars, self.filter_var, split, self.split_mode = snap[:5]
        self.weight_var = snap[5] if len(snap) > 5 else None
        self.df, self.vars, self.split = df.copy(deep=not _LAZY_COPY), copy.deepcopy(vars), list(split)
        self.dirty = True
        self.version += 1

    # ---------------- entering data in the Data View ----------------
    def new_name(self):
        used = {c.upper() for c in self.df.columns}
        i = 1
        while f"VAR{i:05d}" in used:
            i += 1
        return f"VAR{i:05d}"

    def grow(self, n_rows=0, n_cols=0):
        """Add blank cases and/or new empty variables so the data covers n_rows x n_cols."""
        n = len(self.df)
        if n_rows > n:
            self.insert_rows(n, n_rows - n)
        while len(self.df.columns) < n_cols:
            self.new_var()

    def new_var(self, name=None, at=None):
        """New empty variable (numeric until something else is typed into it), before position `at`."""
        name = name or self.new_name()
        if not valid_name(name):
            raise ValueError(f"Invalid variable name: {name}")
        if self.find(name):
            raise ValueError(f"Variable {name} already exists")
        loc = len(self.df.columns) if at is None else min(at, len(self.df.columns))
        self.df = self.df.copy(deep=False)
        self.df.insert(loc, name, pd.Series(np.full(len(self.df), np.nan), index=self.df.index, dtype=float))
        self.vars[name] = Var(name, "numeric", "F8.2", auto=True)
        self.vars = {c: self.vars[c] for c in self.df.columns}
        return name

    def insert_rows(self, at, count=1):
        n = len(self.df)
        order = list(range(at)) + [-1] * count + list(range(at, n))
        df = self.df.reset_index(drop=True)
        if not len(df.columns):
            self.df = pd.DataFrame(index=range(n + count))
            return
        df = df.reindex(order).reset_index(drop=True)
        for c, v in self.vars.items():
            if v.type == "string":
                col = df[c].astype(object)
                col.iloc[at:at + count] = ""
                df[c] = col
        self.df = df

    def _set(self, rows, name, vals):
        """Store parsed values in existing cells, keeping the column's kind."""
        v = self.vars[name]
        col = self.df[name].astype(object if v.type == "string" else float if v.type == "numeric" else
                                   self.df[name].dtype).copy()
        if v.type == "date":
            if not pd.api.types.is_datetime64_any_dtype(col):
                col = pd.to_datetime(col, errors="coerce")
            vals = pd.to_datetime(pd.Series(vals)).astype(col.dtype).to_numpy()
        elif v.type == "string":
            v.set_format(width=max([v.width] + [len(x) for x in vals]))
        col.iloc[list(rows)] = vals
        self.df = self.df.copy(deep=False)
        self.df[name] = col

    def _retype(self, name, kind, fmt):
        """Change an empty variable's type to fit the first thing entered in it."""
        v = self.vars[name]
        n = len(self.df)
        blank = [""] * n if kind == "string" else (pd.to_datetime([pd.NaT] * n) if kind == "date" else [np.nan] * n)
        self.df = self.df.copy(deep=False)
        self.df[name] = pd.Series(blank, index=self.df.index, dtype=None if kind == "date" else
                                  object if kind == "string" else float)
        v.type, v.format = kind, fmt
        v.measure = "nominal" if kind == "string" else "scale"

    def is_open_ended(self, name):
        """True for a variable created by typing that has no data yet, so its type can still change."""
        return self.vars[name].auto and self.vars[name].type == "numeric" and self.df[name].isna().all()

    def enter(self, r, c, text, use_labels=False, to_text=False):
        """Type `text` into row r, column c; cases and variables are created as needed.
        Raises ValueError (nothing changed) if the text does not fit the variable's type, NeedsText if
        the variable was created by typing and could become a text variable (repeat with to_text=True)."""
        name = self.names[c] if c < len(self.names) else None
        if name is None or self.is_open_ended(name):
            kind, vals, fmt = column_from_text([text])
            self.grow(r + 1, c + 1)
            name = self.names[c]
            if str(text).strip() not in ("", "."):
                self._retype(name, kind, fmt)
            self._set([r], name, vals)
            return
        v = self.vars[name]
        try:
            val = self.parse_value(name, text, use_labels)
        except ValueError:
            if not (v.auto and v.type == "numeric"):
                raise
            if not to_text:
                raise NeedsText(f"'{text}' is not a number") from None
            v.format = "F8.0"  # so that 5 becomes the text '5', not '5.00'
            self.set_type(name, "string")
            val = str(text).strip()
        self.grow(r + 1)
        if v.auto and v.type == "numeric" and val == val and n_decimals(val) > (v.decimals or 0):
            v.set_format(decimals=n_decimals(val))
        self._set([r], name, [val])

    def paste(self, r, c, rows, use_labels=False, header=False):
        """Put a block of text cells at row r, column c. New or still empty variables take their type from
        the pasted column. header=True uses the first line as variable names.
        Returns how many entries did not fit their variable and were left missing."""
        names = None
        if header:
            names, rows = rows[0], rows[1:]
        width = max((len(x) for x in rows), default=0)
        width = max(width, len(names or []))
        if not width:
            return 0
        self.grow(r + len(rows), c + width)
        bad = 0
        targets = range(r, r + len(rows))
        for j in range(width):
            name = self.names[c + j]
            texts = [str(x[j]).strip() if j < len(x) else "" for x in rows]
            if self.is_open_ended(name):
                kind, vals, fmt = column_from_text(texts)
                self._retype(name, kind, fmt)
                if kind == "string":
                    vals = texts
            else:
                vals = []
                for t in texts:
                    try:
                        vals.append(self.parse_value(name, t, use_labels))
                    except ValueError:
                        bad += 1
                        vals.append(pd.NaT if self.vars[name].type == "date" else np.nan)
                v = self.vars[name]
                if v.auto and v.type == "numeric":
                    v.set_format(decimals=max([v.decimals or 0] + [n_decimals(x) for x in vals if x == x]))
            if targets:
                self._set(targets, name, vals)
            if names and j < len(names) and str(names[j]).strip():
                head = str(names[j]).strip()
                new = clean_name(head, {x.upper() for x in self.names if x != name})
                self.rename_var(name, new)
                if new != head and not self.vars[new].label:
                    self.vars[new].label = head
        return bad

    def clear_cells(self, r0, r1, c0, c1):
        """Make the cells r0..r1 x c0..c1 (inclusive) missing."""
        r1 = min(r1, len(self.df) - 1)
        for name in self.names[c0:c1 + 1]:
            blank = {"string": "", "date": pd.NaT}.get(self.vars[name].type, np.nan)
            self._set(range(r0, r1 + 1), name, [blank] * (r1 - r0 + 1))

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
        self.vars = {k: (v if k == new else self.vars[k]) for k in self.df.columns}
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
            self.df[name] = s.map(lambda x: "" if _isna(x) else self.full_text(name, x)).astype(object)
            v.format = f"A{max(1, int(self.df[name].str.len().max() or 8))}"
            v.values = {str(self.full_text(name, k)): l for k, l in v.values.items()}
            v.missing = []
            v.measure = "nominal"
        elif vtype == "numeric":
            self.df[name] = s.map(_number_or_missing).astype(float) if v.type != "date" else \
                (s - pd.Timestamp("1582-10-14")).dt.total_seconds()
            v.format = "F8.2"
            v.values = {float(k): l for k, l in v.values.items() if _isnum(k)}
            v.missing = []
        elif vtype == "date":
            self.df[name] = numbers_to_dates(s) if v.type == "numeric" else \
                pd.to_datetime(s.map(_date_or_missing))
            v.format, v.values, v.missing = date_format(self.df[name]), {}, []
        v.type = vtype
        v.auto = False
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
            if v and v.format.startswith(("DATETIME", "YMDHMS")):
                return val.strftime("%d-%b-%Y %H:%M:%S")
            kind = _kind(v.format) if v else ""
            if kind == "ADATE":
                return val.strftime("%m/%d/%Y")
            if kind == "EDATE":
                return val.strftime("%d.%m.%Y")
            if kind == "SDATE":
                return val.strftime("%Y/%m/%d")
            if kind == "QYR":
                return f"{val.quarter} Q {val.year}"
            if kind == "MOYR":
                return val.strftime("%b %Y")
            if kind == "WKYR":
                return f"{(val.dayofyear - 1) // 7 + 1} WK {val.year}"
            return val.strftime("%d-%b-%Y")
        if isinstance(val, (float, np.floating, int, np.integer)):
            d = v.decimals if v else None
            if v and v.type == "numeric" and _kind(v.format) in TIME_FMTS:
                return seconds_text(val, days=v.format.startswith("DTIME"))
            if d is None:
                return f"{val:.15g}"
            return f"{val:.{d}f}"
        return str(val)

    def full_text(self, col, val):
        """Like format_value, but never drops digits: 5.5 in an F8.0 variable gives '5.5', not '6'."""
        txt = self.format_value(col, val)
        if isinstance(val, (float, np.floating)) and _isnum(txt) and float(txt) != float(val):
            return f"{val:.15g}"
        return txt

    def parse_value(self, col, text, use_labels=False):
        """Convert text typed into the Data Editor to a stored value."""
        v = self.vars[col]
        text = text.strip()
        if use_labels:
            for same in (lambda lab: str(lab) == text, lambda lab: str(lab).strip().lower() == text.lower()):
                for k, lab in v.values.items():
                    if same(lab):
                        return k
        if v.type == "string":
            return text
        if v.type == "date":
            return parse_date(text, monthfirst=v.format.startswith("ADATE"))
        if _kind(v.format) in TIME_FMTS and ":" in text:
            return parse_seconds(text)
        return parse_number(text)


def _number_or_missing(x):
    try:
        return np.nan if _isna(x) else parse_number(x)
    except ValueError:
        return np.nan


def _date_or_missing(x):
    try:
        return pd.NaT if _isna(x) else parse_date(x)
    except ValueError:
        return pd.NaT


def numbers_to_dates(s):
    """Numbers -> dates: 20240304 is read as year-month-day, large numbers as seconds since 14 Oct 1582
    (how .sav files store dates, and what Date -> Numeric gives). Anything else becomes missing."""
    v = s.astype(float)
    ok = v.dropna()
    if len(ok) and ((ok % 1 == 0) & ok.between(15821015, 99991231)).all():
        return pd.to_datetime(v.map(lambda x: "" if x != x else str(int(x))), format="%Y%m%d", errors="coerce")
    out = np.full(len(v), np.datetime64("NaT"), dtype="datetime64[ms]")
    m = (v.notna() & v.between(86400 * 365, 265621593600)).to_numpy()
    out[m] = np.datetime64("1582-10-14T00:00:00", "ms") + \
        np.round(v.to_numpy()[m] * 1000).astype("int64").astype("timedelta64[ms]")
    return pd.Series(out, index=s.index)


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
