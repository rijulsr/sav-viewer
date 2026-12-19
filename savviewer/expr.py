"""Evaluator for SPSS transformation expressions (COMPUTE, IF, SELECT IF, ...).

Parses the expression itself (no Python eval) and works on whole columns at once.
Logical results are 1 / 0 / missing, as in SPSS.
"""

import re

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"""\s*(?:
  (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
 |(?P<str>'(?:[^']|'')*'|"(?:[^"]|"")*")
 |(?P<op>\*\*|~=|<>|<=|>=|[-+*/()=<>&|~,])
 |(?P<name>[A-Za-z@#$][A-Za-z0-9_.@#$]*)
)""", re.X)

WORD_OPS = {"AND": "&", "OR": "|", "NOT": "~", "EQ": "=", "NE": "~=", "LT": "<",
            "GT": ">", "LE": "<=", "GE": ">="}
REL_OPS = {"=", "~=", "<>", "<", ">", "<=", ">="}


class ExprError(Exception):
    pass


def tokenize(text):
    pos, out = 0, []
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise ExprError(f"Unexpected character in expression: {text[pos:pos + 10]!r}")
        pos = m.end()
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "name":
            val = val.rstrip(".")
            up = val.upper()
            if up in WORD_OPS:
                kind, val = "op", WORD_OPS[up]
        elif kind == "str":
            q = val[0]
            val = val[1:-1].replace(q + q, q)
        elif kind == "num":
            val = float(val)
        out.append((kind, val))
    return out


# ---------------------------------------------------------------- helpers
def _na(x):
    if isinstance(x, pd.Series):
        return x.isna()
    return x is None or (not isinstance(x, str) and pd.isna(x))


def _truth(x):
    """-> (is_true, is_missing) as Series or bools."""
    if isinstance(x, pd.Series):
        miss = x.isna()
        num = pd.to_numeric(x, errors="coerce")
        return (num.fillna(0) != 0) & ~miss, miss
    if _na(x):
        return False, True
    return bool(x), False


def _neg(x):
    return ~x if isinstance(x, pd.Series) else (not x)


def _logical(true, miss):
    if isinstance(true, pd.Series) or isinstance(miss, pd.Series):
        idx = true.index if isinstance(true, pd.Series) else miss.index
        t = pd.Series(true, index=idx).astype(float)
        return t.mask(pd.Series(miss, index=idx).astype(bool))
    return float("nan") if miss else float(true)


def _strip(x):
    if isinstance(x, pd.Series) and x.dtype == object:
        return x.map(lambda v: v.rstrip() if isinstance(v, str) else v)
    return x.rstrip() if isinstance(x, str) else x


def _compare(op, a, b):
    a, b = _strip(a), _strip(b)
    if op == "=":
        r = a == b
    elif op in ("~=", "<>"):
        r = a != b
    elif op == "<":
        r = a < b
    elif op == ">":
        r = a > b
    elif op == "<=":
        r = a <= b
    else:
        r = a >= b
    miss = _na(a) | _na(b) if (isinstance(a, pd.Series) or isinstance(b, pd.Series)) \
        else (_na(a) or _na(b))
    return _logical(r, miss)


def _frame(args, index):
    cols = [pd.to_numeric(a, errors="coerce") if isinstance(a, pd.Series)
            else pd.Series(a, index=index, dtype=float) for a in args]
    return pd.concat(cols, axis=1)


def _ser(x, index):
    return x if isinstance(x, pd.Series) else pd.Series([x] * len(index), index=index)


def _dates(x, index):
    return pd.to_datetime(_ser(x, index), errors="coerce")


UNIT_ALIASES = {"year": "years", "month": "months", "week": "weeks", "day": "days",
                "hour": "hours", "minute": "minutes", "second": "seconds",
                "quarter": "quarters"}


def _unit(u):
    u = str(u).strip().lower()
    return UNIT_ALIASES.get(u, u)


def datediff(d2, d1, unit, index):
    a, b = _dates(d2, index), _dates(d1, index)
    unit = _unit(unit)
    if unit in ("years", "months", "quarters"):
        months = (a.dt.year - b.dt.year) * 12 + (a.dt.month - b.dt.month)
        later = (a.dt.day * 86400 + a.dt.hour * 3600 + a.dt.minute * 60 + a.dt.second) \
            - (b.dt.day * 86400 + b.dt.hour * 3600 + b.dt.minute * 60 + b.dt.second)
        months = months - ((later < 0) & (months > 0)).astype(float) \
            + ((later > 0) & (months < 0)).astype(float)
        div = {"years": 12, "months": 1, "quarters": 3}[unit]
        return np.trunc(months / div)
    secs = (a - b).dt.total_seconds()
    div = {"weeks": 604800, "days": 86400, "hours": 3600, "minutes": 60, "seconds": 1}.get(unit)
    if div is None:
        raise ExprError(f"Unknown DATEDIFF unit: {unit}")
    return np.trunc(secs / div)


def datesum(d, n, unit, index):
    a = _dates(d, index)
    n = _ser(n, index).astype(float)
    unit = _unit(unit)
    if unit in ("years", "months", "quarters"):
        mult = {"years": 12, "months": 1, "quarters": 3}[unit]
        out = [x + pd.DateOffset(months=int(k * mult)) if not (pd.isna(x) or pd.isna(k)) else pd.NaT
               for x, k in zip(a, n)]
        return pd.Series(out, index=index)
    sec = {"weeks": 604800, "days": 86400, "hours": 3600, "minutes": 60, "seconds": 1}.get(unit)
    if sec is None:
        raise ExprError(f"Unknown DATESUM unit: {unit}")
    return a + pd.to_timedelta(n * sec, unit="s")


def _fmt_string(x, fmt):
    m = re.match(r"[A-Z]+(\d+)(?:\.(\d+))?", str(fmt).upper())
    d = int(m.group(2) or 0) if m else 0
    if _na(x):
        return ""
    return f"{x:.{d}f}"


ROW_FUNCS = {"MEAN": (lambda f: f.mean(axis=1), 1), "SUM": (lambda f: f.sum(axis=1), 1),
             "MIN": (lambda f: f.min(axis=1), 1), "MAX": (lambda f: f.max(axis=1), 1),
             "SD": (lambda f: f.std(axis=1), 2), "VARIANCE": (lambda f: f.var(axis=1), 2),
             "MEDIAN": (lambda f: f.median(axis=1), 1)}


def _num(x):
    return pd.to_numeric(x, errors="coerce") if isinstance(x, pd.Series) else x


def _apply(fn, x):
    x = _num(x)
    if isinstance(x, pd.Series):
        return fn(x.astype(float))
    return float("nan") if _na(x) else float(fn(pd.Series([float(x)])).iloc[0])


def _strfunc(fn, x):
    if isinstance(x, pd.Series):
        return x.map(lambda v: fn(v) if isinstance(v, str) else v)
    return fn(x) if isinstance(x, str) else x


SCALAR = {
    "SQRT": lambda a, i: _apply(np.sqrt, a[0]),
    "ABS": lambda a, i: _apply(np.abs, a[0]),
    "LN": lambda a, i: _apply(np.log, a[0]),
    "LG10": lambda a, i: _apply(np.log10, a[0]),
    "EXP": lambda a, i: _apply(np.exp, a[0]),
    "SIN": lambda a, i: _apply(np.sin, a[0]),
    "COS": lambda a, i: _apply(np.cos, a[0]),
    "ARTAN": lambda a, i: _apply(np.arctan, a[0]),
    "TRUNC": lambda a, i: _apply(np.trunc, a[0]),
    "RND": lambda a, i: (_apply(lambda s: np.floor(s / a[1] + 0.5) * a[1], a[0]) if len(a) > 1
                         else _apply(lambda s: np.sign(s) * np.floor(np.abs(s) + 0.5), a[0])),
    "MOD": lambda a, i: _num(a[0]) % a[1],
    "NMISS": lambda a, i: _frame(a, i).isna().sum(axis=1).astype(float),
    "NVALID": lambda a, i: _frame(a, i).notna().sum(axis=1).astype(float),
    "MISSING": lambda a, i: _logical(_na(a[0]), False),
    "SYSMIS": lambda a, i: _logical(_na(a[0]), False),
    "VALUE": lambda a, i: a[0],
    "RANGE": lambda a, i: _range(a),
    "ANY": lambda a, i: _any(a),
    "CONCAT": lambda a, i: _concat(a, i),
    "UPPER": lambda a, i: _strfunc(str.upper, a[0]),
    "LOWER": lambda a, i: _strfunc(str.lower, a[0]),
    "LTRIM": lambda a, i: _strfunc(str.lstrip, a[0]),
    "RTRIM": lambda a, i: _strfunc(str.rstrip, a[0]),
    "LENGTH": lambda a, i: _strfunc(lambda s: float(len(s.rstrip())), a[0]),
    "CHAR.LENGTH": lambda a, i: _strfunc(lambda s: float(len(s.rstrip())), a[0]),
    "SUBSTR": lambda a, i: _substr(a),
    "CHAR.SUBSTR": lambda a, i: _substr(a),
    "INDEX": lambda a, i: _strfunc(lambda s: float(s.find(a[1]) + 1), a[0]),
    "CHAR.INDEX": lambda a, i: _strfunc(lambda s: float(s.find(a[1]) + 1), a[0]),
    "REPLACE": lambda a, i: _strfunc(lambda s: s.replace(a[1], a[2]), a[0]),
    "NUMBER": lambda a, i: pd.to_numeric(_ser(a[0], i), errors="coerce"),
    "STRING": lambda a, i: _ser(a[0], i).map(lambda v: _fmt_string(v, a[1] if len(a) > 1 else "F8.2")),
    "DATEDIFF": lambda a, i: datediff(a[0], a[1], a[2], i),
    "DATESUM": lambda a, i: datesum(a[0], a[1], a[2], i),
    "XDATE.YEAR": lambda a, i: _dates(a[0], i).dt.year.astype(float),
    "XDATE.MONTH": lambda a, i: _dates(a[0], i).dt.month.astype(float),
    "XDATE.MDAY": lambda a, i: _dates(a[0], i).dt.day.astype(float),
    "XDATE.QUARTER": lambda a, i: _dates(a[0], i).dt.quarter.astype(float),
    "XDATE.WKDAY": lambda a, i: ((_dates(a[0], i).dt.dayofweek + 1) % 7 + 1).astype(float),
    "XDATE.JDAY": lambda a, i: _dates(a[0], i).dt.dayofyear.astype(float),
    "DATE.DMY": lambda a, i: _mkdate(a[2], a[1], a[0], i),
    "DATE.MDY": lambda a, i: _mkdate(a[2], a[0], a[1], i),
    "UNIFORM": lambda a, i: pd.Series(np.random.uniform(0, a[0], len(i)), index=i),
    "RV.UNIFORM": lambda a, i: pd.Series(np.random.uniform(a[0], a[1], len(i)), index=i),
    "NORMAL": lambda a, i: pd.Series(np.random.normal(0, a[0], len(i)), index=i),
    "RV.NORMAL": lambda a, i: pd.Series(np.random.normal(a[0], a[1], len(i)), index=i),
}


def _mkdate(y, m, d, i):
    frame = pd.DataFrame({"year": _ser(y, i), "month": _ser(m, i), "day": _ser(d, i)})
    return pd.to_datetime(frame, errors="coerce")


def _range(a):
    x = _num(a[0])
    true = False
    for lo, hi in zip(a[1::2], a[2::2]):
        true = true | ((x >= lo) & (x <= hi))
    return _logical(true, _na(x))


def _any(a):
    x = _strip(a[0])
    true = False
    for v in a[1:]:
        true = true | (x == _strip(v))
    return _logical(true, _na(x))


def _concat(a, i):
    out = _ser("", i)
    for x in a:
        out = out + _ser(x, i).map(lambda v: "" if _na(v) else str(v))
    return out


def _substr(a):
    pos = int(a[1]) - 1
    ln = int(a[2]) if len(a) > 2 else None
    return _strfunc(lambda s: s[pos:pos + ln] if ln is not None else s[pos:], a[0])


FUNCTION_NAMES = sorted(list(ROW_FUNCS) + list(SCALAR))


# ---------------------------------------------------------------- parser
class Evaluator:
    def __init__(self, ds, df=None):
        self.ds = ds
        self.df = ds.df if df is None else df
        self.index = self.df.index

    def eval(self, text):
        self.toks = tokenize(text)
        self.i = 0
        if not self.toks:
            raise ExprError("Empty expression")
        v = self._or()
        if self.i < len(self.toks):
            raise ExprError(f"Unexpected token: {self.toks[self.i][1]}")
        return v

    def series(self, text):
        v = self.eval(text)
        return v if isinstance(v, pd.Series) else pd.Series([v] * len(self.index), index=self.index)

    # token helpers
    def _peek(self, kind=None, val=None):
        if self.i >= len(self.toks):
            return False
        k, v = self.toks[self.i]
        return (kind is None or k == kind) and (val is None or v == val)

    def _take(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def _expect(self, val):
        if not self._peek("op", val):
            got = self.toks[self.i][1] if self.i < len(self.toks) else "end of expression"
            raise ExprError(f"Expected '{val}' but found {got!r}")
        self.i += 1

    # grammar
    def _or(self):
        a = self._and()
        while self._peek("op", "|"):
            self.i += 1
            b = self._and()
            ta, ma = _truth(a)
            tb, mb = _truth(b)
            a = _logical(ta | tb, (ma | mb) & _neg(ta | tb))
        return a

    def _and(self):
        a = self._not()
        while self._peek("op", "&"):
            self.i += 1
            b = self._not()
            ta, ma = _truth(a)
            tb, mb = _truth(b)
            fa, fb = _neg(ta | ma), _neg(tb | mb)
            a = _logical(ta & tb, (ma | mb) & _neg(fa | fb))
        return a

    def _not(self):
        if self._peek("op", "~"):
            self.i += 1
            t, m = _truth(self._not())
            return _logical(_neg(t), m)
        return self._rel()

    def _rel(self):
        a = self._add()
        if self.i < len(self.toks) and self.toks[self.i][0] == "op" and self.toks[self.i][1] in REL_OPS:
            op = self._take()[1]
            b = self._add()
            return _compare(op, a, b)
        return a

    def _add(self):
        a = self._mul()
        while self._peek("op", "+") or self._peek("op", "-"):
            op = self._take()[1]
            b = self._mul()
            a = _num(a) + _num(b) if op == "+" else _num(a) - _num(b)
        return a

    def _mul(self):
        a = self._unary()
        while self._peek("op", "*") or self._peek("op", "/"):
            op = self._take()[1]
            b = self._unary()
            if op == "*":
                a = _num(a) * _num(b)
            else:
                b = _num(b)
                if isinstance(b, pd.Series):
                    b = b.replace(0, np.nan)
                elif b == 0:
                    b = float("nan")
                a = _num(a) / b
        return a

    def _unary(self):
        if self._peek("op", "-"):
            self.i += 1
            return -_num(self._unary())
        if self._peek("op", "+"):
            self.i += 1
            return self._unary()
        return self._power()

    def _power(self):
        a = self._atom()
        if self._peek("op", "**"):
            self.i += 1
            b = self._unary()
            a = _num(a) ** _num(b)
        return a

    def _atom(self):
        if self.i >= len(self.toks):
            raise ExprError("Expression ended unexpectedly")
        kind, val = self._take()
        if kind in ("num", "str"):
            return val
        if kind == "op" and val == "(":
            v = self._or()
            self._expect(")")
            return v
        if kind == "name":
            if self._peek("op", "("):
                return self._call(val)
            up = val.upper()
            if up == "$CASENUM":
                return pd.Series(np.arange(1, len(self.index) + 1, dtype=float), index=self.index)
            if up == "$SYSMIS":
                return float("nan")
            col = self.ds.find(val)
            if col is None:
                raise ExprError(f"Unknown variable or function: {val}")
            return self.ds.clean(col, self.df)
        raise ExprError(f"Unexpected token: {val}")

    def _call(self, name):
        self._expect("(")
        up = name.upper()
        args = []
        if up in ("SYSMIS", "VALUE") and self._peek("name"):
            col = self.ds.find(self.toks[self.i][1])
            if col and self.i + 1 < len(self.toks) and self.toks[self.i + 1] == ("op", ")"):
                self.i += 2
                raw = self.df[col]
                return _logical(raw.isna(), False) if up == "SYSMIS" else raw
        if not self._peek("op", ")"):
            args.append(self._or())
            while self._peek("op", ","):
                self.i += 1
                args.append(self._or())
        self._expect(")")
        base, _, minv = up.partition(".")
        if base in ROW_FUNCS and (minv == "" or minv.isdigit()):
            fn, default_min = ROW_FUNCS[base]
            frame = _frame(args, self.index)
            res = fn(frame)
            need = int(minv) if minv else default_min
            return res.where(frame.notna().sum(axis=1) >= need)
        if up in SCALAR:
            try:
                return SCALAR[up](args, self.index)
            except IndexError:
                raise ExprError(f"Too few arguments for {up}")
        raise ExprError(f"Unknown function: {name}")


def evaluate(ds, text, df=None):
    return Evaluator(ds, df).series(text)


def condition(ds, text, df=None):
    """Boolean mask: True where the condition is true (missing counts as false)."""
    s = Evaluator(ds, df).series(text)
    return pd.to_numeric(s, errors="coerce").fillna(0) != 0
