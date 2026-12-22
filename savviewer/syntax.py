"""Command syntax: splitting, parsing helpers, data-transformation commands and
the dispatcher. Every dialog builds syntax and runs it through Engine.run()."""

import re
import traceback
import weakref
from pathlib import Path

import numpy as np
import pandas as pd

from . import expr
from .data import Dataset, Var, num_key, valid_name


class SyntaxError_(Exception):
    pass


# ---------------------------------------------------------------- splitting
def split_commands(text):
    """Split syntax into commands. A command ends with a period at the end of a line
    (outside quotes) or at the end of the text."""
    cmds, buf, q = [], [], None
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if q:
            buf.append(ch)
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
            buf.append(ch)
        elif ch == ".":
            j = i + 1
            while j < n and text[j] in " \t\r":
                j += 1
            if j >= n or text[j] == "\n":
                cmds.append("".join(buf))
                buf = []
                i = j
                continue
            buf.append(ch)
        else:
            buf.append(ch)
        i += 1
    if "".join(buf).strip():
        cmds.append("".join(buf))
    out = []
    for c in cmds:
        c = c.strip()
        if not c or c.startswith("*") or c.upper().startswith("COMMENT"):
            continue
        out.append(re.sub(r"\s+", " ", c))
    return out


def split_outside(text, sep="/"):
    parts, buf, q, depth = [], [], None, 0
    for ch in text:
        if q:
            if ch == q:
                q = None
        elif ch in "'\"":
            q = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def subcommands(body):
    """'VARIABLES=a b /STATISTICS=MEAN' -> [('VARIABLES','a b'), ('STATISTICS','MEAN')]
    The first chunk (before any '/') gets name '' unless it has 'NAME='."""
    out = []
    for k, chunk in enumerate(split_outside(body)):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = SUB_RE.match(chunk)
        if m and (m.group(3) or k > 0):
            rest = ((m.group(2) or "") + " " + m.group(4)).strip()
            out.append((m.group(1).upper(), rest))
        else:
            out.append(("", chunk))
    return out


SUB_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_\-]*)\s*(\([^()]*\))?\s*(=)?\s*(.*)$", re.S)


def sub_dict(body):
    d = {}
    for k, v in subcommands(body):
        d.setdefault(k, []).append(v)
    return d


TOKEN = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|[()=,]|[^\s()=,]+")


def tokens(text):
    return TOKEN.findall(text or "")


def unquote(t):
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        return t[1:-1].replace(t[0] * 2, t[0])
    return t


def is_quoted(t):
    return len(t) >= 2 and t[0] == t[-1] and t[0] in "'\""


def keywords(text):
    return {t.upper() for t in tokens(text) if not is_quoted(t)}


class Stopped(BaseException):
    """The user pressed Stop. Not an Exception, so that "skip what fails" loops do not swallow it."""


def explain(command, e):
    """Error text for the output: our own messages as they are, anything else in plain words."""
    raised_in = traceback.extract_tb(e.__traceback__)[-1].filename if e.__traceback__ else ""
    ours = "savviewer" in Path(raised_in).parts and not re.match(r"could not convert|invalid literal", str(e))
    if isinstance(e, (SyntaxError_, expr.ExprError)) or (isinstance(e, ValueError) and ours and
                                                         not isinstance(e, np.linalg.LinAlgError)):
        text = str(e)
        return text if text.upper().startswith(command.upper() + ":") else f"{command}: {text}"
    if isinstance(e, np.linalg.LinAlgError):
        why = ("some of the chosen variables carry the same information, one of them never changes, or a group has "
               "too few cases. Try leaving out a variable or combining small groups")
    else:
        why = ("this usually means too few valid cases, a variable with only missing values, or one that never "
               "changes. Check the chosen variables with Frequencies or Descriptives")
    return f"{command}: this analysis could not be completed with these data; {why}. [{type(e).__name__}: {e}]"


class Engine:
    def __init__(self, app_ds, output):
        self.get_ds = app_ds            # callable returning the current Dataset
        self.out = output
        self.on_data_change = None
        self.on_new_dataset = None
        self.tick = lambda: None        # called often by long computations; may raise Stopped

    @property
    def ds(self):
        return self.get_ds()

    # ---------------- variable lists ----------------
    def var(self, name):
        real = self.ds.find(name)
        if real is None:
            raise SyntaxError_(f"Unknown variable: {name}")
        return real

    def varlist(self, text_or_tokens, numeric=False):
        toks = tokens(text_or_tokens) if isinstance(text_or_tokens, str) else text_or_tokens
        names, cols = [], self.ds.names
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.upper() == "ALL":
                names += cols
            elif i + 2 < len(toks) and toks[i + 1].upper() == "TO":
                a, b = cols.index(self.var(t)), cols.index(self.var(toks[i + 2]))
                names += cols[a:b + 1]
                i += 2
            elif t in (",",):
                pass
            else:
                names.append(self.var(t))
            i += 1
        if numeric:
            bad = [n for n in names if self.ds.vars[n].type == "string"]
            if bad:
                raise SyntaxError_(f"String variable(s) not allowed here: {', '.join(bad)}")
        return list(dict.fromkeys(names))

    def value(self, tok, col=None):
        if is_quoted(tok):
            return unquote(tok)
        try:
            return float(tok)
        except ValueError:
            raise SyntaxError_(f"Expected a value, found {tok!r}")

    # ---------------- running ----------------
    def run(self, text):
        """Run syntax text. Returns number of errors."""
        errors = 0
        for cmd in split_commands(text):
            handler, rest, name = self.match(cmd)
            if handler is None:
                b = self.out.new_block("Error", cmd + ".")
                b.error(f"Unrecognized command: {cmd.split()[0]}")
                self.out.notify(b)
                errors += 1
                continue
            b = self.out.new_block(name.title(), cmd + ".")
            made_from = None if self.ds is None else (weakref.ref(self.ds), self.ds.version)
            try:
                handler(rest, b)
            except Stopped:
                b.error(f"{name}: stopped before it was finished.")
                self.out.notify(b)
                return errors + 1
            except Exception as e:  # noqa: BLE001 - one failed command must not take the program down
                b.error(explain(name, e))
                errors += 1
            for it in b.items:
                it.data = made_from         # the points of a chart lead back to these data
            self.out.notify(b)
        return errors

    def match(self, cmd):
        words = cmd.split()
        up = [w.upper() for w in words]
        for kw, fn in self.commands():
            kws = kw.split()
            if len(up) < len(kws):
                continue
            ok = all(u == k or (len(u) >= 4 and k.startswith(u)) for u, k in zip(up, kws))
            if ok:
                rest = cmd
                for w in words[:len(kws)]:
                    rest = rest[rest.index(w) + len(w):]
                return fn, rest.strip(), kw
        return None, cmd, ""

    def commands(self):
        from . import stats, stats2, stats3, stats4, stats5, stats6, stats7, stats8, stats9, stats_mv, stats_ts
        procs = {
            "FREQUENCIES": stats.frequencies, "DESCRIPTIVES": stats.descriptives,
            "EXAMINE": stats.examine, "CROSSTABS": stats.crosstabs, "MEANS": stats.means,
            "T-TEST": stats.ttest, "ONEWAY": stats.oneway,
            "CORRELATIONS": stats.correlations, "NONPAR CORR": stats.nonpar_corr,
            "REGRESSION": stats.regression, "LOGISTIC REGRESSION": stats.logistic,
            "RELIABILITY": stats.reliability, "NPAR TESTS": stats.npar_tests,
            "GRAPH": stats.graph,
            "ROC": stats2.roc, "KM": stats2.km, "COXREG": stats2.coxreg,
            "PARTIAL CORR": stats2.partial_corr, "WEIGHTED KAPPA": stats2.weighted_kappa,
            "FACTOR": stats2.factor, "UNIANOVA": stats2.unianova, "GLM": stats_mv.glm,
            "SURVIVAL": stats3.survival, "PPLOT": stats3.pplot, "PLUM": stats3.plum, "NOMREG": stats3.nomreg,
            "GENLIN": stats3.genlin, "MIXED": stats_mv.mixed,
            "ACF": stats_ts.acf, "PACF": stats_ts.pacf, "CCF": stats_ts.ccf, "SEASON": stats_ts.season,
            "EXSMOOTH": stats_ts.exsmooth, "ARIMA": stats_ts.arima,
            "MVA": stats4.mva, "PROBIT": stats4.probit, "WLS": stats4.wls, "2SLS": stats4.tsls,
            "QUANTILE REGRESSION": stats4.quantreg, "RATIO STATISTICS": stats4.ratio,
            "SPCHART": stats4.spchart,
            "META": stats5.meta, "MEDIATE": stats5.mediate,
            "HILOGLINEAR": stats6.hiloglinear, "GENLOG": stats6.genlog,
            "CORRESPONDENCE": stats6.correspondence, "CTABLES": stats6.ctables,
            "NLR": stats7.nlr, "CNLR": stats7.cnlr, "SPECTRA": stats7.spectra, "PROXIMITIES": stats7.proximities,
            "OPTIMAL BINNING": stats7.optimal_binning, "DCOR": stats7.dcor, "VARCOMP": stats8.varcomp,
            "MULTIPLE IMPUTATION": stats8.multiple_imputation, "ROC ANALYSIS": stats9.roc_analysis,
            "QUICK CLUSTER": stats2.quick_cluster, "CLUSTER": stats2.cluster,
            "DISCRIMINANT": stats2.discriminant, "CURVEFIT": stats2.curvefit,
        }
        cmds = [(k, self._proc(fn)) for k, fn in procs.items()]
        cmds += [
            ("COMPUTE", self.c_compute), ("IF", self.c_if), ("RECODE", self.c_recode),
            ("AUTORECODE", self.c_autorecode), ("SORT CASES", self.c_sort), ("WEIGHT", self.c_weight),
            ("SPLIT FILE", self.c_split), ("SELECT IF", self.c_select_if),
            ("FILTER", self.c_filter), ("SAMPLE", self.c_sample),
            ("VARIABLE LABELS", self.c_var_labels), ("VALUE LABELS", self.c_value_labels),
            ("ADD VALUE LABELS", self.c_add_value_labels),
            ("MISSING VALUES", self.c_missing), ("VARIABLE LEVEL", self.c_level),
            ("FORMATS", self.c_formats), ("DELETE VARIABLES", self.c_delete),
            ("RENAME VARIABLES", self.c_rename), ("GET FILE", self.c_get),
            ("SAVE OUTFILE", self.c_save), ("EXECUTE", self.c_noop), ("TITLE", self.c_title),
            ("DATASET", self.c_noop), ("SET", self.c_noop), ("OUTPUT", self.c_noop),
            ("USE", self.c_noop),
            ("RANK", lambda r, b: stats2.rank(self, r, b)), ("RMV", lambda r, b: stats2.rmv(self, r, b)),
            ("CREATE", lambda r, b: stats2.create(self, r, b)), ("POWER", lambda r, b: stats7.power(self, r, b)),
            ("MIPOOL", lambda r, b: stats8.mipool_cmd(self, r, b)),
            ("BOOTSTRAP", lambda r, b: stats5.bootstrap_cmd(self, r, b)),
        ]
        cmds.sort(key=lambda kv: -len(kv[0].split()))
        return cmds

    def _proc(self, fn):
        def run(rest, block):
            if self.ds is None or self.ds.df.empty and not len(self.ds.names):
                raise SyntaxError_("No data loaded")
            boot = getattr(self, "_boot", None)
            mi = getattr(self, "_mi", None)
            if getattr(self, "_mi_pool", False) and mi:
                from . import stats8
                stats8.run_pooled(self, fn, rest, block, mi)
            elif boot is not None:
                self._boot = None
                from . import stats5
                stats5.run_bootstrapped(self, fn, rest, block, boot)
            else:
                fn(self, rest, block)
            if not block.items:
                block.text("Note", "No results: too few valid cases for this analysis. Check the chosen variables "
                           "for missing values.")
            note = self.ds.weight_note()
            if note:
                block.text("Weight", note)
        return run

    def changed(self):
        self.ds.dirty = True
        self.ds.version += 1
        if self.on_data_change:
            self.on_data_change()

    # ---------------- transformations ----------------
    def _target(self, name, series, numeric=True):
        ds = self.ds
        real = ds.find(name)
        if real:
            v = ds.vars[real]
            if v.type == "string":
                ds.df[real] = series.where(series.notna(), ds.df[real]).astype(object)
            else:
                ds.df[real] = pd.to_numeric(series, errors="coerce") if v.type == "numeric" \
                    else series
            return real
        if not valid_name(name):
            raise SyntaxError_(f"Invalid variable name: {name}")
        if pd.api.types.is_datetime64_any_dtype(series):
            var = Var(name, "date", "DATE11")
        elif series.dtype == object and series.map(lambda x: isinstance(x, str)).any():
            width = int(series.dropna().astype(str).str.len().max() or 8)
            var = Var(name, "string", f"A{width}", measure="nominal")
        else:
            series = pd.to_numeric(series, errors="coerce")
            ints = series.dropna().mod(1).eq(0).all()
            var = Var(name, "numeric", f"F8.{0 if ints else 2}", measure="scale")
        ds.add_var(name, series, var)
        return name

    def c_compute(self, rest, b):
        m = re.match(r"^\s*([A-Za-z@#$][\w.@#$]*)\s*=\s*(.+)$", rest, re.S)
        if not m:
            raise SyntaxError_("COMPUTE needs: target = expression")
        s = expr.evaluate(self.ds, m.group(2))
        name = self._target(m.group(1), s)
        b.text("Log", f"{name} computed for {int(s.notna().sum())} of {len(s)} cases.")
        self.changed()

    def c_if(self, rest, b):
        m = re.match(r"^\s*\((.*)\)\s*([A-Za-z@#$][\w.@#$]*)\s*=\s*(.+)$", rest, re.S)
        if not m:
            raise SyntaxError_("IF needs: (condition) target = expression")
        cond = expr.condition(self.ds, m.group(1))
        val = expr.evaluate(self.ds, m.group(3))
        real = self.ds.find(m.group(2))
        base = self.ds.df[real] if real else pd.Series(np.nan, index=self.ds.df.index,
                                                       dtype=val.dtype if val.dtype == object else float)
        name = self._target(m.group(2), base.where(~cond, val))
        b.text("Log", f"{name} set for {int(cond.sum())} cases where the condition is true.")
        self.changed()

    def c_recode(self, rest, b):
        into = None
        m = re.search(r"\bINTO\b(.*)$", rest, re.I | re.S)
        if m:
            into = tokens(m.group(1))
            rest = rest[:m.start()]
        first = rest.find("(")
        if first < 0:
            raise SyntaxError_("RECODE needs value specifications in parentheses")
        # several "vars (specs)" groups separated by '/'
        groups = [g for g in split_outside(rest) if g.strip()]
        jobs = []
        for g in groups:
            p = g.find("(")
            names = self.varlist(g[:p])
            specs = re.findall(r"\(([^()]*)\)", g[p:])
            jobs.append((names, specs))
        all_src = [n for names, _ in jobs for n in names]
        if into and len(into) != len(all_src):
            raise SyntaxError_("INTO must name as many variables as are recoded")
        k = 0
        for names, specs in jobs:
            rules = [self._parse_rule(s) for s in specs]
            for src in names:
                dst = into[k] if into else src
                k += 1
                self._apply_recode(src, dst, rules, into is not None)
        b.text("Log", f"Recoded {', '.join(all_src)}" + (f" into {', '.join(into)}" if into else ""))
        self.changed()

    def _parse_rule(self, spec):
        if "=" not in spec:
            raise SyntaxError_(f"Bad recode specification: ({spec})")
        old, new = spec.rsplit("=", 1)
        new = new.strip()
        nu = new.upper()
        newv = ("COPY",) if nu == "COPY" else (("SYSMIS",) if nu == "SYSMIS"
                                               else ("VAL", self.value(new)))
        conds = []
        olds = tokens(old)
        i = 0
        while i < len(olds):
            t = olds[i].upper()
            if i + 2 < len(olds) and olds[i + 1].upper() == "THRU":
                lo = -np.inf if t in ("LO", "LOWEST") else self.value(olds[i])
                hiu = olds[i + 2].upper()
                hi = np.inf if hiu in ("HI", "HIGHEST") else self.value(olds[i + 2])
                conds.append(("RANGE", lo, hi))
                i += 3
                continue
            if t == ",":
                pass
            elif t == "ELSE":
                conds.append(("ELSE",))
            elif t == "MISSING":
                conds.append(("MISSING",))
            elif t == "SYSMIS":
                conds.append(("SYSMIS",))
            else:
                conds.append(("VAL", self.value(olds[i])))
            i += 1
        return conds, newv

    def _apply_recode(self, src, dst, rules, into):
        ds = self.ds
        raw = ds.df[src]
        miss = ds.missing_mask(src)
        is_str = ds.vars[src].type == "string"
        num = raw if is_str else pd.to_numeric(raw, errors="coerce")
        done = pd.Series(False, index=raw.index)
        out_vals = [r[1][1] for r in rules if r[1][0] == "VAL"]
        str_out = any(isinstance(v, str) for v in out_vals)
        if into:
            result = pd.Series(None if str_out else np.nan, index=raw.index, dtype=object if str_out else float)
        else:
            result = raw.copy()
        for conds, newv in rules:
            mask = pd.Series(False, index=raw.index)
            for c in conds:
                if c[0] == "RANGE":
                    mask |= (num >= c[1]) & (num <= c[2]) & ~miss
                elif c[0] == "VAL":
                    if is_str:
                        mask |= raw.astype(str).str.rstrip() == str(c[1]).rstrip()
                    else:
                        mask |= num == c[1]
                elif c[0] == "ELSE":
                    mask |= pd.Series(True, index=raw.index)
                elif c[0] == "MISSING":
                    mask |= miss
                elif c[0] == "SYSMIS":
                    mask |= raw.isna()
            mask &= ~done
            if newv[0] == "COPY":
                result[mask] = raw[mask]
            elif newv[0] == "SYSMIS":
                result[mask] = np.nan
            else:
                result[mask] = newv[1]
            done |= mask
        if into:
            real = ds.find(dst)
            if real:
                ds.df[real] = result.where(done, ds.df[real])
            else:
                self._target(dst, result)
                ds.vars[dst].measure = "nominal" if str_out or result.nunique() <= 10 else "scale"
        else:
            ds.df[src] = result if is_str else pd.to_numeric(result, errors="coerce")

    def c_autorecode(self, rest, b):
        d = sub_dict("VARIABLES=" + rest if not rest.upper().startswith("VARIABLES") else rest)
        src = self.varlist(d.get("VARIABLES", [""])[0])
        into = tokens(d.get("INTO", [""])[0])
        if len(into) != len(src):
            raise SyntaxError_("AUTORECODE needs /INTO with one new name per variable")
        desc = "DESCENDING" in d
        for s, t in zip(src, into):
            vals = sorted(self.ds.clean(s).dropna().unique(), key=lambda x: (str(type(x)), x),
                          reverse=desc)
            mapping = {v: float(i + 1) for i, v in enumerate(vals)}
            new = self.ds.df[s].map(lambda x: mapping.get(x, np.nan))
            labels = {float(i + 1): str(self.ds.value_label(s, v)) for i, v in enumerate(vals)}
            self._target(t, new)
            self.ds.vars[t].values = labels
            self.ds.vars[t].measure = "nominal"
            self.ds.vars[t].format = "F8.0"
            self.ds.vars[t].label = self.ds.vars[s].label
            rows = [[str(self.ds.format_value(s, v)), f"{i + 1}", labels[float(i + 1)]]
                    for i, v in enumerate(vals)]
            b.table(f"{s} into {t}", ["Old Value", "New Value", "Value Label"], rows)
        self.changed()

    def c_sort(self, rest, b):
        body = re.sub(r"^\s*BY\s+", "", rest, flags=re.I)
        cols, asc = [], []
        for m in re.finditer(r"([^\s()]+(?:\s+TO\s+[^\s()]+)?)\s*(?:\((A|D)\))?", body, re.I):
            names = self.varlist(m.group(1))
            cols += names
            asc += [(m.group(2) or "A").upper() == "A"] * len(names)
        if not cols:
            raise SyntaxError_("SORT CASES needs BY variables")
        self.ds.df = self.ds.df.sort_values(cols, ascending=asc, kind="stable",
                                            na_position="first").reset_index(drop=True)
        b.text("Log", "Cases sorted by " + ", ".join(
            f"{c} ({'ascending' if a else 'descending'})" for c, a in zip(cols, asc)))
        self.changed()

    def c_split(self, rest, b):
        up = rest.upper().strip()
        if up.startswith("OFF"):
            self.ds.split = []
            b.text("Log", "Split file is off.")
        else:
            mode = "SEPARATE" if up.startswith("SEPARATE") else "LAYERED"
            body = re.sub(r"^(LAYERED|SEPARATE)\s*", "", rest.strip(), flags=re.I)
            body = re.sub(r"^BY\s+", "", body, flags=re.I)
            self.ds.split = self.varlist(body)
            self.ds.split_mode = mode
            b.text("Log", f"Split file ({mode.lower()}) by {', '.join(self.ds.split)}. "
                          "Cases should be sorted by these variables.")
        self.changed()

    def c_select_if(self, rest, b):
        cond = rest.strip()
        if cond.startswith("(") and cond.endswith(")"):
            cond = cond[1:-1]
        mask = expr.condition(self.ds, cond)
        before = len(self.ds.df)
        self.ds.df = self.ds.df.loc[mask].reset_index(drop=True)
        b.text("Log", f"{before - len(self.ds.df)} unselected cases deleted; "
                      f"{len(self.ds.df)} remain.")
        self.changed()

    def c_filter(self, rest, b):
        up = rest.upper().strip()
        if up.startswith("OFF"):
            self.ds.filter_var = None
            b.text("Log", "Filter is off; all cases are used.")
        else:
            name = self.var(re.sub(r"^BY\s+", "", rest.strip(), flags=re.I).split()[0])
            self.ds.filter_var = name
            n = int(self.ds.active_mask().sum())
            b.text("Log", f"Filter by {name}: {n} of {len(self.ds.df)} cases selected.")
        self.changed()

    def c_weight(self, rest, b):
        up = rest.upper().strip()
        if up.startswith("OFF"):
            self.ds.weight_var = None
            b.text("Log", "Weighting is off.")
        else:
            name = self.var(re.sub(r"^BY\s+", "", rest.strip(), flags=re.I).split()[0])
            if self.ds.vars[name].type != "numeric":
                raise SyntaxError_("The weight variable must be numeric")
            self.ds.weight_var = name
            w = self.ds.case_weights()
            b.text("Log", f"Cases weighted by {name}: total weight {w.sum():,.2f} "
                          f"({int((w == 0).sum())} cases with zero, negative or missing weight are excluded).")
        self.changed()

    def c_sample(self, rest, b):
        t = tokens(rest)
        n = len(self.ds.df)
        if len(t) >= 3 and t[1].upper() == "FROM":
            k, first = int(float(t[0])), int(float(t[2]))
            idx = np.random.choice(min(first, n), size=min(k, min(first, n)), replace=False)
        else:
            p = float(t[0])
            idx = np.where(np.random.uniform(size=n) < p)[0]
        self.ds.df = self.ds.df.iloc[np.sort(idx)].reset_index(drop=True)
        b.text("Log", f"Random sample kept {len(self.ds.df)} of {n} cases.")
        self.changed()

    def c_var_labels(self, rest, b):
        for chunk in split_outside(rest):
            t = tokens(chunk)
            i = 0
            while i < len(t) - 1:
                self.ds.vars[self.var(t[i])].label = unquote(t[i + 1])
                i += 2
        self.changed()

    def _value_label_groups(self, rest):
        for chunk in split_outside(rest):
            t = tokens(chunk)
            names, i = [], 0
            while i < len(t) and not is_quoted(t[i]) and not _isnumtok(t[i]):
                if i + 2 < len(t) and t[i + 1].upper() == "TO":
                    names += self.varlist(t[i:i + 3])
                    i += 3
                else:
                    names.append(self.var(t[i]))
                    i += 1
            pairs = {}
            while i + 1 < len(t):
                pairs[self.value(t[i])] = unquote(t[i + 1])
                i += 2
            yield names, pairs

    def c_value_labels(self, rest, b, add=False):
        for names, pairs in self._value_label_groups(rest):
            for n in names:
                v = self.ds.vars[n]
                conv = {(k if v.type == "string" else num_key(k)): lab for k, lab in pairs.items()}
                v.values = {**v.values, **conv} if add else conv
        self.changed()

    def c_add_value_labels(self, rest, b):
        self.c_value_labels(rest, b, add=True)

    def c_missing(self, rest, b):
        for chunk in split_outside(rest):
            m = re.match(r"^(.*?)\((.*)\)\s*$", chunk.strip(), re.S)
            if not m:
                continue
            names = self.varlist(m.group(1))
            spec = tokens(m.group(2))
            ranges, i = [], 0
            while i < len(spec):
                t = spec[i]
                if t == ",":
                    i += 1
                    continue
                if i + 2 < len(spec) and spec[i + 1].upper() == "THRU":
                    lo = -1e300 if t.upper() in ("LO", "LOWEST") else self.value(t)
                    hi = 1e300 if spec[i + 2].upper() in ("HI", "HIGHEST") else self.value(spec[i + 2])
                    ranges.append({"lo": lo, "hi": hi})
                    i += 3
                    continue
                val = self.value(t)
                ranges.append({"lo": val, "hi": val})
                i += 1
            for n in names:
                self.ds.vars[n].missing = ranges
        self.changed()

    def c_level(self, rest, b):
        for chunk in split_outside(rest):
            for m in re.finditer(r"(.*?)\((NOMINAL|ORDINAL|SCALE)\)", chunk, re.I):
                for n in self.varlist(m.group(1)):
                    self.ds.vars[n].measure = m.group(2).lower()
        self.changed()

    def c_formats(self, rest, b):
        for chunk in split_outside(rest):
            for m in re.finditer(r"(.*?)\(([A-Za-z]+\d+(?:\.\d+)?)\)", chunk):
                for n in self.varlist(m.group(1)):
                    self.ds.vars[n].format = m.group(2).upper()
        self.changed()

    def c_delete(self, rest, b):
        for n in self.varlist(rest):
            self.ds.delete_var(n)
        self.changed()

    def c_rename(self, rest, b):
        for m in re.finditer(r"\(?\s*([\w.@#$]+)\s*=\s*([\w.@#$]+)\s*\)?", rest):
            self.ds.rename_var(self.var(m.group(1)), m.group(2))
        self.changed()

    def c_get(self, rest, b):
        m = re.search(r"FILE\s*=\s*('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")", rest, re.I) or \
            re.search(r"=\s*('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")", rest)
        path = unquote(m.group(1)) if m else unquote(rest.strip())
        ds = Dataset.open(path)
        if self.on_new_dataset:
            self.on_new_dataset(ds)
        b.text("Log", f"Opened {path}: {len(ds.df)} cases, {len(ds.names)} variables.")

    def c_save(self, rest, b):
        m = re.search(r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")", rest)
        if not m:
            raise SyntaxError_("SAVE OUTFILE needs a quoted file name")
        self.ds.save(unquote(m.group(1)))
        b.text("Log", f"Saved {unquote(m.group(1))}")

    def c_title(self, rest, b):
        b.name = unquote(rest.strip()) or "Title"

    def c_noop(self, rest, b):
        pass


def _isnumtok(t):
    try:
        float(t)
        return True
    except ValueError:
        return False


def q(s):
    """Quote a string for syntax."""
    return "'" + str(s).replace("'", "''") + "'"


def fmt_val(v):
    if isinstance(v, str):
        return q(v)
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return repr(v) if isinstance(v, float) else str(v)
