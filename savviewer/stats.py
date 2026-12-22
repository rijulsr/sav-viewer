"""Statistical procedures. Each takes (engine, command-body, output-block) and adds
tables / charts to the block. All respect filter, split file and
user-missing values."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import stats as st

from .syntax import SyntaxError_, keywords, sub_dict, subcommands, tokens, unquote
from .data import exp as safe_exp


# ---------------------------------------------------------------- formatting
def f(x, d=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "" if x is None else str(x)
    if math.isnan(x):
        return ""
    if math.isinf(x):
        return "∞" if x > 0 else "-∞"
    if abs(x) >= 1e15:  # runaway estimates: 1.234e+80 rather than 80 digits
        return f"{x:.3e}"
    return f"{x:.{d}f}"


def fi(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return ""
    return "" if math.isnan(x) else str(int(round(x)))


def fp(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    if math.isnan(p):
        return ""
    return "<.001" if p < 0.001 else f"{p:.3f}"


def pct(x):
    return f(x, 1)


def T(title, desc):
    return f"{title} — {desc}" if desc else title


def first(d, *keys, default=""):
    for k in keys:
        if k in d:
            return d[k][0]
    return default


def conf_level(d, default=0.95):
    m = re.search(r"\bCI(?:N|LEVEL)?\s*(?:\(\s*|=\s*)([\d.]+)", " ".join(d.get("CRITERIA", []) + d.get("PRINT", [])
                                                                       + d.get("STATISTICS", [])), re.I)
    if not m:
        return default
    v = float(m.group(1))
    return v / 100 if v > 1 else v


def split_by(text):
    """'a b BY c d' -> ([a, b], [c, d])"""
    t = tokens(text)
    ups = [x.upper() for x in t]
    if "BY" in ups:
        i = ups.index("BY")
        return t[:i], t[i + 1:]
    return t, []


def group_spec(eng, text):
    """'g(1 2)' or "g('a' 'b')" or 'g(5)' -> (var, values)"""
    m = re.match(r"^\s*(\S+?)\s*\((.*)\)\s*$", text)
    if not m:
        return eng.var(text.strip()), None
    var = eng.var(m.group(1))
    vals = [eng.value(t) for t in tokens(m.group(2)) if t != ","]
    return var, vals


def levels(ds, col, df):
    s = ds.clean(col, df).dropna()
    try:
        return sorted(s.unique())
    except TypeError:
        return list(s.unique())


def describe(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    out = {"N": n}
    if n == 0:
        return out
    sd = x.std(ddof=1) if n > 1 else float("nan")
    vc = pd.Series(x).value_counts()
    modes = sorted(vc[vc == vc.max()].index)
    out.update(MEAN=x.mean(), STDDEV=sd, VARIANCE=sd ** 2, SEMEAN=sd / math.sqrt(n),
               MEDIAN=float(np.median(x)), MINIMUM=x.min(), MAXIMUM=x.max(),
               RANGE=x.max() - x.min(), SUM=x.sum(), MODE=modes[0], MULTIMODE=len(modes) > 1)
    if n > 2 and sd > 0:
        out["SKEWNESS"] = st.skew(x, bias=False)
        out["SESKEW"] = math.sqrt(6 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3)))
    if n > 3 and sd > 0:
        out["KURTOSIS"] = st.kurtosis(x, bias=False)
        out["SEKURT"] = 2 * out["SESKEW"] * math.sqrt((n * n - 1) / ((n - 3) * (n + 5)))
    return out


def percentile(x, p):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.percentile(x, p, method="weibull"))


def lilliefors(x):
    """Kolmogorov-Smirnov normality test with mean/SD estimated from the data and the
    Lilliefors significance correction (Dallal-Wilkinson approximation).
    Significance above .200 is reported as .200, a lower bound."""
    x = np.sort(np.asarray(x, dtype=float))
    x = x[~np.isnan(x)]
    n = len(x)
    out = {"n": n, "D": float("nan"), "pos": float("nan"), "neg": float("nan"),
           "p": float("nan"), "lower": False, "mean": float("nan"), "sd": float("nan")}
    if n < 3:
        return out
    sd = x.std(ddof=1)
    out.update(mean=x.mean(), sd=sd)
    if sd == 0:
        return out
    z = st.norm.cdf((x - x.mean()) / sd)
    i = np.arange(1, n + 1)
    dplus = float(np.max(i / n - z))
    dminus = float(np.max(z - (i - 1) / n))
    D = max(dplus, dminus)
    dd, nn = (D, n) if n <= 100 else (D * (n / 100) ** 0.49, 100)
    p = safe_exp(-7.01256 * dd ** 2 * (nn + 2.78019) + 2.99587 * dd * math.sqrt(nn + 2.78019)
                 - 0.122119 + 0.974598 / math.sqrt(nn) + 1.67997 / nn)
    lower = p > 0.2
    out.update(D=D, pos=dplus, neg=-dminus, p=0.2 if lower else p, lower=lower)
    return out


def tcrit(conf, df):
    return st.t.ppf(1 - (1 - conf) / 2, df)


STAT_NAMES = [("MEAN", "Mean"), ("SEMEAN", "Std. Error of Mean"), ("MEDIAN", "Median"),
              ("MODE", "Mode"), ("STDDEV", "Std. Deviation"), ("VARIANCE", "Variance"),
              ("SKEWNESS", "Skewness"), ("SESKEW", "Std. Error of Skewness"),
              ("KURTOSIS", "Kurtosis"), ("SEKURT", "Std. Error of Kurtosis"),
              ("RANGE", "Range"), ("MINIMUM", "Minimum"), ("MAXIMUM", "Maximum"),
              ("SUM", "Sum")]
STAT_ALIASES = {"MIN": "MINIMUM", "MAX": "MAXIMUM", "STD": "STDDEV", "VAR": "VARIANCE",
                "SE": "SEMEAN", "SKEW": "SKEWNESS", "KURT": "KURTOSIS"}


def stat_keys(text, default):
    kw = {STAT_ALIASES.get(k, k) for k in keywords(text)}
    if not kw or "DEFAULT" in kw:
        kw |= set(default)
    if "ALL" in kw:
        kw |= {k for k, _ in STAT_NAMES}
    if "SKEWNESS" in kw:
        kw.add("SESKEW")
    if "KURTOSIS" in kw:
        kw.add("SEKURT")
    return kw


# ---------------------------------------------------------------- FREQUENCIES
def frequencies(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    names = eng.varlist(first(d, "VARIABLES", ""))
    if not names:
        raise SyntaxError_("No variables specified")
    st_text = " ".join(d.get("STATISTICS", []))
    keys = stat_keys(st_text, []) if "STATISTICS" in d else set()
    if "STATISTICS" in d and not st_text.strip():
        keys = {"MEAN", "STDDEV", "MINIMUM", "MAXIMUM"}
    pcts = [float(t) for t in tokens(" ".join(d.get("PERCENTILES", []))) if t not in ",="]
    for nt in d.get("NTILES", []):
        k = int(float(tokens(nt)[0]))
        pcts += [100 * i / k for i in range(1, k)]
    pcts = sorted(set(pcts))
    notable = "NOTABLE" in keywords(" ".join(d.get("FORMAT", [])))

    for desc, g in ds.groups():
        cols = ["", ""] + [ds.var_label(n) for n in names]
        rows = [["N", "Valid"], ["", "Missing"]]
        descs = {}
        for n in names:
            m = ds.missing_mask(n, g)
            rows[0].append(fi((~m).sum()))
            rows[1].append(fi(m.sum()))
            if ds.vars[n].type == "numeric":
                descs[n] = describe(ds.numeric(n, g))
        foot = []
        for key, label in STAT_NAMES:
            if key not in keys:
                continue
            row = [label, ""]
            for n in names:
                v = descs.get(n, {}).get(key, float("nan"))
                if key == "MODE" and descs.get(n, {}).get("MULTIMODE"):
                    row.append(f(v, 3) + "ᵃ")
                    foot = ["a. Multiple modes exist. The smallest value is shown."]
                else:
                    row.append(f(v, 3) if key not in ("N",) else fi(v))
            rows.append(row)
        for i, p in enumerate(pcts):
            row = ["Percentiles" if i == 0 else "", f"{p:g}"]
            for n in names:
                row.append(f(percentile(ds.numeric(n, g), p), 3)
                           if ds.vars[n].type == "numeric" else "")
            rows.append(row)
        b.table(T("Statistics", desc), cols, rows, foot, stub=2)

        for n in names:
            raw = g[n]
            miss = ds.missing_mask(n, g)
            valid = raw[~miss]
            N, nv = len(raw), len(valid)
            counts = valid.value_counts()
            try:
                counts = counts.sort_index()
            except TypeError:
                pass
            if not notable:
                rows, cum = [], 0
                for i, (val, cnt) in enumerate(counts.items()):
                    cum += cnt
                    rows.append(["Valid" if i == 0 else "", ds.value_label(n, val), fi(cnt),
                                 pct(100 * cnt / N), pct(100 * cnt / nv), pct(100 * cum / nv)])
                if nv:
                    rows.append(["" if rows else "Valid", "Total", fi(nv), pct(100 * nv / N),
                                 "100.0", ""])
                if N > nv:
                    um = raw[miss & raw.notna()].value_counts()
                    k = 0
                    for val, cnt in um.items():
                        rows.append(["Missing" if k == 0 else "", ds.value_label(n, val),
                                     fi(cnt), pct(100 * cnt / N), "", ""])
                        k += 1
                    sysm = int(raw.isna().sum())
                    if sysm:
                        rows.append(["Missing" if k == 0 else "", "System", fi(sysm),
                                     pct(100 * sysm / N), "", ""])
                        k += 1
                    if k > 1:
                        rows.append(["", "Total", fi(N - nv), pct(100 * (N - nv) / N), "", ""])
                rows.append(["Total", "", fi(N), "100.0", "", ""])
                b.table(T(ds.var_label(n), desc),
                        ["", "", "Frequency", "Percent", "Valid Percent", "Cumulative Percent"],
                        rows, stub=2)
            cats = [ds.value_label(n, v) for v in counts.index]
            lab = ds.var_label(n)
            if "BARCHART" in d:
                usepct = "PERCENT" in keywords(" ".join(d["BARCHART"]))
                vals = [100 * c / nv for c in counts] if usepct else list(counts.values)
                b.chart({"type": "bar", "cats": cats,
                         "series": [("Percent" if usepct else "Frequency", vals)],
                         "title": T(lab, desc), "xlabel": lab,
                         "ylabel": "Percent" if usepct else "Frequency"})
            if "PIECHART" in d:
                b.chart({"type": "pie", "cats": cats, "series": [("", list(counts.values))],
                         "title": T(lab, desc)})
            if "HISTOGRAM" in d and ds.vars[n].type == "numeric":
                b.chart({"type": "hist", "values": ds.numeric(n, g).dropna().tolist(),
                         "normal": "NORMAL" in keywords(" ".join(d["HISTOGRAM"])),
                         "title": T(lab, desc), "xlabel": lab})


# ---------------------------------------------------------------- DESCRIPTIVES
def descriptives(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    names = eng.varlist(first(d, "VARIABLES", ""), numeric=True)
    keys = stat_keys(" ".join(d.get("STATISTICS", [])), ["MEAN", "STDDEV", "MINIMUM", "MAXIMUM"])
    order = [k for k in ("MINIMUM", "MAXIMUM", "RANGE", "SUM", "MEAN", "SEMEAN", "STDDEV",
                         "VARIANCE", "SKEWNESS", "SESKEW", "KURTOSIS", "SEKURT") if k in keys]
    label = dict(STAT_NAMES)
    for desc, g in ds.groups():
        rows = []
        for n in names:
            x = describe(ds.numeric(n, g))
            rows.append([ds.var_label(n), fi(x["N"])] +
                        [f(x.get(k, float("nan")), 3 if k not in ("MINIMUM", "MAXIMUM", "SUM", "RANGE")
                           else (ds.vars[n].decimals or 0) + 2) for k in order])
        listwise = pd.concat([ds.numeric(n, g) for n in names], axis=1).dropna()
        rows.append(["Valid N (listwise)", fi(len(listwise))] + [""] * len(order))
        b.table(T("Descriptive Statistics", desc), ["", "N"] + [label[k] for k in order], rows)
    if "SAVE" in d:
        made = []
        act = ds.active_mask()
        for n in names:
            x = ds.numeric(n)
            w = ds.case_weights()[act & x.notna()]
            xv = x[act & x.notna()]
            mu = np.average(xv, weights=w) if w.sum() else float("nan")
            sd = math.sqrt(np.sum(w * (xv - mu) ** 2) / (w.sum() - 1)) if w.sum() > 1 else float("nan")
            z = "Z" + n[:62]
            i = 1
            while ds.find(z):
                i += 1
                z = f"Z{n[:58]}_{i}"
            from .data import Var
            ds.add_var(z, ((x - mu) / sd).where(act),
                       Var(z, "numeric", "F11.5", f"Zscore: {ds.vars[n].label or n}", measure="scale"))
            made.append(z)
        b.text("Log", "Standardized values saved as " + ", ".join(made))
        eng.changed()


# ---------------------------------------------------------------- EXAMINE
def examine(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    deps, facs = split_by(first(d, "VARIABLES", ""))
    deps = eng.varlist(deps, numeric=True)
    facs = eng.varlist(facs) if facs else []
    plots = keywords(" ".join(d.get("PLOT", ["BOXPLOT"])))
    stx = keywords(" ".join(d.get("STATISTICS", ["DESCRIPTIVES"])))
    conf = conf_level(d)
    show_desc = "NONE" not in stx
    fac = facs[0] if facs else None
    for desc, g in ds.groups():
        cps, drows, nrows, lower = [], [], [], False
        for dep in deps:
            lab = ds.var_label(dep)
            if fac:
                parts = [(ds.value_label(fac, lv), g.loc[ds.clean(fac, g) == lv]) for lv in levels(ds, fac, g)]
            else:
                parts = [("", g)]
            box_groups, box_cases = [], []
            for k, (lvname, sub) in enumerate(parts):
                x = ds.numeric(dep, sub)
                N, nv = len(x), int(x.notna().sum())
                stub = [lab if k == 0 else ""] + ([lvname] if fac else [])
                cps.append(stub + [fi(nv), pct(100 * nv / N) + "%" if N else "", fi(N - nv),
                                   pct(100 * (N - nv) / N) + "%" if N else "", fi(N), "100.0%"])
                xs = x.dropna().to_numpy()
                box_groups.append((lvname or lab, xs.tolist()))
                box_cases.append(case_numbers(sub.loc[x.notna()]))
                if show_desc:
                    s = describe(xs)
                    if nv:
                        tc = tcrit(conf, nv - 1) if nv > 1 else float("nan")
                        dd = (ds.vars[dep].decimals or 0) + 2
                        items = [
                            ("Mean", f(s["MEAN"], dd), f(s["SEMEAN"], dd + 1)),
                            (f"{conf * 100:g}% Confidence Interval for Mean — Lower Bound",
                             f(s["MEAN"] - tc * s["SEMEAN"], dd), ""),
                            ("— Upper Bound", f(s["MEAN"] + tc * s["SEMEAN"], dd), ""),
                            ("5% Trimmed Mean", f(st.trim_mean(xs, 0.05), dd), ""),
                            ("Median", f(s["MEDIAN"], dd), ""),
                            ("Variance", f(s["VARIANCE"], 3), ""),
                            ("Std. Deviation", f(s["STDDEV"], dd + 1), ""),
                            ("Minimum", f(s["MINIMUM"], dd - 2), ""),
                            ("Maximum", f(s["MAXIMUM"], dd - 2), ""),
                            ("Range", f(s["RANGE"], dd - 2), ""),
                            ("Interquartile Range", f(percentile(xs, 75) - percentile(xs, 25), dd), ""),
                            ("Skewness", f(s.get("SKEWNESS"), 3), f(s.get("SESKEW"), 3)),
                            ("Kurtosis", f(s.get("KURTOSIS"), 3), f(s.get("SEKURT"), 3)),
                        ]
                        for j, (nm, v1, v2) in enumerate(items):
                            drows.append(([lab if (k == 0 and j == 0) else ""] +
                                          ([lvname if j == 0 else ""] if fac else []) + [nm, v1, v2]))
                if "NPPLOT" in plots and nv >= 3:
                    w, p = st.shapiro(xs)
                    ks = lilliefors(xs)
                    lower |= ks["lower"]
                    nrows.append(stub + [f(ks["D"], 3), fi(nv), fp(ks["p"]) + ("*" if ks["lower"] else ""),
                                         f(w, 3), fi(nv), fp(p)])
                    b_title = T(f"Normal Q-Q Plot of {lab}" + (f" ({lvname})" if fac else ""), desc)
                    b.chart({"type": "qq", "values": xs.tolist(), "title": b_title,
                             "xlabel": "Observed Value", "ylabel": "Expected Normal"})
                if "HISTOGRAM" in plots and nv:
                    b.chart({"type": "hist", "values": xs.tolist(), "normal": False,
                             "title": T(f"Histogram of {lab}" + (f" ({lvname})" if fac else ""), desc),
                             "xlabel": lab})
            if "BOXPLOT" in plots:
                b.chart({"type": "box", "groups": box_groups, "cases": box_cases, "title": T(lab, desc),
                         "xlabel": ds.var_label(fac) if fac else "", "ylabel": lab})
        fstub = [ds.var_label(fac)] if fac else []
        b.table(T("Case Processing Summary", desc),
                [""] + fstub + ["Valid N", "Valid %", "Missing N", "Missing %", "Total N", "Total %"],
                cps, stub=1 + len(fstub))
        if show_desc and drows:
            b.table(T("Descriptives", desc), [""] + fstub + ["", "Statistic", "Std. Error"], drows,
                    stub=2 + len(fstub))
        if nrows:
            b.table(T("Tests of Normality", desc),
                    [""] + fstub + ["Kolmogorov-Smirnov(a) Statistic", "df", "Sig.",
                                    "Shapiro-Wilk Statistic", "df", "Sig."], nrows,
                    ["a. Significance with the Lilliefors correction."] +
                    (["*. Lower bound: the true significance is at least this value."] if lower else []),
                    stub=1 + len(fstub))
    # move tables before charts
    b.items.sort(key=lambda it: 0 if it.kind == "table" else 1)


# ---------------------------------------------------------------- CROSSTABS
def crosstabs(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    tab = first(d, "TABLES", "")
    rvars, cvars = split_by(tab)
    if not cvars:
        raise SyntaxError_("CROSSTABS needs /TABLES=rowvars BY colvars")
    rvars, cvars = eng.varlist(rvars), eng.varlist(cvars)
    cells = keywords(" ".join(d.get("CELLS", ["COUNT"])))
    if "ALL" in cells:
        cells = {"COUNT", "EXPECTED", "ROW", "COLUMN", "TOTAL"}
    sts = keywords(" ".join(d.get("STATISTICS", [])))
    for r, c in itertools.product(rvars, cvars):
        rl, cl = ds.var_label(r), ds.var_label(c)
        for desc, g in ds.groups():
            rv, cv = ds.clean(r, g), ds.clean(c, g)
            ok = rv.notna() & cv.notna()
            N_all, N = len(g), int(ok.sum())
            b.table(T("Case Processing Summary", desc),
                    ["", "Valid N", "Valid %", "Missing N", "Missing %", "Total N", "Total %"],
                    [[f"{rl} * {cl}", fi(N), pct(100 * N / N_all) + "%" if N_all else "",
                      fi(N_all - N), pct(100 * (N_all - N) / N_all) + "%" if N_all else "",
                      fi(N_all), "100.0%"]])
            if N == 0:
                b.text("Warning", "No valid cases.")
                continue
            ct = pd.crosstab(rv[ok], cv[ok])
            obs = ct.to_numpy(dtype=float)
            rs, cs = obs.sum(1), obs.sum(0)
            exp = np.outer(rs, cs) / N
            order = [k for k in ("COUNT", "EXPECTED", "ROW", "COLUMN", "TOTAL") if k in cells] or ["COUNT"]
            names = {"COUNT": "Count", "EXPECTED": "Expected Count", "ROW": f"% within {rl}",
                     "COLUMN": f"% within {cl}", "TOTAL": "% of Total"}

            def cell(k, o, e, rt, ctot):
                if k == "COUNT":
                    return fi(o)
                if k == "EXPECTED":
                    return f(e, 1)
                if k == "ROW":
                    return pct(100 * o / rt) + "%" if rt else ""
                if k == "COLUMN":
                    return pct(100 * o / ctot) + "%" if ctot else ""
                return pct(100 * o / N) + "%"

            rows = []
            for i, rvv in enumerate(ct.index):
                for j, k in enumerate(order):
                    rows.append([ds.value_label(r, rvv) if j == 0 else "", names[k]] +
                                [cell(k, obs[i, jj], exp[i, jj], rs[i], cs[jj]) for jj in range(len(cs))] +
                                [cell(k, rs[i], rs[i], rs[i], N)])
            for j, k in enumerate(order):
                rows.append(["Total" if j == 0 else "", names[k]] +
                            [cell(k, cs[jj], cs[jj], N, cs[jj]) for jj in range(len(cs))] +
                            [cell(k, N, N, N, N)])
            b.table(T(f"{rl} * {cl} Crosstabulation", desc),
                    [rl, ""] + [ds.value_label(c, v) for v in ct.columns] + ["Total"], rows, stub=2)

            if "CHISQ" in sts or "PHI" in sts or "CC" in sts:
                if obs.shape[0] < 2 or obs.shape[1] < 2:
                    b.text("Chi-Square Tests", "No statistics are computed because one variable is a constant.")
                    continue
                chi, p, dof, _ = st.chi2_contingency(obs, correction=False)
            if "CHISQ" in sts:
                rows = [["Pearson Chi-Square", f(chi, 3), fi(dof), fp(p), "", ""]]
                if obs.shape == (2, 2):
                    chic, pc, _, _ = st.chi2_contingency(obs, correction=True)
                    rows.append(["Continuity Correction", f(chic, 3), "1", fp(pc), "", ""])
                with np.errstate(divide="ignore", invalid="ignore"):
                    lr, plr, _, _ = st.chi2_contingency(obs, correction=False, lambda_="log-likelihood")
                rows.append(["Likelihood Ratio", f(lr, 3), fi(dof), fp(plr), "", ""])
                if obs.shape == (2, 2):
                    _, pf2 = st.fisher_exact(obs)
                    pf1 = min(st.fisher_exact(obs, alternative="less")[1],
                              st.fisher_exact(obs, alternative="greater")[1])
                    rows.append(["Fisher's Exact Test", "", "", "", fp(pf2), fp(pf1)])
                rsc = _scores(ds, r, ct.index)
                csc = _scores(ds, c, ct.columns)
                rr = np.repeat(rsc, obs.shape[1])
                cc = np.tile(csc, obs.shape[0])
                w = obs.ravel()
                mr, mc = np.average(rr, weights=w), np.average(cc, weights=w)
                cov = np.sum(w * (rr - mr) * (cc - mc))
                den = math.sqrt(np.sum(w * (rr - mr) ** 2) * np.sum(w * (cc - mc) ** 2))
                if den > 0:
                    ll = (N - 1) * (cov / den) ** 2
                    rows.append(["Linear-by-Linear Association", f(ll, 3), "1", fp(st.chi2.sf(ll, 1)), "", ""])
                rows.append(["N of Valid Cases", fi(N), "", "", "", ""])
                small = int((exp < 5).sum())
                b.table(T("Chi-Square Tests", desc),
                        ["", "Value", "df", "Asymptotic Significance (2-sided)",
                         "Exact Sig. (2-sided)", "Exact Sig. (1-sided)"], rows,
                        [f"a. {small} cells ({100 * small / exp.size:.1f}%) have expected count "
                         f"less than 5. The minimum expected count is {exp.min():.2f}."])
            if "PHI" in sts or "CC" in sts:
                rows = []
                if "PHI" in sts:
                    phi = math.sqrt(chi / N)
                    if obs.shape == (2, 2):
                        a_, b_, c_, d_ = obs.ravel()
                        den = math.sqrt(np.prod(rs) * np.prod(cs))
                        phi = (a_ * d_ - b_ * c_) / den if den else phi
                    v = math.sqrt(chi / (N * (min(obs.shape) - 1)))
                    rows += [["Nominal by Nominal", "Phi", f(phi, 3), fp(p)],
                             ["", "Cramer's V", f(v, 3), fp(p)]]
                if "CC" in sts:
                    rows.append(["" if rows else "Nominal by Nominal", "Contingency Coefficient",
                                 f(math.sqrt(chi / (chi + N)), 3), fp(p)])
                rows.append(["N of Valid Cases", "", fi(N), ""])
                b.table(T("Symmetric Measures", desc), ["", "", "Value", "Approximate Significance"],
                        rows, stub=2)
            if sts & {"GAMMA", "BTAU", "CTAU", "D", "CORR", "KAPPA", "MCNEMAR", "RISK", "ETA"}:
                from .stats2 import crosstab_extras
                crosstab_extras(ds, r, c, ct, obs, sts, desc, b)
            if "BARCHART" in d:
                b.chart({"type": "bar", "cats": [ds.value_label(r, v) for v in ct.index],
                         "series": [(ds.value_label(c, v), obs[:, j].tolist())
                                    for j, v in enumerate(ct.columns)],
                         "legend_title": cl, "title": T(f"{rl} by {cl}", desc),
                         "xlabel": rl, "ylabel": "Count"})


def _scores(ds, col, vals):
    try:
        return np.array([float(v) for v in vals])
    except (TypeError, ValueError):
        return np.arange(1, len(vals) + 1, dtype=float)


# ---------------------------------------------------------------- MEANS
MEANS_CELLS = [("MEAN", "Mean"), ("COUNT", "N"), ("STDDEV", "Std. Deviation"),
               ("MEDIAN", "Median"), ("SEMEAN", "Std. Error of Mean"), ("MIN", "Minimum"),
               ("MAX", "Maximum"), ("RANGE", "Range"), ("SUM", "Sum"), ("VARIANCE", "Variance")]


def means(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    deps, indeps = split_by(first(d, "TABLES", ""))
    deps = eng.varlist(deps, numeric=True)
    indeps = eng.varlist(indeps) if indeps else []
    cells = keywords(" ".join(d.get("CELLS", ["MEAN COUNT STDDEV"])))
    order = [(k, l) for k, l in MEANS_CELLS if k in cells or (k in ("MIN", "MAX") and
                                                             {"MINIMUM", "MAXIMUM"} & cells)]
    want_anova = "ANOVA" in keywords(" ".join(d.get("STATISTICS", [])))

    def cellvals(x):
        s = describe(x)
        m = {"MEAN": s.get("MEAN"), "COUNT": s["N"], "STDDEV": s.get("STDDEV"),
             "MEDIAN": s.get("MEDIAN"), "SEMEAN": s.get("SEMEAN"), "MIN": s.get("MINIMUM"),
             "MAX": s.get("MAXIMUM"), "RANGE": s.get("RANGE"), "SUM": s.get("SUM"),
             "VARIANCE": s.get("VARIANCE")}
        return [fi(m[k]) if k == "COUNT" else f(m[k], 3) for k, _ in order]

    for desc, g in ds.groups():
        for dep in deps:
            for ind in (indeps or [None]):
                rows = []
                y = ds.numeric(dep, g)
                if ind:
                    gv = ds.clean(ind, g)
                    ok = y.notna() & gv.notna()
                    for lv in levels(ds, ind, g):
                        rows.append([ds.value_label(ind, lv)] + cellvals(y[ok & (gv == lv)]))
                    rows.append(["Total"] + cellvals(y[ok]))
                else:
                    rows.append(["Total"] + cellvals(y))
                title = f"Report: {ds.var_label(dep)}" + (f" by {ds.var_label(ind)}" if ind else "")
                b.table(T(title, desc), [ds.var_label(ind) if ind else ""] + [l for _, l in order], rows)
                if want_anova and ind:
                    samples = [y[ok & (gv == lv)].to_numpy() for lv in levels(ds, ind, g)]
                    _anova_table(b, T(f"ANOVA Table: {ds.var_label(dep)} * {ds.var_label(ind)}", desc),
                                 samples, eta=True)


def _anova_parts(samples):
    samples = [np.asarray(s, float) for s in samples if len(s)]
    allx = np.concatenate(samples)
    gm = allx.mean()
    ssb = sum(len(s) * (s.mean() - gm) ** 2 for s in samples)
    ssw = sum(((s - s.mean()) ** 2).sum() for s in samples)
    k, n = len(samples), len(allx)
    return ssb, ssw, k - 1, n - k, k, n


def _anova_table(b, title, samples, eta=False):
    ssb, ssw, dfb, dfw, k, n = _anova_parts(samples)
    msb, msw = ssb / dfb if dfb else float("nan"), ssw / dfw if dfw else float("nan")
    F = msb / msw if msw else float("nan")
    p = st.f.sf(F, dfb, dfw) if dfb and dfw else float("nan")
    rows = [["Between Groups", f(ssb, 3), fi(dfb), f(msb, 3), f(F, 3), fp(p)],
            ["Within Groups", f(ssw, 3), fi(dfw), f(msw, 3), "", ""],
            ["Total", f(ssb + ssw, 3), fi(n - 1), "", "", ""]]
    b.table(title, ["", "Sum of Squares", "df", "Mean Square", "F", "Sig."], rows)
    if eta:
        e2 = ssb / (ssb + ssw) if ssb + ssw else float("nan")
        b.table("Measures of Association", ["", "Eta", "Eta Squared"],
                [["", f(math.sqrt(e2), 3), f(e2, 3)]])
    return msw, dfw


# ---------------------------------------------------------------- T-TEST
def ttest(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    conf = conf_level(d)
    cil = f"{conf * 100:g}% CI"
    if "TESTVAL" in d:
        tv = float(tokens(d["TESTVAL"][0])[0])
        names = eng.varlist(first(d, "VARIABLES"), numeric=True)
        for desc, g in ds.groups():
            srows, trows = [], []
            for n in names:
                x = ds.numeric(n, g).dropna().to_numpy()
                s = describe(x)
                srows.append([ds.var_label(n), fi(s["N"]), f(s.get("MEAN"), 4), f(s.get("STDDEV"), 4),
                              f(s.get("SEMEAN"), 4)])
                if s["N"] > 1:
                    t, p = st.ttest_1samp(x, tv)
                    md = s["MEAN"] - tv
                    tc = tcrit(conf, s["N"] - 1)
                    dz = md / s["STDDEV"] if s["STDDEV"] else float("nan")
                    trows.append([ds.var_label(n), f(t, 3), fi(s["N"] - 1), fp(p), f(md, 4),
                                  f(md - tc * s["SEMEAN"], 4), f(md + tc * s["SEMEAN"], 4), f(dz, 3)])
            b.table(T("One-Sample Statistics", desc), ["", "N", "Mean", "Std. Deviation",
                                                      "Std. Error Mean"], srows)
            b.table(T("One-Sample Test", desc), ["", "t", "df", "Sig. (2-tailed)", "Mean Difference",
                                                f"{cil} Lower", f"{cil} Upper", "Cohen's d"], trows,
                    [f"Test Value = {tv:g}"])
    elif "GROUPS" in d:
        gvar, gvals = group_spec(eng, d["GROUPS"][0])
        if not gvals:
            raise SyntaxError_("GROUPS needs values, e.g. GROUPS=sex(1 2)")
        names = eng.varlist(first(d, "VARIABLES"), numeric=True)
        for desc, g in ds.groups():
            gv = ds.clean(gvar, g)
            if len(gvals) == 1:
                m1, m2 = gv >= gvals[0], gv < gvals[0]
                l1, l2 = f">= {gvals[0]:g}", f"< {gvals[0]:g}"
            else:
                m1, m2 = gv == gvals[0], gv == gvals[1]
                l1, l2 = ds.value_label(gvar, gvals[0]), ds.value_label(gvar, gvals[1])
            srows, trows, erows = [], [], []
            for n in names:
                y = ds.numeric(n, g)
                x1, x2 = y[m1].dropna().to_numpy(), y[m2].dropna().to_numpy()
                for k, (lab, x) in enumerate([(l1, x1), (l2, x2)]):
                    s = describe(x)
                    srows.append([ds.var_label(n) if k == 0 else "", lab, fi(s["N"]),
                                  f(s.get("MEAN"), 4), f(s.get("STDDEV"), 4), f(s.get("SEMEAN"), 4)])
                n1, n2 = len(x1), len(x2)
                if n1 < 2 or n2 < 2:
                    trows.append([ds.var_label(n), "Not enough cases"] + [""] * 9)
                    continue
                lev_f, lev_p = st.levene(x1, x2, center="mean")
                v1, v2 = x1.var(ddof=1), x2.var(ddof=1)
                md = x1.mean() - x2.mean()
                sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
                se_eq = math.sqrt(sp2 * (1 / n1 + 1 / n2))
                df_eq = n1 + n2 - 2
                se_w = math.sqrt(v1 / n1 + v2 / n2)
                df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1)) \
                    if se_w else float("nan")
                for k, (lab, se, df_) in enumerate([("Equal variances assumed", se_eq, df_eq),
                                                    ("Equal variances not assumed", se_w, df_w)]):
                    t = md / se if se else float("nan")
                    p = 2 * st.t.sf(abs(t), df_)
                    tc = tcrit(conf, df_)
                    trows.append([ds.var_label(n) if k == 0 else "", lab,
                                  f(lev_f, 3) if k == 0 else "", fp(lev_p) if k == 0 else "",
                                  f(t, 3), fi(df_) if k == 0 else f(df_, 3), fp(p), f(md, 4), f(se, 4),
                                  f(md - tc * se, 4), f(md + tc * se, 4)])
                sp = math.sqrt(sp2)
                dd = md / sp if sp else float("nan")
                erows.append([ds.var_label(n), f(sp, 4), f(dd, 3),
                              f(dd * (1 - 3 / (4 * (n1 + n2) - 9)), 3)])
            b.table(T("Group Statistics", desc), ["", ds.var_label(gvar), "N", "Mean",
                                                 "Std. Deviation", "Std. Error Mean"], srows, stub=2)
            b.table(T("Independent Samples Test", desc),
                    ["", "", "Levene's F", "Levene's Sig.", "t", "df", "Sig. (2-tailed)",
                     "Mean Difference", "Std. Error Difference", f"{cil} Lower", f"{cil} Upper"],
                    trows, stub=2)
            b.table(T("Independent Samples Effect Sizes", desc),
                    ["", "Standardizer (pooled SD)", "Cohen's d", "Hedges' g"], erows)
    elif "PAIRS" in d:
        pairs = _pairs(eng, d["PAIRS"][0])
        for desc, g in ds.groups():
            srows, crows, trows = [], [], []
            for k, (a, c) in enumerate(pairs, start=1):
                xa, xc = ds.numeric(a, g), ds.numeric(c, g)
                ok = xa.notna() & xc.notna()
                xa, xc = xa[ok].to_numpy(), xc[ok].to_numpy()
                n = len(xa)
                for j, (v, x) in enumerate([(a, xa), (c, xc)]):
                    s = describe(x)
                    srows.append([f"Pair {k}" if j == 0 else "", ds.var_label(v), f(s.get("MEAN"), 4),
                                  fi(n), f(s.get("STDDEV"), 4), f(s.get("SEMEAN"), 4)])
                if n < 2:
                    continue
                r, pr = st.pearsonr(xa, xc) if np.std(xa) > 0 and np.std(xc) > 0 else (float("nan"),) * 2
                crows.append([f"Pair {k}", f"{ds.var_label(a)} & {ds.var_label(c)}", fi(n), f(r, 3), fp(pr)])
                dif = xa - xc
                s = describe(dif)
                t = s["MEAN"] / s["SEMEAN"] if s.get("SEMEAN") else float("nan")
                p = 2 * st.t.sf(abs(t), n - 1)
                tc = tcrit(conf, n - 1)
                trows.append([f"Pair {k}", f"{ds.var_label(a)} - {ds.var_label(c)}", f(s["MEAN"], 4),
                              f(s["STDDEV"], 4), f(s["SEMEAN"], 4), f(s["MEAN"] - tc * s["SEMEAN"], 4),
                              f(s["MEAN"] + tc * s["SEMEAN"], 4), f(t, 3), fi(n - 1), fp(p),
                              f(s["MEAN"] / s["STDDEV"] if s["STDDEV"] else float("nan"), 3)])
            b.table(T("Paired Samples Statistics", desc), ["", "", "Mean", "N", "Std. Deviation",
                                                          "Std. Error Mean"], srows, stub=2)
            b.table(T("Paired Samples Correlations", desc), ["", "", "N", "Correlation", "Sig."],
                    crows, stub=2)
            b.table(T("Paired Samples Test", desc),
                    ["", "", "Mean", "Std. Deviation", "Std. Error Mean", f"{cil} Lower",
                     f"{cil} Upper", "t", "df", "Sig. (2-tailed)", "Cohen's d"], trows, stub=2)
    else:
        raise SyntaxError_("T-TEST needs TESTVAL=, GROUPS= or PAIRS=")


def _pairs(eng, text):
    paired = bool(re.search(r"\(\s*PAIRED\s*\)", text, re.I))
    text = re.sub(r"\(\s*PAIRED\s*\)", "", text, flags=re.I)
    t = tokens(text)
    ups = [x.upper() for x in t]
    if "WITH" in ups:
        i = ups.index("WITH")
        a, c = eng.varlist(t[:i], numeric=True), eng.varlist(t[i + 1:], numeric=True)
        if paired:
            if len(a) != len(c):
                raise SyntaxError_("(PAIRED) needs the same number of variables on each side of WITH")
            return list(zip(a, c))
        return list(itertools.product(a, c))
    v = eng.varlist(t, numeric=True)
    return list(itertools.combinations(v, 2))


# ---------------------------------------------------------------- ONEWAY
def oneway(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    deps, fac = split_by(first(d, "", "VARIABLES"))
    deps = eng.varlist(deps, numeric=True)
    if not fac:
        raise SyntaxError_("ONEWAY needs: dependent(s) BY factor")
    fac = eng.var(fac[0])
    stx = keywords(" ".join(d.get("STATISTICS", [])))
    post = keywords(" ".join(d.get("POSTHOC", [])))
    am = re.search(r"ALPHA\s*\(\s*([\d.]+)", " ".join(d.get("POSTHOC", [])), re.I)
    alpha = float(am.group(1)) if am else 0.05
    for desc, g in ds.groups():
        gv = ds.clean(fac, g)
        lvls = levels(ds, fac, g)
        names = [ds.value_label(fac, lv) for lv in lvls]
        for dep in deps:
            y = ds.numeric(dep, g)
            ok = y.notna() & gv.notna()
            samples = [y[ok & (gv == lv)].to_numpy() for lv in lvls]
            keep = [i for i, s in enumerate(samples) if len(s)]
            samples = [samples[i] for i in keep]
            gnames = [names[i] for i in keep]
            lab = ds.var_label(dep)
            if len(samples) < 2:
                b.text("Warning", f"{lab}: fewer than two groups have data.")
                continue
            if "DESCRIPTIVES" in stx:
                rows = []
                for nm, x in list(zip(gnames, samples)) + [("Total", np.concatenate(samples))]:
                    s = describe(x)
                    tc = tcrit(0.95, s["N"] - 1) if s["N"] > 1 else float("nan")
                    rows.append([nm, fi(s["N"]), f(s["MEAN"], 4), f(s.get("STDDEV"), 4),
                                 f(s.get("SEMEAN"), 4), f(s["MEAN"] - tc * s.get("SEMEAN", np.nan), 4),
                                 f(s["MEAN"] + tc * s.get("SEMEAN", np.nan), 4), f(s["MINIMUM"], 2),
                                 f(s["MAXIMUM"], 2)])
                b.table(T(f"Descriptives: {lab}", desc),
                        ["", "N", "Mean", "Std. Deviation", "Std. Error", "95% CI Lower",
                         "95% CI Upper", "Minimum", "Maximum"], rows)
            if "HOMOGENEITY" in stx:
                lf, lp = st.levene(*samples, center="mean")
                ssb, ssw, dfb, dfw, k, n = _anova_parts(samples)
                b.table(T(f"Test of Homogeneity of Variances: {lab}", desc),
                        ["", "Levene Statistic", "df1", "df2", "Sig."],
                        [["Based on Mean", f(lf, 3), fi(dfb), fi(dfw), fp(lp)]])
            msw, dfw = _anova_table(b, T(f"ANOVA: {lab}", desc), samples)
            if "WELCH" in stx:
                ns = np.array([len(s) for s in samples], float)
                ms = np.array([s.mean() for s in samples])
                vs = np.array([s.var(ddof=1) for s in samples])
                if np.all(vs > 0) and np.all(ns > 1):
                    w = ns / vs
                    W = w.sum()
                    mw = (w * ms).sum() / W
                    k = len(samples)
                    tmp = ((1 - w / W) ** 2 / (ns - 1)).sum()
                    A = (w * (ms - mw) ** 2).sum() / (k - 1)
                    B = 1 + 2 * (k - 2) / (k * k - 1) * tmp
                    F = A / B
                    df2 = (k * k - 1) / (3 * tmp)
                    b.table(T(f"Robust Tests of Equality of Means: {lab}", desc),
                            ["", "Statistic", "df1", "df2", "Sig."],
                            [["Welch", f(F, 3), fi(k - 1), f(df2, 3), fp(st.f.sf(F, k - 1, df2))]])
            for method in [m for m in ("TUKEY", "BONFERRONI", "LSD") if m in post]:
                rows = []
                kk = len(samples)
                m_pairs = kk * (kk - 1) / 2
                tk = st.tukey_hsd(*samples) if method == "TUKEY" else None
                ci = tk.confidence_interval(1 - alpha) if tk is not None else None
                for i in range(kk):
                    for j in range(kk):
                        if i == j:
                            continue
                        md = samples[i].mean() - samples[j].mean()
                        se = math.sqrt(msw * (1 / len(samples[i]) + 1 / len(samples[j])))
                        if method == "TUKEY":
                            p, lo, hi = tk.pvalue[i, j], ci.low[i, j], ci.high[i, j]
                        else:
                            t = md / se
                            p = 2 * st.t.sf(abs(t), dfw)
                            a2 = alpha / 2
                            if method == "BONFERRONI":
                                p = min(1.0, p * m_pairs)
                                a2 = alpha / (2 * m_pairs)
                            tc = st.t.ppf(1 - a2, dfw)
                            lo, hi = md - tc * se, md + tc * se
                        rows.append([gnames[i] if j == (1 if i == 0 else 0) else "", gnames[j],
                                     f(md, 4) + ("*" if p < alpha else ""), f(se, 4), fp(p),
                                     f(lo, 4), f(hi, 4)])
                b.table(T(f"Multiple Comparisons ({method.title()} HSD)" if method == "TUKEY"
                          else f"Multiple Comparisons ({method.title()})", desc) + f": {lab}",
                        [f"(I) {ds.var_label(fac)}", f"(J) {ds.var_label(fac)}", "Mean Difference (I-J)",
                         "Std. Error", "Sig.", f"{(1 - alpha) * 100:g}% CI Lower",
                         f"{(1 - alpha) * 100:g}% CI Upper"], rows,
                        [f"*. Mean difference significant at α = {alpha:g}."], stub=2)
            if "PLOT" in d:
                b.chart({"type": "line", "cats": gnames,
                         "series": [("Mean", [float(s.mean()) for s in samples])],
                         "title": T(f"Means Plot: {lab}", desc), "xlabel": ds.var_label(fac),
                         "ylabel": f"Mean of {lab}"})


# ---------------------------------------------------------------- CORRELATIONS
def correlations(eng, rest, b, methods=("pearson",)):
    ds = eng.ds
    d = sub_dict(rest)
    vtext = first(d, "VARIABLES", "")
    t = tokens(vtext)
    ups = [x.upper() for x in t]
    if "WITH" in ups:
        i = ups.index("WITH")
        rv, cv = eng.varlist(t[:i], numeric=True), eng.varlist(t[i + 1:], numeric=True)
    else:
        rv = cv = eng.varlist(t, numeric=True)
    listwise = "LISTWISE" in keywords(" ".join(d.get("MISSING", [])))
    onetail = "ONETAIL" in keywords(" ".join(d.get("PRINT", [])))
    names = {"pearson": "Pearson Correlation", "spearman": "Spearman's rho",
             "kendall": "Kendall's tau_b"}
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in dict.fromkeys(rv + cv)}, axis=1)
        if listwise:
            data = data.dropna()
        rows, flagged = [], {"*": False, "**": False}
        for meth in methods:
            for a in rv:
                stat_row = ([names[meth]] if len(methods) > 1 else []) + [ds.var_label(a), names[meth] if len(methods) == 1 else "Correlation Coefficient"]
                sig_row = ([""] if len(methods) > 1 else []) + ["", f"Sig. ({'1' if onetail else '2'}-tailed)"]
                n_row = ([""] if len(methods) > 1 else []) + ["", "N"]
                for c in cv:
                    pair = data[[a, c]].dropna() if a != c else data[[a]].dropna()
                    n = len(pair)
                    if a == c:
                        stat_row.append("1")
                        sig_row.append("")
                    elif n > 2 and pair[a].std() > 0 and pair[c].std() > 0:
                        if meth == "pearson":
                            r, p = st.pearsonr(pair[a], pair[c])
                        elif meth == "spearman":
                            r, p = st.spearmanr(pair[a], pair[c])
                        else:
                            r, p = st.kendalltau(pair[a], pair[c])
                        if onetail:
                            p = p / 2
                        star = "**" if p < 0.01 else ("*" if p < 0.05 else "")
                        if star:
                            flagged[star] = True
                        stat_row.append(f(r, 3) + star)
                        sig_row.append(fp(p))
                    else:
                        stat_row.append("")
                        sig_row.append("")
                    n_row.append(fi(n))
                rows += [stat_row, sig_row, n_row]
        foot = []
        tail = "1-tailed" if onetail else "2-tailed"
        if flagged["**"]:
            foot.append(f"**. Significant at the 0.01 level ({tail}).")
        if flagged["*"]:
            foot.append(f"*. Significant at the 0.05 level ({tail}).")
        if listwise:
            foot.append(f"Listwise N = {len(data)}")
        stub = 3 if len(methods) > 1 else 2
        b.table(T("Correlations", desc), [""] * stub + [ds.var_label(c) for c in cv], rows, foot, stub=stub)


def nonpar_corr(eng, rest, b):
    d = sub_dict(rest)
    pr = keywords(" ".join(d.get("PRINT", ["SPEARMAN"])))
    methods = ("kendall", "spearman") if "BOTH" in pr else \
        (("kendall",) if "KENDALL" in pr else ("spearman",))
    correlations(eng, rest, b, methods)


# ---------------------------------------------------------------- REGRESSION
def _ols(X, y):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    return beta, XtX_inv


def regression(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    dep = eng.varlist(first(d, "DEPENDENT"), numeric=True)
    if len(dep) != 1:
        raise SyntaxError_("REGRESSION needs exactly one /DEPENDENT variable")
    dep = dep[0]
    mtext = first(d, "METHOD")
    mt = tokens(mtext)
    if mt and mt[0].upper() == "ENTER":
        mt = mt[1:]
    preds = eng.varlist(mt, numeric=True)
    if not preds:
        raise SyntaxError_("REGRESSION needs /METHOD=ENTER with predictors")
    stx = keywords(" ".join(d.get("STATISTICS", [])))
    conf = conf_level(d)
    resid_kw = keywords(" ".join(d.get("RESIDUALS", [])))
    save_kw = keywords(" ".join(d.get("SAVE", [])))
    saved = {k: pd.Series(np.nan, index=ds.df.index) for k in ("PRED", "RESID", "ZRESID", "ZPRED")}
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in [dep] + preds}, axis=1).dropna()
        n, k = len(data), len(preds)
        if n <= k + 1:
            b.text("Warning", f"Not enough valid cases ({n}) for {k} predictors.")
            continue
        y = data[dep].to_numpy()
        X = np.column_stack([np.ones(n)] + [data[p].to_numpy() for p in preds])
        beta, inv = _ols(X, y)
        yhat = X @ beta
        res = y - yhat
        ssr, sse = ((yhat - y.mean()) ** 2).sum(), (res ** 2).sum()
        sst = ssr + sse
        dfr, dfe = k, n - k - 1
        msr, mse = ssr / dfr, sse / dfe
        F = msr / mse if mse else float("inf")
        r2 = ssr / sst if sst else float("nan")
        adj = 1 - (1 - r2) * (n - 1) / dfe
        se_b = np.sqrt(np.diag(inv) * mse)
        tvals = beta / se_b
        pvals = 2 * st.t.sf(np.abs(tvals), dfe)
        tc = tcrit(conf, dfe)
        sy = y.std(ddof=1)
        pl = ", ".join(ds.var_label(p) for p in preds)
        foot = [f"a. Dependent Variable: {ds.var_label(dep)}", f"b. Model terms: intercept, {pl}"]
        b.table(T("Variables Entered/Removed", desc), ["Model", "Variables Entered",
                                                       "Variables Removed", "Method"],
                [["1", pl, "", "Enter"]], foot[:1])
        ms_cols = ["Model", "R", "R Square", "Adjusted R Square", "Std. Error of the Estimate"]
        ms_row = ["1", f(math.sqrt(max(r2, 0)), 3), f(r2, 3), f(adj, 3), f(math.sqrt(mse), 5)]
        if "DURBIN" in resid_kw:
            ms_cols.append("Durbin-Watson")
            ms_row.append(f((np.diff(res) ** 2).sum() / sse, 3))
        b.table(T("Model Summary", desc), ms_cols, [ms_row], foot[1:])
        b.table(T("ANOVA", desc), ["Model", "", "Sum of Squares", "df", "Mean Square", "F", "Sig."],
                [["1", "Regression", f(ssr, 3), fi(dfr), f(msr, 3), f(F, 3), fp(st.f.sf(F, dfr, dfe))],
                 ["", "Residual", f(sse, 3), fi(dfe), f(mse, 3), "", ""],
                 ["", "Total", f(sst, 3), fi(n - 1), "", "", ""]], foot, stub=2)
        cols = ["Model", "", "B", "Std. Error", "Beta", "t", "Sig.", f"{conf * 100:g}% CI Lower",
                f"{conf * 100:g}% CI Upper"]
        collin = "COLLIN" in stx or "TOL" in stx
        if collin:
            cols += ["Tolerance", "VIF"]
        rows = []
        for i, nm in enumerate(["(Constant)"] + preds):
            beta_std = "" if i == 0 else f(beta[i] * data[nm].std(ddof=1) / sy, 3) if sy else ""
            row = ["1" if i == 0 else "", nm if i == 0 else ds.var_label(nm), f(beta[i], 4),
                   f(se_b[i], 4), beta_std, f(tvals[i], 3), fp(pvals[i]),
                   f(beta[i] - tc * se_b[i], 4), f(beta[i] + tc * se_b[i], 4)]
            if collin:
                if i == 0 or k == 1:
                    row += ["", ""] if i == 0 else ["1.000", "1.000"]
                else:
                    others = [p for p in preds if p != nm]
                    Xo = np.column_stack([np.ones(n)] + [data[p].to_numpy() for p in others])
                    bo, _ = _ols(Xo, data[nm].to_numpy())
                    fit = Xo @ bo
                    xx = data[nm].to_numpy()
                    r2j = 1 - ((xx - fit) ** 2).sum() / ((xx - xx.mean()) ** 2).sum()
                    tol = 1 - r2j
                    row += [f(tol, 3), f(1 / tol if tol else float("inf"), 3)]
            rows.append(row)
        b.table(T("Coefficients", desc), cols, rows, foot[:1], stub=2)
        zres = res / math.sqrt(mse)
        zpred = (yhat - yhat.mean()) / yhat.std(ddof=1) if yhat.std(ddof=1) > 0 else yhat * 0
        if "HISTOGRAM" in resid_kw:
            b.chart({"type": "hist", "values": zres.tolist(), "normal": True,
                     "title": T(f"Histogram — Dependent Variable: {ds.var_label(dep)}", desc),
                     "xlabel": "Regression Standardized Residual"})
        if "NORMPROB" in resid_kw:
            b.chart({"type": "qq", "values": zres.tolist(),
                     "title": T(f"Normal Q-Q of Standardized Residuals: {ds.var_label(dep)}", desc),
                     "xlabel": "Observed"})
        if "SCATTERPLOT" in d:
            b.chart({"type": "scatter", "groups": [("", zpred.tolist(), zres.tolist())], "refline": 0,
                     "title": T(f"Scatterplot — Dependent Variable: {ds.var_label(dep)}", desc),
                     "xlabel": "Regression Standardized Predicted Value",
                     "ylabel": "Regression Standardized Residual"})
        rows = g.loc[data.index, "__row__"].to_numpy() if "__row__" in g else data.index.to_numpy()
        _, first_pos = np.unique(rows, return_index=True)
        for key, vals in (("PRED", yhat), ("RESID", res), ("ZRESID", zres), ("ZPRED", zpred)):
            saved[key].loc[rows[first_pos]] = np.asarray(vals)[first_pos]
    if save_kw:
        from .data import Var
        made = []
        for kw, prefix, lab in [("PRED", "PRE_", "Unstandardized Predicted Value"),
                                ("RESID", "RES_", "Unstandardized Residual"),
                                ("ZRESID", "ZRE_", "Standardized Residual"),
                                ("ZPRED", "ZPR_", "Standardized Predicted Value")]:
            if kw in save_kw:
                i = 1
                while ds.find(f"{prefix}{i}"):
                    i += 1
                nm = f"{prefix}{i}"
                ds.add_var(nm, saved[kw], Var(nm, "numeric", "F11.5", lab, measure="scale"))
                made.append(nm)
        b.text("Log", "Saved " + ", ".join(made))
        eng.changed()


# ---------------------------------------------------------------- LOGISTIC
def logistic(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    main = first(d, "", "VARIABLES")
    main = re.sub(r"^\s*VARIABLES\s*=?\s*", "", main, flags=re.I)
    t = tokens(main)
    ups = [x.upper() for x in t]
    preds = []
    if "WITH" in ups:
        i = ups.index("WITH")
        dep, preds = eng.var(t[0]), eng.varlist(t[i + 1:])
    else:
        dep = eng.var(t[0])
    mt = tokens(first(d, "METHOD"))
    if mt and mt[0].upper() in ("ENTER",):
        mt = mt[1:]
    if mt:
        preds = eng.varlist(mt)
    if not preds:
        raise SyntaxError_("LOGISTIC REGRESSION needs /METHOD=ENTER with covariates")
    cats = eng.varlist(first(d, "CATEGORICAL")) if "CATEGORICAL" in d else []
    cats = [c for c in cats if c in preds]
    strs = [p for p in preds if ds.vars[p].type == "string" and p not in cats]
    cats += strs
    conf = conf_level(d)
    goodfit = "GOODFIT" in keywords(" ".join(d.get("PRINT", [])))
    cut = 0.5
    cm = re.search(r"CUT\s*\(\s*([\d.]+)", " ".join(d.get("CRITERIA", [])), re.I)
    if cm:
        cut = float(cm.group(1))
    for desc, g in ds.groups():
        cols = {dep: ds.clean(dep, g)}
        for p in preds:
            cols[p] = ds.clean(p, g) if p in cats else ds.numeric(p, g)
        data = pd.concat(cols, axis=1).dropna()
        N_all = len(g)
        n = len(data)
        yv = sorted(data[dep].unique())
        b.table(T("Case Processing Summary", desc), ["Unweighted Cases", "", "N", "Percent"],
                [["Selected Cases", "Included in Analysis", fi(n), pct(100 * n / N_all) if N_all else ""],
                 ["", "Missing Cases", fi(N_all - n), pct(100 * (N_all - n) / N_all) if N_all else ""],
                 ["", "Total", fi(N_all), "100.0"]], stub=2)
        if len(yv) != 2:
            b.text("Error", f"The dependent variable must have exactly 2 values; found {len(yv)}.")
            continue
        y = (data[dep] == yv[1]).astype(float).to_numpy()
        b.table(T("Dependent Variable Encoding", desc), ["Original Value", "Internal Value"],
                [[ds.value_label(dep, yv[0]), "0"], [ds.value_label(dep, yv[1]), "1"]])
        Xcols, names = [], []
        code_rows = []
        for p in preds:
            if p in cats:
                lv = sorted(data[p].unique(), key=lambda v: (str(type(v)), v))
                for j, l in enumerate(lv[:-1], start=1):
                    Xcols.append((data[p] == l).astype(float).to_numpy())
                    names.append(f"{ds.var_label(p)}({j}) [{ds.value_label(p, l)}]")
                for j, l in enumerate(lv):
                    code_rows.append([ds.var_label(p) if j == 0 else "", ds.value_label(p, l),
                                      fi((data[p] == l).sum())] +
                                     [("1.000" if j == jj else ".000") for jj in range(len(lv) - 1)])
            else:
                Xcols.append(data[p].to_numpy(dtype=float))
                names.append(ds.var_label(p))
        if code_rows:
            width = max(len(r) for r in code_rows)
            code_rows = [r + [""] * (width - len(r)) for r in code_rows]
            b.table(T("Categorical Variables Codings", desc),
                    ["", "", "Frequency"] + [f"Parameter coding ({j})" for j in range(1, width - 2)],
                    code_rows, ["Indicator coding; last category is the reference."], stub=2)
        X = np.column_stack(Xcols + [np.ones(n)])
        beta, cov, conv, it = _irls(X, y)
        pr = 1 / (1 + np.exp(-(X @ beta)))
        eps = 1e-12
        ll = -2 * np.sum(y * np.log(pr + eps) + (1 - y) * np.log(1 - pr + eps))
        p0 = y.mean()
        ll0 = -2 * n * (p0 * math.log(p0) + (1 - p0) * math.log(1 - p0)) if 0 < p0 < 1 else 0.0
        chi = ll0 - ll
        dfm = X.shape[1] - 1
        b.table(T("Omnibus Tests of Model Coefficients", desc), ["", "", "Chi-square", "df", "Sig."],
                [["Step 1", "Model", f(chi, 3), fi(dfm), fp(st.chi2.sf(chi, dfm))]], stub=2)
        cs = 1 - safe_exp(-chi / n)
        nk = cs / (1 - safe_exp(-ll0 / n)) if ll0 else float("nan")
        foot = [f"Estimation terminated at iteration number {it}."]
        if not conv:
            foot = ["Warning: estimation did not converge (possible complete separation); "
                    "results may be unreliable."]
        b.table(T("Model Summary", desc), ["Step", "-2 Log likelihood", "Cox & Snell R Square",
                                          "Nagelkerke R Square"],
                [["1", f(ll, 3), f(cs, 3), f(nk, 3)]], foot)
        if goodfit:
            hl = _hosmer(y, pr)
            if hl:
                b.table(T("Hosmer and Lemeshow Test", desc), ["Step", "Chi-square", "df", "Sig."],
                        [["1", f(hl[0], 3), fi(hl[1]), fp(hl[2])]])
        pred = (pr >= cut).astype(float)
        rows = []
        for j, lv in enumerate(yv):
            o = y == j
            c0, c1 = int(((pred == 0) & o).sum()), int(((pred == 1) & o).sum())
            rows.append(["Step 1" if j == 0 else "", ds.value_label(dep, lv), fi(c0), fi(c1),
                         pct(100 * (c1 if j else c0) / max(1, c0 + c1))])
        rows.append(["", "Overall Percentage", "", "", pct(100 * (pred == y).mean())])
        b.table(T("Classification Table", desc),
                ["", f"Observed: {ds.var_label(dep)}", f"Predicted {ds.value_label(dep, yv[0])}",
                 f"Predicted {ds.value_label(dep, yv[1])}", "Percentage Correct"], rows,
                [f"The cut value is {cut:.3f}"], stub=2)
        se = np.sqrt(np.diag(cov))
        z = conf
        zc = st.norm.ppf(1 - (1 - z) / 2)
        rows = []
        for i, nm in enumerate(names + ["Constant"]):
            wald = (beta[i] / se[i]) ** 2 if se[i] else float("nan")
            rows.append(["Step 1" if i == 0 else "", nm, f(beta[i], 3), f(se[i], 3), f(wald, 3), "1",
                         fp(st.chi2.sf(wald, 1)), f(_exp(beta[i]), 3),
                         f(_exp(beta[i] - zc * se[i]), 3) if nm != "Constant" else "",
                         f(_exp(beta[i] + zc * se[i]), 3) if nm != "Constant" else ""])
        b.table(T("Variables in the Equation", desc),
                ["", "", "B", "S.E.", "Wald", "df", "Sig.", "Exp(B)",
                 f"{conf * 100:g}% CI for Exp(B) Lower", "Upper"], rows, stub=2)


def _exp(x):
    try:
        return safe_exp(x)
    except OverflowError:
        return float("inf")


def _irls(X, y, maxit=25):
    beta = np.zeros(X.shape[1])
    conv = False
    it = 0
    for it in range(1, maxit + 1):
        eta = np.clip(X @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        grad = X.T @ (y - p)
        step = np.linalg.pinv(H) @ grad
        beta = beta + step
        if np.max(np.abs(step)) < 1e-6:
            conv = True
            break
    p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
    W = p * (1 - p)
    cov = np.linalg.pinv(X.T @ (X * W[:, None]))
    if np.max(np.abs(beta)) > 25:
        conv = False
    return beta, cov, conv, it


def _hosmer(y, p, groups=10):
    df = pd.DataFrame({"y": y, "p": p})
    try:
        df["g"] = pd.qcut(df["p"].rank(method="first"), groups, labels=False)
    except ValueError:
        return None
    chi = 0.0
    k = 0
    for _, s in df.groupby("g"):
        n = len(s)
        o1, e1 = s["y"].sum(), s["p"].sum()
        o0, e0 = n - o1, n - e1
        if e1 > 0:
            chi += (o1 - e1) ** 2 / e1
        if e0 > 0:
            chi += (o0 - e0) ** 2 / e0
        k += 1
    dof = k - 2
    return chi, dof, st.chi2.sf(chi, dof) if dof > 0 else float("nan")


# ---------------------------------------------------------------- RELIABILITY
def reliability(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    stx = keywords(" ".join(d.get("STATISTICS", []) + d.get("SUMMARY", [])))
    fleiss = "FLEISS" in stx or "FLEISSKAPPA" in stx or "FLEISSKAPPA" in d
    items = eng.varlist(first(d, "VARIABLES"), numeric=not fleiss)
    if len(items) < 2:
        raise SyntaxError_("RELIABILITY needs at least two items")
    if fleiss:
        from .stats2 import fleiss_kappa
        for desc, g in ds.groups():
            fleiss_kappa(ds, pd.concat({v: ds.clean(v, g) for v in items}, axis=1).dropna(), desc, b)
        if any(ds.vars[v].type == "string" for v in items):
            return
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in items}, axis=1)
        N_all = len(data)
        data = data.dropna()
        n, k = len(data), len(items)
        b.table(T("Case Processing Summary", desc), ["", "", "N", "%"],
                [["Cases", "Valid", fi(n), pct(100 * n / N_all) if N_all else ""],
                 ["", "Excluded", fi(N_all - n), pct(100 * (N_all - n) / N_all) if N_all else ""],
                 ["", "Total", fi(N_all), "100.0"]], ["a. Listwise deletion based on all variables in the procedure."], stub=2)
        if n < 2:
            continue
        tot = data.sum(axis=1)
        alpha = _alpha(data)
        corr = data.corr().to_numpy()
        rbar = (corr.sum() - k) / (k * (k - 1))
        std_alpha = k * rbar / (1 + (k - 1) * rbar)
        b.table(T("Reliability Statistics", desc),
                ["Cronbach's Alpha", "Cronbach's Alpha Based on Standardized Items", "N of Items"],
                [[f(alpha, 3), f(std_alpha, 3), fi(k)]], stub=0)
        if "DESCRIPTIVE" in stx or "DESCRIPTIVES" in stx or True:
            b.table(T("Item Statistics", desc), ["", "Mean", "Std. Deviation", "N"],
                    [[ds.var_label(c), f(data[c].mean(), 4), f(data[c].std(), 4), fi(n)] for c in items])
        rows = []
        for c in items:
            rest_tot = tot - data[c]
            rows.append([ds.var_label(c), f(rest_tot.mean(), 4), f(rest_tot.var(), 3),
                         f(np.corrcoef(data[c], rest_tot)[0, 1], 3),
                         f(_alpha(data.drop(columns=[c])) if k > 2 else float("nan"), 3)])
        b.table(T("Item-Total Statistics", desc),
                ["", "Scale Mean if Item Deleted", "Scale Variance if Item Deleted",
                 "Corrected Item-Total Correlation", "Cronbach's Alpha if Item Deleted"], rows)
        b.table(T("Scale Statistics", desc), ["Mean", "Variance", "Std. Deviation", "N of Items"],
                [[f(tot.mean(), 4), f(tot.var(), 3), f(tot.std(), 4), fi(k)]], stub=0)
        if "ICC" in d:
            from .stats2 import icc
            spec = " ".join(d["ICC"]).upper()
            model = "ONEWAY" if "ONEWAY" in spec else "RANDOM" if "RANDOM" in spec else "MIXED"
            typ = "ABSOLUTE" if "ABSOLUTE" in spec else "CONSISTENCY"
            mc = re.search(r"CIN\s*=\s*([\d.]+)", spec)
            mt = re.search(r"TESTVAL\s*=\s*([\d.]+)", spec)
            cin = float(mc.group(1)) / 100 if mc else 0.95
            tv = float(mt.group(1)) if mt else 0.0
            res = icc(data.to_numpy(), model, typ, cin, tv)
            rows = []
            for lbl, key, (F, d1, d2) in (("Single Measures", "single", res["F"][0]), ("Average Measures", "average", res["F"][1])):
                est, lo, hi = res[key]
                rows.append([lbl, f(est, 3), f(lo, 3), f(hi, 3), f(F, 3), fi(d1), f(d2, 3) if d2 != int(d2) else fi(d2),
                             fp(st.f.sf(F, d1, d2))])
            mname = {"ONEWAY": "One-way random effects model where people effects are random.",
                     "RANDOM": "Two-way random effects model where both people effects and measures effects are random.",
                     "MIXED": "Two-way mixed effects model where people effects are random and measures effects are fixed."}[model]
            b.table(T("Intraclass Correlation Coefficient", desc),
                    ["", "Intraclass Correlation(b)", f"{cin * 100:g}% Confidence Interval Lower Bound", "Upper Bound",
                     f"F Test with True Value {tv:g} Value", "df1", "df2", "Sig"], rows,
                    [mname, "b. " + ("Type A intraclass correlation coefficients using an absolute agreement definition."
                                     if typ == "ABSOLUTE" and model != "ONEWAY" else
                                     "Type C intraclass correlation coefficients using a consistency definition."
                                     if model != "ONEWAY" else "One-way model: absolute agreement.")])


def _alpha(data):
    k = data.shape[1]
    tv = data.sum(axis=1).var()
    return k / (k - 1) * (1 - data.var().sum() / tv) if tv else float("nan")


# ---------------------------------------------------------------- NPAR TESTS
def npar_tests(eng, rest, b):
    ds = eng.ds
    for name, body in subcommands(rest):
        if name == "CHISQUARE":
            _np_chisq(eng, ds, body, sub_dict(rest), b)
        elif name in ("M-W", "MANN-WHITNEY"):
            _np_mw(eng, ds, body, b)
        elif name in ("K-W", "KRUSKAL-WALLIS"):
            _np_kw(eng, ds, body, b)
        elif name == "WILCOXON":
            _np_wilcoxon(eng, ds, body, b)
        elif name == "K-S":
            _np_ks(eng, ds, body, b)
        elif name == "FRIEDMAN":
            _np_friedman(eng, ds, body, b)
        elif name in ("BINOMIAL", "RUNS", "MCNEMAR", "SIGN", "COCHRAN", "KENDALL", "MEDIAN"):
            from .stats2 import npar_extra
            npar_extra(eng, ds, name, body, b)


def _np_chisq(eng, ds, body, d, b):
    names = eng.varlist(body)
    exp_spec = tokens(first(d, "EXPECTED", "EQUAL"))
    for desc, g in ds.groups():
        trow = {"Chi-Square": [], "df": [], "Asymp. Sig.": []}
        for n in names:
            x = ds.clean(n, g).dropna()
            counts = x.value_counts()
            try:
                counts = counts.sort_index()
            except TypeError:
                pass
            N, k = counts.sum(), len(counts)
            if exp_spec and exp_spec[0].upper() != "EQUAL":
                w = np.array([float(t) for t in exp_spec if t != ","])
                if len(w) != k:
                    raise SyntaxError_(f"/EXPECTED needs {k} values for {n}")
                e = N * w / w.sum()
            else:
                e = np.full(k, N / k)
            o = counts.to_numpy(float)
            rows = [[ds.value_label(n, v), fi(ov), f(ev, 1), f(ov - ev, 1)]
                    for v, ov, ev in zip(counts.index, o, e)]
            rows.append(["Total", fi(N), "", ""])
            b.table(T(ds.var_label(n), desc), ["", "Observed N", "Expected N", "Residual"], rows)
            chi = ((o - e) ** 2 / e).sum() if k > 1 else float("nan")
            trow["Chi-Square"].append(f(chi, 3))
            trow["df"].append(fi(k - 1))
            trow["Asymp. Sig."].append(fp(st.chi2.sf(chi, k - 1)) if k > 1 else "")
        b.table(T("Test Statistics", desc), [""] + [ds.var_label(n) for n in names],
                [[k] + v for k, v in trow.items()])


def _np_ks(eng, ds, body, b):
    dist = "NORMAL"
    m = re.match(r"^\(([^)]*)\)\s*(.*)$", body.strip(), re.S)
    if m:
        dist, body = m.group(1).strip().upper() or "NORMAL", m.group(2)
    if dist != "NORMAL":
        raise SyntaxError_("Only K-S(NORMAL) is supported")
    names = eng.varlist(body, numeric=True)
    for desc, g in ds.groups():
        res = [lilliefors(ds.numeric(n, g)) for n in names]
        lower = any(r["lower"] for r in res)
        rows = [["N", ""] + [fi(r["n"]) for r in res],
                ["Normal Parameters(a,b)", "Mean"] + [f(r["mean"], 4) for r in res],
                ["", "Std. Deviation"] + [f(r["sd"], 4) for r in res],
                ["Most Extreme Differences", "Absolute"] + [f(r["D"], 3) for r in res],
                ["", "Positive"] + [f(r["pos"], 3) for r in res],
                ["", "Negative"] + [f(r["neg"], 3) for r in res],
                ["Test Statistic", ""] + [f(r["D"], 3) for r in res],
                ["Asymp. Sig. (2-tailed)(c)", ""] + [fp(r["p"]) + ("(d)" if r["lower"] else "") for r in res]]
        b.table(T("One-Sample Kolmogorov-Smirnov Test", desc), ["", ""] + [ds.var_label(n) for n in names],
                rows, ["a. Test distribution is Normal.", "b. Calculated from data.",
                       "c. Significance with the Lilliefors correction."] +
                (["d. Lower bound: the true significance is at least this value."] if lower else []), stub=2)


def _np_groups(eng, ds, body):
    deps, rest = split_by(body)
    deps = eng.varlist(deps, numeric=True)
    gvar, vals = group_spec(eng, " ".join(rest))
    return deps, gvar, vals


def _np_mw(eng, ds, body, b):
    deps, gvar, vals = _np_groups(eng, ds, body)
    if not vals or len(vals) != 2:
        raise SyntaxError_("M-W needs two group values, e.g. /M-W=y BY g(1 2)")
    for desc, g in ds.groups():
        gv = ds.clean(gvar, g)
        rrows, trows = [], {"Mann-Whitney U": [], "Wilcoxon W": [], "Z": [], "Asymp. Sig. (2-tailed)": []}
        for dep in deps:
            y = ds.numeric(dep, g)
            x1 = y[(gv == vals[0]) & y.notna()].to_numpy()
            x2 = y[(gv == vals[1]) & y.notna()].to_numpy()
            n1, n2 = len(x1), len(x2)
            allx = np.concatenate([x1, x2])
            r = st.rankdata(allx)
            r1, r2 = r[:n1].sum(), r[n1:].sum()
            for k, (v, nn, rs) in enumerate([(vals[0], n1, r1), (vals[1], n2, r2)]):
                rrows.append([ds.var_label(dep) if k == 0 else "", ds.value_label(gvar, v), fi(nn),
                              f(rs / nn, 2) if nn else "", f(rs, 2)])
            rrows.append(["", "Total", fi(n1 + n2), "", ""])
            if n1 == 0 or n2 == 0:
                for key in trows:
                    trows[key].append("")
                continue
            u1 = r1 - n1 * (n1 + 1) / 2
            u = min(u1, n1 * n2 - u1)
            w = r1 if (n1 < n2 or (n1 == n2)) else r2
            w = min(r1, r2) if n1 == n2 else w
            N = n1 + n2
            _, tc = np.unique(allx, return_counts=True)
            sd = math.sqrt(n1 * n2 / (N * (N - 1)) * ((N ** 3 - N) / 12 - ((tc ** 3 - tc) / 12).sum())) \
                if N > 1 else float("nan")
            z = (u - n1 * n2 / 2) / sd if sd else float("nan")
            trows["Mann-Whitney U"].append(f(u, 3))
            trows["Wilcoxon W"].append(f(w, 3))
            trows["Z"].append(f(z, 3))
            trows["Asymp. Sig. (2-tailed)"].append(fp(2 * st.norm.sf(abs(z))))
        b.table(T("Ranks", desc), ["", ds.var_label(gvar), "N", "Mean Rank", "Sum of Ranks"], rrows, stub=2)
        b.table(T("Test Statistics (Mann-Whitney)", desc), [""] + [ds.var_label(x) for x in deps],
                [[k] + v for k, v in trows.items()], [f"Grouping Variable: {ds.var_label(gvar)}"])


def _np_kw(eng, ds, body, b):
    deps, gvar, vals = _np_groups(eng, ds, body)
    for desc, g in ds.groups():
        gv = ds.clean(gvar, g)
        lv = levels(ds, gvar, g)
        if vals and len(vals) == 2:
            lv = [v for v in lv if vals[0] <= v <= vals[1]]
        rrows, trows = [], {"Kruskal-Wallis H": [], "df": [], "Asymp. Sig.": []}
        for dep in deps:
            y = ds.numeric(dep, g)
            samples = [y[(gv == v) & y.notna()].to_numpy() for v in lv]
            allx = np.concatenate(samples) if samples else np.array([])
            r = st.rankdata(allx)
            pos = 0
            for k, (v, s) in enumerate(zip(lv, samples)):
                rr = r[pos:pos + len(s)]
                pos += len(s)
                rrows.append([ds.var_label(dep) if k == 0 else "", ds.value_label(gvar, v), fi(len(s)),
                              f(rr.mean(), 2) if len(s) else ""])
            rrows.append(["", "Total", fi(len(allx)), ""])
            nonempty = [s for s in samples if len(s)]
            if len(nonempty) >= 2:
                H, p = st.kruskal(*nonempty)
                trows["Kruskal-Wallis H"].append(f(H, 3))
                trows["df"].append(fi(len(nonempty) - 1))
                trows["Asymp. Sig."].append(fp(p))
            else:
                for key in trows:
                    trows[key].append("")
        b.table(T("Ranks", desc), ["", ds.var_label(gvar), "N", "Mean Rank"], rrows, stub=2)
        b.table(T("Test Statistics (Kruskal-Wallis)", desc), [""] + [ds.var_label(x) for x in deps],
                [[k] + v for k, v in trows.items()], [f"Grouping Variable: {ds.var_label(gvar)}"])


def _np_wilcoxon(eng, ds, body, b):
    pairs = _pairs(eng, body)
    for desc, g in ds.groups():
        rrows, trows = [], {"Z": [], "Asymp. Sig. (2-tailed)": []}
        heads, foot = [], set()
        for a, c in pairs:
            xa, xc = ds.numeric(a, g), ds.numeric(c, g)
            ok = xa.notna() & xc.notna()
            dif = (xc[ok] - xa[ok]).to_numpy()
            nz = dif[dif != 0]
            r = st.rankdata(np.abs(nz))
            neg, pos = r[nz < 0], r[nz > 0]
            ties = int((dif == 0).sum())
            lab = f"{ds.var_label(c)} - {ds.var_label(a)}"
            heads.append(lab)
            rrows += [[lab, "Negative Ranks", fi(len(neg)), f(neg.mean(), 2) if len(neg) else ".00", f(neg.sum(), 2)],
                      ["", "Positive Ranks", fi(len(pos)), f(pos.mean(), 2) if len(pos) else ".00", f(pos.sum(), 2)],
                      ["", "Ties", fi(ties), "", ""], ["", "Total", fi(len(dif)), "", ""]]
            n = len(nz)
            if n == 0:
                trows["Z"].append("")
                trows["Asymp. Sig. (2-tailed)"].append("")
                continue
            _, tc = np.unique(np.abs(nz), return_counts=True)
            sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24 - ((tc ** 3 - tc) / 48).sum())
            tmin = min(neg.sum(), pos.sum())
            foot.add("Based on positive ranks." if pos.sum() < neg.sum() else "Based on negative ranks.")
            z = (tmin - n * (n + 1) / 4) / sd if sd else float("nan")
            trows["Z"].append(f(z, 3))
            trows["Asymp. Sig. (2-tailed)"].append(fp(2 * st.norm.sf(abs(z))))
        b.table(T("Ranks", desc), ["", "", "N", "Mean Rank", "Sum of Ranks"], rrows, stub=2)
        b.table(T("Test Statistics (Wilcoxon Signed Ranks)", desc), [""] + heads,
                [[k] + v for k, v in trows.items()], sorted(foot))


def friedman(ranks):
    """Friedman chi-square with tie correction from within-case ranks; also for two variables."""
    n, k = ranks.shape
    ties = sum(((c := np.unique(row, return_counts=True)[1]) ** 3 - c).sum() for row in ranks.to_numpy())
    corr = 1 - ties / (n * k * (k * k - 1))
    if corr <= 0:
        return float("nan"), float("nan")
    chi = (12 / (n * k * (k + 1)) * (ranks.sum() ** 2).sum() - 3 * n * (k + 1)) / corr
    return chi, st.chi2.sf(chi, k - 1)


def _np_friedman(eng, ds, body, b):
    names = eng.varlist(body, numeric=True)
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in names}, axis=1).dropna()
        if len(data) < 2 or len(names) < 2:
            continue
        ranks = data.rank(axis=1)
        b.table(T("Ranks (Friedman)", desc), ["", "Mean Rank"],
                [[ds.var_label(c), f(ranks[c].mean(), 2)] for c in names])
        chi, p = friedman(ranks)
        b.table(T("Test Statistics (Friedman)", desc), ["", "Value"],
                [["N", fi(len(data))], ["Chi-Square", f(chi, 3)], ["df", fi(len(names) - 1)],
                 ["Asymp. Sig.", fp(p)]])


# ---------------------------------------------------------------- GRAPH
AGG = {"MEAN": "mean", "MEDIAN": "median", "SUM": "sum", "MIN": "min", "MAX": "max"}


def case_numbers(rows):
    """Case numbers as shown in the Data View (weighted analyses repeat cases)."""
    return [int(i) + 1 for i in (rows["__row__"] if "__row__" in rows else rows.index)]


def _agg_spec(eng, spec):
    m = re.match(r"^\s*(COUNT|PCT|N|(MEAN|MEDIAN|SUM|MIN|MAX)\s*\(\s*([^)]+?)\s*\))\s+BY\s+(\S+)"
                 r"(?:\s+BY\s+(\S+))?\s*$", spec, re.I)
    if not m:
        raise SyntaxError_(f"Cannot read chart specification: {spec}")
    func = (m.group(2) or m.group(1)).upper()
    yvar = eng.var(m.group(3)) if m.group(3) else None
    return func, yvar, eng.var(m.group(4)), eng.var(m.group(5)) if m.group(5) else None


def _aggregate(ds, func, yvar, x, grp, g):
    xs = ds.clean(x, g)
    ok = xs.notna()
    y = ds.numeric(yvar, g) if yvar else None
    if y is not None:
        ok &= y.notna()
    gs = ds.clean(grp, g) if grp else None
    if gs is not None:
        ok &= gs.notna()
    xl = levels(ds, x, g.loc[ok])
    gl = levels(ds, grp, g.loc[ok]) if grp else [None]
    series = []
    for gv in gl:
        vals = []
        for xv in xl:
            sel = ok & (xs == xv) & ((gs == gv) if grp else True)
            if func in ("COUNT", "N"):
                vals.append(float(sel.sum()))
            elif func == "PCT":
                base = ok.sum()
                vals.append(100 * float(sel.sum()) / base if base else 0)
            else:
                vals.append(float(getattr(y[sel], AGG[func])()) if sel.any() else float("nan"))
        series.append((ds.value_label(grp, gv) if grp else "", vals))
    return [ds.value_label(x, v) for v in xl], series


def _ylabel(ds, func, yvar):
    if func in ("COUNT", "N"):
        return "Count"
    if func == "PCT":
        return "Percent"
    return f"{func.title()} {ds.var_label(yvar)}"


def graph(eng, rest, b):
    ds = eng.ds
    subs = subcommands(rest)
    d = {k: v for k, v in subs}
    title = unquote(d.get("TITLE", "").strip()) if "TITLE" in d else None
    fit = "FITLINE" in d
    for name, body in subs:
        if name in ("TITLE", "SUBTITLE", "FOOTNOTE", "FITLINE", "MISSING", "INTERVAL"):
            continue
        opt = ""
        mo = re.match(r"^\(([^)]*)\)\s*(.*)$", body, re.S)
        if mo:
            opt, body = mo.group(1).upper(), mo.group(2)
        for desc, g in ds.groups():
            spec = None
            if name in ("BAR", "LINE", "PIE"):
                func, yvar, x, grp = _agg_spec(eng, body)
                cats, series = _aggregate(ds, func, yvar, x, grp, g)
                typ = {"BAR": "bar", "LINE": "line", "PIE": "pie"}[name]
                dflt = f"{_ylabel(ds, func, yvar)} by {ds.var_label(x)}" + (f" by {ds.var_label(grp)}" if grp else "")
                spec = {"type": typ, "cats": cats, "series": series, "xlabel": ds.var_label(x),
                        "ylabel": _ylabel(ds, func, yvar), "title": title or dflt,
                        "legend_title": ds.var_label(grp) if grp else None,
                        "stacked": "stack" if typ == "bar" and "STACK" in opt and grp else None}
            elif name == "HISTOGRAM":
                v = eng.var(body.strip().split()[0])
                spec = {"type": "hist", "values": ds.numeric(v, g).dropna().tolist(),
                        "normal": "NORMAL" in opt, "xlabel": ds.var_label(v),
                        "title": title or ds.var_label(v)}
            elif name == "SCATTERPLOT":
                t = tokens(body)
                ups = [x.upper() for x in t]
                if "WITH" not in ups:
                    raise SyntaxError_("SCATTERPLOT needs x WITH y")
                i = ups.index("WITH")
                xv, yv = eng.var(t[i - 1]), eng.var(t[i + 1])
                grp = eng.var(t[ups.index("BY") + 1]) if "BY" in ups else None
                xs, ys = ds.numeric(xv, g), ds.numeric(yv, g)
                ok = xs.notna() & ys.notna()
                groups, cases = [], []
                if grp:
                    gs = ds.clean(grp, g)
                    for lv in levels(ds, grp, g.loc[ok]):
                        sel = ok & (gs == lv)
                        groups.append((ds.value_label(grp, lv), xs[sel].tolist(), ys[sel].tolist()))
                        cases.append(case_numbers(g.loc[sel]))
                else:
                    groups.append(("", xs[ok].tolist(), ys[ok].tolist()))
                    cases.append(case_numbers(g.loc[ok]))
                spec = {"type": "scatter", "groups": groups, "cases": cases, "fit": fit, "xlabel": ds.var_label(xv),
                        "ylabel": ds.var_label(yv), "legend_title": ds.var_label(grp) if grp else None,
                        "title": title or f"{ds.var_label(yv)} by {ds.var_label(xv)}"}
            elif name == "ERRORBAR":
                cm = re.search(r"CI\s*(\d+)", opt)
                conf = float(cm.group(1)) / 100 if cm else 0.95
                ys, xs = split_by(body)
                yv, xv = eng.var(ys[0]), eng.var(xs[0])
                y, xx = ds.numeric(yv, g), ds.clean(xv, g)
                cats, means_, lo, hi = [], [], [], []
                for lv in levels(ds, xv, g):
                    v = y[(xx == lv) & y.notna()]
                    if len(v) < 2:
                        continue
                    se = v.std() / math.sqrt(len(v))
                    tc = tcrit(conf, len(v) - 1)
                    cats.append(ds.value_label(xv, lv))
                    means_.append(v.mean())
                    lo.append(v.mean() - tc * se)
                    hi.append(v.mean() + tc * se)
                spec = {"type": "errorbar", "cats": cats, "means": means_, "lo": lo, "hi": hi,
                        "xlabel": ds.var_label(xv), "ylabel": f"{conf * 100:g}% CI {ds.var_label(yv)}",
                        "title": title or f"Mean {ds.var_label(yv)} by {ds.var_label(xv)}"}
            elif name == "BOXPLOT":
                ys, xs = split_by(body)
                yv = eng.var(ys[0])
                y = ds.numeric(yv, g)
                if xs:
                    xv = eng.var(xs[0])
                    xx = ds.clean(xv, g)
                    parts = [(ds.value_label(xv, lv), (xx == lv) & y.notna()) for lv in levels(ds, xv, g)]
                else:
                    xv, parts = None, [(ds.var_label(yv), y.notna())]
                groups = [(nm, y[sel].tolist()) for nm, sel in parts]
                spec = {"type": "box", "groups": groups, "cases": [case_numbers(g.loc[sel]) for _, sel in parts],
                        "xlabel": ds.var_label(xv) if xv else "", "ylabel": ds.var_label(yv), "title": title or ds.var_label(yv)}
            else:
                raise SyntaxError_(f"Unsupported chart type: {name}")
            if desc:
                spec["title"] = T(spec["title"], desc)
            b.chart(spec)
