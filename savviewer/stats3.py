"""Batch 2 procedures:
SURVIVAL (life tables), PPLOT, PLUM, NOMREG, GENLIN, GLM multivariate / repeated measures,
MIXED, ACF / PACF / CCF, EXSMOOTH, SEASON and ARIMA.
Each procedure takes (engine, command-body, output-block), like those in stats.py."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import optimize, stats as st

from .stats import T, conf_level, f, fi, first, fp, levels, pct, split_by
from .stats2 import _kw, _save_var, _status_spec, _store, _zc
from .syntax import SyntaxError_, sub_dict, tokens
from .data import exp as safe_exp


def _num(text, key, default):
    m = re.search(rf"{key}\s*\(\s*([-\d.eE]+)\s*\)", text or "", re.I)
    return float(m.group(1)) if m else default


def _main_vars(eng, text):
    """'dep BY f1 f2 WITH c1 c2' -> (deps, factors, covariates)"""
    tk = tokens(text)
    ups = [t.upper() for t in tk]
    ib = ups.index("BY") if "BY" in ups else None
    iw = ups.index("WITH") if "WITH" in ups else None
    stop = min(i for i in (ib, iw, len(tk)) if i is not None)
    deps = eng.varlist(tk[:stop])
    facs = eng.varlist(tk[ib + 1:iw if iw and iw > ib else len(tk)]) if ib is not None else []
    covs = eng.varlist(tk[iw + 1:ib if ib and ib > iw else len(tk)], numeric=True) if iw is not None else []
    return deps, facs, covs


MAX_PARAMS = 1000


def many_levels(levs, n):
    """Advice when a continuous variable seems to have been used as a factor."""
    many = [v for v, lv in levs.items() if len(lv) > max(10, n / 20)]
    if not many:
        return "Remove some effects or interactions."
    return (f"{', '.join(many)} {'has' if len(many) == 1 else 'have'} many different values: a measurement such as age "
            "belongs under Covariates, or can be grouped first with Transform > Visual binning.")


def _ind_design(data, facs, covs, levs, intercept=True, terms=None):
    """Indicator (dummy) coding with the LAST level redundant, as in GLM-type procedures.
    Returns X (without redundant columns), parameter names, term -> columns and the list of
    full parameter names with a 'redundant' flag (for parameter tables)."""
    n = len(data)
    terms = terms or [(v,) for v in facs] + [(c,) for c in covs]
    size = sum(math.prod(len(levs[v]) for v in t if v in facs) for t in terms)
    if size > MAX_PARAMS:
        raise SyntaxError_(f"This model would need {size:,} parameters, which is too many to estimate. "
                           + many_levels(levs, n))
    ind = {(v, l): (data[v].to_numpy() == l).astype(float) for v in facs for l in levs[v]}
    ind.update({(v, None): data[v].to_numpy(float) for t in terms for v in t if v not in facs})
    cols, names, tcols, full = [], [], {}, []
    if intercept:
        cols.append(np.ones(n))
        names.append("Intercept")
        full.append(("Intercept", False, 0))
    for term in terms:
        start = len(cols)
        parts = [[]]
        for v in term:
            if v in facs:
                parts = [p + [(v, l)] for p in parts for l in levs[v]]
            else:
                parts = [p + [(v, None)] for p in parts]
        for p in parts:
            red = any(l is not None and l == levs[v][-1] for v, l in p)
            col = np.ones(n)
            for v, l in p:
                col = col * ind[v, l]
            label = "*".join(f"[{v}={l}]" if l is not None else v for v, l in p)
            full.append((label, red, len(cols) if not red else None))
            if not red:
                cols.append(col)
                names.append(label)
        tcols[term] = list(range(start, len(cols)))
    X = np.column_stack(cols) if cols else np.empty((n, 0))
    return X, names, tcols, full


# ================================================================ SURVIVAL (life tables)
def survival(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    tab = first(d, "TABLES", "")
    left, right = split_by(tab)
    if not left:
        raise SyntaxError_("SURVIVAL needs /TABLES=time [BY factor(min max)]")
    tvar = eng.var(left[0])
    fac, frange = None, None
    if right:
        m = re.match(r"^\s*(\S+?)\s*\((.*)\)\s*$", " ".join(right))
        fac = eng.var(m.group(1) if m else right[0])
        if m:
            nums = [float(x) for x in tokens(m.group(2)) if x != ","]
            frange = (nums[0], nums[-1])
    iv = first(d, "INTERVAL", "")
    m = re.search(r"THRU\s+([\d.]+)\s+BY\s+([\d.]+)", iv, re.I)
    if not m:
        raise SyntaxError_("SURVIVAL needs /INTERVAL=THRU max BY width")
    tmax, width = float(m.group(1)), float(m.group(2))
    svar, is_event = _status_spec(eng, re.sub(r"(?i)\s+FOR\s+.*$", "", first(d, "STATUS")))
    plots = _kw(d, "PLOTS", "PLOT")
    compare = "COMPARE" in d
    edges = np.arange(0, tmax + width / 2, width)
    for desc, g in ds.groups():
        tt = ds.numeric(tvar, g)
        sv = ds.clean(svar, g)
        ok = tt.notna() & sv.notna() & (tt >= 0)
        fv = ds.numeric(fac, g) if fac else pd.Series(0.0, index=g.index)
        if fac:
            ok &= fv.notna()
            if frange:
                ok &= fv.between(*frange)
        t = tt[ok].to_numpy(float)
        e = is_event(sv[ok]).to_numpy(bool)
        fa = fv[ok].to_numpy()
        flevs = sorted(pd.unique(fa))
        series = {k: [] for k in ("SURVIVAL", "HAZARD", "DENSITY", "LOGSURV", "OMS")}
        for lv in flevs:
            m_ = fa == lv
            ti, ei = t[m_], e[m_]
            name = ds.value_label(fac, lv) if fac else "Overall"
            rows = []
            S, xs, ys, hz, dn = 1.0, [], [], [], []
            var_sum = 0.0
            for j, lo in enumerate(edges):
                hi = edges[j + 1] if j + 1 < len(edges) else np.inf
                entering = int((ti >= lo).sum())
                if entering == 0:
                    break
                inside = (ti >= lo) & (ti < hi)
                wd = int((inside & ~ei).sum())
                term = int((inside & ei).sum())
                exposed = entering - wd / 2
                q = term / exposed if exposed > 0 else 0.0
                p = 1 - q
                S_end = S * p
                w = (hi - lo) if np.isfinite(hi) else float("nan")
                dens = (S - S_end) / w if np.isfinite(hi) else float("nan")
                hazard = 2 * q / (w * (1 + p)) if np.isfinite(hi) and (1 + p) else float("nan")
                if exposed > 0 and p > 0:
                    var_sum += q / (exposed * p)
                se_S = S_end * math.sqrt(var_sum) if p > 0 else 0.0
                se_d = (S * q / w) * math.sqrt(
                    (var_sum - (q / (exposed * p) if p > 0 else 0)) + p / (exposed * q)) if np.isfinite(hi) and q > 0 and exposed > 0 else 0.0
                se_h = hazard * math.sqrt((1 - (w * hazard / 2) ** 2) / (exposed * q)) if np.isfinite(hi) and q > 0 else 0.0
                rows.append([f(lo, 1), fi(entering), fi(wd), f(exposed, 3), fi(term), f(q, 4), f(p, 4),
                             f(S_end, 4), f(se_S, 4), f(dens, 4), f(se_d, 4), f(hazard, 4), f(se_h, 4)])
                xs.append(lo)
                ys.append(S)
                hz.append(hazard)
                dn.append(dens)
                S = S_end
            # median survival time (linear interpolation, life-table rule)
            med = float("nan")
            Ss = [1.0] + [float(r[7]) for r in rows]
            for j in range(len(rows)):
                if Ss[j] >= 0.5 > Ss[j + 1] or (Ss[j + 1] == 0.5):
                    lo = edges[j]
                    med = lo + (edges[j + 1] - lo) * (Ss[j] - 0.5) / (Ss[j] - Ss[j + 1]) if Ss[j] != Ss[j + 1] else lo
                    break
            b.table(T(f"Life Table — {ds.var_label(fac) + ' = ' + name if fac else ds.var_label(tvar)}", desc),
                    ["Interval Start Time", "Number Entering Interval", "Number Withdrawing during Interval",
                     "Number Exposed to Risk", "Number of Terminal Events", "Proportion Terminating",
                     "Proportion Surviving", "Cumulative Proportion Surviving at End of Interval", "Std. Error",
                     "Probability Density", "Std. Error", "Hazard Rate", "Std. Error"], rows,
                    [f"The median survival time is {f(med, 2) if not math.isnan(med) else 'not reached (more than half survive the last interval)'}."],
                    stub=1)
            xs2 = xs + [xs[-1] + width] if xs else xs
            Sc = ys + [S] if ys else ys
            series["SURVIVAL"].append({"name": name, "x": xs2, "y": Sc, "step": False, "marker": False})
            series["OMS"].append({"name": name, "x": xs2, "y": [1 - v for v in Sc]})
            series["LOGSURV"].append({"name": name, "x": xs2, "y": [math.log(v) if v > 0 else float("nan") for v in Sc]})
            series["HAZARD"].append({"name": name, "x": xs, "y": hz})
            series["DENSITY"].append({"name": name, "x": xs, "y": dn})
        if fac and compare and len(flevs) > 1:
            W, V, df_ = _gehan(t, e, fa, flevs)
            b.table(T("Comparisons for Control Variable (Wilcoxon (Gehan) Statistic)", desc),
                    ["Wilcoxon (Gehan) Statistic", "df", "Sig."], [[f(W, 3), fi(df_), fp(st.chi2.sf(W, df_))]],
                    ["Overall comparison of the levels of " + ds.var_label(fac) + "."], stub=0)
            mr = [[ds.value_label(fac, lv), fi((fa == lv).sum()), fi((e & (fa == lv)).sum()),
                   fi((~e & (fa == lv)).sum()), f(V[i], 3)] for i, lv in enumerate(flevs)]
            b.table(T("Mean Scores", desc), [ds.var_label(fac), "Total N", "Uncensored", "Censored", "Mean Score"], mr)
        for kind, title, yl in (("SURVIVAL", "Survival Function", "Cum Survival"),
                                ("OMS", "One Minus Survival Function", "1 - Cum Survival"),
                                ("LOGSURV", "Log Survival Function", "Log Cum Survival"),
                                ("HAZARD", "Hazard Function", "Hazard Rate"),
                                ("DENSITY", "Density Function", "Density")):
            if kind in plots or ("ALL" in plots):
                b.chart({"type": "lines", "series": series[kind], "title": T(title, desc),
                         "xlabel": ds.var_label(tvar), "ylabel": yl})


def _gehan(t, e, grp, levs):
    """Gehan generalized Wilcoxon for k groups (Lee-Desu form, used by SURVIVAL)."""
    n = len(t)
    U = np.zeros(n)
    for i in range(n):
        shorter = e & ((t < t[i]) | ((t == t[i]) & ~e[i]))
        longer = ((t > t[i]) | ((t == t[i]) & ~e)) if e[i] else np.zeros(n, bool)
        U[i] = shorter.sum() - longer.sum()
    S = np.array([U[grp == lv].sum() for lv in levs])
    nk = np.array([(grp == lv).sum() for lv in levs])
    s2 = (U ** 2).sum()
    W = float((S ** 2 / nk).sum() * (n - 1) / s2) if s2 else float("nan")
    return W, S / nk, len(levs) - 1


# ================================================================ PPLOT
def pplot(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    vs = eng.varlist(re.sub(r"(?i)^\s*VARIABLES\s*=?\s*", "", first(d, "", "VARIABLES")), numeric=True)
    if not vs:
        raise SyntaxError_("PPLOT needs /VARIABLES=")
    typ = (first(d, "TYPE", default="Q-Q").strip().upper() or "Q-Q").replace("QQ", "Q-Q").replace("PP", "P-P")
    dist = (first(d, "DIST", default="NORMAL").split() or ["NORMAL"])[0].upper()
    frac = (first(d, "FRACTION", default="BLOM").split() or ["BLOM"])[0].upper()
    aoff = {"BLOM": (3 / 8, 1 / 4), "RANKIT": (0.5, 0.0), "TUKEY": (1 / 3, 1 / 3), "VW": (0.0, 1.0)}[frac]
    for desc, g in ds.groups():
        for v in vs:
            x = np.sort(ds.numeric(v, g).dropna().to_numpy(float))
            n = len(x)
            if n < 3:
                continue
            r = st.rankdata(x)
            p = (r - aoff[0]) / (n + aoff[1])
            if dist == "NORMAL":
                loc, sc = x.mean(), x.std(ddof=1)
                ppf = lambda q: st.norm.ppf(q, loc, sc)  # noqa: E731
                cdf = lambda z: st.norm.cdf(z, loc, sc)  # noqa: E731
                params = [["Normal Distribution", "Location", f(loc, 3)], ["", "Scale", f(sc, 3)]]
            elif dist == "EXPONENTIAL":
                lam = 1 / x.mean()
                ppf = lambda q: st.expon.ppf(q, scale=1 / lam)  # noqa: E731
                cdf = lambda z: st.expon.cdf(z, scale=1 / lam)  # noqa: E731
                params = [["Exponential Distribution", "Scale", f(lam, 3)]]
            elif dist == "UNIFORM":
                lo, hi = x.min(), x.max()
                ppf = lambda q: st.uniform.ppf(q, lo, hi - lo)  # noqa: E731
                cdf = lambda z: st.uniform.cdf(z, lo, hi - lo)  # noqa: E731
                params = [["Uniform Distribution", "Minimum", f(lo, 3)], ["", "Maximum", f(hi, 3)]]
            elif dist == "LNORMAL":
                lx = np.log(x[x > 0])
                mu, sg = lx.mean(), lx.std(ddof=1)
                ppf = lambda q: st.lognorm.ppf(q, sg, scale=safe_exp(mu))  # noqa: E731
                cdf = lambda z: st.lognorm.cdf(z, sg, scale=safe_exp(mu))  # noqa: E731
                params = [["Lognormal Distribution", "Scale", f(safe_exp(mu), 3)], ["", "Shape", f(sg, 3)]]
            else:
                raise SyntaxError_(f"PPLOT: distribution {dist} is not supported (NORMAL, EXPONENTIAL, UNIFORM, LNORMAL)")
            b.table(T(f"Estimated Distribution Parameters — {ds.var_label(v)}", desc), ["", "", ds.var_label(v)],
                    params + [["", "Proportion estimation formula", f"{frac.title()}'s"]], stub=2)
            if "Q" in typ:
                exp_ = ppf(p)
                b.chart({"type": "lines", "points": [x.tolist(), exp_.tolist()],
                         "series": [{"name": "Reference", "x": [x.min(), x.max()], "y": [x.min(), x.max()]}],
                         "title": T(f"{dist.title()} Q-Q Plot of {ds.var_label(v)}", desc),
                         "xlabel": "Observed Value", "ylabel": f"Expected {dist.title()} Value"})
                dev = x - exp_
                b.chart({"type": "lines", "points": [x.tolist(), dev.tolist()], "series": [], "hline": 0,
                         "title": T(f"Detrended {dist.title()} Q-Q Plot of {ds.var_label(v)}", desc),
                         "xlabel": "Observed Value", "ylabel": "Deviation from " + dist.title()})
            else:
                b.chart({"type": "lines", "points": [p.tolist(), cdf(x).tolist()],
                         "series": [{"name": "Reference", "x": [0, 1], "y": [0, 1]}],
                         "title": T(f"{dist.title()} P-P Plot of {ds.var_label(v)}", desc),
                         "xlabel": "Observed Cum Prob", "ylabel": "Expected Cum Prob"})


# ================================================================ helpers for ML models
def _newton(fun, x0, maxit=100, tol=1e-8):
    """Maximize fun(x) -> (ll, grad, hess) with Newton-Raphson + step halving."""
    x = np.asarray(x0, float).copy()
    ll, g, H = fun(x)
    it = 0
    for it in range(1, maxit + 1):
        try:
            step = np.linalg.solve(-H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(-H) @ g
        half = 1.0
        while True:
            xn = x + half * step
            lln, gn, Hn = fun(xn)
            if np.isfinite(lln) and lln >= ll - 1e-12:
                break
            half /= 2
            if half < 1e-8:
                return x, ll, g, H, it
        conv = abs(lln - ll) <= tol * (abs(ll) + 1e-6) and np.max(np.abs(xn - x), initial=0) < 1e-6
        x, ll, g, H = xn, lln, gn, Hn
        if conv:
            break
    return x, ll, g, H, it


def _num_hess(fun, x, eps=1e-5):
    """Gradient and Hessian of a scalar function by central differences."""
    k = len(x)
    g = np.zeros(k)
    H = np.zeros((k, k))
    f0 = fun(x)
    h = eps * np.maximum(1, np.abs(x))
    for i in range(k):
        e = np.zeros(k)
        e[i] = h[i]
        fp_, fm_ = fun(x + e), fun(x - e)
        g[i] = (fp_ - fm_) / (2 * h[i])
        H[i, i] = (fp_ - 2 * f0 + fm_) / h[i] ** 2
        for j in range(i):
            e2 = np.zeros(k)
            e2[j] = h[j]
            H[i, j] = H[j, i] = (fun(x + e + e2) - fun(x + e - e2) - fun(x - e + e2) + fun(x - e - e2)) / (4 * h[i] * h[j])
    return f0, g, H


def _pseudo_r2(ll, ll0, n):
    cs = 1 - safe_exp(2 * (ll0 - ll) / n)
    nk = cs / (1 - safe_exp(2 * ll0 / n))
    mf = 1 - ll / ll0 if ll0 else float("nan")
    return [["Cox and Snell", f(cs, 3)], ["Nagelkerke", f(nk, 3)], ["McFadden", f(mf, 3)]]


def _model_data(eng, ds, g, dep, facs, covs, numeric_dep=False):
    cols = {dep: ds.numeric(dep, g) if numeric_dep else ds.clean(dep, g)}
    for v in facs:
        cols[v] = ds.clean(v, g)
    for c in covs:
        cols[c] = ds.numeric(c, g)
    data = pd.concat(cols, axis=1)
    return data.dropna()


def _labels(ds, full):
    """Replace raw variable names in design labels with [var=label]."""
    out = []
    for lab, red, col in full:
        def rep(m):
            v, l = m.group(1), m.group(2)
            try:
                val = float(l) if re.fullmatch(r"-?[\d.]+(e-?\d+)?", l) else l
            except ValueError:
                val = l
            return f"[{v}={ds.value_label(v, val)}]"
        out.append((re.sub(r"\[([^=\]]+)=([^\]]*)\]", rep, lab), red, col))
    return out


# ================================================================ PLUM (ordinal regression)
LINKS = {
    "LOGIT": (st.logistic.cdf, st.logistic.pdf),
    "PROBIT": (st.norm.cdf, st.norm.pdf),
    "CLOGLOG": (lambda x: 1 - np.exp(-np.exp(x)), lambda x: np.exp(x - np.exp(x))),
    "NLOGLOG": (lambda x: np.exp(-np.exp(-x)), lambda x: np.exp(-x - np.exp(-x))),
    "CAUCHIT": (st.cauchy.cdf, st.cauchy.pdf),
}


def _plum_fit(yk, X, K, link):
    F, _ = LINKS[link]
    n, p = X.shape

    def nll(par):
        th, be = par[:K - 1], par[K - 1:]
        eta = X @ be if p else np.zeros(n)
        up = np.where(yk < K - 1, F(th[np.minimum(yk, K - 2)] - eta), 1.0)
        lo = np.where(yk > 0, F(th[np.maximum(yk - 1, 0)] - eta), 0.0)
        pr = np.clip(up - lo, 1e-300, None)
        return float(np.log(pr).sum())

    cum = np.cumsum(np.bincount(yk, minlength=K))[:-1] / n
    inv = {"LOGIT": st.logistic.ppf, "PROBIT": st.norm.ppf, "CAUCHIT": st.cauchy.ppf,
           "CLOGLOG": lambda q: np.log(-np.log(1 - q)), "NLOGLOG": lambda q: -np.log(-np.log(q))}[link]
    x0 = np.concatenate([inv(np.clip(cum, 1e-6, 1 - 1e-6)), np.zeros(p)])
    res = optimize.minimize(lambda z: -nll(z), x0, method="BFGS", options={"gtol": 1e-8, "maxiter": 2000})
    par = res.x
    ll, _, H = _num_hess(nll, par)
    return par, ll, H


def plum(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    dep, facs, covs = _main_vars(eng, first(d, ""))
    if len(dep) != 1:
        raise SyntaxError_("PLUM needs one ordinal dependent: PLUM y BY f WITH x")
    dep = dep[0]
    link = (first(d, "LINK", default="LOGIT").split() or ["LOGIT"])[0].upper()
    if link not in LINKS:
        raise SyntaxError_("LINK must be LOGIT, PROBIT, CLOGLOG, NLOGLOG or CAUCHIT")
    prints = _kw(d, "PRINT") or {"FIT", "PARAMETER", "SUMMARY"}
    conf = conf_level(d)
    z = _zc(conf)
    for desc, g in ds.groups():
        data = _model_data(eng, ds, g, dep, facs, covs)
        n = len(data)
        ylev = levels(ds, dep, data)
        K = len(ylev)
        if K < 2 or n < 3:
            b.text("Warning", "The dependent variable needs at least two observed categories.")
            continue
        yk = np.searchsorted(np.array(ylev, dtype=object), data[dep].to_numpy()) if False else \
            data[dep].map({l: i for i, l in enumerate(ylev)}).to_numpy(int)
        levs = {v: levels(ds, v, data) for v in facs}
        X, names, tcols, full = _ind_design(data, facs, covs, levs, intercept=False)
        b.table(T("Case Processing Summary", desc), ["", "", "N", "Marginal Percentage"],
                [[ds.var_label(dep) if i == 0 else "", ds.value_label(dep, l), fi((yk == i).sum()),
                  pct(100 * (yk == i).mean()) + "%"] for i, l in enumerate(ylev)] +
                [[ds.var_label(v) if j == 0 else "", ds.value_label(v, l), fi((data[v] == l).sum()),
                  pct(100 * (data[v] == l).mean()) + "%"] for v in facs for j, l in enumerate(levs[v])] +
                [["Valid", "", fi(n), "100.0%"], ["Missing", "", fi(len(g) - n), ""]], stub=2)
        par0, ll0, _ = _plum_fit(yk, np.empty((n, 0)), K, link)
        par, ll, H = _plum_fit(yk, X, K, link)
        p = X.shape[1]
        chi = 2 * (ll - ll0)
        if "FIT" in prints or "SUMMARY" in prints:
            b.table(T("Model Fitting Information", desc), ["Model", "-2 Log Likelihood", "Chi-Square", "df", "Sig."],
                    [["Intercept Only", f(-2 * ll0, 3), "", "", ""],
                     ["Final", f(-2 * ll, 3), f(chi, 3), fi(p), fp(st.chi2.sf(chi, p))]], [f"Link function: {link.title()}."])
        # Pearson / deviance goodness of fit over covariate patterns
        if "FIT" in prints:
            pat = pd.DataFrame(X).round(10).astype(str).agg("|".join, axis=1) if p else pd.Series("all", index=range(n))
            F_ = LINKS[link][0]
            eta = X @ par[K - 1:] if p else np.zeros(n)
            th = par[:K - 1]
            cp = np.column_stack([F_(th[j] - eta) for j in range(K - 1)] + [np.ones(n)])
            pr = np.diff(np.column_stack([np.zeros(n), cp]), axis=1)
            dfp = pd.DataFrame(pr)
            dfp["pat"] = pat.to_numpy()
            obs = pd.crosstab(dfp["pat"], yk).reindex(columns=range(K), fill_value=0)
            tot = obs.sum(axis=1)
            exp_ = dfp.groupby("pat")[list(range(K))].mean().loc[obs.index].to_numpy() * tot.to_numpy()[:, None]
            o = obs.to_numpy(float)
            pear = float(((o - exp_) ** 2 / np.clip(exp_, 1e-300, None)).sum())
            dev = float(2 * (o[o > 0] * np.log(o[o > 0] / exp_[o > 0])).sum())
            dfg = len(obs) * (K - 1) - (K - 1 + p)
            b.table(T("Goodness-of-Fit", desc), ["", "Chi-Square", "df", "Sig."],
                    [["Pearson", f(pear, 3), fi(dfg), fp(st.chi2.sf(pear, dfg)) if dfg > 0 else ""],
                     ["Deviance", f(dev, 3), fi(dfg), fp(st.chi2.sf(dev, dfg)) if dfg > 0 else ""]],
                    [f"Link function: {link.title()}."] + (["Many cells have small expected counts; these statistics "
                                                           "can be unreliable with continuous covariates."] if covs else []))
            b.table(T("Pseudo R-Square", desc), ["", ""], _pseudo_r2(ll, ll0, n), [f"Link function: {link.title()}."])
        if "PARAMETER" in prints:
            cov = np.linalg.pinv(-H)
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
            rows = []
            for j in range(K - 1):
                rows.append(["Threshold", f"[{ds.var_label(dep)} = {ds.value_label(dep, ylev[j])}]"] + _est_row(par[j], se[j], z))
            fl = _labels(ds, full)
            for lab, red, col in fl:
                if red:
                    rows.append(["Location" if not rows or rows[-1][0] != "Location" and all(r[0] != "Location" for r in rows) else "",
                                 lab, "0(a)", "", "", "0", "", "", ""])
                else:
                    rows.append(["Location" if all(r[0] != "Location" for r in rows) else "", lab] +
                                _est_row(par[K - 1 + col], se[K - 1 + col], z))
            b.table(T("Parameter Estimates", desc),
                    ["", "", "Estimate", "Std. Error", "Wald", "df", "Sig.", f"{conf * 100:g}% CI Lower", "Upper"], rows,
                    [f"Link function: {link.title()}.", "a. Redundant parameter, fixed at 0."]
                    if any(r for _, r, _ in full) else [f"Link function: {link.title()}."], stub=2)
        if "TPARALLEL" in prints and p and K > 2:
            # general (non-parallel) model: separate slopes per threshold
            def nll_g(par_):
                th = par_[:K - 1]
                B = par_[K - 1:].reshape(K - 1, p)
                cp = np.column_stack([LINKS[link][0](th[j] - X @ B[j]) for j in range(K - 1)] + [np.ones(n)])
                pr = np.diff(np.column_stack([np.zeros(n), cp]), axis=1)
                return float(np.log(np.clip(pr[np.arange(n), yk], 1e-300, None)).sum())
            x0 = np.concatenate([par[:K - 1], np.tile(par[K - 1:], K - 1)])
            r_ = optimize.minimize(lambda z_: -nll_g(z_), x0, method="BFGS", options={"gtol": 1e-7, "maxiter": 4000})
            llg = -r_.fun
            c2 = max(2 * (llg - ll), 0)
            dfp_ = p * (K - 2)
            b.table(T("Test of Parallel Lines", desc), ["Model", "-2 Log Likelihood", "Chi-Square", "df", "Sig."],
                    [["Null Hypothesis", f(-2 * ll, 3), "", "", ""], ["General", f(-2 * llg, 3), f(c2, 3), fi(dfp_),
                                                                      fp(st.chi2.sf(c2, dfp_))]],
                    ["The null hypothesis states that the location parameters (slope coefficients) are the same "
                     "across response categories.", f"Link function: {link.title()}."])


def _est_row(est, se, z):
    w = (est / se) ** 2 if se > 0 else float("nan")
    return [f(est, 3), f(se, 3), f(w, 3), "1", fp(st.chi2.sf(w, 1)), f(est - z * se, 3), f(est + z * se, 3)]


# ================================================================ NOMREG (multinomial logistic)
def _mnl(yk, X, K, ref):
    n, p = X.shape
    others = [k for k in range(K) if k != ref]
    Y = np.zeros((n, K))
    Y[np.arange(n), yk] = 1

    def fun(beta):
        B = beta.reshape(K - 1, p)
        eta = np.zeros((n, K))
        eta[:, others] = X @ B.T
        eta -= eta.max(axis=1, keepdims=True)
        P = np.exp(eta)
        P /= P.sum(axis=1, keepdims=True)
        ll = float((Y * np.log(np.clip(P, 1e-300, None))).sum())
        R = (Y - P)[:, others]
        g = (R.T @ X).ravel()
        Po = P[:, others]
        H = np.zeros(((K - 1) * p, (K - 1) * p))
        for a in range(K - 1):
            for c in range(K - 1):
                w = Po[:, a] * ((a == c) - Po[:, c])
                H[a * p:(a + 1) * p, c * p:(c + 1) * p] = -(X * w[:, None]).T @ X
        return ll, g, H

    beta, ll, g, H, it = _newton(fun, np.zeros((K - 1) * p))
    return beta.reshape(K - 1, p), ll, H, it, fun


def nomreg(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    tk = tokens(first(d, ""))
    m_ref = re.match(r"^\s*(\S+?)\s*\((.*)\)\s*$", tk[0] if tk else "") if tk else None
    dep_txt = first(d, "")
    m = re.match(r"^\s*(\S+?)\s*\(\s*BASE\s*=\s*(\w+)\s*\)", dep_txt, re.I)
    base = None
    if m:
        dep_txt = dep_txt[:m.start()] + m.group(1) + dep_txt[m.end():]
        base = m.group(2).upper()
    del m_ref
    dep, facs, covs = _main_vars(eng, dep_txt)
    if len(dep) != 1:
        raise SyntaxError_("NOMREG needs one dependent: NOMREG y (BASE=LAST) BY f WITH x")
    dep = dep[0]
    prints = _kw(d, "PRINT") or {"PARAMETER", "SUMMARY", "LRT", "FIT", "CLASSTABLE"}
    conf = conf_level(d)
    z = _zc(conf)
    for desc, g in ds.groups():
        data = _model_data(eng, ds, g, dep, facs, covs)
        n = len(data)
        ylev = levels(ds, dep, data)
        K = len(ylev)
        if K < 2:
            b.text("Warning", "The dependent variable needs at least two observed categories.")
            continue
        yk = data[dep].map({l: i for i, l in enumerate(ylev)}).to_numpy(int)
        if base in (None, "LAST"):
            ref = K - 1
        elif base == "FIRST":
            ref = 0
        else:
            val = eng.value(base) if not base.isdigit() else float(base)
            ref = next((i for i, l in enumerate(ylev) if l == val or str(l) == base), K - 1)
        levs = {v: levels(ds, v, data) for v in facs}
        X, names, tcols, full = _ind_design(data, facs, covs, levs)
        p = X.shape[1]
        b.table(T("Case Processing Summary", desc), ["", "", "N", "Marginal Percentage"],
                [[ds.var_label(dep) if i == 0 else "", ds.value_label(dep, l), fi((yk == i).sum()),
                  pct(100 * (yk == i).mean()) + "%"] for i, l in enumerate(ylev)] +
                [[ds.var_label(v) if j == 0 else "", ds.value_label(v, l), fi((data[v] == l).sum()),
                  pct(100 * (data[v] == l).mean()) + "%"] for v in facs for j, l in enumerate(levs[v])] +
                [["Valid", "", fi(n), "100.0%"], ["Missing", "", fi(len(g) - n), ""]], stub=2)
        B0, ll0, *_ = _mnl(yk, X[:, :1], K, ref)
        B, ll, H, it, fun = _mnl(yk, X, K, ref)
        dfm = (K - 1) * (p - 1)
        chi = 2 * (ll - ll0)
        aic = lambda L, k: -2 * L + 2 * k  # noqa: E731
        bic = lambda L, k: -2 * L + k * math.log(n)  # noqa: E731
        b.table(T("Model Fitting Information", desc),
                ["Model", "AIC", "BIC", "-2 Log Likelihood", "Chi-Square", "df", "Sig."],
                [["Intercept Only", f(aic(ll0, K - 1), 3), f(bic(ll0, K - 1), 3), f(-2 * ll0, 3), "", "", ""],
                 ["Final", f(aic(ll, (K - 1) * p), 3), f(bic(ll, (K - 1) * p), 3), f(-2 * ll, 3), f(chi, 3), fi(dfm),
                  fp(st.chi2.sf(chi, dfm))]])
        if "FIT" in prints or "SUMMARY" in prints:
            b.table(T("Pseudo R-Square", desc), ["", ""], _pseudo_r2(ll, ll0, n))
        if "LRT" in prints:
            rows = [["Intercept", "", f(-2 * ll, 3), "", "", ""]]
            terms = [(v,) for v in facs] + [(c,) for c in covs]
            for term in terms:
                keep = [j for j in range(p) if j not in tcols[term]]
                _, llr, *_ = _mnl(yk, X[:, keep], K, ref)
                c2 = 2 * (ll - llr)
                df_ = (K - 1) * len(tcols[term])
                rows.append([ds.var_label(term[0]), f(aic(llr, (K - 1) * len(keep)), 3), f(-2 * llr, 3), f(c2, 3),
                             fi(df_), fp(st.chi2.sf(c2, df_))])
            b.table(T("Likelihood Ratio Tests", desc),
                    ["Effect", "AIC of Reduced Model", "-2 Log Likelihood of Reduced Model", "Chi-Square", "df", "Sig."],
                    rows, ["The chi-square statistic is the difference in -2 log-likelihoods between the final model "
                           "and a reduced model formed by omitting an effect from the final model."])
        if "PARAMETER" in prints:
            cov = np.linalg.pinv(-H)
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
            rows = []
            fl = _labels(ds, full)
            others = [k for k in range(K) if k != ref]
            for a, k in enumerate(others):
                for i, (lab, red, col) in enumerate(fl):
                    head = ds.value_label(dep, ylev[k]) if i == 0 else ""
                    if red:
                        rows.append([head, lab, "0(b)", "", "", "0", "", "", "", ""])
                        continue
                    est, s_ = B[a, col], se[a * p + col]
                    w = (est / s_) ** 2 if s_ > 0 else float("nan")
                    rows.append([head, lab, f(est, 3), f(s_, 3), f(w, 3), "1", fp(st.chi2.sf(w, 1))] +
                                (["", "", ""] if col == 0 else [f(safe_exp(est), 3), f(safe_exp(est - z * s_), 3),
                                                               f(safe_exp(est + z * s_), 3)]))
            b.table(T("Parameter Estimates", desc),
                    [ds.var_label(dep) + "(a)", "", "B", "Std. Error", "Wald", "df", "Sig.", "Exp(B)",
                     f"{conf * 100:g}% CI for Exp(B) Lower", "Upper"], rows,
                    [f"a. The reference category is: {ds.value_label(dep, ylev[ref])}.",
                     "b. Redundant parameter, fixed at 0."], stub=2)
        if "CLASSTABLE" in prints:
            eta = np.zeros((n, K))
            others = [k for k in range(K) if k != ref]
            eta[:, others] = X @ B.T
            pred = eta.argmax(axis=1)
            rows = []
            for i, l in enumerate(ylev):
                c = [int(((yk == i) & (pred == j)).sum()) for j in range(K)]
                rows.append([ds.value_label(dep, l)] + [fi(v) for v in c] + [pct(100 * c[i] / max(sum(c), 1)) + "%"])
            rows.append(["Overall Percentage"] + [pct(100 * (pred == j).mean()) + "%" for j in range(K)] +
                        [pct(100 * (pred == yk).mean()) + "%"])
            b.table(T("Classification", desc), ["Observed"] + [ds.value_label(dep, l) for l in ylev] + ["Percent Correct"], rows)


# ================================================================ GENLIN (generalized linear models)
FAMILIES = {
    "NORMAL": dict(var=lambda m: np.ones_like(m), dev=lambda y, m: (y - m) ** 2, scale=True),
    "POISSON": dict(var=lambda m: m, dev=lambda y, m: 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) - (y - m)), scale=False),
    "GAMMA": dict(var=lambda m: m ** 2, dev=lambda y, m: 2 * (-np.log(y / m) + (y - m) / m), scale=True),
    "IGAUSS": dict(var=lambda m: m ** 3, dev=lambda y, m: (y - m) ** 2 / (y * m ** 2), scale=True),
    "BINOMIAL": dict(var=lambda m: m * (1 - m), dev=lambda y, m: 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0) +
                                                                     np.where(y < 1, (1 - y) * np.log(np.where(y < 1, 1 - y, 1) / (1 - m)), 0)), scale=False),
}
LINKFN = {
    "IDENTITY": (lambda m: m, lambda e: e, lambda e: np.ones_like(e)),
    "LOG": (np.log, np.exp, np.exp),
    "LOGIT": (lambda m: np.log(m / (1 - m)), lambda e: 1 / (1 + np.exp(-e)), lambda e: np.exp(-e) / (1 + np.exp(-e)) ** 2),
    "PROBIT": (st.norm.ppf, st.norm.cdf, st.norm.pdf),
    "CLOGLOG": (lambda m: np.log(-np.log(1 - m)), lambda e: 1 - np.exp(-np.exp(e)), lambda e: np.exp(e - np.exp(e))),
    "POWER(-1)": (lambda m: 1 / m, lambda e: 1 / e, lambda e: -1 / e ** 2),
    "POWER(-2)": (lambda m: m ** -2.0, lambda e: e ** -0.5, lambda e: -0.5 * e ** -1.5),
}
CANON = {"NORMAL": "IDENTITY", "POISSON": "LOG", "GAMMA": "POWER(-1)", "IGAUSS": "POWER(-2)", "BINOMIAL": "LOGIT",
         "NEGBIN": "LOG"}


def _genlin_ll(fam, y, mu, phi, k=None, wt=None):
    wt = np.ones_like(y) if wt is None else wt
    if fam == "NORMAL":
        return float((-0.5 * (np.log(2 * np.pi * phi) + (y - mu) ** 2 / phi)).sum())
    if fam == "POISSON":
        return float(st.poisson.logpmf(y, mu).sum())
    if fam == "BINOMIAL":
        return float((y * np.log(mu) + (1 - y) * np.log(1 - mu)).sum())
    if fam == "GAMMA":
        a = 1 / phi
        return float(st.gamma.logpdf(y, a, scale=mu / a).sum())
    if fam == "IGAUSS":
        return float((-0.5 * (np.log(2 * np.pi * phi * y ** 3) + (y - mu) ** 2 / (phi * y * mu ** 2))).sum())
    if fam == "NEGBIN":
        r = 1 / k
        return float(st.nbinom.logpmf(y, r, r / (r + mu)).sum())
    raise ValueError(fam)


def _irls(y, X, fam, link, k=1.0, maxit=100):
    g, ginv, dmu = LINKFN[link]
    if fam == "BINOMIAL":
        mu = (y + 0.5) / 2
    elif fam in ("POISSON", "NEGBIN"):
        mu = y + 0.1
    else:
        mu = np.where(y > 0, y, y.mean()) if fam != "NORMAL" else y + 0.0
    if fam == "NORMAL" and link == "IDENTITY":
        mu = np.full_like(y, y.mean())
    eta = g(mu)
    var = (lambda m: m + k * m ** 2) if fam == "NEGBIN" else FAMILIES[fam]["var"]
    beta = np.zeros(X.shape[1])
    dev_old = np.inf
    for _ in range(maxit):
        d = dmu(eta)
        w = d ** 2 / var(mu)
        zz = eta + (y - mu) / d
        WX = X * w[:, None]
        beta = np.linalg.lstsq(WX.T @ X, WX.T @ zz, rcond=None)[0]
        eta = X @ beta
        mu = ginv(eta)
        if fam == "BINOMIAL":
            mu = np.clip(mu, 1e-10, 1 - 1e-10)
        dev = float(_dev(fam, y, mu, k).sum())
        if abs(dev - dev_old) < 1e-10 * (abs(dev) + 0.1):
            break
        dev_old = dev
    d = dmu(eta)
    w = d ** 2 / var(mu)
    info = (X * w[:, None]).T @ X
    return beta, mu, info


def _dev(fam, y, mu, k=1.0):
    if fam == "NEGBIN":
        r = 1 / k
        return 2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0) - (y + r) * np.log((y + r) / (mu + r)))
    return FAMILIES[fam]["dev"](y, mu)


def genlin(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    main = first(d, "")
    m = re.match(r"^\s*(\S+)\s*\(\s*REFERENCE\s*=\s*(\w+)\s*\)", main, re.I)
    yref = None
    if m:
        main = main[:m.start()] + m.group(1) + main[m.end():]
        yref = m.group(2).upper()
    dep, facs, covs = _main_vars(eng, main)
    if len(dep) != 1:
        raise SyntaxError_("GENLIN needs: GENLIN y BY f WITH x /MODEL f x DISTRIBUTION=POISSON LINK=LOG")
    dep = dep[0]
    model_txt = first(d, "MODEL")
    md = model_txt.upper()
    fam = (re.search(r"DISTRIBUTION\s*=\s*(\w+)", md) or [None, "NORMAL"])[1]
    link = re.search(r"LINK\s*=\s*(POWER\s*\(\s*-?[\d.]+\s*\)|\w+)", md)
    link = re.sub(r"\s", "", link.group(1)) if link else CANON.get(fam, "IDENTITY")
    if fam not in list(FAMILIES) + ["NEGBIN"]:
        raise SyntaxError_("DISTRIBUTION must be NORMAL, POISSON, BINOMIAL, GAMMA, IGAUSS or NEGBIN")
    if link not in LINKFN:
        raise SyntaxError_("LINK must be IDENTITY, LOG, LOGIT, PROBIT, CLOGLOG, POWER(-1) or POWER(-2)")
    nbk = re.search(r"NEGBIN\s*\(\s*([\d.]+|MLE)\s*\)", md)
    nb_mle = fam == "NEGBIN" and nbk is not None and nbk.group(1) == "MLE"
    k_fix = float(nbk.group(1)) if nbk and nbk.group(1) != "MLE" else 1.0
    body = re.sub(r"(?i)\b(DISTRIBUTION|LINK|INTERCEPT|NEGBIN)\s*(=\s*)?(POWER\s*\([^)]*\)|\([^)]*\)|\w+)(\s*\([^)]*\))?", " ", model_txt)
    terms = [tuple(eng.var(v) for v in t.split("*") if v) for t in re.sub(r"\s*\*\s*", "*", body).split()]
    if not terms:
        terms = [(v,) for v in facs + covs]
    intercept = not re.search(r"INTERCEPT\s*=\s*NO", md)
    prints = _kw(d, "PRINT") or {"FIT", "SUMMARY", "SOLUTION", "MODELINFO"}
    conf = conf_level(d)
    z = _zc(conf)
    scale_m = (re.search(r"SCALE\s*=\s*(\w+)", " ".join(d.get("CRITERIA", [])).upper()) or [None, "MLE"])[1]
    for desc, g in ds.groups():
        cols = {dep: ds.clean(dep, g) if fam == "BINOMIAL" else ds.numeric(dep, g)}
        for v in facs:
            cols[v] = ds.clean(v, g)
        for c in covs:
            cols[c] = ds.numeric(c, g)
        data = pd.concat(cols, axis=1).dropna()
        n = len(data)
        if fam == "BINOMIAL":
            ylev = levels(ds, dep, data)
            if len(ylev) != 2:
                b.text("Error", "A binomial model needs a dependent with exactly two categories.")
                continue
            refv = ylev[0] if yref == "FIRST" else ylev[-1]
            # the probability modelled is for the non-reference category; default REFERENCE=LAST
            y = (data[dep] != refv).astype(float).to_numpy()
            event = [l for l in ylev if l != refv][0]
        else:
            y = data[dep].to_numpy(float)
            if fam in ("POISSON", "NEGBIN") and ((y < 0).any() or (y % 1 != 0).any()):
                b.text("Warning", "Counts should be non-negative integers; non-integer values are used as they are.")
            if fam in ("GAMMA", "IGAUSS") and (y <= 0).any():
                b.text("Error", "Gamma and inverse Gaussian models need a positive dependent variable.")
                continue
        levs = {v: levels(ds, v, data) for v in facs}
        X, names, tcols, full = _ind_design(data, facs, covs, levs, intercept=intercept, terms=terms)
        p = X.shape[1]
        if "MODELINFO" in prints:
            rows = [["Dependent Variable", ds.var_label(dep)], ["Probability Distribution",
                                                                {"NEGBIN": "Negative binomial", "IGAUSS": "Inverse Gaussian"}.get(fam, fam.title())],
                    ["Link Function", link.title()]]
            if fam == "BINOMIAL":
                rows.insert(1, ["Event value", ds.value_label(dep, event)])
            b.table(T("Model Information", desc), ["", ""], rows)
        k = k_fix
        if nb_mle:
            def prof(lk):
                kk = safe_exp(lk)
                _, mu_, _ = _irls(y, X, "NEGBIN", link, kk)
                return -_genlin_ll("NEGBIN", y, mu_, 1, kk)
            r = optimize.minimize_scalar(prof, bounds=(-12, 5), method="bounded", options={"xatol": 1e-9})
            k = safe_exp(r.x)
        beta, mu, info = _irls(y, X, fam, link, k)
        dev = float(_dev(fam, y, mu, k).sum())
        varf = (lambda m: m + k * m ** 2) if fam == "NEGBIN" else FAMILIES[fam]["var"]
        pear = float(((y - mu) ** 2 / varf(mu)).sum())
        dfr = n - p
        has_scale = fam in ("NORMAL", "GAMMA", "IGAUSS")
        if has_scale:
            if scale_m == "DEVIANCE":
                phi = dev / dfr
            elif scale_m == "PEARSON":
                phi = pear / dfr
            elif fam == "NORMAL":
                phi = dev / n
            else:
                phi = optimize.minimize_scalar(lambda lp: -_genlin_ll(fam, y, mu, safe_exp(lp)),
                                               bounds=(-20, 20), method="bounded", options={"xatol": 1e-10}).x
                phi = safe_exp(phi)
        else:
            phi = 1.0
            if scale_m == "DEVIANCE":
                phi = dev / dfr
            elif scale_m == "PEARSON":
                phi = pear / dfr
        ll = _genlin_ll(fam, y, mu, phi if has_scale else 1.0, k)
        kpar = p + (1 if has_scale or nb_mle else 0)
        cov = np.linalg.pinv(info) * (phi if (has_scale or scale_m in ("DEVIANCE", "PEARSON")) else 1.0)
        if has_scale and fam == "NORMAL" and scale_m == "MLE":
            cov = np.linalg.pinv(info) * phi
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        if "FIT" in prints:
            aic = -2 * ll + 2 * kpar
            aicc = aic + 2 * kpar * (kpar + 1) / (n - kpar - 1) if n - kpar - 1 > 0 else float("nan")
            bic = -2 * ll + kpar * math.log(n)
            caic = -2 * ll + kpar * (math.log(n) + 1)
            b.table(T("Goodness of Fit(a)", desc), ["", "Value", "df", "Value/df"],
                    [["Deviance", f(dev, 3), fi(dfr), f(dev / dfr, 3)],
                     ["Scaled Deviance", f(dev / phi, 3), fi(dfr), ""],
                     ["Pearson Chi-Square", f(pear, 3), fi(dfr), f(pear / dfr, 3)],
                     ["Scaled Pearson Chi-Square", f(pear / phi, 3), fi(dfr), ""],
                     ["Log Likelihood(b)", f(ll, 3), "", ""],
                     ["Akaike's Information Criterion (AIC)", f(aic, 3), "", ""],
                     ["Finite Sample Corrected AIC (AICC)", f(aicc, 3), "", ""],
                     ["Bayesian Information Criterion (BIC)", f(bic, 3), "", ""],
                     ["Consistent AIC (CAIC)", f(caic, 3), "", ""]],
                    [f"Dependent Variable: {ds.var_label(dep)}. Model: {', '.join(' * '.join(ds.var_label(v) for v in t) for t in terms)}",
                     "a. Information criteria are in smaller-is-better form.",
                     "b. The full log likelihood function is displayed and used in computing information criteria."])
        # omnibus LR test vs intercept-only
        if intercept and p > 1:
            b0, mu0, _ = _irls(y, X[:, :1], fam, link, k)
            if has_scale and fam != "NORMAL" and scale_m == "MLE":
                phi0 = safe_exp(optimize.minimize_scalar(lambda lp: -_genlin_ll(fam, y, mu0, safe_exp(lp)),
                                                         bounds=(-20, 20), method="bounded").x)
            elif fam == "NORMAL" and scale_m == "MLE":
                phi0 = float(((y - mu0) ** 2).mean())
            else:
                phi0 = phi
            if nb_mle:
                r0 = optimize.minimize_scalar(lambda lk: -_genlin_ll("NEGBIN", y, _irls(y, X[:, :1], "NEGBIN", link, safe_exp(lk))[1], 1, safe_exp(lk)),
                                              bounds=(-12, 5), method="bounded")
                ll0 = -r0.fun
            else:
                ll0 = _genlin_ll(fam, y, mu0, phi0 if has_scale else 1.0, k)
            lr = 2 * (ll - ll0)
            b.table(T("Omnibus Test(a)", desc), ["Likelihood Ratio Chi-Square", "df", "Sig."],
                    [[f(lr, 3), fi(p - 1), fp(st.chi2.sf(lr, p - 1))]],
                    ["a. Compares the fitted model against the intercept-only model."], stub=0)
        # Type III Wald tests (dummy coding => test on contrasts via term columns of the
        # sum-to-zero equivalent is complex; GENLIN uses Type III Wald tests from L-matrices.
        # For main-effects models, dropping a term's columns gives the same hypothesis.)
        rows = []
        if intercept:
            w = (beta[0] / se[0]) ** 2
            rows.append(["(Intercept)", f(w, 3), "1", fp(st.chi2.sf(w, 1))])
        for term in terms:
            ix = tcols[term]
            if not ix:
                continue
            L = _type3_L(data, facs, covs, levs, terms, term, intercept, X.shape[1], tcols)
            if not len(L):
                rows.append([" * ".join(ds.var_label(v) for v in term), "", "0", ""])
                continue
            Lb = L @ beta
            W = float(Lb @ np.linalg.pinv(L @ cov @ L.T) @ Lb)
            df_ = np.linalg.matrix_rank(L)
            rows.append([" * ".join(ds.var_label(v) for v in term), f(W, 3), fi(df_), fp(st.chi2.sf(W, df_))])
        b.table(T("Tests of Model Effects", desc), ["Source", "Type III Wald Chi-Square", "df", "Sig."], rows)
        if "SOLUTION" in prints:
            rows = []
            exp_ok = link in ("LOG", "LOGIT", "CLOGLOG")
            for lab, red, col in _labels(ds, full):
                if red:
                    rows.append([lab, "0(a)", "", "", "", "", "", "", "", "", "1" if exp_ok else ""][:11 if exp_ok else 8])
                    continue
                bb, s_ = beta[col], se[col]
                w = (bb / s_) ** 2 if s_ > 0 else float("nan")
                r_ = [lab, f(bb, 3), f(s_, 3), f(bb - z * s_, 3), f(bb + z * s_, 3), f(w, 3), "1", fp(st.chi2.sf(w, 1))]
                if exp_ok:
                    r_ += [f(safe_exp(bb), 3), f(safe_exp(bb - z * s_), 3), f(safe_exp(bb + z * s_), 3)]
                rows.append(r_)
            if has_scale:
                rows.append(["(Scale)", f(phi, 3)] + [""] * (9 if exp_ok else 6))
            if fam == "NEGBIN":
                rows.append(["(Negative binomial)", f(k, 3)] + [""] * (9 if exp_ok else 6))
            b.table(T("Parameter Estimates", desc),
                    ["Parameter", "B", "Std. Error", f"{conf * 100:g}% Wald CI Lower", "Upper", "Wald Chi-Square", "df", "Sig."] +
                    (["Exp(B)", f"{conf * 100:g}% Wald CI for Exp(B) Lower", "Upper"] if exp_ok else []), rows,
                    [f"Dependent Variable: {ds.var_label(dep)}", "a. Redundant parameter, fixed at 0."]
                    + (["Scale: " + ("maximum likelihood estimate." if scale_m == "MLE" else f"{scale_m.lower()} / df.")] if has_scale else []))
        save = _kw(d, "SAVE")
        if save & {"MEANPRED", "XBPRED", "RESID", "DEVIANCERESID", "PEARSONRESID"}:
            eta = X @ beta
            outs = {"MEANPRED": ("MeanPredicted", mu, "Predicted value of mean of response"),
                    "XBPRED": ("XBPredicted", eta, "Predicted value of linear predictor"),
                    "RESID": ("Residual", y - mu, "Raw residual"),
                    "PEARSONRESID": ("PearsonResidual", (y - mu) / np.sqrt(varf(mu)), "Pearson residual"),
                    "DEVIANCERESID": ("DevianceResidual", np.sign(y - mu) * np.sqrt(np.clip(_dev(fam, y, mu, k), 0, None)),
                                      "Deviance residual")}
            for key, (nm, vals, lab) in outs.items():
                if key in save:
                    full_s = pd.Series(np.nan, index=ds.df.index)
                    _store(full_s, g, data.index, vals)
                    _save_var(ds, nm, full_s, lab)
            eng.changed()


def _type3_L(data, facs, covs, levs, terms, term, intercept, ncol, tcols):
    """Contrast matrix for the Type III hypothesis of `term` under indicator coding:
    built by mapping the sum-to-zero (deviation) contrast of the term onto the dummy
    parameterisation via cell means of a balanced design grid."""
    fvars = [v for v in facs if any(v in t for t in terms)]
    grid = list(itertools.product(*[levs[v] for v in fvars])) if fvars else [()]
    cmean = {c: data[c].mean() for c in covs}

    def row(vals, cv):
        x = [1.0] if intercept else []
        for t in terms:
            parts = [1.0]
            for v in t:
                if v in facs:
                    parts = [p * float(vals[v] == l) for p in parts for l in levs[v][:-1]]
                else:
                    parts = [p * cv[v] for p in parts]
            x += parts
        return np.array(x)

    fac_in = [v for v in term if v in facs]
    cov_in = [v for v in term if v not in facs]
    if not fac_in:
        # covariate (or covariate product) term: derivative contrast at covariate means
        L = []
        cv1 = dict(cmean)
        cv0 = dict(cmean)
        c = cov_in[0]
        cv1[c] = cmean[c] + 1
        Lr = np.zeros(ncol)
        for gvals in grid:
            vals = dict(zip(fvars, gvals))
            Lr += (row(vals, cv1) - row(vals, cv0)) / len(grid)
        L.append(Lr)
        return np.array(L)
    # cell-mean matrix M over full grid, averaged over factors not in term;
    # contrasts: products of (I - J/k) deviation matrices for factors in term
    sub = list(itertools.product(*[levs[v] for v in fac_in]))
    others = [v for v in fvars if v not in fac_in]
    og = list(itertools.product(*[levs[v] for v in others])) if others else [()]
    M = []
    for combo in sub:
        acc = np.zeros(ncol)
        for oc in og:
            vals = dict(zip(fac_in, combo)) | dict(zip(others, oc))
            if cov_in:
                cv1 = dict(cmean)
                cv1[cov_in[0]] = cmean[cov_in[0]] + 1
                acc += row(vals, cv1) - row(vals, cmean)
            else:
                acc += row(vals, cmean)
        M.append(acc / len(og))
    M = np.array(M)
    C = np.ones((1, 1))
    for v in fac_in:
        kk = len(levs[v])
        D = np.hstack([np.eye(kk - 1), -np.ones((kk - 1, 1))])
        C = np.kron(C, D)
    L = C @ M
    if L.shape[0] == 0 or not np.any(np.abs(L) > 1e-12):
        return np.zeros((0, ncol))
    # drop dependent rows
    q, r = np.linalg.qr(L.T)
    keep = np.abs(np.diag(r)) > 1e-9 * max(1, np.abs(r).max())
    return L[keep] if keep.any() else L
