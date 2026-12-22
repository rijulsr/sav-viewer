"""Batch 3 procedures:
MVA (missing value analysis, EM, Little's MCAR test), PROBIT, WLS, 2SLS, QUANTILE REGRESSION,
RATIO STATISTICS and SPCHART (Shewhart control charts and capability indices).
Each procedure takes (engine, command-body, output-block), like those in stats.py."""

import math
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats as st

from .stats import T, conf_level, f, fi, first, fp, levels, pct, split_by
from .stats2 import _kw, _save_var, _store
from .stats3 import _ind_design, _labels, _main_vars, _model_data
from .syntax import SyntaxError_, sub_dict, tokens
from .data import exp as safe_exp


def _opt_num(text, key, default):
    """KEY=value or KEY(value) anywhere in text."""
    m = re.search(rf"\b{key}\s*(?:=\s*|\(\s*)([-\d.eE]+)", text or "", re.I)
    return float(m.group(1)) if m else default


def _body(d, key):
    return " ".join(d.get(key, []))


def _val(d, key, default):
    """First number in subcommand /KEY=..., or default."""
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", _body(d, key)) if key in d else None
    return float(m.group(0)) if m else default


# ================================================================ regression tables (WLS, 2SLS)
def _ols(y, X, w=None):
    n, p = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    XtW = X.T * w
    A = XtW @ X
    Ai = np.linalg.pinv(A)
    beta = Ai @ (XtW @ y)
    return beta, Ai


def _reg_output(b, desc, ds, dep, y, X, names, w, beta, covb, sse, const, extra_rows=(), beta_x=None):
    """Model summary, ANOVA and coefficient tables in REGRESSION style."""
    n, p = X.shape
    w = np.ones(n) if w is None else w
    if const:
        ybar = float(w @ y / w.sum())
        sst = float(w @ (y - ybar) ** 2)
    else:
        sst = float(w @ y ** 2)
    ssr = sst - sse
    dfr = p - 1 if const else p
    dfe = n - p
    mse = sse / dfe if dfe > 0 else float("nan")
    r2 = 1 - sse / sst if sst > 0 else float("nan")
    adj = 1 - (1 - r2) * (n - (1 if const else 0)) / dfe if dfe > 0 else float("nan")
    b.table(T("Model Summary", desc), ["Multiple R", "R Square", "Adjusted R Square", "Std. Error of the Estimate"] +
            [r[0] for r in extra_rows],
            [[f(math.sqrt(r2), 3) if r2 >= 0 else "", f(r2, 3), f(adj, 3), f(math.sqrt(mse), 3)] + [r[1] for r in extra_rows]])
    F = (ssr / dfr) / mse if dfr > 0 and mse > 0 else float("nan")
    b.table(T("ANOVA", desc), ["", "Sum of Squares", "df", "Mean Square", "F", "Sig."],
            [["Regression", f(ssr, 3), fi(dfr), f(ssr / dfr if dfr else float("nan"), 3), f(F, 3), fp(st.f.sf(F, dfr, dfe))],
             ["Residual", f(sse, 3), fi(dfe), f(mse, 3), "", ""],
             ["Total", f(sst, 3), fi(n - (1 if const else 0)), "", "", ""]])
    se = np.sqrt(np.maximum(np.diag(covb), 0))
    xs = beta_x if beta_x is not None else X
    sy = math.sqrt(float(w @ (y - w @ y / w.sum()) ** 2) / (w.sum() - 1)) if w.sum() > 1 else float("nan")
    rows = []
    for j, nm in enumerate(names):
        t = beta[j] / se[j] if se[j] > 0 else float("nan")
        if nm == "(Constant)":
            bet = ""
        else:
            xj = xs[:, j]
            sx = math.sqrt(float(w @ (xj - w @ xj / w.sum()) ** 2) / (w.sum() - 1))
            bet = f(beta[j] * sx / sy, 3) if sy > 0 else ""
        rows.append([nm, f(beta[j], 3), f(se[j], 3), bet, f(t, 3), fp(2 * st.t.sf(abs(t), dfe))])
    b.table(T("Coefficients", desc), ["", "B", "Std. Error", "Beta", "t", "Sig."], rows,
            footnotes=[f"Dependent Variable: {ds.var_label(dep)}"])
    return mse


def _xy(eng, ds, g, dep, preds, more=()):
    cols = {v: ds.numeric(v, g) for v in [dep] + list(preds) + [m for m in more if m]}
    return pd.concat(cols, axis=1).dropna()


# ================================================================ WLS
def wls(eng, rest, b):
    ds = eng.ds
    head, _, tail = rest.partition("/")
    tk = tokens(head)
    ups = [t.upper() for t in tk]
    if "WITH" not in ups:
        raise SyntaxError_("WLS needs: dependent WITH predictors")
    iw = ups.index("WITH")
    dep = eng.varlist(tk[:iw], numeric=True)[0]
    preds = eng.varlist(tk[iw + 1:], numeric=True)
    d = sub_dict("/" + tail) if tail else {}
    const = "NOCONSTANT" not in d
    wvar = eng.var(first(d, "WEIGHT")) if "WEIGHT" in d else None
    src = eng.var(first(d, "SOURCE")) if "SOURCE" in d else None
    if not wvar and not src:
        raise SyntaxError_("WLS needs /SOURCE=variable (with /POWER) or /WEIGHT=variable")
    powers = [0.0]
    if src:
        pw = _body(d, "POWER") or "-2 TO 2 BY 0.5"
        m = re.match(r"\s*([-\d.]+)\s+TO\s+([-\d.]+)(?:\s+BY\s+([-\d.]+))?", pw, re.I)
        if m:
            lo, hi, by = float(m.group(1)), float(m.group(2)), float(m.group(3) or 0.5)
            powers = list(np.round(np.arange(lo, hi + by / 2, by), 10))
        else:
            powers = [float(x) for x in tokens(pw) if x != ","]
    save = "WEIGHT" in _kw(d, "SAVE")
    for desc, g in ds.groups():
        data = _xy(eng, ds, g, dep, preds, (src, wvar))
        if src:
            data = data[data[src] > 0]
        if wvar:
            data = data[data[wvar] > 0]
        n = len(data)
        X = data[preds].to_numpy(float)
        names = [ds.var_label(v) for v in preds]
        if const:
            X = np.column_stack([np.ones(n), X])
            names = ["(Constant)"] + names
        p = X.shape[1]
        if n <= p:
            b.text("Warning", T(f"WLS: too few cases ({n})", desc))
            continue
        y = data[dep].to_numpy(float)
        base_w = data[wvar].to_numpy(float) if wvar else np.ones(n)
        lls = []
        for pw in powers:
            w = base_w / data[src].to_numpy(float) ** pw if src else base_w
            beta, Ai = _ols(y, X, w)
            res = y - X @ beta
            mse = float(w @ res ** 2) / (n - p)
            ll = 0.5 * (-n * math.log(2 * math.pi) - n * math.log(mse) + float(np.log(w).sum()) - (n - p))
            lls.append(ll)
        k = int(np.nanargmax(lls))
        best = powers[k]
        if src and len(powers) > 1:
            b.table(T("Log-Likelihood Values", desc), ["Power", "Log-likelihood"],
                    [[f(pw, 3), f(ll, 3) + (" (best)" if i == k else "")] for i, (pw, ll) in enumerate(zip(powers, lls))],
                    footnotes=[f"The value of POWER maximizing the log-likelihood function is {f(best, 3)}.",
                               f"Source variable: {ds.var_label(src)}"])
            b.chart({"type": "lines", "series": [{"name": "Log-likelihood", "x": powers, "y": lls, "marker": True}],
                     "title": T("WLS log-likelihood by power", desc), "xlabel": "Power", "ylabel": "Log-likelihood"})
        w = base_w / data[src].to_numpy(float) ** best if src else base_w
        beta, Ai = _ols(y, X, w)
        res = y - X @ beta
        sse = float(w @ res ** 2)
        mse = sse / (n - p)
        _reg_output(b, desc, ds, dep, y, X, names, w, beta, mse * Ai, sse, const,
                    extra_rows=[("Log-likelihood Function Value", f(lls[k], 3))])
        if save:
            full = pd.Series(np.nan, index=ds.df.index)
            _store(full, g, data.index, w)
            _save_var(ds, "WGT_1", full, f"Weight for {dep} from WLS, MOD_1 {src or wvar}" +
                      (f"** {-best:g}" if src else ""))
    if save:
        eng.changed()


# ================================================================ 2SLS
def tsls(eng, rest, b):
    ds = eng.ds
    head, _, tail = rest.partition("/")
    tk = tokens(head)
    ups = [t.upper() for t in tk]
    if "WITH" not in ups:
        raise SyntaxError_("2SLS needs: dependent WITH predictors /INSTRUMENTS=variables")
    iw = ups.index("WITH")
    dep = eng.varlist(tk[:iw], numeric=True)[0]
    preds = eng.varlist(tk[iw + 1:], numeric=True)
    d = sub_dict("/" + tail) if tail else {}
    inst = eng.varlist(tokens(_body(d, "INSTRUMENTS")), numeric=True)
    if not inst:
        raise SyntaxError_("2SLS needs /INSTRUMENTS=variables")
    const = "NOCONSTANT" not in d
    endo = [v for v in preds if v not in inst]
    if len(inst) < len(preds):
        raise SyntaxError_("2SLS: there must be at least as many instruments as predictors")
    saves = _kw(d, "SAVE")
    rows = [[ds.var_label(dep), "dependent"]]
    for v in dict.fromkeys(preds + inst):
        role = "predictor & instrumental" if v in preds and v in inst else "predictor" if v in preds else "instrumental"
        rows.append([ds.var_label(v), role])
    b.table("Model Description", ["Variable", "Type of Variable"], rows,
            footnotes=[f"Endogenous predictors: {', '.join(ds.var_label(v) for v in endo) or 'none'}"])
    for desc, g in ds.groups():
        data = _xy(eng, ds, g, dep, list(dict.fromkeys(preds + inst)))
        n = len(data)
        Z = data[preds].to_numpy(float)
        Xi = data[inst].to_numpy(float)
        names = [ds.var_label(v) for v in preds]
        if const:
            Z = np.column_stack([np.ones(n), Z])
            Xi = np.column_stack([np.ones(n), Xi])
            names = ["(Constant)"] + names
        p = Z.shape[1]
        if n <= p:
            b.text("Warning", T(f"2SLS: too few cases ({n})", desc))
            continue
        y = data[dep].to_numpy(float)
        # first stage: project predictors on the instruments
        G, *_ = np.linalg.lstsq(Xi, Z, rcond=None)
        Zh = Xi @ G
        beta, Ai = _ols(y, Zh)
        res = y - Z @ beta
        sse = float(res @ res)
        mse = sse / (n - p)
        covb = mse * Ai
        _reg_output(b, desc, ds, dep, y, Z, names, None, beta, covb, sse, const)
        sd = np.sqrt(np.diag(covb))
        k0 = 1 if const else 0
        C = covb[k0:, k0:] / np.outer(sd[k0:], sd[k0:])
        b.table(T("Coefficient Correlations", desc), [""] + names[k0:],
                [[names[k0 + i]] + [f(C[i, j], 3) for j in range(len(preds))] for i in range(len(preds))])
        if saves:
            for key, vals, lab in (("PRED", Z @ beta, "Fit for"), ("RESID", res, "Error for")):
                if key in saves:
                    full = pd.Series(np.nan, index=ds.df.index)
                    _store(full, g, data.index, vals)
                    _save_var(ds, f"{'FIT' if key == 'PRED' else 'ERR'}_1", full, f"{lab} {dep} from 2SLS, MOD_1 Equation 1")
    if saves:
        eng.changed()


# ================================================================ QUANTILE REGRESSION
def _rq(y, X, tau, w=None):
    """Linear-programming solution of the weighted quantile regression (exact vertex solution)."""
    from scipy.sparse import csr_matrix, eye, hstack
    n, p = X.shape
    w = np.ones(n) if w is None else w
    c = np.concatenate([np.zeros(p), tau * w, (1 - tau) * w])
    A = hstack([csr_matrix(X), eye(n), -eye(n)], format="csr")
    bounds = [(None, None)] * p + [(0, None)] * (2 * n)
    r = optimize.linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    if r.status != 0:
        raise SyntaxError_(f"QUANTILE REGRESSION: the linear program failed ({r.message})")
    return r.x[:p]


def _rho(u, tau):
    return u * (tau - (u < 0))


def _bandwidth(n, p, kind, alpha=0.05):
    x = st.norm.ppf(p)
    phi = st.norm.pdf(x)
    if kind == "HALL":
        z = st.norm.ppf(1 - alpha / 2)
        return n ** (-1 / 3) * z ** (2 / 3) * (1.5 * phi ** 2 / (2 * x ** 2 + 1)) ** (1 / 3)
    return n ** (-0.2) * (4.5 * phi ** 4 / (2 * x ** 2 + 1) ** 2) ** 0.2


def _resid_pct(e, q):
    """q-th percentile of residuals, the i-th order statistic being the (i/n)-th percentile."""
    e = np.sort(e)
    n = len(e)
    pos = q * n
    if pos <= 1:
        return e[0]
    if pos >= n:
        return e[-1]
    lo = int(math.floor(pos))
    fr = pos - lo
    return e[lo - 1] + fr * (e[lo] - e[lo - 1]) if fr > 0 else e[lo - 1]


def quantreg(eng, rest, b):
    ds = eng.ds
    head, _, tail = rest.partition("/")
    dep_l, facs, covs = _main_vars(eng, head)
    dep = dep_l[0]
    d = sub_dict("/" + tail) if tail else {}
    crit = _body(d, "CRITERIA")
    m = re.search(r"QUANTILE\s*\(([^)]*)\)", crit, re.I)
    taus = [float(x) for x in tokens(m.group(1)) if x != ","] if m else [0.5]
    for tq in taus:
        if not 0 < tq < 1:
            raise SyntaxError_("QUANTILE values must lie strictly between 0 and 1")
    iid = not re.search(r"IID\s*\(\s*FALSE\s*\)|IID\s*=\s*FALSE", crit, re.I)
    bw = "HALL" if re.search(r"HALL", crit, re.I) else "BOFINGER"
    cl = 100 * conf_level(d)
    intercept = "NOINTERCEPT" not in _body(d, "MODEL").upper() and not re.search(r"INTERCEPT\s*=\s*FALSE|INTERCEPT\s*\(\s*FALSE", crit + " " + _body(d, "MODEL"), re.I)
    model = _body(d, "MODEL")
    terms = _parse_terms(eng, model, facs, covs) if model.strip() else None
    saves = _kw(d, "SAVE")
    for desc, g in ds.groups():
        data = _model_data(eng, ds, g, dep, facs, covs, numeric_dep=True)
        levs = {v: sorted(data[v].unique()) for v in facs}
        X, names, tcols, full = _ind_design(data, facs, covs, levs, intercept, terms)
        full = _labels(ds, full)
        y = data[dep].to_numpy(float)
        n, p = X.shape
        if n <= p:
            b.text("Warning", T(f"QUANTILE REGRESSION: too few cases ({n})", desc))
            continue
        XtX = X.T @ X
        XtXi = np.linalg.pinv(XtX)
        summary = []
        for tau in taus:
            beta = _rq(y, X, tau)
            res = y - X @ beta
            h = _bandwidth(n, tau, bw)
            lo, hi = max(tau - h, 1e-10), min(tau + h, 1 - 1e-10)
            if iid:
                s = (_resid_pct(res, hi) - _resid_pct(res, lo)) / (hi - lo)
                cov = tau * (1 - tau) * s ** 2 * XtXi
            else:
                bh, bl = _rq(y, X, hi), _rq(y, X, lo)
                dq = X @ (bh - bl)
                fi_ = np.maximum(0, (hi - lo) / np.where(dq > 1e-12, dq, np.inf))
                H = (X.T * fi_) @ X
                Hi = np.linalg.pinv(H)
                cov = tau * (1 - tau) * Hi @ XtX @ Hi
            se = np.sqrt(np.maximum(np.diag(cov), 0))
            v_full = float(_rho(res, tau).sum())
            q0 = _rq(y, np.ones((n, 1)), tau)[0] if intercept else 0.0
            v_null = float(_rho(y - q0, tau).sum())
            r2 = 1 - v_full / v_null if v_null > 0 else float("nan")
            tag = f" (quantile = {tau:g})"
            b.table(T("Model Quality" + tag, desc), ["Pseudo R Squared", "Mean Absolute Error (MAE)"],
                    [[f(r2, 4), f(np.mean(np.abs(res)), 4)]],
                    footnotes=[f"Dependent Variable: {ds.var_label(dep)}",
                               f"Model: {', '.join(n_ for n_ in names)}"])
            tcrit = st.t.ppf(0.5 + cl / 200, n - p)
            rows = []
            for lab, red, col in full:
                if red:
                    rows.append([lab, "0a", "", "", "", "", "", ""])
                    continue
                bj, sj = beta[col], se[col]
                t = bj / sj if sj > 0 else float("nan")
                rows.append([lab, f(bj, 3), f(sj, 3), f(t, 3), fi(n - p), fp(2 * st.t.sf(abs(t), n - p)),
                             f(bj - tcrit * sj, 3), f(bj + tcrit * sj, 3)])
            b.table(T("Parameter Estimates" + tag, desc),
                    ["Parameter", "Coefficient", "Std. Error", "t", "df", "Sig.",
                     f"{cl:g}% CI Lower", f"{cl:g}% CI Upper"], rows,
                    footnotes=[f"Dependent Variable: {ds.var_label(dep)}",
                               f"Standard errors assume {'IID' if iid else 'non-IID'} errors; {bw.title()} bandwidth = {f(h, 4)}.",
                               "a. Redundant parameter, fixed at 0." if any(r[1] == "0a" for r in rows) else ""])
            summary.append((tau, beta, se))
            if saves:
                suf = "" if len(taus) == 1 else f"_{int(round(tau * 100))}"
                for key, vals, lab in (("PRED", X @ beta, "Predicted value"), ("RESID", res, "Residual")):
                    if key in saves:
                        fs = pd.Series(np.nan, index=ds.df.index)
                        _store(fs, g, data.index, vals)
                        _save_var(ds, f"{'PredictedValue' if key == 'PRED' else 'Residual'}{suf}", fs, f"{lab}, quantile {tau:g}")
        if len(taus) > 1:
            hdr = ["Parameter"] + [f"Q{tau:g}" for tau in taus]
            rows = [[nm] + [f(s_[1][j], 3) for s_ in summary] for j, nm in enumerate(names)]
            b.table(T("Parameter Estimates by Different Quantiles", desc), hdr, rows)
            for j, nm in enumerate(names):
                if nm == "Intercept" and len(names) > 1:
                    continue
                z = st.norm.ppf(0.5 + cl / 200)
                b.chart({"type": "lines", "series": [
                    {"name": "Estimate", "x": taus, "y": [s_[1][j] for s_ in summary], "marker": True},
                    {"name": f"Lower {cl:g}% CI", "x": taus, "y": [s_[1][j] - z * s_[2][j] for s_ in summary]},
                    {"name": f"Upper {cl:g}% CI", "x": taus, "y": [s_[1][j] + z * s_[2][j] for s_ in summary]}],
                    "hline": 0, "title": T(f"Parameter estimates by quantile — {nm}", desc),
                    "xlabel": "Quantile", "ylabel": "Coefficient"})
    if saves:
        eng.changed()


def _parse_terms(eng, model, facs, covs):
    """'/MODEL=a b a*b' -> list of term tuples (variables resolved)."""
    terms = []
    for part in re.split(r"\s+", model.replace(" * ", "*").replace("* ", "*").replace(" *", "*").strip()):
        if not part or part.upper() in ("INTERCEPT", "NOINTERCEPT"):
            continue
        vs = tuple(eng.var(x) for x in part.split("*") if x)
        if vs:
            terms.append(vs)
    return terms


# ================================================================ PROBIT
def _link_fns(link):
    if link == "LOGIT":
        def F(e):
            return 1 / (1 + np.exp(-e))

        def d1(e):
            p = F(e)
            return p * (1 - p)

        def d2(e):
            p = F(e)
            return p * (1 - p) * (1 - 2 * p)

        def inv(p):
            return np.log(p / (1 - p))
    else:
        F, inv = st.norm.cdf, st.norm.ppf

        def d1(e):
            return st.norm.pdf(e)

        def d2(e):
            return -e * st.norm.pdf(e)
    return F, d1, d2, inv


def _probit_fit(r, nn, X, link, c_mode):
    """MLE of P = c + (1-c) F(X beta).  c_mode: None (no natural response), float (fixed) or 'est'.
    Returns (theta, cov, loglik, P) with theta = [c,] beta."""
    F, d1, d2, inv = _link_fns(link)
    est = c_mode == "est"
    cfix = 0.0 if c_mode in (None, "est") else float(c_mode)
    n_, p = X.shape

    def unpack(th):
        return (th[0], th[1:]) if est else (cfix, th)

    def parts(th):
        c, beta = unpack(th)
        eta = X @ beta
        Fv = F(eta)
        P = np.clip(c + (1 - c) * Fv, 1e-12, 1 - 1e-12)
        return c, beta, eta, Fv, P

    def ll(th):
        c, beta, eta, Fv, P = parts(th)
        return float(np.sum(r * np.log(P) + (nn - r) * np.log(1 - P)))

    def grad_hess(th):
        c, beta, eta, Fv, P = parts(th)
        f1, f2 = d1(eta), d2(eta)
        dP = (r - nn * P) / (P * (1 - P))
        d2P = -r / P ** 2 - (nn - r) / (1 - P) ** 2
        gb = (1 - c) * f1[:, None] * X
        gP = np.column_stack([1 - Fv, gb]) if est else gb
        g = gP.T @ dP
        H = (gP.T * d2P) @ gP
        Hb = (X.T * ((1 - c) * f2 * dP)) @ X
        if est:
            H[1:, 1:] += Hb
            cross = X.T @ (-f1 * dP)
            H[0, 1:] += cross
            H[1:, 0] += cross
        else:
            H += Hb
        return g, H

    # start: least squares on transformed empirical proportions
    pr = np.clip((r + 0.5) / (nn + 1), 0.01, 0.99)
    c0 = 0.0
    if est:
        c0 = float(np.clip(np.min(r / nn), 0.0, 0.9))
        pr = np.clip((pr - c0) / (1 - c0), 0.01, 0.99)
    b0, *_ = np.linalg.lstsq(X * np.sqrt(nn)[:, None], inv(pr) * np.sqrt(nn), rcond=None)
    th = np.concatenate([[c0], b0]) if est else b0
    cur = ll(th)
    for _ in range(200):
        g, H = grad_hess(th)
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(-H) @ g
        if not np.all(np.isfinite(step)):
            break
        t = 1.0
        while t > 1e-10:
            nt = th + t * step
            if est and not (0 <= nt[0] < 1):
                t /= 2
                continue
            nv = ll(nt)
            if nv >= cur - 1e-12:
                break
            t /= 2
        if t <= 1e-10:
            break
        done = abs(nv - cur) < 1e-12 and np.max(np.abs(nt - th)) < 1e-9
        th, cur = nt, nv
        if done:
            break
    if est and th[0] < 1e-8:
        th[0] = 0.0
    g, H = grad_hess(th)
    cov = np.linalg.pinv(-H)
    if est and th[0] == 0.0:
        cov[0, :] = cov[:, 0] = 0
        sub = np.linalg.pinv(-H[1:, 1:])
        cov[1:, 1:] = sub
    return th, cov, cur, parts(th)[4]


def _fieller(a, ga, va, vg, cag, yv, tcrit, h):
    """Limits for x with a + g x = yv: returns (x, lo, hi) or blanks if 1-g <= 0."""
    x = (yv - a) / ga
    gg = tcrit ** 2 * vg * h / ga ** 2
    if gg >= 1:
        return x, float("nan"), float("nan")
    cen = x + gg / (1 - gg) * (x + cag / vg)
    rad = tcrit / (abs(ga) * (1 - gg)) * math.sqrt(max(
        (va + 2 * x * cag + x ** 2 * vg - gg * (va - cag ** 2 / vg)) * h, 0))
    lo, hi = sorted((cen - rad, cen + rad))
    return x, lo, hi


PROBS = [round(x, 2) for x in list(np.arange(0.01, 0.10, 0.01)) + list(np.arange(0.10, 0.901, 0.05)) + list(np.arange(0.91, 0.995, 0.01))]


def probit(eng, rest, b):
    ds = eng.ds
    head, _, tail = rest.partition("/")
    m = re.match(r"^\s*(\S+)\s+OF\s+(\S+)(.*)$", head, re.I | re.S)
    if not m:
        raise SyntaxError_("PROBIT needs: response OF total [BY factor(min max)] WITH covariates")
    rvar, nvar = eng.var(m.group(1)), eng.var(m.group(2))
    more = m.group(3)
    fac, frange = None, None
    mb = re.search(r"\bBY\s+(\S+?)\s*\(([^)]*)\)", more, re.I)
    if mb:
        fac = eng.var(mb.group(1))
        nums = [float(x) for x in tokens(mb.group(2)) if x != ","]
        frange = (nums[0], nums[-1])
        more = more[:mb.start()] + more[mb.end():]
    mw = re.search(r"\bWITH\s+(.*)$", more, re.I | re.S)
    if not mw:
        raise SyntaxError_("PROBIT needs WITH covariates")
    covs = eng.varlist(tokens(mw.group(1)), numeric=True)
    d = sub_dict("/" + tail) if tail else {}
    models = _kw(d, "MODEL") or {"PROBIT"}
    links = ["PROBIT", "LOGIT"] if "BOTH" in models else ["LOGIT"] if "LOGIT" in models else ["PROBIT"]
    logb = None
    if "LOG" in d:
        lv = _body(d, "LOG").strip().upper()
        logb = None if lv == "NONE" else math.e if lv in ("E",) else float(lv) if lv else 10.0
    nat = None
    if "NATRES" in d:
        nv = _body(d, "NATRES").strip()
        nat = float(nv) if nv else "est"
    prints = _kw(d, "PRINT") or {"FREQ", "CI", "RMP", "PARALL"}
    if "ALL" in prints:
        prints = {"FREQ", "CI", "RMP", "PARALL"}
    if "NONE" in prints:
        prints = set()
    for desc, g in ds.groups():
        cols = {"r": ds.numeric(rvar, g), "n": ds.numeric(nvar, g)}
        for c in covs:
            cols[c] = ds.numeric(c, g)
        if fac:
            cols["grp"] = ds.numeric(fac, g)
        data = pd.concat(cols, axis=1).dropna()
        data = data[(data.n > 0) & (data.r >= 0) & (data.r <= data.n)]
        if fac:
            data = data[data.grp.between(*frange)]
        if logb:
            ctrl = data[(data[covs] <= 0).any(axis=1)]
            data = data[(data[covs] > 0).all(axis=1)]
            if nat == "est" and len(ctrl):
                nat_c = float(ctrl.r.sum() / ctrl.n.sum())
                b.text("Note", T(f"{len(ctrl)} control case(s) (dose <= 0) set the starting natural response rate {f(nat_c, 3)} and are excluded from the fit.", desc))
        if len(data) < len(covs) + 2:
            b.text("Warning", T("PROBIT: too few cases", desc))
            continue
        r = data.r.to_numpy(float)
        nn = data.n.to_numpy(float)
        Xc = data[covs].to_numpy(float)
        if logb:
            Xc = np.log(Xc) / math.log(logb)
        glevs = sorted(data.grp.unique()) if fac else [None]
        gi = np.array([glevs.index(v) for v in data.grp]) if fac else np.zeros(len(data), int)
        q = len(glevs)
        Gm = np.eye(q)[gi]
        X = np.column_stack([Xc, Gm])
        for link in links:
            th, cov, ll, P = _probit_fit(r, nn, X, link, nat)
            k0 = 1 if nat == "est" else 0
            beta = th[k0:]
            s = len(th) if nat == "est" else X.shape[1]
            z = st.norm.ppf(0.975)
            rows = []
            covl = [ds.var_label(c) + (f" (log base {logb:g})" if logb and logb != math.e else " (ln)" if logb else "") for c in covs]
            for j, c in enumerate(covl):
                se = math.sqrt(max(cov[k0 + j, k0 + j], 0))
                zz = beta[j] / se if se > 0 else float("nan")
                rows.append([f"{link}a", c, f(beta[j], 3), f(se, 3), f(zz, 3), fp(2 * st.norm.sf(abs(zz))),
                             f(beta[j] - z * se, 3), f(beta[j] + z * se, 3)])
            for k, lv in enumerate(glevs):
                j = len(covs) + k
                se = math.sqrt(max(cov[k0 + j, k0 + j], 0))
                zz = beta[j] / se if se > 0 else float("nan")
                rows.append(["Intercept" + ("b" if fac else ""), ds.value_label(fac, lv) if fac else "",
                             f(beta[j], 3), f(se, 3), f(zz, 3), fp(2 * st.norm.sf(abs(zz))),
                             f(beta[j] - z * se, 3), f(beta[j] + z * se, 3)])
            fn = [f"a. {link} model: {link}(p) = Intercept + BX" +
                  (f" (Covariates X are transformed using the base {logb:.3f} logarithm.)" if logb else "")]
            if fac:
                fn.append(f"b. Corresponds to the grouping variable {ds.var_label(fac)}.")
            b.table(T(f"Parameter Estimates ({link})", desc),
                    ["Parameter", "", "Estimate", "Std. Error", "Z", "Sig.", "95% CI Lower", "95% CI Upper"], rows, footnotes=fn)
            if nat is not None:
                c_ = th[0] if nat == "est" else nat
                se = math.sqrt(max(cov[0, 0], 0)) if nat == "est" else float("nan")
                b.table(T("Natural Response Rate Estimate", desc), ["", "Estimate", "Std. Error"],
                        [["Natural Response", f(c_, 3), f(se, 3) if nat == "est" else "(fixed)"]])
            E = nn * P
            chi = float(np.sum((r - E) ** 2 / (E * (1 - P))))
            df = len(r) - s
            p_chi = st.chi2.sf(chi, df) if df > 0 else float("nan")
            hetero = df > 0 and p_chi < 0.15
            crow = [["Pearson Goodness-of-Fit Test", f(chi, 3), fi(df), fp(p_chi)]]
            if fac and len(covs) == 1 and q > 1 and "PARALL" in prints:
                chis = 0.0
                c_fix = th[0] if nat == "est" else nat
                for k in range(q):
                    mk = gi == k
                    if mk.sum() < 3:
                        continue
                    Xk = np.column_stack([Xc[mk], np.ones(mk.sum())])
                    _, _, _, Pk = _probit_fit(r[mk], nn[mk], Xk, link, c_fix)
                    Ek = nn[mk] * Pk
                    chis += float(np.sum((r[mk] - Ek) ** 2 / (Ek * (1 - Pk))))
                pc = chi - chis
                crow.append(["Parallelism Test", f(pc, 3), fi(q - 1), fp(st.chi2.sf(pc, q - 1))])
            b.table(T(f"Chi-Square Tests ({link})", desc), ["", "Chi-Square", "df", "Sig."], crow,
                    footnotes=["Since the significance level is less than .150, a heterogeneity factor is used in the calculation of confidence limits."
                               if hetero else "Since the significance level is greater than .150, no heterogeneity factor is used in the calculation of confidence limits."])
            if "FREQ" in prints:
                frows = []
                for i in range(len(r)):
                    frows.append([fi(i + 1)] + ([ds.value_label(fac, glevs[gi[i]])] if fac else []) +
                                 [f(Xc[i, 0], 3)] + [fi(nn[i]) if nn[i] == int(nn[i]) else f(nn[i], 3),
                                                     f(r[i], 0), f(E[i], 3), f(r[i] - E[i], 3), f(P[i], 3)])
                b.table(T(f"Cell Counts and Residuals ({link})", desc),
                        ["Number"] + ([ds.var_label(fac)] if fac else []) +
                        [covl[0], "Number of Subjects", "Observed Responses", "Expected Responses", "Residual", "Probability"],
                        frows[:500], footnotes=["Only the first 500 rows are shown."] if len(frows) > 500 else [])
            if len(covs) != 1:
                continue
            h = chi / df if hetero else 1.0
            tcrit = st.t.ppf(0.975, df) if hetero else 1.96
            _, _, _, inv = _link_fns(link)
            ig = k0
            vg = cov[ig, ig]
            ga = beta[0]
            if "CI" in prints:
                for k, lv in enumerate(glevs):
                    ia = k0 + 1 + k
                    a, va, cag = beta[1 + k], cov[ia, ia], cov[ia, ig]
                    rows = []
                    for pr_ in PROBS:
                        x, lo, hi = _fieller(a, ga, va, vg, cag, float(inv(pr_)), tcrit, h)
                        row = [f(pr_, 3), f(x, 3), f(lo, 3), f(hi, 3)]
                        if logb:
                            row = [f(pr_, 3)] + [f(logb ** v, 3) if np.isfinite(v) else "" for v in (x, lo, hi)] + row[1:]
                        rows.append(row)
                    hdr = ["Probability"] + ([f"Estimate ({ds.var_label(covs[0])})", "95% Lower", "95% Upper"] if logb else []) + \
                          [f"Estimate ({'log ' if logb else ''}{ds.var_label(covs[0])})", "95% Lower", "95% Upper"]
                    b.table(T(f"Confidence Limits ({link})" + (f" — {ds.var_label(fac)} = {ds.value_label(fac, lv)}" if fac else ""), desc),
                            hdr, rows, footnotes=[f"Confidence limits use t = {f(tcrit, 3)}" + (f" and heterogeneity factor {f(h, 3)}." if hetero else ".")])
            if fac and q > 1 and "RMP" in prints:
                rows = []
                for j in range(q):
                    for k in range(q):
                        if j == k:
                            continue
                        ij, ik = k0 + 1 + j, k0 + 1 + k
                        M = (beta[1 + k] - beta[1 + j]) / ga
                        v11 = cov[ij, ij] + cov[ik, ik] - 2 * cov[ij, ik]
                        v12 = cov[ij, ig] - cov[ik, ig]
                        gg = tcrit ** 2 * vg * h / ga ** 2
                        if gg < 1:
                            cen = M + gg / (1 - gg) * (M - v12 / vg)
                            rad = tcrit / (abs(ga) * (1 - gg)) * math.sqrt(max((v11 - 2 * M * v12 + M ** 2 * vg - gg * (v11 - v12 ** 2 / vg)) * h, 0))
                            lo, hi = cen - rad, cen + rad
                        else:
                            lo = hi = float("nan")
                        row = [ds.value_label(fac, glevs[j]), ds.value_label(fac, glevs[k])]
                        if logb:
                            row += [f(logb ** M, 3), f(logb ** lo, 3) if np.isfinite(lo) else "", f(logb ** hi, 3) if np.isfinite(hi) else ""]
                        row += [f(M, 3), f(lo, 3), f(hi, 3)]
                        rows.append(row)
                hdr = [ds.var_label(fac), "vs"] + (["Estimate", "95% Lower", "95% Upper"] if logb else []) + \
                      ["Estimate" + (" (log)" if logb else ""), "95% Lower", "95% Upper"]
                b.table(T(f"Relative Median Potency Estimates ({link})", desc), hdr, rows)
            # response curve
            xs = np.linspace(Xc[:, 0].min(), Xc[:, 0].max(), 60)
            F, *_ = _link_fns(link)
            c_ = (th[0] if nat == "est" else nat or 0.0)
            series = [{"name": ds.value_label(fac, lv) if fac else "Fitted", "x": xs.tolist(),
                       "y": (c_ + (1 - c_) * F(ga * xs + beta[1 + k])).tolist()} for k, lv in enumerate(glevs)]
            b.chart({"type": "lines", "series": series, "points": [Xc[:, 0].tolist(), (r / nn).tolist()],
                     "title": T(f"{link} response curve", desc), "xlabel": covl[0], "ylabel": "Proportion responding"})


# ================================================================ RATIO STATISTICS
def _median_ci(x, cl):
    """Distribution-free CI for the median from order statistics (binomial)."""
    x = np.sort(x)
    n = len(x)
    a = 1 - cl / 100
    k = int(st.binom.ppf(a / 2, n, 0.5))
    while k > 0 and st.binom.cdf(k - 1, n, 0.5) > a / 2:
        k -= 1
    if k < 1:
        return float("nan"), float("nan"), float("nan")
    cover = 1 - 2 * st.binom.cdf(k - 1, n, 0.5)
    return x[k - 1], x[n - k], cover


def ratio(eng, rest, b):
    ds = eng.ds
    head, _, tail = rest.partition("/")
    tk = tokens(head)
    ups = [t.upper() for t in tk]
    if "WITH" not in ups:
        raise SyntaxError_("RATIO STATISTICS needs: numerator WITH denominator [BY group]")
    iw = ups.index("WITH")
    ib = ups.index("BY") if "BY" in ups else len(tk)
    num = eng.var(tk[0])
    den = eng.var(tk[iw + 1])
    grp = eng.var(tk[ib + 1]) if ib < len(tk) else None
    d = sub_dict("/" + tail) if tail else {}
    pr = _body(d, "PRINT").upper()
    want = set(re.findall(r"[A-Z]+", re.sub(r"\([^)]*\)", "", pr))) or {"MEDIAN", "MEAN", "WGTMEAN", "COD", "PRD", "AAD", "MIN", "MAX", "STDDEV"}
    cl = _opt_num(pr, "CIN", 95.0)
    mb = re.search(r"BCOC\s*\(((?:\s*\([^)]*\)\s*,?)+)\)", pr)
    bcoc = [(float(a), float(c)) for a, c in re.findall(r"\(\s*([-\d.]+)\s*,?\s*([-\d.]+)\s*\)", mb.group(1))] if mb else []
    wcoc = [float(x) for x in tokens(re.search(r"WCOC\s*\(([^)]*)\)", pr).group(1)) if x != ","] if re.search(r"WCOC\s*\(", pr) else []
    for desc, g in ds.groups():
        A = ds.numeric(num, g)
        S = ds.numeric(den, g)
        G = ds.clean(grp, g) if grp else pd.Series("Overall", index=g.index)
        ok = A.notna() & S.notna() & (S > 0) & (G.notna() if grp else True)
        A, S, G = A[ok].to_numpy(float), S[ok].to_numpy(float), G[ok].to_numpy()
        sets = ([(ds.value_label(grp, lv), G == lv) for lv in sorted(pd.unique(G))] if grp else []) + [("Overall", np.ones(len(A), bool))]
        cols = []
        for lab, mk in sets:
            a_, s_ = A[mk], S[mk]
            R = a_ / s_
            n = len(R)
            if n < 2:
                cols.append((lab, {}))
                continue
            med = float(np.median(R))
            mean = float(R.mean())
            sd = float(R.std(ddof=1))
            wm = float(a_.sum() / s_.sum())
            aad = float(np.mean(np.abs(R - med)))
            stats_ = {"N": fi(n), "MEAN": f(mean, 3), "MEDIAN": f(med, 3), "WGTMEAN": f(wm, 3),
                      "MIN": f(R.min(), 3), "MAX": f(R.max(), 3), "RANGE": f(R.max() - R.min(), 3),
                      "STDDEV": f(sd, 3), "AAD": f(aad, 3), "COD": pct(100 * aad / med),
                      "PRD": f(mean / wm, 3), "MNCOV": pct(100 * sd / mean),
                      "MDCOV": pct(100 * math.sqrt(np.sum((R - med) ** 2) / (n - 1)) / med)}
            tcr = st.t.ppf(0.5 + cl / 200, n - 1)
            stats_["MEAN_CI"] = f"{f(mean - tcr * sd / math.sqrt(n), 3)} to {f(mean + tcr * sd / math.sqrt(n), 3)}"
            lo, hi, cov_ = _median_ci(R, cl)
            stats_["MEDIAN_CI"] = f"{f(lo, 3)} to {f(hi, 3)} (actual {pct(100 * cov_)}%)" if np.isfinite(lo) else ""
            V = 0.5 * a_ / med + 0.5 * s_
            L = np.log2(V)
            D = (R - med) / med
            Lc = L - L.mean()
            if np.sum(Lc ** 2) > 0 and n > 2:
                B = float(np.sum(Lc * (D - D.mean())) / np.sum(Lc ** 2))
                C = D.mean() - B * L.mean()
                vB = float(np.sum((C + B * L - D) ** 2) / ((n - 2) * np.sum(Lc ** 2)))
                tt = st.t.ppf(0.5 + cl / 200, n - 2)
                stats_["PRB"] = f(B, 3)
                stats_["PRB_CI"] = f"{f(B - tt * math.sqrt(vB), 3)} to {f(B + tt * math.sqrt(vB), 3)}"
            for lo_, hi_ in bcoc:
                stats_[f"BCOC{lo_}-{hi_}"] = pct(100 * np.mean((R >= lo_) & (R <= hi_)))
            for w_ in wcoc:
                gg = w_ / 100
                stats_[f"WCOC{w_}"] = pct(100 * np.mean((R >= (1 - gg) * med) & (R <= (1 + gg) * med)))
            cols.append((lab, stats_))
        order = [("N", "Count", True), ("MEAN", "Mean", "MEAN" in want), ("MEAN_CI", f"Mean {cl:g}% CI", "MEAN" in want and "CIN" in pr),
                 ("MEDIAN", "Median", "MEDIAN" in want), ("MEDIAN_CI", f"Median {cl:g}% CI", "MEDIAN" in want and "CIN" in pr),
                 ("WGTMEAN", "Weighted Mean", "WGTMEAN" in want), ("MIN", "Minimum", "MIN" in want),
                 ("MAX", "Maximum", "MAX" in want), ("RANGE", "Range", "RANGE" in want),
                 ("STDDEV", "Std. Deviation", "STDDEV" in want), ("AAD", "Average Absolute Deviation", "AAD" in want),
                 ("PRD", "Price Related Differential", "PRD" in want),
                 ("PRB", "Price Related Bias", "PRB" in want), ("PRB_CI", f"PRB {cl:g}% CI", "PRB" in want),
                 ("COD", "Coefficient of Dispersion (%)", "COD" in want),
                 ("MNCOV", "Mean Centered COV (%)", "MNCOV" in want), ("MDCOV", "Median Centered COV (%)", "MDCOV" in want)]
        order += [(f"BCOC{lo_}-{hi_}", f"Coefficient of Concentration, {lo_:g} to {hi_:g} (%)", True) for lo_, hi_ in bcoc]
        order += [(f"WCOC{w_}", f"Coefficient of Concentration, within {w_:g}% of median (%)", True) for w_ in wcoc]
        rows = [[lab] + [c[1].get(k, "") for c in cols] for k, lab, show in order if show]
        b.table(T(f"Ratio Statistics for {ds.var_label(num)} / {ds.var_label(den)}", desc),
                [""] + [c[0] for c in cols], rows)


# ================================================================ SPCHART
def _phi1(x):
    """Normal distribution function of one number (much faster than scipy's array version)."""
    return 0.5 * math.erfc(-x / math.sqrt(2))


@lru_cache(maxsize=None)
def _d2(n):
    if n < 2:
        return float("nan")
    Phi = _phi1
    return integrate.quad(lambda x: 1 - (1 - Phi(x)) ** n - Phi(x) ** n, -12, 12, limit=200)[0]


@lru_cache(maxsize=None)
def _d3(n):
    if n < 2:
        return float("nan")
    Phi = _phi1

    def inner(x):
        Fx = Phi(x)
        return integrate.quad(lambda y: 1 - Fx ** n - (1 - Phi(y)) ** n + (Fx - Phi(y)) ** n, -12, x, limit=100)[0]
    er2 = 2 * integrate.quad(inner, -12, 12, limit=200)[0]
    return math.sqrt(max(er2 - _d2(n) ** 2, 0))


def _c4(n):
    if n < 2:
        return float("nan")
    return math.sqrt(2 / (n - 1)) * safe_exp(math.lgamma(n / 2) - math.lgamma((n - 1) / 2))


RULE_NAMES = {
    "UP": "Greater than +{A} sigma", "LOW": "Less than -{A} sigma",
    "UP2": "2 points out of the last 3 above +2 sigma", "LOW2": "2 points out of the last 3 below -2 sigma",
    "UP1": "4 points out of the last 5 above +1 sigma", "LOW1": "4 points out of the last 5 below -1 sigma",
    "RUN8": "8 consecutive points on one side of the center line",
    "TREND6": "6 consecutive points trending up or down",
    "ALT14": "14 consecutive points alternating up and down",
    "WITHIN15": "15 consecutive points within 1 sigma of the center line",
    "OUT8": "8 consecutive points beyond 1 sigma on either side",
}


def _rules(y, center, ucl, lcl, A, which):
    """Return {index: [rule texts]}. Zones use each point's own sigma ((UCL-CL)/A)."""
    y, center, ucl, lcl = map(lambda v: np.asarray(v, float), (y, center, ucl, lcl))
    sig = (ucl - center) / A
    z = np.where(sig > 0, (y - center) / np.where(sig > 0, sig, 1), 0)
    out = {}

    def add(i, key):
        out.setdefault(i, []).append(RULE_NAMES[key].format(A=f"{A:g}"))
    n = len(y)
    for i in range(n):
        if not np.isfinite(y[i]):
            continue
        if y[i] > ucl[i]:
            add(i, "UP")
        if y[i] < lcl[i]:
            add(i, "LOW")
        if which != "ALL":
            continue
        if i >= 2:
            w = z[i - 2:i + 1]
            if np.sum(w > 2) >= 2 and z[i] > 2:
                add(i, "UP2")
            if np.sum(w < -2) >= 2 and z[i] < -2:
                add(i, "LOW2")
        if i >= 4:
            w = z[i - 4:i + 1]
            if np.sum(w > 1) >= 4 and z[i] > 1:
                add(i, "UP1")
            if np.sum(w < -1) >= 4 and z[i] < -1:
                add(i, "LOW1")
        if i >= 7:
            w = z[i - 7:i + 1]
            if np.all(w > 0) or np.all(w < 0):
                add(i, "RUN8")
            if np.all(np.abs(w) > 1):
                add(i, "OUT8")
        if i >= 5:
            dy = np.diff(y[i - 5:i + 1])
            if np.all(dy > 0) or np.all(dy < 0):
                add(i, "TREND6")
        if i >= 13:
            dy = np.sign(np.diff(y[i - 13:i + 1]))
            if np.all(dy != 0) and np.all(dy[1:] == -dy[:-1]):
                add(i, "ALT14")
        if i >= 14 and np.all(np.abs(z[i - 14:i + 1]) < 1):
            add(i, "WITHIN15")
    return out


def _chart_out(b, desc, title, labels, y, center, ucl, lcl, A, rules, ylabel, xlabel):
    y = np.asarray(y, float)
    center = np.broadcast_to(np.asarray(center, float), y.shape)
    ucl = np.broadcast_to(np.asarray(ucl, float), y.shape)
    lcl = np.broadcast_to(np.asarray(lcl, float), y.shape)
    viol = _rules(y, center, ucl, lcl, A, rules)
    b.chart({"type": "control", "x": [str(x) for x in labels], "y": y.tolist(), "center": center.tolist(),
             "ucl": ucl.tolist(), "lcl": lcl.tolist(), "flag": sorted(viol), "sigmas": A,
             "title": T(title, desc), "xlabel": xlabel, "ylabel": ylabel})
    same = np.allclose(ucl, ucl[0]) and np.allclose(lcl, lcl[0])
    if same:
        b.table(T(f"{title}: Control Limits", desc), ["", "Value"],
                [["Center line", f(center[0], 4)], [f"UCL ({A:g} sigma)", f(ucl[0], 4)], [f"LCL ({A:g} sigma)", f(lcl[0], 4)]])
    else:
        b.table(T(f"{title}: Control Limits", desc), [xlabel, "Value", "Center", "UCL", "LCL"],
                [[str(labels[i]), f(y[i], 4), f(center[i], 4), f(ucl[i], 4), f(lcl[i], 4)] for i in range(len(y))][:200])
    if viol:
        b.table(T(f"{title}: Rule Violations", desc), [xlabel, "Value", "Violations"],
                [[str(labels[i]), f(y[i], 4), "; ".join(v)] for i, v in sorted(viol.items())][:300],
                footnotes=[f"{len(viol)} point(s) violate control rules."])
    else:
        b.text("Rules", T(f"{title}: all points are within the control limits" +
                         (" and no run rules are violated." if rules == "ALL" else "."), desc))


def _capability(b, desc, x_all, sigma_hat, d, how):
    lsl, usl, tgt = _val(d, "LSL", None), _val(d, "USL", None), _val(d, "TARGET", None)
    spec = _body(d, "SPECIFICATION")
    lsl = _opt_num(spec, "LSL", lsl)
    usl = _opt_num(spec, "USL", usl)
    tgt = _opt_num(spec, "TARGET", tgt)
    if lsl is None and usl is None:
        return
    x = np.asarray(x_all, float)
    xb = float(x.mean())
    s = float(x.std(ddof=1))
    rows = []

    def idx(sig, pfx):
        out = []
        both = lsl is not None and usl is not None
        cp = (usl - lsl) / (6 * sig) if both and sig > 0 else float("nan")
        cpl = (xb - lsl) / (3 * sig) if lsl is not None and sig > 0 else float("nan")
        cpu = (usl - xb) / (3 * sig) if usl is not None and sig > 0 else float("nan")
        cpk = np.nanmin([cpl, cpu]) if np.isfinite(cpl) or np.isfinite(cpu) else float("nan")
        out += [(f"{pfx}", cp), (f"{pfx}L", cpl), (f"{pfx}U", cpu), (f"{pfx}K", cpk),
                ("CR" if pfx == "Cp" else "PR", 1 / cp if np.isfinite(cp) and cp else float("nan"))]
        if tgt is not None and both:
            out.append((f"{pfx}M", (usl - lsl) / (6 * math.sqrt(sig ** 2 + (xb - tgt) ** 2))))
        return out
    rows.append(["Capability Sigma", f(sigma_hat, 4), f"estimated from {how}"])
    for nm, v in idx(sigma_hat, "Cp"):
        rows.append([nm, f(v, 3), ""])
    if lsl is not None and usl is not None:
        rows.append(["K", f(2 * abs((usl + lsl) / 2 - xb) / (usl - lsl), 3), ""])
    rows.append(["Process Sigma (total s)", f(s, 4), ""])
    for nm, v in idx(s, "Pp"):
        rows.append([nm, f(v, 3), ""])
    below = st.norm.cdf((lsl - xb) / s) if lsl is not None else 0.0
    above = st.norm.sf((usl - xb) / s) if usl is not None else 0.0
    rows.append(["% outside specification (normal, process sigma)", pct(100 * (below + above)), ""])
    rows.append(["Actual % outside specification", pct(100 * np.mean(((x < lsl) if lsl is not None else False) | ((x > usl) if usl is not None else False))), ""])
    fn = [f"Mean = {f(xb, 4)}; " + ", ".join(f"{k} = {v:g}" for k, v in (("LSL", lsl), ("USL", usl), ("Target", tgt)) if v is not None),
          "The normal distribution is assumed."]
    b.table(T("Process Statistics", desc), ["Statistic", "Value", ""], rows, footnotes=fn)


def spchart(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest if rest.strip().startswith("/") else "/" + rest)
    kinds = [k for k in ("XR", "XS", "IR", "I", "P", "NP", "C", "U") if k in d]
    if not kinds:
        raise SyntaxError_("SPCHART needs one of /XR /XS /IR /I /P /NP /C /U")
    kind = kinds[0]
    spec = _body(d, kind)
    left, right = split_by(spec)
    A = _val(d, "SIGMAS", 3.0)
    span = int(_val(d, "SPAN", 2))
    minsize = int(_val(d, "MINSAMPLE", 2))
    rules = "ALL" if "ALL" in _kw(d, "RULES") else "SIGMAS"
    nonconf = _val(d, "NONCONFORM", 1.0)
    nspec = _body(d, "N").strip()
    capsig = (_body(d, "CAPSIGMA").strip().upper() or {"XR": "RBAR", "XS": "SBAR"}.get(kind, "MRBAR"))
    for desc, g in ds.groups():
        if kind in ("XR", "XS"):
            vars_ = eng.varlist(left, numeric=True)
            if right:  # cases are units
                sub = eng.var(right[0])
                x = ds.numeric(vars_[0], g)
                sg = ds.clean(sub, g)
                ok = x.notna() & sg.notna()
                groups = [(lv, x[ok & (sg == lv)].to_numpy(float)) for lv in levels(ds, sub, g[ok])]
                labels = [ds.value_label(sub, lv) for lv, _ in groups]
                xlabel = ds.var_label(sub)
            else:  # cases are subgroups
                M = pd.concat({v: ds.numeric(v, g) for v in vars_}, axis=1)
                groups = [(i, row.dropna().to_numpy(float)) for i, row in M.iterrows()]
                labels = [str(k + 1) for k in range(len(groups))]
                xlabel = "Sample"
            keep = [(lab, v) for lab, (_, v) in zip(labels, groups) if len(v) >= minsize]
            dropped = len(groups) - len(keep)
            if len(keep) < 2:
                b.text("Warning", T("SPCHART: fewer than 2 subgroups with enough cases", desc))
                continue
            labels = [k[0] for k in keep]
            vals = [k[1] for k in keep]
            ni = np.array([len(v) for v in vals])
            xbar_i = np.array([v.mean() for v in vals])
            N = ni.sum()
            xbar = float((ni * xbar_i).sum() / N)
            yl = ds.var_label(vars_[0]) if right else "Mean"
            if kind == "XR":
                Ri = np.array([v.max() - v.min() for v in vals])
                d2 = np.array([_d2(int(k)) for k in ni])
                d3 = np.array([_d3(int(k)) for k in ni])
                sig = float(np.mean(Ri / d2))
                _chart_out(b, desc, f"X-bar chart: {yl}", labels, xbar_i, xbar, xbar + A * sig / np.sqrt(ni),
                           xbar - A * sig / np.sqrt(ni), A, rules, "Mean", xlabel)
                cen = sig * d2
                _chart_out(b, desc, f"R chart: {yl}", labels, Ri, cen, cen + A * sig * d3,
                           np.maximum(cen - A * sig * d3, 0), A, rules, "Range", xlabel)
            else:
                Si = np.array([v.std(ddof=1) for v in vals])
                c4 = np.array([_c4(int(k)) for k in ni])
                sig = float(np.mean(Si / c4))
                _chart_out(b, desc, f"X-bar chart: {yl}", labels, xbar_i, xbar, xbar + A * sig / np.sqrt(ni),
                           xbar - A * sig / np.sqrt(ni), A, rules, "Mean", xlabel)
                cen = sig * c4
                w = A * sig * np.sqrt(1 - c4 ** 2)
                _chart_out(b, desc, f"s chart: {yl}", labels, Si, cen, cen + w, np.maximum(cen - w, 0), A, rules,
                           "Standard deviation", xlabel)
            if dropped:
                b.text("Note", T(f"{dropped} subgroup(s) with fewer than {minsize} cases were dropped.", desc))
            allx = np.concatenate(vals)
            if capsig == "SBAR":
                s_hat, how = float(np.mean([v.std(ddof=1) / _c4(len(v)) for v in vals])), "the mean standard deviation"
            elif capsig == "WITHIN":
                s_hat = math.sqrt(sum(((v - v.mean()) ** 2).sum() for v in vals) / (ni - 1).sum())
                how = "the within-subgroup variance"
            else:
                s_hat, how = float(np.mean([(v.max() - v.min()) / _d2(len(v)) for v in vals])), "the mean range"
            _capability(b, desc, allx, s_hat, d, how)
        elif kind in ("IR", "I"):
            v = eng.varlist(left, numeric=True)[0]
            x = ds.numeric(v, g)
            ok = x.notna()
            y = x[ok].to_numpy(float)
            labs = [ds.value_label(right[0], z) for z in ds.clean(eng.var(right[0]), g)[ok]] if right else list(range(1, len(y) + 1))
            n = len(y)
            if span > n or n < span + 1:
                b.text("Warning", T(f"SPCHART: the span ({span}) is greater than the number of units ({n})", desc))
                continue
            MR = np.array([y[i - span + 1:i + 1].max() - y[i - span + 1:i + 1].min() for i in range(span - 1, n)])
            mrbar = float(MR.mean())
            d2, d3 = _d2(span), _d3(span)
            xbar = float(y.mean())
            _chart_out(b, desc, f"Individuals chart: {ds.var_label(v)}", labs, y, xbar, xbar + A * mrbar / d2,
                       xbar - A * mrbar / d2, A, rules, ds.var_label(v), ds.var_label(right[0]) if right else "Case")
            if kind == "IR":
                _chart_out(b, desc, f"Moving range chart: {ds.var_label(v)}", labs[span - 1:], MR, mrbar,
                           mrbar * (1 + A * d3 / d2), max(mrbar * (1 - A * d3 / d2), 0), A, rules,
                           f"Moving range (span {span})", ds.var_label(right[0]) if right else "Case")
            _capability(b, desc, y, mrbar / d2, d, f"the mean moving range (span {span})")
        else:
            v = eng.varlist(left, numeric=True)[0]
            if not right:
                raise SyntaxError_(f"SPCHART /{kind} needs: variable BY subgroup")
            sub = eng.var(right[0])
            x = ds.numeric(v, g)
            sg = ds.clean(sub, g)
            ok = x.notna() & sg.notna()
            labs_raw = levels(ds, sub, g[ok])
            if nspec:  # cases are subgroups with counts
                nv = ds.find(nspec)
                nsz = ds.numeric(nv, g) if nv else pd.Series(float(nspec), index=g.index)
                cnt = np.array([x[ok & (sg == lv)].sum() for lv in labs_raw], float)
                ni = np.array([nsz[ok & (sg == lv)].sum() for lv in labs_raw], float)
            else:
                if kind in ("P", "NP"):
                    cnt = np.array([(x[ok & (sg == lv)] == nonconf).sum() for lv in labs_raw], float)
                else:
                    cnt = np.array([x[ok & (sg == lv)].sum() for lv in labs_raw], float)
                ni = np.array([(ok & (sg == lv)).sum() for lv in labs_raw], float)
            keep = (ni > 0) & ~((kind in ("P", "NP")) & (cnt > ni))
            labels = [ds.value_label(sub, lv) for lv, k in zip(labs_raw, keep) if k]
            cnt, ni = cnt[keep], ni[keep]
            equal = np.allclose(ni, ni[0])
            N = ni.sum()
            xl = ds.var_label(sub)
            if kind in ("P", "NP"):
                pbar = cnt.sum() / N
                if kind == "P":
                    w = A * np.sqrt(pbar * (1 - pbar) / ni)
                    _chart_out(b, desc, f"p chart: {ds.var_label(v)}", labels, cnt / ni, pbar, np.minimum(pbar + w, 1),
                               np.maximum(pbar - w, 0), A, rules, "Proportion nonconforming", xl)
                else:
                    cen = ni * pbar
                    w = A * np.sqrt(ni * pbar * (1 - pbar))
                    _chart_out(b, desc, f"np chart: {ds.var_label(v)}", labels, cnt, cen, np.minimum(cen + w, ni),
                               np.maximum(cen - w, 0), A, rules, "Number nonconforming", xl)
                    if not equal:
                        b.text("Warning", T("np charts need equal subgroup sizes; these subgroups differ in size.", desc))
            else:
                ubar = cnt.sum() / N
                if kind == "U":
                    w = A * np.sqrt(ubar / ni)
                    _chart_out(b, desc, f"u chart: {ds.var_label(v)}", labels, cnt / ni, ubar, ubar + w,
                               np.maximum(ubar - w, 0), A, rules, "Defects per unit", xl)
                else:
                    cen = ni * ubar
                    w = A * np.sqrt(cen)
                    _chart_out(b, desc, f"c chart: {ds.var_label(v)}", labels, cnt, cen, cen + w,
                               np.maximum(cen - w, 0), A, rules, "Number of defects", xl)
                    if not equal:
                        b.text("Warning", T("c charts need equal subgroup sizes; these subgroups differ in size.", desc))


# ================================================================ MVA
def _em(X, tol=1e-4, maxit=25):
    """EM estimates of mean and covariance (REML denominator n-1).
    Returns (mu, C, filled X, iterations, converged)."""
    n, p = X.shape
    miss = np.isnan(X)
    mu = np.nanmean(X, axis=0)
    C = np.diag(np.nanvar(X, axis=0, ddof=1))
    pats = {}
    for i in range(n):
        pats.setdefault(miss[i].tobytes(), []).append(i)
    Xf = np.where(miss, mu, X)
    it, conv = 0, False
    for it in range(1, maxit + 1):
        T_ = np.zeros((p, p))
        Xf = X.copy()
        for key, rows in pats.items():
            m = miss[rows[0]]
            if not m.any():
                continue
            o = ~m
            if not o.any():
                Xf[np.ix_(rows, np.where(m)[0])] = mu[m]
                T_[np.ix_(m, m)] += len(rows) * C[np.ix_(m, m)]
                continue
            Coo = C[np.ix_(o, o)]
            Cmo = C[np.ix_(m, o)]
            Bm = Cmo @ np.linalg.pinv(Coo)
            Xf[np.ix_(rows, np.where(m)[0])] = mu[m] + (X[np.ix_(rows, np.where(o)[0])] - mu[o]) @ Bm.T
            T_[np.ix_(m, m)] += len(rows) * (C[np.ix_(m, m)] - Bm @ Cmo.T)
        mu_new = Xf.mean(axis=0)
        Dv = Xf - mu_new
        C_new = (Dv.T @ Dv + T_) / (n - 1)
        # the guide tests only the diagonal; starting from a diagonal matrix that stops after one
        # pass, so every element (scaled by its standard deviations) and the means are tested
        sd = np.sqrt(np.maximum(np.diag(C_new), 1e-300))
        diff = max(np.max(np.abs(C_new - C) / np.outer(sd, sd)), np.max(np.abs(mu_new - mu) / sd))
        mu, C = mu_new, C_new
        if diff <= tol and it > 1:
            conv = True
            break
    return mu, C, Xf, it, conv


def _little(X, mu, C):
    miss = np.isnan(X)
    pats = {}
    for i in range(len(X)):
        pats.setdefault(miss[i].tobytes(), []).append(i)
    d2, df = 0.0, 0
    p = X.shape[1]
    for rows in pats.values():
        o = ~miss[rows[0]]
        if not o.any():
            continue
        ybar = X[np.ix_(rows, np.where(o)[0])].mean(axis=0)
        dv = ybar - mu[o]
        d2 += len(rows) * float(dv @ np.linalg.pinv(C[np.ix_(o, o)]) @ dv)
        df += int(o.sum())
    df -= p
    return d2, df, st.chi2.sf(d2, df) if df > 0 else float("nan")


def _corr(C):
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def _mat_table(b, title, names, M, d=3):
    b.table(title, [""] + names, [[names[i]] + [f(M[i, j], d) for j in range(len(names))] for i in range(len(names))])


def mva(eng, rest, b):
    ds = eng.ds
    head, _, tail = rest.partition("/")
    d = sub_dict("/" + tail) if tail else {}
    allv = eng.varlist(tokens(re.sub(r"(?i)^\s*VARIABLES\s*=", "", head)) if head.strip() else tokens(_body(d, "VARIABLES")))
    cats = eng.varlist(tokens(_body(d, "CATEGORICAL"))) if "CATEGORICAL" in d else []
    quant = [v for v in allv if v not in cats and ds.vars[v].type == "numeric"]
    cats = [v for v in allv if v not in quant]
    if not quant:
        raise SyntaxError_("MVA needs at least one quantitative variable")
    ttest = "TTEST" in d
    tpct = _opt_num(_body(d, "TTEST"), "PERCENT", 5.0)
    em = "EM" in d
    emb = _body(d, "EM")
    tol = _opt_num(emb, "CONVERGENCE", 1e-4)
    maxit = int(_opt_num(emb, "ITERATIONS", 25))
    want_list = "LISTWISE" in d
    want_pair = "PAIRWISE" in d
    tpat = "TPATTERN" in d or not (ttest or em or want_list or want_pair or "REGRESSION" in d)
    ppct = _opt_num(_body(d, "TPATTERN"), "PERCENT", 1.0)
    save = "EM" in _kw(d, "SAVE")
    reg = "REGRESSION" in d
    save_reg = "REGRESSION" in _kw(d, "SAVE")
    for desc, g in ds.groups():
        Q = pd.concat({v: ds.numeric(v, g) for v in quant}, axis=1)
        Cc = pd.concat({v: ds.clean(v, g) for v in cats}, axis=1) if cats else pd.DataFrame(index=g.index)
        n = len(Q)
        X = Q.to_numpy(float)
        miss = np.isnan(X)
        if "NOUNIVARIATE" not in d:
            rows = []
            vlog = n * math.log10(max(n, 2)) * len(allv) > 150000
            for j, v in enumerate(quant):
                x = X[~miss[:, j], j]
                nm = len(x)
                if nm > 1:
                    mean, sd = x.mean(), x.std(ddof=1)
                    if vlog:
                        lo, hi = mean - 2 * sd, mean + 2 * sd
                    else:
                        q1, q3 = np.percentile(x, [25, 75])
                        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
                    rows.append([ds.var_label(v), fi(nm), f(mean, 3), f(sd, 3), fi(n - nm), pct(100 * (n - nm) / n),
                                 fi((x < lo).sum()), fi((x > hi).sum())])
                else:
                    rows.append([ds.var_label(v), fi(nm), "", "", fi(n - nm), pct(100 * (n - nm) / n), "", ""])
            for v in cats:
                nm = int(Cc[v].notna().sum())
                rows.append([ds.var_label(v), fi(nm), "", "", fi(n - nm), pct(100 * (n - nm) / n), "", ""])
            b.table(T("Univariate Statistics", desc), ["", "N", "Mean", "Std. Deviation", "Missing Count", "Missing Percent",
                                                         "No. of Extremes Low", "No. of Extremes High"], rows,
                    footnotes=["Number of cases outside the range (Mean - 2*SD, Mean + 2*SD)." if vlog else
                               "Number of cases outside the range (Q1 - 1.5*IQR, Q3 + 1.5*IQR)."])
        if ttest:
            ind = [j for j, v in enumerate(allv) if 100 * (ds.numeric(v, g).isna().mean() if v in quant else Cc[v].isna().mean()) >= tpct]
            rows = []
            for j in ind:
                v = allv[j]
                mj = Q[v].isna().to_numpy() if v in quant else Cc[v].isna().to_numpy()
                for k, w in enumerate(quant):
                    xp = X[~mj & ~miss[:, k], k]
                    xm = X[mj & ~miss[:, k], k]
                    if len(xp) < 2 or len(xm) < 2 or w == v:
                        tval = dfv = pv = ""
                    else:
                        se2 = xp.var(ddof=1) / len(xp) + xm.var(ddof=1) / len(xm)
                        tt = (xp.mean() - xm.mean()) / math.sqrt(se2) if se2 > 0 else float("nan")
                        dd = se2 ** 2 / ((xp.var(ddof=1) / len(xp)) ** 2 / (len(xp) - 1) + (xm.var(ddof=1) / len(xm)) ** 2 / (len(xm) - 1)) if se2 > 0 else float("nan")
                        tval, dfv, pv = f(tt, 2), f(dd, 1), fp(2 * st.t.sf(abs(tt), dd))
                    rows.append([ds.var_label(v), ds.var_label(w), tval, dfv, pv, fi(len(xp)), fi(len(xm)),
                                 f(xp.mean(), 3) if len(xp) else "", f(xm.mean(), 3) if len(xm) else ""])
            if rows:
                b.table(T("Separate Variance t Tests", desc),
                        ["Indicator (missing in)", "Variable compared", "t", "df", "P(2-tail)", "# Present", "# Missing",
                         "Mean (Present)", "Mean (Missing)"], rows,
                        footnotes=[f"For each variable with at least {tpct:g}% missing, groups are formed by the indicator (present / missing)."])
            else:
                b.text("Note", T(f"No variable has {tpct:g}% or more missing values; no t tests were computed.", desc))
        if tpat:
            Mall = pd.concat([Q.isna(), Cc.isna()], axis=1)[allv]
            pats = Mall.value_counts(sort=True)
            rows = []
            Mv = Mall.to_numpy(bool)
            for key, cnt in pats.items():
                key = key if isinstance(key, tuple) else (key,)
                if 100 * cnt / n < ppct and any(key):
                    continue
                kk = np.array(key, bool)
                complete_if = int(np.sum(~(Mv & ~kk).any(axis=1)))
                rows.append([fi(cnt)] + ["X" if k else "" for k in key] + [fi(complete_if)])
            b.table(T("Tabulated Patterns", desc), ["Number of Cases"] + [ds.var_label(v) for v in allv] +
                    ["Complete if ..."], rows,
                    footnotes=[f"X marks a variable missing in that pattern. Patterns with fewer than {ppct:g}% of cases are not shown.",
                               "Complete if ...: number of complete cases if the variables missing in that pattern are not used."])
        names = [ds.var_label(v) for v in quant]
        if want_list:
            Xl = X[~miss.any(axis=1)]
            if len(Xl) > 1:
                b.table(T("Listwise Means", desc), ["Count"] + names, [[fi(len(Xl))] + [f(x, 3) for x in Xl.mean(axis=0)]])
                Cl = np.cov(Xl, rowvar=False).reshape(len(quant), len(quant))
                _mat_table(b, T("Listwise Covariances", desc), names, Cl)
                _mat_table(b, T("Listwise Correlations", desc), names, _corr(Cl))
            else:
                b.text("Note", T("Fewer than 2 complete cases: listwise statistics not computed.", desc))
        if want_pair:
            p = len(quant)
            N = np.zeros((p, p))
            Mn = np.zeros((p, p))
            Sd = np.zeros((p, p))
            Cv = np.zeros((p, p))
            Rr = np.zeros((p, p))
            for i in range(p):
                for j in range(p):
                    ok = ~miss[:, i] & ~miss[:, j]
                    N[i, j] = ok.sum()
                    xi, xj = X[ok, i], X[ok, j]
                    Mn[i, j] = xi.mean() if len(xi) else np.nan
                    Sd[i, j] = xi.std(ddof=1) if len(xi) > 1 else np.nan
                    Cv[i, j] = np.cov(xi, xj)[0, 1] if len(xi) > 1 else np.nan
                    Rr[i, j] = np.corrcoef(xi, xj)[0, 1] if len(xi) > 1 else np.nan
            _mat_table(b, T("Pairwise Frequencies", desc), names, N, 0)
            b.table(T("Pairwise Means", desc), [""] + names,
                    [[names[i]] + [f(Mn[i, j], 3) for j in range(p)] for i in range(p)],
                    footnotes=["Mean of the row variable using cases where the column variable is also present."])
            _mat_table(b, T("Pairwise Standard Deviations", desc), names, Sd)
            _mat_table(b, T("Pairwise Covariances", desc), names, Cv)
            _mat_table(b, T("Pairwise Correlations", desc), names, Rr)
        if em:
            keep = ~miss.all(axis=1)
            Xe = X[keep]
            if len(Xe) < 3:
                b.text("Note", T("Too few cases for EM.", desc))
                continue
            mu, C, Xf, it, conv = _em(Xe, tol, maxit)
            d2, dfl, pl = _little(Xe, mu, C)
            fn = [f"Little's MCAR test: Chi-Square = {f(d2, 3)}, DF = {dfl}, Sig. = {fp(pl)}"]
            if not conv:
                fn.append(f"The EM algorithm failed to converge in {maxit} iterations.")
            else:
                fn.append(f"EM converged in {it} iterations.")
            b.table(T("EM Means", desc), names, [[f(x, 3) for x in mu]], footnotes=fn)
            _mat_table(b, T("EM Covariances", desc), names, C)
            _mat_table(b, T("EM Correlations", desc), names, _corr(C))
            if save:
                idx = Q.index[keep]
                for j, v in enumerate(quant):
                    full = pd.Series(np.nan, index=ds.df.index)
                    _store(full, g, idx, Xf[:, j])
                    _save_var(ds, f"{v}_EM", full, f"{ds.var_label(v)} (EM imputed)")
        if reg:
            if len(quant) < 2:
                b.text("Note", T("The regression method needs at least two quantitative variables.", desc))
            else:
                from . import stats9
                stats9.mva_regression(eng, ds, b, desc, g, quant, Q, X, miss, _body(d, "REGRESSION"), save_reg)
    if (save and em) or (reg and save_reg):
        eng.changed()
