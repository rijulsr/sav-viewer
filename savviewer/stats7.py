"""Batch 5 (part 1) procedures:
NLR / CNLR (nonlinear regression, unconstrained and constrained, bootstrap standard errors),
SPECTRA (periodogram, spectral density, cross-spectral analysis), PROXIMITIES (distance and
similarity matrices for interval, count and binary data), OPTIMAL BINNING (MDLP supervised
discretization), DCOR (distance correlation) and extra POWER analyses (univariate linear
regression, exact binomial one-sample proportion, related proportions)."""

import math
import re

import numpy as np
import pandas as pd
from scipy import optimize, special, stats as st

from .expr import Evaluator, ExprError, tokenize
from .stats import T, conf_level, f, fi, fp, pct
from .stats2 import _kw, _save_var, _store
from .syntax import SyntaxError_, sub_dict, tokens
from .data import exp as safe_exp


def _body(d, key):
    return " ".join(d.get(key, []))


def _opt(text, key, default=None):
    m = re.search(rf"\b{key}\s*(?:=\s*|\(\s*)([-+\d.eE]+)", text or "", re.I)
    return float(m.group(1)) if m else default


# ================================================================ NLR / CNLR
class _ParamEval(Evaluator):
    """Expression evaluator where parameter names resolve to the current parameter values."""

    def __init__(self, ds, df, params):
        super().__init__(ds, df)
        self.params = params
        self._cache = {}

    def eval(self, text):
        if text not in self._cache:
            self._cache[text] = tokenize(text)
        self.toks = self._cache[text]
        self.i = 0
        v = self._or()
        if self.i < len(self.toks):
            raise ExprError(f"Unexpected token: {self.toks[self.i][1]}")
        return v

    def _atom(self):
        if self.i < len(self.toks):
            kind, val = self.toks[self.i]
            if kind == "name" and val.upper() in self.params and not (
                    self.i + 1 < len(self.toks) and self.toks[self.i + 1] == ("op", "(")):
                self.i += 1
                return float(self.params[val.upper()])
        return super()._atom()


def _parse_params(text):
    out = {}
    for m in re.finditer(r"([A-Za-z_@#$][\w.@#$]*)\s*=\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)", text or ""):
        out[m.group(1).upper()] = float(m.group(2))
    return out


def _parse_constraints(text, names):
    """'a >= 0; b <= 2; a + 2*b <= 10' -> scipy constraint dicts (linear or nonlinear in params)."""
    cons = []
    for part in re.split(r"[;,]|\bAND\b", text or "", flags=re.I):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(.*?)(<=|>=|=)(.*)$", part)
        if not m:
            raise SyntaxError_(f"CNLR: cannot read constraint '{part}'")
        lhs, op, rhs = m.group(1), m.group(2), m.group(3)
        expr = f"({lhs}) - ({rhs})"

        def g(theta, expr=expr):
            pe = _ParamEval_lite(dict(zip(names, theta)))
            return pe.value(expr)
        if op == "<=":
            cons.append({"type": "ineq", "fun": (lambda th, g=g: -g(th)), "text": part})
        elif op == ">=":
            cons.append({"type": "ineq", "fun": g, "text": part})
        else:
            cons.append({"type": "eq", "fun": g, "text": part})
    return cons


class _ParamEval_lite:
    """Arithmetic on parameters only (for constraints)."""

    def __init__(self, params):
        self.params = params

    def value(self, expr):
        env = {k.lower(): v for k, v in self.params.items()}
        env.update({"exp": math.exp, "ln": math.log, "sqrt": math.sqrt, "abs": abs})
        e = re.sub(r"\*\*", "^", expr).replace("^", "**")
        return float(eval(re.sub(r"[A-Za-z_][\w.]*", lambda m: m.group(0).lower(), e), {"__builtins__": {}}, env))


def nlr(eng, rest, b, constrained=False):
    """NLR y [WITH x1 x2] /MODEL='expression' /PARAMETERS a=1 b=0.5 [/CONSTRAINTS a>=0; b<=1]
    [/BOOTSTRAP=n] [/CRITERIA ITER=100 SSCON=1e-8 PCON=1e-8] [/SAVE PRED RESID DERIVATIVES]"""
    ds = eng.ds
    head, _, tail = rest.partition("/")
    d = sub_dict("/" + tail) if tail else {}
    tk = tokens(head)
    if not tk:
        raise SyntaxError_("NLR needs a dependent variable")
    y = eng.var(tk[0])
    model = _body(d, "MODEL").strip().strip("=").strip()
    model = model.strip("'\"")
    if not model:
        raise SyntaxError_("NLR needs /MODEL='expression in parameters and variables'")
    params = _parse_params(_body(d, "PARAMETERS"))
    if not params:
        raise SyntaxError_("NLR needs /PARAMETERS name=start ... (starting values)")
    names = list(params)
    crit = _body(d, "CRITERIA")
    maxit = int(_opt(crit, "ITER", 100))
    sscon = _opt(crit, "SSCON", 1e-8)
    pcon = _opt(crit, "PCON", 1e-8)
    cons = _parse_constraints(_body(d, "CONSTRAINTS"), names) if "CONSTRAINTS" in d else []
    constrained = constrained or bool(cons)
    mboot = re.search(r"\d+", _body(d, "BOOTSTRAP"))
    nboot = (int(mboot.group(0)) if mboot else 100) if "BOOTSTRAP" in d else 0
    saves = _kw(d, "SAVE")
    cl = conf_level(d)
    proc = "CNLR" if constrained else "NLR"
    for desc, g in ds.groups():
        yv = ds.numeric(y, g)
        ok = yv.notna()
        # rows where the model evaluates for the starting values
        pe0 = _ParamEval(ds, g, params)
        try:
            f0 = pd.to_numeric(pe0.series(model), errors="coerce")
        except ExprError as e:
            raise SyntaxError_(f"{proc} model: {e}")
        ok &= f0.notna()
        gd = g[ok]
        Y = yv[ok].to_numpy(float)
        n, p = len(Y), len(names)
        if n <= p:
            b.text("Warning", T(f"{proc}: not enough valid cases", desc))
            continue
        pe = _ParamEval(ds, gd, dict(params))

        def fx(theta, pe=pe):
            pe.params = dict(zip(names, theta))
            v = pe.series(model)
            return pd.to_numeric(v, errors="coerce").to_numpy(float)

        def resid(theta):
            r = Y - fx(theta)
            return np.where(np.isfinite(r), r, 1e10)
        th0 = np.array([params[k] for k in names], float)
        hist = []
        if not constrained:
            res = optimize.least_squares(resid, th0, method="lm", xtol=pcon, ftol=sscon, max_nfev=maxit * (p + 1) * 10)
            theta = res.x
            reason = res.message
            nit = res.nfev
        else:
            def sse(th):
                r = resid(th)
                return float(r @ r)
            res = optimize.minimize(sse, th0, method="SLSQP", constraints=[{k: c[k] for k in ("type", "fun")} for c in cons],
                                    options={"maxiter": maxit, "ftol": sscon})
            theta = res.x
            reason = res.message
            nit = res.nit
        r = Y - fx(theta)
        SSE = float(r @ r)
        # Jacobian of f at the estimate (central differences)
        J = np.zeros((n, p))
        for j in range(p):
            h = 1e-6 * max(1.0, abs(theta[j]))
            e = np.zeros(p)
            e[j] = h
            J[:, j] = (fx(theta + e) - fx(theta - e)) / (2 * h)
        mse = SSE / (n - p)
        A = mse * np.linalg.pinv(J.T @ J)
        se = np.sqrt(np.maximum(np.diag(A), 0))
        tq = st.t.ppf(1 - (1 - cl) / 2, n - p)
        hist.append([fi(nit), f(SSE, 6)] + [f(t, 6) for t in theta])
        b.table(T("Iteration History", desc), ["Function evaluations" if not constrained else "Major iterations",
                                                "Residual Sum of Squares"] + names, hist,
                footnotes=[f"Run stopped: {reason}", f"Model: {y} = {model}"])
        rows = []
        for j, nm in enumerate(names):
            rows.append([nm, f(theta[j], 6), f(se[j], 6), f(theta[j] - tq * se[j], 6), f(theta[j] + tq * se[j], 6)])
        hdr = ["Parameter", "Estimate", "Std. Error", f"{100 * cl:g}% CI Lower", f"{100 * cl:g}% CI Upper"]
        foot = []
        if nboot:
            rng = np.random.default_rng(2000000)
            bs = []
            for _ in range(nboot):
                ix = rng.integers(0, n, n)
                Yb = Y[ix]
                peb = _ParamEval(ds, gd.iloc[ix].reset_index(drop=True), dict(params))

                def rb(th, peb=peb, Yb=Yb):
                    peb.params = dict(zip(names, th))
                    v = pd.to_numeric(peb.series(model), errors="coerce").to_numpy(float)
                    rr = Yb - v
                    return np.where(np.isfinite(rr), rr, 1e10)
                try:
                    if constrained:
                        rr_ = optimize.minimize(lambda th: float(rb(th) @ rb(th)), theta, method="SLSQP",
                                                constraints=[{k: c[k] for k in ("type", "fun")} for c in cons],
                                                options={"maxiter": maxit})
                    else:
                        rr_ = optimize.least_squares(rb, theta, method="lm", max_nfev=maxit * (p + 1) * 10)
                    bs.append(rr_.x)
                except (ValueError, np.linalg.LinAlgError):
                    continue
            bs = np.array(bs)
            if len(bs) > 2:
                bse = bs.std(axis=0, ddof=1)
                lo, hi = np.percentile(bs, [50 * (1 - cl), 100 - 50 * (1 - cl)], axis=0)
                hdr += ["Bootstrap SE", "Bootstrap Lower", "Bootstrap Upper"]
                for j in range(p):
                    rows[j] += [f(bse[j], 6), f(lo[j], 6), f(hi[j], 6)]
                foot.append(f"Bootstrap: {len(bs)} samples (seed 2000000), percentile intervals.")
        if constrained and cons:
            foot.append("Constraints: " + "; ".join(c["text"] for c in cons))
        b.table(T("Parameter Estimates", desc), hdr, rows, footnotes=foot)
        dsd = np.sqrt(np.maximum(np.diag(A), 1e-300))
        corr = A / np.outer(dsd, dsd)
        b.table(T("Correlations of Parameter Estimates", desc), [""] + names,
                [[nm] + [f(corr[i, j], 3) for j in range(p)] for i, nm in enumerate(names)])
        unc = float(Y @ Y)
        corr_t = float(((Y - Y.mean()) ** 2).sum())
        b.table(T("ANOVA", desc), ["Source", "Sum of Squares", "df", "Mean Squares"],
                [["Regression", f(unc - SSE, 3), fi(p), f((unc - SSE) / p, 3)],
                 ["Residual", f(SSE, 3), fi(n - p), f(mse, 3)],
                 ["Uncorrected Total", f(unc, 3), fi(n), ""],
                 ["Corrected Total", f(corr_t, 3), fi(n - 1), ""]],
                footnotes=[f"Dependent variable: {ds.var_label(y)}",
                           f"R squared = 1 - (Residual Sum of Squares) / (Corrected Sum of Squares) = {f(1 - SSE / corr_t, 3)}"])
        if saves:
            fitted = fx(theta)
            idx = gd.index
            for key, nm, vals, lab in (("PRED", "PRED_", fitted, "Predicted Values"), ("RESID", "RESID", r, "Residuals")):
                if key in saves:
                    full = pd.Series(np.nan, index=ds.df.index)
                    _store(full, g, idx, vals)
                    _save_var(ds, nm, full, lab)
            if "DERIVATIVES" in saves:
                for j, nm in enumerate(names):
                    full = pd.Series(np.nan, index=ds.df.index)
                    _store(full, g, idx, J[:, j])
                    _save_var(ds, f"d.{nm.lower()}"[:64], full, f"Derivative with respect to {nm}")
    if saves:
        eng.changed()


def cnlr(eng, rest, b):
    nlr(eng, rest, b, constrained=True)


# ================================================================ SPECTRA
LAG_WINDOWS = {
    "HAMMING": lambda u: 0.54 + 0.46 * np.cos(np.pi * u),
    "TUKEY": lambda u: 0.5 + 0.5 * np.cos(np.pi * u),
    "BARTLETT": lambda u: 1 - u,
    "PARZEN": lambda u: np.where(u <= 0.5, 1 - 6 * u ** 2 + 6 * u ** 3, 2 * (1 - u) ** 3),
}


def _weights(window, span, N):
    """Frequency-domain weights W_j, j = -p..p (p = span // 2), applied to periodogram ordinates.
    Daniell: equal weights. Lag windows: their spectral window (1/2π)[1 + 2 Σ w(k/p) cos kθ]
    evaluated at θ = 2πj/N, truncated at zero and normalised to sum to one."""
    p = max(int(span) // 2, 0)
    if window == "NONE" or p == 0:
        return np.array([1.0])
    j = np.arange(-p, p + 1)
    if window in ("DANIELL", "UNIT"):
        w = np.ones(len(j))
    elif window in LAG_WINDOWS:
        th = 2 * math.pi * j / N
        k = np.arange(1, p + 1)
        lw = LAG_WINDOWS[window](k / p)
        w = (1 + 2 * (lw[None, :] * np.cos(np.outer(th, k))).sum(1)) / (2 * math.pi)
    else:
        raise SyntaxError_("WINDOW must be HAMMING, TUKEY, PARZEN, BARTLETT, DANIELL or NONE")
    w = np.maximum(w, 0)
    return w / w.sum()


def _smooth(J, w):
    """Smooth periodogram ordinates J[1..q] with symmetric weights (reflection at both ends)."""
    p = len(w) // 2
    if p == 0:
        return J.copy()
    q = len(J)
    out = np.zeros(q)
    for k in range(q):
        acc = 0.0
        for jj in range(-p, p + 1):
            m = k + jj
            if m < 0:
                m = -m - 1
            if m >= q:
                m = 2 * q - m - 1
            m = min(max(m, 0), q - 1)
            acc += w[jj + p] * J[m]
        out[k] = acc
    return out


def _fourier(x):
    N = len(x)
    q = N // 2
    t = np.arange(N)
    K = np.arange(1, q + 1)
    ang = 2 * math.pi * np.outer(K, t) / N
    a = 2 / N * (np.cos(ang) @ x)
    bb = 2 / N * (np.sin(ang) @ x)
    return K / N, a, bb


def spectra(eng, rest, b):
    """SPECTRA VARIABLES=x [y] /WINDOW=HAMMING(5)|TUKEY|PARZEN|BARTLETT|DANIELL|NONE /CENTER /CROSS
    /PLOT=P S [BY FREQ|PERIOD] /SAVE=FREQ PER SIN COS P S [RC IC CS QS PH A G K]"""
    ds = eng.ds
    d = sub_dict(rest)
    vars_ = eng.varlist(tokens(_body(d, "VARIABLES") or _body(d, "")), numeric=True)
    if not vars_:
        raise SyntaxError_("SPECTRA needs VARIABLES=")
    wtxt = _body(d, "WINDOW").upper().strip() or "HAMMING"
    m = re.match(r"([A-Z\-]+)\s*(?:\(\s*(\d+)\s*\))?", wtxt)
    window = m.group(1).replace("TUKEY-HAMMING", "HAMMING")
    span = int(m.group(2)) if m.group(2) else 5
    center = "CENTER" in d
    cross = "CROSS" in d
    plots = _kw(d, "PLOT") or {"P", "S"}
    byper = "PERIOD" in plots
    if ds.split:
        b.text("Note", "SPECTRA ignores SPLIT FILE: each series is analysed whole.")
    data = pd.concat({v: ds.numeric(v, ds.active()) for v in vars_}, axis=1)
    if data.isna().any().any():
        raise SyntaxError_("SPECTRA: the series contain missing values (use Replace missing values first)")
    N = len(data)
    if N < 4:
        raise SyntaxError_("SPECTRA needs at least 4 cases")
    w = _weights(window, span, N)
    res = {}
    for v in vars_:
        x = data[v].to_numpy(float)
        if center:
            x = x - x.mean()
        fr, a, bb = _fourier(x)
        I = N / 2 * (a ** 2 + bb ** 2)
        J = I / (4 * math.pi)
        S = _smooth(J, w)
        res[v] = (fr, a, bb, I, S)
        rows = [[fi(k + 1), f(fr[k], 4), f(1 / fr[k], 3), f(a[k], 4), f(bb[k], 4), f(I[k], 4), f(S[k], 4)]
                for k in range(len(fr))]
        b.table(f"Univariate Statistics — {ds.var_label(v)}", ["", "Frequency", "Period", "Cosine Transform",
                                                               "Sine Transform", "Periodogram", "Spectral Density Estimate"],
                rows[:2000], footnotes=[f"Window: {window.title()}, span {span if window != 'NONE' else '-'}"
                                        + ("; series centered" if center else ""), "Spectral density = smoothed periodogram / (4π)."])
        xs = (1 / fr).tolist() if byper else fr.tolist()
        if "P" in plots:
            b.chart({"type": "lines", "series": [{"name": "Periodogram", "x": xs, "y": I.tolist()}],
                     "title": f"Periodogram of {ds.var_label(v)}", "xlabel": "Period" if byper else "Frequency", "ylabel": "Periodogram"})
        if "S" in plots:
            b.chart({"type": "lines", "series": [{"name": "Spectral density", "x": xs, "y": S.tolist()}],
                     "title": f"Spectral Density of {ds.var_label(v)} ({window.title()} window)",
                     "xlabel": "Period" if byper else "Frequency", "ylabel": "Spectral density"})
    if cross and len(vars_) >= 2:
        x0 = vars_[0]
        fr, ax_, bx, Ix, Sx = res[x0]
        for v in vars_[1:]:
            _, ay, by_, Iy, Sy = res[v]
            # cross-periodogram (real and imaginary parts), then smoothed co- and quadrature spectra
            rc = N / 2 * (ax_ * ay + bx * by_)
            ic = N / 2 * (bx * ay - ax_ * by_)
            CS = _smooth(rc / (4 * math.pi), w)
            QS = _smooth(ic / (4 * math.pi), w)
            amp = np.sqrt(CS ** 2 + QS ** 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                coh = np.where(Sx * Sy > 0, amp ** 2 / (Sx * Sy), np.nan)
                gain = np.where(Sx > 0, amp / Sx, np.nan)
            phase = np.arctan2(-QS, CS)
            rows = [[fi(k + 1), f(fr[k], 4), f(rc[k], 4), f(ic[k], 4), f(CS[k], 4), f(QS[k], 4), f(amp[k], 4),
                     f(coh[k], 4), f(phase[k], 4), f(gain[k], 4)] for k in range(len(fr))]
            b.table(f"Bivariate Statistics — {ds.var_label(x0)} with {ds.var_label(v)}",
                    ["", "Frequency", "Cross Periodogram (real)", "Cross Periodogram (imaginary)", "Cospectral Density",
                     "Quadrature Spectrum", "Cross Amplitude", "Squared Coherency", "Phase Spectrum", "Gain"], rows[:2000])
            b.chart({"type": "lines", "series": [{"name": "Squared coherency", "x": fr.tolist(), "y": np.nan_to_num(coh).tolist()}],
                     "title": f"Squared Coherency: {ds.var_label(x0)} and {ds.var_label(v)}", "xlabel": "Frequency",
                     "ylabel": "Squared coherency"})
    saves = _kw(d, "SAVE")
    if saves:
        b.text("Note", "SPECTRA /SAVE is not supported (cases are periods, not frequencies); export the table instead.")


# ================================================================ PROXIMITIES
BIN_SIM = {"RR", "SM", "JACCARD", "DICE", "SS1", "RT", "SS2", "K1", "SS3", "K2", "SS4", "HAMANN", "OCHIAI", "SS5",
           "PHI", "LAMBDA", "D", "Y", "Q"}
BIN_DIS = {"BEUCLID", "BSEUCLID", "SIZE", "PATTERN", "BSHAPE", "DISPER", "VARIANCE", "BLWMN"}
INT_DIS = {"EUCLID", "SEUCLID", "CHEBYCHEV", "BLOCK", "MINKOWSKI", "POWER", "CHISQ", "PH2"}
INT_SIM = {"CORRELATION", "COSINE"}


def _binary_measure(m, a, b_, c, d):
    n = a + b_ + c + d
    with np.errstate(divide="ignore", invalid="ignore"):
        if m == "RR":
            return a / n
        if m == "SM":
            return (a + d) / n
        if m == "JACCARD":
            return a / (a + b_ + c)
        if m == "DICE":
            return 2 * a / (2 * a + b_ + c)
        if m == "SS1":
            return 2 * (a + d) / (2 * (a + d) + b_ + c)
        if m == "RT":
            return (a + d) / (a + d + 2 * (b_ + c))
        if m == "SS2":
            return a / (a + 2 * (b_ + c))
        if m == "K1":
            return np.where(b_ + c == 0, 9999.999, a / (b_ + c))
        if m == "SS3":
            return np.where(b_ + c == 0, 9999.999, (a + d) / (b_ + c))
        if m == "K2":
            return (a / (a + b_) + a / (a + c)) / 2
        if m == "SS4":
            return (a / (a + b_) + a / (a + c) + d / (b_ + d) + d / (c + d)) / 4
        if m == "HAMANN":
            return ((a + d) - (b_ + c)) / n
        if m == "OCHIAI":
            return a / np.sqrt((a + b_) * (a + c))
        if m == "SS5":
            return a * d / np.sqrt((a + b_) * (a + c) * (b_ + d) * (c + d))
        if m == "PHI":
            return (a * d - b_ * c) / np.sqrt((a + b_) * (a + c) * (b_ + d) * (c + d))
        if m in ("LAMBDA", "D"):
            t1 = np.maximum(a, b_) + np.maximum(c, d) + np.maximum(a, c) + np.maximum(b_, d)
            t2 = np.maximum(a + c, b_ + d) + np.maximum(a + b_, c + d)
            return (t1 - t2) / (2 * n - t2) if m == "LAMBDA" else (t1 - t2) / (2 * n)
        if m == "Y":
            return (np.sqrt(a * d) - np.sqrt(b_ * c)) / (np.sqrt(a * d) + np.sqrt(b_ * c))
        if m == "Q":
            return (a * d - b_ * c) / (a * d + b_ * c)
        if m == "BEUCLID":
            return np.sqrt(b_ + c)
        if m == "BSEUCLID":
            return b_ + c
        if m == "SIZE":
            return (b_ - c) ** 2 / n ** 2
        if m == "PATTERN":
            return b_ * c / n ** 2
        if m == "BSHAPE":
            return (n * (b_ + c) - (b_ - c) ** 2) / n ** 2
        if m == "DISPER":
            return (a * d - b_ * c) / n ** 2
        if m == "VARIANCE":
            return (b_ + c) / (4 * n)
        if m == "BLWMN":
            return (b_ + c) / (2 * a + b_ + c)
    raise SyntaxError_(f"Unknown binary measure {m}")


def _standardize(X, how, by_case):
    if how in ("NONE", ""):
        return X
    A = X.T if by_case else X
    out = A.copy()
    for j in range(A.shape[1]):
        col = A[:, j]
        mu, sd, mn, mx = col.mean(), col.std(ddof=1) if len(col) > 1 else 0, col.min(), col.max()
        rg = mx - mn
        if how == "Z":
            out[:, j] = (col - mu) / sd if sd > 0 else 0.0
        elif how == "RANGE":
            out[:, j] = col / rg if rg > 0 else col
        elif how == "RESCALE":
            out[:, j] = (col - mn) / rg if rg > 0 else 0.0
        elif how == "MAX":
            out[:, j] = col / mx if mx != 0 else col
        elif how == "MEAN":
            out[:, j] = col / mu if mu != 0 else col
        elif how == "SD":
            out[:, j] = col / sd if sd > 0 else col
        else:
            raise SyntaxError_("STANDARDIZE must be Z, RANGE, RESCALE, MAX, MEAN, SD or NONE")
    return out.T if by_case else out


def proximity_matrix(X, measure, par=(2.0, 2.0), present=1.0, absent=0.0):
    """Rows of X are the items being compared."""
    k = X.shape[0]
    M = np.zeros((k, k))
    if measure in BIN_SIM | BIN_DIS:
        P = (X == present).astype(float)
        Q = (X == absent).astype(float)
        a = P @ P.T
        bb = P @ Q.T
        c = Q @ P.T
        dd = Q @ Q.T
        M = _binary_measure(measure, a, bb, c, dd)
        if measure in BIN_SIM:
            np.fill_diagonal(M, np.where(np.isfinite(np.diag(M)), np.diag(M), 1.0))
        return np.asarray(M, float)
    for i in range(k):
        for j in range(k):
            x, y = X[i], X[j]
            if measure == "EUCLID":
                M[i, j] = math.sqrt(np.sum((x - y) ** 2))
            elif measure == "SEUCLID":
                M[i, j] = np.sum((x - y) ** 2)
            elif measure == "CHEBYCHEV":
                M[i, j] = np.max(np.abs(x - y))
            elif measure == "BLOCK":
                M[i, j] = np.sum(np.abs(x - y))
            elif measure == "MINKOWSKI":
                M[i, j] = np.sum(np.abs(x - y) ** par[0]) ** (1 / par[0])
            elif measure == "POWER":
                M[i, j] = np.sum(np.abs(x - y) ** par[0]) ** (1 / par[1])
            elif measure == "CORRELATION":
                M[i, j] = np.corrcoef(x, y)[0, 1]
            elif measure == "COSINE":
                M[i, j] = (x @ y) / math.sqrt((x @ x) * (y @ y))
            elif measure in ("CHISQ", "PH2"):
                tab = np.vstack([x, y])
                tot = tab.sum()
                E = np.outer(tab.sum(1), tab.sum(0)) / tot
                with np.errstate(divide="ignore", invalid="ignore"):
                    chi = np.nansum(np.where(E > 0, (tab - E) ** 2 / E, 0.0))
                M[i, j] = math.sqrt(chi) if measure == "CHISQ" else math.sqrt(chi / tot)
            else:
                raise SyntaxError_(f"Unknown measure {measure}")
    return M


def proximities(eng, rest, b):
    """PROXIMITIES vars /VIEW=CASE|VARIABLE /MEASURE=EUCLID|... [ABSOLUTE REVERSE RESCALE]
    /STANDARDIZE=[VARIABLE|CASE] Z|RANGE|RESCALE|MAX|MEAN|SD|NONE /ID=var /PRINT=PROXIMITIES"""
    ds = eng.ds
    head, _, tail = rest.partition("/")
    vars_ = eng.varlist(tokens(head), numeric=True)
    if not vars_:
        raise SyntaxError_("PROXIMITIES needs variables")
    d = sub_dict("/" + tail) if tail else {}
    view = "VARIABLE" if "VARIABLE" in _kw(d, "VIEW") else "CASE"
    mtxt = _body(d, "MEASURE").upper() or "EUCLID"
    m = re.match(r"\s*([A-Z0-9]+)\s*(?:\(([^)]*)\))?", mtxt)
    measure = m.group(1)
    margs = [float(x) for x in re.findall(r"[-\d.]+", m.group(2) or "")]
    trans = set(re.findall(r"\b(ABSOLUTE|REVERSE|RESCALE)\b", mtxt[m.end():]))
    if measure not in BIN_SIM | BIN_DIS | INT_DIS | INT_SIM:
        raise SyntaxError_(f"Unknown proximity measure {measure}")
    if measure in ("MINKOWSKI",):
        par = (margs[0] if margs else 2.0, margs[0] if margs else 2.0)
    elif measure == "POWER":
        par = (margs[0] if margs else 2.0, margs[1] if len(margs) > 1 else 2.0)
    else:
        par = (2.0, 2.0)
    present, absent = (margs + [1.0, 0.0])[:2] if measure in BIN_SIM | BIN_DIS else (1.0, 0.0)
    stxt = _body(d, "STANDARDIZE").upper()
    how = next((k for k in ("Z", "RANGE", "RESCALE", "MAX", "MEAN", "SD", "NONE") if re.search(rf"\b{k}\b", stxt)), "NONE")
    by_case = bool(re.search(r"\bCASE\b", stxt))
    if measure in BIN_SIM | BIN_DIS | {"CHISQ", "PH2"} and how != "NONE":
        raise SyntaxError_("STANDARDIZE applies to interval measures only")
    idv = eng.var(_body(d, "ID")) if "ID" in d else None
    for desc, g in ds.groups():
        if "__row__" in g:
            g = g[~g["__row__"].duplicated()]
        data = pd.concat({v: ds.numeric(v, g) for v in vars_}, axis=1)
        okm = data.notna().all(axis=1)
        nmiss = int((~okm).sum())
        data = data[okm]
        X = data.to_numpy(float)
        X = _standardize(X, how, by_case)
        items = X if view == "CASE" else X.T
        if view == "CASE":
            labels = ([str(ds.value_label(idv, x)) for x in ds.clean(idv, g)[okm]] if idv
                      else [str(i) for i in range(1, len(X) + 1)])
            labels = [f"{i + 1}:{l}" if idv else l for i, l in enumerate(labels)]
        else:
            labels = [ds.var_label(v) for v in vars_]
        if len(items) > 2000:
            raise SyntaxError_("PROXIMITIES: more than 2000 items; use VIEW=VARIABLE or select fewer cases")
        M = proximity_matrix(items, measure, par, present, absent)
        is_sim = measure in BIN_SIM | INT_SIM
        if "ABSOLUTE" in trans:
            M = np.abs(M)
        if "REVERSE" in trans:
            M = -M
            is_sim = not is_sim
        if "RESCALE" in trans:
            off = ~np.eye(len(M), dtype=bool)
            lo, hi = M[off].min(), M[off].max()
            M = (M - lo) / (hi - lo) if hi > lo else M
            np.fill_diagonal(M, 0.0 if not is_sim else 1.0)
        b.table(T("Case Processing Summary", desc), ["", "N", "Percent"],
                [["Valid", fi(len(data)), pct(100 * len(data) / max(len(g), 1))],
                 ["Missing", fi(nmiss), pct(100 * nmiss / max(len(g), 1))],
                 ["Total", fi(len(g)), "100.0"]])
        show = min(len(M), 100)
        rows = [[labels[i]] + [f(M[i, j], 3) for j in range(show)] for i in range(show)]
        name = {"EUCLID": "Euclidean Distance", "SEUCLID": "Squared Euclidean Distance", "CORRELATION": "Correlation between Vectors of Values",
                "COSINE": "Cosine of Vectors of Values", "BLOCK": "Block Distance", "CHEBYCHEV": "Chebychev Distance",
                "MINKOWSKI": f"Minkowski({par[0]:g}) Distance", "POWER": f"Power({par[0]:g},{par[1]:g}) Distance",
                "CHISQ": "Chi-square between Sets of Frequencies", "PH2": "Phi-square between Sets of Frequencies"}.get(measure, measure.title())
        foot = [("This is a similarity matrix" if is_sim else "This is a dissimilarity matrix") + f" ({name}).",
                f"Proximities between {'cases' if view == 'CASE' else 'variables'}."]
        if how != "NONE":
            foot.append(f"Values standardized ({how}) by {'case' if by_case else 'variable'} before computing.")
        if trans:
            foot.append("Transformations: " + ", ".join(sorted(trans)).title())
        if len(M) > show:
            foot.append(f"Only the first {show} of {len(M)} items are shown.")
        b.table(T("Proximity Matrix", desc), [""] + labels[:show], rows, footnotes=foot)


# ================================================================ OPTIMAL BINNING (MDLP)
def _ent(counts):
    tot = counts.sum()
    if tot <= 0:
        return 0.0
    p = counts[counts > 0] / tot
    return float(-(p * np.log2(p)).sum())


def _mdlp(M, lo, hi):
    """Recursive MDLP on rows lo..hi-1 of the value-by-class count matrix M; returns cut indices
    (a cut at index i separates rows < i from rows >= i)."""
    cuts = []
    stack = [(lo, hi)]
    while stack:
        lo, hi = stack.pop()
        sub = M[lo:hi]
        if hi - lo < 2:
            continue
        tot = sub.sum(0)
        N = tot.sum()
        ent = _ent(tot)
        cum = np.cumsum(sub, axis=0)
        best, bi = None, None
        for i in range(1, hi - lo):
            left, right = cum[i - 1], tot - cum[i - 1]
            # candidate only if the two adjacent values do not belong to the same single class
            a1, a2 = sub[i - 1], sub[i]
            if (a1 > 0).sum() == 1 and (a2 > 0).sum() == 1 and np.argmax(a1) == np.argmax(a2):
                continue
            e = (left.sum() * _ent(left) + right.sum() * _ent(right)) / N
            if best is None or e < best - 1e-12:
                best, bi = e, i
        if bi is None:
            continue
        left, right = cum[bi - 1], tot - cum[bi - 1]
        gain = ent - best
        k, k1, k2 = (tot > 0).sum(), (left > 0).sum(), (right > 0).sum()
        delta = math.log2(3 ** k - 2) - (k * ent - k1 * _ent(left) - k2 * _ent(right))
        if gain > (math.log2(N - 1) + delta) / N:
            cuts.append(lo + bi)
            stack.append((lo, lo + bi))
            stack.append((lo + bi, hi))
    return sorted(cuts)


def optimal_binning(eng, rest, b):
    """OPTIMAL BINNING /VARIABLES GUIDE=g BIN=x1 x2 [SAVE=YES (INTO=new1 new2)]
    /CRITERIA METHOD=MDLP|EQUALFREQ(BINS=10) PREPROCESS=EQUALFREQ(BINS=1000)|NONE FORCEMERGE=0
    LOWEREND=UNBOUNDED|OBSERVED UPPEREND=UNBOUNDED|OBSERVED /PRINT ENDPOINTS DESCRIPTIVES ENTROPY"""
    ds = eng.ds
    d = sub_dict(rest if rest.strip().startswith("/") else "/" + rest)
    vb = _body(d, "VARIABLES")
    mg = re.search(r"GUIDE\s*=\s*(\S+)", vb, re.I)
    mb = re.search(r"BIN\s*=\s*(.*?)(?=\bSAVE\b|$)", vb, re.I)
    if not mb:
        raise SyntaxError_("OPTIMAL BINNING needs /VARIABLES [GUIDE=g] BIN=x ...")
    bins_v = eng.varlist(tokens(mb.group(1)), numeric=True)
    guide = eng.var(mg.group(1)) if mg else None
    save = bool(re.search(r"SAVE\s*=\s*YES", vb, re.I))
    into = re.search(r"INTO\s*=\s*([^)]*)", vb, re.I)
    into = tokens(into.group(1)) if into else []
    crit = _body(d, "CRITERIA").upper()
    method = "EQUALFREQ" if re.search(r"METHOD\s*=\s*EQUALFREQ", crit) else "MDLP"
    if method == "MDLP" and not guide:
        raise SyntaxError_("MDLP binning needs a GUIDE variable (or METHOD=EQUALFREQ(BINS=n))")
    nbins = int(_opt(re.search(r"METHOD\s*=\s*EQUALFREQ\s*\(([^)]*)\)", crit).group(1) if re.search(r"METHOD\s*=\s*EQUALFREQ\s*\(", crit) else "", "BINS", 10))
    pre = None if re.search(r"PREPROCESS\s*=\s*NONE", crit) else int(_opt(crit[crit.find("PREPROCESS"):] if "PREPROCESS" in crit else "", "BINS", 1000))
    merge = _opt(crit, "FORCEMERGE", 0.0)
    lower_obs = bool(re.search(r"LOWEREND\s*=\s*OBSERVED", crit))
    upper_obs = not re.search(r"UPPEREND\s*=\s*UNBOUNDED", crit) and bool(re.search(r"UPPEREND\s*=\s*OBSERVED", crit))
    prints = _kw(d, "PRINT") or {"ENDPOINTS", "DESCRIPTIVES", "ENTROPY"}
    desc_rows, ent_rows = [], []
    for desc, g in ds.groups():
        gv = ds.clean(guide, g) if guide else None
        for k, v in enumerate(bins_v):
            x = ds.numeric(v, g)
            ok = x.notna() & (gv.notna() if guide is not None else True)
            xv = x[ok].to_numpy(float)
            classes = sorted(gv[ok].unique()) if guide is not None else [None]
            cv = gv[ok].to_numpy() if guide is not None else np.zeros(len(xv))
            if len(xv) == 0:
                continue
            uniq = np.unique(xv)
            # candidate boundaries (pre-binning by equal frequency when there are many distinct values)
            if method == "EQUALFREQ":
                qs = np.unique(np.quantile(xv, np.arange(1, nbins) / nbins, method="inverted_cdf"))
                cutvals = [float(uniq[uniq > q][0]) for q in qs if (uniq > q).any()]
            else:
                if pre and len(uniq) > pre:
                    qs = np.unique(np.quantile(xv, np.arange(1, pre) / pre, method="inverted_cdf"))
                    grp_edges = np.unique(np.concatenate([[uniq[0]], [uniq[uniq > q][0] for q in qs if (uniq > q).any()]]))
                else:
                    grp_edges = uniq
                gi = np.searchsorted(grp_edges, xv, side="right") - 1
                Mtab = np.zeros((len(grp_edges), len(classes)))
                for ci, c in enumerate(classes):
                    np.add.at(Mtab[:, ci], gi[cv == c], 1.0)
                cuts = _mdlp(Mtab, 0, len(grp_edges))
                cutvals = [float(grp_edges[i]) for i in cuts]
            edges = sorted(set(cutvals))
            # force-merge sparse bins into the neighbour with fewer cases
            if merge and merge > 0:
                changed = True
                while changed and edges:
                    changed = False
                    bi_ = np.searchsorted(edges, xv, side="right")
                    cnt = np.bincount(bi_, minlength=len(edges) + 1)
                    small = np.where(cnt < merge / 100 * len(xv))[0]
                    if len(small):
                        s = int(small[np.argmin(cnt[small])])
                        if s == 0:
                            edges.pop(0)
                        elif s == len(edges):
                            edges.pop(-1)
                        else:
                            edges.pop(s if cnt[s + 1] < cnt[s - 1] else s - 1)
                        changed = True
            bidx = np.searchsorted(edges, xv, side="right")
            nb = len(edges) + 1
            lows = [xv.min() if lower_obs else None] + edges
            highs = edges + [xv.max() if upper_obs else None]
            if "ENDPOINTS" in prints:
                rows = []
                for i in range(nb):
                    inb = bidx == i
                    r = [fi(i + 1), "" if lows[i] is None else f(lows[i], 3), "" if highs[i] is None else f(highs[i], 3)]
                    if guide is not None:
                        r += [fi((cv[inb] == c).sum()) for c in classes]
                    r.append(fi(inb.sum()))
                    rows.append(r)
                hdr = ["Bin", "End Point: Lower", "End Point: Upper"] + \
                      ([f"{ds.var_label(guide)} = {ds.value_label(guide, c)}" for c in classes] if guide is not None else []) + ["Total"]
                b.table(T(f"Binning Summary — {ds.var_label(v)}", desc), hdr, rows,
                        footnotes=["Each bin is computed as Lower <= value < Upper; blank = unbounded.",
                                   f"Method: {'MDLP (supervised by ' + ds.var_label(guide) + ')' if method == 'MDLP' else f'equal frequency ({nbins} bins)'}."])
            desc_rows.append([ds.var_label(v), fi(len(xv)), f(xv.min(), 3), f(xv.max(), 3), fi(len(uniq)), fi(nb)])
            if guide is not None:
                ent = 0.0
                for i in range(nb):
                    inb = bidx == i
                    cnts = np.array([(cv[inb] == c).sum() for c in classes], float)
                    ent += inb.sum() / len(xv) * _ent(cnts)
                ent_rows.append([ds.var_label(v), f(ent, 3)])
            if save:
                name = into[k] if k < len(into) else f"{v}_bin"
                full = pd.Series(np.nan, index=ds.df.index)
                xs_all = ds.numeric(v, g)
                okall = xs_all.notna()
                _store(full, g, xs_all[okall].index, np.searchsorted(edges, xs_all[okall].to_numpy(float), side="right") + 1.0)
                prev = full if name not in ds.df else ds.df[name].where(full.isna(), full)
                if name in ds.df:
                    ds.df[name] = prev
                else:
                    _save_var(ds, name, full, f"{ds.var_label(v)} (binned)", fmt="F5.0", measure="ordinal")
        if "DESCRIPTIVES" in prints and desc_rows:
            b.table(T("Descriptive Statistics", desc), ["", "N", "Minimum", "Maximum", "Number of Distinct Values", "Number of Bins"], desc_rows)
        if "ENTROPY" in prints and ent_rows:
            b.table(T("Model Entropy", desc), ["", "Model Entropy"], ent_rows,
                    footnotes=["Smaller model entropy indicates a better guide-variable prediction from the bins."])
        desc_rows, ent_rows = [], []
    if save:
        eng.changed()


# ================================================================ DISTANCE CORRELATION
def _dcenter(x):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    a = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    return a - a.mean(0)[None, :] - a.mean(1)[:, None] + a.mean()


def _ucenter(x):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    n = len(x)
    a = np.sqrt(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
    A = a - a.sum(0)[None, :] / (n - 2) - a.sum(1)[:, None] / (n - 2) + a.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(A, 0.0)
    return A


def dcor_value(x, y):
    A, B = _dcenter(x), _dcenter(y)
    n2 = A.size
    vxy, vx, vy = (A * B).sum() / n2, (A * A).sum() / n2, (B * B).sum() / n2
    if vx <= 0 or vy <= 0:
        return 0.0, vxy
    return float(min(1.0, max(0.0, math.sqrt(max(vxy, 0) / math.sqrt(vx * vy))))), vxy


def dcor(eng, rest, b):
    """DCOR VARIABLES=x y z [WITH a b] /TEST=PERMUTATION(499) | NONE /BIASCORRECTED"""
    ds = eng.ds
    d = sub_dict(rest)
    tk = tokens(_body(d, "VARIABLES") or _body(d, ""))
    ups = [t.upper() for t in tk]
    if "WITH" in ups:
        i = ups.index("WITH")
        left, right = eng.varlist(tk[:i], numeric=True), eng.varlist(tk[i + 1:], numeric=True)
    else:
        left = right = eng.varlist(tk, numeric=True)
    if len(set(left) | set(right)) < 2:
        raise SyntaxError_("DCOR needs at least two variables")
    test = _body(d, "TEST").upper()
    nperm = 0 if "NONE" in test else int(_opt(test, "PERMUTATION", 499))
    biasc = "BIASCORRECTED" in d
    rng = np.random.default_rng(2000000)
    for desc, g in ds.groups():
        rows = []
        for v1 in left:
            r1, r2, r3, r4 = [ds.var_label(v1), "Distance correlation"], ["", "Sig. (permutation)"], ["", "Bias-corrected"], ["", "N"]
            for v2 in right:
                dd = pd.concat([ds.numeric(v1, g), ds.numeric(v2, g)], axis=1).dropna()
                if v1 == v2:
                    r1.append("1.000")
                    r2.append("")
                    r3.append("1.000")
                    r4.append(fi(len(dd)))
                    continue
                if len(dd) > 3000:
                    raise SyntaxError_("DCOR: more than 3000 cases (the n x n distance matrices would be too large)")
                x, y = dd.iloc[:, 0].to_numpy(float), dd.iloc[:, 1].to_numpy(float)
                R, vxy = dcor_value(x, y)
                r1.append(f(R, 3))
                r4.append(fi(len(dd)))
                if nperm:
                    A, B = _dcenter(x), _dcenter(y)
                    stat = (A * B).sum()
                    cnt = 0
                    for _ in range(nperm):
                        pi = rng.permutation(len(y))
                        if (A * B[np.ix_(pi, pi)]).sum() >= stat - 1e-12:
                            cnt += 1
                    r2.append(fp((cnt + 1) / (nperm + 1)))
                else:
                    r2.append("")
                if biasc and len(dd) > 3:
                    A, B = _ucenter(x), _ucenter(y)
                    nn = len(dd)
                    u = lambda P, Q: (P * Q).sum() / (nn * (nn - 3))  # noqa: E731
                    den = math.sqrt(u(A, A) * u(B, B))
                    r3.append(f(u(A, B) / den, 3) if den > 0 else "")
                else:
                    r3.append("")
            rows += [r1, r2] + ([r3] if biasc else []) + [r4]
        foot = ["Distance correlation (Székely, Rizzo and Bakirov) is 0 only under independence; it detects nonlinear association."]
        if nperm:
            foot.append(f"Significance from {nperm} random permutations (seed 2000000).")
        if biasc:
            foot.append("Bias-corrected: U-centered distance correlation (Székely and Rizzo, 2013); can be negative.")
        b.table(T("Distance Correlations", desc), ["", ""] + [ds.var_label(v) for v in right], rows, footnotes=foot, stub=2)


# ================================================================ POWER (extra designs)
def _param(text, key):
    m = re.search(rf"\b{key}\s*=\s*([-\d.\s]+?)(?=\s+[A-Z_]+\s*=|$)", text, re.I)
    return [float(x) for x in m.group(1).split()] if m else None


def _solve_n(fn, target, lo, hi=10 ** 6):
    if fn(hi) < target:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if fn(mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _r2_cdf(x, rho2, u, v):
    """P(R^2 <= x) for the squared sample multiple (partial) correlation with random predictors (Lee, 1972)."""
    if rho2 <= 0:
        return st.beta.cdf(x, u / 2, v / 2)
    w = u + v
    tot, k = 0.0, 0
    logw = (w / 2) * math.log(1 - rho2)
    while True:
        lc = special.gammaln(w / 2 + k) - special.gammaln(w / 2) - special.gammaln(k + 1) + k * math.log(rho2) + logw
        term = safe_exp(lc) * special.betainc(u / 2 + k, v / 2, x)
        tot += term
        k += 1
        if (k > 20 and term < 1e-14) or k > 20000:
            break
    return min(1.0, tot)


def power_linear(n, rho2, p, p1, alpha, intercept=True, random=False):
    u = p1
    v = n - p - (1 if intercept else 0)
    if v < 1:
        return float("nan")
    Fc = st.f.ppf(1 - alpha, u, v)
    if not random:
        lam = n * rho2 / (1 - rho2)
        return float(st.ncf.sf(Fc, u, v, lam))
    R0 = u * Fc / (u * Fc + v)
    return 1 - _r2_cdf(R0, rho2, u, v)


def power_binom_exact(n, p0, p1, alpha, two, upper=True):
    cdf0 = lambda b_: st.binom.cdf(b_, n, p0)  # noqa: E731
    if two:
        bl = -1
        while cdf0(bl + 1) <= alpha / 2:
            bl += 1
        br = n + 1
        while cdf0(br - 1) >= 1 - alpha / 2:
            br -= 1
        return float(st.binom.cdf(bl, n, p1) + 1 - st.binom.cdf(br, n, p1))
    if upper:
        bs = n + 1
        while cdf0(bs - 1) >= 1 - alpha:
            bs -= 1
        return float(1 - st.binom.cdf(bs, n, p1))
    bs = -1
    while cdf0(bs + 1) <= alpha:
        bs += 1
    return float(st.binom.cdf(bs, n, p1))


def power_binom_normal(n, p0, p1, alpha, two, cc=False):
    c = 1 / (2 * n) if cc else 0.0
    s0, s1 = math.sqrt(p0 * (1 - p0)), math.sqrt(p1 * (1 - p1))
    rn = math.sqrt(n)
    if two:
        z = st.norm.ppf(1 - alpha / 2)
        return float(st.norm.cdf((rn * (p0 - p1) - z * s0 - rn * c) / s1) + 1 - st.norm.cdf((rn * (p0 - p1) + z * s0 + rn * c) / s1))
    z = st.norm.ppf(1 - alpha)
    if p1 >= p0:
        return float(1 - st.norm.cdf((rn * (p0 - p1) + z * s0 + rn * c) / s1))
    return float(st.norm.cdf((rn * (p0 - p1) - z * s0 - rn * c) / s1))


def power_mcnemar(n, p10, p01, alpha, two):
    psi, dl = p10 + p01, p10 - p01
    z = st.norm.ppf(1 - alpha / 2) if two else st.norm.ppf(1 - alpha)
    den = math.sqrt(max(psi - dl ** 2, 1e-15))
    return float(st.norm.cdf((abs(dl) * math.sqrt(n) - z * math.sqrt(psi)) / den))


def power(eng, rest, b):
    from . import stats2
    d = sub_dict(rest)
    head = " ".join(str(d.get("", [""])[0]).upper().split())
    par = " ".join(d.get("PARAMETERS", []))
    ups = par.upper()
    is_new = head.startswith("UNIVARIATE") or head.startswith("PROPORTIONS RELATED") or (
        head.startswith("PROPORTIONS ONESAMPLE") and re.search(r"METHOD\s*=\s*BINOMIAL|CORRECTION|CONTINUITY", ups))
    if not is_new:
        return stats2.power(eng, rest, b)
    two = "DIRECTIONAL" not in ups or "NONDIRECTIONAL" in ups
    alpha = (_param(par, "SIGNIFICANCE") or [0.05])[0]
    pw = _param(par, "POWER") or []
    nn = _param(par, "N") or _param(par, "TOTAL_N") or []
    side = "2-sided" if two else "1-sided"
    rows = []
    if head.startswith("UNIVARIATE"):
        rho = _param(par, "MULTIPLE_PARTIAL_CORR") or _param(par, "PARTIAL_CORR") or _param(par, "CORR")
        r2 = _param(par, "R2") or _param(par, "RSQUARE")
        if rho:
            rho2 = rho[0] ** 2
        elif r2:
            rho2 = r2[0]
        else:
            raise SyntaxError_("POWER UNIVARIATE LINEAR needs MULTIPLE_PARTIAL_CORR=ρ (or R2=ρ²)")
        p = int((_param(par, "TOTAL_NUM_PREDICTORS") or [1])[0])
        p1 = int((_param(par, "TEST_NUM_PREDICTORS") or [p])[0])
        intercept = "INTERCEPT=EXCLUDE" not in ups.replace(" ", "")
        random = "MODEL=RANDOM" in ups.replace(" ", "")
        if not 1 <= p1 <= p:
            raise SyntaxError_("TEST_NUM_PREDICTORS must be between 1 and TOTAL_NUM_PREDICTORS")
        fn = lambda n: power_linear(n, rho2, p, p1, alpha, intercept, random)  # noqa: E731
        lo = p + 2
        for target in pw:
            n = _solve_n(fn, target, lo)
            rows.append(["Type III F test", fi(n) if n else "> 1000000", f(fn(n), 3) if n else "", f(target, 3), f(alpha, 3)])
        for n in nn:
            rows.append(["Type III F test", fi(int(n)), f(fn(int(n)), 3), "", f(alpha, 3)])
        foot = [f"Predictors: {p} in total, {p1} tested; {'random' if random else 'fixed'} predictors; intercept "
                f"{'included' if intercept else 'excluded'}.", f"Population (partial) R² = {rho2:.4g}" +
                ("; exact power from the distribution of the sample R² (Gatsonis and Sampson)." if random else
                 "; noncentrality λ = N·ρ²/(1-ρ²).")]
        title, hdr = "Power Analysis Table — Univariate Linear Regression", ["Test", "N", "Actual Power", "Test Assumptions: Power", "Sig."]
    elif head.startswith("PROPORTIONS RELATED"):
        disc = _param(par, "DISCORDANT")
        props = _param(par, "PROP") or _param(par, "PROPORTIONS")
        if disc:
            p10, p01 = disc[0], disc[1]
        elif props:
            corr = (_param(par, "CORR") or [0.0])[0]
            p1, p2 = props[0], props[1]
            p11 = p1 * p2 + corr * math.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
            p10, p01 = p1 - p11, p2 - p11
        else:
            raise SyntaxError_("POWER PROPORTIONS RELATED needs DISCORDANT=p10 p01 (or PROP=p1 p2 CORR=r)")
        fn = lambda n: power_mcnemar(n, p10, p01, alpha, two)  # noqa: E731
        for target in pw:
            n = _solve_n(fn, target, 2)
            rows.append([f"McNemar test ({side})", fi(n) if n else "", f(fn(n), 3) if n else "", f(target, 3), f(alpha, 3)])
        for n in nn:
            rows.append([f"McNemar test ({side})", fi(int(n)), f(fn(int(n)), 3), "", f(alpha, 3)])
        foot = [f"Discordant proportions p10 = {p10:.4g}, p01 = {p01:.4g}; normal approximation (Connor, 1987)."]
        title, hdr = "Power Analysis Table — Related Proportions", ["Test", "N (pairs)", "Actual Power", "Test Assumptions: Power", "Sig."]
    else:
        p0 = (_param(par, "NULL") or [0.5])[0]
        p1 = (_param(par, "PROP") or [None])[0]
        if p1 is None or p1 == p0:
            raise SyntaxError_("POWER PROPORTIONS ONESAMPLE needs PROP=p1 different from NULL=p0")
        exact = bool(re.search(r"METHOD\s*=\s*BINOMIAL", ups))
        cc = bool(re.search(r"CORRECTION|CONTINUITY", ups)) and not exact

        def fn(n):
            if exact and n <= 500:
                return power_binom_exact(n, p0, p1, alpha, two, p1 >= p0)
            return power_binom_normal(n, p0, p1, alpha, two, cc)
        for target in pw:
            n = None
            for nn_ in range(2, 100001):  # exact power is not monotone in n: first n reaching the target
                if fn(nn_) >= target:
                    n = nn_
                    break
            rows.append([f"Binomial test ({side})", fi(n) if n else "", f(fn(n), 3) if n else "", f(target, 3), f(alpha, 3)])
        for n in nn:
            rows.append([f"Binomial test ({side})", fi(int(n)), f(fn(int(n)), 3), "", f(alpha, 3)])
        foot = [f"Proportion = {p1:g} vs null {p0:g}; " + ("binomial enumeration (normal approximation above N = 500)." if exact else
                                                          "normal approximation" + (" with continuity correction." if cc else "."))]
        title, hdr = "Power Analysis Table — One-Sample Binomial", ["Test", "N", "Actual Power", "Test Assumptions: Power", "Sig."]
    if not rows:
        raise SyntaxError_("Give POWER=… (to solve for N) or N=… (to compute power) in /PARAMETERS")
    b.table(title, hdr, rows, footnotes=foot)
