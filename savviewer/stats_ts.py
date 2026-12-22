"""Time series procedures:
ACF, PACF, CCF, SEASON, EXSMOOTH and ARIMA. Series are taken in file order
(after filter / split file); the first case is season 1 of the first cycle."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import linalg as sla, optimize, signal, stats as st

from .stats import T, f, fi, first, fp
from .stats2 import _save_var, _store
from .syntax import SyntaxError_, sub_dict, tokens


def _opt(d, key, default):
    v = first(d, key, default="")
    m = re.search(r"-?[\d.]+", v)
    return float(m.group()) if m else default


def _series_vars(eng, d):
    main = re.sub(r"(?i)^\s*VARIABLES\s*=?\s*", "", first(d, "", "VARIABLES"))
    vs = eng.varlist(main, numeric=True)
    if not vs:
        raise SyntaxError_("No series variables given")
    return vs


def _prep(x, d, period):
    """Apply /LN, /DIFF, /SDIFF transforms as ACF/CCF/ARIMA do."""
    note = []
    if "LN" in d:
        if (x <= 0).any():
            raise SyntaxError_("Log transform needs positive values")
        x = np.log(x)
        note.append("natural log")
    k = int(_opt(d, "DIFF", 0)) if "DIFF" in d else 0
    for _ in range(k):
        x = np.diff(x)
    if k:
        note.append(f"difference ({k})")
    sk = int(_opt(d, "SDIFF", 0)) if "SDIFF" in d else 0
    for _ in range(sk):
        if not period:
            raise SyntaxError_("SDIFF needs /PERIOD")
        x = x[period:] - x[:-period]
    if sk:
        note.append(f"seasonal difference ({sk}, period {period})")
    return x, note


def _clean_series(ds, v, g):
    s = ds.numeric(v, g)
    x = s.to_numpy(float)
    # leading/trailing missing values are dropped; embedded ones are skipped with a note
    ok = ~np.isnan(x)
    if not ok.any():
        return np.array([]), False
    i0, i1 = np.argmax(ok), len(ok) - np.argmax(ok[::-1])
    x = x[i0:i1]
    emb = np.isnan(x).any()
    return x[~np.isnan(x)], emb


def acf_values(x, nlag):
    x = np.asarray(x, float)
    n = len(x)
    xc = x - x.mean()
    c0 = xc @ xc
    return np.array([(xc[:n - k] @ xc[k:]) / c0 for k in range(1, nlag + 1)])


def pacf_values(r):
    """Durbin-Levinson recursion on autocorrelations r_1..r_K."""
    K = len(r)
    out = np.zeros(K)
    phi = np.zeros((K + 1, K + 1))
    for k in range(1, K + 1):
        if k == 1:
            phi[1, 1] = r[0]
        else:
            num = r[k - 1] - sum(phi[k - 1, j] * r[k - 1 - j] for j in range(1, k))
            den = 1 - sum(phi[k - 1, j] * r[j - 1] for j in range(1, k))
            phi[k, k] = num / den
            for j in range(1, k):
                phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out[k - 1] = phi[k, k]
    return out


# ================================================================ ACF / PACF
def acf(eng, rest, b, partial_only=False):
    ds = eng.ds
    d = sub_dict(rest)
    vs = _series_vars(eng, d)
    nlag = int(_opt(d, "MXAUTO", 16))
    period = int(_opt(d, "PERIOD", 0)) or None
    serr = (first(d, "SERROR", default="IND").split() or ["IND"])[0].upper()
    want_acf = not partial_only
    want_pacf = partial_only or "PACF" in d
    for desc, g in ds.groups():
        for v in vs:
            x, emb = _clean_series(ds, v, g)
            x, note = _prep(x, d, period)
            n = len(x)
            if n < 3:
                continue
            K = min(nlag, n - 1)
            r = acf_values(x, K)
            notes = [f"Series: {ds.var_label(v)}" + (f" — transformed: {', '.join(note)}" if note else "")]
            if emb:
                notes.append("Embedded missing values were skipped. To fill them in instead, use Transform > Replace missing values first.")
            if want_acf:
                if serr == "MA":
                    se = np.sqrt((1 + 2 * np.concatenate([[0], np.cumsum(r[:-1] ** 2)])) / n)
                    notes.append("a. The underlying process assumed is MA with the order equal to the lag number minus one. "
                                 "The Bartlett approximation is used.")
                else:
                    se = np.sqrt((n - np.arange(1, K + 1)) / (n * (n + 2)))
                    notes.append("a. The underlying process assumed is independence (white noise).")
                Q = n * (n + 2) * np.cumsum(r ** 2 / (n - np.arange(1, K + 1)))
                notes.append("b. Based on the asymptotic chi-square approximation.")
                b.table(T(f"Autocorrelations — {ds.var_label(v)}", desc),
                        ["Lag", "Autocorrelation", "Std. Error(a)", "Box-Ljung Statistic Value", "df", "Sig.(b)"],
                        [[fi(k + 1), f(r[k], 3), f(se[k], 3), f(Q[k], 3), fi(k + 1), fp(st.chi2.sf(Q[k], k + 1))]
                         for k in range(K)], notes)
                b.chart({"type": "acf", "lags": list(range(1, K + 1)), "values": r.tolist(),
                         "upper": (1.96 * se).tolist(), "lower": (-1.96 * se).tolist(),
                         "title": T(ds.var_label(v), desc), "xlabel": "Lag Number", "ylabel": "ACF"})
            if want_pacf:
                pr = pacf_values(r)
                se = 1 / math.sqrt(n)
                b.table(T(f"Partial Autocorrelations — {ds.var_label(v)}", desc), ["Lag", "Partial Autocorrelation", "Std. Error"],
                        [[fi(k + 1), f(pr[k], 3), f(se, 3)] for k in range(K)], notes[:1])
                b.chart({"type": "acf", "lags": list(range(1, K + 1)), "values": pr.tolist(),
                         "upper": [1.96 * se] * K, "lower": [-1.96 * se] * K,
                         "title": T(ds.var_label(v), desc), "xlabel": "Lag Number", "ylabel": "Partial ACF"})


def pacf(eng, rest, b):
    return acf(eng, rest, b, partial_only=True)


# ================================================================ CCF
def ccf(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    vs = _series_vars(eng, d)
    if len(vs) < 2:
        raise SyntaxError_("CCF needs two series")
    nlag = int(_opt(d, "MXCROSS", 7))
    period = int(_opt(d, "PERIOD", 0)) or None
    for desc, g in ds.groups():
        for a, c in itertools.combinations(vs, 2):
            xa, xc = ds.numeric(a, g).to_numpy(float), ds.numeric(c, g).to_numpy(float)
            ok = ~np.isnan(xa) & ~np.isnan(xc)
            x, _ = _prep(xa[ok], d, period)
            y, note = _prep(xc[ok], d, period)
            n = len(x)
            if n < 3:
                continue
            K = min(nlag, n - 1)
            xm, ym = x - x.mean(), y - y.mean()
            sx, sy = math.sqrt(xm @ xm / n), math.sqrt(ym @ ym / n)
            rows, lags, vals, se = [], [], [], []
            for k in range(-K, K + 1):
                c_ = (xm[:n - k] @ ym[k:]) / n if k >= 0 else (xm[-k:] @ ym[:n + k]) / n
                r = c_ / (sx * sy)
                s_ = 1 / math.sqrt(n - abs(k))
                rows.append([fi(k), f(r, 3), f(s_, 3)])
                lags.append(k)
                vals.append(r)
                se.append(1.96 * s_)
            b.table(T(f"Cross Correlations — {ds.var_label(a)} with {ds.var_label(c)}", desc),
                    ["Lag", "Cross Correlation", "Std. Error(a)"], rows,
                    ["a. Assumes no cross-correlation and that one series is white noise."]
                    + ([f"Transformed: {', '.join(note)}"] if note else []))
            b.chart({"type": "acf", "lags": lags, "values": vals, "upper": se, "lower": [-s for s in se],
                     "title": T(f"{ds.var_label(a)} with {ds.var_label(c)}", desc), "xlabel": "Lag Number", "ylabel": "CCF"})


# ================================================================ SEASON
def season_factors(x, p, model="MULTIPLICATIVE", ma=None):
    """SEASON: returns (SAF per season [1..p], SAS, STC, ERR). SAF is a ratio (not %) for
    the multiplicative model."""
    x = np.asarray(x, float)
    n = len(x)
    mult = model.startswith("MULT")
    ma = ma or ("CENTERED" if p % 2 == 0 else "EQUAL")
    Z = np.full(n, np.nan)
    h = p // 2
    if p % 2:
        for t in range(h, n - h):
            Z[t] = x[t - h:t + h + 1].mean()
    elif ma == "EQUAL":
        for t in range(h, n - h + 1):
            Z[t] = x[t - h:t + h].mean()
    else:
        w = np.r_[0.5, np.ones(p - 1), 0.5] / p
        for t in range(h, n - h):
            Z[t] = w @ x[t - h:t + h + 1]
    SI = x / Z * 100 if mult else x - Z
    F = np.zeros(p)
    for s in range(p):
        vals = SI[s::p]
        vals = vals[~np.isnan(vals)]
        if mult:
            vals = np.sort(vals)
            F[s] = vals[1:-1].mean() if len(vals) > 2 else vals.mean()
        else:
            F[s] = vals.mean()
    SAF = F * 100 / F.sum() * p / 100 if mult else F - F.mean()
    Sm = np.tile(SAF, n // p + 1)[:n]
    SAS = x / Sm if mult else x - Sm
    STC = np.full(n, np.nan)
    for t in range(2, n - 2):
        STC[t] = (SAS[t - 2] + 2 * SAS[t - 1] + 3 * SAS[t] + 2 * SAS[t + 1] + SAS[t + 2]) / 9
    if n >= 5:
        STC[1] = SAS[:3].mean()
        STC[n - 2] = SAS[n - 3:].mean()
        STC[0] = STC[1] + (STC[1] - STC[2]) / 2
        STC[n - 1] = STC[n - 2] + (STC[n - 2] - STC[n - 3]) / 2
    ERR = SAS / STC if mult else SAS - STC
    return SAF, SAS, STC, ERR


def season(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    vs = _series_vars(eng, d)
    p = int(_opt(d, "PERIOD", 0))
    if p < 2:
        raise SyntaxError_("SEASON needs /PERIOD=p (2 or more)")
    model = (first(d, "MODEL", default="MULTIPLICATIVE").split() or ["MULTIPLICATIVE"])[0].upper()
    model = "MULTIPLICATIVE" if model.startswith("MULT") else "ADDITIVE"
    ma = (first(d, "MA", default="").split() or [None])[0]
    ma = ma.upper() if ma else None
    for desc, g in ds.groups():
        for v in vs:
            s = ds.numeric(v, g)
            if s.isna().any():
                b.text("Error", f"{ds.var_label(v)} has missing values; SEASON needs a complete series (use Replace missing values).")
                continue
            x = s.to_numpy(float)
            if len(x) < 2 * p:
                b.text("Error", f"{ds.var_label(v)}: the series needs at least two full cycles ({2 * p} cases).")
                continue
            if model == "MULTIPLICATIVE" and (x <= 0).any():
                b.text("Error", "The multiplicative model needs positive values.")
                continue
            SAF, SAS, STC, ERR = season_factors(x, p, model, ma)
            b.table(T(f"Seasonal Factors — {ds.var_label(v)}", desc),
                    ["Period", "Seasonal Factor" + (" (%)" if model == "MULTIPLICATIVE" else "")],
                    [[fi(i + 1), f(SAF[i] * 100 if model == "MULTIPLICATIVE" else SAF[i], 3)] for i in range(p)],
                    [f"Model: {model.title()}. Period: {p}. Moving average: "
                     f"{(ma or ('CENTERED' if p % 2 == 0 else 'EQUAL')).title()}."])
            Sm = np.tile(SAF, len(x) // p + 1)[:len(x)]
            for nm, vals, lab in (("ERR", ERR, "Error"), ("SAS", SAS, "Seas adj ser"), ("SAF", Sm, "Seas factors"),
                                  ("STC", STC, "Trend-cycle")):
                full = pd.Series(np.nan, index=ds.df.index)
                _store(full, g, s.index, vals)
                _save_var(ds, f"{nm}_{v}"[:64], full, f"{lab} for {v} from SEASON, MOD_{model[:4]}")
            eng.changed()
            b.text("Log", f"Saved ERR_{v}, SAS_{v}, SAF_{v} and STC_{v}.")
            xs = list(range(1, len(x) + 1))
            b.chart({"type": "lines", "series": [{"name": ds.var_label(v), "x": xs, "y": x.tolist()},
                                                 {"name": "Seasonally adjusted", "x": xs, "y": SAS.tolist()},
                                                 {"name": "Trend-cycle", "x": xs, "y": STC.tolist()}],
                     "title": T(f"Seasonal decomposition — {ds.var_label(v)}", desc), "xlabel": "Case", "ylabel": ds.var_label(v)})


# ================================================================ EXSMOOTH
def _exs_run(x, model, p, a, gm, dl, ph, I0):
    """Return (SSE, one-step fits Xhat_{t-1} for t=1..n) for an EXSMOOTH model."""
    n = len(x)
    tr, se = model[0], model[1]
    seasonal = se in "AM"
    if seasonal:
        k = n // p
        m = np.array([x[(l) * p:(l + 1) * p].mean() for l in range(k)])
    if tr == "N":
        S = m.mean() if seasonal else x.mean()
        Tt = 0.0
    elif tr in "LD":
        phi = ph if tr == "D" else 1.0
        if seasonal:
            Tt = (m[-1] - m[0]) / ((k - 1) * p * phi)
            S = m[0] - p / 2 * Tt
        else:
            Tt = (x[-1] - x[0]) / ((n - 1) * phi)
            S = x[0] - Tt / 2
    else:  # exponential
        if seasonal:
            Tt = (m[-1] / m[0]) ** (1 / ((k - 1) * p))
            S = m[0] / Tt ** (p / 2)
        else:
            Tt = x[1] / x[0]
            S = x[0] / math.sqrt(Tt)
    I = list(I0) if seasonal else []
    phi = ph if tr == "D" else 1.0

    def level_fc(S, Tt):
        return S if tr == "N" else (S + phi * Tt if tr in "LD" else S * Tt)

    fits = np.zeros(n)
    sse = 0.0
    for t in range(n):
        base = level_fc(S, Tt)
        Is = I[t] if seasonal else None
        fc = base + Is if se == "A" else base * Is if se == "M" else base
        fits[t] = fc
        e = x[t] - fc
        sse += e * e
        en = e / Is if se == "M" else e
        if tr == "N":
            S_new, T_new = S + a * en, 0.0
        elif tr in "LD":
            S_new = S + phi * Tt + a * en
            T_new = phi * Tt + a * gm * en
        else:
            S_new = S * Tt + a * en
            T_new = Tt + a * gm * en / S
        if seasonal:
            I.append(I[t] + dl * (1 - a) * (e / S_new if se == "M" else e))
        S, Tt = S_new, T_new
    return sse, fits


def _grid(d, key, default):
    v = first(d, key, default="")
    m = re.search(r"GRID\s*\(\s*([\d.]+)\s*,?\s*([\d.]+)\s*,?\s*([\d.]+)\s*\)", v, re.I)
    if m:
        lo, hi, step = map(float, m.groups())
        return list(np.round(np.arange(lo, hi + step / 2, step), 10))
    m = re.search(r"[\d.]+", v)
    return [float(m.group())] if m else [default]


def exsmooth(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    vs = _series_vars(eng, d)
    model = (first(d, "MODEL", default="NN").split() or ["NN"])[0].upper()
    alias = {"SIMPLE": "NN", "HOLT": "LN", "WINTERS": "LA", "CUSTOM": "NN"}
    model = alias.get(model, model)
    if len(model) != 2 or model[0] not in "NLED" or model[1] not in "NAM":
        raise SyntaxError_("MODEL must be NN, NA, NM, LN, LA, LM, EN, EA, EM, DN, DA or DM")
    p = int(_opt(d, "PERIOD", 0))
    seasonal = model[1] != "N"
    if seasonal and p < 2:
        raise SyntaxError_("Seasonal models need /PERIOD")
    al = _grid(d, "ALPHA", 0.1)
    gm = _grid(d, "GAMMA", 0.1) if model[0] != "N" else [0.0]
    dl = _grid(d, "DELTA", 0.1) if seasonal else [0.0]
    ph = _grid(d, "PHI", 0.1) if model[0] == "D" else [1.0]
    for desc, g in ds.groups():
        for v in vs:
            s = ds.numeric(v, g)
            if s.isna().any():
                b.text("Error", f"{ds.var_label(v)} has missing values; EXSMOOTH needs a complete series.")
                continue
            x = s.to_numpy(float)
            I0 = []
            if seasonal:
                if len(x) < 2 * p:
                    b.text("Error", "Seasonal models need at least two full cycles.")
                    continue
                if model[1] == "M" and (x <= 0).any():
                    b.text("Error", "Multiplicative seasonality needs positive values.")
                    continue
                SAF, *_ = season_factors(x, p, "MULTIPLICATIVE" if model[1] == "M" else "ADDITIVE",
                                         "EQUAL" if p % 2 == 0 else "CENTERED")
                I0 = list(SAF)
            if model[0] == "E" and (x <= 0).any():
                b.text("Error", "Exponential-trend models need positive values.")
                continue
            results = []
            for combo in itertools.product(al, gm, dl, ph):
                sse, fits = _exs_run(x, model, p, *combo, I0)
                results.append((sse, combo, fits))
            results.sort(key=lambda r: r[0])
            sse, (a_, g_, d_, p_), fits = results[0]
            names = ["Alpha (Level)"] + (["Gamma (Trend)"] if model[0] != "N" else []) + \
                (["Delta (Season)"] if seasonal else []) + (["Phi (Trend modification)"] if model[0] == "D" else [])
            vals = [a_] + ([g_] if model[0] != "N" else []) + ([d_] if seasonal else []) + ([p_] if model[0] == "D" else [])
            full_name = {"N": "No trend", "L": "Linear trend", "E": "Exponential trend", "D": "Damped trend"}[model[0]] + ", " + \
                {"N": "no seasonality", "A": "additive seasonality", "M": "multiplicative seasonality"}[model[1]]
            rows = [[nm, f(vv, 4)] for nm, vv in zip(names, vals)]
            rows += [["Sum of Squared Errors", f(sse, 4)], ["Root mean squared error", f(math.sqrt(sse / len(x)), 4)]]
            b.table(T(f"Exponential Smoothing — {ds.var_label(v)}", desc), ["Parameter", "Value"], rows,
                    [f"Model {model}: {full_name}." + (f" Period {p}." if seasonal else ""),
                     "Initial values follow the standard EXSMOOTH initialisation (seasonal factors from SEASON)."])
            if len(results) > 1:
                b.table(T("Smallest Sums of Squared Errors", desc), names + ["SSE"],
                        [[f(vv, 3) for vv in [c[0]] + ([c[1]] if model[0] != "N" else []) + ([c[2]] if seasonal else []) +
                          ([c[3]] if model[0] == "D" else [])] + [f(r[0], 4)] for r in results[:10] for c in [r[1]]])
            for nm, vals_, lab in (("FIT", fits, "Fit for"), ("ERR", x - fits, "Error for")):
                full = pd.Series(np.nan, index=ds.df.index)
                _store(full, g, s.index, vals_)
                _save_var(ds, f"{nm}_{v}"[:64], full, f"{lab} {v} from EXSMOOTH, MOD_{model}")
            eng.changed()
            xs = list(range(1, len(x) + 1))
            b.chart({"type": "lines", "series": [{"name": "Observed", "x": xs, "y": x.tolist()},
                                                 {"name": "Fit", "x": xs, "y": fits.tolist()}],
                     "title": T(f"Exponential smoothing — {ds.var_label(v)}", desc), "xlabel": "Case", "ylabel": ds.var_label(v)})


# ================================================================ ARIMA
def _polymul(a, b_):
    return np.convolve(a, b_)


def _arma_exact(w, ar, ma):
    """Exact Gaussian likelihood pieces for zero-mean ARMA (Ansley 1979; Brockwell & Davis 1991, 5.3).
    ar, ma: coefficient arrays in the convention w_t = sum ar_i w_{t-i} + a_t + sum ma_j a_{t-j}.
    Returns (sum v^2/F, sum log F, innovations v, F), the same as a Kalman filter would give.
    With the AR part filtered out after the first m values the covariance matrix is banded, so its
    Cholesky factor holds the innovation variances and gives the innovations."""
    p, q, n = len(ar), len(ma), len(w)
    m = max(p, q)
    phi, theta = np.zeros(m + 1), np.zeros(m + 1)
    phi[1:p + 1] = ar
    theta[0], theta[1:q + 1] = 1, ma
    arp = -phi
    arp[0] = 1
    psi = signal.lfilter(theta, arp, np.eye(1, m + 1)[0])
    cross = np.correlate(theta, psi, "full")[m:]        # covariance of the MA part with w, by lag
    macov = np.correlate(theta, theta, "full")[m:]      # and with itself
    k = np.arange(m + 1)
    lhs = np.eye(m + 1)
    np.subtract.at(lhs, (k[:, None], np.abs(k[:, None] - k)), phi)
    try:
        gam = np.linalg.solve(lhs, cross)               # autocovariances of w
        band = np.tile(macov[:, None], (1, n))          # band[h, t] = covariance of elements t + h and t
        for t in range(min(m, n)):
            band[:m - t, t], band[m - t:, t] = gam[:m - t], cross[m - t:]
        low = sla.cholesky_banded(band[:n], lower=True)
    except (np.linalg.LinAlgError, ValueError):
        return None
    z = signal.lfilter(arp, [1.0], w)
    z[:m] = w[:m]
    e = sla.lapack.dtbtrs(low, z, uplo="L")[0].ravel()
    return float(e @ e), float(2 * np.log(low[0]).sum()), e * low[0], low[0] ** 2


def _stationary(c):
    """AR polynomial 1 - c1 z - ... - cp z^p has roots outside the unit circle."""
    if not len(c) or np.all(c == 0):
        return True
    return bool(np.all(np.abs(np.roots(np.r_[-c[::-1], 1])) > 1.0001))


def _from_free(u):
    """Coefficients of a stationary AR (or invertible MA) polynomial from unrestricted numbers,
    through partial autocorrelations (Durbin-Levinson)."""
    c = np.zeros(0)
    for r in 0.9998 * np.asarray(u) / np.sqrt(1 + np.asarray(u) ** 2):
        c = np.r_[c - r * c[::-1], r]
    return c


def arima(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    main = first(d, "")
    dep = eng.var(tokens(main)[0]) if tokens(main) else None
    if not dep:
        raise SyntaxError_("ARIMA needs a series: ARIMA y /MODEL=(1,0,1) CONSTANT")
    mtxt = first(d, "MODEL", default="")
    nums = re.findall(r"\(([^)]*)\)", mtxt)
    pdq = [int(x) for x in re.split(r"[\s,]+", nums[0].strip())] if nums else [0, 0, 0]
    PDQ = [int(x) for x in re.split(r"[\s,]+", nums[1].strip())] if len(nums) > 1 else [0, 0, 0]
    for k, i in (("P", 0), ("D", 1), ("Q", 2)):
        if k in d:
            pdq[i] = int(_opt(d, k, 0))
        if "S" + k in d:
            PDQ[i] = int(_opt(d, "S" + k, 0))
    s = int(_opt(d, "PERIOD", 0) or (re.search(r"\)\s*(\d+)", mtxt.split(")", 1)[1] if ")" in mtxt else "") or [None, 0])[1] or 0)
    if any(PDQ) and s < 2:
        raise SyntaxError_("Seasonal ARIMA terms need /PERIOD")
    const = not re.search(r"NOCONSTANT", mtxt, re.I)
    logt = bool(re.search(r"\bLN\b", mtxt, re.I))
    p_, d_, q_ = pdq
    P_, D_, Q_ = PDQ
    for desc, g in ds.groups():
        sx = ds.numeric(dep, g)
        x0 = sx.to_numpy(float)
        if np.isnan(x0).any():
            b.text("Error", "The series has missing values; replace them first (Transform > Replace missing values).")
            continue
        x = np.log(x0) if logt else x0
        w = x.copy()
        for _ in range(d_):
            w = np.diff(w)
        for _ in range(D_):
            w = w[s:] - w[:-s]
        n = len(w)
        npar = p_ + q_ + P_ + Q_ + const

        def expand(par):
            i = 0
            phi = par[i:i + p_]
            i += p_
            th = par[i:i + q_]
            i += q_
            Phi = par[i:i + P_]
            i += P_
            Th = par[i:i + Q_]
            i += Q_
            mu = par[i] if const else 0.0
            # sign convention: (1 - phi B)(1 - Phi B^s) w = (1 - th B)(1 - Th B^s) a
            arp = np.r_[1, -phi]
            sar = np.zeros(P_ * s + 1)
            sar[0] = 1
            for j in range(P_):
                sar[(j + 1) * s] = -Phi[j]
            map_ = np.r_[1, -th]
            sma = np.zeros(Q_ * s + 1)
            sma[0] = 1
            for j in range(Q_):
                sma[(j + 1) * s] = -Th[j]
            ARfull = _polymul(arp, sar)
            MAfull = _polymul(map_, sma)
            return -ARfull[1:], MAfull[1:], mu, phi, Phi

        def ma_roots(ma):
            return np.abs(np.roots(np.r_[ma[::-1], 1])) if len(ma) and np.any(ma) else np.array([np.inf])

        def nll(par, invert=True):
            eng.tick()
            ar, ma, mu, phi, Phi = expand(par)
            if not _stationary(np.asarray(phi)) or not _stationary(np.asarray(Phi)):
                return 1e12
            if invert and np.any(ma_roots(ma) < 1.0001):
                return 1e12
            out = _arma_exact(w - mu, ar, ma)
            if out is None:
                return 1e12
            ssq, slf, _, _ = out
            s2 = ssq / n
            return 0.5 * (n * math.log(2 * math.pi * s2) + slf + n)

        # search among valid models only, from several starting points; then refine in the parameters themselves
        sizes = [p_, q_, P_, Q_]
        centre, spread = (w.mean(), w.std() or 1.0) if const else (0.0, 1.0)

        def natural(u):
            parts = [_from_free(z) for z in np.split(u[:sum(sizes)], np.cumsum(sizes)[:-1])]
            return np.concatenate(parts + ([centre + spread * u[-1:]] if const else []))
        par = np.zeros(npar)
        if npar:
            scatter = np.random.default_rng(1).standard_t(2, size=(80 * npar, npar))
            if const:
                scatter[:, -1] = np.clip(scatter[:, -1] * 0.1, -1, 1)
            starts = [np.zeros(npar)]
            for u0 in sorted(scatter, key=lambda u: nll(natural(u))):       # the best ones that differ
                if len(starts) < 8 and all(np.abs(u0 / np.sqrt(1 + u0 ** 2) - v0 / np.sqrt(1 + v0 ** 2)).max() > 0.3
                                           for v0 in starts):
                    starts.append(u0)
            tries = [optimize.minimize(lambda u: nll(natural(u)), u0, method="BFGS", options={"gtol": 1e-4, "maxiter": 200})
                     for u0 in starts]
            par = natural(min(tries, key=lambda t: t.fun).x)
        for method, opts in (("Nelder-Mead", {"maxiter": 2000, "xatol": 1e-7, "fatol": 1e-9}), ("BFGS", {"gtol": 1e-9})):
            r1 = optimize.minimize(nll, par, method=method, options=opts) if npar else None
            if npar and r1.fun <= nll(par):
                par = r1.x
        L = -nll(par)
        # observed information (no invertibility penalty: the exact likelihood is defined either side)
        nl = lambda z: nll(z, invert=False)  # noqa: E731
        h = 1e-4 * np.maximum(1, np.abs(par))
        H = np.zeros((npar, npar))
        f0 = nl(par)
        for i in range(npar):
            ei = np.zeros(npar)
            ei[i] = h[i]
            H[i, i] = (nl(par + ei) - 2 * f0 + nl(par - ei)) / h[i] ** 2
            for j in range(i):
                ej = np.zeros(npar)
                ej[j] = h[j]
                H[i, j] = H[j, i] = (nl(par + ei + ej) - nl(par + ei - ej) - nl(par - ei + ej) + nl(par - ei - ej)) / (4 * h[i] * h[j])
        cov = np.linalg.pinv(H)
        dg = np.diag(cov)
        se = np.where((dg > 0) & np.all(np.isfinite(H)) & (np.abs(H).max() < 1e10), np.sqrt(np.abs(dg)), np.nan)
        ar, ma, mu, _, _ = expand(par)
        boundary = bool(np.any(ma_roots(ma) < 1.01))
        ssq, slf, v, F = _arma_exact(w - mu, ar, ma)
        s2 = ssq / n
        names = [f"AR{j + 1}" for j in range(p_)] + [f"MA{j + 1}" for j in range(q_)] + \
            [f"SAR{j + 1}" for j in range(P_)] + [f"SMA{j + 1}" for j in range(Q_)] + (["CONSTANT"] if const else [])
        dfr = n - npar
        okse = lambda i: bool(np.isfinite(se[i]) and se[i] > 1e-8)  # noqa: E731
        rows = [[nm, f(par[i], 5), f(se[i], 5) if okse(i) else "", f(par[i] / se[i], 3) if okse(i) else "",
                 fp(2 * st.t.sf(abs(par[i] / se[i]), dfr)) if okse(i) else ""] for i, nm in enumerate(names)]
        b.table(T(f"Parameter Estimates — ARIMA({p_},{d_},{q_})" + (f"({P_},{D_},{Q_}){s}" if any(PDQ) else ""), desc),
                ["", "Estimates", "Std Error", "T", "Approx Sig"], rows,
                [f"Dependent: {ds.var_label(dep)}" + (" (natural log)" if logt else "") +
                 ". Melard-type exact maximum likelihood. MA terms use the sign convention "
                 "(1 - θB).", "CONSTANT is the mean of the differenced series."] +
                (["Warning: an MA estimate is at the invertibility boundary (a unit root); the series may be "
                  "over-differenced, and standard errors are unreliable."] if boundary else []))
        aic = -2 * L + 2 * (npar + 1)
        sbc = -2 * L + (npar + 1) * math.log(n)
        b.table(T("Model Fit", desc), ["", ""],
                [["Number of residuals", fi(n)], ["Number of parameters", fi(npar)], ["Residual df", fi(dfr)],
                 ["Adjusted residual sum of squares", f(ssq, 4)], ["Residual sum of squares", f(float(v @ v), 4)],
                 ["Residual variance", f(s2, 4)], ["Model std. error", f(math.sqrt(s2), 4)],
                 ["Log-likelihood", f(L, 4)], ["Akaike's information criterion (AIC)", f(aic, 4)],
                 ["Schwarz's Bayesian criterion (SBC)", f(sbc, 4)]])
        if len(v) > 2:
            K = min(16, len(v) - 1)
            r = acf_values(v, K)
            Q = n * (n + 2) * np.cumsum(r ** 2 / (n - np.arange(1, K + 1)))
            rows = [[fi(k + 1), f(r[k], 3), f(Q[k], 3), fi(k + 1 - (p_ + q_ + P_ + Q_)) if k + 1 > p_ + q_ + P_ + Q_ else "",
                     fp(st.chi2.sf(Q[k], k + 1 - (p_ + q_ + P_ + Q_))) if k + 1 > p_ + q_ + P_ + Q_ else ""] for k in range(K)]
            b.table(T("Residual Autocorrelations", desc), ["Lag", "ACF", "Box-Ljung Q", "df", "Sig."], rows,
                    ["df are reduced by the number of ARMA parameters."])
        # fitted values on the original scale: one-step error on w equals error on x
        lost = len(x) - n
        fit_t = x[lost:] - v
        sep = np.sqrt(F * s2)
        z = st.norm.ppf(0.975)
        res = {"FIT": fit_t, "ERR": v, "LCL": fit_t - z * sep, "UCL": fit_t + z * sep, "SEP": sep}
        if logt:
            res = {"FIT": np.exp(fit_t), "ERR": x0[lost:] - np.exp(fit_t), "LCL": np.exp(fit_t - z * sep),
                   "UCL": np.exp(fit_t + z * sep), "SEP": sep}
        idx = sx.index[lost:]
        for nm, vals in res.items():
            full = pd.Series(np.nan, index=ds.df.index)
            _store(full, g, idx, vals)
            _save_var(ds, f"{nm}_{dep}"[:64], full, f"{nm} for {dep} from ARIMA, MOD_ARIMA({p_},{d_},{q_})")
        eng.changed()
        xs = list(range(1, len(x0) + 1))
        b.chart({"type": "lines", "series": [{"name": "Observed", "x": xs, "y": x0.tolist()},
                                             {"name": "Fit", "x": xs[lost:], "y": res["FIT"].tolist()}],
                 "title": T(f"ARIMA fit — {ds.var_label(dep)}", desc), "xlabel": "Case", "ylabel": ds.var_label(dep)})
