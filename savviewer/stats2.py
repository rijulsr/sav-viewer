"""Additional procedures:
ROC, KM, COXREG, PARTIAL CORR, RANK, agreement statistics (kappa, weighted kappa,
Fleiss' kappa, ICC), FACTOR, UNIANOVA, QUICK CLUSTER, CLUSTER, DISCRIMINANT,
CURVEFIT, POWER, extra NPAR TESTS, RMV and CREATE.
Each procedure takes (engine, command-body, output-block), like those in stats.py."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import (T, _scores, conf_level, f, fi, first, fp, group_spec, levels, pct,
                    split_by)
from .syntax import SyntaxError_, keywords, sub_dict, subcommands, tokens
from .data import exp as safe_exp


# ---------------------------------------------------------------- helpers
def _kw(d, *keys):
    return keywords(" ".join(sum((d.get(k, []) for k in keys), [])))


def _new_name(ds, base):
    base = re.sub(r"[^A-Za-z0-9_@#$.]", "_", base)[:60]
    if not base[0].isalpha():
        base = "V" + base
    if not ds.find(base):
        return base
    i = 1
    while ds.find(f"{base}_{i}"):
        i += 1
    return f"{base}_{i}"


def _store(full, g, idx, vals):
    """Write values computed on group frame g (rows idx) into a full-length Series,
    mapping replicated (weighted) rows back to their original case."""
    rows = g.loc[idx, "__row__"].to_numpy() if "__row__" in g else np.asarray(idx)
    _, pos = np.unique(rows, return_index=True)
    full.loc[rows[pos]] = np.asarray(vals)[pos]


def _save_var(ds, name, series, label, fmt="F11.5", measure="scale"):
    from .data import Var
    nm = _new_name(ds, name)
    ds.add_var(nm, series, Var(nm, "numeric", fmt, label, measure=measure))
    return nm


def _status_spec(eng, text):
    """'status(1)' / 'status(1 2)' / 'status(1 THRU 3)' -> (var, predicate)"""
    m = re.match(r"^\s*(\S+?)\s*\((.*)\)\s*$", text or "")
    if not m:
        raise SyntaxError_("STATUS must look like status(1)")
    var = eng.var(m.group(1))
    tk = [t for t in tokens(m.group(2)) if t != ","]
    if len(tk) == 3 and tk[1].upper() == "THRU":
        lo, hi = float(tk[0]), float(tk[2])
        return var, lambda s: pd.to_numeric(s, errors="coerce").between(lo, hi)
    vals = [eng.value(t) for t in tk]
    return var, lambda s: s.isin(vals)


def _design(ds, data, preds, cats):
    """Indicator coding (last category = reference). Returns X, names, codings,
    and term -> column indices."""
    cols, names, codes, terms = [], [], [], {}
    for p in preds:
        start = len(cols)
        if p in cats:
            lv = sorted(data[p].unique(), key=lambda v: (str(type(v)), v))
            for j, l in enumerate(lv[:-1], start=1):
                cols.append((data[p] == l).astype(float).to_numpy())
                names.append(f"{ds.var_label(p)}({j})")
            for j, l in enumerate(lv):
                codes.append([ds.var_label(p) if j == 0 else "", ds.value_label(p, l),
                              fi((data[p] == l).sum())] +
                             ["1" if k == j else "0" for k in range(len(lv) - 1)])
        else:
            cols.append(data[p].astype(float).to_numpy())
            names.append(ds.var_label(p))
        terms[p] = list(range(start, len(cols)))
    X = np.column_stack(cols) if cols else np.empty((len(data), 0))
    return X, names, codes, terms


def _zc(conf):
    return st.norm.ppf(0.5 + conf / 2)


# ================================================================ ROC
def roc(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    left, right = split_by(first(d, ""))
    tests = eng.varlist(left, numeric=True)
    state, vals = group_spec(eng, " ".join(right))
    if not tests or not vals:
        raise SyntaxError_("ROC needs: ROC testvars BY statevar (positive value)")
    posval = vals[0]
    crit = re.sub(r"\s+", "", " ".join(d.get("CRITERIA", [])).upper())
    large = "TESTPOS(SMALL)" not in crit
    include = "CUTOFF(EXCLUDE)" not in crit
    conf = conf_level(d)
    plots = _kw(d, "PLOT") if "PLOT" in d else {"CURVE"}
    prints = _kw(d, "PRINT")
    z = _zc(conf)
    for desc, g in ds.groups():
        sv = ds.clean(state, g)
        data = pd.concat({t: ds.numeric(t, g) for t in tests}, axis=1)
        ok = data.notna().all(axis=1) & sv.notna()
        pos = (sv[ok] == posval).to_numpy()
        npos, nneg = int(pos.sum()), int((~pos).sum())
        b.table(T("Case Processing Summary", desc), [ds.var_label(state), "Valid N (listwise)"],
                [["Positive(a)", fi(npos)], ["Negative", fi(nneg)], ["Missing", fi(len(g) - int(ok.sum()))]],
                [("Larger" if large else "Smaller") + " values of the test result variable(s) indicate "
                 "stronger evidence for a positive actual state.",
                 f"a. The positive actual state is {ds.value_label(state, posval)}."])
        if npos == 0 or nneg == 0:
            b.text("ROC Curve", "Both positive and negative cases are needed.")
            continue
        area_rows, series, best_rows, tied = [], [], [], []
        for t in tests:
            x = data.loc[ok, t].to_numpy(float)
            xs = x if large else -x
            xp, xn = xs[pos], xs[~pos]
            psi = (xp[:, None] > xn[None, :]) + 0.5 * (xp[:, None] == xn[None, :])
            W = psi.mean()
            Q1 = np.mean(psi.mean(axis=0) ** 2)
            Q2 = np.mean(psi.mean(axis=1) ** 2)
            var = (W * (1 - W) + (npos - 1) * (Q1 - W * W) + (nneg - 1) * (Q2 - W * W)) / (npos * nneg)
            se = math.sqrt(max(var, 0))
            se0 = math.sqrt((npos + nneg + 1) / (12 * npos * nneg))
            p = 2 * st.norm.sf(abs(W - 0.5) / se0)
            if np.isin(xp, xn).any():
                tied.append(ds.var_label(t))
            area_rows.append([ds.var_label(t), f(W, 3), f(se, 3), fp(p), f(W - z * se, 3), f(W + z * se, 3)])
            u = np.unique(x)
            cuts = np.concatenate([[u[0] - 1], (u[:-1] + u[1:]) / 2, [u[-1] + 1]])
            if large:
                sel = (lambda c: x >= c) if include else (lambda c: x > c)
            else:
                sel = (lambda c: x <= c) if include else (lambda c: x < c)
            sens = np.array([sel(c)[pos].mean() for c in cuts])
            fpr = np.array([sel(c)[~pos].mean() for c in cuts])
            order = np.lexsort((sens, fpr))
            series.append({"name": ds.var_label(t), "x": fpr[order].tolist(), "y": sens[order].tolist()})
            j = int(np.argmax(sens - fpr))
            best_rows.append([ds.var_label(t), f(cuts[j], 4), f(sens[j], 3), f(1 - fpr[j], 3), f(sens[j] - fpr[j], 3)])
            if "COORDINATES" in prints:
                b.table(T(f"Coordinates of the Curve — {ds.var_label(t)}", desc),
                        ["Positive if " + (">=" if large and include else ">" if large else "<=" if include else "<")
                         + " (a)", "Sensitivity", "1 - Specificity"],
                        [[f(c, 4), f(s_, 3), f(f_, 3)] for c, s_, f_ in zip(cuts, sens, fpr)],
                        ["a. Cut-offs: one below the lowest observed value (minimum − 1), midpoints between neighbouring "
                         "distinct values, and one above the highest (maximum + 1)."], stub=0)
        if "CURVE" in plots or "PLOT" not in d:
            b.chart({"type": "lines", "series": series, "diag": "REFERENCE" in " ".join(d.get("PLOT", [])).upper()
                     or "PLOT" not in d, "title": T("ROC Curve", desc), "xlabel": "1 - Specificity",
                     "ylabel": "Sensitivity", "square": True})
        notes = ["a. Under the nonparametric assumption", "b. Null hypothesis: true area = 0.5"]
        if tied:
            notes.append("Tied values between positive and negative cases in: " + ", ".join(tied) +
                         ". Ties are counted as one half, which can bias the estimates.")
        b.table(T("Area Under the Curve", desc),
                ["Test Result Variable(s)", "Area", "Std. Error(a)", "Asymptotic Sig.(b)",
                 f"Asymptotic {conf * 100:g}% CI Lower Bound", "Upper Bound"], area_rows, notes)
        b.table(T("Optimal Cut-off (Youden Index)", desc),
                ["Test Result Variable(s)", "Cut-off", "Sensitivity", "Specificity", "Youden's J"], best_rows,
                ["Cut-off maximising sensitivity + specificity - 1. Cases at or "
                 + ("above" if large else "below") + " the cut-off are classified positive."])


# ================================================================ Kaplan-Meier
def _km_curve(t, e):
    times = np.unique(t[e])
    n = np.array([(t >= u).sum() for u in times], float)
    dd = np.array([((t == u) & e).sum() for u in times], float)
    S = np.cumprod(1 - dd / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(np.where(n > dd, dd / (n * (n - dd)), np.nan))
    se = S * np.sqrt(gw)
    return times, n, dd, S, se


def _km_mean(t, e, times, n, dd, S):
    tmax = t.max()
    knots = np.concatenate([[0.0], times[times <= tmax], [tmax]])
    surv = np.concatenate([[1.0], S[times <= tmax]])
    widths = np.diff(knots)
    area = surv * widths
    mean = area.sum()
    var = 0.0
    for i, u in enumerate(times):
        A = area[i + 1:].sum()
        if n[i] > dd[i]:
            var += A * A * dd[i] / (n[i] * (n[i] - dd[i]))
    return mean, math.sqrt(var)


def _km_pct(times, S, se, p):
    """Time at which survival first drops to <= 1-p, with SE (Collett)."""
    target = 1 - p
    idx = np.where(S <= target + 1e-12)[0]
    if not len(idx):
        return float("nan"), float("nan")
    tp = times[idx[0]]
    up = np.where(S >= target + 0.05)[0]
    lo = np.where(S <= target - 0.05)[0]
    tu, su = (times[up[-1]], S[up[-1]]) if len(up) else (0.0, 1.0)
    if not len(lo):
        return tp, float("nan")
    tl, sl = times[lo[0]], S[lo[0]]
    if tl == tu:
        return tp, float("nan")
    dens = (su - sl) / (tl - tu)
    return tp, (se[idx[0]] / dens if dens > 0 else float("nan"))


def _surv_tests(t, e, grp, strata, kinds):
    levs = sorted(pd.unique(grp), key=lambda v: (str(type(v)), v))
    gidx = np.array([levs.index(v) for v in grp])
    k = len(levs)
    out = {}
    for kind in kinds:
        U, V = np.zeros(k), np.zeros((k, k))
        for s in pd.unique(strata):
            m = strata == s
            ts, es, gs = t[m], e[m], gidx[m]
            for u in np.unique(ts[es]):
                risk = ts >= u
                nl = np.bincount(gs[risk], minlength=k).astype(float)
                dl = np.bincount(gs[(ts == u) & es], minlength=k).astype(float)
                N, D = nl.sum(), dl.sum()
                w = {"LOGRANK": 1.0, "BRESLOW": N, "TARONE": math.sqrt(N)}[kind]
                U += w * (dl - D * nl / N)
                if N > 1:
                    V += w * w * D * (N - D) / (N - 1) * (np.diag(nl / N) - np.outer(nl, nl) / N ** 2)
        Ur, Vr = U[:-1], V[:-1, :-1]
        chi = float(Ur @ np.linalg.pinv(Vr) @ Ur)
        out[kind] = (chi, k - 1, st.chi2.sf(chi, k - 1))
    return out


TEST_NAMES = {"LOGRANK": "Log Rank (Mantel-Cox)", "BRESLOW": "Breslow (Generalized Wilcoxon)",
              "TARONE": "Tarone-Ware"}


def km(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    left, right = split_by(first(d, ""))
    if not left:
        raise SyntaxError_("KM needs a survival time variable")
    tvar = eng.var(left[0])
    fac = eng.var(right[0]) if right else None
    svar, is_event = _status_spec(eng, first(d, "STATUS"))
    strat = eng.var(first(d, "STRATA").split()[0]) if first(d, "STRATA").strip() else None
    prints = _kw(d, "PRINT") if "PRINT" in d else {"TABLE", "MEAN"}
    plots = _kw(d, "PLOT")
    kinds = [k for k in ("LOGRANK", "BRESLOW", "TARONE") if k in _kw(d, "TEST")]
    comp = _kw(d, "COMPARE") or {"OVERALL", "POOLED"}
    for desc, g in ds.groups():
        tt = ds.numeric(tvar, g)
        sv = ds.clean(svar, g)
        ok = tt.notna() & sv.notna() & (tt >= 0)
        fv = ds.clean(fac, g) if fac else pd.Series("All", index=g.index)
        stv = ds.clean(strat, g) if strat else pd.Series("All", index=g.index)
        ok &= fv.notna() & stv.notna()
        t = tt[ok].to_numpy(float)
        e = is_event(sv[ok]).to_numpy(bool)
        fa, sa = fv[ok].to_numpy(), stv[ok].to_numpy()
        flevs = sorted(pd.unique(fa), key=lambda v: (str(type(v)), v))
        slevs = sorted(pd.unique(sa), key=lambda v: (str(type(v)), v))
        lab = lambda var, v: ds.value_label(var, v) if var else "Overall"  # noqa: E731
        # case processing
        cps = []
        for s in slevs:
            for lv in flevs:
                m = (fa == lv) & (sa == s)
                nn, ne = int(m.sum()), int((m & e).sum())
                cps.append(([lab(strat, s)] if strat else []) + ([lab(fac, lv)] if fac else []) +
                           [fi(nn), fi(ne), fi(nn - ne), pct(100 * (nn - ne) / nn) + "%" if nn else ""])
        cps.append((["Overall"] + ([""] if strat and fac else [])) if (strat or fac) else ["Overall"])
        cps[-1] += [fi(len(t)), fi(e.sum()), fi(len(t) - e.sum()), pct(100 * (len(t) - e.sum()) / len(t)) + "%" if len(t) else ""]
        stubcols = ([ds.var_label(strat)] if strat else []) + ([ds.var_label(fac)] if fac else [])
        b.table(T("Case Processing Summary", desc), (stubcols or [""]) + ["Total N", "N of Events", "Censored N", "Censored Percent"],
                cps, ["Cases with missing or negative times are excluded."] if (~ok).any() else [], stub=max(1, len(stubcols)))
        if not len(t):
            continue
        mm_rows, pc_rows, series = [], [], []
        for s in slevs:
            for lv in flevs:
                m = (fa == lv) & (sa == s)
                ti, ei = t[m], e[m]
                if not len(ti):
                    continue
                name = " / ".join(x for x in [lab(strat, s) if strat else "", lab(fac, lv) if fac else ""] if x) or "Overall"
                times, n, dd, S, se = _km_curve(ti, ei)
                if "TABLE" in prints:
                    order = np.lexsort((~ei, ti))
                    rows, cum = [], 0
                    for r_, i in enumerate(order):
                        cum += int(ei[i])
                        last = ei[i] and (r_ + 1 == len(order) or ti[order[r_ + 1]] != ti[i] or not ei[order[r_ + 1]])
                        k = np.searchsorted(times, ti[i]) if last else None
                        rows.append([fi(r_ + 1), f(ti[i], 3), ds.value_label(svar, sv[ok][m].iloc[i]),
                                     f(S[k], 3) if last else "", f(se[k], 3) if last else "",
                                     fi(cum), fi(len(order) - r_ - 1)])
                    b.table(T(f"Survival Table — {name}", desc),
                            ["", "Time", "Status", "Cumulative Proportion Surviving at the Time Estimate",
                             "Std. Error", "N of Cumulative Events", "N of Remaining Cases"], rows)
                if len(times):
                    mean, mse = _km_mean(ti, ei, times, n, dd, S)
                    med, mdse = _km_pct(times, S, se, 0.5)
                else:
                    mean, mse, med, mdse = ti.max(), float("nan"), float("nan"), float("nan")
                mm_rows.append([name, f(mean, 3), f(mse, 3), f(mean - 1.96 * mse, 3), f(mean + 1.96 * mse, 3),
                                f(med, 3), f(mdse, 3), f(med - 1.96 * mdse, 3), f(med + 1.96 * mdse, 3)])
                pr = [name]
                for p in (0.25, 0.5, 0.75):
                    est, pse = _km_pct(times, S, se, p) if len(times) else (float("nan"),) * 2
                    pr += [f(est, 3), f(pse, 3)]
                pc_rows.append(pr)
                xs = np.concatenate([[0.0], times])
                ys = np.concatenate([[1.0], S])
                cens = sorted(set(ti[~ei]))
                cy = [ys[np.searchsorted(xs, c, side="right") - 1] for c in cens]
                series.append({"name": name, "x": xs.tolist(), "y": ys.tolist(), "step": True,
                               "marks": [cens, cy], "xmax": float(ti.max())})
        if "MEAN" in prints:
            b.table(T("Means and Medians for Survival Time", desc),
                    [stubcols[-1] if stubcols else "", "Mean(a) Estimate", "Std. Error", "95% CI Lower Bound", "Upper Bound",
                     "Median Estimate", "Std. Error", "95% CI Lower Bound", "Upper Bound"], mm_rows,
                    ["a. Estimation is limited to the largest survival time if it is censored."])
            b.table(T("Percentiles", desc), [stubcols[-1] if stubcols else "", "25% Estimate", "Std. Error",
                                             "50% Estimate", "Std. Error", "75% Estimate", "Std. Error"], pc_rows)
        if fac and kinds and len(flevs) > 1:
            if "OVERALL" in comp or "PAIRWISE" not in comp:
                res = _surv_tests(t, e, fa, sa, kinds)
                b.table(T("Overall Comparisons", desc), ["", "Chi-Square", "df", "Sig."],
                        [[TEST_NAMES[k], f(res[k][0], 3), fi(res[k][1]), fp(res[k][2])] for k in kinds],
                        [f"Test of equality of survival distributions for the different levels of {ds.var_label(fac)}."]
                        + ([f"Stratified by {ds.var_label(strat)}."] if strat else []))
            if "PAIRWISE" in comp:
                rows = []
                for k in kinds:
                    for i, a_ in enumerate(flevs):
                        row = [TEST_NAMES[k] if i == 0 else "", ds.value_label(fac, a_)]
                        for b_ in flevs:
                            if a_ == b_:
                                row += ["", ""]
                                continue
                            m = (fa == a_) | (fa == b_)
                            c2 = _surv_tests(t[m], e[m], fa[m], sa[m], [k])[k]
                            row += [f(c2[0], 3), fp(c2[2])]
                        rows.append(row)
                b.table(T("Pairwise Comparisons", desc),
                        ["", ds.var_label(fac)] + sum(([f"{ds.value_label(fac, v)} Chi-Square", "Sig."] for v in flevs), []),
                        rows, stub=2)
        for kind, title, fn in (("SURVIVAL", "Survival Functions", lambda y: y),
                                ("OMS", "One Minus Survival Functions", lambda y: 1 - y),
                                ("HAZARD", "Hazard Function", lambda y: -np.log(np.clip(y, 1e-300, None))),
                                ("LOGSURV", "Log Survival Functions", lambda y: np.log(np.clip(y, 1e-300, None)))):
            if kind in plots:
                sr = [dict(s_, y=fn(np.asarray(s_["y"])).tolist(),
                           marks=[s_["marks"][0], fn(np.asarray(s_["marks"][1], float)).tolist()]) for s_ in series]
                b.chart({"type": "lines", "series": sr, "title": T(title, desc), "xlabel": ds.var_label(tvar),
                         "ylabel": {"SURVIVAL": "Cum Survival", "OMS": "1 - Cum Survival", "HAZARD": "Cum Hazard",
                                    "LOGSURV": "Log Cum Survival"}[kind]})


# ================================================================ COXREG
def _cox_fit(t, e, X, strata, beta=None, maxit=30):
    n, p = X.shape
    beta = np.zeros(p) if beta is None else beta.copy()
    groups = [np.where(strata == s)[0] for s in pd.unique(strata)]

    def evalf(bv):
        ll, grad, H = 0.0, np.zeros(p), np.zeros((p, p))
        for idx in groups:
            ts, es, Xs = t[idx], e[idx], X[idx]
            o = np.argsort(-ts, kind="stable")
            ts, es, Xs = ts[o], es[o], Xs[o]
            eta = Xs @ bv
            w = np.exp(eta - eta.max())
            cw = np.cumsum(w)
            cwx = np.cumsum(w[:, None] * Xs, axis=0)
            cwxx = np.cumsum(w[:, None, None] * Xs[:, :, None] * Xs[:, None, :], axis=0)
            negt = -ts
            for u in np.unique(ts[es]):
                last = np.searchsorted(negt, -u, side="right") - 1
                dmask = (ts == u) & es
                dk = dmask.sum()
                s0, s1, s2 = cw[last], cwx[last], cwxx[last]
                ll += eta[dmask].sum() - dk * (math.log(s0) + eta.max())
                xb = s1 / s0
                grad += Xs[dmask].sum(axis=0) - dk * xb
                H += dk * (s2 / s0 - np.outer(xb, xb))
        return ll, grad, H

    ll, grad, H = evalf(beta)
    ll0 = ll
    it = 0
    for it in range(1, maxit + 1):
        step = np.linalg.solve(H, grad) if p else np.zeros(0)
        half = 1.0
        while True:
            nb = beta + half * step
            nll, ng, nH = evalf(nb)
            if nll >= ll - 1e-10 or half < 1e-4:
                break
            half /= 2
        done = abs(nll - ll) < 1e-9 * max(1, abs(ll)) and np.max(np.abs(nb - beta), initial=0) < 1e-6
        beta, ll, grad, H = nb, nll, ng, nH
        if done:
            break
    return beta, ll, H, it, ll0


def coxreg(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    main = re.sub(r"^\s*VARIABLES\s*=?\s*", "", first(d, ""), flags=re.I)
    tk = tokens(main)
    if not tk:
        raise SyntaxError_("COXREG needs a survival time variable")
    tvar = eng.var(tk[0])
    preds = []
    ups = [x.upper() for x in tk]
    if "WITH" in ups:
        preds = eng.varlist(tk[ups.index("WITH") + 1:])
    mt = tokens(first(d, "METHOD"))
    if mt and mt[0].upper() in ("ENTER", "FSTEP", "BSTEP"):
        mt = mt[1:]
    if mt:
        preds = eng.varlist(mt)
    if not preds:
        raise SyntaxError_("COXREG needs covariates: /METHOD=ENTER x1 x2")
    svar, is_event = _status_spec(eng, first(d, "STATUS"))
    cats = [c for c in (eng.varlist(first(d, "CATEGORICAL")) if "CATEGORICAL" in d else []) if c in preds]
    cats += [p for p in preds if ds.vars[p].type == "string" and p not in cats]
    strat = eng.var(first(d, "STRATA").split()[0]) if first(d, "STRATA").strip() else None
    conf = conf_level(d, 0.95)
    plots = _kw(d, "PLOT")
    z = _zc(conf)
    for desc, g in ds.groups():
        cols = {tvar: ds.numeric(tvar, g), svar: ds.clean(svar, g)}
        for p in preds:
            cols[p] = ds.clean(p, g) if p in cats else ds.numeric(p, g)
        if strat:
            cols["__strata__"] = ds.clean(strat, g)
        data = pd.concat(cols, axis=1)
        N_all = len(data)
        data = data.dropna()
        neg = data[tvar] < 0
        data = data[~neg]
        t = data[tvar].to_numpy(float)
        e = is_event(data[svar]).to_numpy(bool)
        sv = data["__strata__"].to_numpy() if strat else np.zeros(len(data))
        early = np.zeros(len(t), bool)
        for s in pd.unique(sv):
            m = sv == s
            if (e & m).any():
                early |= m & ~e & (t < t[e & m].min())
        n_ev, n_cen = int(e.sum()), int((~e & ~early).sum())
        n_av = n_ev + n_cen
        miss = N_all - len(data) - int(neg.sum())
        P = lambda k: pct(100 * k / N_all) + "%" if N_all else ""  # noqa: E731
        b.table(T("Case Processing Summary", desc), ["", "", "N", "Percent"],
                [["Cases available in analysis", "Event(a)", fi(n_ev), P(n_ev)],
                 ["", "Censored", fi(n_cen), P(n_cen)], ["", "Total", fi(n_av), P(n_av)],
                 ["Cases dropped", "Cases with missing values", fi(miss), P(miss)],
                 ["", "Cases with negative time", fi(neg.sum()), P(int(neg.sum()))],
                 ["", "Censored cases before the earliest event in a stratum", fi(early.sum()), P(int(early.sum()))],
                 ["", "Total", fi(N_all - n_av), P(N_all - n_av)], ["Total", "", fi(N_all), "100.0%"]],
                [f"a. Dependent Variable: {ds.var_label(tvar)}"], stub=2)
        keep = ~early
        data, t, e, sv = data[keep], t[keep], e[keep], sv[keep]
        if n_ev == 0:
            b.text("Error", "There are no events; the model cannot be estimated.")
            continue
        X, names, codes, terms = _design(ds, data, preds, cats)
        if codes:
            k = max(len(r) for r in codes) - 3
            b.table(T("Categorical Variable Codings", desc), ["", "", "Frequency"] + [f"({j})" for j in range(1, k + 1)],
                    [r + [""] * (k + 3 - len(r)) for r in codes], ["Category variable: indicator coding, "
                                                                     "last category is the reference."], stub=2)
        means = X.mean(axis=0)
        Xc = X - means
        beta, ll, H, iters, ll0 = _cox_fit(t, e, Xc, sv)
        # score test at beta = 0
        _, grad0, Hb0 = _cox_eval0(t, e, Xc, sv)
        score = float(grad0 @ np.linalg.pinv(Hb0) @ grad0)
        lr = 2 * (ll - ll0)
        p_ = X.shape[1]
        b.table(T("Block 0: Beginning Block — Omnibus Tests of Model Coefficients", desc), ["-2 Log Likelihood"],
                [[f(-2 * ll0, 3)]], stub=0)
        b.table(T("Block 1: Method = Enter — Omnibus Tests of Model Coefficients(a)", desc),
                ["-2 Log Likelihood", "Overall (score) Chi-square", "df", "Sig.",
                 "Change From Previous Step Chi-square", "df", "Sig.",
                 "Change From Previous Block Chi-square", "df", "Sig."],
                [[f(-2 * ll, 3), f(score, 3), fi(p_), fp(st.chi2.sf(score, p_)), f(lr, 3), fi(p_),
                  fp(st.chi2.sf(lr, p_)), f(lr, 3), fi(p_), fp(st.chi2.sf(lr, p_))]],
                [f"a. Beginning Block Number 1. Method = Enter. Converged after {iters} iterations."], stub=0)
        cov = np.linalg.pinv(H)
        se = np.sqrt(np.diag(cov))
        rows = []
        for p in preds:
            ix = terms[p]
            if p in cats and len(ix) > 1:
                bb = beta[ix]
                wald = float(bb @ np.linalg.pinv(cov[np.ix_(ix, ix)]) @ bb)
                rows.append([ds.var_label(p), "", "", f(wald, 3), fi(len(ix)), fp(st.chi2.sf(wald, len(ix))), "", "", ""])
            for j in ix:
                wald = (beta[j] / se[j]) ** 2
                rows.append([names[j], f(beta[j], 3), f(se[j], 3), f(wald, 3), "1", fp(st.chi2.sf(wald, 1)),
                             f(safe_exp(beta[j]), 3), f(safe_exp(beta[j] - z * se[j]), 3),
                             f(safe_exp(beta[j] + z * se[j]), 3)])
        b.table(T("Variables in the Equation", desc),
                ["", "B", "SE", "Wald", "df", "Sig.", "Exp(B)", f"{conf * 100:g}% CI for Exp(B) Lower", "Upper"], rows)
        b.table(T("Covariate Means", desc), ["", "Mean"], [[nm, f(m, 3)] for nm, m in zip(names, means)])
        if plots & {"SURVIVAL", "HAZARD", "LML", "OMS"}:
            series = []
            for s in pd.unique(sv):
                m = sv == s
                ts, es, eta = t[m], e[m], Xc[m] @ beta
                us = np.unique(ts[es])
                H0c = np.cumsum([((ts == u) & es).sum() / np.exp(eta[ts >= u]).sum() for u in us])
                xs = np.concatenate([[0.0], us])
                Hc = np.concatenate([[0.0], H0c])
                series.append((("" if not strat else ds.value_label(strat, s)) or "At mean of covariates", xs, Hc))
            for kind, title, fn, yl in (("SURVIVAL", "Survival Function at mean of covariates", lambda h: np.exp(-h), "Cum Survival"),
                                        ("HAZARD", "Hazard Function at mean of covariates", lambda h: h, "Cum Hazard"),
                                        ("OMS", "One Minus Survival at mean of covariates", lambda h: 1 - np.exp(-h), "1 - Cum Survival")):
                if kind in plots:
                    b.chart({"type": "lines", "series": [{"name": nm, "x": xs.tolist(), "y": fn(Hc).tolist(), "step": True}
                                                         for nm, xs, Hc in series],
                             "title": T(title, desc), "xlabel": ds.var_label(tvar), "ylabel": yl})


def _cox_eval0(t, e, X, strata):
    """Log-likelihood, score and information at beta = 0."""
    p = X.shape[1]
    ll, grad, H = 0.0, np.zeros(p), np.zeros((p, p))
    for s in pd.unique(strata):
        m = strata == s
        ts, es, Xs = t[m], e[m], X[m]
        for u in np.unique(ts[es]):
            risk = ts >= u
            dm = (ts == u) & es
            dk, nr = dm.sum(), risk.sum()
            xb = Xs[risk].mean(axis=0)
            ll -= dk * math.log(nr)
            grad += Xs[dm].sum(axis=0) - dk * xb
            H += dk * (Xs[risk].T @ Xs[risk] / nr - np.outer(xb, xb))
    return ll, grad, H


# ================================================================ PARTIAL CORR
def partial_corr(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    left, right = split_by(first(d, "VARIABLES", ""))
    vars_ = eng.varlist(left, numeric=True)
    ctrl = eng.varlist(right, numeric=True)
    if len(vars_) < 2 or not ctrl:
        raise SyntaxError_("PARTIAL CORR needs /VARIABLES=a b BY control")
    one = "ONETAIL" in _kw(d, "SIGNIFICANCE")
    stx = _kw(d, "STATISTICS")
    sig_lab = "Significance (1-tailed)" if one else "Significance (2-tailed)"
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in vars_ + ctrl}, axis=1).dropna()
        n, k = len(data), len(ctrl)
        if "DESCRIPTIVES" in stx:
            b.table(T("Descriptive Statistics", desc), ["", "Mean", "Std. Deviation", "N"],
                    [[ds.var_label(v), f(data[v].mean(), 4), f(data[v].std(), 4), fi(n)] for v in vars_ + ctrl])
        if n < k + 3:
            b.text("Correlations", "Too few complete cases.")
            continue

        def block(cols, kk, ctl_label, R):
            rows = []
            dfv = n - 2 - kk
            for i, v in enumerate(cols):
                rc, rs, rd = [], [], []
                for j, w in enumerate(cols):
                    r = R[i, j]
                    if i == j:
                        rc.append("1.000"), rs.append(""), rd.append("0")
                        continue
                    tval = r * math.sqrt(dfv / max(1 - r * r, 1e-300))
                    p = st.t.sf(abs(tval), dfv) * (1 if one else 2)
                    rc.append(f(r, 3)), rs.append(fp(p)), rd.append(fi(dfv))
                rows += [[ctl_label if i == 0 else "", ds.var_label(v), "Correlation"] + rc,
                         ["", "", sig_lab] + rs, ["", "", "df"] + rd]
            return rows

        rows = []
        if "CORR" in stx:
            allc = vars_ + ctrl
            rows += block(allc, 0, "-none-(a)", np.corrcoef(data[allc].to_numpy().T))
        Z = np.column_stack([np.ones(n), data[ctrl].to_numpy()])
        Y = data[vars_].to_numpy()
        res = Y - Z @ np.linalg.lstsq(Z, Y, rcond=None)[0]
        Rp = np.corrcoef(res.T)
        rows += block(vars_, k, " & ".join(ds.var_label(c) for c in ctrl), Rp)
        cols = vars_ + ctrl if "CORR" in stx else vars_
        hdr = ["Control Variables", "", ""] + [ds.var_label(c) for c in cols]
        if "CORR" in stx:
            rows = [r if len(r) == len(hdr) else r + [""] * (len(hdr) - len(r)) for r in rows]
        b.table(T("Correlations", desc), hdr, rows,
                ["a. Cells contain zero-order (Pearson) correlations."] if "CORR" in stx else [], stub=3)


# ================================================================ RANK
RANK_FUNCS = {"RANK": ("R", "Rank of {}"), "RFRACTION": ("RFR", "Fractional Rank of {}"),
              "PERCENT": ("PER", "Fractional Rank Percent of {}"), "PROPORTION": ("PRO", "Proportion Estimate of {} using {}"),
              "N": ("N", "Sum of Case Weights of {}"), "NTILES": ("NTI", "Percentile Group of {}"),
              "NORMAL": ("NOR", "Normal Score of {} using {}"), "SAVAGE": ("SAV", "Savage Score of {}")}
FRACTION_NAMES = {"BLOM": "Blom's Formula", "TUKEY": "Tukey's Formula", "RANKIT": "Rankit's Formula",
                  "VW": "Van der Waerden's Formula"}


def rank(eng, rest, b):
    from .data import Var
    ds = eng.ds
    d = sub_dict(rest)
    main = re.sub(r"^\s*VARIABLES\s*=?\s*", "", first(d, "", "VARIABLES"), flags=re.I)
    left, right = split_by(main)
    specs, pend = [], []
    for tkn in left:
        u = tkn.upper()
        if u in ("(", ")"):
            continue
        if u in ("A", "D") and pend:
            specs += [(v, u == "A") for v in pend]
            pend = []
        else:
            pend += eng.varlist([tkn], numeric=True)
    specs += [(v, True) for v in pend]
    byv = eng.varlist(right) if right else []
    ties = (_kw(d, "TIES") & {"MEAN", "LOW", "HIGH", "CONDENSE"} or {"MEAN"}).pop()
    frac = (_kw(d, "FRACTION") & set(FRACTION_NAMES) or {"BLOM"}).pop()
    funcs = []
    for name, body in subcommands(rest):
        if name in RANK_FUNCS:
            m = re.search(r"\(\s*(\d+)\s*\)", body)
            into = re.search(r"INTO\s+(.+)$", body, re.I)
            funcs.append((name, int(m.group(1)) if m else 4, into.group(1).split() if into else []))
    if not funcs:
        funcs = [("RANK", 0, [])]
    method = {"MEAN": "average", "LOW": "min", "HIGH": "max", "CONDENSE": "dense"}[ties]
    act = ds.active_mask()
    created = []
    for fname, K, into in funcs:
        for j, (v, asc) in enumerate(specs):
            x = ds.numeric(v).where(act)
            key = pd.Series("", index=x.index) if not byv else \
                ds.df[byv].apply(lambda s: s.map(str)).agg("|".join, axis=1).where(pd.concat([ds.clean(bv) for bv in byv], axis=1).notna().all(axis=1))
            R = x.groupby(key).rank(method=method, ascending=asc)
            W = x.groupby(key).transform("count")
            if fname == "RANK":
                out = R
            elif fname == "RFRACTION":
                out = R / W
            elif fname == "PERCENT":
                out = 100 * R / W
            elif fname == "N":
                out = W.where(x.notna())
            elif fname == "NTILES":
                out = np.floor(R * K / (W + 1)) + 1
            elif fname in ("PROPORTION", "NORMAL"):
                prop = {"BLOM": (R - 3 / 8) / (W + 1 / 4), "TUKEY": (R - 1 / 3) / (W + 1 / 3),
                        "RANKIT": (R - 1 / 2) / W, "VW": R / (W + 1)}[frac]
                out = prop if fname == "PROPORTION" else pd.Series(st.norm.ppf(prop), index=x.index)
            else:   # SAVAGE
                out = pd.Series(np.nan, index=x.index)
                for _, idx in x.groupby(key).groups.items():
                    xs = x[idx].dropna()
                    if xs.empty:
                        continue
                    nW = len(xs)
                    a = np.cumsum(1 / (nW - np.arange(nW)))
                    first_r = xs.rank(method="first", ascending=asc).astype(int) - 1
                    tmp = pd.Series(a[first_r.to_numpy()], index=xs.index)
                    out[xs.index] = tmp.groupby(xs).transform("mean") - 1
            pre, lab = RANK_FUNCS[fname]
            nm = into[j] if j < len(into) else (pre[0] + v)[:64]
            if ds.find(nm):
                i = 1
                while ds.find(f"{pre}{i:03d}"):
                    i += 1
                nm = f"{pre}{i:03d}"
            label = lab.format(ds.var_label(v), FRACTION_NAMES[frac])
            if fname == "NTILES":
                label = f"Percentile Group of {ds.var_label(v)} ({K} groups)"
            ds.add_var(nm, out.astype(float), Var(nm, "numeric", "F9.0" if fname in ("RANK", "NTILES", "N") else "F9.3",
                                                  label, measure="ordinal" if fname in ("RANK", "NTILES") else "scale"))
            created.append([ds.var_label(v), fname, nm, label])
    b.table("Created Variables(a)", ["Source Variable", "Function", "New Variable", "Label"], created,
            [f"a. Ranks are in {'ascending' if all(a for _, a in specs) else 'the specified'} order. Ties: {ties}."
             + (" Variables were ranked within categories of " + ", ".join(byv) + "." if byv else "")])
    eng.changed()


# ================================================================ agreement
def _agree_table(r, c):
    cats = sorted(set(r) | set(c), key=lambda v: (str(type(v)), v))
    ix = {v: i for i, v in enumerate(cats)}
    tab = np.zeros((len(cats), len(cats)))
    for a, bb in zip(r, c):
        tab[ix[a], ix[bb]] += 1
    return cats, tab


def weighted_kappa_stats(tab, weights="NONE"):
    """Cohen's (weighted) kappa with Fleiss-Cohen-Everitt asymptotic SEs.
    Returns kappa, ASE (non-null), z (null SE), p."""
    R = tab.shape[0]
    W = tab.sum()
    i, j = np.indices(tab.shape)
    if weights == "LINEAR":
        w = 1 - np.abs(i - j) / (R - 1)
    elif weights == "QUADRATIC":
        w = 1 - (i - j) ** 2 / (R - 1) ** 2
    else:
        w = (i == j).astype(float)
    pij = tab / W
    pi, pj = pij.sum(axis=1), pij.sum(axis=0)
    po = (w * pij).sum()
    pe = (w * np.outer(pi, pj)).sum()
    if pe >= 1:
        return float("nan"), float("nan"), float("nan"), float("nan")
    kap = (po - pe) / (1 - pe)
    wi = w @ pj          # w-bar_i.
    wj = pi @ w          # w-bar_.j
    term = (pij * (w * (1 - pe) - (wi[:, None] + wj[None, :]) * (1 - po)) ** 2).sum()
    ase = math.sqrt(max(term - (po * pe - 2 * pe + po) ** 2, 0)) / ((1 - pe) ** 2 * math.sqrt(W))
    term0 = (np.outer(pi, pj) * (w - (wi[:, None] + wj[None, :])) ** 2).sum()
    se0 = math.sqrt(max(term0 - pe * pe, 0)) / ((1 - pe) * math.sqrt(W))
    zz = kap / se0 if se0 > 0 else float("nan")
    return kap, ase, zz, 2 * st.norm.sf(abs(zz))


def _concord(obs):
    R, C = obs.shape
    Cm, Dm = np.zeros_like(obs), np.zeros_like(obs)
    for i in range(R):
        for j in range(C):
            Cm[i, j] = obs[:i, :j].sum() + obs[i + 1:, j + 1:].sum()
            Dm[i, j] = obs[:i, j + 1:].sum() + obs[i + 1:, :j].sum()
    return Cm, Dm


def crosstab_extras(ds, r, c, ct, obs, sts, desc, b):
    """Extra CROSSTABS statistics: ordinal measures, correlations, eta, kappa, McNemar, risk."""
    N = obs.sum()
    rs, cs = obs.sum(axis=1), obs.sum(axis=0)
    ordin, interval = [], []
    if sts & {"GAMMA", "BTAU", "CTAU", "D"} and min(obs.shape) > 1:
        Cm, Dm = _concord(obs)
        P, Q = (obs * Cm).sum(), (obs * Dm).sum()
        diffsq = (obs * (Cm - Dm) ** 2).sum() - (P - Q) ** 2 / N
        Dr, Dc = N * N - (rs ** 2).sum(), N * N - (cs ** 2).sum()
        if "BTAU" in sts:
            tb = (P - Q) / math.sqrt(Dr * Dc)
            v = rs[:, None] * Dc + cs[None, :] * Dr
            a1 = math.sqrt(max((obs * (2 * math.sqrt(Dr * Dc) * (Cm - Dm) + tb * v) ** 2).sum()
                               - N ** 3 * tb ** 2 * (Dr + Dc) ** 2, 0)) / (Dr * Dc)
            a0 = 2 / math.sqrt(Dr * Dc) * math.sqrt(max(diffsq, 0))
            ordin.append(["Kendall's tau-b", tb, a1, tb / a0 if a0 else float("nan")])
        if "CTAU" in sts:
            q = min(obs.shape)
            tc = q * (P - Q) / (N * N * (q - 1))
            a = 2 * q / ((q - 1) * N * N) * math.sqrt(max(diffsq, 0))
            ordin.append(["Kendall's tau-c", tc, a, tc / a if a else float("nan")])
        if "GAMMA" in sts:
            gm = (P - Q) / (P + Q) if P + Q else float("nan")
            a1 = 4 / (P + Q) ** 2 * math.sqrt((obs * (Q * Cm - P * Dm) ** 2).sum()) if P + Q else float("nan")
            a0 = 2 / (P + Q) * math.sqrt(max(diffsq, 0)) if P + Q else float("nan")
            ordin.append(["Gamma", gm, a1, gm / a0 if a0 else float("nan")])
        if "D" in sts:
            sd = 2 * (P - Q) / (Dr + Dc)
            a0 = 4 / (Dr + Dc) * math.sqrt(max(diffsq, 0))
            ordin.append(["Somers' d (symmetric)", sd, float("nan"), sd / a0 if a0 else float("nan")])
    rsc, csc = _scores(ds, r, ct.index), _scores(ds, c, ct.columns)
    if "CORR" in sts and min(obs.shape) > 1:
        rr, cc, w = np.repeat(rsc, obs.shape[1]), np.tile(csc, obs.shape[0]), obs.ravel()
        x, y = np.repeat(rr, w.astype(int)), np.repeat(cc, w.astype(int))
        for nm, val, lst in (("Pearson's R", np.corrcoef(x, y)[0, 1], interval),
                             ("Spearman Correlation", st.spearmanr(x, y)[0], ordin)):
            tv = val * math.sqrt((N - 2) / max(1 - val * val, 1e-300))
            lst.append([nm, val, float("nan"), tv, 2 * st.t.sf(abs(tv), N - 2)])
    rows = []
    for title, lst in (("Interval by Interval", interval), ("Ordinal by Ordinal", ordin)):
        for k, it in enumerate(lst):
            p = it[4] if len(it) > 4 else 2 * st.norm.sf(abs(it[3]))
            rows.append([title if k == 0 else "", it[0], f(it[1], 3), f(it[2], 3), f(it[3], 3), fp(p)])
    agree = []
    if "KAPPA" in sts:
        x = np.repeat(np.repeat(ct.index.to_numpy(), obs.shape[1]), obs.ravel().astype(int))
        y = np.repeat(np.tile(ct.columns.to_numpy(), obs.shape[0]), obs.ravel().astype(int))
        try:
            _, sq = _agree_table(x, y)
            kap, ase, zz, p = weighted_kappa_stats(sq)
            agree.append(["Measure of Agreement", "Kappa", f(kap, 3), f(ase, 3), f(zz, 3), fp(p)])
        except TypeError:
            agree.append(["Measure of Agreement", "Kappa", "", "", "", ""])
    if rows or agree:
        b.table(T("Symmetric Measures (additional)", desc),
                ["", "", "Value", "Asymptotic Std. Error(a)", "Approximate T(b)", "Approximate Significance"],
                rows + agree + [["N of Valid Cases", "", fi(N), "", "", ""]],
                ["a. Standard error computed without assuming the null hypothesis.", "b. Test uses the standard error computed under the null hypothesis."]
                + (["Correlation significance is based on the normal approximation."] if "CORR" in sts else []), stub=2)
    if "ETA" in sts:
        def eta(dep_scores, axis):
            mu = (obs * (dep_scores[None, :] if axis == 0 else dep_scores[:, None])).sum() / N
            ss_t = (obs * ((dep_scores[None, :] if axis == 0 else dep_scores[:, None]) - mu) ** 2).sum()
            means = ((obs * (dep_scores[None, :] if axis == 0 else dep_scores[:, None])).sum(axis=1 - axis)) / obs.sum(axis=1 - axis)
            ss_b = (obs.sum(axis=1 - axis) * (means - mu) ** 2).sum()
            return math.sqrt(ss_b / ss_t) if ss_t else float("nan")
        b.table(T("Directional Measures", desc), ["", "", "Value"],
                [["Nominal by Interval", f"Eta — {ds.var_label(c)} Dependent", f(eta(csc, 0), 3)],
                 ["", f"Eta — {ds.var_label(r)} Dependent", f(eta(rsc, 1), 3)]], stub=2)
    if "MCNEMAR" in sts:
        if obs.shape[0] == obs.shape[1]:
            if obs.shape == (2, 2):
                n12, n21 = int(obs[0, 1]), int(obs[1, 0])
                p = st.binomtest(n12, n12 + n21, 0.5).pvalue if n12 + n21 else 1.0
                b.table(T("McNemar Test", desc), ["", "Value", "Exact Sig. (2-sided)"],
                        [["McNemar Test", "", fp(p)], ["N of Valid Cases", fi(N), ""]],
                        ["Binomial distribution used."])
            else:
                chi, df = 0.0, 0
                for i, j in itertools.combinations(range(obs.shape[0]), 2):
                    s_ = obs[i, j] + obs[j, i]
                    if s_:
                        chi += (obs[i, j] - obs[j, i]) ** 2 / s_
                        df += 1
                b.table(T("McNemar-Bowker Test", desc), ["", "Value", "df", "Asymptotic Sig."],
                        [["McNemar-Bowker Test", f(chi, 3), fi(df), fp(st.chi2.sf(chi, df)) if df else ""],
                         ["N of Valid Cases", fi(N), "", ""]])
        else:
            b.text("McNemar Test", "McNemar needs a square table (same categories in rows and columns).")
    if "RISK" in sts:
        if obs.shape == (2, 2):
            a_, b_, c_, d_ = obs.ravel()
            rows = []
            def add(lbl, val, se):
                if val > 0 and np.isfinite(val) and np.isfinite(se):
                    rows.append([lbl, f(val, 3), f(safe_exp(math.log(val) - 1.96 * se), 3),
                                 f(safe_exp(math.log(val) + 1.96 * se), 3)])
                else:
                    rows.append([lbl, f(val, 3), "", ""])
            with np.errstate(divide="ignore", invalid="ignore"):
                orr = (a_ * d_) / (b_ * c_) if b_ * c_ else float("inf")
                add(f"Odds Ratio for {ds.var_label(r)} ({ds.value_label(r, ct.index[0])} / {ds.value_label(r, ct.index[1])})",
                    orr, math.sqrt(1 / a_ + 1 / b_ + 1 / c_ + 1 / d_) if min(a_, b_, c_, d_) > 0 else float("nan"))
                for k, (num, den, lab_) in enumerate(((a_, c_, ct.columns[0]), (b_, d_, ct.columns[1]))):
                    r1, r2 = num / (a_ + b_), den / (c_ + d_)
                    other1, other2 = (b_, d_) if k == 0 else (a_, c_)
                    rr_ = r1 / r2 if r2 else float("inf")
                    se = math.sqrt(other1 / (num * (a_ + b_)) + other2 / (den * (c_ + d_))) if num and den else float("nan")
                    add(f"For cohort {ds.var_label(c)} = {ds.value_label(c, lab_)}", rr_, se)
            rows.append(["N of Valid Cases", fi(N), "", ""])
            b.table(T("Risk Estimate", desc), ["", "Value", "95% CI Lower", "Upper"], rows)
        else:
            b.text("Risk Estimate", "Risk statistics are computed only for 2x2 tables.")


def weighted_kappa(eng, rest, b):
    """WEIGHTED KAPPA VARIABLES=r1 r2 [r3 ...] /CRITERIA=WEIGHTING(LINEAR|QUADRATIC) CILEVEL(95)"""
    ds = eng.ds
    d = sub_dict(rest)
    vars_ = eng.varlist(re.sub(r"^\s*VARIABLES\s*=?\s*", "", first(d, "VARIABLES", ""), flags=re.I))
    if len(vars_) < 2:
        raise SyntaxError_("WEIGHTED KAPPA needs at least two rating variables")
    crit = " ".join(d.get("CRITERIA", [])).upper()
    wt = "QUADRATIC" if "QUADRATIC" in crit else "LINEAR"
    m = re.search(r"CILEVEL\s*\(\s*([\d.]+)", crit)
    conf = float(m.group(1)) / 100 if m else 0.95
    z = _zc(conf)
    for desc, g in ds.groups():
        rows = []
        for a_, c_ in itertools.combinations(vars_, 2):
            x, y = ds.clean(a_, g), ds.clean(c_, g)
            ok = x.notna() & y.notna()
            if ok.sum() < 2:
                continue
            try:
                cats, tab = _agree_table(x[ok].to_numpy(), y[ok].to_numpy())
            except TypeError:
                raise SyntaxError_("Both rating variables must be numeric, or both must be strings")
            if len(cats) < 2:
                continue
            k_, ase, zz, p = weighted_kappa_stats(tab, wt)
            rows.append([ds.var_label(a_), ds.var_label(c_), f(k_, 3), f(ase, 3), f(zz, 3), fp(p),
                         f(k_ - z * ase, 3), f(k_ + z * ase, 3), fi(ok.sum())])
        b.table(T("Cohen's Weighted Kappa", desc),
                ["Rater 1", "Rater 2", "Weighted Kappa(a)", "Asymptotic Std. Error", "Z", "P Value",
                 f"Lower {conf * 100:g}% Asymptotic CI Bound", "Upper", "N"], rows,
                [f"a. Weighted kappa with {wt.lower()} weights."], stub=2)


def fleiss_kappa(ds, data, desc, b, conf=0.95):
    vals = data.to_numpy()
    try:
        cats = sorted(pd.unique(vals.ravel()))
    except TypeError:
        cats = list(pd.unique(vals.ravel()))
    N, n = vals.shape
    if N < 2 or len(cats) < 2 or n < 2:
        b.text("Fleiss' Kappa", "Too few subjects, raters or categories to compute Fleiss' kappa.")
        return
    cnt = np.column_stack([(vals == c).sum(axis=1) for c in cats]).astype(float)
    pj = cnt.sum(axis=0) / (N * n)
    Po = ((cnt ** 2).sum() - N * n) / (N * n * (n - 1))
    Pe = (pj ** 2).sum()
    kap = (Po - Pe) / (1 - Pe)
    pq = pj * (1 - pj)
    var0 = 2 / (N * n * (n - 1)) * (pq.sum() ** 2 - (pq * (1 - 2 * pj)).sum()) / pq.sum() ** 2
    se0 = math.sqrt(var0)
    zz = kap / se0
    z = _zc(conf)
    b.table(T("Overall Kappa (Fleiss)", desc),
            ["", "Kappa", "Asymptotic Std. Error", "Z", "P Value", f"Lower {conf * 100:g}% CI Bound", "Upper"],
            [["Overall Agreement", f(kap, 3), f(se0, 3), f(zz, 3), fp(2 * st.norm.sf(abs(zz))),
              f(kap - z * se0, 3), f(kap + z * se0, 3)]],
            ["Sample data contains " + fi(N) + " effective subjects and " + fi(n) + " raters.",
             "Standard error for the test assumes no agreement beyond chance (Fleiss, Nee & Landis)."], stub=1)
    rows = []
    se_j = math.sqrt(2 / (N * n * (n - 1)))
    for c, p_, col in zip(cats, pj, cnt.T):
        kj = 1 - (col * (n - col)).sum() / (N * n * (n - 1) * p_ * (1 - p_)) if 0 < p_ < 1 else float("nan")
        zj = kj / se_j
        rows.append([str(ds.value_label(data.columns[0], c)), f(kj, 3), f(se_j, 3), f(zj, 3), fp(2 * st.norm.sf(abs(zj)))])
    b.table(T("Kappas for Individual Categories", desc), ["Rating Category", "Conditional Probability Kappa",
                                                           "Asymptotic Std. Error", "Z", "P Value"], rows)


def icc(data, model="MIXED", typ="CONSISTENCY", conf=0.95, testval=0.0):
    """Intraclass correlation (McGraw & Wong 1996), as in RELIABILITY /ICC."""
    Y = np.asarray(data, float)
    n, k = Y.shape
    gm = Y.mean()
    ssr = k * ((Y.mean(axis=1) - gm) ** 2).sum()
    ssc = n * ((Y.mean(axis=0) - gm) ** 2).sum()
    sst = ((Y - gm) ** 2).sum()
    sse = sst - ssr - ssc
    msr, msc = ssr / (n - 1), ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    msw = (ssc + sse) / (n * (k - 1))
    a = 1 - conf
    out = {}
    if model == "ONEWAY":
        s = (msr - msw) / (msr + (k - 1) * msw)
        av = (msr - msw) / msr
        df1, df2 = n - 1, n * (k - 1)
        F = msr / msw
        FL, FU = F / st.f.ppf(1 - a / 2, df1, df2), F * st.f.ppf(1 - a / 2, df2, df1)
        out["single"] = (s, (FL - 1) / (FL + k - 1), (FU - 1) / (FU + k - 1))
        out["average"] = (av, 1 - 1 / FL, 1 - 1 / FU)
        Fs = F * (1 - testval) / (1 + (k - 1) * testval)
        Fa = F * (1 - testval)
        out["F"] = [(Fs, df1, df2), (Fa, df1, df2)]
    elif typ == "CONSISTENCY":
        s = (msr - mse) / (msr + (k - 1) * mse)
        av = (msr - mse) / msr
        df1, df2 = n - 1, (n - 1) * (k - 1)
        F = msr / mse
        FL, FU = F / st.f.ppf(1 - a / 2, df1, df2), F * st.f.ppf(1 - a / 2, df2, df1)
        out["single"] = (s, (FL - 1) / (FL + k - 1), (FU - 1) / (FU + k - 1))
        out["average"] = (av, 1 - 1 / FL, 1 - 1 / FU)
        out["F"] = [(F * (1 - testval) / (1 + (k - 1) * testval), df1, df2), (F * (1 - testval), df1, df2)]
    else:   # ABSOLUTE agreement
        s = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
        av = (msr - mse) / (msr + (msc - mse) / n)
        aa = k * s / (n * (1 - s))
        bb = 1 + k * s * (n - 1) / (n * (1 - s))
        v = (aa * msc + bb * mse) ** 2 / ((aa * msc) ** 2 / (k - 1) + (bb * mse) ** 2 / ((n - 1) * (k - 1)))
        Fs, Fst = st.f.ppf(1 - a / 2, n - 1, v), st.f.ppf(1 - a / 2, v, n - 1)
        L = n * (msr - Fs * mse) / (Fs * (k * msc + (k * n - k - n) * mse) + n * msr)
        U = n * (Fst * msr - mse) / (k * msc + (k * n - k - n) * mse + n * Fst * msr)
        out["single"] = (s, L, U)
        out["average"] = (av, L * k / (1 + (k - 1) * L), U * k / (1 + (k - 1) * U))
        df1 = n - 1
        r0 = testval
        def fabs(c_):
            a2 = c_ * r0 / (n * (1 - r0))
            b2 = 1 + c_ * r0 * (n - 1) / (n * (1 - r0))
            Fv = msr / (a2 * msc + b2 * mse)
            v2 = (a2 * msc + b2 * mse) ** 2 / ((a2 * msc) ** 2 / (k - 1) + (b2 * mse) ** 2 / ((n - 1) * (k - 1)))
            return Fv, df1, v2
        out["F"] = [fabs(k)] * 2 if r0 else [(msr / mse, df1, (n - 1) * (k - 1))] * 2
    return out


# ================================================================ FACTOR
def _varimax(L, normalize=True, maxit=500, tol=1e-10):
    p, k = L.shape
    if k < 2:
        return L, np.eye(k)
    h = np.sqrt((L ** 2).sum(axis=1)) if normalize else np.ones(p)
    A = L / h[:, None]
    Rm = np.eye(k)
    dprev = 0
    for _ in range(maxit):
        Lr = A @ Rm
        u, s, vt = np.linalg.svd(A.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(axis=0)) / p))
        Rm = u @ vt
        dnew = s.sum()
        if dprev and dnew < dprev * (1 + tol):
            break
        dprev = dnew
    return (A @ Rm) * h[:, None], Rm


def _sign_fix(L):
    s = np.sign(L.sum(axis=0))
    s[s == 0] = 1
    return L * s


def factor(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    vars_ = eng.varlist(first(d, "VARIABLES", ""), numeric=True)
    if len(vars_) < 2:
        raise SyntaxError_("FACTOR needs /VARIABLES with at least two variables")
    ext = (_kw(d, "EXTRACTION") & {"PC", "PAF", "PA2", "PA1"} or {"PC"}).pop()
    ext = "PAF" if ext == "PA2" else "PC" if ext == "PA1" else ext
    rot = (_kw(d, "ROTATION") & {"VARIMAX", "NOROTATE", "QUARTIMAX", "EQUAMAX"} or {"VARIMAX"}).pop()
    crit = " ".join(d.get("CRITERIA", [])).upper()
    mf = re.search(r"FACTORS\s*\(\s*(\d+)", crit)
    me = re.search(r"MINEIGEN\s*\(\s*([\d.]+)", crit)
    mi = re.search(r"ITERATE\s*\(\s*(\d+)", crit)
    prints = _kw(d, "PRINT") or {"INITIAL", "EXTRACTION", "ROTATION"}
    plots = _kw(d, "PLOT")
    save = _kw(d, "SAVE")
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in vars_}, axis=1).dropna()
        n, p = data.shape
        if n <= p:
            b.text("Factor Analysis", "There are fewer cases than variables; the analysis cannot be done.")
            continue
        Rm = np.corrcoef(data.to_numpy().T)
        labs = [ds.var_label(v) for v in vars_]
        if "UNIVARIATE" in prints:
            b.table(T("Descriptive Statistics", desc), ["", "Mean", "Std. Deviation", "Analysis N"],
                    [[lb, f(data[v].mean(), 4), f(data[v].std(), 4), fi(n)] for lb, v in zip(labs, vars_)])
        if "CORRELATION" in prints:
            b.table(T("Correlation Matrix", desc), [""] + labs, [[lb] + [f(x, 3) for x in row] for lb, row in zip(labs, Rm)])
        if "KMO" in prints:
            Ri = np.linalg.pinv(Rm)
            Pm = -Ri / np.sqrt(np.outer(np.diag(Ri), np.diag(Ri)))
            off = ~np.eye(p, dtype=bool)
            kmo = (Rm[off] ** 2).sum() / ((Rm[off] ** 2).sum() + (Pm[off] ** 2).sum())
            det = np.linalg.det(Rm)
            chi = -(n - 1 - (2 * p + 5) / 6) * math.log(det) if det > 0 else float("nan")
            dfb = p * (p - 1) / 2
            b.table(T("KMO and Bartlett's Test", desc), ["", "", "Value"],
                    [["Kaiser-Meyer-Olkin Measure of Sampling Adequacy.", "", f(kmo, 3)],
                     ["Bartlett's Test of Sphericity", "Approx. Chi-Square", f(chi, 3)],
                     ["", "df", fi(dfb)], ["", "Sig.", fp(st.chi2.sf(chi, dfb))]], stub=2)
        ev, evec = np.linalg.eigh(Rm)
        o = np.argsort(ev)[::-1]
        ev, evec = ev[o], evec[:, o]
        k = int(mf.group(1)) if mf else int((ev > (float(me.group(1)) if me else 1.0)).sum())
        k = max(1, min(k, p))
        if ext == "PC":
            L = evec[:, :k] * np.sqrt(np.clip(ev[:k], 0, None))
            init_comm = np.ones(p)
            iters = None
        else:
            init_comm = 1 - 1 / np.diag(np.linalg.pinv(Rm))
            h = init_comm.copy()
            maxit = int(mi.group(1)) if mi else 25
            for iters in range(1, maxit + 1):
                Rr = Rm.copy()
                np.fill_diagonal(Rr, h)
                e2, v2 = np.linalg.eigh(Rr)
                o2 = np.argsort(e2)[::-1][:k]
                L = v2[:, o2] * np.sqrt(np.clip(e2[o2], 0, None))
                hn = (L ** 2).sum(axis=1)
                if np.max(np.abs(hn - h)) < 0.001:
                    h = hn
                    break
                h = hn
        L = _sign_fix(L)
        comm = (L ** 2).sum(axis=1)
        b.table(T("Communalities", desc), ["", "Initial", "Extraction"],
                [[lb, f(i0, 3), f(c, 3)] for lb, i0, c in zip(labs, init_comm, comm)],
                [f"Extraction Method: {'Principal Component Analysis' if ext == 'PC' else 'Principal Axis Factoring'}."]
                + (["Warning: one or more communalities exceed 1 (a Heywood case); interpret the solution with caution."]
                   if (comm > 1 + 1e-6).any() else []))
        ssl = (L ** 2).sum(axis=0)
        Lr, rotm = (L, np.eye(k)) if rot == "NOROTATE" or k < 2 else _varimax(L) if rot == "VARIMAX" else (L, np.eye(k))
        if rot != "NOROTATE" and k > 1:
            Lr = _sign_fix(Lr)
            ordr = np.argsort((Lr ** 2).sum(axis=0))[::-1]
            Lr = Lr[:, ordr]
        rssl = (Lr ** 2).sum(axis=0)
        rows = []
        cum_i = cum_e = cum_r = 0
        for i in range(p):
            cum_i += 100 * ev[i] / p
            row = [str(i + 1), f(ev[i], 3), f(100 * ev[i] / p, 3), f(cum_i, 3)]
            if i < k:
                cum_e += 100 * ssl[i] / p
                row += [f(ssl[i], 3), f(100 * ssl[i] / p, 3), f(cum_e, 3)]
                if rot != "NOROTATE" and k > 1:
                    cum_r += 100 * rssl[i] / p
                    row += [f(rssl[i], 3), f(100 * rssl[i] / p, 3), f(cum_r, 3)]
            rows.append(row)
        word = "Component" if ext == "PC" else "Factor"
        hdr = [word, "Initial Eigenvalues Total", "% of Variance", "Cumulative %",
               "Extraction Sums of Squared Loadings Total", "% of Variance", "Cumulative %"]
        if rot != "NOROTATE" and k > 1:
            hdr += ["Rotation Sums of Squared Loadings Total", "% of Variance", "Cumulative %"]
        b.table(T("Total Variance Explained", desc), hdr,
                [r + [""] * (len(hdr) - len(r)) for r in rows], stub=1)
        b.table(T(f"{word} Matrix(a)", desc), [""] + [str(i + 1) for i in range(k)],
                [[lb] + [f(x, 3) for x in row] for lb, row in zip(labs, L)],
                [f"a. {k} {word.lower()}s extracted." + (f" {iters} iterations required." if iters else "")])
        if rot != "NOROTATE" and k > 1:
            b.table(T(f"Rotated {word} Matrix(a)", desc), [""] + [str(i + 1) for i in range(k)],
                    [[lb] + [f(x, 3) for x in row] for lb, row in zip(labs, Lr)],
                    ["Rotation Method: Varimax with Kaiser Normalization."])
        if "SCREE" in plots or "EIGEN" in plots:
            b.chart({"type": "lines", "series": [{"name": "Eigenvalue", "x": list(range(1, p + 1)), "y": ev.tolist(),
                                                  "marker": True}],
                     "title": T("Scree Plot", desc), "xlabel": f"{word} Number", "ylabel": "Eigenvalue", "hline": 1.0})
        if save:
            Z = ((data - data.mean()) / data.std()).to_numpy()
            coef = np.linalg.pinv(Rm) @ Lr     # regression method
            scores = Z @ coef
            made = []
            for j in range(k):
                full = pd.Series(np.nan, index=ds.df.index)
                _store(full, g, data.index, scores[:, j])
                made.append(_save_var(ds, f"FAC{j + 1}_1", full, f"REGR factor score {j + 1} for analysis 1"))
            b.text("Log", "Saved factor scores: " + ", ".join(made))
            eng.changed()


# ================================================================ UNIANOVA (GLM univariate)
def _sum_code(x, levs):
    k = len(levs)
    M = np.zeros((len(x), k - 1))
    for j, l in enumerate(levs[:-1]):
        M[:, j] = (x == l).astype(float)
    M[x == levs[-1], :] = -1
    return M


def unianova(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    main = first(d, "")
    tk = tokens(main)
    ups = [t.upper() for t in tk]
    if not tk:
        raise SyntaxError_("UNIANOVA needs: dep BY factors [WITH covariates]")
    dep = eng.var(tk[0])
    facs, covs = [], []
    if "BY" in ups:
        end = ups.index("WITH") if "WITH" in ups else len(tk)
        facs = eng.varlist(tk[ups.index("BY") + 1:end])
    if "WITH" in ups:
        covs = eng.varlist(tk[ups.index("WITH") + 1:], numeric=True)
    if not facs and not covs:
        raise SyntaxError_("UNIANOVA needs at least one factor or covariate")
    prints = _kw(d, "PRINT")
    design = first(d, "DESIGN").strip()
    if design:
        terms = [tuple(eng.var(v) for v in t.split("*") if v)
                 for t in re.sub(r"\s*\*\s*", "*", re.sub(r"(?i)\s+BY\s+", "*", design)).split()]
    else:
        terms = [tuple(c) for k in range(1, len(facs) + 1) for c in itertools.combinations(facs, k)] + [(c,) for c in covs]
    conf = conf_level(d)
    emm = [re.sub(r"(?i)^\s*TABLES\s*\(\s*|\s*\).*$", "", e) for e in d.get("EMMEANS", [])]
    for desc, g in ds.groups():
        cols = {dep: ds.numeric(dep, g)}
        for fv in facs:
            cols[fv] = ds.clean(fv, g)
        for c in covs:
            cols[c] = ds.numeric(c, g)
        data = pd.concat(cols, axis=1).dropna()
        n = len(data)
        y = data[dep].to_numpy(float)
        if n < 2:
            continue
        levs = {fv: levels(ds, fv, data) for fv in facs}
        if facs:
            b.table(T("Between-Subjects Factors", desc), ["", "", "Value Label", "N"],
                    [[ds.var_label(fv) if j == 0 else "", str(l), ds.value_label(fv, l), fi((data[fv] == l).sum())]
                     for fv in facs for j, l in enumerate(levs[fv])], stub=2)
        if "DESCRIPTIVE" in prints and facs:
            rows = []
            for combo, sub in data.groupby(facs, sort=True):
                combo = combo if isinstance(combo, tuple) else (combo,)
                rows.append([ds.value_label(fv, v) for fv, v in zip(facs, combo)] +
                            [f(sub[dep].mean(), 4), f(sub[dep].std(), 4), fi(len(sub))])
            b.table(T("Descriptive Statistics", desc), [ds.var_label(fv) for fv in facs] + ["Mean", "Std. Deviation", "N"],
                    rows, [f"Dependent Variable: {ds.var_label(dep)}"], stub=len(facs))
        if "HOMOGENEITY" in prints and facs:
            cell = data.groupby(facs)[dep].transform("mean")
            absr = (data[dep] - cell).abs()
            grp = [absr[ix].to_numpy() for ix in data.groupby(facs).groups.values()]
            if len(grp) > 1:
                Fl, pl = st.f_oneway(*grp)
                b.table(T("Levene's Test of Equality of Error Variances(a)", desc), ["F", "df1", "df2", "Sig."],
                        [[f(Fl, 3), fi(len(grp) - 1), fi(n - len(grp)), fp(pl)]],
                        ["Tests the null hypothesis that the error variance of the dependent variable is equal across groups.",
                         f"a. Dependent variable: {ds.var_label(dep)}"], stub=0)
        blocks = [np.ones((n, 1))]
        tcols = {}
        start = 1
        cmean = {c: data[c].mean() for c in covs}
        for term in terms:
            M = np.ones((n, 1))
            for v in term:
                if v in facs:
                    S = _sum_code(data[v].to_numpy(), levs[v])
                    M = np.einsum("ni,nj->nij", M, S).reshape(n, -1)
                else:
                    M = M * (data[v].to_numpy(float) - 0)[:, None]
            blocks.append(M)
            tcols[term] = list(range(start, start + M.shape[1]))
            start += M.shape[1]
        X = np.hstack(blocks)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        sse = float(res @ res)
        rank_ = np.linalg.matrix_rank(X)
        dfe = n - rank_
        mse = sse / dfe if dfe > 0 else float("nan")
        sst_c = float(((y - y.mean()) ** 2).sum())
        ssm = sst_c - sse
        dfm = rank_ - 1

        def ss_drop(ix):
            keep = [j for j in range(X.shape[1]) if j not in ix]
            Xr = X[:, keep]
            br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
            rr = y - Xr @ br
            return float(rr @ rr) - sse, rank_ - np.linalg.matrix_rank(Xr)

        eta = "ETASQ" in prints
        rows = []

        def add(name, ss, df_):
            F = (ss / df_) / mse if df_ and mse else float("nan")
            row = [name, f(ss, 3), fi(df_), f(ss / df_ if df_ else float("nan"), 3), f(F, 3),
                   fp(st.f.sf(F, df_, dfe)) if df_ else ""]
            if eta:
                row.append(f(ss / (ss + sse), 3))
            rows.append(row)

        add("Corrected Model", ssm, dfm)
        ssi, dfi = ss_drop([0])
        add("Intercept", ssi, dfi)
        for term in terms:
            ss_, df_ = ss_drop(tcols[term])
            add(" * ".join(ds.var_label(v) for v in term), ss_, df_)
        err = ["Error", f(sse, 3), fi(dfe), f(mse, 3), "", ""] + ([""] if eta else [])
        tot = ["Total", f(float(y @ y), 3), fi(n), "", "", ""] + ([""] if eta else [])
        ctot = ["Corrected Total", f(sst_c, 3), fi(n - 1), "", "", ""] + ([""] if eta else [])
        r2 = ssm / sst_c if sst_c else float("nan")
        adj = 1 - (1 - r2) * (n - 1) / dfe if dfe > 0 else float("nan")
        b.table(T("Tests of Between-Subjects Effects", desc),
                ["Source", "Type III Sum of Squares", "df", "Mean Square", "F", "Sig."] + (["Partial Eta Squared"] if eta else []),
                rows + [err, tot, ctot],
                [f"Dependent Variable: {ds.var_label(dep)}",
                 f"a. R Squared = {r2:.3f} (Adjusted R Squared = {adj:.3f})"])
        if "PARAMETER" in prints:
            cov = mse * np.linalg.pinv(X.T @ X)
            se = np.sqrt(np.diag(cov))
            tc = st.t.ppf(0.5 + conf / 2, dfe)
            pn = ["Intercept"]
            for term in terms:
                pn += [" * ".join(ds.var_label(v) for v in term) + (f" [{j + 1}]" if len(tcols[term]) > 1 or any(v in facs for v in term) else "")
                       for j in range(len(tcols[term]))]
            b.table(T("Parameter Estimates (effect coding)", desc),
                    ["Parameter", "B", "Std. Error", "t", "Sig.", f"{conf * 100:g}% CI Lower", "Upper"],
                    [[nm, f(bb, 3), f(s_, 3), f(bb / s_, 3), fp(2 * st.t.sf(abs(bb / s_), dfe)),
                      f(bb - tc * s_, 3), f(bb + tc * s_, 3)] for nm, bb, s_ in zip(pn, beta, se)],
                    ["Factors use sum-to-zero (deviation) coding; the last level is the omitted one."])
        cov = mse * np.linalg.pinv(X.T @ X)
        for spec in emm:
            tv = [eng.var(v) for v in re.split(r"\s*\*\s*", spec.strip()) if v.strip() and v.strip().upper() != "OVERALL"]
            tv = [v for v in tv if v in facs]
            combos = list(itertools.product(*[levs[v] for v in tv])) if tv else [()]
            rows = []
            for combo in combos:
                others = [fv for fv in facs if fv not in tv]
                grid = list(itertools.product(*[levs[v] for v in others])) if others else [()]
                Lrow = np.zeros(X.shape[1])
                for oc in grid:
                    vals = dict(zip(tv, combo)) | dict(zip(others, oc))
                    xrow = [1.0]
                    for term in terms:
                        m = np.ones(1)
                        for v in term:
                            if v in facs:
                                s_ = _sum_code(np.array([vals[v]], dtype=object), levs[v])[0]
                                m = np.outer(m, s_).ravel()
                            else:
                                m = m * cmean[v]
                        xrow += list(m)
                    Lrow += np.array(xrow) / len(grid)
                est = float(Lrow @ beta)
                se_ = math.sqrt(max(float(Lrow @ cov @ Lrow), 0))
                tc = st.t.ppf(0.5 + conf / 2, dfe)
                rows.append([ds.value_label(v, c) for v, c in zip(tv, combo)] +
                            [f(est, 3), f(se_, 3), f(est - tc * se_, 3), f(est + tc * se_, 3)])
            b.table(T("Estimated Marginal Means" + (": " + " * ".join(ds.var_label(v) for v in tv) if tv else ": Grand Mean"), desc),
                    [ds.var_label(v) for v in tv] + ["Mean", "Std. Error", f"{conf * 100:g}% CI Lower", "Upper"],
                    rows, (["Covariates appearing in the model are evaluated at: " +
                            ", ".join(f"{ds.var_label(c)} = {cmean[c]:.4f}" for c in covs)] if covs else []),
                    stub=max(1, len(tv)) if tv else 0)


# ================================================================ QUICK CLUSTER (k-means)
def quick_cluster(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    vars_ = eng.varlist(re.sub(r"^\s*VARIABLES\s*=?\s*", "", first(d, ""), flags=re.I), numeric=True)
    crit = " ".join(d.get("CRITERIA", [])).upper()
    m = re.search(r"CLUSTER\s*\(\s*(\d+)", crit)
    K = int(m.group(1)) if m else 2
    m = re.search(r"MXITER\s*\(\s*(\d+)", crit)
    maxit = int(m.group(1)) if m else 10
    m = re.search(r"CONVERGE\s*\(\s*([\d.]+)", crit)
    conv = float(m.group(1)) if m else 0.0
    meth = " ".join(d.get("METHOD", [])).upper()
    update = "UPDATE" in meth and "NOUPDATE" not in meth
    noinit = "NOINITIAL" in crit
    prints = _kw(d, "PRINT") or {"INITIAL"}
    save = _kw(d, "SAVE")
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in vars_}, axis=1).dropna()
        X = data.to_numpy(float)
        n = len(X)
        if n < K:
            b.text("Quick Cluster", "Fewer complete cases than clusters.")
            continue
        C = X[:K].copy()
        if not noinit:
            for x in X[K:]:
                dc = np.sqrt(((C - x) ** 2).sum(axis=1))
                dm = np.sqrt(((C[:, None] - C[None]) ** 2).sum(axis=2))
                np.fill_diagonal(dm, np.inf)
                i, j = np.unravel_index(np.argmin(dm), dm.shape)
                o = np.argsort(dc)
                if dc[o[0]] > dm[i, j]:
                    C[i if dc[i] < dc[j] else j] = x
                elif dc[o[1]] > dm[o[0]].min():
                    C[o[0]] = x
        init = C.copy()
        mind = np.sqrt(((init[:, None] - init[None]) ** 2).sum(axis=2))
        np.fill_diagonal(mind, np.inf)
        thresh = conv * mind.min()
        hist = []
        if update:
            cnt = np.ones(K)
            for x in X:
                c = np.argmin(((C - x) ** 2).sum(axis=1))
                cnt[c] += 1
                C[c] += (x - C[c]) / cnt[c]
        for it in range(1, maxit + 1):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(axis=2), axis=1)
            newC = np.array([X[lab == c].mean(axis=0) if (lab == c).any() else C[c] for c in range(K)])
            ch = np.sqrt(((newC - C) ** 2).sum(axis=1))
            hist.append([fi(it)] + [f(v, 3) for v in ch])
            C = newC
            if ch.max() <= thresh:
                break
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(axis=2), axis=1)
        dist = np.sqrt(((X - C[lab]) ** 2).sum(axis=1))
        cl = [str(c + 1) for c in range(K)]
        labs = [ds.var_label(v) for v in vars_]
        if "INITIAL" in prints:
            b.table(T("Initial Cluster Centers", desc), ["", *cl], [[lb] + [f(v, 3) for v in init[:, j]] for j, lb in enumerate(labs)])
        b.table(T("Iteration History(a)", desc), ["Iteration", *[f"Change in Cluster Centers {c}" for c in cl]], hist,
                [f"a. Iterations stopped after {len(hist)} iteration(s). The minimum distance between initial centers is {mind.min():.3f}."],
                stub=1)
        b.table(T("Final Cluster Centers", desc), ["", *cl], [[lb] + [f(v, 3) for v in C[:, j]] for j, lb in enumerate(labs)])
        if "ANOVA" in prints:
            rows = []
            for j, lb in enumerate(labs):
                grps = [X[lab == c, j] for c in range(K) if (lab == c).sum()]
                gm = X[:, j].mean()
                ssb = sum(len(x) * (x.mean() - gm) ** 2 for x in grps)
                ssw = sum(((x - x.mean()) ** 2).sum() for x in grps)
                dfb, dfw = len(grps) - 1, n - len(grps)
                F = (ssb / dfb) / (ssw / dfw) if dfb and dfw and ssw else float("nan")
                rows.append([lb, f(ssb / dfb if dfb else float("nan"), 3), fi(dfb), f(ssw / dfw if dfw else float("nan"), 3),
                             fi(dfw), f(F, 3), fp(st.f.sf(F, dfb, dfw))])
            b.table(T("ANOVA", desc), ["", "Cluster Mean Square", "df", "Error Mean Square", "df", "F", "Sig."], rows,
                    ["The F tests should be used only for descriptive purposes because the clusters have been chosen "
                     "to maximize the differences among cases in different clusters."])
        b.table(T("Number of Cases in each Cluster", desc), ["", "", "N"],
                [["Cluster" if c == 0 else "", str(c + 1), fi((lab == c).sum())] for c in range(K)] +
                [["Valid", "", fi(n)], ["Missing", "", fi(len(g) - n)]], stub=2)
        if save:
            made = []
            if "CLUSTER" in save:
                full = pd.Series(np.nan, index=ds.df.index)
                _store(full, g, data.index, lab + 1)
                made.append(_save_var(ds, "QCL_1", full, "Cluster Number of Case", "F8.0", "nominal"))
            if "DISTANCE" in save:
                full = pd.Series(np.nan, index=ds.df.index)
                _store(full, g, data.index, dist)
                made.append(_save_var(ds, "QCL_2", full, "Distance of Case from its Classification Cluster Center"))
            b.text("Log", "Saved " + ", ".join(made))
            eng.changed()


# ================================================================ CLUSTER (hierarchical)
LINKS = {"BAVERAGE": "average", "SINGLE": "single", "COMPLETE": "complete", "WARD": "ward",
         "WAVERAGE": "weighted"}
LINK_NAMES = {"BAVERAGE": "Average Linkage (Between Groups)", "SINGLE": "Single Linkage",
              "COMPLETE": "Complete Linkage", "WARD": "Ward Linkage", "WAVERAGE": "Weighted Average (McQuitty)"}


def cluster(eng, rest, b):
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import pdist
    ds = eng.ds
    d = sub_dict(rest)
    vars_ = eng.varlist(re.sub(r"^\s*VARIABLES\s*=?\s*", "", first(d, ""), flags=re.I), numeric=True)
    meth = (_kw(d, "METHOD") & set(LINKS) or {"BAVERAGE"}).pop()
    measure = (_kw(d, "MEASURE") & {"SEUCLID", "EUCLID", "COSINE", "CORRELATION", "BLOCK", "CHEBYCHEV"} or {"SEUCLID"}).pop()
    std = re.search(r"STANDARDIZE\s*=?\s*\(?\s*Z", " ".join(d.get("MEASURE", [])) + " " + " ".join(d.get("STANDARDIZE", [])), re.I)
    pr = " ".join(d.get("PRINT", [])).upper()
    prints = keywords(pr) or {"SCHEDULE"}
    mclu = re.search(r"CLUSTER\s*\(\s*(\d+)\s*(?:,|\s)?\s*(\d+)?\s*\)", pr)
    plots = _kw(d, "PLOT")
    sv = " ".join(d.get("SAVE", [])).upper()
    msave = re.search(r"CLUSTER\s*\(\s*(\d+)\s*(?:,|\s)?\s*(\d+)?\s*\)", sv)
    idv = eng.var(first(d, "ID").strip()) if first(d, "ID").strip() else None
    for desc, g in ds.groups():
        data = pd.concat({v: ds.numeric(v, g) for v in vars_}, axis=1).dropna()
        X = data.to_numpy(float)
        n = len(X)
        if n < 2:
            continue
        if std:
            X = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
        metric = {"SEUCLID": "sqeuclidean", "EUCLID": "euclidean", "COSINE": "cosine", "CORRELATION": "correlation",
                  "BLOCK": "cityblock", "CHEBYCHEV": "chebyshev"}[measure]
        if meth == "WARD":
            Z = linkage(X, "ward")
            coeff = np.cumsum(Z[:, 2] ** 2 / 2)
        else:
            D = pdist(X, metric)
            Z = linkage(D, LINKS[meth])
            coeff = Z[:, 2]
        labels = [str(ds.format_value(idv, g.loc[i, idv])) if idv else str(int(g.loc[i, "__row__"]) + 1 if "__row__" in g else ds.df.index.get_loc(i) + 1)
                  for i in data.index]
        b.table(T("Case Processing Summary(a)", desc), ["Valid N", "Valid %", "Missing N", "Missing %", "Total N"],
                [[fi(n), pct(100 * n / len(g)), fi(len(g) - n), pct(100 * (len(g) - n) / len(g)), fi(len(g))]],
                [f"a. {'Squared ' if measure == 'SEUCLID' else ''}{'Euclidean' if 'EUCLID' in measure else measure.title()} "
                 f"Distance used" + (", variables standardized to Z scores" if std else "")], stub=0)
        if "SCHEDULE" in prints:
            # a cluster is named by its smallest member case
            member = {i: [i] for i in range(n)}
            rep = {i: i for i in range(n)}
            last_stage = {}
            rows = []
            for s, (a_, c_, _, _) in enumerate(Z, start=1):
                a_, c_ = int(a_), int(c_)
                ra, rc = min(member[a_]), min(member[c_])
                c1, c2 = sorted([ra, rc])
                st1, st2 = last_stage.get(c1, 0), last_stage.get(c2, 0)
                rows.append([fi(s), fi(c1 + 1), fi(c2 + 1), f(coeff[s - 1], 3), fi(st1), fi(st2), None])
                member[n + s - 1] = member[a_] + member[c_]
                rep[n + s - 1] = c1
                last_stage[c1] = s
                last_stage.pop(c2, None)
            nxt = {}
            for s, r_ in enumerate(rows, start=1):
                for stg in (int(r_[4]), int(r_[5])):
                    if stg:
                        nxt[stg] = s
            for s, r_ in enumerate(rows, start=1):
                r_[6] = fi(nxt.get(s, 0))
            b.table(T("Agglomeration Schedule", desc),
                    ["Stage", "Cluster Combined Cluster 1", "Cluster 2", "Coefficients",
                     "Stage Cluster First Appears Cluster 1", "Cluster 2", "Next Stage"], rows, stub=1)
        if mclu:
            lo = int(mclu.group(1))
            hi = int(mclu.group(2) or lo)
            ks = list(range(lo, hi + 1))
            mem = {k_: fcluster(Z, k_, "maxclust") for k_ in ks}
            b.table(T("Cluster Membership", desc), ["Case"] + [f"{k_} Clusters" for k_ in ks],
                    [[labels[i]] + [str(mem[k_][i]) for k_ in ks] for i in range(n)])
        if "DENDROGRAM" in plots:
            b.chart({"type": "dendrogram", "linkage": Z.tolist(), "labels": labels,
                     "title": T(f"Dendrogram using {LINK_NAMES[meth]}", desc), "xlabel": "", "ylabel": "Distance"})
        if msave:
            lo = int(msave.group(1))
            hi = int(msave.group(2) or lo)
            made = []
            for k_ in range(lo, hi + 1):
                full = pd.Series(np.nan, index=ds.df.index)
                _store(full, g, data.index, fcluster(Z, k_, "maxclust"))
                made.append(_save_var(ds, f"CLU{k_}_1", full, f"{LINK_NAMES[meth]}: {k_} clusters", "F8.0", "nominal"))
            b.text("Log", "Saved " + ", ".join(made))
            eng.changed()


# ================================================================ DISCRIMINANT
def discriminant(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    gv, rng = group_spec(eng, first(d, "GROUPS"))
    vars_ = eng.varlist(first(d, "VARIABLES"), numeric=True)
    if not vars_:
        raise SyntaxError_("DISCRIMINANT needs /GROUPS=g(min max) /VARIABLES=x y")
    stx = _kw(d, "STATISTICS")
    prior_size = "SIZE" in _kw(d, "PRIORS")
    save = _kw(d, "SAVE")
    for desc, g in ds.groups():
        gcol = pd.to_numeric(ds.clean(gv, g), errors="coerce")
        data = pd.concat({**{v: ds.numeric(v, g) for v in vars_}, "__g__": gcol}, axis=1).dropna()
        if rng and len(rng) == 2:
            data = data[data["__g__"].between(rng[0], rng[1]) & (data["__g__"] == data["__g__"].round())]
        grp_vals = sorted(data["__g__"].unique())
        n, p, k = len(data), len(vars_), len(grp_vals)
        if k < 2 or n <= k:
            b.text("Discriminant", "At least two groups with cases are needed.")
            continue
        X = data[vars_].to_numpy(float)
        yv = data["__g__"].to_numpy()
        labs = [ds.var_label(v) for v in vars_]
        gl = [ds.value_label(gv, v) for v in grp_vals]
        b.table(T("Analysis Case Processing Summary", desc), ["", "", "N", "Percent"],
                [["Valid", "", fi(n), pct(100 * n / len(g))],
                 ["Excluded", "Missing or out-of-range group codes / missing discriminating variables", fi(len(g) - n),
                  pct(100 * (len(g) - n) / len(g))], ["", "Total", fi(len(g)), "100.0"]], stub=2)
        mu = X.mean(axis=0)
        gm = np.array([X[yv == v].mean(axis=0) for v in grp_vals])
        ng = np.array([(yv == v).sum() for v in grp_vals])
        Wm = sum(((X[yv == v] - gm[i]).T @ (X[yv == v] - gm[i])) for i, v in enumerate(grp_vals))
        Tm = (X - mu).T @ (X - mu)
        Bm = Tm - Wm
        Sw = Wm / (n - k)
        if "MEAN" in stx or "STDDEV" in stx:
            rows = []
            for i, v in enumerate(grp_vals + ["Total"]):
                sub = X[yv == v] if v != "Total" else X
                for j, lb in enumerate(labs):
                    rows.append([gl[i] if (i < k and j == 0) else ("Total" if j == 0 and v == "Total" else ""), lb,
                                 f(sub[:, j].mean(), 4), f(sub[:, j].std(ddof=1), 4), fi(len(sub))])
            b.table(T("Group Statistics", desc), [ds.var_label(gv), "", "Mean", "Std. Deviation", "Valid N (listwise)"],
                    rows, stub=2)
        if "UNIVF" in stx:
            rows = []
            for j, lb in enumerate(labs):
                lam = Wm[j, j] / Tm[j, j]
                F = ((1 - lam) / (k - 1)) / (lam / (n - k))
                rows.append([lb, f(lam, 3), f(F, 3), fi(k - 1), fi(n - k), fp(st.f.sf(F, k - 1, n - k))])
            b.table(T("Tests of Equality of Group Means", desc), ["", "Wilks' Lambda", "F", "df1", "df2", "Sig."], rows)
        if "BOXM" in stx:
            logs, ok_ = [], True
            for i, v in enumerate(grp_vals):
                if ng[i] <= p:
                    ok_ = False
                    break
                Si = np.cov(X[yv == v].T, ddof=1).reshape(p, p)
                logs.append((ng[i] - 1) * np.linalg.slogdet(Si)[1])
            if ok_:
                M = (n - k) * np.linalg.slogdet(Sw)[1] - sum(logs)
                c1 = (sum(1 / (ng - 1)) - 1 / (n - k)) * (2 * p * p + 3 * p - 1) / (6 * (p + 1) * (k - 1))
                c2 = (sum(1 / (ng - 1) ** 2) - 1 / (n - k) ** 2) * (p - 1) * (p + 2) / (6 * (k - 1))
                df1 = (k - 1) * p * (p + 1) / 2
                df2 = (df1 + 2) / abs(c2 - c1 ** 2) if c2 != c1 ** 2 else float("inf")
                bb = df1 / (1 - c1 - df1 / df2)
                Fm = M / bb
                b.table(T("Test Results (Box's M)", desc), ["", "", "Value"],
                        [["Box's M", "", f(M, 3)], ["F", "Approx.", f(Fm, 3)], ["", "df1", fi(df1)],
                         ["", "df2", f(df2, 3)], ["", "Sig.", fp(st.f.sf(Fm, df1, df2))]],
                        ["Tests null hypothesis of equal population covariance matrices."], stub=2)
        ev, V = np.linalg.eig(np.linalg.solve(Wm, Bm))
        ev, V = ev.real, V.real
        o = np.argsort(ev)[::-1]
        m_ = min(k - 1, p)
        ev, V = ev[o][:m_], V[:, o][:, :m_]
        for j in range(m_):
            V[:, j] /= math.sqrt(V[:, j] @ Sw @ V[:, j])
        cen = (gm - mu) @ V
        for j in range(m_):
            if cen[0, j] > 0:
                V[:, j] *= -1
                cen[:, j] *= -1
        tot = ev.sum()
        b.table(T("Eigenvalues", desc), ["Function", "Eigenvalue", "% of Variance", "Cumulative %", "Canonical Correlation"],
                [[f"{j + 1}(a)", f(ev[j], 3), f(100 * ev[j] / tot, 1), f(100 * ev[:j + 1].sum() / tot, 1),
                  f(math.sqrt(ev[j] / (1 + ev[j])), 3)] for j in range(m_)],
                [f"a. First {m_} canonical discriminant functions were used in the analysis."])
        rows = []
        for j in range(m_):
            lam = float(np.prod(1 / (1 + ev[j:])))
            chi = -(n - 1 - (p + k) / 2) * math.log(lam)
            dfw = (p - j) * (k - j - 1)
            rows.append([" through ".join(dict.fromkeys([str(j + 1), str(m_)])), f(lam, 3), f(chi, 3), fi(dfw), fp(st.chi2.sf(chi, dfw))])
        b.table(T("Wilks' Lambda", desc), ["Test of Function(s)", "Wilks' Lambda", "Chi-square", "df", "Sig."], rows)
        sd_w = np.sqrt(np.diag(Sw))
        std_c = V * sd_w[:, None]
        Rw = Sw / np.outer(sd_w, sd_w)
        struct = Rw @ std_c
        fn = [str(j + 1) for j in range(m_)]
        b.table(T("Standardized Canonical Discriminant Function Coefficients", desc), ["", *fn],
                [[lb] + [f(x, 3) for x in row] for lb, row in zip(labs, std_c)])
        b.table(T("Structure Matrix", desc), ["", *fn], [[lb] + [f(x, 3) for x in row] for lb, row in zip(labs, struct)],
                ["Pooled within-groups correlations between discriminating variables and standardized canonical "
                 "discriminant functions."])
        if "RAW" in stx:
            b.table(T("Canonical Discriminant Function Coefficients", desc), ["", *fn],
                    [[lb] + [f(x, 3) for x in row] for lb, row in zip(labs, V)] + [["(Constant)"] + [f(-mu @ V[:, j], 3) for j in range(m_)]],
                    ["Unstandardized coefficients"])
        b.table(T("Functions at Group Centroids", desc), [ds.var_label(gv), *fn],
                [[gl[i]] + [f(x, 3) for x in row] for i, row in enumerate(cen)],
                ["Unstandardized canonical discriminant functions evaluated at group means"])
        priors = ng / n if prior_size else np.full(k, 1 / k)
        b.table(T("Prior Probabilities for Groups", desc), [ds.var_label(gv), "Prior", "Cases Used in Analysis"],
                [[gl[i], f(priors[i], 3), fi(ng[i])] for i in range(k)] + [["Total", f(priors.sum(), 3), fi(n)]])
        Swi = np.linalg.inv(Sw)
        cf = gm @ Swi
        c0 = -0.5 * np.einsum("ij,ij->i", cf, gm) + np.log(priors)
        if "COEFF" in stx:
            b.table(T("Classification Function Coefficients", desc), ["", *gl],
                    [[lb] + [f(x, 3) for x in cf[:, j]] for j, lb in enumerate(labs)] + [["(Constant)"] + [f(x, 3) for x in c0]],
                    ["Fisher's linear discriminant functions"])
        scores = X @ cf.T + c0
        pred = np.array(grp_vals)[np.argmax(scores, axis=1)]
        tab = np.array([[((yv == a_) & (pred == c_)).sum() for c_ in grp_vals] for a_ in grp_vals])
        rows = []
        for i in range(k):
            rows.append(["Original" if i == 0 else "", "Count" if i == 0 else "", gl[i]] + [fi(x) for x in tab[i]] + [fi(ng[i])])
        for i in range(k):
            rows.append(["", "%" if i == 0 else "", gl[i]] + [f(100 * x / ng[i], 1) for x in tab[i]] + ["100.0"])
        b.table(T("Classification Results(a)", desc), ["", "", ds.var_label(gv)] + [f"Predicted: {x}" for x in gl] + ["Total"],
                rows, [f"a. {100 * np.trace(tab) / n:.1f}% of original grouped cases correctly classified."], stub=3)
        if save:
            made = []
            if "CLASS" in save:
                full = pd.Series(np.nan, index=ds.df.index)
                _store(full, g, data.index, pred)
                made.append(_save_var(ds, "Dis_1", full, "Predicted Group for Analysis 1", "F8.0", "nominal"))
            if "SCORES" in save:
                fs = (X - mu) @ V
                for j in range(m_):
                    full = pd.Series(np.nan, index=ds.df.index)
                    _store(full, g, data.index, fs[:, j])
                    made.append(_save_var(ds, f"Dis{j + 1}_1", full, f"Discriminant Scores from Function {j + 1} for Analysis 1"))
            if "PROBS" in save:
                ex = np.exp(scores - scores.max(axis=1, keepdims=True))
                pr_ = ex / ex.sum(axis=1, keepdims=True)
                for i in range(k):
                    full = pd.Series(np.nan, index=ds.df.index)
                    _store(full, g, data.index, pr_[:, i])
                    made.append(_save_var(ds, f"Dis{i + 1}_2", full, f"Probabilities of Membership in Group {gl[i]} for Analysis 1"))
            b.text("Log", "Saved " + ", ".join(made))
            eng.changed()


# ================================================================ CURVEFIT
CURVE_MODELS = ["LINEAR", "LOGARITHMIC", "INVERSE", "QUADRATIC", "CUBIC", "COMPOUND", "POWER", "S", "GROWTH", "EXPONENTIAL"]


def curvefit(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    vt = first(d, "VARIABLES", "")
    tk = tokens(vt)
    ups = [t.upper() for t in tk]
    if "WITH" not in ups:
        raise SyntaxError_("CURVEFIT needs /VARIABLES=y WITH x")
    deps = eng.varlist(tk[:ups.index("WITH")], numeric=True)
    xv = eng.var(tk[ups.index("WITH") + 1])
    models = [m for m in CURVE_MODELS if m in _kw(d, "MODEL") or (m == "EXPONENTIAL" and "EXPONENTIAL" in _kw(d, "MODEL"))]
    models = models or ["LINEAR"]
    plot = "FIT" in _kw(d, "PLOT") or "PLOT" not in d
    for desc, g in ds.groups():
        for dep in deps:
            data = pd.concat({"y": ds.numeric(dep, g), "x": ds.numeric(xv, g)}, axis=1).dropna()
            x, y = data["x"].to_numpy(float), data["y"].to_numpy(float)
            n = len(x)
            rows, fits = [], []
            grid = np.linspace(x.min(), x.max(), 200) if n else np.array([])
            for m in models:
                xx, yy, ok = x, y, np.ones(n, bool)
                if m in ("LOGARITHMIC", "POWER"):
                    ok &= x > 0
                if m in ("INVERSE", "S"):
                    ok &= x != 0
                if m in ("COMPOUND", "POWER", "S", "GROWTH", "EXPONENTIAL"):
                    ok &= y > 0
                xx, yy = x[ok], y[ok]
                tx = {"LOGARITHMIC": np.log, "POWER": np.log, "INVERSE": lambda v: 1 / v, "S": lambda v: 1 / v}.get(m, lambda v: v)
                ty = np.log(yy) if m in ("COMPOUND", "POWER", "S", "GROWTH", "EXPONENTIAL") else yy
                deg = {"QUADRATIC": 2, "CUBIC": 3}.get(m, 1)
                Xd = np.column_stack([tx(xx) ** j for j in range(deg + 1)])
                if len(yy) <= deg + 1:
                    rows.append([m.title()] + [""] * 9)
                    continue
                bb, *_ = np.linalg.lstsq(Xd, ty, rcond=None)
                fit = Xd @ bb
                sse = ((ty - fit) ** 2).sum()
                sst = ((ty - ty.mean()) ** 2).sum()
                r2 = 1 - sse / sst if sst else float("nan")
                df1, df2 = deg, len(yy) - deg - 1
                F = (r2 / df1) / ((1 - r2) / df2) if r2 < 1 else float("inf")
                if m == "COMPOUND":
                    params = [safe_exp(bb[0]), safe_exp(bb[1])]
                elif m in ("POWER", "GROWTH", "S"):
                    params = [safe_exp(bb[0]) if m == "POWER" else bb[0], bb[1]]
                elif m == "EXPONENTIAL":
                    params = [safe_exp(bb[0]), bb[1]]
                else:
                    params = list(bb)
                rows.append([m.title(), f(r2, 3), f(F, 3), fi(df1), fi(df2), fp(st.f.sf(F, df1, df2))] +
                            [f(v, 3) for v in params] + [""] * (4 - len(params)))
                gx = grid[(grid > 0) if m in ("LOGARITHMIC", "POWER") else (grid != 0) if m in ("INVERSE", "S") else np.ones(len(grid), bool)]
                gy = np.column_stack([tx(gx) ** j for j in range(deg + 1)]) @ bb
                if m in ("COMPOUND", "POWER", "S", "GROWTH", "EXPONENTIAL"):
                    gy = np.exp(gy)
                fits.append({"name": m.title(), "x": gx.tolist(), "y": gy.tolist()})
            b.table(T(f"Model Summary and Parameter Estimates — {ds.var_label(dep)}", desc),
                    ["Equation", "R Square", "F", "df1", "df2", "Sig.", "Constant", "b1", "b2", "b3"], rows,
                    [f"The independent variable is {ds.var_label(xv)}.",
                     "Compound: y = b0·b1^x; Power: y = b0·x^b1; S: y = exp(b0 + b1/x); Growth: y = exp(b0 + b1·x); "
                     "Exponential: y = b0·exp(b1·x). R Square for these is on the log scale."])
            if plot and n:
                b.chart({"type": "lines", "points": [x.tolist(), y.tolist()], "series": fits,
                         "title": T(ds.var_label(dep), desc), "xlabel": ds.var_label(xv), "ylabel": ds.var_label(dep)})


# ================================================================ POWER
def _num_list(s):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", s)]


def _param(text, key):
    m = re.search(rf"\b{key}\s*=\s*([^A-Z_]*?)(?=\s+[A-Z_]+\s*=|$)", text, re.I)
    return _num_list(m.group(1)) if m else None


def _power_t(n1, n2, delta, sd, alpha, two, kind):
    if kind == "ONESAMPLE":
        df, ncp = n1 - 1, delta / sd * math.sqrt(n1)
    else:
        df, ncp = n1 + n2 - 2, delta / (sd * math.sqrt(1 / n1 + 1 / n2))
    if df < 1:
        return float("nan")
    if two:
        tc = st.t.ppf(1 - alpha / 2, df)
        return st.nct.sf(tc, df, ncp) + st.nct.cdf(-tc, df, ncp)
    tc = st.t.ppf(1 - alpha, df)
    return st.nct.sf(tc, df, abs(ncp))


def _solve_n(fn, target, lo=2, hi=10 ** 7):
    if fn(hi) < target:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if fn(mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def power(eng, rest, b):
    d = sub_dict(rest)
    head = " ".join(first(d, "").upper().split())
    par = " ".join(d.get("PARAMETERS", []))
    two = "DIRECTIONAL" not in par.upper() or "NONDIRECTIONAL" in par.upper()
    alpha = (_param(par, "SIGNIFICANCE") or [0.05])[0]
    pw = _param(par, "POWER")
    nn = _param(par, "N") or _param(par, "TOTAL_N")
    ratio = (_param(par, "NRATIO") or [1.0])[0]
    rows, hdr, note = [], [], []
    side = "2-sided" if two else "1-sided"
    if head.startswith("MEANS"):
        kind = head.split()[1] if len(head.split()) > 1 else "INDEPENDENT"
        means = _param(par, "MEAN") or []
        sd = _param(par, "SD") or [1.0]
        if kind == "ONESAMPLE":
            null = (_param(par, "NULL") or [0.0])[0]
            delta, s_ = means[0] - null, sd[0]
            fn = lambda n: _power_t(n, 0, delta, s_, alpha, two, "ONESAMPLE")  # noqa: E731
            label = f"Mean = {means[0]:g} vs null {null:g}, SD = {s_:g}"
        elif kind == "RELATED":
            if len(means) == 2:
                delta = means[0] - means[1]
            else:
                delta = means[0]
            if len(sd) == 2:
                r = (_param(par, "CORR") or [0.5])[0]
                s_ = math.sqrt(sd[0] ** 2 + sd[1] ** 2 - 2 * r * sd[0] * sd[1])
            else:
                s_ = sd[0]
            fn = lambda n: _power_t(n, 0, delta, s_, alpha, two, "ONESAMPLE")  # noqa: E731
            label = f"Mean difference = {delta:g}, SD of difference = {s_:.4g}"
        else:
            delta = means[0] - means[1]
            s_ = sd[0] if len(sd) == 1 else math.sqrt((sd[0] ** 2 + sd[1] ** 2) / 2)
            fn = lambda n: _power_t(n, max(2, round(n * ratio)), delta, s_, alpha, two, "INDEPENDENT")  # noqa: E731
            label = f"Means = {means[0]:g}, {means[1]:g}; pooled SD = {s_:.4g}; N2/N1 = {ratio:g}"
        hdr = ["Test", "N" if kind != "INDEPENDENT" else "N1", *(["N2"] if kind == "INDEPENDENT" else []),
               "Actual Power", "Test Assumptions: Power", "Effect Size (d)", "Sig."]
        es = delta / s_
        if pw:
            for p_ in pw:
                n = _solve_n(fn, p_)
                rows.append([f"{kind.title()} t-test ({side})", fi(n), *([fi(max(2, round(n * ratio)))] if kind == "INDEPENDENT" and n else [""] if kind == "INDEPENDENT" else []),
                             f(fn(n), 3) if n else "", f(p_, 3), f(es, 3), f(alpha, 3)])
        for n in (nn or []):
            n = int(n)
            rows.append([f"{kind.title()} t-test ({side})", fi(n), *([fi(max(2, round(n * ratio)))] if kind == "INDEPENDENT" else []),
                         f(fn(n), 3), "", f(es, 3), f(alpha, 3)])
        note = [label, "Power is computed from the noncentral t distribution."]
        title = f"Power Analysis Table — Means, {kind.title()}"
    elif head.startswith("ONEWAY"):
        gmeans = _param(par, "GROUP_MEANS") or _param(par, "MEAN") or []
        sd = (_param(par, "SD") or [1.0])[0]
        k = len(gmeans)
        if k < 2:
            raise SyntaxError_("POWER ONEWAY ANOVA needs GROUP_MEANS=m1 m2 ...")
        f2 = np.var(gmeans) / sd ** 2

        def fn(n):  # n per group
            df1, df2 = k - 1, k * n - k
            if df2 < 1:
                return float("nan")
            return st.ncf.sf(st.f.ppf(1 - alpha, df1, df2), df1, df2, f2 * k * n)
        hdr = ["Test", "N per group", "Total N", "Actual Power", "Test Assumptions: Power", "Effect Size (f)", "Sig."]
        for p_ in pw or []:
            n = _solve_n(fn, p_)
            rows.append(["One-way ANOVA", fi(n), fi(n * k) if n else "", f(fn(n), 3) if n else "", f(p_, 3), f(math.sqrt(f2), 3), f(alpha, 3)])
        for n in nn or []:
            n = int(n)
            rows.append(["One-way ANOVA", fi(n), fi(n * k), f(fn(n), 3), "", f(math.sqrt(f2), 3), f(alpha, 3)])
        title, note = "Power Analysis Table — One-way ANOVA", ["Group means: " + ", ".join(f"{m:g}" for m in gmeans) + f"; SD = {sd:g}"]
    elif head.startswith("PEARSON") or head.startswith("SPEARMAN") or head.startswith("PARTIALCORR"):
        rho = (_param(par, "CORR") or _param(par, "ALTERNATIVE") or [0.3])[0]
        r0 = (_param(par, "NULL") or [0.0])[0]
        kpart = int((_param(par, "PARTIAL") or [0])[0])
        zz = abs(math.atanh(rho) - math.atanh(r0))
        adj = 1.0 if not head.startswith("SPEARMAN") else 1.06  # Bonett-Wright approximate variance inflation

        def fn(n):
            if n - 3 - kpart <= 0:
                return float("nan")
            se = math.sqrt(adj / (n - 3 - kpart))
            zc = st.norm.ppf(1 - alpha / 2) if two else st.norm.ppf(1 - alpha)
            return st.norm.sf(zc - zz / se) + (st.norm.cdf(-zc - zz / se) if two else 0)
        hdr = ["Test", "N", "Actual Power", "Test Assumptions: Power", "Correlation", "Null", "Sig."]
        for p_ in pw or []:
            n = _solve_n(fn, p_, lo=4 + kpart)
            rows.append([f"{head.split()[0].title()} correlation ({side})", fi(n), f(fn(n), 3) if n else "", f(p_, 3), f(rho, 3), f(r0, 3), f(alpha, 3)])
        for n in nn or []:
            rows.append([f"{head.split()[0].title()} correlation ({side})", fi(n), f(fn(int(n)), 3), "", f(rho, 3), f(r0, 3), f(alpha, 3)])
        title, note = "Power Analysis Table — Correlation", ["Based on Fisher's z transformation."]
    elif head.startswith("PROPORTIONS"):
        kind = head.split()[1] if len(head.split()) > 1 else "INDEPENDENT"
        props = _param(par, "PROP") or []
        zc = st.norm.ppf(1 - alpha / 2) if two else st.norm.ppf(1 - alpha)
        if kind == "ONESAMPLE":
            p0 = (_param(par, "NULL") or [0.5])[0]
            p1 = props[0]

            def fn(n):
                se0, se1 = math.sqrt(p0 * (1 - p0) / n), math.sqrt(p1 * (1 - p1) / n)
                dd = abs(p1 - p0)
                return st.norm.sf((zc * se0 - dd) / se1) + (st.norm.cdf((-zc * se0 - dd) / se1) if two else 0)
            label = f"Proportion = {p1:g} vs null {p0:g}"
        else:
            p1, p2 = props[0], props[1]

            def fn(n):
                n2 = max(1, round(n * ratio))
                pb = (n * p1 + n2 * p2) / (n + n2)
                se0 = math.sqrt(pb * (1 - pb) * (1 / n + 1 / n2))
                se1 = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n2)
                dd = abs(p1 - p2)
                return st.norm.sf((zc * se0 - dd) / se1) + (st.norm.cdf((-zc * se0 - dd) / se1) if two else 0)
            label = f"Proportions = {p1:g}, {p2:g}; N2/N1 = {ratio:g}"
        hdr = ["Test", "N" if kind == "ONESAMPLE" else "N1", *(["N2"] if kind != "ONESAMPLE" else []), "Actual Power",
               "Test Assumptions: Power", "Sig."]
        for p_ in pw or []:
            n = _solve_n(fn, p_, lo=2)
            rows.append([f"{kind.title()} proportions ({side})", fi(n), *([fi(max(1, round(n * ratio))) if n else ""] if kind != "ONESAMPLE" else []),
                         f(fn(n), 3) if n else "", f(p_, 3), f(alpha, 3)])
        for n in nn or []:
            n = int(n)
            rows.append([f"{kind.title()} proportions ({side})", fi(n), *([fi(max(1, round(n * ratio)))] if kind != "ONESAMPLE" else []),
                         f(fn(n), 3), "", f(alpha, 3)])
        title, note = f"Power Analysis Table — Proportions, {kind.title()}", [label, "Normal approximation (pooled variance under the null)."]
    else:
        raise SyntaxError_("POWER supports MEANS ONESAMPLE|INDEPENDENT|RELATED, ONEWAY ANOVA, PEARSON|SPEARMAN|PARTIALCORR ONESAMPLE, PROPORTIONS ONESAMPLE|INDEPENDENT")
    if not rows:
        raise SyntaxError_("Give POWER=… (to solve for N) or N=… (to compute power) in /PARAMETERS")
    b.table(title, hdr, rows, note)


# ================================================================ extra NPAR TESTS
def npar_extra(eng, ds, name, body, b):
    if name == "BINOMIAL":
        m = re.match(r"^\(\s*([\d.]+)\s*\)\s*(.*)$", body.strip(), re.S)
        p0, body = (float(m.group(1)), m.group(2)) if m else (0.5, body)
        names = eng.varlist(body)
        for desc, g in ds.groups():
            rows = []
            for v in names:
                x = ds.clean(v, g).dropna()
                lv = sorted(x.unique())
                if len(lv) > 2:
                    cut = float(np.median(x))
                    grp = [(f"<= {cut:g}", (x <= cut).sum()), (f"> {cut:g}", (x > cut).sum())]
                else:
                    grp = [(ds.value_label(v, l), (x == l).sum()) for l in lv]
                if len(grp) < 2:
                    continue
                n = len(x)
                k1 = int(grp[0][1])
                p = st.binomtest(k1, n, p0).pvalue if p0 == 0.5 else st.binomtest(k1, n, p0, alternative="less" if k1 / n < p0 else "greater").pvalue
                rows += [[ds.var_label(v), "Group 1", str(grp[0][0]), fi(k1), f(k1 / n, 2), f(p0, 2), fp(p)],
                         ["", "Group 2", str(grp[1][0]), fi(grp[1][1]), f(grp[1][1] / n, 2), "", ""],
                         ["", "Total", "", fi(n), "1.00", "", ""]]
            b.table(T("Binomial Test", desc), ["", "", "Category", "N", "Observed Prop.", "Test Prop.",
                                               "Exact Sig. (2-tailed)" if p0 == 0.5 else "Exact Sig. (1-tailed)"], rows, stub=2)
    elif name == "RUNS":
        m = re.match(r"^\(\s*(\w+|[\d.\-]+)\s*\)\s*(.*)$", body.strip(), re.S)
        cutk, body = (m.group(1).upper(), m.group(2)) if m else ("MEDIAN", body)
        names = eng.varlist(body, numeric=True)
        for desc, g in ds.groups():
            cols = []
            for v in names:
                x = ds.numeric(v, g).dropna().to_numpy()
                if not len(x):
                    cols.append(["", "0", "0", "0", "0", "", ""])
                    continue
                cut = {"MEDIAN": np.median(x), "MEAN": x.mean(), "MODE": pd.Series(x).mode().iloc[0]}.get(cutk) if cutk in ("MEDIAN", "MEAN", "MODE") else float(cutk)
                s = x >= cut
                n1, n2 = int((~s).sum()), int(s.sum())
                runs = 1 + int((s[1:] != s[:-1]).sum())
                n = n1 + n2
                mu = 2 * n1 * n2 / n + 1
                var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1)) if n > 1 else float("nan")
                zz = (runs - mu) / math.sqrt(var) if var and var > 0 else float("nan")
                if n < 50 and not math.isnan(zz):
                    zz = (runs - mu + (0.5 if runs < mu else -0.5 if runs > mu else 0)) / math.sqrt(var)
                cols.append([f(cut, 3), fi(n1), fi(n2), fi(n), fi(runs), f(zz, 3), fp(2 * st.norm.sf(abs(zz)))])
            lab_ = ["Test Value(a)", "Cases < Test Value", "Cases >= Test Value", "Total Cases", "Number of Runs", "Z",
                    "Asymp. Sig. (2-tailed)"]
            b.table(T("Runs Test", desc), [""] + [ds.var_label(v) for v in names],
                    [[lab_[i]] + [c[i] for c in cols] for i in range(len(lab_))], [f"a. {cutk.title()}"])
    elif name in ("MCNEMAR", "SIGN"):
        from .stats import _pairs
        for desc, g in ds.groups():
            rows = []
            for a_, c_ in _pairs(eng, body):
                if name == "SIGN":
                    x, y = ds.numeric(a_, g), ds.numeric(c_, g)
                    ok = x.notna() & y.notna()
                    dlt = (y - x)[ok]
                    neg, posn, ties = int((dlt < 0).sum()), int((dlt > 0).sum()), int((dlt == 0).sum())
                    n = neg + posn
                    if n <= 25:
                        p = st.binomtest(min(neg, posn), n, 0.5).pvalue if n else 1.0
                        zs = ""
                    else:
                        zz = (max(neg, posn) - 0.5 - n / 2) / (math.sqrt(n) / 2)
                        zz = -abs(zz)
                        p = 2 * st.norm.cdf(zz)
                        zs = f(zz, 3)
                    rows.append([f"{ds.var_label(c_)} - {ds.var_label(a_)}", fi(neg), fi(posn), fi(ties), zs, fp(p)])
                else:
                    x, y = ds.clean(a_, g), ds.clean(c_, g)
                    ok = x.notna() & y.notna()
                    lv = sorted(set(x[ok]) | set(y[ok]))
                    if len(lv) != 2:
                        rows.append([f"{ds.var_label(a_)} & {ds.var_label(c_)}", "", "", "", "", "McNemar needs dichotomous variables"])
                        continue
                    n12 = int(((x == lv[0]) & (y == lv[1]) & ok).sum())
                    n21 = int(((x == lv[1]) & (y == lv[0]) & ok).sum())
                    n11 = int(((x == lv[0]) & (y == lv[0]) & ok).sum())
                    n22 = int(((x == lv[1]) & (y == lv[1]) & ok).sum())
                    if n12 + n21 <= 25:
                        p = st.binomtest(n12, n12 + n21, 0.5).pvalue if n12 + n21 else 1.0
                        cs = ""
                    else:
                        chi = (abs(n12 - n21) - 1) ** 2 / (n12 + n21)
                        p = st.chi2.sf(chi, 1)
                        cs = f(chi, 3)
                    rows.append([f"{ds.var_label(a_)} & {ds.var_label(c_)}", fi(n11 + n12 + n21 + n22),
                                 f"{n11} / {n12} / {n21} / {n22}", "", cs, fp(p)])
            if name == "SIGN":
                b.table(T("Sign Test", desc), ["Pair", "Negative Differences", "Positive Differences", "Ties", "Z",
                                               "Sig. (2-tailed)(a)"], rows,
                        ["a. Exact binomial significance when 25 or fewer non-tied pairs; otherwise normal approximation with continuity correction."])
            else:
                b.table(T("McNemar Test", desc), ["Pair", "N", "Cells (00 / 01 / 10 / 11)", "", "Chi-Square(a)", "Sig."], rows,
                        ["a. Exact binomial significance when 25 or fewer discordant pairs; otherwise continuity-corrected chi-square."])
    elif name in ("COCHRAN", "KENDALL"):
        names = eng.varlist(body)
        for desc, g in ds.groups():
            data = pd.concat({v: ds.numeric(v, g) for v in names}, axis=1).dropna()
            n, k = data.shape
            if n < 2 or k < 2:
                continue
            if name == "COCHRAN":
                vals = sorted(pd.unique(data.to_numpy().ravel()))
                if len(vals) > 2:
                    b.text("Cochran Test", "Cochran's Q needs dichotomous variables.")
                    continue
                X = (data.to_numpy() == vals[-1]).astype(float)
                Cj, Ri = X.sum(axis=0), X.sum(axis=1)
                N = X.sum()
                den = k * N - (Ri ** 2).sum()
                Q = (k - 1) * (k * (Cj ** 2).sum() - N * N) / den if den else float("nan")
                b.table(T("Test Statistics — Cochran's Q", desc), ["", "Value"],
                        [["N", fi(n)], ["Cochran's Q", f(Q, 3)], ["df", fi(k - 1)], ["Asymp. Sig.", fp(st.chi2.sf(Q, k - 1))]],
                        [f"{ds.value_label(names[0], vals[-1])} is treated as a success."])
            else:
                Rk = data.rank(axis=1).to_numpy()
                Rj = Rk.sum(axis=0)
                S = ((Rj - Rj.mean()) ** 2).sum()
                tcorr = sum(((cnt ** 3 - cnt).sum()) for cnt in (pd.Series(r).value_counts().to_numpy() for r in data.to_numpy()))
                Wk = 12 * S / (n * n * (k ** 3 - k) - n * tcorr)
                chi = n * (k - 1) * Wk
                b.table(T("Test Statistics — Kendall's W", desc), ["", "Value"],
                        [["N", fi(n)], ["Kendall's W(a)", f(Wk, 3)], ["Chi-Square", f(chi, 3)], ["df", fi(k - 1)],
                         ["Asymp. Sig.", fp(st.chi2.sf(chi, k - 1))]], ["a. Kendall's Coefficient of Concordance"])
                b.table(T("Ranks", desc), ["", "Mean Rank"], [[ds.var_label(v), f(r, 2)] for v, r in zip(names, Rj / n)])
    elif name == "MEDIAN":
        m = re.match(r"^\(\s*([\d.\-]+)\s*\)\s*(.*)$", body.strip(), re.S)
        fixed, body = (float(m.group(1)), m.group(2)) if m else (None, body)
        left, right = split_by(body)
        deps = eng.varlist(left, numeric=True)
        gvar, rng = group_spec(eng, " ".join(right))
        for desc, g in ds.groups():
            gv = ds.clean(gvar, g)
            for dep in deps:
                x = ds.numeric(dep, g)
                ok = x.notna() & gv.notna()
                if rng and len(rng) == 2:
                    ok &= pd.to_numeric(gv, errors="coerce").between(*rng)
                med = fixed if fixed is not None else float(np.median(x[ok]))
                lv = levels(ds, gvar, g[ok])
                tab = np.array([[((x > med) & (gv == l) & ok).sum() for l in lv], [((x <= med) & (gv == l) & ok).sum() for l in lv]])
                if tab.shape[1] < 2:
                    continue
                if not tab.sum(axis=1).all():  # e.g. most cases share the highest value
                    b.text(T(f"Median Test — {ds.var_label(dep)}", desc),
                           f"Not computed: no cases lie above the median ({f(med, 3)}), so there is nothing to compare.")
                    continue
                chi, p, df, _ = st.chi2_contingency(tab, correction=tab.shape[1] == 2)
                b.table(T(f"Median Test — {ds.var_label(dep)}", desc), ["", *[ds.value_label(gvar, l) for l in lv]],
                        [["> Median", *[fi(v) for v in tab[0]]], ["<= Median", *[fi(v) for v in tab[1]]]])
                b.table(T("Test Statistics", desc), ["", ds.var_label(dep)],
                        [["N", fi(ok.sum())], ["Median", f(med, 3)], ["Chi-Square", f(chi, 3)], ["df", fi(df)],
                         ["Asymp. Sig.", fp(p)]])


# ================================================================ RMV / CREATE transforms
def rmv(eng, rest, b):
    """RMV new=SMEAN(x) / MEAN(x,2) / MEDIAN(x,2) / LINT(x) / TREND(x)"""
    ds = eng.ds
    made = []
    for spec in re.split(r"/", rest):
        m = re.match(r"^\s*(\S+)\s*=\s*(\w+)\s*\(\s*([^,\s)]+)\s*(?:,\s*(\w+))?\s*\)\s*$", spec.strip())
        if not m:
            if spec.strip():
                raise SyntaxError_(f"Cannot parse RMV spec: {spec.strip()}")
            continue
        new, fn, src, span = m.group(1), m.group(2).upper(), eng.var(m.group(3)), m.group(4)
        x = ds.numeric(src)
        out = x.copy()
        miss = x.isna()
        if fn == "SMEAN":
            out[miss] = x.mean()
        elif fn in ("MEAN", "MEDIAN"):
            k = int(span) if span and span.upper() != "ALL" else None
            arr = x.to_numpy()
            for i in np.where(miss.to_numpy())[0]:
                if k is None:
                    vals = arr[~np.isnan(arr)]
                else:
                    before = arr[:i][~np.isnan(arr[:i])][-k:]
                    after = arr[i + 1:][~np.isnan(arr[i + 1:])][:k]
                    if len(before) < k or len(after) < k:
                        continue
                    vals = np.concatenate([before, after])
                out.iloc[i] = vals.mean() if fn == "MEAN" else np.median(vals)
        elif fn == "LINT":
            out = x.interpolate(method="linear", limit_area="inside")
        elif fn == "TREND":
            idx = np.arange(1, len(x) + 1)
            okm = ~miss.to_numpy()
            bb = np.polyfit(idx[okm], x.to_numpy()[okm], 1)
            out[miss] = np.polyval(bb, idx[miss.to_numpy()])
        else:
            raise SyntaxError_(f"Unknown RMV function {fn}")
        from .data import Var
        if ds.find(new):
            raise SyntaxError_(f"Variable {new} already exists")
        ds.add_var(new, out, Var(new, "numeric", ds.vars[src].format, f"{fn}({src}" + (f",{span})" if span else ")"),
                                 measure="scale"))
        made.append([new, fi(int((miss & out.notna()).sum())), fi(int(out.notna().idxmax()) + 1 if out.notna().any() else 0),
                     fi(int(out.notna().sum())), f"{fn}({src}" + (f",{span})" if span else ")")])
    b.table("Result Variables", ["Result Variable", "N of Replaced Missing Values", "Case Number of Non-Missing Values First",
                                 "N of Valid Cases", "Creating Function"], made)
    eng.changed()


def create(eng, rest, b):
    """CREATE new=DIFF(x,1) / LAG(x,1) / LEAD(x,1) / CSUM(x) / MA(x,3) / PMA(x,3) / RMED(x,3) / SDIFF(x,1,12)"""
    ds = eng.ds
    made = []
    for spec in re.split(r"/", rest):
        m = re.match(r"^\s*(\S+)\s*=\s*(\w+)\s*\(\s*([^,\s)]+)\s*((?:,\s*\d+\s*)*)\)\s*$", spec.strip())
        if not m:
            if spec.strip():
                raise SyntaxError_(f"Cannot parse CREATE spec: {spec.strip()}")
            continue
        new, fn, src = m.group(1), m.group(2).upper(), eng.var(m.group(3))
        args = [int(a) for a in re.findall(r"\d+", m.group(4) or "")]
        x = ds.numeric(src)
        a0 = args[0] if args else 1
        if fn == "DIFF":
            out = x.copy()
            for _ in range(a0):
                out = out.diff()
        elif fn == "SDIFF":
            per = args[1] if len(args) > 1 else 12
            out = x.copy()
            for _ in range(a0):
                out = out.diff(per)
        elif fn == "LAG":
            out = x.shift(a0)
        elif fn == "LEAD":
            out = x.shift(-a0)
        elif fn == "CSUM":
            out = x.cumsum()
        elif fn == "MA":
            out = x.rolling(a0, center=True).mean()
        elif fn == "PMA":
            out = x.shift(1).rolling(a0).mean()
        elif fn == "RMED":
            out = x.rolling(a0, center=True).median()
        else:
            raise SyntaxError_(f"Unknown CREATE function {fn}")
        from .data import Var
        if ds.find(new):
            raise SyntaxError_(f"Variable {new} already exists")
        ds.add_var(new, out, Var(new, "numeric", "F11.3", f"{fn}({src}" + (f",{','.join(map(str, args))})" if args else ")"),
                                 measure="scale"))
        made.append([new, fi(int(out.isna().sum())), fi(int(out.notna().sum())), f"{fn}({src}" + (f",{','.join(map(str, args))})" if args else ")")])
    b.table("Created Series", ["Series Name", "N of Missing Values", "N of Valid Cases", "Creating Function"], made)
    eng.changed()
