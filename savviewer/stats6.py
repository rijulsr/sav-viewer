"""Batch 4 (part 2) of the IBM SPSS Statistics Algorithms guide:
HILOGLINEAR (hierarchical loglinear models by iterative proportional fitting, K-way tests, partial
associations, backward elimination), GENLOG (Poisson and multinomial loglinear and logit models),
CORRESPONDENCE (simple correspondence analysis) and CTABLES (custom tables, a practical subset)."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import T, f, fi, fp, pct
from .stats2 import _kw
from .syntax import SyntaxError_, sub_dict


def _body(d, key):
    return " ".join(d.get(key, []))


def _ranged_vars(eng, text):
    """'a(1 3) b c(1,2)' -> [(var, (lo, hi) or None)]; a range applies to every preceding var without one."""
    out, pend = [], []
    for m in re.finditer(r"([^\s(),]+)\s*(\(\s*([-\d.]+)\s*[, ]\s*([-\d.]+)\s*\))?", text):
        name = m.group(1)
        if name.upper() in ("BY", "WITH"):
            continue
        pend.append(eng.var(name))
        if m.group(2):
            rng = (float(m.group(3)), float(m.group(4)))
            out += [(v, rng) for v in pend]
            pend = []
    out += [(v, None) for v in pend]
    return out


def _cell_table(ds, g, vars_, cw=None):
    """Observed counts over the full cross-classification of vars_ (levels from the data or the ranges)."""
    cols = {}
    for v, rng in vars_:
        x = ds.numeric(v, g) if rng else ds.clean(v, g)
        cols[v] = x
    dat = pd.concat(cols, axis=1).dropna()
    levs = []
    for v, rng in vars_:
        if rng:
            dat = dat[dat[v].between(*rng)]
            lv = [x for x in np.arange(math.ceil(rng[0]), math.floor(rng[1]) + 1)]
            dat = dat[dat[v].isin(lv)]
        else:
            lv = sorted(dat[v].unique())
        levs.append(lv)
    shape = tuple(len(l) for l in levs)
    n = np.zeros(shape)
    idx = tuple(pd.Categorical(dat[v], categories=lv).codes for (v, _), lv in zip(vars_, levs))
    np.add.at(n, idx, 1.0)
    w = None
    if cw:
        w = np.zeros(shape)
        cwv = ds.numeric(cw, g).reindex(dat.index).fillna(0).to_numpy()
        seen = np.zeros(shape, bool)
        for k in range(len(dat)):
            ii = tuple(c[k] for c in idx)
            if not seen[ii]:
                w[ii] = cwv[k]
                seen[ii] = True
        w[~seen] = 1.0
    return n, levs, w


# ================================================================ HILOGLINEAR
def _ipf(n, terms, w=None, maxit=200, tol=1e-8):
    m = np.ones_like(n) if w is None else np.where(w > 0, 1.0, 0.0) * (w if w is not None else 1)
    if not terms:
        tot = n.sum()
        cells = (m > 0).sum()
        return np.where(m > 0, tot / cells, 0.0), 1
    for it in range(1, maxit + 1):
        old = m.copy()
        for t in terms:
            other = tuple(i for i in range(n.ndim) if i not in t)
            obs = n.sum(axis=other, keepdims=True)
            fit = m.sum(axis=other, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                m = m * np.where(fit > 0, obs / fit, 0.0)
        if np.max(np.abs(m - old)) < tol:
            return m, it
    return m, maxit


def _closure(terms):
    out = set()
    for t in terms:
        for k in range(1, len(t) + 1):
            out.update(itertools.combinations(sorted(t), k))
    return out


def _npar(terms, shape):
    return 1 + sum(int(np.prod([shape[i] - 1 for i in t])) for t in _closure(terms))


def _gof(n, m):
    ok = m > 0
    pear = float(np.sum((n[ok] - m[ok]) ** 2 / m[ok]))
    pos = ok & (n > 0)
    lr = float(2 * np.sum(n[pos] * np.log(n[pos] / m[pos])))
    return lr, pear


def _maximal(terms):
    terms = [tuple(sorted(t)) for t in terms]
    return [t for t in terms if not any(set(t) < set(u) for u in terms)]


def _parse_design(eng, text, names):
    terms = []
    for part in re.split(r"\s+", re.sub(r"\s*\*\s*", "*", text.strip())):
        if not part:
            continue
        vs = [eng.var(x) for x in part.split("*")]
        terms.append(tuple(sorted(names.index(v) for v in vs)))
    return _maximal(terms)


def _effect_params(n, delta, shape):
    """Saturated-model lambda estimates with deviation (sum-to-zero) coding and their SEs."""
    q = len(shape)
    logn = np.log(n + delta).ravel()
    cells = list(itertools.product(*[range(s) for s in shape]))
    cols, labels = [np.ones(len(cells))], [("Constant",)]
    for k in range(1, q + 1):
        for t in itertools.combinations(range(q), k):
            for lv in itertools.product(*[range(shape[i] - 1) for i in t]):
                col = np.ones(len(cells))
                for (i, l) in zip(t, lv):
                    c = np.array([1.0 if cell[i] == l else (-1.0 if cell[i] == shape[i] - 1 else 0.0) for cell in cells])
                    col = col * c
                cols.append(col)
                labels.append((t, lv))
    X = np.column_stack(cols)
    Xi = np.linalg.inv(X)
    lam = Xi @ logn
    var = (Xi ** 2) @ (1 / (n + delta).ravel())
    return lam, np.sqrt(var), labels


def hiloglinear(eng, rest, b):
    ds = eng.ds
    head, _, tail = rest.partition("/")
    vars_ = _ranged_vars(eng, head)
    if len(vars_) < 2:
        raise SyntaxError_("HILOGLINEAR needs at least two variables, e.g. a(1 2) b(1 3)")
    names = [v for v, _ in vars_]
    d = sub_dict("/" + tail) if tail else {}
    crit = _body(d, "CRITERIA")
    m_ = re.search(r"DELTA\s*\(\s*([\d.]+)", crit, re.I)
    delta = float(m_.group(1)) if m_ else 0.5
    m_ = re.search(r"\bP\s*\(\s*([\d.]+)", crit, re.I)
    pcrit = float(m_.group(1)) if m_ else 0.05
    m_ = re.search(r"MAXSTEPS\s*\(\s*(\d+)", crit, re.I)
    maxsteps = int(m_.group(1)) if m_ else 10
    backward = "BACKWARD" in _kw(d, "METHOD")
    prints = _kw(d, "PRINT") or {"FREQ", "RESID", "ESTIM", "ASSOCIATION"}
    if "ALL" in prints:
        prints = {"FREQ", "RESID", "ESTIM", "ASSOCIATION"}
    cw = eng.var(_body(d, "CWEIGHT")) if "CWEIGHT" in d else None
    q = len(names)
    sat = [tuple(range(q))]
    design = _parse_design(eng, _body(d, "DESIGN"), names) if _body(d, "DESIGN").strip() else sat
    labs = [ds.var_label(v) for v in names]

    def tname(t):
        return "*".join(labs[i] for i in t)
    for desc, g in ds.groups():
        n, levs, w = _cell_table(ds, g, vars_, cw)
        shape = n.shape
        N = n.sum()
        if N == 0:
            continue
        full_sat = set(_closure(sat))

        def is_sat(terms):
            return set(_closure(terms)) == full_sat

        def fit(terms):
            obs = n + delta if is_sat(terms) else n
            mm, it = _ipf(obs, terms, w)
            lr, pe = _gof(obs, mm)
            df = int(np.prod(shape)) - _npar(terms, shape)
            return mm, lr, pe, df, it
        saturated = is_sat(design)
        # K-way tests (as SPSS: based on the observed table)
        rows_h, rows_k = [], []
        kres = []
        for k in range(1, q + 1):
            lower = [t for t in itertools.combinations(range(q), k - 1)] if k > 1 else []
            mm, _ = _ipf(n, lower, w)
            lr, pe = _gof(n, mm)
            df = int(np.prod(shape)) - _npar(lower, shape) if k > 1 else int(np.prod(shape)) - 1
            kres.append((k, df, lr, pe))
        for i, (k, df, lr, pe) in enumerate(kres):
            rows_h.append([fi(k), fi(df), f(lr, 3), fp(st.chi2.sf(lr, df)), f(pe, 3), fp(st.chi2.sf(pe, df))])
            nxt = kres[i + 1] if i + 1 < len(kres) else (q + 1, 0, 0.0, 0.0)
            dk, lk, pk = df - nxt[1], lr - nxt[2], pe - nxt[3]
            rows_k.append([fi(k), fi(dk), f(lk, 3), fp(st.chi2.sf(lk, dk)), f(pk, 3), fp(st.chi2.sf(pk, dk))])
        b.table(T("K-Way and Higher-Order Effects", desc), ["", "K", "df", "Likelihood Ratio Chi-Square", "Sig.",
                                                             "Pearson Chi-Square", "Sig."],
                [["K-way and Higher Order Effects"] + r if j == 0 else [""] + r for j, r in enumerate(rows_h)] +
                [["K-way Effects"] + r if j == 0 else [""] + r for j, r in enumerate(rows_k)],
                footnotes=["K-way and higher: tests that K-way and higher order effects are zero.",
                           "K-way effects: tests that K-way effects are zero."], stub=2)
        if "ASSOCIATION" in prints and q > 2:
            rows = []
            for k in range(1, q):
                allk = list(itertools.combinations(range(q), k))
                base_m, _ = _ipf(n, allk, w)
                base_lr, _ = _gof(n, base_m)
                for t in allk:
                    others = [u for u in allk if u != t] + [u for u in itertools.combinations(range(q), k - 1) if set(u) <= set(t)] if k > 1 else [u for u in allk if u != t]
                    mm, it = _ipf(n, _maximal(others) if others else [], w)
                    lr, _ = _gof(n, mm)
                    dfp = int(np.prod([shape[i] - 1 for i in t]))
                    pc = lr - base_lr
                    rows.append([tname(t), fi(dfp), f(pc, 3), fp(st.chi2.sf(pc, dfp)), fi(it)])
            b.table(T("Partial Associations", desc), ["Effect", "df", "Partial Chi-Square", "Sig.", "Number of Iterations"], rows)
        if "ESTIM" in prints and saturated:
            lam, se, labels = _effect_params(n, delta, shape)
            z = st.norm.ppf(0.975)
            rows = []
            for j, lab in enumerate(labels):
                if lab == ("Constant",):
                    continue
                t, lv = lab
                par = ", ".join(f"{ds.value_label(names[i], levs[i][l])}" for i, l in zip(t, lv))
                zz = lam[j] / se[j]
                rows.append([tname(t), par, f(lam[j], 3), f(se[j], 3), f(zz, 3), fp(2 * st.norm.sf(abs(zz))),
                             f(lam[j] - z * se[j], 3), f(lam[j] + z * se[j], 3)])
            b.table(T("Parameter Estimates (saturated model)", desc), ["Effect", "Parameter", "Estimate", "Std. Error", "Z",
                                                                       "Sig.", "95% CI Lower", "95% CI Upper"], rows,
                    footnotes=[f"Deviation coding; the last category of each variable is redundant. Delta = {delta:g} added to every cell."], stub=2)
        # backward elimination
        terms = list(design)
        steps = []
        if backward:
            for step in range(maxsteps):
                mm, lr0, pe0, df0, _ = fit(terms)
                cands = []
                for t in terms:
                    if len(t) == 0:
                        continue
                    red = [u for u in terms if u != t] + [u for u in itertools.combinations(t, len(t) - 1) if len(u)]
                    red = _maximal(red)
                    _, lr2, _, df2, _ = fit(red)
                    dchi, ddf = max(lr2 - (0.0 if is_sat(terms) else lr0), 0.0), df2 - df0
                    pv = st.chi2.sf(dchi, ddf) if ddf > 0 else 1.0
                    cands.append((pv, t, red, dchi, ddf))
                if not cands:
                    break
                pv, t, red, dchi, ddf = max(cands, key=lambda c: (c[0], -len(c[1])))
                steps.append([fi(step + 1), " ".join("*".join(labs[i] for i in u) for u in terms), tname(t),
                              f(dchi, 3), fi(ddf), fp(pv), "deleted" if pv > pcrit else "kept (stop)"])
                if pv <= pcrit:
                    break
                terms = red
            b.table(T("Step Summary (backward elimination)", desc), ["Step", "Generating class", "Effect tested",
                                                                     "Chi-Square change", "df", "Sig.", "Decision"], steps,
                    footnotes=[f"An effect is deleted when its significance exceeds {pcrit:g}."])
        mm, lr, pe, df, it = fit(terms)
        saturated = is_sat(terms)
        b.table(T("Goodness-of-Fit Tests", desc), ["", "Chi-Square", "df", "Sig."],
                [["Likelihood Ratio", f(lr, 3), fi(df), fp(st.chi2.sf(lr, df)) if df > 0 else "."],
                 ["Pearson", f(pe, 3), fi(df), fp(st.chi2.sf(pe, df)) if df > 0 else "."]],
                footnotes=[f"Generating class: {' '.join(tname(t) for t in terms)}",
                           f"IPF converged in {it} iteration(s)." + (f" Delta = {delta:g} added to every cell (saturated model)." if saturated else "")])
        if "FREQ" in prints or "RESID" in prints:
            rows = []
            obs = n + delta if saturated else n
            for ii in itertools.product(*[range(s) for s in shape]):
                o, e = obs[ii], mm[ii]
                rows.append([ds.value_label(names[k], levs[k][ii[k]]) for k in range(q)] +
                            [f(o, 1), f(e, 3), f(o - e, 3), f((o - e) / math.sqrt(e), 3) if e > 0 else ""])
            b.table(T("Cell Counts and Residuals", desc), labs + ["Observed", "Expected", "Residual", "Std. Residual"],
                    rows[:1000], stub=q)


# ================================================================ GENLOG (Poisson)
def genlog(eng, rest, b):
    """GENLOG: Poisson loglinear, multinomial loglinear (total fixed) and multinomial logit models
    (GENLOG deps BY factors). The multinomial models are fitted as Poisson models that include the
    fixed margins (constant, plus every term of the explanatory factors for logit models), which
    gives the multinomial maximum-likelihood estimates and covariance for the other parameters."""
    from .stats3 import _ind_design, _labels
    ds = eng.ds
    head, _, tail = rest.partition("/")
    hv = re.split(r"\bWITH\b", head, maxsplit=1, flags=re.I)[0]
    vars_ = _ranged_vars(eng, hv)
    names = [v for v, _ in vars_]
    parts = re.split(r"\bBY\b", hv, maxsplit=1, flags=re.I)
    indeps = [v for v, _ in _ranged_vars(eng, parts[1])] if len(parts) > 1 else []
    deps = [v for v in names if v not in indeps]
    d = sub_dict("/" + tail) if tail else {}
    cs = eng.var(_body(d, "CSTRUCTURE")) if "CSTRUCTURE" in d else None
    m_ = re.search(r"DELTA\s*\(\s*([\d.]+)", _body(d, "CRITERIA"), re.I)
    delta = float(m_.group(1)) if m_ else 0.5
    logit = bool(indeps)
    multi = logit or "MULTINOMIAL" in _kw(d, "MODEL")
    if logit and not deps:
        raise SyntaxError_("GENLOG logit model: name the dependent (response) variable(s) before BY.")
    design_txt = _body(d, "DESIGN")
    terms = []
    if design_txt.strip():
        for part in re.split(r"\s+", re.sub(r"\s*\*\s*", "*", design_txt.replace(",", " ").strip())):
            if part:
                terms.append(tuple(eng.var(x) for x in part.split("*")))
    elif logit:
        terms = [tuple(t) for k in range(1, len(names) + 1) for t in itertools.combinations(names, k)
                 if any(v in deps for v in t)]
    else:
        terms = [tuple(t) for k in range(1, len(names) + 1) for t in itertools.combinations(names, k)]
    fixed = [tuple(t) for k in range(1, len(indeps) + 1) for t in itertools.combinations(indeps, k)] if logit else []
    fixed_keys = {tuple(sorted(t)) for t in fixed}
    terms = [t for t in terms if tuple(sorted(t)) not in fixed_keys]
    all_terms = fixed + terms
    prints = _kw(d, "PRINT") or {"FREQ", "RESID", "ESTIM"}
    labs = {v: ds.var_label(v) for v in names}
    model_name = "Multinomial Logit" if logit else ("Multinomial" if multi else "Poisson")
    for desc, g in ds.groups():
        n, levs, w = _cell_table(ds, g, vars_, cs)
        cells = list(itertools.product(*[range(s) for s in n.shape]))
        cdf = pd.DataFrame({v: [levs[k][c[k]] for c in cells] for k, v in enumerate(names)})
        y = np.array([n[c] for c in cells], float)
        wt = np.array([w[c] for c in cells], float) if w is not None else np.ones(len(cells))
        keep = wt > 0
        sat_terms = {tuple(sorted(t)) for k in range(1, len(names) + 1) for t in itertools.combinations(names, k)}
        saturated = {tuple(sorted(t)) for t in all_terms} >= sat_terms
        yy = y + (delta if saturated else 0.0)
        X, pnames, tcols, full = _ind_design(cdf, names, [], {v: levs[k] for k, v in enumerate(names)}, True, all_terms)
        full = _labels(ds, full)
        nuis = {0} | {c for t in fixed for c in tcols.get(t, [])} if multi else set()
        Xk, yk, off = X[keep], yy[keep], np.log(wt[keep])
        beta = np.zeros(X.shape[1])
        mu = yk + 0.5
        eta = np.log(mu)
        for _ in range(100):
            z = eta - off + (yk - mu) / mu
            WX = Xk * mu[:, None]
            nb = np.linalg.lstsq(WX.T @ Xk, WX.T @ z, rcond=None)[0]
            eta = Xk @ nb + off
            mu = np.exp(eta)
            if np.max(np.abs(nb - beta)) < 1e-10:
                beta = nb
                break
            beta = nb
        cov = np.linalg.pinv((Xk * mu[:, None]).T @ Xk)
        pear = float(np.sum((yk - mu) ** 2 / mu))
        pos = yk > 0
        lr = float(2 * np.sum(yk[pos] * np.log(yk[pos] / mu[pos])) - 2 * np.sum(yk - mu))
        df = int(keep.sum()) - np.linalg.matrix_rank(Xk)
        design_lab = " + ".join("*".join(labs[v] for v in t) for t in all_terms)
        b.table(T("Goodness-of-Fit Tests", desc), ["", "Value", "df", "Sig."],
                [["Likelihood Ratio", f(lr, 3), fi(df), fp(st.chi2.sf(lr, df)) if df > 0 else "."],
                 ["Pearson Chi-Square", f(pear, 3), fi(df), fp(st.chi2.sf(pear, df)) if df > 0 else "."]],
                footnotes=[f"Model: {model_name}", "Design: Constant + " + design_lab] +
                          ([f"Dependent: {', '.join(labs[v] for v in deps)}"] if logit else []) +
                          ([f"Delta = {delta:g} added to every cell (saturated model)."] if saturated else []) +
                          ([f"Cell structure: {ds.var_label(cs)}"] if cs else []))
        # setting index j (combination of explanatory levels) and its total N_j for each kept cell
        ia = [names.index(v) for v in indeps]
        setting = [tuple(c[k] for k in ia) for c, kp in zip(cells, keep) if kp]
        Nj_map = {}
        for s_, o in zip(setting, yk):
            Nj_map[s_] = Nj_map.get(s_, 0.0) + o
        Nj = np.array([Nj_map[s_] for s_ in setting])
        if "ESTIM" in prints:
            rows = []
            zc = st.norm.ppf(0.975)
            any_nuis = False
            for lab, red, col in full:
                lab = lab.replace("Intercept", "Constant")
                if red:
                    rows.append([lab, "0a", "", "", "", "", ""])
                    continue
                if col in nuis:
                    any_nuis = True
                    rows.append([lab + " (b)", f(beta[col], 3), "", "", "", "", ""])
                    continue
                se = math.sqrt(max(cov[col, col], 0))
                zz = beta[col] / se if se > 0 else float("nan")
                rows.append([lab, f(beta[col], 3), f(se, 3), f(zz, 3),
                             fp(2 * st.norm.sf(abs(zz))), f(beta[col] - zc * se, 3), f(beta[col] + zc * se, 3)])
            fn = ["a. Redundant parameter, fixed at 0."]
            if any_nuis:
                fn.append("b. Normalizing constant of the multinomial model (fixed by the design), "
                          "so no standard error is reported.")
            b.table(T("Parameter Estimates", desc), ["Parameter", "Estimate", "Std. Error", "Z", "Sig.",
                                                     "95% CI Lower", "95% CI Upper"], rows, footnotes=fn)
        if logit:
            idp = [names.index(v) for v in deps]
            resp = [tuple(c[k] for k in idp) for c, kp in zip(cells, keep) if kp]
            rkeys = sorted(set(resp))
            skeys = sorted(set(setting))
            M = np.zeros((len(rkeys), len(skeys)))
            for r_, s_, e in zip(resp, setting, mu):
                M[rkeys.index(r_), skeys.index(s_)] += e
            Ntot = float(M.sum())
            Ncol = M.sum(axis=0)
            pi = M.sum(axis=1) / Ntot
            pij = M / np.where(Ncol > 0, Ncol, 1)

            def xlogx(p):
                return np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0.0)

            eB = -Ntot * float(xlogx(pi).sum())
            eBA = -float((Ncol * xlogx(pij).sum(axis=0)).sum())
            cB = Ntot * (1 - float((pi ** 2).sum()))
            cBA = float((Ncol * (1 - (pij ** 2).sum(axis=0))).sum())
            r = len(rkeys)
            dep_only = {tuple(sorted(t)) for k in range(1, len(deps) + 1) for t in itertools.combinations(deps, k)}
            p_ = sum(len(tcols.get(t, [])) for t in terms)
            p_dep = sum(len(tcols.get(t, [])) for t in terms if tuple(sorted(t)) in dep_only)
            fdf = p_ - p_dep
            b.table(T("Analysis of Dispersion", desc), ["Source of Dispersion", "Entropy", "Concentration", "df"],
                    [["Due to Model", f(eB - eBA, 3), f(cB - cBA, 3), f(fdf * (r - 1), 3)],
                     ["Due to Residual", f(eBA, 3), f(cBA, 3), f((Ntot - fdf - 1) * (r - 1), 3)],
                     ["Total", f(eB, 3), f(cB, 3), f((Ntot - 1) * (r - 1), 3)]],
                    footnotes=[f"Model: {model_name}", "Design: Constant + " + design_lab])
            b.table(T("Measures of Association", desc), ["", "Value"],
                    [["Entropy", f((eB - eBA) / eB if eB > 0 else float("nan"), 3)],
                     ["Concentration", f((cB - cBA) / cB if cB > 0 else float("nan"), 3)]],
                    footnotes=["R = dispersion due to the model / total dispersion."])
        if "FREQ" in prints or "RESID" in prints:
            h = np.einsum("ij,jk,ik->i", Xk * mu[:, None], cov, Xk)
            rows = []
            tot_o, tot_e = yk.sum(), mu.sum()
            kk = 0
            for i, c in enumerate(cells):
                lab_ = [ds.value_label(v, levs[k][c[k]]) for k, v in enumerate(names)]
                if not keep[i]:
                    rows.append(lab_ + ["(structural zero)", "", "", "", "", "", ""])
                    continue
                o, e = yk[kk], mu[kk]
                if multi:
                    den = Nj[kk] if logit else tot_o
                    sv = e * (1 - e / den) if den > 0 else 0.0
                    sr = (o - e) / math.sqrt(sv) if sv > 0 else (0.0 if abs(o - e) < 1e-12 else float("nan"))
                else:
                    sr = (o - e) / math.sqrt(e)
                ar = (o - e) / math.sqrt(e * max(1 - h[kk], 1e-12))
                dr = math.copysign(math.sqrt(max(2 * ((o * math.log(o / e) if o > 0 else 0) - (o - e)), 0)), o - e)
                pc_o = 100 * o / (Nj[kk] if logit else tot_o)
                pc_e = 100 * e / (Nj[kk] if logit else tot_e)
                rows.append(lab_ + [f"{f(o, 1)} ({pct(pc_o)}%)", f"{f(e, 3)} ({pct(pc_e)}%)",
                                    f(o - e, 3), f(sr, 3), f(ar, 3), f(dr, 3)])
                kk += 1
            b.table(T("Cell Counts and Residuals", desc), [labs[v] for v in names] +
                    ["Observed Count (%)", "Expected Count (%)", "Residual", "Standardized Residual",
                     "Adjusted Residual", "Deviance"], rows[:1000], stub=len(names),
                    footnotes=(["Percentages are within each combination of the explanatory factors."] if logit else []))


# ================================================================ CORRESPONDENCE
def correspondence(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest if rest.strip().startswith("/") else "/" + rest)
    tab = _body(d, "TABLE")
    m = re.match(r"\s*(.+?)\s+BY\s+(.+)$", tab, re.I)
    if not m:
        raise SyntaxError_("CORRESPONDENCE needs /TABLE=rowvar(min max) BY colvar(min max)")
    rv, cv = _ranged_vars(eng, m.group(1))[0], _ranged_vars(eng, m.group(2))[0]
    dims = int(re.search(r"\d+", _body(d, "DIMENSION") or "2").group(0))
    norm = (_body(d, "NORMALIZATION").strip().upper() or "SYMMETRICAL")
    qmap = {"SYMMETRICAL": 0.0, "RPRINCIPAL": 1.0, "CPRINCIPAL": -1.0}
    for desc, g in ds.groups():
        n, levs, _ = _cell_table(ds, g, [rv, cv])
        keep_r, keep_c = n.sum(1) > 0, n.sum(0) > 0
        n = n[keep_r][:, keep_c]
        rl = [ds.value_label(rv[0], x) for x, k in zip(levs[0], keep_r) if k]
        cl_ = [ds.value_label(cv[0], x) for x, k in zip(levs[1], keep_c) if k]
        N = n.sum()
        P = n / N
        r, c = P.sum(1), P.sum(0)
        S = (P - np.outer(r, c)) / np.sqrt(np.outer(r, c))
        U, sv, Vt = np.linalg.svd(S, full_matrices=False)
        kmax = min(n.shape) - 1
        sv, U, V = sv[:kmax], U[:, :kmax], Vt[:kmax].T
        # sign convention: largest absolute row coordinate positive
        for s_ in range(kmax):
            if U[np.argmax(np.abs(U[:, s_])), s_] < 0:
                U[:, s_] *= -1
                V[:, s_] *= -1
        p = min(dims, kmax)
        X = U / np.sqrt(r)[:, None]           # standard row coordinates
        Y = V / np.sqrt(c)[:, None]
        if norm == "PRINCIPAL":
            al, be = 1.0, 1.0
        else:
            qv = qmap.get(norm)
            if qv is None:
                try:
                    qv = float(norm)
                except ValueError:
                    raise SyntaxError_("NORMALIZATION must be SYMMETRICAL, PRINCIPAL, RPRINCIPAL, CPRINCIPAL or a number in [-1, 1]")
            al, be = (1 + qv) / 2, (1 - qv) / 2
        Rs = X * sv ** al
        Cs = Y * sv ** be
        inertia = sv ** 2
        tot = inertia.sum()
        chi = N * tot
        dfc = (n.shape[0] - 1) * (n.shape[1] - 1)
        rows = [[fi(s + 1), f(sv[s], 3), f(inertia[s], 3), "", "", pct(100 * inertia[s] / tot) + "%",
                 pct(100 * inertia[:s + 1].sum() / tot) + "%"] for s in range(kmax)]
        rows.append(["Total", "", f(tot, 3), f(chi, 3), fp(st.chi2.sf(chi, dfc)), "100.0%", "100.0%"])
        b.table(T("Summary", desc), ["Dimension", "Singular Value", "Inertia", "Chi Square", "Sig.",
                                     "Proportion of Inertia: Accounted for", "Cumulative"], rows,
                footnotes=[f"{dfc} degrees of freedom", f"Normalization: {norm.title()}"])
        F = X * sv              # principal coordinates
        G = Y * sv
        for lab, labels, mass, Sc, Fp, Std in (("Row", rl, r, Rs, F, X), ("Column", cl_, c, Cs, G, Y)):
            inr = (mass[:, None] * Fp ** 2).sum(1)
            rows = []
            for i, nm in enumerate(labels):
                ctr = [mass[i] * Std[i, s] ** 2 for s in range(p)]
                cos = [mass[i] * Fp[i, s] ** 2 / inr[i] if inr[i] > 0 else 0 for s in range(p)]
                rows.append([nm, f(mass[i], 3)] + [f(Sc[i, s], 3) for s in range(p)] + [f(inr[i], 3)] +
                            [f(x, 3) for x in ctr] + [f(x, 3) for x in cos] + [f(sum(cos), 3)])
            rows.append(["Active Total", f(mass.sum(), 3)] + [""] * p + [f(tot, 3)] + ["1.000"] * p + [""] * (p + 1))
            b.table(T(f"Overview {lab} Points", desc), [ds.var_label(rv[0] if lab == "Row" else cv[0]), "Mass"] +
                    [f"Score in Dimension {s + 1}" for s in range(p)] + ["Inertia"] +
                    [f"Contribution of Point to Inertia of Dimension {s + 1}" for s in range(p)] +
                    [f"Contribution of Dimension {s + 1} to Inertia of Point" for s in range(p)] + ["Total"], rows,
                    footnotes=[f"{norm.title()} normalization"])
        if p >= 2:
            b.chart({"type": "biplot", "rows": [rl, Rs[:, 0].tolist(), Rs[:, 1].tolist()],
                     "cols": [cl_, Cs[:, 0].tolist(), Cs[:, 1].tolist()],
                     "names": [ds.var_label(rv[0]), ds.var_label(cv[0])],
                     "title": T(f"Row and Column Points ({norm.title()} normalization)", desc),
                     "xlabel": "Dimension 1", "ylabel": "Dimension 2"})


# ================================================================ CTABLES (subset)
STAT_NAMES = {"COUNT": "Count", "ROWPCT.COUNT": "Row N %", "COLPCT.COUNT": "Column N %", "TABLEPCT.COUNT": "Table N %",
              "LAYERPCT.COUNT": "Layer N %", "VALIDN": "Valid N", "MEAN": "Mean", "MEDIAN": "Median", "SUM": "Sum",
              "STDDEV": "Std. Deviation", "VARIANCE": "Variance", "MIN": "Minimum", "MAX": "Maximum", "MODE": "Mode",
              "RANGE": "Range", "SEMEAN": "Std. Error of Mean", "TOTALN": "Total N"}
PCT_STATS = {"ROWPCT.COUNT", "COLPCT.COUNT", "TABLEPCT.COUNT", "LAYERPCT.COUNT"}


def _parse_dim(eng, ds, text):
    """'a [C] > b + c [S][MEAN SD]' -> list of stack elements; each a list of (var, measure, stats)."""
    elems = []
    for chunk in [c for c in re.split(r"\s\+\s|\s\+|\+\s|\+", text) if c.strip()]:
        nest = []
        for part in [p for p in chunk.split(">") if p.strip()]:
            m = re.match(r"\s*([^\s\[]+)\s*((?:\[[^\]]*\]\s*)*)$", part)
            if not m:
                raise SyntaxError_(f"CTABLES: cannot read '{part.strip()}'")
            v = eng.var(m.group(1))
            brs = re.findall(r"\[([^\]]*)\]", m.group(2))
            meas, stats_ = None, []
            for br in brs:
                tk = [t for t in re.split(r"[\s,]+", br.strip()) if t]
                if len(tk) == 1 and tk[0].upper() in ("C", "S"):
                    meas = tk[0].upper()
                else:
                    stats_ += [t.upper().replace("'", "") for t in tk if not re.fullmatch(r"['\"].*['\"]|F\d+\.\d+|PCT\d+\.\d+|COMMA\d+\.\d+", t, re.I)]
            if meas is None:
                vm = getattr(ds.vars.get(v), "measure", "nominal")
                meas = "S" if vm == "scale" and ds.vars[v].type == "numeric" else "C"
            nest.append((v, meas, stats_))
        elems.append(nest)
    return elems


def _paths(ds, g, elem, total):
    """Category paths of one stack element: list of (labels, mask, scale_var, stats)."""
    out = [([], pd.Series(True, index=g.index))]
    svar, stats_ = None, []
    for v, meas, sts in elem:
        if meas == "S":
            svar = v
            stats_ = sts or stats_
            continue
        x = ds.clean(v, g)
        levs = sorted(x.dropna().unique(), key=lambda z: (isinstance(z, str), z))
        new = []
        for labs, mk in out:
            for lv in levs:
                new.append((labs + [(v, ds.value_label(v, lv))], mk & (x == lv)))
            if total:
                new.append((labs + [(v, "Total")], mk & x.notna()))
        out = new
        stats_ = sts or stats_
    return [(labs, mk, svar, stats_) for labs, mk in out]


def _stat(stat, y, mask, n_den=None):
    if stat == "COUNT":
        return float(mask.sum())
    if stat in PCT_STATS:
        return 100 * mask.sum() / n_den if n_den else float("nan")
    if stat == "TOTALN":
        return float(mask.sum())
    if y is None:
        return float("nan")
    v = y[mask].dropna().to_numpy(float)
    if stat == "VALIDN":
        return float(len(v))
    if not len(v):
        return float("nan")
    return {"MEAN": np.mean, "MEDIAN": np.median, "SUM": np.sum, "MIN": np.min, "MAX": np.max,
            "STDDEV": lambda a: np.std(a, ddof=1) if len(a) > 1 else float("nan"),
            "VARIANCE": lambda a: np.var(a, ddof=1) if len(a) > 1 else float("nan"),
            "SEMEAN": lambda a: np.std(a, ddof=1) / math.sqrt(len(a)) if len(a) > 1 else float("nan"),
            "RANGE": lambda a: np.ptp(a), "MODE": lambda a: pd.Series(a).mode().iloc[0]}[stat](v)


def ctables(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest if rest.strip().startswith("/") else "/" + rest)
    tab = _body(d, "TABLE")
    if not tab.strip():
        raise SyntaxError_("CTABLES needs /TABLE rows [BY columns [BY layers]]")
    parts = re.split(r"\s+BY\s+", tab, flags=re.I)
    rows_e = _parse_dim(eng, ds, parts[0])
    cols_e = _parse_dim(eng, ds, parts[1]) if len(parts) > 1 else [[]]
    lay_e = _parse_dim(eng, ds, parts[2]) if len(parts) > 2 else [[]]
    total = bool(re.search(r"TOTAL\s*=\s*YES", _body(d, "CATEGORIES"), re.I))
    sig = _body(d, "SIGTEST").upper()
    cmp_ = _body(d, "COMPARETEST").upper()
    alpha = float(re.search(r"ALPHA\s*=\s*([\d.]+)", cmp_).group(1)) if re.search(r"ALPHA\s*=\s*([\d.]+)", cmp_) else 0.05
    adjust = "NONE" not in cmp_ if cmp_ else True
    title = re.search(r"TITLE\s*=\s*['\"]([^'\"]*)['\"]", _body(d, "TITLES"), re.I)
    for desc, g in ds.groups():
        lpaths = _paths(ds, g, lay_e[0], False) if lay_e[0] else [([], pd.Series(True, index=g.index), None, [])]
        for llabs, lmask, _, _ in lpaths:
            gl = g[lmask]
            hdr_layer = ", ".join(f"{ds.var_label(v)} = {lab}" for v, lab in llabs)
            body, headers = [], None
            stub_n = max(len([x for x in e if x[1] == "C"]) + (1 if any(x[1] == "S" for x in e) else 0) for e in rows_e) + 1
            col_defs = []
            for ce in cols_e:
                for clabs, cmask, csvar, cst in (_paths(ds, gl, ce, total) if ce else [([], pd.Series(True, index=gl.index), None, [])]):
                    col_defs.append((ce, clabs, cmask, csvar, cst))
            for re_ in rows_e:
                rpaths = _paths(ds, gl, re_, total)
                for rlabs, rmask, rsvar, rst in rpaths:
                    svar = rsvar
                    stats_list = rst or None
                    # statistics: the row element's, else the column element's, else MEAN (scale) / COUNT
                    stat_rows = {}
                    for ce, clabs, cmask, csvar, cst in col_defs:
                        sv = svar or csvar
                        sts = stats_list or cst or (["MEAN"] if sv else ["COUNT"])
                        y = ds.numeric(sv, gl) if sv else None
                        cell = rmask & cmask
                        for s_ in sts:
                            if s_ not in STAT_NAMES:
                                raise SyntaxError_(f"CTABLES: unsupported summary {s_}")
                            den = None
                            if s_ == "ROWPCT.COUNT":
                                den = sum((rmask & cm).sum() for e2, cl2, cm, _, _ in col_defs if e2 is ce and not any(l == "Total" for _, l in cl2))
                                den = den or rmask.sum()
                            elif s_ == "COLPCT.COUNT":
                                den = sum((rm & cmask).sum() for rl2, rm, _, _ in rpaths if not any(l == "Total" for _, l in rl2)) or cmask.sum()
                            elif s_ in ("TABLEPCT.COUNT", "LAYERPCT.COUNT"):
                                den = len(gl)
                            val = _stat(s_, y, cell, den)
                            stat_rows.setdefault(s_, []).append(val)
                    for s_, vals in stat_rows.items():
                        lab = [l for _, l in rlabs] + ([ds.var_label(svar)] if svar else [])
                        lab = lab + [""] * (stub_n - 1 - len(lab)) + [STAT_NAMES[s_]]
                        dec = 1 if s_ in PCT_STATS else 0 if s_ in ("COUNT", "VALIDN", "TOTALN") else 2
                        body.append(lab + [("" if not np.isfinite(v) else f"{v:.{dec}f}") for v in vals])
            headers = [""] * stub_n
            headers[0] = " > ".join(ds.var_label(v) for v, _, _ in rows_e[0]) if len(rows_e) == 1 else ""
            headers[-1] = ""
            for ce, clabs, *_ in col_defs:
                headers.append(" / ".join(f"{ds.var_label(v)}: {l}" for v, l in clabs) or "Total")
            ttl = title.group(1) if title else "Custom Table"
            b.table(T(ttl + (f" — {hdr_layer}" if hdr_layer else ""), desc), headers, body, stub=stub_n)
            # significance tests: pairs of innermost categorical row / column variables
            if "CHISQUARE" in sig or cmp_:
                for re_ in rows_e:
                    rc = [x for x in re_ if x[1] == "C"]
                    for ce in cols_e:
                        cc = [x for x in ce if x[1] == "C"]
                        if not cc or not rc:
                            continue
                        rv, cv = rc[-1][0], cc[-1][0]
                        xr, xc = ds.clean(rv, gl), ds.clean(cv, gl)
                        ctab = pd.crosstab(xr, xc)
                        if "CHISQUARE" in sig and ctab.shape[0] > 1 and ctab.shape[1] > 1:
                            chi, pv, dfc, _ = st.chi2_contingency(ctab.to_numpy(), correction=False)
                            b.table(T(f"Pearson Chi-Square Tests — {ds.var_label(rv)} by {ds.var_label(cv)}", desc),
                                    ["", "Value"], [["Chi-square", f(chi, 3)], ["df", fi(dfc)], ["Sig.", fp(pv)]])
                        if "PROP" in cmp_ and ctab.shape[1] > 1:
                            letters = [chr(65 + i) for i in range(ctab.shape[1])]
                            ncol = ctab.sum(0).to_numpy(float)
                            npairs = ctab.shape[1] * (ctab.shape[1] - 1) / 2
                            rows = []
                            for i, lv in enumerate(ctab.index):
                                marks = [[] for _ in letters]
                                for j, k in itertools.combinations(range(ctab.shape[1]), 2):
                                    p1, p2 = ctab.iloc[i, j] / ncol[j], ctab.iloc[i, k] / ncol[k]
                                    pp = (ctab.iloc[i, j] + ctab.iloc[i, k]) / (ncol[j] + ncol[k])
                                    se = math.sqrt(pp * (1 - pp) * (1 / ncol[j] + 1 / ncol[k])) if 0 < pp < 1 else 0
                                    if se == 0:
                                        continue
                                    pz = 2 * st.norm.sf(abs((p1 - p2) / se)) * (npairs if adjust else 1)
                                    if pz < alpha:
                                        (marks[j] if p1 > p2 else marks[k]).append(letters[k] if p1 > p2 else letters[j])
                                rows.append([ds.value_label(rv, lv)] + ["".join(sorted(m_)) for m_ in marks])
                            b.table(T(f"Comparisons of Column Proportions — {ds.var_label(rv)} by {ds.var_label(cv)}", desc),
                                    [ds.var_label(rv)] + [f"({letters[i]}) {ds.value_label(cv, c)}" for i, c in enumerate(ctab.columns)], rows,
                                    footnotes=[f"Two-sided z tests at alpha = {alpha:g}" + (", Bonferroni-adjusted" if adjust else "") +
                                               ". A letter marks a column whose proportion is significantly smaller than this column's."])
                for re_ in rows_e:
                    sv = [x for x in re_ if x[1] == "S"]
                    for ce in cols_e:
                        cc = [x for x in ce if x[1] == "C"]
                        if "MEAN" in cmp_ and sv and cc:
                            y, xc = ds.numeric(sv[0][0], gl), ds.clean(cc[-1][0], gl)
                            dd = pd.concat([y, xc], axis=1).dropna()
                            grp = [x for _, x in dd.groupby(dd.columns[1])[dd.columns[0]]]
                            labs = [k for k, _ in dd.groupby(dd.columns[1])]
                            dfe = sum(len(x) - 1 for x in grp)
                            mse = sum(((x - x.mean()) ** 2).sum() for x in grp) / dfe if dfe > 0 else float("nan")
                            npairs = len(grp) * (len(grp) - 1) / 2
                            letters = [chr(65 + i) for i in range(len(grp))]
                            marks = [[] for _ in grp]
                            for j, k in itertools.combinations(range(len(grp)), 2):
                                se = math.sqrt(mse * (1 / len(grp[j]) + 1 / len(grp[k])))
                                if se > 0:
                                    tt = (grp[j].mean() - grp[k].mean()) / se
                                    pv = 2 * st.t.sf(abs(tt), dfe) * (npairs if adjust else 1)
                                    if pv < alpha:
                                        (marks[j] if tt > 0 else marks[k]).append(letters[k] if tt > 0 else letters[j])
                            b.table(T(f"Comparisons of Column Means — {ds.var_label(sv[0][0])} by {ds.var_label(cc[-1][0])}", desc),
                                    [""] + [f"({letters[i]}) {ds.value_label(cc[-1][0], c)}" for i, c in enumerate(labs)],
                                    [[ds.var_label(sv[0][0])] + ["".join(sorted(m_)) for m_ in marks]],
                                    footnotes=[f"Two-sided t tests with pooled variance at alpha = {alpha:g}" +
                                               (", Bonferroni-adjusted" if adjust else "") +
                                               ". A letter marks a column whose mean is significantly smaller."])
