"""Batch 6 of the IBM SPSS Statistics Algorithms guide:
ROC ANALYSIS (areas under ROC curves with comparison of two areas for independent groups or paired
test variables, Gini index, K-S statistic, ROC and precision-recall curves) and the regression
method of MVA (regression-estimated missing values, means, covariances and correlations).
GENLOG multinomial / logit models live in stats6.genlog."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import T, conf_level, f, fi, fp
from .stats2 import _kw, _save_var, _store
from .syntax import SyntaxError_, sub_dict


def _body(d, key):
    return " ".join(d.get(key, []))


# ================================================================ ROC ANALYSIS
def _hanley(xp, xn):
    """W, Q1, Q2 by the guide's tabulation over distinct test values (ties count one half)."""
    u = np.unique(np.concatenate([xp, xn]))
    c1 = np.array([(xn == t).sum() for t in u], float)          # (1) negatives at t
    c2 = np.array([(xp > t).sum() for t in u], float)           # (2) positives above t
    c3 = np.array([(xp == t).sum() for t in u], float)          # (3) positives at t
    c4 = np.array([(xn < t).sum() for t in u], float)           # (4) negatives below t
    npos, nneg = len(xp), len(xn)
    W = float((c1 * (c2 + c3 / 2)).sum()) / (nneg * npos)
    Q1 = float((c1 * (c2 ** 2 + c2 * c3 + c3 ** 2 / 3)).sum()) / (nneg * npos ** 2)
    Q2 = float((c3 * (c4 ** 2 + c4 * c1 + c1 ** 2 / 3)).sum()) / (nneg ** 2 * npos)
    return W, Q1, Q2


def _se_w(W, Q1, Q2, npos, nneg):
    v = (W * (1 - W) + (npos - 1) * (Q1 - W * W) + (nneg - 1) * (Q2 - W * W)) / (npos * nneg)
    return math.sqrt(max(v, 0.0))


def _curve(x, pos, large, include):
    u = np.unique(x)
    cuts = np.concatenate([[u[0] - 1], (u[:-1] + u[1:]) / 2, [u[-1] + 1]])
    if u[0] > 0 and u[-1] < 1:          # test variable on (0, 1): end cut-offs at 0 and 1
        cuts[0], cuts[-1] = 0.0, 1.0
    if large:
        sel = (lambda c: x >= c) if include else (lambda c: x > c)
    else:
        sel = (lambda c: x <= c) if include else (lambda c: x < c)
    tp = np.array([sel(c)[pos].sum() for c in cuts], float)
    fpn = np.array([sel(c)[~pos].sum() for c in cuts], float)
    sens = tp / max(pos.sum(), 1)
    fpr = fpn / max((~pos).sum(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fpn > 0, tp / (tp + fpn), np.nan)
    return cuts, sens, fpr, prec


def roc_analysis(eng, rest, b):
    """ROC ANALYSIS tests BY state(value) [/GROUP=g(v1 v2)|g(MIDPOINT)|g(CUTPOINT=c)]
    /CRITERIA CUTOFF(INCLUDE|EXCLUDE) TESTPOS(LARGE|SMALL) DISTRIBUTION(FREE|NEGEXPO) CI(95)
    /PRINT AUC COMPAREAUC COORDINATES /PLOT CURVE PRC"""
    ds = eng.ds
    d = sub_dict(rest)
    m = re.match(r"(.*?)\bBY\b\s*(\S+?)\s*\(\s*([^)]*)\)\s*$", _body(d, ""), re.I | re.S)
    if not m:
        raise SyntaxError_("ROC ANALYSIS needs: ROC ANALYSIS testvars BY statevar(positive value)")
    tests = eng.varlist(m.group(1).split(), numeric=True)
    state = eng.var(m.group(2))
    raw = m.group(3).strip().strip("'\"")
    try:
        posval = float(raw)
    except ValueError:
        posval = raw
    crit = re.sub(r"\s+", "", _body(d, "CRITERIA").upper())
    large = "TESTPOS(SMALL)" not in crit
    include = "CUTOFF(EXCLUDE)" not in crit
    negexpo = "DISTRIBUTION(NEGEXPO)" in crit
    mc = re.search(r"CI\(([\d.]+)\)", crit)
    conf = float(mc.group(1)) / 100 if mc else conf_level(d)
    z = st.norm.ppf(1 - (1 - conf) / 2)
    prints = _kw(d, "PRINT") or {"AUC", "COMPAREAUC"}
    plots = _kw(d, "PLOT") if "PLOT" in d else {"CURVE"}
    grp = None
    if "GROUP" in d:
        mg = re.match(r"\s*(\S+?)\s*\(\s*(.*?)\s*\)\s*$", _body(d, "GROUP"))
        if not mg:
            raise SyntaxError_("GROUP needs: /GROUP=var(value1 value2) or var(MIDPOINT) or var(CUTPOINT=value)")
        grp = (eng.var(mg.group(1)), mg.group(2))
    dirtxt = ("Larger" if large else "Smaller") + " values of the test result variable(s) indicate stronger evidence " \
                                                   "for a positive actual state."
    for desc, g in ds.groups():
        sv = ds.clean(state, g)
        data = pd.concat({t: ds.numeric(t, g) for t in tests}, axis=1)
        if grp is None:
            ok = data.notna().all(axis=1) & sv.notna()
            pos = (sv[ok] == posval).to_numpy()
            npos, nneg = int(pos.sum()), int((~pos).sum())
            b.table(T("Case Processing Summary", desc), [ds.var_label(state), "Valid N (listwise)"],
                    [["Positive (a)", fi(npos)], ["Negative", fi(nneg)], ["Missing", fi(len(g) - int(ok.sum()))]],
                    footnotes=[dirtxt, f"a. The positive actual state is {ds.value_label(state, posval)}."])
            if npos < 2 or nneg < 2:
                b.text("ROC Analysis", T("At least two positive and two negative cases are needed.", desc))
                continue
            X = data[ok].to_numpy(float)
            area, comps = [], {}
            psis = []
            for k, t in enumerate(tests):
                x = X[:, k] if large else -X[:, k]
                xp, xn = x[pos], x[~pos]
                psi = (xp[:, None] > xn[None, :]) + 0.5 * (xp[:, None] == xn[None, :])
                W = float(psi.mean())
                Tx, Ty = psi.mean(axis=1), psi.mean(axis=0)
                V = Tx.var(ddof=1) / npos + Ty.var(ddof=1) / nneg
                psis.append((W, Tx, Ty, V))
                se = math.sqrt(V)
                p = 2 * st.norm.sf(abs(W - 0.5) / se) if se > 0 else float("nan")
                cuts, sens, fpr, prec = _curve(X[:, k], pos, large, include)
                ks = int(np.argmax(sens - fpr))
                area.append([ds.var_label(t), f(W, 3), f(se, 3), fp(p), f(W - z * se, 3), f(W + z * se, 3),
                             f(2 * W - 1, 3), f(sens[ks] - fpr[ks], 3), f(cuts[ks], 4)])
                comps[t] = (cuts, sens, fpr, prec)
            if "AUC" in prints:
                b.table(T("Area Under the ROC Curve", desc),
                        ["Test Result Variable(s)", "Area", "Std. Error (a)", "Asymptotic Sig. (b)",
                         f"Asymptotic {conf * 100:g}% CI Lower", "Upper", "Gini Index", "K-S Statistic", "K-S Cut-off"],
                        area, footnotes=["a. Under the nonparametric assumption (paired-sample design).",
                                         "b. Null hypothesis: true area = 0.5.",
                                         "Gini index = 2 × Area − 1. K-S statistic = max (Sensitivity − (1 − Specificity))."])
            if len(tests) > 1 and "COMPAREAUC" in prints:
                rows = []
                for (i, t1), (j, t2) in itertools.combinations(list(enumerate(tests)), 2):
                    W1, Tx1, Ty1, V1 = psis[i]
                    W2, Tx2, Ty2, V2 = psis[j]
                    Cx = float(np.sum((Tx1 - W1) * (Tx2 - W2)) / (npos - 1))
                    Cy = float(np.sum((Ty1 - W1) * (Ty2 - W2)) / (nneg - 1))
                    C = Cx / npos + Cy / nneg
                    sd = math.sqrt(max(V1 + V2 - 2 * C, 0))
                    zz = (W1 - W2) / sd if sd > 0 else float("nan")
                    rows.append([f"{ds.var_label(t1)} – {ds.var_label(t2)}", f(zz, 3), fp(2 * st.norm.sf(abs(zz))),
                                 f(W1 - W2, 3), f(sd, 3), f(W1 - W2 - z * sd, 3), f(W1 - W2 + z * sd, 3)])
                b.table(T("Paired-Sample Area Difference Under the ROC Curves", desc),
                        ["Test Pair", "Asymptotic z", "Asymptotic Sig. (2-tail)", "AUC Difference",
                         "Std. Error Difference", f"Asymptotic {conf * 100:g}% CI Lower", "Upper"], rows,
                        footnotes=["Null hypothesis: the two areas are equal. The covariance of the two areas "
                                   "follows DeLong, DeLong and Clarke-Pearson (1988)."])
            _roc_charts(b, desc, ds, comps, plots)
        else:
            gv, spec = grp
            gx = ds.clean(gv, g)
            area, comp_rows, comps, skipped = [], [], {}, []
            missing_tot = 0
            for t in tests:
                x = data[t]
                ok = x.notna() & sv.notna() & gx.notna()
                missing_tot = max(missing_tot, int((~ok).sum()))
                gg = gx[ok]
                spec_u = spec.upper().replace(" ", "")
                if spec_u == "MIDPOINT" or spec_u.startswith("CUTPOINT"):
                    gnum = pd.to_numeric(gg, errors="coerce")
                    cut = (gnum.min() + gnum.max()) / 2 if spec_u == "MIDPOINT" else float(spec_u.split("=")[1])
                    masks = [(gnum < cut).to_numpy(), (gnum >= cut).to_numpy()]
                    glabs = [f"< {cut:g}", f">= {cut:g}"]
                else:
                    vals = [v.strip("'\"") for v in re.split(r"[\s,]+", spec) if v]
                    if len(vals) != 2:
                        raise SyntaxError_("GROUP needs two values, MIDPOINT or CUTPOINT=value")
                    vv = []
                    for v in vals:
                        try:
                            vv.append(float(v))
                        except ValueError:
                            vv.append(v)
                    masks = [(gg == v).to_numpy() for v in vv]
                    glabs = [str(ds.value_label(gv, v)) for v in vv]
                res = []
                for mk, gl in zip(masks, glabs):
                    xx = x[ok].to_numpy(float)[mk]
                    pp = (sv[ok] == posval).to_numpy()[mk]
                    npos, nneg = int(pp.sum()), int((~pp).sum())
                    if npos < 1 or nneg < 1:
                        skipped.append(f"{ds.var_label(t)}, group {gl}")
                        res.append(None)
                        area.append([ds.var_label(t), gl, fi(npos), fi(nneg), "", "", "", "", "", "", ""])
                        continue
                    W, Q1, Q2 = _hanley(xx[pp], xx[~pp])
                    use_ne = negexpo and npos == nneg
                    if use_ne:
                        Q1, Q2 = W / (2 - W), 2 * W * W / (1 + W)
                    se = _se_w(W, Q1, Q2, npos, nneg)
                    se0 = _se_w(0.5, 1 / 3, 1 / 3, npos, nneg)
                    Wd = W if large else 1 - W
                    p = 2 * st.norm.sf(abs(Wd - 0.5) / se0)
                    cuts, sens, fpr, prec = _curve(xx, pp, large, include)
                    ks = int(np.argmax(sens - fpr))
                    area.append([ds.var_label(t), gl, fi(npos), fi(nneg), f(Wd, 3), f(se, 3), fp(p),
                                 f(Wd - z * se, 3), f(Wd + z * se, 3), f(2 * Wd - 1, 3), f(sens[ks] - fpr[ks], 3)])
                    comps[f"{ds.var_label(t)} ({ds.var_label(gv)} {gl})"] = (cuts, sens, fpr, prec)
                    res.append((Wd, se))
                if all(res) and len(res) == 2:
                    (W1, s1), (W2, s2) = res
                    sd = math.sqrt(s1 ** 2 + s2 ** 2)
                    zz = (W1 - W2) / sd if sd > 0 else float("nan")
                    comp_rows.append([ds.var_label(t), f(zz, 3), fp(2 * st.norm.sf(abs(zz))), f(W1 - W2, 3), f(sd, 3),
                                      f(W1 - W2 - z * sd, 3), f(W1 - W2 + z * sd, 3)])
            b.table(T("Case Processing Summary", desc), ["", "N"],
                    [["Cases used (largest number missing for any test variable excluded)", fi(len(g) - missing_tot)],
                     ["Missing", fi(missing_tot)]],
                    footnotes=[dirtxt, f"The positive actual state is {ds.value_label(state, posval)}.",
                               f"Groups defined by {ds.var_label(gv)} ({spec})."])
            if "AUC" in prints:
                b.table(T("Area Under the ROC Curve", desc),
                        ["Test Result Variable(s)", "Group", "Positive N", "Negative N", "Area", "Std. Error (a)",
                         "Asymptotic Sig. (b)", f"Asymptotic {conf * 100:g}% CI Lower", "Upper", "Gini Index",
                         "K-S Statistic"], area, stub=2,
                        footnotes=["a. Under the " + ("bi-negative exponential distribution assumption (only where "
                                                      "positive N = negative N; otherwise nonparametric)."
                                                      if negexpo else "nonparametric assumption (Hanley & McNeil)."),
                                   "b. Null hypothesis: true area = 0.5."] +
                                  ([f"No area (and no comparison) where a group lacks positive or negative cases: "
                                    f"{'; '.join(skipped)}."] if skipped else []))
            if comp_rows and "COMPAREAUC" in prints:
                b.table(T("Independent-Group Area Difference Under the ROC Curves", desc),
                        ["Test Result Variable(s)", "Asymptotic z", "Asymptotic Sig. (2-tail)", "AUC Difference",
                         "Std. Error Difference", f"Asymptotic {conf * 100:g}% CI Lower", "Upper"], comp_rows,
                        footnotes=["Null hypothesis: the areas under the two groups' ROC curves are equal."])
            _roc_charts(b, desc, ds, comps, plots)


def _roc_charts(b, desc, ds, comps, plots):
    if not comps:
        return
    if "CURVE" in plots:
        series = []
        for name, (cuts, sens, fpr, prec) in comps.items():
            order = np.lexsort((sens, fpr))
            series.append({"name": ds.var_label(name) if name in ds.vars else name,
                           "x": fpr[order].tolist(), "y": sens[order].tolist()})
        b.chart({"type": "lines", "series": series, "diag": True, "title": T("ROC Curve", desc),
                 "xlabel": "1 - Specificity", "ylabel": "Sensitivity", "square": True})
    if "PRC" in plots:
        series = []
        for name, (cuts, sens, fpr, prec) in comps.items():
            ok = ~np.isnan(prec)
            order = np.argsort(sens[ok], kind="stable")
            series.append({"name": ds.var_label(name) if name in ds.vars else name,
                           "x": sens[ok][order].tolist(), "y": prec[ok][order].tolist()})
        b.chart({"type": "lines", "series": series, "title": T("Precision-Recall Curve", desc),
                 "xlabel": "Recall", "ylabel": "Precision", "square": True})


# ================================================================ MVA regression method
def _sweep_select(C, j, cand, n, maxp, flimit, tol):
    """Forward stepwise selection of predictors for variable j on covariance matrix C."""
    A = C.copy()
    chosen = []
    while len(chosen) < maxp:
        best, bf = None, -1.0
        for l in cand:
            if l in chosen or A[l, l] <= tol * C[l, l] or A[l, l] <= 0:
                continue
            red = A[j, l] ** 2 / A[l, l]
            rss = A[j, j] - red
            dfr = n - len(chosen) - 2
            if dfr <= 0 or rss <= 0:
                Fv = np.inf if rss <= 0 and red > 0 else 0.0
            else:
                Fv = red / (rss / dfr)
            if Fv > bf:
                best, bf = l, Fv
        if best is None or bf < flimit:
            break
        chosen.append(best)
        # sweep on best
        k = best
        piv = A[k, k]
        row = A[k, :].copy()
        col = A[:, k].copy()
        A = A - np.outer(col, row) / piv
        A[k, :] = row / piv
        A[:, k] = col / piv
        A[k, k] = -1 / piv
    return chosen


def mva_regression(eng, ds, b, desc, g, quant, Q, X, miss, dsub, save):
    """Regression-estimated statistics (guide: MVA Algorithms, Regression Estimated Statistics)."""
    from .stats4 import _corr, _mat_table
    p = len(quant)
    rb = dsub
    mt = re.search(r"NPREDICTORS\s*=?\s*(\d+)", rb, re.I)
    maxp = int(mt.group(1)) if mt else p - 1
    mf = re.search(r"FLIMIT\s*=?\s*([\d.]+)", rb, re.I)
    flimit = float(mf.group(1)) if mf else 4.0
    mtol = re.search(r"TOLERANCE\s*=?\s*([\d.eE-]+)", rb, re.I)
    tol = float(mtol.group(1)) if mtol else 0.001
    ma = re.search(r"ADDTYPE\s*=?\s*(RESIDUAL|NORMAL|NONE|T\s*\(\s*(\d+)\s*\)|T)", rb, re.I)
    addtype = (ma.group(1).upper().split("(")[0].strip() if ma else "RESIDUAL")
    tdf = int(ma.group(2)) if ma and ma.group(2) else 5
    seed = re.search(r"SEED\s*=?\s*(\d+)", rb, re.I)
    rng = np.random.default_rng(int(seed.group(1)) if seed else 2000000)
    # pairwise means (variable j over cases with j present) and pairwise covariances
    mean_p = np.array([np.nanmean(X[:, j]) if (~miss[:, j]).any() else np.nan for j in range(p)])
    Cp = np.zeros((p, p))
    Np = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            ok = ~miss[:, i] & ~miss[:, j]
            Np[i, j] = ok.sum()
            if ok.sum() > 1:
                xi, xj = X[ok, i], X[ok, j]
                Cp[i, j] = np.sum((xi - xi.mean()) * (xj - xj.mean())) / (ok.sum() - 1)
    keep = ~miss.all(axis=1)
    Xr = X.copy()
    cache = {}
    nobs = int(keep.sum())
    for i in np.where(keep)[0]:
        avail = [l for l in range(p) if not miss[i, l]]
        for j in np.where(miss[i])[0]:
            key = (j, tuple(avail))
            if key not in cache:
                cand = [l for l in avail if l != j]
                nn = int(Np[j, j])
                chosen = _sweep_select(Cp, j, cand, nn, min(maxp, len(cand)), flimit, tol)
                if chosen:
                    S = Cp[np.ix_(chosen, chosen)]
                    bvec = np.linalg.solve(S, Cp[chosen, j])
                    b0 = mean_p[j] - bvec @ mean_p[chosen]
                    rss = Cp[j, j] - Cp[j, chosen] @ bvec
                else:
                    bvec, b0, rss = np.zeros(0), mean_p[j], Cp[j, j]
                dfe = max(nn - len(chosen) - 1, 1)
                see = math.sqrt(max(rss, 0) * (nn - 1) / dfe)
                donors = np.where(~miss[:, j] & ~miss[:, chosen].any(axis=1))[0] if chosen else np.where(~miss[:, j])[0]
                cache[key] = (chosen, bvec, b0, see, donors)
            chosen, bvec, b0, see, donors = cache[key]
            est = b0 + (X[i, chosen] @ bvec if chosen else 0.0)
            if addtype == "RESIDUAL" and len(donors):
                r = donors[rng.integers(len(donors))]
                est += X[r, j] - (b0 + (X[r, chosen] @ bvec if chosen else 0.0))
            elif addtype == "NORMAL":
                est += rng.normal(0, see)
            elif addtype == "T":
                est += see * rng.standard_t(tdf)
            Xr[i, j] = est
    Xk = Xr[keep]
    names = [ds.var_label(v) for v in quant]
    mu = Xk.mean(axis=0)
    C = np.cov(Xk, rowvar=False).reshape(p, p)
    lab_add = {"RESIDUAL": "residual of a random complete case", "NORMAL": "random normal deviate",
               "T": f"random t({tdf}) deviate", "NONE": "none"}[addtype]
    b.table(T("Regression Estimated Means", desc), names, [[f(x, 3) for x in mu]],
            footnotes=[f"Cases used: {nobs}. Missing values are estimated by multiple regression on the variables present "
                       f"in each case (forward stepwise, at most {maxp} predictor(s), F to enter {flimit:g}).",
                       f"Error term added to each estimate: {lab_add}."])
    _mat_table(b, T("Regression Estimated Covariances", desc), names, C)
    _mat_table(b, T("Regression Estimated Correlations", desc), names, _corr(C))
    if save:
        idx = Q.index[keep]
        for j, v in enumerate(quant):
            full = pd.Series(np.nan, index=ds.df.index)
            _store(full, g, idx, Xk[:, j])
            _save_var(ds, f"{v}_REG", full, f"{ds.var_label(v)} (regression imputed)")
