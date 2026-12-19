"""Batch 5 (part 2) of the IBM SPSS Statistics Algorithms guide:
VARCOMP (variance components by MINQUE(0)/(1), ML, REML and ANOVA Type I / III),
MULTIPLE IMPUTATION (fully conditional specification and monotone methods with linear
regression, predictive mean matching and logistic regression models) and pooling of any
later analysis over the imputations by Rubin's rules (MIPOOL)."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import T, f, fi, fp, pct
from .stats2 import _kw
from .stats3 import _ind_design, _main_vars, _model_data, _type3_L
from .syntax import SyntaxError_, sub_dict, tokens


def _body(d, key):
    return " ".join(d.get(key, []))


def _opt(text, key, default=None):
    m = re.search(rf"\b{key}\s*(?:=\s*|\(\s*)([-+\d.eE]+)", text or "", re.I)
    return float(m.group(1)) if m else default


# ================================================================ VARCOMP
def _indicator(data, term):
    key = data[list(term)].astype(str).agg("|".join, axis=1)
    codes, uniq = pd.factorize(key, sort=True)
    Z = np.zeros((len(data), len(uniq)))
    Z[np.arange(len(data)), codes] = 1.0
    return Z


def _proj(X):
    if X.shape[1] == 0:
        return np.zeros((X.shape[0], X.shape[0])), 0
    Q, s, _ = np.linalg.svd(X, full_matrices=False)
    r = int((s > s.max() * 1e-10).sum())
    Q = Q[:, :r]
    return Q @ Q.T, r


def _reml_ml(y, X, Vs, method, maxit, conv, start):
    """Fisher scoring with step halving on (sigma_1..sigma_k, sigma_e). Returns estimates, info, -2LL, history."""
    n = len(y)
    k = len(Vs)
    allV = Vs + [np.eye(n)]
    th = np.array(start, float)

    def parts(th):
        V = sum(t * Vi for t, Vi in zip(th, allV))
        Vi_ = np.linalg.inv(V)
        sign, logdet = np.linalg.slogdet(V)
        XtVX = X.T @ Vi_ @ X
        G = np.linalg.pinv(XtVX)
        beta = G @ X.T @ Vi_ @ y
        if method == "REML":
            P = Vi_ - Vi_ @ X @ G @ X.T @ Vi_
            r = int(np.linalg.matrix_rank(X)) if X.shape[1] else 0
            # log pseudo-determinant of X'V^-1X over its non-redundant part
            ev = np.linalg.eigvalsh(XtVX) if X.shape[1] else np.array([])
            ld2 = float(np.sum(np.log(ev[ev > ev.max() * 1e-10]))) if len(ev) else 0.0
            ll = -0.5 * ((n - r) * math.log(2 * math.pi) + logdet + ld2 + float(y @ P @ y))
            M, res = P, P @ y
        else:
            res_ = y - X @ beta
            ll = -0.5 * (n * math.log(2 * math.pi) + logdet + float(res_ @ Vi_ @ res_))
            M, res = Vi_, Vi_ @ res_
        return M, res, ll, beta

    hist = []
    M, res, ll, beta = parts(th)
    hist.append([0, -2 * ll] + list(th))
    for it in range(1, maxit + 1):
        MV = [M @ Vi for Vi in allV]
        score = np.array([-0.5 * np.trace(mv) + 0.5 * float(res @ Vi @ res) for mv, Vi in zip(MV, allV)])
        info = np.array([[0.5 * np.sum(MV[i] * MV[j].T) for j in range(k + 1)] for i in range(k + 1)])
        step = np.linalg.pinv(info) @ score
        rho = 1.0
        for _ in range(11):
            nt = th + rho * step
            nt[:k] = np.maximum(nt[:k], 0.0)
            nt[k] = max(nt[k], 1e-10)
            try:
                M2, res2, ll2, beta2 = parts(nt)
            except np.linalg.LinAlgError:
                rho /= 2
                continue
            if ll2 >= ll - 1e-10:
                break
            rho /= 2
        change = np.max(np.abs(nt - th) / np.maximum(np.abs(th), 1e-8))
        dll = abs(ll2 - ll)
        th, M, res, ll, beta = nt, M2, res2, ll2, beta2
        hist.append([it, -2 * ll] + list(th))
        if change < conv or dll < conv * max(1, abs(ll)):
            break
    MV = [M @ Vi for Vi in allV]
    info = np.array([[0.5 * np.sum(MV[i] * MV[j].T) for j in range(k + 1)] for i in range(k + 1)])
    return th, info, -2 * ll, hist, beta


def _minque(y, X, Vs, prior):
    n = len(y)
    allV = Vs + [np.eye(n)]
    V0 = sum(p * Vi for p, Vi in zip(prior, allV))
    V0i = np.linalg.inv(V0)
    G = np.linalg.pinv(X.T @ V0i @ X) if X.shape[1] else np.zeros((0, 0))
    R = V0i - (V0i @ X @ G @ X.T @ V0i if X.shape[1] else 0)
    RV = [R @ Vi for Vi in allV]
    S = np.array([[np.sum(RV[i] * RV[j].T) for j in range(len(allV))] for i in range(len(allV))])
    Ry = R @ y
    q = np.array([float(Ry @ Vi @ Ry) for Vi in allV])
    return np.linalg.solve(S, q)


def varcomp(eng, rest, b):
    """VARCOMP y BY f1 f2 [WITH x] /RANDOM=f2 /METHOD=MINQUE(1)|MINQUE(0)|ML|REML|SSTYPE(1)|SSTYPE(3)
    /DESIGN=f1 f2 f1*f2 /INTERCEPT=INCLUDE|EXCLUDE /PRINT=HISTORY SS EMS /CRITERIA=ITERATE(50) CONVERGE(1e-8)"""
    ds = eng.ds
    head, _, tail = rest.partition("/")
    deps, facs, covs = _main_vars(eng, head)
    if len(deps) != 1 or not facs:
        raise SyntaxError_("VARCOMP needs: dependent BY factors [WITH covariates]")
    dep = deps[0]
    d = sub_dict("/" + tail) if tail else {}
    rand = eng.varlist(tokens(_body(d, "RANDOM")))
    if not rand:
        raise SyntaxError_("VARCOMP needs /RANDOM=factor(s)")
    if any(r not in facs for r in rand):
        raise SyntaxError_("Random factors must be listed after BY")
    mt = _body(d, "METHOD").upper().replace(" ", "") or "MINQUE(1)"
    if mt.startswith("MINQUE"):
        method = "MINQUE0" if "(0)" in mt else "MINQUE1"
    elif mt.startswith("SSTYPE"):
        method = "SS3" if "(3)" in mt or mt == "SSTYPE" else "SS1"
    elif mt in ("ML", "REML"):
        method = mt
    else:
        raise SyntaxError_("METHOD must be MINQUE(0|1), ML, REML or SSTYPE(1|3)")
    intercept = "EXCLUDE" not in _kw(d, "INTERCEPT")
    crit = _body(d, "CRITERIA")
    maxit = int(_opt(crit, "ITERATE", 50))
    conv = _opt(crit, "CONVERGE", 1e-8)
    prints = _kw(d, "PRINT")
    if _body(d, "DESIGN").strip():
        terms = []
        for part in re.split(r"\s+", re.sub(r"\s*(\*|\bBY\b)\s*", "*", _body(d, "DESIGN").strip(), flags=re.I)):
            if part:
                terms.append(tuple(eng.var(x) for x in part.split("*")))
    else:
        terms = [t for k in range(1, len(facs) + 1) for t in itertools.combinations(facs, k)] + [(c,) for c in covs]
    rterms = [t for t in terms if any(v in rand for v in t)]
    fterms = [t for t in terms if t not in rterms]
    if any(any(v in covs for v in t) for t in rterms):
        raise SyntaxError_("VARCOMP: a random term cannot contain a covariate")

    def tname(t):
        return "*".join(ds.var_label(v) for v in t)
    for desc, g in ds.groups():
        data = _model_data(eng, ds, g, dep, facs, covs, numeric_dep=True)
        n = len(data)
        if n < 3:
            b.text("Warning", T("VARCOMP: too few cases", desc))
            continue
        if method not in ("SS1", "SS3") and n > 2500:
            raise SyntaxError_("VARCOMP ML/REML/MINQUE: more than 2500 cases; use METHOD=SSTYPE(1) or (3)")
        levs = {v: sorted(data[v].unique()) for v in facs}
        y = data[dep].to_numpy(float)
        if fterms:
            X = _ind_design(data, facs, covs, levs, intercept, fterms)[0]
        else:
            X = np.ones((n, 1)) if intercept else np.empty((n, 0))
        Zs = [_indicator(data, t) for t in rterms]
        Vs = [Z @ Z.T for Z in Zs]
        comp = [f"Var({tname(t)})" for t in rterms] + ["Var(Error)"]
        foot = [f"Dependent variable: {ds.var_label(dep)}",
                "Method: " + {"MINQUE0": "Minimum Norm Quadratic Unbiased Estimation (weight 0 for random effects)",
                              "MINQUE1": "Minimum Norm Quadratic Unbiased Estimation (weight 1 for random effects)",
                              "ML": "Maximum Likelihood Estimate", "REML": "Restricted Maximum Likelihood Estimate",
                              "SS1": "ANOVA (Type I Sum of Squares)", "SS3": "ANOVA (Type III Sum of Squares)"}[method]]
        b.table(T("Factor Level Information", desc), ["Factor", "Levels", "N"],
                [[ds.var_label(v), fi(len(levs[v])), fi(n)] for v in facs])
        if method in ("MINQUE0", "MINQUE1"):
            prior = ([0.0] * len(Vs) + [1.0]) if method == "MINQUE0" else [1.0] * (len(Vs) + 1)
            est = _minque(y, X, Vs, prior)
            b.table(T("Variance Estimates", desc), ["Component", "Estimate"], [[c, f(e, 4)] for c, e in zip(comp, est)],
                    footnotes=foot)
        elif method in ("ML", "REML"):
            st0 = _minque(y, X, Vs, [0.0] * len(Vs) + [1.0])
            st0 = np.maximum(st0, 1e-4 * max(np.var(y), 1e-8))
            est, info, m2ll, hist, beta = _reml_ml(y, X, Vs, method, maxit, conv, st0)
            cov = np.linalg.pinv(info)
            b.table(T("Variance Estimates", desc), ["Component", "Estimate"], [[c, f(e, 4)] for c, e in zip(comp, est)],
                    footnotes=foot + [f"-2 {'Restricted ' if method == 'REML' else ''}Log Likelihood = {f(m2ll, 3)}"])
            b.table(T("Asymptotic Covariance Matrix", desc), [""] + comp,
                    [[c] + [f(cov[i, j], 4) for j in range(len(comp))] for i, c in enumerate(comp)])
            if "HISTORY" in prints:
                b.table(T("Iteration History", desc), ["Iteration", "-2 Log Likelihood"] + comp,
                        [[fi(h[0]), f(h[1], 4)] + [f(v, 4) for v in h[2:]] for h in hist])
        else:
            allterms = fterms + rterms if method == "SS1" else terms
            Xa, names, tcols, full = _ind_design(data, facs, covs, levs, intercept, allterms)
            Pfull, rfull = _proj(Xa)
            dfe = n - rfull
            if dfe <= 0:
                raise SyntaxError_("VARCOMP: no degrees of freedom for error")
            SSE = float(y @ (np.eye(n) - Pfull) @ y)
            MSE = SSE / dfe
            As, dfs = {}, {}
            if method == "SS1":
                Pprev, rprev = _proj(Xa[:, :1]) if intercept else (np.zeros((n, n)), 0)
                for t in allterms:
                    cols = (list(range(1)) if intercept else []) + sorted(c for u in allterms[:allterms.index(t) + 1] for c in tcols[u])
                    Pc, rc = _proj(Xa[:, cols])
                    As[t], dfs[t] = Pc - Pprev, rc - rprev
                    Pprev, rprev = Pc, rc
            else:
                Gm = np.linalg.pinv(Xa.T @ Xa)
                for t in allterms:
                    L = _type3_L(data, facs, covs, levs, allterms, t, intercept, Xa.shape[1], tcols)
                    L = L[np.abs(L).sum(1) > 1e-12] if len(L) else L
                    if not len(L):
                        As[t], dfs[t] = np.zeros((n, n)), 0
                        continue
                    LGL = L @ Gm @ L.T
                    As[t] = Xa @ Gm @ L.T @ np.linalg.pinv(LGL) @ L @ Gm @ Xa.T
                    dfs[t] = int(np.linalg.matrix_rank(LGL))
            rows_ss, ems_rows = [], []
            C = np.zeros((len(rterms) + 1, len(rterms) + 1))
            msv = np.zeros(len(rterms) + 1)
            for t in allterms:
                A, dft = As[t], dfs[t]
                ss = float(y @ A @ y)
                ms = ss / dft if dft else float("nan")
                coefs = [float(np.sum(A * V)) / dft if dft else 0.0 for V in Vs]
                fixed_in = [u for u in fterms if dft and np.linalg.norm(A @ Xa[:, tcols[u]]) > 1e-8 * max(1, np.linalg.norm(Xa))]
                ems = " + ".join([f"{c:.3f} Var({tname(u)})" for c, u in zip(coefs, rterms) if abs(c) > 1e-9] +
                                 ["Var(Error)"] + [f"Q({tname(u)})" for u in fixed_in])
                rows_ss.append([tname(t), f(ss, 3), fi(dft), f(ms, 3)])
                ems_rows.append([tname(t), ems])
                if t in rterms:
                    i = rterms.index(t)
                    C[i, :len(rterms)] = coefs
                    C[i, -1] = 1.0
                    msv[i] = ms
                    if fixed_in:
                        foot.append(f"Q({', '.join(tname(u) for u in fixed_in)}) appears in E(MS) of {tname(t)}; "
                                    "its estimate assumes that quadratic term is zero.")
            C[-1, -1] = 1.0
            msv[-1] = MSE
            rows_ss.append(["Error", f(SSE, 3), fi(dfe), f(MSE, 3)])
            ems_rows.append(["Error", "Var(Error)"])
            est = np.linalg.lstsq(C, msv, rcond=None)[0]
            b.table(T("Variance Estimates", desc), ["Component", "Estimate"], [[c, f(e, 4)] for c, e in zip(comp, est)],
                    footnotes=foot + ["Negative estimates are reported as computed (the ANOVA method does not truncate)."]
                    + (["Type I: fixed terms are entered before random terms."] if method == "SS1" else []))
            b.table(T(f"ANOVA (Type {'I' if method == 'SS1' else 'III'} Sum of Squares)", desc),
                    ["Source", "Sum of Squares", "df", "Mean Square"], rows_ss)
            b.table(T("Expected Mean Squares", desc), ["Source", "Expected Mean Square"], ems_rows,
                    footnotes=["Q(term) is the quadratic term of a fixed effect."])


# ================================================================ MULTIPLE IMPUTATION
def _design(df, preds, cat):
    cols, names = [np.ones(len(df))], ["(Intercept)"]
    for v in preds:
        if cat[v]:
            levs = sorted(pd.unique(df[v].dropna()))
            for lv in levs[:-1]:
                cols.append((df[v] == lv).to_numpy(float))
                names.append(f"{v}={lv}")
        else:
            cols.append(df[v].to_numpy(float))
            names.append(v)
    X = np.column_stack(cols)
    keep = [0] + [j for j in range(1, X.shape[1]) if np.ptp(X[:, j]) > 0]
    return X[:, keep]


def _mlogit(y_codes, X, K, maxit=50):
    n, p = X.shape
    B = np.zeros((p, K - 1))
    Y = np.zeros((n, K))
    Y[np.arange(n), y_codes] = 1.0
    for _ in range(maxit):
        E = np.exp(np.clip(X @ B, -50, 50))
        P = E / (1 + E.sum(1, keepdims=True))
        g = (X.T @ (Y[:, :K - 1] - P)).ravel(order="F")
        H = np.zeros((p * (K - 1), p * (K - 1)))
        for a in range(K - 1):
            for c in range(K - 1):
                w = P[:, a] * ((a == c) - P[:, c])
                H[a * p:(a + 1) * p, c * p:(c + 1) * p] = (X.T * w) @ X
        H += np.eye(len(H)) * 1e-6
        step = np.linalg.solve(H, g)
        B = B + step.reshape((p, K - 1), order="F")
        if np.max(np.abs(step)) < 1e-8:
            break
    return B, np.linalg.inv(H)


def _impute_one(rng, y, X, miss, kind, cat_levels, mn, mx, rnd, notes, vname):
    """Draw imputations for y[miss] given complete predictor matrix X (all rows)."""
    obs = ~miss
    Xo, yo, Xm = X[obs], y[obs], X[miss]
    if kind in ("LINEAR", "PMM"):
        XtX_i = np.linalg.pinv(Xo.T @ Xo)
        bh = XtX_i @ Xo.T @ yo
        res = yo - Xo @ bh
        dfr = max(len(yo) - np.linalg.matrix_rank(Xo), 1)
        try:
            Lc = np.linalg.cholesky(XtX_i + np.eye(len(XtX_i)) * 1e-12)
        except np.linalg.LinAlgError:
            Lc = np.diag(np.sqrt(np.maximum(np.diag(XtX_i), 0)))
        for _ in range(50):
            s2 = float(res @ res) / rng.chisquare(dfr)
            sg = math.sqrt(s2)
            bs = bh + sg * Lc @ rng.standard_normal(len(bh))
            if kind == "PMM":
                po, pm = Xo @ bh, Xm @ bs
                idx = np.abs(po[None, :] - pm[:, None]).argmin(1)
                return yo[idx]
            mu = Xm @ bs
            out = mu + sg * rng.standard_normal(len(mu))
            if mn is None and mx is None:
                break
            bad = np.zeros(len(out), bool)
            for _ in range(50):
                bad = ((mn is not None) & (out < (mn if mn is not None else -np.inf))) | \
                      ((mx is not None) & (out > (mx if mx is not None else np.inf)))
                if not bad.any():
                    break
                out[bad] = mu[bad] + sg * rng.standard_normal(bad.sum())
            if not bad.any():
                break
        else:
            notes.add(f"{vname}: some draws stayed outside the constraint range and were clipped.")
            out = np.clip(out, mn if mn is not None else -np.inf, mx if mx is not None else np.inf)
        if mn is not None or mx is not None:
            out = np.clip(out, mn if mn is not None else -np.inf, mx if mx is not None else np.inf)
        if rnd:
            out = np.round(out / rnd) * rnd
        return out
    # logistic (binary or multinomial), last category = reference
    K = len(cat_levels)
    codes = np.searchsorted(cat_levels, yo)
    B, V = _mlogit(codes, Xo, K)
    try:
        Lc = np.linalg.cholesky((V + V.T) / 2 + np.eye(len(V)) * 1e-10)
    except np.linalg.LinAlgError:
        Lc = np.diag(np.sqrt(np.maximum(np.diag(V), 0)))
    bs = B.ravel(order="F") + Lc @ rng.standard_normal(B.size)
    Bs = bs.reshape(B.shape, order="F")
    E = np.exp(np.clip(Xm @ Bs, -50, 50))
    P = np.column_stack([E, np.ones(len(Xm))]) / (1 + E.sum(1, keepdims=True))
    u = rng.uniform(size=len(Xm))
    k = (P.cumsum(1) < u[:, None]).sum(1)
    return np.asarray(cat_levels)[np.minimum(k, K - 1)]


def multiple_imputation(eng, rest, b):
    """MULTIPLE IMPUTATION vars /IMPUTE METHOD=AUTO|FCS|MONOTONE NIMPUTATIONS=5 MAXITER=10
    SCALEMODEL=LINEAR|PMM /CONSTRAINTS v(MIN=0 MAX=100 RND=1 ROLE=BOTH|IND|DEP) /SEED=n
    /OUTFILE IMPUTATIONS='stacked.sav'"""
    ds = eng.ds
    head, _, tail = rest.partition("/")
    vars_ = eng.varlist(tokens(head))
    if len(vars_) < 2:
        raise SyntaxError_("MULTIPLE IMPUTATION needs at least two variables")
    d = sub_dict("/" + tail) if tail else {}
    imp = _body(d, "IMPUTE").upper()
    method = (re.search(r"METHOD\s*=\s*(\w+)", imp) or [None, "AUTO"])[1]
    if method == "NONE":
        method = "NONE"
    m = int(_opt(imp, "NIMPUTATIONS", 5))
    maxit = int(_opt(imp, "MAXITER", 10))
    scalemodel = "PMM" if re.search(r"SCALEMODEL\s*=\s*PMM", imp) else "LINEAR"
    ms_ = re.search(r"\d+", _body(d, "SEED"))
    seed = int(ms_.group(0)) if ms_ else int(_opt(imp, "SEED", 2000000))
    cons = {}
    for mm in re.finditer(r"(\S+?)\s*\(([^)]*)\)", _body(d, "CONSTRAINTS")):
        v = eng.var(mm.group(1))
        body = mm.group(2).upper()
        cons[v] = dict(mn=_opt(body, "MIN"), mx=_opt(body, "MAX"), rnd=_opt(body, "RND"),
                       role=(re.search(r"ROLE\s*=\s*(\w+)", body) or [None, "BOTH"])[1])
    act = ds.active()
    cat = {v: ds.vars[v].type != "numeric" or ds.vars[v].measure in ("nominal", "ordinal") for v in vars_}
    cols = {v: (ds.clean(v, act) if cat[v] else ds.numeric(v, act)) for v in vars_}
    D = pd.DataFrame(cols)
    miss = D.isna()
    nmiss = miss.sum()
    imputable = [v for v in vars_ if nmiss[v] > 0 and cons.get(v, {}).get("role", "BOTH") != "IND"]
    for v in imputable:
        if nmiss[v] == len(D):
            raise SyntaxError_(f"MULTIPLE IMPUTATION: {v} has no observed values")
    # missing-value summaries
    ncase = len(D)
    inc_cases = int(miss.any(axis=1).sum())
    b.table("Overall Summary of Missing Values", ["", "Complete", "Incomplete", "Total"],
            [["Variables", fi(int((nmiss == 0).sum())), fi(int((nmiss > 0).sum())), fi(len(vars_))],
             ["Cases", fi(ncase - inc_cases), fi(inc_cases), fi(ncase)],
             ["Values", fi(int(D.size - miss.values.sum())), fi(int(miss.values.sum())), fi(int(D.size))]])
    vrows = []
    for v in vars_:
        x = D[v].dropna()
        vrows.append([ds.var_label(v), fi(nmiss[v]), pct(100 * nmiss[v] / max(ncase, 1)), fi(len(x)),
                      f(pd.to_numeric(x).mean(), 3) if not cat[v] else "", f(pd.to_numeric(x).std(), 3) if not cat[v] else ""])
    b.table("Variable Summary", ["", "Missing N", "Missing Percent", "Valid N", "Mean", "Std. Deviation"], vrows)
    if method == "NONE" or not imputable:
        b.text("Multiple Imputation", "No values imputed." if imputable else "No variable has missing values to impute.")
        return
    # monotone check (variables ordered by number of missing values)
    order = sorted(imputable, key=lambda v: nmiss[v])
    full_order = [v for v in vars_ if v not in imputable] + order
    Mi = miss[full_order].to_numpy()
    monotone = bool(np.all(np.diff(Mi.astype(int), axis=1) >= 0))
    if method == "AUTO":
        method = "MONOTONE" if monotone else "FCS"
    if method == "MONOTONE" and not monotone:
        raise SyntaxError_("The missing-value pattern is not monotone; use METHOD=FCS")
    rng = np.random.default_rng(seed)
    kind = {v: ("LOGISTIC" if cat[v] else scalemodel) for v in imputable}
    levels = {v: np.array(sorted(D[v].dropna().unique())) for v in imputable if cat[v]}
    preds = {v: [u for u in vars_ if u != v and cons.get(u, {}).get("role", "BOTH") != "DEP"] for v in imputable}
    notes = set()
    results, trace = [], {v: [] for v in imputable if not cat[v]}
    for imp_i in range(m):
        cur = D.copy()
        if method == "FCS":
            for v in vars_:
                if nmiss[v] == 0:
                    continue
                mk = miss[v].to_numpy()
                obsv = D[v].dropna()
                if cat[v] or v not in imputable:
                    if cat[v]:
                        pr = obsv.value_counts(normalize=True)
                        cur.loc[mk, v] = rng.choice(pr.index.to_numpy(), size=mk.sum(), p=pr.to_numpy())
                    else:
                        cur.loc[mk, v] = rng.choice(obsv.to_numpy(float), size=mk.sum())
                else:
                    o = obsv.to_numpy(float)
                    cur.loc[mk, v] = np.clip(rng.normal(o.mean(), o.std(ddof=1) if len(o) > 1 else 0, mk.sum()), o.min(), o.max())
            its = maxit
        else:
            its = 1
        tr = {v: [] for v in trace}
        for it in range(its):
            for v in (order if method == "MONOTONE" else imputable):
                mk = miss[v].to_numpy()
                pv = preds[v] if method == "FCS" else [u for u in preds[v] if u in full_order[:full_order.index(v)]]
                rows = np.ones(len(cur), bool) if method == "FCS" else ~cur[pv].isna().any(axis=1).to_numpy() if pv else np.ones(len(cur), bool)
                X = _design(cur, pv, cat) if pv else np.ones((len(cur), 1))
                yv = cur[v].to_numpy(object if cat[v] else float)
                c = cons.get(v, {})
                vals = _impute_one(rng, yv if cat[v] else yv.astype(float), X, mk & rows, kind[v], levels.get(v),
                                   c.get("mn"), c.get("mx"), c.get("rnd"), notes, v)
                cur.loc[mk & rows, v] = vals
                if v in tr:
                    iv = cur.loc[mk, v].to_numpy(float)
                    tr[v].append((iv.mean(), iv.std(ddof=1) if len(iv) > 1 else 0.0))
        for v in tr:
            trace[v].append(tr[v])
        results.append(cur[imputable].copy())
    # tables
    spec = [["Imputation Method", "Fully Conditional Specification" if method == "FCS" else "Monotone"],
            ["Number of Imputations", fi(m)], ["Model for Scale Variables", "Predictive Mean Matching" if scalemodel == "PMM" else "Linear Regression"],
            ["Interactions Included in Models", "(none)"]]
    if method == "FCS":
        spec.append(["Maximum Iterations", fi(maxit)])
    spec.append(["Random seed", fi(seed)])
    b.table("Imputation Specifications", ["", "Value"], spec)
    b.table("Imputation Results", ["", "Value"],
            [["Imputation Method", "Fully Conditional Specification" if method == "FCS" else "Monotone"],
             ["Dependent Variables Imputed", ", ".join(ds.var_label(v) for v in (order if method == "MONOTONE" else imputable))],
             ["Not Imputed (no missing values)", ", ".join(ds.var_label(v) for v in vars_ if nmiss[v] == 0) or "(none)"],
             ["Imputation Sequence", ", ".join(ds.var_label(v) for v in (full_order if method == "MONOTONE" else vars_))]])
    mrows = []
    for v in imputable:
        typ = {"LINEAR": "Linear Regression", "PMM": "Predictive Mean Matching", "LOGISTIC": "Logistic Regression"}[kind[v]]
        pv = preds[v] if method == "FCS" else [u for u in preds[v] if u in full_order[:full_order.index(v)]]
        mrows.append([ds.var_label(v), typ, ", ".join(ds.var_label(u) for u in pv) or "(constant)", fi(nmiss[v]), fi(nmiss[v] * m)])
    b.table("Imputation Models", ["", "Type", "Effects", "Missing Values", "Imputed Values"], mrows,
            footnotes=sorted(notes) + (["Cases excluded by the filter are not imputed."] if ds.filter_var else []) +
            (["Case weights are not used by the imputation models."] if ds.weight_var else []))
    for v in imputable:
        mk = miss[v].to_numpy()
        if cat[v]:
            levs_ = levels[v]
            rows = [["Original Data", ""] + [fi(int((D[v] == l).sum())) for l in levs_]]
            for i, r_ in enumerate(results):
                iv = r_.loc[mk, v]
                rows.append([str(i + 1), "Imputed Values"] + [fi(int((iv == l).sum())) for l in levs_])
                rows.append(["", "Complete Data After Imputation"] + [fi(int((r_[v] == l).sum())) for l in levs_])
            b.table(f"Descriptive Statistics — {ds.var_label(v)}", ["Imputation", "Data"] + [str(ds.value_label(v, l)) for l in levs_],
                    rows, stub=2)
        else:
            o = D[v].dropna().to_numpy(float)
            rows = [["Original Data", "", fi(len(o)), f(o.mean(), 3), f(o.std(ddof=1), 3), f(o.min(), 3), f(o.max(), 3)]]
            for i, r_ in enumerate(results):
                iv = r_.loc[mk, v].to_numpy(float)
                cv = r_[v].to_numpy(float)
                rows.append([str(i + 1), "Imputed Values", fi(len(iv)), f(iv.mean(), 3), f(iv.std(ddof=1) if len(iv) > 1 else 0, 3),
                             f(iv.min(), 3), f(iv.max(), 3)])
                rows.append(["", "Complete Data After Imputation", fi(len(cv)), f(cv.mean(), 3), f(cv.std(ddof=1), 3),
                             f(cv.min(), 3), f(cv.max(), 3)])
            b.table(f"Descriptive Statistics — {ds.var_label(v)}", ["Imputation", "Data", "N", "Mean", "Std. Deviation",
                                                                   "Minimum", "Maximum"], rows, stub=2)
    if method == "FCS":
        for v in list(trace)[:4]:
            b.chart({"type": "lines", "series": [{"name": f"Imputation {i + 1}", "x": list(range(1, len(tr) + 1)),
                                                  "y": [t[0] for t in tr], "marker": True} for i, tr in enumerate(trace[v])],
                     "title": f"Mean of imputed values by iteration — {ds.var_label(v)}", "xlabel": "Iteration", "ylabel": "Mean"})
    # store the imputations (only the imputed columns, aligned to the dataset rows)
    store = []
    for r_ in results:
        fr = {}
        for v in imputable:
            col = ds.df[v].copy()
            mk = miss[v]
            newv = r_.loc[mk, v]
            col.loc[newv.index] = pd.to_numeric(newv, errors="coerce") if ds.vars[v].type == "numeric" else newv.astype(str)
            fr[v] = col
        store.append(pd.DataFrame(fr))
    eng._mi = dict(index=ds.df.index.copy(), nrows=len(ds.df), cols=imputable, frames=store, m=m)
    out = re.search(r"IMPUTATIONS\s*=\s*['\"]([^'\"]+)['\"]", _body(d, "OUTFILE"), re.I)
    if out:
        from .data import Dataset, Var
        stacked = [ds.df.assign(Imputation_=0.0)]
        for i, fr in enumerate(store):
            dd = ds.df.copy()
            for v in imputable:
                dd[v] = fr[v]
            stacked.append(dd.assign(Imputation_=float(i + 1)))
        sdf = pd.concat(stacked, ignore_index=True)
        sdf = sdf[["Imputation_"] + [c for c in sdf.columns if c != "Imputation_"]]
        vars2 = {"Imputation_": Var("Imputation_", "numeric", "F4.0", "Imputation Number", measure="nominal")}
        vars2.update(ds.vars)
        Dataset(sdf, vars2).save(out.group(1))
        b.text("Multiple Imputation", f"Stacked data (original + {m} imputations, variable Imputation_) saved to {out.group(1)}.")
    b.text("Multiple Imputation", f"{m} imputations are kept for this session. Run MIPOOL (Analyze > Multiple imputation > "
                                  "Pool analyses) and then any analysis to get results pooled by Rubin's rules.")


def mipool_cmd(eng, rest, b):
    on = "OFF" not in rest.upper()
    if on and not getattr(eng, "_mi", None):
        raise SyntaxError_("MIPOOL: run MULTIPLE IMPUTATION first")
    eng._mi_pool = on
    b.text("Multiple Imputation", "Pooling is ON: analyses run on every imputation and are pooled." if on else "Pooling is OFF.")


SKIP_POOL = {"multiple_imputation", "varcomp"}


def _num(c):
    s = str(c).strip().replace("%", "")
    if s.startswith("<"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def run_pooled(eng, fn, rest, block, mi):
    from .output import Block
    ds = eng.ds
    if len(ds.df) != mi["nrows"] or not ds.df.index.equals(mi["index"]):
        eng._mi_pool = False
        raise SyntaxError_("The data changed shape since MULTIPLE IMPUTATION; pooling was switched off. Impute again.")
    block.text("Multiple Imputation", "Original data (cases with missing values handled by the procedure's own rules):")
    fn(eng, rest, block)
    if fn.__name__ in SKIP_POOL:
        return
    rest_r = re.sub(r"/\s*(SAVE|OUTFILE|CASEWISE|RESIDUALS)\b[^/]*", "", rest, flags=re.I)
    orig, old_cb = ds.df, eng.on_data_change
    outs = []
    try:
        eng.on_data_change = None
        for fr in mi["frames"]:
            dd = orig.copy()
            for v in mi["cols"]:
                dd[v] = fr[v]
            ds.df = dd
            sb = Block("mi", "")
            fn(eng, rest_r, sb)
            outs.append([it for it in sb.items if it.kind == "table"])
    finally:
        ds.df = orig
        eng.on_data_change = old_cb
    m = len(outs)
    base = outs[0]
    for ti, it in enumerate(base):
        same = [o[ti] for o in outs if ti < len(o) and o[ti].title == it.title and len(o[ti].rows) == len(it.rows)]
        if len(same) != m:
            continue
        cols = it.columns
        se_c = next((j for j, c in enumerate(cols) if str(c).strip().lower().startswith("std. error")), None)
        stub = max(1, it.stub)
        if se_c is not None and se_c > stub:
            est_c = se_c - 1
            df_c = next((j for j, c in enumerate(cols) if str(c).strip() == "df"), None)
            rows = []
            for ri, r in enumerate(it.rows):
                q = [_num(o.rows[ri][est_c]) if est_c < len(o.rows[ri]) else None for o in same]
                u = [_num(o.rows[ri][se_c]) if se_c < len(o.rows[ri]) else None for o in same]
                if any(x is None for x in q) or any(x is None for x in u):
                    continue
                q, u = np.array(q), np.array(u) ** 2
                Q, U = q.mean(), u.mean()
                B = q.var(ddof=1) if m > 1 else 0.0
                Tv = U + (1 + 1 / m) * B
                r_ = (1 + 1 / m) * B / U if U > 0 else float("inf")
                nu = (m - 1) * (1 + 1 / r_) ** 2 if B > 0 and U > 0 else float("inf")
                if df_c is not None and not np.isfinite(nu):
                    nu = _num(r[df_c]) or nu  # no between-imputation variance: complete-data df
                fmi = (r_ + 2 / (nu + 3)) / (r_ + 1) if np.isfinite(nu) and np.isfinite(r_) else (0.0 if B == 0 else 1.0)
                re_ = 1 / (1 + fmi / m)
                se = math.sqrt(Tv)
                tval = Q / se if se > 0 else float("nan")
                dist = st.t(nu) if np.isfinite(nu) else st.norm
                pval = 2 * dist.sf(abs(tval)) if np.isfinite(tval) else float("nan")
                crit = dist.ppf(0.975)
                lab = " / ".join(str(c) for c in r[:stub] if str(c).strip())
                rows.append([lab, f(Q, 4), f(se, 4), f(tval, 3), f(nu, 1) if np.isfinite(nu) else "∞", fp(pval),
                             f(Q - crit * se, 4), f(Q + crit * se, 4), f(fmi, 3), f(r_, 3), f(re_, 3)])
            if rows:
                block.table(f"Pooled {it.title}", ["Parameter", str(cols[est_c]), "Std. Error", "t", "df", "Sig.",
                                                    "95% CI Lower", "95% CI Upper", "Fraction Missing Info.",
                                                    "Relative Increase Variance", "Relative Efficiency"], rows,
                            footnotes=[f"Pooled over {m} imputations by Rubin's rules."])
            continue
        rows, nnum = [], 0
        for ri, r in enumerate(it.rows):
            nr = list(r[:stub])
            for ci in range(stub, len(r)):
                vals = [_num(o.rows[ri][ci]) if ci < len(o.rows[ri]) else None for o in same]
                if all(v is not None for v in vals) and str(cols[ci] if ci < len(cols) else "").strip() not in ("Sig.", "Sig. (2-tailed)"):
                    mv = float(np.mean(vals))
                    dec = len(str(r[ci]).split(".")[1]) if "." in str(r[ci]) else 0
                    nr.append(f"{mv:.{dec}f}")
                    nnum += 1
                else:
                    nr.append("" if str(cols[ci] if ci < len(cols) else "").startswith("Sig") else r[ci])
            rows.append(nr)
        if not nnum:
            continue
        block.table(f"Pooled {it.title}", cols, rows, footnotes=[f"Average over {m} imputations (no standard error to pool; "
                                                                 "significance values are not pooled)."], stub=it.stub)
