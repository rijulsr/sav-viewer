"""GLM multivariate (MANOVA) and repeated measures, and MIXED (linear mixed models)."""

import itertools
import math
import re

import numpy as np
import pandas as pd
from scipy import linalg as sla, optimize, stats as st

from .stats import T, conf_level, f, fi, first, fp, levels
from .stats2 import _kw, _sum_code, _zc
from .stats3 import _ind_design, _labels, _main_vars, _type3_L, many_levels
from .syntax import SyntaxError_, sub_dict, tokens
from .data import exp as safe_exp


# ================================================================ shared helpers
def _sum_design(data, facs, covs, levs, terms):
    n = len(data)
    blocks, tcols, start = [np.ones((n, 1))], {}, 1
    for term in terms:
        M = np.ones((n, 1))
        for v in term:
            if v in facs:
                S = _sum_code(data[v].to_numpy(), levs[v])
                M = np.einsum("ni,nj->nij", M, S).reshape(n, -1)
            else:
                M = M * data[v].to_numpy(float)[:, None]
        blocks.append(M)
        tcols[term] = list(range(start, start + M.shape[1]))
        start += M.shape[1]
    return np.hstack(blocks), tcols


def _sscp_resid(X, Y):
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    R = Y - X @ B
    return R.T @ R, np.linalg.matrix_rank(X)


def _mv_tests(H, E, dfh, dfe):
    """Pillai, Wilks, Hotelling, Roy with the standard F approximations."""
    p = H.shape[0]
    ev = np.sort(np.clip(np.real(np.linalg.eigvals(np.linalg.solve(E, H))), 0, None))[::-1]
    s = max(1, min(p, dfh))
    ev = ev[:s]
    m = (abs(p - dfh) - 1) / 2
    nn = (dfe - p - 1) / 2
    V = float((ev / (1 + ev)).sum())
    L = float(np.prod(1 / (1 + ev)))
    Tt = float(ev.sum())
    th = float(ev[0]) if len(ev) else 0.0
    df1, df2 = s * (2 * m + s + 1), s * (2 * nn + s + 1)
    out = [("Pillai's Trace", V, (df2 / df1) * V / (s - V) if s - V > 0 else float("nan"), df1, df2, V / s)]
    t = math.sqrt((p ** 2 * dfh ** 2 - 4) / (p ** 2 + dfh ** 2 - 5)) if p ** 2 + dfh ** 2 - 5 > 0 else 1.0
    w = dfe + dfh - (p + dfh + 1) / 2
    d1, d2 = p * dfh, w * t - (p * dfh - 2) / 2
    Lt = L ** (1 / t)
    out.append(("Wilks' Lambda", L, (1 - Lt) / Lt * d2 / d1 if Lt > 0 else float("nan"), d1, d2, 1 - L ** (1 / s)))
    d2h = 2 * (s * nn + 1)
    out.append(("Hotelling's Trace", Tt, d2h * Tt / (s ** 2 * (2 * m + s + 1)), df1, d2h, (Tt / s) / (Tt / s + 1)))
    r = max(p, dfh)
    out.append(("Roy's Largest Root", th, th * (dfe - r + dfh) / r, r, dfe - r + dfh, th / (1 + th)))
    return out, s == 1


def _contrasts(k, kind="POLYNOMIAL"):
    """Orthonormal k x (k-1) within-subject contrast matrix (tests are basis-invariant)."""
    if kind == "POLYNOMIAL":
        x = np.arange(1, k + 1, dtype=float)
        Q, _ = np.linalg.qr(np.vander(x - x.mean(), k, increasing=True))
        Q = Q[:, 1:]
        return Q * np.sign(Q[-1])
    C = np.vstack([np.eye(k - 1), -np.ones((1, k - 1))])
    Q, _ = np.linalg.qr(C - C.mean(axis=0))
    return Q


POLY_NAMES = ["Linear", "Quadratic", "Cubic", "Order 4", "Order 5", "Order 6", "Order 7", "Order 8", "Order 9"]


def _term_name(ds, term):
    return " * ".join(ds.var_label(v) for v in term)


def _terms(eng, d, facs, covs):
    design = first(d, "DESIGN").strip()
    if design:
        return [tuple(eng.var(v) for v in t.split("*") if v)
                for t in re.sub(r"\s*\*\s*", "*", re.sub(r"(?i)\s+BY\s+", "*", design)).split()]
    return [tuple(c) for k in range(1, len(facs) + 1) for c in itertools.combinations(facs, k)] + [(c,) for c in covs]


# ================================================================ GLM
def glm(eng, rest, b):
    """One dependent and no WSFACTOR -> univariate GLM; otherwise multivariate / repeated measures."""
    from . import stats2
    d = sub_dict(rest)
    deps, _, _ = _main_vars(eng, first(d, ""))
    if len(deps) == 1 and "WSFACTOR" not in d:
        return stats2.unianova(eng, rest, b)
    return glm_mv(eng, rest, b)


def glm_mv(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    deps, facs, covs = _main_vars(eng, first(d, ""))
    for v in deps:
        if ds.vars[v].type == "string":
            raise SyntaxError_(f"Dependent {v} must be numeric")
    prints = _kw(d, "PRINT")
    ws = []
    if "WSFACTOR" in d:
        tk = tokens(first(d, "WSFACTOR"))
        i = 0
        while i + 1 < len(tk):
            name, k = tk[i], int(float(tk[i + 1]))
            kind = "POLYNOMIAL"
            if i + 2 < len(tk) and re.sub(r"\(.*", "", tk[i + 2]).upper() in (
                    "POLYNOMIAL", "DEVIATION", "SIMPLE", "DIFFERENCE", "HELMERT", "REPEATED"):
                kind = re.sub(r"\(.*", "", tk[i + 2]).upper()
                i += 1
            ws.append((name, k, kind))
            i += 2
        if int(np.prod([k for _, k, _ in ws])) != len(deps):
            raise SyntaxError_(f"WSFACTOR levels multiply to {int(np.prod([k for _, k, _ in ws]))} "
                               f"but {len(deps)} variables were given")
    terms = _terms(eng, d, facs, covs)
    eta = "ETASQ" in prints
    for desc, g in ds.groups():
        cols = {v: ds.numeric(v, g) for v in deps}
        for v in facs:
            cols[v] = ds.clean(v, g)
        for c in covs:
            cols[c] = ds.numeric(c, g)
        data = pd.concat(cols, axis=1).dropna()
        n = len(data)
        if n < 3:
            b.text("Warning", "Too few complete cases.")
            continue
        levs = {v: levels(ds, v, data) for v in facs}
        Y = data[deps].to_numpy(float)
        X, tcols = _sum_design(data, facs, covs, levs, terms)
        E, rk = _sscp_resid(X, Y)
        dfe = n - rk
        if facs:
            b.table(T("Between-Subjects Factors", desc), ["", "", "Value Label", "N"],
                    [[ds.var_label(fv) if j == 0 else "", str(l), ds.value_label(fv, l), fi((data[fv] == l).sum())]
                     for fv in facs for j, l in enumerate(levs[fv])], stub=2)
        if "DESCRIPTIVE" in prints:
            rows = []
            for v in deps:
                if facs:
                    for i, (combo, sub) in enumerate(data.groupby(facs, sort=True)):
                        combo = combo if isinstance(combo, tuple) else (combo,)
                        rows.append([ds.var_label(v) if i == 0 else ""] + [ds.value_label(fv, c) for fv, c in zip(facs, combo)] +
                                    [f(sub[v].mean(), 4), f(sub[v].std(), 4), fi(len(sub))])
                rows.append([ds.var_label(v) if not facs else ""] + (["Total"] + [""] * (len(facs) - 1) if facs else []) +
                            [f(data[v].mean(), 4), f(data[v].std(), 4), fi(n)])
            b.table(T("Descriptive Statistics", desc), [""] + [ds.var_label(fv) for fv in facs] + ["Mean", "Std. Deviation", "N"],
                    rows, stub=1 + len(facs))
        if "HOMOGENEITY" in prints:
            _box_m(ds, b, desc, data, facs, Y)
        if not ws:
            _manova(ds, b, desc, data, deps, facs, terms, X, tcols, Y, E, dfe, prints, eta)
        else:
            _repeated(ds, b, desc, data, deps, facs, levs, terms, X, tcols, Y, dfe, ws, eta)


def _box_m(ds, b, desc, data, facs, Y):
    if not facs:
        return
    p = Y.shape[1]
    groups = [Y[data.index.get_indexer(ix)] for ix in data.groupby(facs).groups.values()]
    groups = [gr for gr in groups if len(gr) > p]
    k = len(groups)
    if k < 2:
        return
    ns = np.array([len(gr) for gr in groups], float)
    Ss = [np.atleast_2d(np.cov(gr, rowvar=False)) for gr in groups]
    N = ns.sum()
    Sp = sum((ni - 1) * Si for ni, Si in zip(ns, Ss)) / (N - k)
    M = (N - k) * np.linalg.slogdet(Sp)[1] - sum((ni - 1) * np.linalg.slogdet(Si)[1] for ni, Si in zip(ns, Ss))
    c1 = (np.sum(1 / (ns - 1)) - 1 / (N - k)) * (2 * p ** 2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))
    c2 = (np.sum(1 / (ns - 1) ** 2) - 1 / (N - k) ** 2) * (p - 1) * (p + 2) / (6 * (k - 1))
    df1 = (k - 1) * p * (p + 1) / 2
    df2 = (df1 + 2) / abs(c2 - c1 ** 2)
    if c2 > c1 ** 2:
        F = M / (df1 / (1 - c1 - df1 / df2))
    else:
        bb = df2 / (1 - c1 + 2 / df2)
        F = df2 * M / (df1 * (bb - M))
    b.table(T("Box's Test of Equality of Covariance Matrices", desc), ["", ""],
            [["Box's M", f(M, 3)], ["F", f(F, 3)], ["df1", fi(df1)], ["df2", f(df2, 3)], ["Sig.", fp(st.f.sf(F, df1, df2))]],
            ["Tests the null hypothesis that the observed covariance matrices of the dependent variables are equal across groups."])


def _manova(ds, b, desc, data, deps, facs, terms, X, tcols, Y, E, dfe, prints, eta):
    eff = [("Intercept", [0])] + [(_term_name(ds, t), tcols[t]) for t in terms]
    rk = np.linalg.matrix_rank(X)
    rows, Hs = [], {}
    for name, ix in eff:
        keep = [j for j in range(X.shape[1]) if j not in ix]
        Er, rkr = _sscp_resid(X[:, keep], Y)
        H, dfh = Er - E, rk - rkr
        Hs[name] = (H, dfh)
        res, exact = _mv_tests(H, E, dfh, dfe)
        for i, (tn, val, F, d1, d2, pe) in enumerate(res):
            mark = "(b)" if exact else "(c)" if tn == "Roy's Largest Root" else ""
            rows.append([name if i == 0 else "", tn, f(val, 3), f(F, 3) + mark, f(d1, 3), f(d2, 3),
                         fp(st.f.sf(F, d1, d2))] + ([f(pe, 3)] if eta else []))
    b.table(T("Multivariate Tests(a)", desc), ["Effect", "", "Value", "F", "Hypothesis df", "Error df", "Sig."] +
            (["Partial Eta Squared"] if eta else []), rows,
            ["a. Design: Intercept" + "".join(" + " + _term_name(ds, t) for t in terms), "b. Exact statistic",
             "c. Roy's statistic gives an upper bound for F, so the significance shown is a lower bound."], stub=2)
    if "HOMOGENEITY" in prints and facs:
        lr = []
        for v in deps:
            absr = (data[v] - data.groupby(facs)[v].transform("mean")).abs()
            grp = [absr[ix].to_numpy() for ix in data.groupby(facs).groups.values()]
            Fl, pl = st.f_oneway(*grp)
            lr.append([ds.var_label(v), f(Fl, 3), fi(len(grp) - 1), fi(len(data) - len(grp)), fp(pl)])
        b.table(T("Levene's Test of Equality of Error Variances", desc), ["", "F", "df1", "df2", "Sig."], lr)
    n = len(data)
    sst = ((Y - Y.mean(axis=0)) ** 2).sum(axis=0)
    rows = []
    for src, key in [("Corrected Model", None)] + [(nm, nm) for nm, _ in eff]:
        for j, v in enumerate(deps):
            if key is None:
                ss, dfh = sst[j] - E[j, j], rk - 1
            else:
                H, dfh = Hs[key]
                ss = H[j, j]
            F = (ss / dfh) / (E[j, j] / dfe) if dfh else float("nan")
            rows.append([src if j == 0 else "", ds.var_label(v), f(ss, 3), fi(dfh), f(ss / dfh if dfh else float("nan"), 3),
                         f(F, 3), fp(st.f.sf(F, dfh, dfe))] + ([f(ss / (ss + E[j, j]), 3)] if eta else []))
    for lab, vals, dfv in (("Error", np.diag(E), dfe), ("Total", (Y ** 2).sum(axis=0), n), ("Corrected Total", sst, n - 1)):
        for j, v in enumerate(deps):
            rows.append([lab if j == 0 else "", ds.var_label(v), f(vals[j], 3), fi(dfv),
                         f(vals[j] / dfv, 3) if lab == "Error" else "", "", ""] + ([""] if eta else []))
    b.table(T("Tests of Between-Subjects Effects", desc),
            ["Source", "Dependent Variable", "Type III Sum of Squares", "df", "Mean Square", "F", "Sig."] +
            (["Partial Eta Squared"] if eta else []), rows,
            [f"R Squared for {ds.var_label(v)} = {1 - E[j, j] / sst[j]:.3f}" for j, v in enumerate(deps)], stub=2)


def _repeated(ds, b, desc, data, deps, facs, levs, terms, X, tcols, Y, dfe, ws, eta):
    k = len(deps)
    combos = list(itertools.product(*[range(1, kk + 1) for _, kk, _ in ws]))
    b.table(T("Within-Subjects Factors", desc), [nm for nm, _, _ in ws] + ["Dependent Variable"],
            [[str(c) for c in combo] + [ds.var_label(v)] for combo, v in zip(combos, deps)], stub=len(ws))
    bases = [(np.ones((kk, 1)) / math.sqrt(kk), _contrasts(kk, kind)) for _, kk, kind in ws]
    wterms = [c for r in range(1, len(ws) + 1) for c in itertools.combinations(range(len(ws)), r)]

    def Mfor(wt):
        M = np.ones((1, 1))
        for i in range(len(ws)):
            M = np.kron(M, bases[i][1] if i in wt else bases[i][0])
        return M

    beff = [("", [0])] + [(_term_name(ds, t), tcols[t]) for t in terms]
    rank_full = np.linalg.matrix_rank(X)
    mv_rows, sph_rows, uni_rows, con_rows = [], [], [], []
    he = ["Partial Eta Squared"] if eta else []
    for wt in wterms:
        M = Mfor(wt)
        wname = " * ".join(ws[i][0] for i in wt)
        YM = Y @ M
        Ew, _ = _sscp_resid(X, YM)
        q = M.shape[1]
        if q > 1:
            S = Ew / dfe
            W = np.linalg.det(S) / (np.trace(S) / q) ** q
            rho = 1 - (2 * q ** 2 + q + 2) / (6 * q * dfe)
            chi = -dfe * rho * math.log(W) if W > 0 else float("nan")
            dfc = q * (q + 1) / 2 - 1
            gg = float(np.trace(Ew) ** 2 / (q * np.trace(Ew @ Ew)))
            hf = min(1.0, ((dfe + 1) * q * gg - 2) / (q * (dfe - q * gg)))
            sph_rows.append([wname, f(W, 3), f(chi, 3), fi(dfc), fp(st.chi2.sf(chi, dfc)), f(gg, 3), f(hf, 3), f(1 / q, 3)])
        else:
            gg = hf = 1.0
            sph_rows.append([wname, "1.000", ".000", "0", "", "1.000", "1.000", "1.000"])
        sse = float(np.trace(Ew))
        cnames = [POLY_NAMES[c] if len(wt) == 1 and ws[wt[0]][2] == "POLYNOMIAL" else f"Contrast {c + 1}" for c in range(q)]
        eps = (("Sphericity Assumed", 1.0), ("Greenhouse-Geisser", gg), ("Huynh-Feldt", hf), ("Lower-bound", 1 / q))
        for bname, ix in beff:
            keep = [j for j in range(X.shape[1]) if j not in ix]
            Er, rkr = _sscp_resid(X[:, keep], YM)
            H = Er - Ew
            dfh = rank_full - rkr
            ename = wname if not bname else f"{wname} * {bname}"
            res, exact = _mv_tests(H, Ew, dfh, dfe)
            for i, (tn, val, F, d1, d2, pe) in enumerate(res):
                mv_rows.append([ename if i == 0 else "", tn, f(val, 3), f(F, 3) + ("(b)" if exact else ""), f(d1, 3), f(d2, 3),
                                fp(st.f.sf(F, d1, d2))] + ([f(pe, 3)] if eta else []))
            ssh = float(np.trace(H))
            for i, (cn, ep) in enumerate(eps):
                d1, d2 = q * dfh * ep, q * dfe * ep
                F = (ssh / d1) / (sse / d2)
                uni_rows.append([ename if i == 0 else "", cn, f(ssh, 3), f(d1, 3), f(ssh / d1, 3), f(F, 3),
                                 fp(st.f.sf(F, d1, d2))] + ([f(ssh / (ssh + sse), 3)] if eta else []))
            for c in range(q):
                hc, ec = H[c, c], Ew[c, c]
                Fc = (hc / dfh) / (ec / dfe)
                con_rows.append([ename if c == 0 else "", cnames[c], f(hc, 3), fi(dfh), f(hc / dfh, 3), f(Fc, 3),
                                 fp(st.f.sf(Fc, dfh, dfe))] + ([f(hc / (hc + ec), 3)] if eta else []))
        for i, (cn, ep) in enumerate(eps):
            uni_rows.append([f"Error({wname})" if i == 0 else "", cn, f(sse, 3), f(q * dfe * ep, 3),
                             f(sse / (q * dfe * ep), 3), "", ""] + ([""] if eta else []))
        for c in range(q):
            con_rows.append([f"Error({wname})" if c == 0 else "", cnames[c], f(Ew[c, c], 3), fi(dfe), f(Ew[c, c] / dfe, 3),
                             "", ""] + ([""] if eta else []))
    note = ("Design: Intercept" + "".join(" + " + _term_name(ds, t) for t in terms) +
            "; Within Subjects Design: " + " + ".join(" * ".join(ws[i][0] for i in wt) for wt in wterms))
    b.table(T("Multivariate Tests(a)", desc), ["Effect", "", "Value", "F", "Hypothesis df", "Error df", "Sig."] + he,
            mv_rows, ["a. " + note, "b. Exact statistic"], stub=2)
    b.table(T("Mauchly's Test of Sphericity", desc),
            ["Within Subjects Effect", "Mauchly's W", "Approx. Chi-Square", "df", "Sig.", "Epsilon Greenhouse-Geisser",
             "Huynh-Feldt", "Lower-bound"], sph_rows,
            ["Tests the null hypothesis that the error covariance matrix of the orthonormalized transformed dependent "
             "variables is proportional to an identity matrix.", note,
             "Epsilon may be used to adjust the degrees of freedom for the averaged tests of significance."])
    b.table(T("Tests of Within-Subjects Effects", desc),
            ["Source", "", "Type III Sum of Squares", "df", "Mean Square", "F", "Sig."] + he, uni_rows, stub=2)
    b.table(T("Tests of Within-Subjects Contrasts", desc),
            ["Source", "", "Type III Sum of Squares", "df", "Mean Square", "F", "Sig."] + he, con_rows, stub=2)
    ya = Y.sum(axis=1) / math.sqrt(k)
    res_ss = lambda Xm: float(((ya - Xm @ np.linalg.lstsq(Xm, ya, rcond=None)[0]) ** 2).sum())  # noqa: E731
    e = res_ss(X)
    rows = []
    for bname, ix in beff:
        keep = [j for j in range(X.shape[1]) if j not in ix]
        ss = res_ss(X[:, keep]) - e
        dfh = rank_full - np.linalg.matrix_rank(X[:, keep])
        F = (ss / dfh) / (e / dfe)
        rows.append([bname or "Intercept", f(ss, 3), fi(dfh), f(ss / dfh, 3), f(F, 3), fp(st.f.sf(F, dfh, dfe))] +
                    ([f(ss / (ss + e), 3)] if eta else []))
    rows.append(["Error", f(e, 3), fi(dfe), f(e / dfe, 3), "", ""] + ([""] if eta else []))
    b.table(T("Tests of Between-Subjects Effects", desc),
            ["Source", "Type III Sum of Squares", "df", "Mean Square", "F", "Sig."] + he, rows,
            ["Transformed Variable: Average"])
    xs = list(range(1, k + 1))
    if facs:
        series = [{"name": ds.value_label(facs[0], lv), "x": xs, "marker": True,
                   "y": Y[(data[facs[0]] == lv).to_numpy()].mean(axis=0).tolist()} for lv in levs[facs[0]]]
    else:
        series = [{"name": "Mean", "x": xs, "y": Y.mean(axis=0).tolist(), "marker": True}]
    b.chart({"type": "lines", "series": series, "title": T("Profile Plot (observed means)", desc),
             "xlabel": " x ".join(nm for nm, _, _ in ws) + " (cell)", "ylabel": "Mean"})


# ================================================================ MIXED (linear mixed models)
class _CovBlock:
    """One covariance structure: dimension q, parameters on natural scale, unconstrained transform."""

    def __init__(self, kind, q, names, groups=None, gnames=None):
        self.kind, self.q, self.names = kind, q, names
        self.groups = np.asarray(groups if groups is not None else range(q))
        if kind == "ID":
            self.labels = ["Variance"]
        elif kind == "VC":
            self.labels = [f"Variance: {nm}" for nm in (gnames or names)]
        elif kind == "DIAG":
            self.labels = [f"Var: [{nm}]" for nm in names]
        elif kind == "CS":
            self.labels = ["CS diagonal offset", "CS covariance"]
        elif kind == "AR1":
            self.labels = ["AR1 diagonal", "AR1 rho"]
        elif kind == "UN":
            self.labels = [f"UN ({i + 1},{j + 1})" for i in range(q) for j in range(i + 1)]
        else:
            raise SyntaxError_(f"COVTYPE({kind}) is not supported (ID, VC, DIAG, CS, AR1, UN)")
        self.k = len(self.labels)

    def start(self, s2):
        if self.kind in ("ID",):
            return [math.log(s2)]
        if self.kind in ("VC", "DIAG"):
            return [math.log(s2)] * self.k
        if self.kind == "CS":
            return [math.log(s2), s2 / 4]
        if self.kind == "AR1":
            return [math.log(s2), 0.3]
        L = np.eye(self.q) * math.sqrt(s2)
        return [math.log(L[i, j]) if i == j else 0.0 for i in range(self.q) for j in range(i + 1)]

    def natural(self, u):
        """unconstrained -> natural parameters"""
        u = np.asarray(u, float)
        if self.kind in ("ID", "VC", "DIAG"):
            return np.exp(u)
        if self.kind == "CS":
            return np.array([safe_exp(u[0]), u[1]])
        if self.kind == "AR1":
            return np.array([safe_exp(u[0]), math.tanh(u[1])])
        L = np.zeros((self.q, self.q))
        it = iter(u)
        for i in range(self.q):
            for j in range(i + 1):
                v = next(it)
                L[i, j] = safe_exp(v) if i == j else v
        G = L @ L.T
        return np.array([G[i, j] for i in range(self.q) for j in range(i + 1)])

    def matrix(self, nat, q=None, idx=None):
        q = q or self.q
        if self.kind == "ID":
            return nat[0] * np.eye(q)
        if self.kind == "VC":
            return np.diag(nat[self.groups])
        if self.kind == "DIAG":
            return np.diag(nat if idx is None else nat[idx])
        if self.kind == "CS":
            return nat[0] * np.eye(q) + nat[1] * np.ones((q, q))
        if self.kind == "AR1":
            ii = np.arange(q) if idx is None else np.asarray(idx)
            return nat[0] * nat[1] ** np.abs(ii[:, None] - ii[None, :])
        G = np.zeros((self.q, self.q))
        it = iter(nat)
        for i in range(self.q):
            for j in range(i + 1):
                G[i, j] = G[j, i] = next(it)
        return G if idx is None else G[np.ix_(idx, idx)]

    def _lagmat(self, q, idx):
        ii = np.arange(q or self.q) if idx is None else np.asarray(idx)
        return np.abs(ii[:, None] - ii[None, :]).astype(float)

    def dmatrix(self, nat, kk, q=None, idx=None):
        """Derivative of the block matrix w.r.t. natural parameter kk."""
        if self.kind == "AR1":
            dd = self._lagmat(q, idx)
            if kk == 0:
                return nat[1] ** dd
            return nat[0] * dd * np.where(dd > 0, nat[1] ** np.clip(dd - 1, 0, None), 0.0)
        e = np.zeros(self.k)
        e[kk] = 1.0
        return self.matrix(e, q, idx)

    def d2matrix(self, nat, k1, k2, q=None, idx=None):
        """Second derivative (non-zero only for AR1)."""
        if self.kind != "AR1" or (k1 == 0 and k2 == 0):
            return None
        dd = self._lagmat(q, idx)
        if k1 != k2:
            return dd * np.where(dd > 0, nat[1] ** np.clip(dd - 1, 0, None), 0.0)
        return nat[0] * dd * (dd - 1) * np.where(dd > 1, nat[1] ** np.clip(dd - 2, 0, None), 0.0)


def _parse_effects(eng, text, facs, covs):
    """'INTERCEPT time | SUBJECT(id) COVTYPE(UN)' -> (effects, subject vars, covtype)"""
    covtype = (re.search(r"COVTYPE\s*\(\s*(\w+)\s*\)", text, re.I) or [None, None])[1]
    subj = re.search(r"SUBJECT\s*\(([^)]*)\)", text, re.I)
    subj = [eng.var(v) for v in re.split(r"[\s*]+", subj.group(1)) if v] if subj else []
    body = re.split(r"\|", re.sub(r"(?i)COVTYPE\s*\([^)]*\)", "", text))[0]
    body = re.sub(r"(?i)SUBJECT\s*\([^)]*\)", "", body)
    eff = []
    for t in re.sub(r"\s*\*\s*", "*", body).split():
        if t.upper() == "INTERCEPT":
            eff.append(("INTERCEPT",))
        elif t.upper() == "NOINT":
            continue
        else:
            eff.append(tuple(eng.var(v) for v in t.split("*") if v))
    return eff, subj, (covtype or "").upper()


def mixed(eng, rest, b):
    ds = eng.ds
    d = sub_dict(rest)
    deps, facs, covs = _main_vars(eng, first(d, ""))
    if len(deps) != 1:
        raise SyntaxError_("MIXED needs: MIXED y BY f WITH x /FIXED=... /RANDOM=INTERCEPT | SUBJECT(id)")
    dep = deps[0]
    fixed_txt = first(d, "FIXED", default=None)
    if fixed_txt is None:
        fterms = [tuple(c) for k in range(1, len(facs) + 1) for c in itertools.combinations(facs, k)] + [(c,) for c in covs]
        fint = True
    else:
        fint = not re.search(r"\bNOINT\b", fixed_txt, re.I)
        fx = re.sub(r"(?i)\|.*$", "", fixed_txt)
        fterms = [tuple(eng.var(v) for v in t.split("*") if v) for t in re.sub(r"\s*\*\s*", "*", fx).split()
                  if t.upper() not in ("NOINT", "INTERCEPT")]
    rblocks = [_parse_effects(eng, t, facs, covs) for t in d.get("RANDOM", [])]
    rep = None
    if "REPEATED" in d:
        rt = first(d, "REPEATED")
        reff, rsubj, rcov = _parse_effects(eng, rt, facs, covs)
        rep = (reff[0][0] if reff else None, rsubj, rcov or "DIAG")
    method = (re.search(r"\b(ML|REML)\b", first(d, "METHOD", default="REML").upper()) or [None, "REML"])[1]
    prints = _kw(d, "PRINT") | {"SOLUTION"} if "PRINT" not in d else _kw(d, "PRINT")
    conf = conf_level(d)
    allvars = set(facs) | set(covs)
    for eff, subj, _ in rblocks:
        allvars |= {v for t in eff for v in t if v != "INTERCEPT"} | set(subj)
    if rep:
        allvars |= ({rep[0]} if rep[0] else set()) | set(rep[1])
    for desc, g in ds.groups():
        cols = {dep: ds.numeric(dep, g)}
        for v in allvars:
            cols[v] = ds.numeric(v, g) if v in covs else ds.clean(v, g)
        data = pd.concat(cols, axis=1).dropna()
        n = len(data)
        if n < 3:
            continue
        y = data[dep].to_numpy(float)
        levs = {v: levels(ds, v, data) for v in facs}
        X, xnames, tcols, full = _ind_design(data, facs, covs, levs, intercept=fint, terms=fterms)
        # drop aliased columns beyond the structural redundancies
        p = np.linalg.matrix_rank(X)
        if p >= n:
            raise SyntaxError_(f"The fixed effects use up all {n:,} complete cases, so nothing is left to estimate "
                               f"the variances from. {many_levels(levs, n)}")
        # random-effect design per block
        blocks = []
        for eff, subj, ct in rblocks:
            zc, znames, zgrp, gnames = [], [], [], []
            for ti, t in enumerate(eff):
                gnames.append("Intercept" if t == ("INTERCEPT",) else _term_name(ds, t))
                if t == ("INTERCEPT",):
                    zc.append(np.ones(n))
                    znames.append("Intercept")
                    zgrp.append(ti)
                    continue
                parts = [[]]
                for v in t:
                    if v in facs or (v not in covs and ds.vars[v].type == "string"):
                        lv = levels(ds, v, data)
                        parts = [pp + [(v, l)] for pp in parts for l in lv]
                    else:
                        parts = [pp + [(v, None)] for pp in parts]
                for pp in parts:
                    col = np.ones(n)
                    for v, l in pp:
                        col = col * ((data[v].to_numpy() == l).astype(float) if l is not None else data[v].to_numpy(float))
                    zc.append(col)
                    zgrp.append(ti)
                    znames.append("*".join(f"[{v}={ds.value_label(v, l)}]" if l is not None else ds.var_label(v) for v, l in pp))
            Z = np.column_stack(zc)
            sid = data[subj].astype(str).agg("|".join, axis=1).to_numpy() if subj else np.array(["all"] * n)
            cb = _CovBlock(ct or "VC", Z.shape[1], znames, zgrp, gnames)
            blocks.append((Z, sid, cb, eff, subj))
        if rep:
            rvar, rsubj, rct = rep
            rsid = data[rsubj].astype(str).agg("|".join, axis=1).to_numpy() if rsubj else np.array(["all"] * n)
            rlev = levels(ds, rvar, data) if rvar else [0]
            ridx = data[rvar].map({l: i for i, l in enumerate(rlev)}).to_numpy(int) if rvar else np.zeros(n, int)
            rcb = _CovBlock(rct, len(rlev), [ds.value_label(rvar, l) for l in rlev] if rvar else ["Residual"])
        else:
            rsid, ridx, rcb = np.arange(n).astype(str), np.zeros(n, int), _CovBlock("ID", 1, ["Residual"])
        # cluster rows into independent groups (union-find over shared subjects)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for sid in [bl[1] for bl in blocks] + ([rsid] if rep else []):
            firsts = {}
            for i, s in enumerate(sid):
                if s in firsts:
                    ra, rb = find(i), find(firsts[s])
                    if ra != rb:
                        parent[ra] = rb
                else:
                    firsts[s] = i
        roots = np.array([find(i) for i in range(n)])
        clusters = [np.where(roots == r)[0] for r in np.unique(roots)]
        ks = [bl[2].k for bl in blocks] + [rcb.k]
        offs = np.cumsum([0] + ks)
        s2 = float(np.var(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]))
        u0 = np.concatenate([bl[2].start(s2 / (len(blocks) + 1)) for bl in blocks] + [rcb.start(s2 / (len(blocks) + 1) if blocks else s2)])

        def assemble(Gs, rfn):
            """Per-cluster sum_b Z_b G_b Z_b' + R; Gs[b] None skips a block, rfn None skips R."""
            out = []
            for idx in clusters:
                V = np.zeros((len(idx), len(idx)))
                for (Z, sid, _, _, _), G in zip(blocks, Gs):
                    if G is None:
                        continue
                    sids = sid[idx]
                    for s in np.unique(sids):
                        m = np.where(sids == s)[0]
                        Zs = Z[idx[m]]
                        V[np.ix_(m, m)] += Zs @ G @ Zs.T
                if rfn is not None:
                    sids = rsid[idx]
                    for s in np.unique(sids):
                        m = np.where(sids == s)[0]
                        V[np.ix_(m, m)] += rfn(len(m), ridx[idx[m]])
                out.append(V)
            return out

        def split(nat_all):
            return [nat_all[offs[i]:offs[i + 1]] for i in range(len(ks))]

        def V_list(nat_all):
            nats = split(nat_all)
            return assemble([bl[2].matrix(nt) for bl, nt in zip(blocks, nats[:-1])],
                            lambda m, ii: rcb.matrix(nats[-1], m, ii) if rep else nats[-1][0] * np.eye(m))

        nb = len(blocks)
        owners = [(bi, kk) for bi in range(nb + 1) for kk in range((blocks[bi][2] if bi < nb else rcb).k)]

        def dV_lists(nat_all):
            """First derivatives dV/dtheta_k and the non-zero second derivatives, per cluster."""
            nats = split(nat_all)
            first_, second = [], {}
            for bi, kk in owners:
                if bi < nb:
                    Gs = [None] * nb
                    Gs[bi] = blocks[bi][2].dmatrix(nats[bi], kk)
                    first_.append(assemble(Gs, None))
                elif rep:
                    first_.append(assemble([None] * nb, lambda m, ii, kk=kk: rcb.dmatrix(nats[-1], kk, m, ii)))
                else:
                    first_.append(assemble([None] * nb, lambda m, ii: np.eye(m)))
            for a, (ba, ka) in enumerate(owners):
                for c, (bc, kc) in enumerate(owners):
                    cb = blocks[ba][2] if ba < nb else rcb
                    if ba != bc or c < a or cb.kind != "AR1" or (ka == 0 and kc == 0):
                        continue
                    if ba < nb:
                        Gs = [None] * nb
                        Gs[ba] = cb.d2matrix(nats[ba], ka, kc)
                        second[(a, c)] = assemble(Gs, None)
                    else:
                        second[(a, c)] = assemble([None] * nb, lambda m, ii, ka=ka, kc=kc: rcb.d2matrix(nats[-1], ka, kc, m, ii))
            return first_, second

        def hessian(nat_all):
            """Analytic Hessian of the objective (-2 RLL or -2 LL) in natural parameters, with
            A_k = X'W dV_k W X (so that dC/dtheta_k = C A_k C)."""
            Ws = [np.linalg.inv(V) for V in V_list(nat_all)]
            WX = [W @ X[idx] for idx, W in zip(clusters, Ws)]
            C_ = np.linalg.pinv(sum(X[idx].T @ wx for idx, wx in zip(clusters, WX)))
            beta_ = C_ @ sum(wx.T @ y[idx] for idx, wx in zip(clusters, WX))
            r = [W @ (y[idx] - X[idx] @ beta_) for idx, W in zip(clusters, Ws)]
            dV, d2V = dV_lists(nat_all)
            K = len(dV)
            A = [sum(wx.T @ dv @ wx for wx, dv in zip(WX, dV[k])) for k in range(K)]
            WdV = [[W @ dv for W, dv in zip(Ws, dV[k])] for k in range(K)]
            sv = [[dv @ ri for dv, ri in zip(dV[k], r)] for k in range(K)]
            XtWs = [sum(wx.T @ s_ for wx, s_ in zip(WX, sv[k])) for k in range(K)]
            H = np.zeros((K, K))
            for a in range(K):
                for c in range(a, K):
                    tr = sum(np.sum(m1 * m2.T) for m1, m2 in zip(WdV[a], WdV[c]))
                    if method == "REML":
                        B = sum(wx.T @ dva @ wdvc @ wx for wx, dva, wdvc in zip(WX, dV[a], WdV[c]))
                        tr += -2 * np.trace(C_ @ B) + np.trace(C_ @ A[a] @ C_ @ A[c])
                    qd = sum(sa @ W @ sc for sa, sc, W in zip(sv[a], sv[c], Ws)) - XtWs[a] @ C_ @ XtWs[c]
                    h = -tr + 2 * qd
                    if (a, c) in d2V:
                        mats = d2V[(a, c)]
                        t2 = sum(np.sum(W * m.T) for W, m in zip(Ws, mats))
                        if method == "REML":
                            t2 -= np.trace(C_ @ sum(wx.T @ m @ wx for wx, m in zip(WX, mats)))
                        h += t2 - sum(ri @ m @ ri for ri, m in zip(r, mats))
                    H[a, c] = H[c, a] = h
            return H, A

        def to_nat(u):
            return np.concatenate([cb.natural(u[offs[i]:offs[i + 1]]) for i, cb in enumerate([bl[2] for bl in blocks] + [rcb])])

        def m2ll(nat_all, want=False):
            Vs = V_list(nat_all)
            ld, XtVX, XtVy, yVy = 0.0, np.zeros((X.shape[1],) * 2), np.zeros(X.shape[1]), 0.0
            for idx, V in zip(clusters, Vs):
                try:
                    c = sla.cho_factor(V, lower=True)
                except np.linalg.LinAlgError:
                    return np.inf if not want else None
                ld += 2 * np.log(np.diag(c[0])).sum()
                Xi, yi = X[idx], y[idx]
                ViX = sla.cho_solve(c, Xi)
                Viy = sla.cho_solve(c, yi)
                XtVX += Xi.T @ ViX
                XtVy += Xi.T @ Viy
                yVy += yi @ Viy
            C = np.linalg.pinv(XtVX)
            beta = C @ XtVy
            r = yVy - XtVy @ beta
            if method == "REML":
                ldx = np.linalg.slogdet(XtVX + 0)[1] if np.linalg.matrix_rank(XtVX) == XtVX.shape[0] else \
                    np.sum(np.log(np.clip(np.linalg.eigvalsh(XtVX), 1e-300, None))[-p:])
                val = (n - p) * math.log(2 * math.pi) + ld + ldx + r
            else:
                val = n * math.log(2 * math.pi) + ld + r
            if want:
                return val, beta, C
            return float(val)

        def obj(u):
            eng.tick()
            return m2ll(to_nat(u))
        res = optimize.minimize(obj, u0, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-8})
        res = optimize.minimize(obj, res.x, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-10}) \
            if not res.success else res
        nat = to_nat(res.x)
        val, beta, C = m2ll(nat, want=True)
        # asymptotic covariance of covariance parameters (natural scale): 2 * inv(Hessian of -2LL)
        Hn, Aks = hessian(nat)
        Acov = 2 * np.linalg.pinv(Hn)
        # ---- output
        b.table(T("Model Dimension", desc), ["", "", "Number of Levels", "Covariance Structure", "Number of Parameters",
                                               "Subject Variables"],
                [["Fixed Effects", "Intercept", "1", "", "1", ""]] * fint +
                [["" if (fint or i) else "Fixed Effects", _term_name(ds, t),
                  fi(np.prod([len(levs[v]) for v in t if v in facs]) if any(v in facs for v in t) else 1),
                  "", fi(len(tcols[t])), ""] for i, t in enumerate(fterms)] +
                [["Random Effects" if i == 0 else "", " + ".join("Intercept" if t == ("INTERCEPT",) else _term_name(ds, t) for t in eff),
                  fi(bl[0].shape[1]), {"VC": "Variance Components", "ID": "Identity", "UN": "Unstructured", "DIAG": "Diagonal",
                                       "CS": "Compound Symmetry", "AR1": "First-Order Autoregressive"}[bl[2].kind],
                  fi(bl[2].k), " * ".join(ds.var_label(s) for s in subj)]
                 for i, (bl, (eff, subj, _)) in enumerate(zip(blocks, rblocks))] +
                ([["Repeated Effects", ds.var_label(rep[0]) if rep[0] else "", fi(rcb.q),
                   {"VC": "Variance Components", "ID": "Identity", "UN": "Unstructured", "DIAG": "Diagonal",
                    "CS": "Compound Symmetry", "AR1": "First-Order Autoregressive"}[rcb.kind], fi(rcb.k),
                   " * ".join(ds.var_label(s) for s in rep[1])]] if rep else [["Residual", "", "", "", "1", ""]]) +
                [["Total", "", "", "", fi(p + len(nat)), ""]], [f"Dependent Variable: {ds.var_label(dep)}."], stub=2)
        kpar = len(nat) + (0 if method == "REML" else p)
        neff = n - p if method == "REML" else n
        b.table(T("Information Criteria", desc), ["", ""],
                [[f"-2 {'Restricted ' if method == 'REML' else ''}Log Likelihood", f(val, 3)],
                 ["Akaike's Information Criterion (AIC)", f(val + 2 * kpar, 3)],
                 ["Hurvich and Tsai's Criterion (AICC)", f(val + 2 * kpar * neff / (neff - kpar - 1), 3)],
                 ["Bozdogan's Criterion (CAIC)", f(val + kpar * (math.log(neff) + 1), 3)],
                 ["Schwarz's Bayesian Criterion (BIC)", f(val + kpar * math.log(neff), 3)]],
                ["The information criteria are displayed in smaller-is-better forms.", f"Dependent Variable: {ds.var_label(dep)}."])

        def ddf(Lm):
            """Satterthwaite denominator df (Fai-Cornelius for multi-df L)."""
            LCL = Lm @ C @ Lm.T
            w_, P = np.linalg.eigh(LCL)
            nus = []
            for j in range(len(w_)):
                pj = P[:, j] @ Lm
                Cp = C @ pj
                gr = np.array([Cp @ Ak @ Cp for Ak in Aks])
                den = gr @ Acov @ gr
                nus.append(2 * w_[j] ** 2 / den if den > 0 else float("inf"))
            q = len(nus)
            if q == 1:
                return nus[0]
            Ev = sum(v / (v - 2) for v in nus if v > 2)
            return 2 * Ev / (Ev - q) if Ev > q else float("nan")

        rows = []
        if fint:
            L = np.zeros((1, X.shape[1]))
            L[0, 0] = 1
            Fv = float(((L @ beta) ** 2 / (L @ C @ L.T)).item())
            dd = ddf(L)
            rows.append(["Intercept", "1", f(dd, 3), f(Fv, 3), fp(st.f.sf(Fv, 1, dd))])
        for t in fterms:
            L = _type3_L(data, facs, covs, levs, fterms, t, fint, X.shape[1], tcols)
            if not len(L):
                rows.append([_term_name(ds, t), "0", "", "", ""])
                continue
            Lb = L @ beta
            q = np.linalg.matrix_rank(L)
            Fv = float(Lb @ np.linalg.pinv(L @ C @ L.T) @ Lb) / q
            dd = ddf(L)
            rows.append([_term_name(ds, t), fi(q), f(dd, 3), f(Fv, 3), fp(st.f.sf(Fv, q, dd))])
        b.table(T("Type III Tests of Fixed Effects", desc), ["Source", "Numerator df", "Denominator df", "F", "Sig."], rows,
                [f"Dependent Variable: {ds.var_label(dep)}."])
        if "SOLUTION" in prints:
            rows = []
            se = np.sqrt(np.clip(np.diag(C), 0, None))
            for lab, red, col in _labels(ds, full):
                if red:
                    rows.append([lab, "0(b)", "0", "", "", "", "", ""])
                    continue
                L = np.zeros((1, X.shape[1]))
                L[0, col] = 1
                dd = ddf(L)
                tv = beta[col] / se[col] if se[col] > 0 else float("nan")
                tc = st.t.ppf(0.5 + conf / 2, dd)
                rows.append([lab, f(beta[col], 6), f(se[col], 6), f(dd, 3), f(tv, 3), fp(2 * st.t.sf(abs(tv), dd)),
                             f(beta[col] - tc * se[col], 6), f(beta[col] + tc * se[col], 6)])
            b.table(T("Estimates of Fixed Effects(a)", desc),
                    ["Parameter", "Estimate", "Std. Error", "df", "t", "Sig.", f"{conf * 100:g}% CI Lower Bound", "Upper Bound"],
                    rows, [f"a. Dependent Variable: {ds.var_label(dep)}.",
                           "b. Redundant parameter, fixed at 0."])
        rows = []
        z = _zc(conf)
        sep = np.sqrt(np.clip(np.diag(Acov), 0, None))
        i0 = 0
        for name, cb in [(None, bl[2]) for bl in blocks] + [("Residual", rcb)]:
            for j, lab in enumerate(cb.labels):
                est, s_ = nat[i0 + j], sep[i0 + j]
                head = (name if name else "Random effect") if j == 0 else ""
                wz = est / s_ if s_ > 0 else float("nan")
                is_var = cb.kind in ("ID", "VC", "DIAG") or (cb.kind == "UN" and lab.split("(")[1].split(",")[0] ==
                                                            lab.split(",")[1].rstrip(")")) or (cb.kind in ("CS", "AR1") and j == 0)
                lo, hi = (est * safe_exp(-z * s_ / est), est * safe_exp(z * s_ / est)) if is_var and est > 0 else (est - z * s_, est + z * s_)
                if cb.kind == "AR1" and j == 1:
                    lo, hi = math.tanh(math.atanh(est) - z * s_ / (1 - est ** 2)), math.tanh(math.atanh(est) + z * s_ / (1 - est ** 2))
                rows.append([head, lab if not (cb.kind == "ID" and name == "Residual") else "", f(est, 6), f(s_, 6),
                             f(wz, 3), fp(2 * st.norm.sf(abs(wz))), f(lo, 6), f(hi, 6)])
            i0 += cb.k
        b.table(T("Estimates of Covariance Parameters(a)", desc),
                ["Parameter", "", "Estimate", "Std. Error", "Wald Z", "Sig.", f"{conf * 100:g}% CI Lower Bound", "Upper Bound"],
                rows, [f"a. Dependent Variable: {ds.var_label(dep)}."], stub=2)
