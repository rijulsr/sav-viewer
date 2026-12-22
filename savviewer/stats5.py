"""Batch 4 (part 1) procedures:
BOOTSTRAP (case / stratified resampling, percentile and BCa intervals, wrapped around the next
procedure), META CONTINUOUS / META BINARY / META REGRESSION (fixed and random effects, seven
tau-squared estimators, Knapp-Hartung, heterogeneity statistics, forest plots) and MEDIATE
(counterfactual mediation analysis: CDE, NDE, NIE, TE and the four-way decomposition)."""

import math
import re

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import T, f, fi, fp, pct
from .stats2 import _kw
from .syntax import SyntaxError_, sub_dict, tokens
from .data import exp as safe_exp

NUM = re.compile(r"^\s*[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?\s*%?\s*$")


def _body(d, key):
    return " ".join(d.get(key, []))


def _opt(text, key, default=None, cast=float):
    m = re.search(rf"\b{key}\s*(?:=\s*|\(\s*)([-\w.]+)", text or "", re.I)
    if not m:
        return default
    try:
        return cast(m.group(1))
    except ValueError:
        return m.group(1).upper()


# ================================================================ BOOTSTRAP
BOOT_OK = {"frequencies", "descriptives", "examine", "crosstabs", "means", "ttest", "oneway", "correlations",
           "nonpar_corr", "regression", "logistic", "partial_corr", "unianova", "glm", "plum", "nomreg",
           "genlin", "coxreg", "discriminant", "quantreg", "wls", "tsls", "ratio", "mediate"}
SKIP_COLS = re.compile(r"^(N|n|df|df1|df2|Sig\.?.*|Count|Frequency|Valid N.*|Missing.*|Number.*|# .*|Cases|Total N|"
                       r".*Iteration.*|Std\. Error.*|Std\. Error of .*|t|Z|F|Wald.*|.*CI .*|Lower.*|Upper.*|"
                       r".*Confidence.*|Lower Bound|Upper Bound|Tolerance|VIF)$", re.I)


def bootstrap_cmd(eng, rest, b):
    d = sub_dict(rest if rest.strip().startswith("/") else "/" + rest) if rest.strip() else {}
    samp = _body(d, "SAMPLING").upper()
    crit = _body(d, "CRITERIA")
    strata = []
    m = re.search(r"STRATA\s*=\s*([^)/]*)", samp, re.I)
    if m:
        strata = eng.varlist(tokens(m.group(1)))
    spec = dict(B=int(_opt(crit, "NSAMPLES", 1000)), cl=float(_opt(crit, "CILEVEL", 95.0)),
                ci=(_opt(crit, "CITYPE", "PERCENTILE", str) or "PERCENTILE").upper(),
                seed=int(_opt(crit, "SEED", 2000000)), strata=strata)
    if spec["B"] < 2:
        raise SyntaxError_("BOOTSTRAP: NSAMPLES must be at least 2")
    if spec["ci"] not in ("PERCENTILE", "BCA"):
        raise SyntaxError_("BOOTSTRAP: CITYPE must be PERCENTILE or BCA")
    eng._boot = spec
    b.text("Bootstrap", f"Bootstrap specification set: {spec['B']} samples, {spec['cl']:g}% {spec['ci'].title()} "
                        f"intervals, {'stratified by ' + ', '.join(strata) if strata else 'simple case resampling'}. "
                        "It applies to the next procedure.")


def _num_cell(c):
    s = str(c).strip()
    if s.startswith("<") or not NUM.match(s):
        return None
    try:
        return float(s.replace("%", ""))
    except ValueError:
        return None


def _targets(items):
    out = []
    for ti, it in enumerate(items):
        if it.kind != "table":
            continue
        stub = max(1, it.stub)
        for ri, r in enumerate(it.rows):
            lab = " / ".join(str(c) for c in r[:stub] if str(c).strip())
            for ci in range(stub, len(r)):
                col = it.columns[ci] if ci < len(it.columns) else ""
                if SKIP_COLS.match(str(col).strip()):
                    continue
                v = _num_cell(r[ci])
                if v is not None:
                    out.append((ti, it.title, ri, ci, lab, str(col), v))
    return out


def _extract(items, targets):
    vals = np.full(len(targets), np.nan)
    for k, (ti, title, ri, ci, *_r) in enumerate(targets):
        if ti < len(items) and items[ti].kind == "table" and items[ti].title == title:
            rows = items[ti].rows
            if ri < len(rows) and ci < len(rows[ri]):
                v = _num_cell(rows[ri][ci])
                if v is not None:
                    vals[k] = v
    return vals


def _pct_interp(sorted_v, alpha):
    """alpha-quantile of B ordered bootstrap values, interpolating on the normal scale (guide)."""
    B = len(sorted_v)
    pos = (B + 1) * alpha
    k = int(math.floor(pos))
    if k < 1:
        return sorted_v[0]
    if k >= B:
        return sorted_v[-1]
    if pos == k:
        return sorted_v[k - 1]
    z, z1, z2 = st.norm.ppf(alpha), st.norm.ppf(k / (B + 1)), st.norm.ppf((k + 1) / (B + 1))
    return sorted_v[k - 1] + (z - z1) / (z2 - z1) * (sorted_v[k] - sorted_v[k - 1])


def run_bootstrapped(eng, fn, rest, block, spec):
    from .output import Block
    ds = eng.ds
    fn(eng, rest, block)
    if fn.__name__ not in BOOT_OK:
        block.text("Bootstrap", "Bootstrapping is not available for this procedure; the specification was ignored.")
        return
    items = list(block.items)
    targets = _targets(items)
    if not targets:
        return
    rest_r = re.sub(r"/\s*(SAVE|OUTFILE|PLOT|SCATTERPLOT|CASEWISE|RESIDUALS)\b[^/]*", "", rest, flags=re.I)
    act = ds.active()
    w0 = np.round(ds.case_weights(act).to_numpy(float)).astype(int)
    keys = [c for c in (spec["strata"] + list(ds.split or [])) if c in act]
    if keys:
        lab = act[keys].astype(str).agg("|".join, axis=1).to_numpy()
    else:
        lab = np.zeros(len(act), dtype=object)
    strata = [np.where(lab == s)[0] for s in pd.unique(lab)]
    rng = np.random.default_rng(spec["seed"])
    old_w, old_cb = ds.weight_var, eng.on_data_change
    B = spec["B"]
    reps = np.full((B, len(targets)), np.nan)
    jack = None

    def run_with(counts):
        ds.df["__bw__"] = 0.0
        ds.df.loc[act.index, "__bw__"] = counts
        ds.weight_var = "__bw__"
        sb = Block("bootstrap", "")
        eng.tick()
        try:
            fn(eng, rest_r, sb)
        except Exception:  # a failed replicate (e.g. a singular resample) is skipped
            return np.full(len(targets), np.nan)
        return _extract(sb.items, targets)

    try:
        eng.on_data_change = None
        for bb in range(B):
            counts = np.zeros(len(act))
            for idx in strata:
                ws = w0[idx]
                if ws.sum() > 0:
                    counts[idx] = rng.multinomial(int(ws.sum()), ws / ws.sum())
            reps[bb] = run_with(counts)
        if spec["ci"] == "BCA":
            recs = np.where(w0 > 0)[0]
            if len(recs) <= 1500:
                jack = np.full((len(recs), len(targets)), np.nan)
                for j, k in enumerate(recs):
                    cnt = w0.astype(float).copy()
                    cnt[k] -= 1
                    jack[j] = run_with(cnt)
                jfreq = w0[recs].astype(float)
    finally:
        ds.weight_var = old_w
        eng.on_data_change = old_cb
        if "__bw__" in ds.df:
            del ds.df["__bw__"]
    a = 1 - spec["cl"] / 100
    by_table = {}
    for k, (ti, title, ri, ci, lab_, col, v) in enumerate(targets):
        x = reps[:, k]
        x = x[np.isfinite(x)]
        if len(x) < 2:
            continue
        xs = np.sort(x)
        bias = x.mean() - v
        se = x.std(ddof=1)
        a1, a2 = a / 2, 1 - a / 2
        if jack is not None:
            jv = jack[:, k]
            ok = np.isfinite(jv)
            if ok.sum() > 2:
                fr = jfreq[ok]
                jm = np.sum(fr * jv[ok]) / fr.sum()
                ll = (fr.sum() - 1) * (jm - jv[ok])
                den = np.sum(fr * ll ** 2) ** 1.5
                acc = np.sum(fr * ll ** 3) / (6 * den) if den > 0 else 0.0
                prop = np.clip(np.mean(x < v), 1 / (len(x) + 1), len(x) / (len(x) + 1))
                z0 = st.norm.ppf(prop)
                zl, zu = st.norm.ppf(a / 2), st.norm.ppf(1 - a / 2)
                a1 = st.norm.cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl)))
                a2 = st.norm.cdf(z0 + (z0 + zu) / (1 - acc * (z0 + zu)))
        lo, hi = _pct_interp(xs, a1), _pct_interp(xs, a2)
        by_table.setdefault((ti, title), []).append([lab_, col, f(v, 3), f(bias, 3), f(se, 3), f(lo, 3), f(hi, 3)])
    kind = "BCa" if jack is not None else "Percentile"
    note = [f"Bootstrap results are based on {B} {'stratified ' if keys else ''}bootstrap samples (seed {spec['seed']}).",
            f"{spec['cl']:g}% confidence intervals: {kind}."]
    if spec["ci"] == "BCA" and jack is None:
        note.append("BCa was requested, but more than 1500 cases: percentile intervals are shown.")
    nfail = int(np.sum(~np.isfinite(reps).all(axis=1)))
    if nfail:
        note.append(f"{nfail} bootstrap sample(s) gave incomplete results and were skipped for those statistics.")
    for (ti, title), rows in by_table.items():
        block.table(f"Bootstrap for {title}", ["Row", "Statistic", "Value", "Bias", "Std. Error",
                                                f"{spec['cl']:g}% CI Lower", f"{spec['cl']:g}% CI Upper"], rows,
                    footnotes=note, stub=2)


# ================================================================ META-ANALYSIS core
def _tau2(theta, v, X, method, maxit=100, tol=1e-6, halving=5):
    N, p = X.shape
    w = 1 / v

    def P_of(wst):
        W = np.diag(wst)
        A = np.linalg.pinv(X.T @ W @ X)
        return W - W @ X @ A @ X.T @ W
    if N - p <= 0:
        return 0.0
    # Hedges
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    r_ols = theta - H @ theta
    he = max(0.0, (r_ols @ r_ols - np.sum(v * (1 - np.diag(H)))) / (N - p))
    if method == "HE":
        return he
    if method in ("HS", "DL"):
        P = P_of(w)
        q = float(theta @ P @ theta)
        if method == "HS":
            return max(0.0, (q - N) / w.sum())
        tr = np.trace(P)
        return max(0.0, (q - (N - p)) / tr) if tr > 0 else 0.0
    if method == "SJ":
        t0 = np.sum((theta - theta.mean()) ** 2) / N
        if t0 <= 0:
            return 0.0
        wsj = t0 / (v + t0)
        P = P_of(wsj)
        return max(0.0, float(theta @ P @ theta) / (N - p))
    t2 = he
    for _ in range(maxit):
        ws = 1 / (v + t2)
        P = P_of(ws)
        Pt = P @ theta
        if method == "ML":
            num = float(ws ** 2 @ (theta - X @ np.linalg.pinv(X.T @ np.diag(ws) @ X) @ X.T @ (ws * theta)) ** 2) - ws.sum()
            den = float(np.sum(ws ** 2))
            delta = num / den if den > 0 else 0.0
        elif method == "REML":
            den = float(np.trace(P @ P))
            delta = (float(Pt @ Pt) - np.trace(P)) / den if den > 0 else 0.0
        elif method == "EB":
            delta = (N / (N - p) * float(theta @ P @ theta) - N) / ws.sum()
        else:
            raise SyntaxError_(f"Unknown tau-squared estimator {method}")
        if abs(delta) < tol:
            break
        for k in range(halving + 1):
            nt = t2 + delta / 2 ** k
            if nt >= 0:
                t2 = nt
                break
        else:
            break
    return max(t2, 0.0)


def _meta_fit(theta, v, X, model, method, kh, cl):
    N, p = X.shape
    w = 1 / v
    t2 = _tau2(theta, v, X, method) if model == "RANDOM" else 0.0
    ws = 1 / (v + t2)
    W = np.diag(ws)
    A = np.linalg.pinv(X.T @ W @ X)
    beta = A @ X.T @ (ws * theta)
    cov = A.copy()
    dist = "z"
    skh = 1.0
    if kh and model == "RANDOM":
        r = theta - X @ beta
        skh = float(ws @ r ** 2) / (N - p) if N - p > 0 else 1.0
        if kh == "TRUNCATED":
            skh = max(1.0, skh)
        cov = cov * skh
        dist = "t"
    # FE residual heterogeneity
    Wf = np.diag(w)
    Af = np.linalg.pinv(X.T @ Wf @ X)
    bf = Af @ X.T @ (w * theta)
    Q = float(w @ (theta - X @ bf) ** 2)
    Hf = X @ Af @ X.T @ Wf
    trP = float(np.sum(w * (1 - np.diag(Hf))))
    s2 = (N - p) / trP if trP > 0 else 0.0
    return dict(beta=beta, cov=cov, tau2=t2, Q=Q, df=N - p, s2=s2, dist=dist, skh=skh, ws=ws, N=N, p=p)


def _crit(fit, cl):
    a = 1 - cl / 100
    if fit["dist"] == "t":
        return st.t.ppf(1 - a / 2, max(fit["df"], 1)), lambda z: 2 * st.t.sf(abs(z), max(fit["df"], 1))
    return st.norm.ppf(1 - a / 2), lambda z: 2 * st.norm.sf(abs(z))


def _hetero_rows(fit, cl):
    N, Q, df = fit["N"], fit["Q"], fit["df"]
    rows = [["Q", f(Q, 3)], ["df", fi(df)], ["Sig.", fp(st.chi2.sf(Q, df)) if df > 0 else ""]]
    if fit["p"] == 1:
        H2 = Q / (N - 1) if N > 1 else float("nan")
        I2 = max(0.0, (Q - (N - 1)) / Q) if Q > 0 else 0.0
        z = st.norm.ppf(1 - (1 - cl / 100) / 2)
        if N > 2:
            if Q > N:
                selh = 0.5 * (math.log(Q) - math.log(N - 1)) / (math.sqrt(2 * Q) - math.sqrt(2 * N - 3))
            else:
                selh = math.sqrt(1 / (2 * (N - 2)) * (1 - 1 / (3 * (N - 2) ** 2)))
            lh = math.sqrt(max(H2, 1e-300))
            LH, UH = safe_exp(math.log(lh) - z * selh) ** 2, safe_exp(math.log(lh) + z * selh) ** 2
            rows += [["H²", f"{f(H2, 3)}  ({f(LH, 3)} to {f(UH, 3)})"],
                     ["I² (%)", f"{pct(100 * I2)}  ({pct(100 * max(0, 1 - 1 / LH))} to {pct(100 * max(0, 1 - 1 / UH))})"]]
        else:
            rows += [["H²", f(H2, 3)], ["I² (%)", pct(100 * I2)]]
    t2, s2 = fit["tau2"], fit["s2"]
    if fit["p"] > 1:
        I2r = 100 * t2 / (t2 + s2) if t2 + s2 > 0 else 0.0
        H2r = (t2 + s2) / s2 if s2 > 0 else 1.0
        rows += [["I² residual (%)", pct(I2r)], ["H² residual", f(H2r, 3)]]
    rows += [["Tau²", f(t2, 4)], ["Tau", f(math.sqrt(t2), 4)]]
    return rows


def _es_continuous(d, es):
    n1, m1, s1, n2, m2, s2 = (d[k] for k in ("n1", "m1", "s1", "n2", "m2", "s2"))
    mdf = n1 + n2 - 2
    sp = np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / mdf)
    if es == "MD":
        return m1 - m2, s1 ** 2 / n1 + s2 ** 2 / n2
    if es == "GLASS":
        g = (m1 - m2) / s2
        return g, (n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n2 - 1))
    dd = (m1 - m2) / sp
    if es == "COHEND":
        return dd, (n1 + n2) / (n1 * n2) + dd ** 2 / (2 * (n1 + n2))
    J = np.exp(np.array([math.lgamma(m / 2) - math.lgamma((m - 1) / 2) for m in mdf])) / np.sqrt(mdf / 2)
    g = J * dd
    return g, J ** 2 * ((n1 + n2) / (n1 * n2) + dd ** 2 / (2 * (n1 + n2)))


def _es_binary(a, b, c, dd, es, cc=0.5):
    zero = (a == 0) | (b == 0) | (c == 0) | (dd == 0)
    A, B, C, D = (x + np.where(zero, cc, 0.0) for x in (a, b, c, dd))
    n1, n2 = A + B, C + D
    if es == "LOGOR":
        return np.log(A * D / (B * C)), 1 / A + 1 / B + 1 / C + 1 / D
    if es == "LOGRR":
        return np.log((A / n1) / (C / n2)), 1 / A - 1 / n1 + 1 / C - 1 / n2
    if es == "RD":
        p1, p2 = a / (a + b), c / (c + dd)
        return p1 - p2, p1 * (1 - p1) / (a + b) + p2 * (1 - p2) / (c + dd)
    if es == "LOGPETOOR":
        n1, n2 = a + b, c + dd
        n = n1 + n2
        E = n1 * (a + c) / n
        V = n1 * n2 * (a + c) * (b + dd) / (n ** 2 * (n - 1))
        return (a - E) / V, 1 / V
    raise SyntaxError_(f"Unknown effect size {es}")


def _mh(a, b, c, d, es):
    n1, n2 = a + b, c + d
    n = n1 + n2
    if es == "RD":
        w = n1 * n2 / n
        est = np.sum(w * (a / n1 - c / n2)) / w.sum()
        var = np.sum((a * b * n2 ** 3 + c * d * n1 ** 3) / (n1 * n2 * n ** 2)) / w.sum() ** 2
        return est, var
    if es == "LOGRR":
        R, S = a * n2 / n, c * n1 / n
        var = np.sum((n1 * n2 * (a + c) - a * c * n) / n ** 2) / (R.sum() * S.sum())
        return math.log(R.sum() / S.sum()), var
    if es == "LOGOR":
        P, Q = (a + d) / n, (b + c) / n
        R, S = a * d / n, b * c / n
        var = (np.sum(P * R) / (2 * R.sum() ** 2) + np.sum(P * S + Q * R) / (2 * R.sum() * S.sum())
               + np.sum(Q * S) / (2 * S.sum() ** 2))
        return math.log(R.sum() / S.sum()), var
    if es == "LOGPETOOR":
        E = n1 * (a + c) / n
        V = n1 * n2 * (a + c) * (b + d) / (n ** 2 * (n - 1))
        return np.sum(a - E) / V.sum(), 1 / V.sum()
    raise SyntaxError_("Mantel-Haenszel is available for LOGOR, LOGRR, RD and LOGPETOOR")


ES_NAMES = {"HEDGESG": "Hedges' g", "COHEND": "Cohen's d", "GLASS": "Glass's delta", "MD": "Mean difference",
            "LOGOR": "Log odds ratio", "LOGRR": "Log risk ratio", "RD": "Risk difference",
            "LOGPETOOR": "Log Peto odds ratio", "ES": "Effect size"}


def meta(eng, rest, b):
    """META CONTINUOUS | BINARY | REGRESSION — see the help text for the subcommands."""
    ds = eng.ds
    head, _, tail = rest.partition("/")
    kind = head.strip().upper() or "CONTINUOUS"
    if kind not in ("CONTINUOUS", "BINARY", "REGRESSION"):
        raise SyntaxError_("META needs CONTINUOUS, BINARY or REGRESSION")
    d = sub_dict("/" + tail) if tail else {}
    model = "FIXED" if "FIXED" in _kw(d, "MODEL") else "RANDOM"
    crit = _body(d, "CRITERIA")
    cl = float(_opt(crit, "CILEVEL", 95.0))
    method = (_opt(_body(d, "MODEL") + " " + crit, "METHOD", "REML", str) or "REML").upper()
    if method not in ("REML", "ML", "DL", "HE", "HS", "SJ", "EB", "IV", "MH", "PETO"):
        raise SyntaxError_(f"Unknown METHOD {method}")
    khs = (_opt(crit, "KH", "NO", str) or "NO").upper()
    kh = "TRUNCATED" if khs.startswith("TRUNC") else bool(khs in ("YES", "TRUE"))
    study = eng.var(_body(d, "STUDY")) if "STUDY" in d else None
    datab = _body(d, "DATA")

    def vget(key):
        m = re.search(rf"\b{key}\s*=\s*(\S+)", datab, re.I)
        if not m:
            return None
        return eng.var(m.group(1))
    if re.search(r"\bES\s*=", datab, re.I):
        esvar = vget("ES")
        sevar, varvar = vget("SE"), vget("VAR")
        es = "ES"
    else:
        esvar = None
        es = (_body(d, "ES").strip().upper() or ("HEDGESG" if kind != "BINARY" else "LOGOR")).replace("'", "")
    covs = eng.varlist(tokens(_body(d, "COVARIATES")), numeric=True) if "COVARIATES" in d else []
    facs = eng.varlist(tokens(_body(d, "FACTORS"))) if "FACTORS" in d else []
    if method == "PETO":
        es = "LOGPETOOR"
    for desc, g in ds.groups():
        cols = {}
        if esvar:
            cols["es"] = ds.numeric(esvar, g)
            if sevar:
                cols["v"] = ds.numeric(sevar, g) ** 2
            elif varvar:
                cols["v"] = ds.numeric(varvar, g)
            else:
                raise SyntaxError_("META: /DATA ES=var needs SE=var or VAR=var")
        elif kind == "BINARY":
            for k in ("A", "B", "C", "D"):
                vv = vget(k)
                if not vv:
                    raise SyntaxError_("META BINARY needs /DATA A=events1 B=nonevents1 C=events2 D=nonevents2")
                cols[k.lower()] = ds.numeric(vv, g)
        else:
            keys = dict(N1="n1", MEAN1="m1", SD1="s1", N2="n2", MEAN2="m2", SD2="s2")
            for k, nm in keys.items():
                vv = vget(k)
                if not vv:
                    raise SyntaxError_("META CONTINUOUS needs /DATA N1= MEAN1= SD1= N2= MEAN2= SD2= (or ES= SE=)")
                cols[nm] = ds.numeric(vv, g)
        for c in covs:
            cols[c] = ds.numeric(c, g)
        for c in facs:
            cols[c] = ds.clean(c, g)
        if study:
            cols["_study"] = ds.clean(study, g)
        dat = pd.concat(cols, axis=1).dropna(subset=[k for k in cols if k != "_study"])
        if "__row__" in g:
            dat = dat[~g.loc[dat.index, "__row__"].duplicated()]
        if esvar:
            theta, v = dat["es"].to_numpy(float), dat["v"].to_numpy(float)
        elif kind == "BINARY":
            a_, b_, c_, d_ = (dat[k].to_numpy(float) for k in "abcd")
            theta, v = _es_binary(a_, b_, c_, d_, es)
        else:
            theta, v = _es_continuous({k: dat[k].to_numpy(float) for k in ("n1", "m1", "s1", "n2", "m2", "s2")}, es)
        ok = np.isfinite(theta) & np.isfinite(v) & (v > 0)
        dat, theta, v = dat[ok], theta[ok], v[ok]
        N = len(theta)
        if N < 2:
            b.text("Warning", T("META: fewer than 2 valid studies", desc))
            continue
        labels = [str(ds.value_label(study, x)) if study else str(i + 1) for i, x in enumerate(dat["_study"] if study else range(N))]
        X = np.ones((N, 1))
        names = ["(Intercept)"]
        if kind == "REGRESSION":
            for c in covs:
                X = np.column_stack([X, dat[c].to_numpy(float)])
                names.append(ds.var_label(c))
            for c in facs:
                levs = sorted(dat[c].unique())
                for lv in levs[:-1]:
                    X = np.column_stack([X, (dat[c] == lv).to_numpy(float)])
                    names.append(f"[{ds.var_label(c)}={ds.value_label(c, lv)}]")
            if X.shape[1] == 1:
                raise SyntaxError_("META REGRESSION needs /COVARIATES or /FACTORS")
        logscale = es.startswith("LOG")
        tr = (lambda x: safe_exp(x)) if logscale else None
        mname = model if method not in ("IV", "MH", "PETO") else "FIXED"
        fit = _meta_fit(theta, v, X, mname, method if mname == "RANDOM" else "DL", kh, cl)
        zc, pfun = _crit(fit, cl)
        esn = ES_NAMES.get(es, es)
        # study table
        wpct = 100 * fit["ws"] / fit["ws"].sum()
        z = st.norm.ppf(1 - (1 - cl / 100) / 2)
        se = np.sqrt(v)
        rows = []
        for i in range(N):
            r = [labels[i], f(theta[i], 3), f(se[i], 3), f(theta[i] - z * se[i], 3), f(theta[i] + z * se[i], 3), pct(wpct[i])]
            if tr:
                r += [f(tr(theta[i]), 3), f(tr(theta[i] - z * se[i]), 3), f(tr(theta[i] + z * se[i]), 3)]
            rows.append(r)
        hdr = ["Study", esn, "Std. Error", f"{cl:g}% CI Lower", f"{cl:g}% CI Upper", "Weight (%)"]
        if tr:
            hdr += [esn.replace("Log ", "").title(), "Lower", "Upper"]
        b.table(T("Effect Size Estimates for Individual Studies", desc), hdr, rows)
        mdesc = (f"{'Random' if mname == 'RANDOM' else 'Fixed'}-effects model" +
                 (f", tau² estimator {method}" if mname == "RANDOM" else "") +
                 (", Knapp-Hartung adjustment" if kh and mname == "RANDOM" else ""))
        if kind != "REGRESSION":
            est = float(fit["beta"][0])
            sev = math.sqrt(fit["cov"][0, 0])
            label = "Overall"
            extra = []
            if method in ("MH", "PETO") and kind == "BINARY" and not esvar:
                est, var = _mh(a_[ok], b_[ok], c_[ok], d_[ok], "LOGPETOOR" if method == "PETO" else es)
                sev = math.sqrt(var)
                label = "Overall (Mantel-Haenszel)" if method == "MH" else "Overall (Peto)"
                zc, pfun = st.norm.ppf(1 - (1 - cl / 100) / 2), (lambda zz: 2 * st.norm.sf(abs(zz)))
            zz = est / sev
            row = [label, f(est, 3), f(sev, 3), f(zz, 3), fp(pfun(zz)), f(est - zc * sev, 3), f(est + zc * sev, 3)]
            if tr:
                row += [f(tr(est), 3), f(tr(est - zc * sev), 3), f(tr(est + zc * sev), 3)]
            b.table(T("Meta-Analysis Summary", desc), ["", esn, "Std. Error", "t" if fit["dist"] == "t" else "Z", "Sig.",
                                                       f"{cl:g}% CI Lower", f"{cl:g}% CI Upper"] +
                    ([esn.replace("Log ", "").title(), "Lower", "Upper"] if tr else []), [row] + extra,
                    footnotes=[mdesc, f"Effect size: {esn}" + (" (0.5 added to every cell of studies with a zero cell)" if kind == "BINARY" and not esvar else "")])
            if mname == "RANDOM" and N > 2:
                pi_se = math.sqrt(fit["tau2"] + sev ** 2)
                tq = st.t.ppf(1 - (1 - cl / 100) / 2, N - 2)
                b.text("Prediction interval", T(f"{cl:g}% prediction interval for a new study: {f(est - tq * pi_se, 3)} to {f(est + tq * pi_se, 3)}" +
                                               (f" ({f(tr(est - tq * pi_se), 3)} to {f(tr(est + tq * pi_se), 3)})" if tr else ""), desc))
            b.table(T("Heterogeneity", desc), ["Statistic", "Value"], _hetero_rows(fit, cl),
                    footnotes=["Q, H² and I² come from the fixed-effects (inverse-variance) fit."])
            if True:  # forest plot
                lo_ = theta - z * se
                hi_ = theta + z * se
                b.chart({"type": "forest", "labels": labels + [label], "est": list(theta) + [est],
                         "lo": list(lo_) + [est - zc * sev], "hi": list(hi_) + [est + zc * sev],
                         "weights": list(wpct) + [None], "ref": 0.0, "exp": bool(tr),
                         "title": T(f"Forest plot — {esn}", desc), "xlabel": esn + (" (log scale)" if tr else "")})
        else:
            rows = []
            for j, nm in enumerate(names):
                bj, sj = fit["beta"][j], math.sqrt(max(fit["cov"][j, j], 0))
                zz = bj / sj if sj > 0 else float("nan")
                rows.append([nm, f(bj, 3), f(sj, 3), f(zz, 3), fp(pfun(zz)), f(bj - zc * sj, 3), f(bj + zc * sj, 3)])
            b.table(T("Meta-Regression Coefficients", desc), ["Parameter", "Coefficient", "Std. Error",
                                                               "t" if fit["dist"] == "t" else "Z", "Sig.",
                                                               f"{cl:g}% CI Lower", f"{cl:g}% CI Upper"], rows,
                    footnotes=[mdesc, f"Effect size: {esn}"])
            L = np.eye(len(names))[1:]
            Lb = L @ fit["beta"]
            W2 = float(Lb @ np.linalg.pinv(L @ fit["cov"] @ L.T) @ Lb)
            dfm = len(names) - 1
            if fit["dist"] == "t":
                Fv = W2 / dfm
                mt = [["F", f(Fv, 3), f"{dfm}, {fit['df']}", fp(st.f.sf(Fv, dfm, fit["df"]))]]
            else:
                mt = [["Wald Chi-Square", f(W2, 3), fi(dfm), fp(st.chi2.sf(W2, dfm))]]
            b.table(T("Test of Moderators", desc), ["Statistic", "Value", "df", "Sig."], mt)
            hr = _hetero_rows(fit, cl)
            if mname == "RANDOM":
                tc = _tau2(theta, v, np.ones((N, 1)), method)
                R2 = max(0.0, (tc - fit["tau2"]) / tc) if tc > 0 else 0.0
                hr.append(["R² (%)", pct(100 * R2)])
            b.table(T("Residual Heterogeneity", desc), ["Statistic", "Value"], hr)
            if len(covs) == 1 and not facs:
                xs = dat[covs[0]].to_numpy(float)
                gx = np.linspace(xs.min(), xs.max(), 50)
                b.chart({"type": "lines", "points": [xs.tolist(), theta.tolist()],
                         "series": [{"name": "Fitted", "x": gx.tolist(), "y": (fit["beta"][0] + fit["beta"][1] * gx).tolist()}],
                         "title": T(f"Bubble plot — {esn} by {ds.var_label(covs[0])}", desc),
                         "xlabel": ds.var_label(covs[0]), "ylabel": esn})


# ================================================================ MEDIATE
def _ols_cov(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    s2 = float(r @ r) / (len(y) - X.shape[1])
    return beta, s2 * np.linalg.pinv(X.T @ X), s2


def _logit_cov(y, X):
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ beta)))
        W = p * (1 - p)
        H = (X.T * W) @ X
        step = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    return beta, np.linalg.pinv((X.T * (p * (1 - p))) @ X), 1.0


def _effects(bt, th, s2, a1, a0, ms, cs, mb, yb):
    """Mediation statistics from mediator coefficients bt=(b0,b1,b2...) and outcome th=(t0,t1,t2,t3,t4...)."""
    b0, b1, b2 = bt[0], bt[1], bt[2:]
    t1, t2, t3 = th[1], th[2], th[3]
    lin = b0 + b2 @ cs
    da = a1 - a0
    out = {}
    if not yb and not mb:
        CDE = (t1 + t3 * ms) * da
        NDE = (t1 + t3 * (lin + b1 * a0)) * da
        NIE = (t2 * b1 + t3 * b1 * a1) * da
        PIE = (t2 * b1 + t3 * b1 * a0) * da
        INTm = t3 * b1 * da ** 2
    elif not yb and mb:
        K = 1 / (1 + np.exp(-(lin + b1 * a1)))
        D = 1 / (1 + np.exp(-(lin + b1 * a0)))
        CDE = (t1 + t3 * ms) * da
        NDE = (t1 + t3 * D) * da
        NIE = (t2 + t3 * a1) * (K - D)
        PIE = (t2 + t3 * a0) * (K - D)
        INTm = t3 * da * (K - D)
    else:
        if not mb:
            m1 = lin + b1 * a1
            m0 = lin + b1 * a0
            ORc = safe_exp((t1 + t3 * ms) * da)
            ORn = safe_exp((t1 + t3 * (lin + b1 * a0) + t3 * t2 * s2) * da + 0.5 * t3 ** 2 * s2 * (a1 ** 2 - a0 ** 2))
            ORi = safe_exp((t2 * b1 + t3 * b1 * a1) * da)
            ORp = safe_exp((t2 * b1 + t3 * b1 * a0) * da)
            kap = safe_exp(t2 * ms + t3 * a0 * ms - (t2 + t3 * a0) * m0 - 0.5 * (t2 + t3 * a0) ** 2 * s2)
            base = -t2 * ms - t3 * a0 * ms
            ph1 = t1 * da + base + (t2 + t3 * a1) * m1 + 0.5 * (t2 + t3 * a1) ** 2 * s2
            ph2 = base + (t2 + t3 * a0) * m1 + 0.5 * (t2 + t3 * a0) ** 2 * s2
            ph3 = t1 * da + base + (t2 + t3 * a1) * m0 + 0.5 * (t2 + t3 * a1) ** 2 * s2
            ph4 = base + (t2 + t3 * a0) * m0 + 0.5 * (t2 + t3 * a0) ** 2 * s2
            ORim = safe_exp(ph1) - safe_exp(ph2) - safe_exp(ph3) + safe_exp(ph4)
            ORir = safe_exp(ph3) - safe_exp(ph4) - ORc + 1
        else:
            P = lambda a_, ab: safe_exp(t2 + t3 * a_ + lin + b1 * ab)
            F0, F1, F2, F3 = P(a1, a1), P(a1, a0), P(a0, a0), P(a0, a1)
            S0, S1 = safe_exp(lin + b1 * a1), safe_exp(lin + b1 * a0)
            ORc = safe_exp((t1 + t3 * ms) * da)
            ORn = (1 + F1) / (1 + F2) * safe_exp(t1 * da)
            ORi = (1 + S1) * (1 + F0) / ((1 + S0) * (1 + F1))
            ORp = (1 + S1) * (1 + F3) / ((1 + S0) * (1 + F2))
            kap = safe_exp(t2 * ms + t3 * a0 * ms) * (1 + S1) / (1 + F2)
            I1, I2 = t1 * da - t2 * ms - t3 * a0 * ms, -t2 * ms - t3 * a0 * ms
            ORim = (safe_exp(I1) * (1 + F0) / (1 + S0) - safe_exp(I2) * (1 + F3) / (1 + S0)
                    - safe_exp(I1) * (1 + F1) / (1 + S1) + safe_exp(I2) * (1 + F2) / (1 + S1))
            ORir = safe_exp(I1) * (1 + F1) / (1 + S1) - safe_exp(I2) * (1 + F2) / (1 + S1) - ORc + 1
        ORt = ORn * ORi
        out.update({"OR CDE": ORc, "OR NDE": ORn, "OR NIE": ORi, "OR TE": ORt, "OR PIE": ORp})
        eTE, eCDE, eIm, eIr, ePIE = ORt - 1, kap * (ORc - 1), kap * ORim, kap * ORir, ORp - 1
        CDE, INTm, INTr, PIE = eCDE, eIm, eIr, ePIE
        NDE, NIE = eCDE + eIr, ePIE + eIm
        TE = eTE
        PE, TDE, PAI = PIE + INTm + INTr, CDE + INTm + INTr, INTm + INTr
        out.update({"excRR CDE": CDE, "excRR NDE": NDE, "excRR NIE": NIE, "excRR TE": TE, "excRR PIE": PIE,
                    "excRR INTmed": INTm, "excRR INTref": INTr, "excRR PE": PE, "excRR TDE": TDE, "excRR PAI": PAI})
        if TE != 0:
            out.update({"Proportion mediated": NIE / TE, "Percent due to interaction": PAI / TE,
                        "Percent eliminated": PE / TE})
        return out
    TE = NDE + NIE
    INTr = NDE - CDE
    PE, TDE, PAI = PIE + INTm + INTr, CDE + INTm + INTr, INTm + INTr
    out.update({"CDE": CDE, "NDE": NDE, "NIE": NIE, "TE": TE, "PIE": PIE, "INTmed": INTm, "INTref": INTr,
                "PE": PE, "TDE": TDE, "PAI": PAI})
    if TE != 0:
        out.update({"Proportion mediated": NIE / TE, "Percent due to interaction": PAI / TE, "Percent eliminated": PE / TE})
    return out


def mediate(eng, rest, b):
    """MEDIATE y WITH exposure mediator [/COVARIATES=c ...] [/OUTCOME=CONTINUOUS|BINARY]
    [/MEDIATOR=CONTINUOUS|BINARY] [/INTERACTION=YES|NO] [/EXPOSURE=a* a] [/MSTAR=m] [/BOOTSTRAP=n]"""
    ds = eng.ds
    head, _, tail = rest.partition("/")
    tk = tokens(head)
    ups = [t.upper() for t in tk]
    if "WITH" not in ups or len(tk) - ups.index("WITH") - 1 != 2:
        raise SyntaxError_("MEDIATE needs: outcome WITH exposure mediator")
    iw = ups.index("WITH")
    y = eng.var(tk[0])
    a, m = eng.var(tk[iw + 1]), eng.var(tk[iw + 2])
    d = sub_dict("/" + tail) if tail else {}
    covs = eng.varlist(tokens(_body(d, "COVARIATES")), numeric=True) if "COVARIATES" in d else []
    yb = "BINARY" in _kw(d, "OUTCOME")
    mb = "BINARY" in _kw(d, "MEDIATOR")
    inter = "NO" not in _kw(d, "INTERACTION")
    cl = float(_opt(_body(d, "CRITERIA"), "CILEVEL", 95.0))
    mb_ = re.search(r"\d+", _body(d, "BOOTSTRAP"))
    nboot = (int(mb_.group(0)) if mb_ else 1000) if "BOOTSTRAP" in d else 0
    for desc, g in ds.groups():
        dat = pd.concat({k: ds.numeric(k, g) for k in [y, a, m] + covs}, axis=1).dropna()
        n = len(dat)
        if n < len(covs) + 6:
            b.text("Warning", T("MEDIATE: too few cases", desc))
            continue
        A, M, Y = (dat[k].to_numpy(float) for k in (a, m, y))
        C = dat[covs].to_numpy(float) if covs else np.empty((n, 0))
        for nm, arr, flag in ((m, M, mb), (y, Y, yb)):
            if flag and not set(np.unique(arr)) <= {0.0, 1.0}:
                raise SyntaxError_(f"MEDIATE: binary variable {nm} must be coded 0/1")
        ex = _body(d, "EXPOSURE")
        exv = [float(x) for x in tokens(ex) if x != ","] if ex.strip() else []
        a0, a1 = (exv[0], exv[1]) if len(exv) >= 2 else (0.0, 1.0)
        ms = float(_body(d, "MSTAR")) if _body(d, "MSTAR").strip() else (0.0 if mb else float(M.mean()))
        cs = C.mean(axis=0) if covs else np.zeros(0)

        def fit_all(Av, Mv, Yv, Cv):
            Xm = np.column_stack([np.ones(len(Av)), Av, Cv])
            bt, Sb, s2 = (_logit_cov if mb else _ols_cov)(Mv, Xm)
            Xy = np.column_stack([np.ones(len(Av)), Av, Mv, Av * Mv if inter else np.zeros(len(Av)), Cv])
            keep = [0, 1, 2] + ([3] if inter else []) + list(range(4, Xy.shape[1]))
            th_k, St_k, _ = (_logit_cov if yb else _ols_cov)(Yv, Xy[:, keep])
            th = np.zeros(Xy.shape[1])
            th[keep] = th_k
            St = np.zeros((Xy.shape[1], Xy.shape[1]))
            St[np.ix_(keep, keep)] = St_k
            return bt, Sb, th, St, s2
        bt, Sb, th, St, s2 = fit_all(A, M, Y, C)
        # model tables
        mn = ["(Intercept)", ds.var_label(a)] + [ds.var_label(c) for c in covs]
        on = ["(Intercept)", ds.var_label(a), ds.var_label(m), f"{ds.var_label(a)} * {ds.var_label(m)}"] + [ds.var_label(c) for c in covs]
        for title, est, cv, nmz in ((f"Mediator Model ({'logistic' if mb else 'linear'}): {ds.var_label(m)}", bt, Sb, mn),
                                    (f"Outcome Model ({'logistic' if yb else 'linear'}): {ds.var_label(y)}", th, St, on)):
            rows = []
            for j, nm in enumerate(nmz):
                if cv[j, j] == 0 and est[j] == 0:
                    continue
                se = math.sqrt(cv[j, j])
                zz = est[j] / se
                rows.append([nm, f(est[j], 4), f(se, 4), f(zz, 3), fp(2 * st.norm.sf(abs(zz)))] +
                            ([f(safe_exp(est[j]), 4)] if "logistic" in title else []))
            b.table(T(title, desc), ["Parameter", "B", "Std. Error", "Z", "Sig."] + (["Exp(B)"] if "logistic" in title else []), rows)
        base = _effects(bt, th, s2, a1, a0, ms, cs, mb, yb)
        z = st.norm.ppf(1 - (1 - cl / 100) / 2)
        par = np.concatenate([bt, th])
        Sig = np.zeros((len(par), len(par)))
        Sig[:len(bt), :len(bt)] = Sb
        Sig[len(bt):, len(bt):] = St

        def fpar(p_):
            return _effects(p_[:len(bt)], p_[len(bt):], s2, a1, a0, ms, cs, mb, yb)
        keys = list(base)
        grads = {k: np.zeros(len(par)) for k in keys}
        for j in range(len(par)):
            if Sig[j, j] == 0:
                continue
            h = 1e-6 * max(1, abs(par[j]))
            e = np.zeros(len(par))
            e[j] = h
            fp_, fm_ = fpar(par + e), fpar(par - e)
            for k in keys:
                if k in fp_ and k in fm_:
                    grads[k][j] = (fp_[k] - fm_[k]) / (2 * h)
        boot = None
        if nboot:
            rng = np.random.default_rng(2000000)
            boot = {k: [] for k in keys}
            for _ in range(nboot):
                ix = rng.integers(0, n, n)
                try:
                    bt_b, _, th_b, _, s2_b = fit_all(A[ix], M[ix], Y[ix], C[ix])
                    r_ = _effects(bt_b, th_b, s2_b, a1, a0, ms, cs, mb, yb)
                except (np.linalg.LinAlgError, ValueError, OverflowError, ZeroDivisionError):
                    continue
                for k in keys:
                    if k in r_:
                        boot[k].append(r_[k])
        rows = []
        for k in keys:
            v_ = base[k]
            se = math.sqrt(max(float(grads[k] @ Sig @ grads[k]), 0))
            if k.startswith("OR "):
                lse = se / v_ if v_ > 0 else float("nan")
                lo, hi = safe_exp(math.log(v_) - z * lse), safe_exp(math.log(v_) + z * lse)
                zz = math.log(v_) / lse if lse > 0 else float("nan")
            else:
                lo, hi = v_ - z * se, v_ + z * se
                zz = v_ / se if se > 0 else float("nan")
            r = [k, f(v_, 4), f(se, 4), f(zz, 3), fp(2 * st.norm.sf(abs(zz))), f(lo, 4), f(hi, 4)]
            if boot is not None:
                xs = np.sort(np.asarray(boot[k], float))
                xs = xs[np.isfinite(xs)]
                if len(xs) > 10:
                    r += [f(xs.std(ddof=1), 4), f(_pct_interp(xs, (1 - cl / 100) / 2), 4), f(_pct_interp(xs, 1 - (1 - cl / 100) / 2), 4)]
                else:
                    r += ["", "", ""]
            rows.append(r)
        hdr = ["Effect", "Estimate", "Std. Error (delta)", "Z", "Sig.", f"{cl:g}% CI Lower", f"{cl:g}% CI Upper"]
        if boot is not None:
            hdr += ["Bootstrap SE", f"Bootstrap {cl:g}% Lower", f"Bootstrap {cl:g}% Upper"]
        fn = [f"Exposure contrast: {ds.var_label(a)} = {a1:g} vs {a0:g}; CDE evaluated at {ds.var_label(m)} = {ms:g}" +
              ("; covariates at their means" if covs else "") + ".",
              "CDE controlled direct, NDE natural direct, NIE natural indirect, TE total effect, PIE pure indirect, "
              "INTref / INTmed reference / mediated interaction, PE portion eliminated, TDE total direct, PAI portion attributable to interaction."]
        if yb:
            fn.append("Binary outcome: odds-ratio effects, and excess relative risks under the rare-outcome approximation.")
        if not inter:
            fn.append("No exposure × mediator interaction term in the model.")
        if boot is not None:
            fn.append(f"Bootstrap: {nboot} case-resampling samples, percentile intervals.")
        b.table(T("Mediation Effects", desc), hdr, rows, footnotes=fn)
