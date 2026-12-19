"""Dialogs for batch 2 of the SPSS Algorithms guide (stats3, stats_mv, stats_ts).
Each builds SPSS syntax with ProcDialog, so OK runs it and Paste sends it to the Syntax Editor."""

import re

from .dialogs import J, ProcDialog, assemble, fmt_input, need


def _int(v, key, what, lo=0):
    try:
        x = int(float(str(v[key]).strip()))
    except ValueError:
        raise ValueError(f"{what} must be a whole number.")
    if x < lo:
        raise ValueError(f"{what} must be at least {lo}.")
    return x


def _num(v, key, what):
    try:
        return float(str(v[key]).strip())
    except ValueError:
        raise ValueError(f"{what} must be a number.")


def _head(cmd, deps, facs, covs):
    return f"{cmd} {J(deps)}" + (f" BY {J(facs)}" if facs else "") + (f" WITH {J(covs)}" if covs else "")


# ------------------------------------------------------------------ Descriptive: P-P / Q-Q
def _pplot(app, kind):
    dists = {"Normal": "NORMAL", "Exponential": "EXPONENTIAL", "Uniform": "UNIFORM", "Lognormal": "LNORMAL"}
    fracs = {"Blom's": "BLOM", "Rankit": "RANKIT", "Tukey's": "TUKEY", "Van der Waerden's": "VW"}

    def build(v):
        vs = need(v, "vars", "variable")
        return assemble("PPLOT", [f"VARIABLES={J(vs)}", f"TYPE={kind}", f"DIST={dists[v['dist']]}",
                                  f"FRACTION={fracs[v['frac']]}"])

    ProcDialog(app, f"{kind} Plots", [dict(key="vars", label="Variables:", numeric=True, height=8)],
               [("combo", "dist", "Test distribution:", list(dists), "Normal"),
                ("combo", "frac", "Proportion estimation formula:", list(fracs), "Blom's"),
                ("note", "Distribution parameters are estimated from the data."
                 + (" A detrended plot is shown as well." if kind == "Q-Q" else ""))], build)


def pp_plot(app):
    _pplot(app, "P-P")


def qq_plot(app):
    _pplot(app, "Q-Q")


# ------------------------------------------------------------------ Regression: ordinal / multinomial / GENLIN
def ordinal(app):
    links = {"Logit": "LOGIT", "Probit": "PROBIT", "Complementary log-log": "CLOGLOG",
             "Negative log-log": "NLOGLOG", "Cauchit": "CAUCHIT"}

    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        pr = ["FIT", "PARAMETER", "SUMMARY"] + (["TPARALLEL"] if v["par"] else [])
        return assemble(_head("PLUM", [dep], v["facs"], v["covs"]),
                        [f"CRITERIA=CIN({v['ci']})", f"LINK={links[v['link']]}", "PRINT=" + " ".join(pr)])

    ProcDialog(app, "Ordinal Regression", [dict(key="dep", label="Dependent (ordinal):", multi=False),
                                           dict(key="facs", label="Factor(s):", height=4),
                                           dict(key="covs", label="Covariate(s):", numeric=True, height=4)],
               [("combo", "link", "Link:", list(links), "Logit"),
                ("check", "par", "Test of parallel lines", True),
                ("entry", "ci", "Confidence interval (%):", "95", 5),
                ("note", "Shows model fit, goodness of fit, pseudo R-square and threshold / location estimates.")], build)


def multinomial(app):
    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        pr = ["PARAMETER", "SUMMARY", "LRT", "FIT"] + (["CLASSTABLE"] if v["cls"] else [])
        return assemble(_head(f"NOMREG {dep} (BASE={v['base']})", [], v["facs"], v["covs"]).replace("  ", " "),
                        [f"CRITERIA=CIN({v['ci']})", "PRINT=" + " ".join(pr)])

    ProcDialog(app, "Multinomial Logistic Regression", [dict(key="dep", label="Dependent:", multi=False),
                                                         dict(key="facs", label="Factor(s):", height=4),
                                                         dict(key="covs", label="Covariate(s):", numeric=True, height=4)],
               [("radio", "base", "Reference category:", [("LAST", "Last category"), ("FIRST", "First category")], "LAST"),
                ("check", "cls", "Classification table", True),
                ("entry", "ci", "Confidence interval (%):", "95", 5)], build)


def genlin(app):
    dists = {"Linear (normal, identity)": ("NORMAL", "IDENTITY"),
             "Poisson log-linear": ("POISSON", "LOG"),
             "Negative binomial with log link (k = 1)": ("NEGBIN", "LOG"),
             "Negative binomial, estimate k": ("NEGBIN(MLE)", "LOG"),
             "Gamma with log link": ("GAMMA", "LOG"),
             "Inverse Gaussian with log link": ("IGAUSS", "LOG"),
             "Binary logistic": ("BINOMIAL", "LOGIT"),
             "Binary probit": ("BINOMIAL", "PROBIT"),
             "Complementary log-log (binary)": ("BINOMIAL", "CLOGLOG")}

    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        dist, link = dists[v["dist"]]
        extra = ""
        if dist == "NEGBIN(MLE)":
            dist, extra = "NEGBIN", " NEGBIN(MLE)"
        terms = v["facs"] + v["covs"]
        if not terms:
            raise ValueError("Select at least one factor or covariate.")
        head = f"GENLIN {dep}" + (" (REFERENCE=FIRST)" if dist == "BINOMIAL" and v["ref"] == "FIRST" else "")
        head += (f" BY {J(v['facs'])}" if v["facs"] else "") + (f" WITH {J(v['covs'])}" if v["covs"] else "")
        save = [kw for k, kw in (("spred", "MEANPRED"), ("sres", "PEARSONRESID"), ("sdev", "DEVIANCERESID")) if v[k]]
        subs = [f"MODEL {J(terms)} DISTRIBUTION={dist}{extra} LINK={link}",
                f"CRITERIA SCALE={v['scale']} CILEVEL={v['ci']}", "PRINT MODELINFO FIT SUMMARY SOLUTION"]
        if save:
            subs.append("SAVE " + " ".join(save))
        return assemble(head, subs)

    ProcDialog(app, "Generalized Linear Models", [dict(key="dep", label="Dependent Variable:", multi=False),
                                                   dict(key="facs", label="Factor(s):", height=4),
                                                   dict(key="covs", label="Covariate(s):", numeric=True, height=4)],
               [("combo", "dist", "Type of model:", list(dists), "Poisson log-linear"),
                ("radio", "ref", "Binary response reference category:", [("LAST", "Last (model the first)"),
                                                                         ("FIRST", "First (model the last)")], "FIRST"),
                ("radio", "scale", "Scale parameter method:", [("MLE", "Maximum likelihood"), ("PEARSON", "Pearson chi-square"),
                                                               ("DEVIANCE", "Deviance")], "MLE"),
                ("entry", "ci", "Confidence interval (%):", "95", 5),
                ("section", "Save"), ("check", "spred", "Predicted value of mean of response", False),
                ("check", "sres", "Pearson residual", False), ("check", "sdev", "Deviance residual", False)], build)


# ------------------------------------------------------------------ GLM multivariate / repeated, MIXED
def multivariate(app):
    def build(v):
        deps = need(v, "deps", "dependent variable")
        if len(deps) < 2:
            raise ValueError("Select at least two dependent variables (use Univariate for one).")
        pr = [kw for k, kw in (("desc", "DESCRIPTIVE"), ("eta", "ETASQ"), ("homo", "HOMOGENEITY")) if v[k]]
        subs = ["METHOD=SSTYPE(3)"] + (["PRINT=" + " ".join(pr)] if pr else [])
        if v["model"] == "main" and v["facs"]:
            subs.append("DESIGN=" + J(v["facs"] + v["covs"]))
        return assemble(_head("GLM", deps, v["facs"], v["covs"]), subs)

    ProcDialog(app, "Multivariate (MANOVA)", [dict(key="deps", label="Dependent Variables:", numeric=True, height=5),
                                              dict(key="facs", label="Fixed Factor(s):", height=4),
                                              dict(key="covs", label="Covariate(s):", numeric=True, height=3)],
               [("radio", "model", "Model:", [("full", "Full factorial"), ("main", "Main effects only")], "full"),
                ("check", "desc", "Descriptive statistics", True), ("check", "eta", "Partial eta squared", True),
                ("check", "homo", "Homogeneity tests (Box's M, Levene)", True),
                ("note", "Pillai, Wilks, Hotelling and Roy tests plus univariate Type III tests for each dependent.")], build)


def repeated(app):
    def build(v):
        name = re.sub(r"\W", "_", v["wname"].strip()) or "factor1"
        k = _int(v, "levels", "Number of levels", 2)
        deps = need(v, "deps", "within-subject variable")
        if len(deps) != k:
            raise ValueError(f"Select exactly {k} within-subject variables, in level order (you selected {len(deps)}).")
        pr = [kw for key, kw in (("desc", "DESCRIPTIVE"), ("eta", "ETASQ")) if v[key]]
        subs = [f"WSFACTOR={name} {k} {v['contrast']}", "METHOD=SSTYPE(3)"] + (["PRINT=" + " ".join(pr)] if pr else [])
        subs.append(f"WSDESIGN={name}")
        return assemble(_head("GLM", deps, v["facs"], v["covs"]), subs)

    ProcDialog(app, "Repeated Measures", [dict(key="deps", label="Within-Subjects Variables (in order):", numeric=True, height=6),
                                          dict(key="facs", label="Between-Subjects Factor(s):", height=3),
                                          dict(key="covs", label="Covariate(s):", numeric=True, height=3)],
               [("entry", "wname", "Within-subject factor name:", "time", 12),
                ("entry", "levels", "Number of levels:", "3", 5),
                ("combo", "contrast", "Contrast:", ["Polynomial", "Deviation", "Simple", "Helmert", "Repeated"], "Polynomial"),
                ("check", "desc", "Descriptive statistics", True), ("check", "eta", "Partial eta squared", True),
                ("note", "Shows multivariate tests, Mauchly's sphericity test, Greenhouse-Geisser / Huynh-Feldt / "
                         "lower-bound corrections, within-subject contrasts and between-subject effects.")], build)


def mixed(app):
    covs_r = {"Variance components": "VC", "Identity": "ID", "Unstructured": "UN", "Diagonal": "DIAG"}
    covs_rep = {"Diagonal": "DIAG", "Identity": "ID", "Compound symmetry": "CS", "AR(1)": "AR1", "Unstructured": "UN"}

    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        facs, covs = v["facs"], v["covs"]
        subj = v["subj"]
        if v["model"] == "full" and facs:
            import itertools
            fx = [" * ".join(c) for k in range(1, len(facs) + 1) for c in itertools.combinations(facs, k)] + covs
        else:
            fx = facs + covs
        subs = [f"FIXED={' '.join(t.replace(' ', '') for t in fx)} | SSTYPE(3)" if fx else "FIXED=| SSTYPE(3)",
                f"METHOD={v['method']}", "PRINT=SOLUTION TESTCOV"]
        reff = (["INTERCEPT"] if v["rint"] else []) + v["rslope"]
        if reff:
            if not subj:
                raise ValueError("Random effects need a Subjects variable.")
            subs.append(f"RANDOM={J(reff)} | SUBJECT({'*'.join(subj)}) COVTYPE({covs_r[v['rcov']]})")
        if v["rep"]:
            if not subj:
                raise ValueError("Repeated measures need a Subjects variable.")
            subs.append(f"REPEATED={v['rep'][0]} | SUBJECT({'*'.join(subj)}) COVTYPE({covs_rep[v['repcov']]})")
        return assemble(_head("MIXED", [dep], facs, covs), subs)

    ProcDialog(app, "Linear Mixed Models", [dict(key="dep", label="Dependent Variable:", multi=False, numeric=True),
                                            dict(key="facs", label="Factor(s):", height=3),
                                            dict(key="covs", label="Covariate(s):", numeric=True, height=3),
                                            dict(key="subj", label="Subjects:", height=2),
                                            dict(key="rslope", label="Random slopes (covariates):", numeric=True, height=2),
                                            dict(key="rep", label="Repeated (time / occasion):", multi=False)],
               [("radio", "model", "Fixed effects:", [("full", "Full factorial"), ("main", "Main effects")], "full"),
                ("check", "rint", "Random intercept for each subject", True),
                ("combo", "rcov", "Random-effects covariance:", list(covs_r), "Variance components"),
                ("combo", "repcov", "Repeated covariance:", list(covs_rep), "Diagonal"),
                ("radio", "method", "Estimation:", [("REML", "Restricted maximum likelihood"), ("ML", "Maximum likelihood")], "REML"),
                ("note", "Type III F tests use Satterthwaite degrees of freedom. Data must be in long format "
                         "(one row per measurement).")], build)


# ------------------------------------------------------------------ Survival: life tables
def life_tables(app):
    def build(v):
        t = need(v, "time", "time variable")[0]
        s = need(v, "status", "status variable")[0]
        mx, wd = _num(v, "max", "Display time intervals 0 through"), _num(v, "by", "Interval width")
        if wd <= 0 or mx <= 0:
            raise ValueError("Interval values must be positive.")
        tab = f"TABLES={t}"
        if v["fac"]:
            tab += f" BY {v['fac'][0]}({_num(v, 'fmin', 'Factor minimum'):g} {_num(v, 'fmax', 'Factor maximum'):g})"
        ev = fmt_input(v["event"], app.ds.vars[s].type == "string")
        pl = [kw for k, kw in (("psurv", "SURVIVAL"), ("poms", "OMS"), ("plog", "LOGSURV"), ("phaz", "HAZARD"),
                               ("pden", "DENSITY")) if v[k]]
        subs = [tab, f"INTERVAL=THRU {mx:g} BY {wd:g}", f"STATUS={s}({ev})", "PRINT=TABLE"]
        if pl:
            subs.append("PLOTS (" + " ".join(pl) + ")=" + t)
        if v["fac"] and v["cmp"]:
            subs.append(f"COMPARE={t} BY {v['fac'][0]}")
        return assemble("SURVIVAL", subs)

    ProcDialog(app, "Life Tables", [dict(key="time", label="Time:", multi=False, numeric=True),
                                    dict(key="status", label="Status:", multi=False),
                                    dict(key="fac", label="Factor:", multi=False, numeric=True)],
               [("entry", "event", "Value indicating the event has occurred:", "1", 8),
                ("entry", "max", "Display time intervals 0 through:", "60", 8), ("entry", "by", "by:", "12", 8),
                ("entry", "fmin", "Factor range minimum:", "1", 6), ("entry", "fmax", "maximum:", "2", 6),
                ("check", "cmp", "Compare levels of factor (Wilcoxon / Gehan)", True),
                ("section", "Plots"), ("check", "psurv", "Survival", True), ("check", "poms", "One minus survival", False),
                ("check", "plog", "Log survival", False), ("check", "phaz", "Hazard", False), ("check", "pden", "Density", False)],
               build)


# ------------------------------------------------------------------ Forecasting
def _transforms(v):
    subs = []
    if v.get("ln"):
        subs.append("LN")
    if str(v.get("diff", "")).strip() not in ("", "0"):
        subs.append(f"DIFF={_int(v, 'diff', 'Difference', 0)}")
    if str(v.get("sdiff", "")).strip() not in ("", "0"):
        subs.append(f"SDIFF={_int(v, 'sdiff', 'Seasonal difference', 0)}")
    if str(v.get("period", "")).strip():
        subs.append(f"PERIOD={_int(v, 'period', 'Period', 2)}")
    return subs


_TS_OPTS = [("check", "ln", "Natural log transform", False), ("entry", "diff", "Difference:", "0", 4),
            ("entry", "sdiff", "Seasonal difference:", "0", 4), ("entry", "period", "Periodicity (for seasonal):", "", 4)]


def autocorrelations(app):
    def build(v):
        vs = need(v, "vars", "variable")
        if not v["acf"] and not v["pacf"]:
            raise ValueError("Choose autocorrelations and/or partial autocorrelations.")
        subs = [f"MXAUTO {_int(v, 'lags', 'Maximum lags', 1)}", f"SERROR={v['se']}"] + _transforms(v)
        if v["acf"]:
            return assemble(f"ACF VARIABLES={J(vs)}", subs + (["PACF"] if v["pacf"] else []))
        return assemble(f"PACF VARIABLES={J(vs)}", [s for s in subs if not s.startswith("SERROR")])

    ProcDialog(app, "Autocorrelations", [dict(key="vars", label="Variables:", numeric=True, height=6)],
               [("check", "acf", "Autocorrelations", True), ("check", "pacf", "Partial autocorrelations", True),
                ("entry", "lags", "Maximum number of lags:", "16", 4),
                ("radio", "se", "Standard error method:", [("IND", "Independence model"), ("MA", "Bartlett's approximation")], "IND")]
               + _TS_OPTS + [("note", "Cases are taken in file order; the series must have no gaps.")], build)


def cross_correlations(app):
    def build(v):
        vs = need(v, "vars", "variable")
        if len(vs) < 2:
            raise ValueError("Select at least two series.")
        return assemble(f"CCF VARIABLES={J(vs)}", [f"MXCROSS {_int(v, 'lags', 'Maximum lags', 1)}"] + _transforms(v))

    ProcDialog(app, "Cross-Correlations", [dict(key="vars", label="Variables:", numeric=True, height=6)],
               [("entry", "lags", "Maximum number of lags:", "7", 4)] + _TS_OPTS, build)


def seasonal_decomposition(app):
    def build(v):
        vs = need(v, "vars", "variable")
        p = _int(v, "period", "Periodicity", 2)
        subs = [f"MODEL={v['model']}", f"MA={v['ma']}" if v["ma"] != "AUTO" else "", f"PERIOD={p}"]
        return assemble(f"SEASON VARIABLES={J(vs)}", subs)

    ProcDialog(app, "Seasonal Decomposition", [dict(key="vars", label="Variables:", numeric=True, height=6)],
               [("entry", "period", "Periodicity (e.g. 12 for monthly, 4 for quarterly):", "12", 4),
                ("radio", "model", "Model type:", [("MULTIPLICATIVE", "Multiplicative"), ("ADDITIVE", "Additive")], "MULTIPLICATIVE"),
                ("radio", "ma", "Moving average weight:", [("AUTO", "Automatic"), ("EQUAL", "All points equal"),
                                                           ("CENTERED", "Endpoints weighted by .5")], "AUTO"),
                ("note", "Saves ERR_, SAS_ (seasonally adjusted), SAF_ (seasonal factors) and STC_ (trend-cycle) "
                         "variables. The first case is taken as season 1.")], build)


def exp_smoothing(app):
    models = {"Simple (no trend, no season)": "NN", "Simple seasonal (additive)": "NA",
              "Simple seasonal (multiplicative)": "NM", "Holt's linear trend": "LN",
              "Winters' additive": "LA", "Winters' multiplicative": "LM", "Exponential trend": "EN",
              "Exponential trend, additive season": "EA", "Exponential trend, multiplicative season": "EM",
              "Damped trend": "DN", "Damped trend, additive season": "DA", "Damped trend, multiplicative season": "DM"}

    def build(v):
        vs = need(v, "vars", "variable")
        m = models[v["model"]]
        subs = [f"MODEL={m}"]
        if m[1] != "N":
            subs.append(f"PERIOD={_int(v, 'period', 'Periodicity', 2)}")

        def par(key, label):
            if v["grid"]:
                return f"{label}=GRID(0.1, 0.9, 0.1)"
            return f"{label}={_num(v, key, label.title())}"
        subs.append(par("alpha", "ALPHA"))
        if m[0] != "N":
            subs.append(par("gamma", "GAMMA"))
        if m[1] != "N":
            subs.append(par("delta", "DELTA"))
        if m[0] == "D":
            subs.append(par("phi", "PHI"))
        return assemble(f"EXSMOOTH VARIABLES={J(vs)}", subs)

    ProcDialog(app, "Exponential Smoothing", [dict(key="vars", label="Variables:", numeric=True, height=6)],
               [("combo", "model", "Model:", list(models), "Simple (no trend, no season)"),
                ("entry", "period", "Periodicity (seasonal models):", "12", 4),
                ("entry", "alpha", "Alpha (level):", "0.1", 5), ("entry", "gamma", "Gamma (trend):", "0.1", 5),
                ("entry", "delta", "Delta (season):", "0.1", 5), ("entry", "phi", "Phi (trend damping):", "0.1", 5),
                ("check", "grid", "Grid search 0.1 to 0.9 for every parameter (best by SSE)", True),
                ("note", "Saves FIT_ and ERR_ variables.")], build)


def arima(app):
    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        p, d, q = (_int(v, k, k.upper()) for k in ("p", "d", "q"))
        sp, sd, sq = (_int(v, k, k.upper()) for k in ("sp", "sd", "sq"))
        model = f"({p},{d},{q})"
        subs = []
        if sp or sd or sq:
            model += f"({sp},{sd},{sq})"
            subs.append(f"PERIOD={_int(v, 'period', 'Periodicity', 2)}")
        model += " CONSTANT" if v["const"] else " NOCONSTANT"
        if v["ln"]:
            model += " LN"
        return assemble(f"ARIMA {dep}", [f"MODEL={model}"] + subs)

    ProcDialog(app, "ARIMA", [dict(key="dep", label="Dependent:", multi=False, numeric=True)],
               [("section", "Non-seasonal"), ("entry", "p", "Autoregressive (p):", "1", 4),
                ("entry", "d", "Difference (d):", "0", 4), ("entry", "q", "Moving average (q):", "0", 4),
                ("section", "Seasonal"), ("entry", "sp", "Seasonal AR (sp):", "0", 4),
                ("entry", "sd", "Seasonal difference (sd):", "0", 4), ("entry", "sq", "Seasonal MA (sq):", "0", 4),
                ("entry", "period", "Periodicity:", "12", 4),
                ("check", "const", "Include constant in model", True), ("check", "ln", "Natural log transform", False),
                ("note", "Exact maximum likelihood. Saves FIT_, ERR_, LCL_, UCL_ and SEP_ variables.")], build)
