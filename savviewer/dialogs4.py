"""Dialogs for batch 3 of the SPSS Algorithms guide (stats4): MVA, PROBIT, WLS, 2SLS,
QUANTILE REGRESSION, RATIO STATISTICS and SPCHART."""

from .dialogs import J, ProcDialog, assemble, need
from .dialogs3 import _int, _num


def _opt_float(v, key, what):
    s = str(v.get(key, "")).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        raise ValueError(f"{what} must be a number.")


# ------------------------------------------------------------------ Missing value analysis
def missing_values(app):
    def build(v):
        q = v["quant"]
        c = v["cats"]
        if not q:
            raise ValueError("Select at least one quantitative variable.")
        subs = []
        if c:
            subs.append(f"CATEGORICAL={J(c)}")
        if not v["univ"]:
            subs.append("NOUNIVARIATE")
        if v["ttest"]:
            subs.append(f"TTEST(PERCENT={_num(v, 'tpct', 'Percent missing for t tests'):g})")
        if v["tpat"]:
            subs.append(f"TPATTERN(PERCENT={_num(v, 'ppct', 'Pattern percent'):g})")
        if v["list"]:
            subs.append("LISTWISE")
        if v["pair"]:
            subs.append("PAIRWISE")
        saves = []
        if v["em"]:
            subs.append(f"EM(CONVERGENCE={_num(v, 'conv', 'Convergence'):g} ITERATIONS={_int(v, 'iter', 'Iterations', 1)})")
            if v["save"]:
                saves.append("EM")
        if v["reg"]:
            if len(q) < 2:
                raise ValueError("The regression method needs at least two quantitative variables.")
            add = v["addtype"] if v["addtype"] != "T" else f"T({_int(v, 'tdf', 'Degrees of freedom', 1)})"
            subs.append(f"REGRESSION ADDTYPE={add} NPREDICTORS={_int(v, 'npred', 'Maximum predictors', 1)} "
                        f"FLIMIT={_num(v, 'flimit', 'F to enter'):g}")
            if v["savereg"]:
                saves.append("REGRESSION")
        if saves:
            subs.append("SAVE=" + " ".join(saves))
        return assemble(f"MVA VARIABLES={J(q + c)}", subs)

    ProcDialog(app, "Missing Value Analysis", [dict(key="quant", label="Quantitative variables:", numeric=True, height=7),
                                               dict(key="cats", label="Categorical variables:", height=4)],
               [("section", "Display"), ("check", "univ", "Univariate statistics", True),
                ("check", "tpat", "Tabulated missing-value patterns", True),
                ("entry", "ppct", "Omit patterns with less than (% of cases):", "1", 6),
                ("check", "ttest", "Separate-variance t tests", True),
                ("entry", "tpct", "Only for variables missing in at least (%):", "5", 6),
                ("section", "Estimation"), ("check", "list", "Listwise", False), ("check", "pair", "Pairwise", False),
                ("check", "em", "EM (with Little's MCAR test)", True),
                ("entry", "conv", "EM convergence:", "0.0001", 10), ("entry", "iter", "EM maximum iterations:", "25", 6),
                ("check", "save", "Save EM-imputed values as new variables (name_EM)", False),
                ("check", "reg", "Regression", False),
                ("radio", "addtype", "Add to estimates:", [("RESIDUAL", "Random residual of a complete case"),
                                                           ("NORMAL", "Normal variate"), ("T", "Student's t variate"),
                                                           ("NONE", "Nothing")], "RESIDUAL"),
                ("entry", "tdf", "t degrees of freedom:", "5", 4),
                ("entry", "npred", "Maximum number of predictors:", "4", 4),
                ("entry", "flimit", "F to enter:", "4", 6),
                ("check", "savereg", "Save regression-imputed values as new variables (name_REG)", False)], build)


# ------------------------------------------------------------------ Regression: probit, WLS, 2SLS, quantile
def probit(app):
    def build(v):
        r = need(v, "resp", "response frequency variable")[0]
        tot = need(v, "tot", "total observed variable")[0]
        covs = need(v, "covs", "covariate")
        head = f"PROBIT {r} OF {tot}"
        if v["fac"]:
            lo, hi = _num(v, "fmin", "Factor minimum"), _num(v, "fmax", "Factor maximum")
            head += f" BY {v['fac'][0]}({lo:g} {hi:g})"
        head += f" WITH {J(covs)}"
        subs = [f"MODEL={v['model']}"]
        if v["log"] != "NONE":
            subs.append(f"LOG={v['log']}")
        if v["natres"] == "EST":
            subs.append("NATRES")
        elif v["natres"] == "FIX":
            subs.append(f"NATRES={_num(v, 'natval', 'Natural response rate'):g}")
        pr = [kw for key, kw in (("freq", "FREQ"), ("ci", "CI"), ("rmp", "RMP"), ("par", "PARALL")) if v[key]]
        subs.append("PRINT=" + (" ".join(pr) if pr else "NONE"))
        return assemble(head, subs)

    ProcDialog(app, "Probit Analysis", [dict(key="resp", label="Response Frequency:", multi=False, numeric=True),
                                        dict(key="tot", label="Total Observed:", multi=False, numeric=True),
                                        dict(key="fac", label="Factor (optional):", multi=False, numeric=True),
                                        dict(key="covs", label="Covariate(s):", numeric=True, height=3)],
               [("entry", "fmin", "Factor range minimum:", "1", 6), ("entry", "fmax", "Factor range maximum:", "2", 6),
                ("radio", "model", "Model:", [("PROBIT", "Probit"), ("LOGIT", "Logit"), ("BOTH", "Both")], "PROBIT"),
                ("radio", "log", "Transform covariate:", [("NONE", "None"), ("10", "Log base 10"), ("E", "Natural log")], "NONE"),
                ("radio", "natres", "Natural response rate:", [("NONE", "None"), ("EST", "Calculate from data"), ("FIX", "Value")], "NONE"),
                ("entry", "natval", "Natural response value:", "0", 6),
                ("section", "Statistics"), ("check", "freq", "Frequencies (cell counts and residuals)", True),
                ("check", "ci", "Fiducial confidence intervals", True), ("check", "rmp", "Relative median potency", True),
                ("check", "par", "Parallelism test", True)], build)


def wls(app):
    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        ind = need(v, "ind", "independent variable")
        subs = []
        if v["mode"] == "SOURCE":
            src = need(v, "w", "weight / source variable")[0]
            lo, hi, by = (_num(v, k, w) for k, w in (("lo", "Power from"), ("hi", "Power to"), ("by", "Power step")))
            if by <= 0 or hi < lo:
                raise ValueError("The power range must run upward with a positive step.")
            subs += [f"SOURCE={src}", f"POWER={lo:g} TO {hi:g} BY {by:g}"]
        else:
            subs.append(f"WEIGHT={need(v, 'w', 'weight variable')[0]}")
        if not v["const"]:
            subs.append("NOCONSTANT")
        if v["save"]:
            subs.append("SAVE=WEIGHT")
        return assemble(f"WLS {dep} WITH {J(ind)}", subs)

    ProcDialog(app, "Weight Estimation (WLS)", [dict(key="dep", label="Dependent:", multi=False, numeric=True),
                                                dict(key="ind", label="Independent(s):", numeric=True, height=5),
                                                dict(key="w", label="Weight / source variable:", multi=False, numeric=True)],
               [("radio", "mode", "Weights:", [("SOURCE", "Estimate power: weight = 1 / source^power"),
                                               ("WEIGHT", "Use the variable as the weight")], "SOURCE"),
                ("entry", "lo", "Power from:", "-2", 6), ("entry", "hi", "Power to:", "2", 6), ("entry", "by", "by:", "0.5", 6),
                ("check", "const", "Include constant in equation", True),
                ("check", "save", "Save best weight as new variable", False)], build)


def tsls(app):
    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        ex = need(v, "ex", "explanatory variable")
        ins = need(v, "ins", "instrumental variable")
        if len(ins) < len(ex):
            raise ValueError("There must be at least as many instruments as explanatory variables.")
        subs = [f"INSTRUMENTS={J(ins)}"]
        if not v["const"]:
            subs.append("NOCONSTANT")
        save = [kw for k, kw in (("spred", "PRED"), ("sres", "RESID")) if v[k]]
        if save:
            subs.append("SAVE=" + " ".join(save))
        return assemble(f"2SLS {dep} WITH {J(ex)}", subs)

    ProcDialog(app, "Two-Stage Least Squares", [dict(key="dep", label="Dependent:", multi=False, numeric=True),
                                                dict(key="ex", label="Explanatory:", numeric=True, height=4),
                                                dict(key="ins", label="Instrumental:", numeric=True, height=4)],
               [("note", "Exogenous explanatory variables must also be listed as instruments."),
                ("check", "const", "Include constant in equation", True),
                ("check", "spred", "Save predicted values", False), ("check", "sres", "Save residuals", False)], build)


def quantile(app):
    def build(v):
        dep = need(v, "dep", "target variable")[0]
        if not v["facs"] and not v["covs"]:
            raise ValueError("Select at least one factor or covariate.")
        try:
            qs = [float(x) for x in str(v["q"]).replace(",", " ").split()]
        except ValueError:
            raise ValueError("Quantiles must be numbers between 0 and 1.")
        if not qs or any(not 0 < q < 1 for q in qs):
            raise ValueError("Quantiles must be numbers strictly between 0 and 1.")
        head = f"QUANTILE REGRESSION {dep}" + (f" BY {J(v['facs'])}" if v["facs"] else "") + \
               (f" WITH {J(v['covs'])}" if v["covs"] else "")
        crit = f"CRITERIA=QUANTILE({' '.join(f'{q:g}' for q in qs)}) IID({'TRUE' if v['iid'] else 'FALSE'}) " \
               f"BANDWIDTH={v['bw']} CI({_num(v, 'ci', 'Confidence level'):g})"
        save = [kw for k, kw in (("spred", "PRED"), ("sres", "RESID")) if v[k]]
        return assemble(head, [crit, "PRINT=PARAMETER"] + (["SAVE=" + " ".join(save)] if save else []))

    ProcDialog(app, "Quantile Regression", [dict(key="dep", label="Target Variable:", multi=False, numeric=True),
                                            dict(key="facs", label="Factor(s):", height=3),
                                            dict(key="covs", label="Covariate(s):", numeric=True, height=4)],
               [("entry", "q", "Quantile(s), e.g. 0.25 0.5 0.75:", "0.5", 20),
                ("check", "iid", "Assume independent and identically distributed errors", True),
                ("radio", "bw", "Bandwidth:", [("BOFINGER", "Bofinger"), ("HALL", "Hall-Sheather")], "BOFINGER"),
                ("entry", "ci", "Confidence interval (%):", "95", 5),
                ("check", "spred", "Save predicted values", False), ("check", "sres", "Save residuals", False)], build)


# ------------------------------------------------------------------ Ratio statistics
def ratio(app):
    def build(v):
        num = need(v, "num", "numerator")[0]
        den = need(v, "den", "denominator")[0]
        head = f"RATIO STATISTICS {num} WITH {den}" + (f" BY {v['grp'][0]}" if v["grp"] else "")
        pr = [kw for k, kw in (("median", "MEDIAN"), ("mean", "MEAN"), ("wgt", "WGTMEAN"), ("min", "MIN"), ("max", "MAX"),
                               ("range", "RANGE"), ("sd", "STDDEV"), ("aad", "AAD"), ("cod", "COD"), ("prd", "PRD"),
                               ("prb", "PRB"), ("mncov", "MNCOV"), ("mdcov", "MDCOV")) if v[k]]
        if v["cin"]:
            pr.append(f"CIN({_num(v, 'ci', 'Confidence level'):g})")
        lo, hi = _opt_float(v, "blo", "Concentration low"), _opt_float(v, "bhi", "Concentration high")
        if lo is not None and hi is not None:
            pr.append(f"BCOC(({lo:g},{hi:g}))")
        w = _opt_float(v, "wcoc", "Concentration percent of median")
        if w is not None:
            pr.append(f"WCOC({w:g})")
        if not pr:
            raise ValueError("Select at least one statistic.")
        return assemble(head, ["PRINT=" + " ".join(pr)])

    ProcDialog(app, "Ratio Statistics", [dict(key="num", label="Numerator:", multi=False, numeric=True),
                                         dict(key="den", label="Denominator:", multi=False, numeric=True),
                                         dict(key="grp", label="Group Variable (optional):", multi=False)],
               [("section", "Central tendency"), ("check", "median", "Median", True), ("check", "mean", "Mean", True),
                ("check", "wgt", "Weighted mean", True), ("check", "cin", "Confidence intervals", True),
                ("entry", "ci", "Confidence level (%):", "95", 5),
                ("section", "Dispersion"), ("check", "aad", "AAD", True), ("check", "cod", "COD", True),
                ("check", "prd", "PRD", True), ("check", "prb", "PRB", False), ("check", "mncov", "Mean centered COV", False),
                ("check", "mdcov", "Median centered COV", False), ("check", "sd", "Standard deviation", True),
                ("check", "range", "Range", False), ("check", "min", "Minimum", True), ("check", "max", "Maximum", True),
                ("section", "Concentration index"), ("entry", "blo", "Ratios between, low:", "", 6),
                ("entry", "bhi", "and high:", "", 6), ("entry", "wcoc", "Within percentage of median (%):", "", 6)], build)


# ------------------------------------------------------------------ Quality control
def control_charts(app):
    kinds = {"X-bar and R": "XR", "X-bar and s": "XS", "Individuals and moving range": "IR", "Individuals": "I",
             "p (proportion nonconforming)": "P", "np (number nonconforming)": "NP",
             "c (number of defects)": "C", "u (defects per unit)": "U"}

    def build(v):
        k = kinds[v["kind"]]
        pv = need(v, "proc", "process measurement variable")
        if k in ("XR", "XS"):
            if v["sub"]:
                spec = f"{pv[0]} BY {v['sub'][0]}"
            elif len(pv) >= 2:
                spec = J(pv)
            else:
                raise ValueError("Select a subgroup variable, or two or more variables holding the samples of each subgroup.")
        elif k in ("IR", "I"):
            spec = pv[0] + (f" BY {v['sub'][0]}" if v["sub"] else "")
        else:
            if not v["sub"]:
                raise ValueError("Select the subgroup variable.")
            spec = f"{pv[0]} BY {v['sub'][0]}"
        subs = [f"{k}={spec}", f"SIGMAS={_num(v, 'sig', 'Number of sigmas'):g}"]
        if k in ("IR", "I"):
            subs.append(f"SPAN={_int(v, 'span', 'Span', 2)}")
        if k in ("XR", "XS"):
            subs.append(f"MINSAMPLE={_int(v, 'mins', 'Minimum subgroup size', 2)}")
        if k in ("P", "NP", "C", "U") and v["n"]:
            subs.append(f"N={v['n'][0]}")
        if k in ("P", "NP") and not v["n"]:
            subs.append(f"NONCONFORM={_num(v, 'nonc', 'Nonconforming value'):g}")
        if v["rules"]:
            subs.append("RULES=ALL")
        if k in ("XR", "XS", "IR", "I"):
            for key, kw, what in (("lsl", "LSL", "Lower specification limit"), ("usl", "USL", "Upper specification limit"),
                                  ("tgt", "TARGET", "Target")):
                x = _opt_float(v, key, what)
                if x is not None:
                    subs.append(f"{kw}={x:g}")
            if v["cap"] != "DEFAULT":
                subs.append(f"CAPSIGMA={v['cap']}")
        return assemble("SPCHART", subs)

    ProcDialog(app, "Control Charts", [dict(key="proc", label="Process measurement / count variable(s):", numeric=True, height=4),
                                       dict(key="sub", label="Subgroups defined by:", multi=False),
                                       dict(key="n", label="Sample size variable (aggregated p, np, c, u):", multi=False, numeric=True)],
               [("combo", "kind", "Chart:", list(kinds), "X-bar and R"),
                ("entry", "sig", "Number of sigmas:", "3", 5), ("entry", "mins", "Minimum subgroup size:", "2", 5),
                ("entry", "span", "Moving range span:", "2", 5),
                ("entry", "nonc", "Value counted as nonconforming (p, np):", "1", 5),
                ("check", "rules", "Check all control rules (runs, trends, zones)", False),
                ("section", "Process capability (X-bar, individuals)"),
                ("entry", "lsl", "Lower specification limit:", "", 8), ("entry", "usl", "Upper specification limit:", "", 8),
                ("entry", "tgt", "Target:", "", 8),
                ("radio", "cap", "Capability sigma:", [("DEFAULT", "Chart default"), ("RBAR", "Mean range"),
                                                       ("SBAR", "Mean standard deviation"), ("MRBAR", "Mean moving range"),
                                                       ("WITHIN", "Within-subgroup variance")], "DEFAULT")], build)
