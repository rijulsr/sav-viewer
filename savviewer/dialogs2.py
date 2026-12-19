"""Dialogs for the procedures added from the SPSS Algorithms guide (stats2.py).
Each builds SPSS syntax with ProcDialog, so OK runs it and Paste sends it to the Syntax Editor."""

from .dialogs import J, ProcDialog, assemble, fmt_input, need


def _status(app, v):
    s = need(v, "status", "status variable")[0]
    return f"STATUS={s}({fmt_input(v['event'], app.ds.vars[s].type == 'string')})"


# ------------------------------------------------------------------ Classify / Dimension
def roc(app):
    def build(v):
        tests = need(v, "tests", "test variable")
        s = need(v, "state", "state variable")[0]
        pv = fmt_input(v["pos"], app.ds.vars[s].type == "string")
        plot = "CURVE(REFERENCE)" if v["ref"] else "CURVE"
        pr = ["SE"] + (["COORDINATES"] if v["coords"] else [])
        return assemble(f"ROC {J(tests)} BY {s} ({pv})",
                        [f"PLOT={plot}", "PRINT=" + " ".join(pr),
                         f"CRITERIA=CUTOFF(INCLUDE) TESTPOS({v['dir']}) DISTRIBUTION(FREE) CI({v['ci']})"])

    ProcDialog(app, "ROC Curve", [dict(key="tests", label="Test Variable:", numeric=True),
                                  dict(key="state", label="State Variable:", multi=False)],
               [("entry", "pos", "Value of State Variable (positive):", "1", 8),
                ("radio", "dir", "Test direction:", [("LARGE", "Larger test result indicates more positive"),
                                                     ("SMALL", "Smaller test result indicates more positive")], "LARGE"),
                ("check", "ref", "With diagonal reference line", True),
                ("check", "coords", "Coordinate points of the ROC curve", False),
                ("entry", "ci", "Confidence level (%):", "95", 5),
                ("note", "Also shows the area under the curve with its standard error and the "
                         "optimal cut-off by Youden's index.")], build)


def kmeans(app):
    def build(v):
        vs = need(v, "vars", "variable")
        save = [k for k in ("scl", "sdist") if v[k]]
        subs = [f"CRITERIA=CLUSTER({v['k']}) MXITER({v['iter']}) CONVERGE(0)",
                "METHOD=KMEANS(" + ("UPDATE" if v["update"] else "NOUPDATE") + ")",
                "PRINT=INITIAL" + (" ANOVA" if v["anova"] else "")]
        if save:
            subs.append("SAVE=" + " ".join({"scl": "CLUSTER", "sdist": "DISTANCE"}[k] for k in save))
        return assemble(f"QUICK CLUSTER {J(vs)}", subs)

    ProcDialog(app, "K-Means Cluster Analysis", [dict(key="vars", label="Variables:", numeric=True, height=8)],
               [("entry", "k", "Number of clusters:", "2", 5), ("entry", "iter", "Maximum iterations:", "10", 5),
                ("check", "update", "Use running means", False), ("check", "anova", "ANOVA table", True),
                ("section", "Save"), ("check", "scl", "Cluster membership", False),
                ("check", "sdist", "Distance from cluster center", False)], build)


def hcluster(app):
    def build(v):
        vs = need(v, "vars", "variable")
        meth = {"Between-groups linkage": "BAVERAGE", "Nearest neighbor": "SINGLE",
                "Furthest neighbor": "COMPLETE", "Ward's method": "WARD"}[v["method"]]
        meas = {"Squared Euclidean distance": "SEUCLID", "Euclidean distance": "EUCLID",
                "Block (city-block)": "BLOCK", "Chebychev": "CHEBYCHEV", "Cosine": "COSINE",
                "Pearson correlation": "CORRELATION"}[v["measure"]]
        subs = [f"METHOD={meth}", f"MEASURE={meas}" + (" STANDARDIZE=Z" if v["std"] else "")]
        pr = ["SCHEDULE"]
        if v["k"].strip():
            pr.append(f"CLUSTER({v['k'].strip()})")
        subs.append("PRINT=" + " ".join(pr))
        if v["dendro"]:
            subs.append("PLOT=DENDROGRAM")
        if v["save"] and v["k"].strip():
            subs.append(f"SAVE=CLUSTER({v['k'].strip()})")
        if v["id"]:
            subs.append(f"ID={v['id'][0]}")
        return assemble(f"CLUSTER {J(vs)}", subs)

    ProcDialog(app, "Hierarchical Cluster Analysis",
               [dict(key="vars", label="Variables:", numeric=True, height=8),
                dict(key="id", label="Label Cases by:", multi=False)],
               [("combo", "method", "Cluster method:", ["Between-groups linkage", "Nearest neighbor",
                                                        "Furthest neighbor", "Ward's method"], "Between-groups linkage"),
                ("combo", "measure", "Measure:", ["Squared Euclidean distance", "Euclidean distance", "Block (city-block)",
                                                  "Chebychev", "Cosine", "Pearson correlation"], "Squared Euclidean distance"),
                ("check", "std", "Standardize variables (Z scores)", False),
                ("entry", "k", "Cluster membership — number of clusters (e.g. 3 or 2 4):", "", 8),
                ("check", "dendro", "Dendrogram", True), ("check", "save", "Save cluster membership", False),
                ("note", "Ward's method always uses squared Euclidean distance.")], build)


def discriminant(app):
    def build(v):
        g = need(v, "group", "grouping variable")[0]
        vs = need(v, "vars", "independent variable")
        sts = ["MEAN", "STDDEV", "UNIVF"] + (["BOXM"] if v["boxm"] else []) + (["COEFF"] if v["fisher"] else []) + \
              (["RAW"] if v["raw"] else []) + ["TABLE"]
        subs = [f"GROUPS={g}({v['lo']} {v['hi']})", f"VARIABLES={J(vs)}", "ANALYSIS ALL",
                "PRIORS " + ("SIZE" if v["prior"] == "size" else "EQUAL"), "STATISTICS=" + " ".join(sts)]
        save = [kw for k, kw in (("sclass", "CLASS"), ("sscores", "SCORES"), ("sprobs", "PROBS")) if v[k]]
        if save:
            subs.append("SAVE=" + " ".join(save))
        return assemble("DISCRIMINANT", subs)

    ProcDialog(app, "Discriminant Analysis", [dict(key="group", label="Grouping Variable:", multi=False, numeric=True),
                                              dict(key="vars", label="Independents:", numeric=True)],
               [("entry", "lo", "Range minimum:", "1", 6), ("entry", "hi", "Range maximum:", "2", 6),
                ("section", "Statistics"), ("check", "boxm", "Box's M", False),
                ("check", "fisher", "Fisher's classification coefficients", True),
                ("check", "raw", "Unstandardized coefficients", True),
                ("radio", "prior", "Prior probabilities:", [("equal", "All groups equal"), ("size", "Compute from group sizes")], "equal"),
                ("section", "Save"), ("check", "sclass", "Predicted group membership", False),
                ("check", "sscores", "Discriminant scores", False), ("check", "sprobs", "Probabilities of group membership", False)],
               build)


def factor(app):
    def build(v):
        vs = need(v, "vars", "variable")
        pr = ["INITIAL", "EXTRACTION", "ROTATION"] + (["UNIVARIATE"] if v["desc"] else []) + \
             (["CORRELATION"] if v["corr"] else []) + (["KMO"] if v["kmo"] else [])
        crit = f"FACTORS({v['n'].strip()})" if v["extract"] == "fixed" and v["n"].strip() else f"MINEIGEN({v['mineig']})"
        subs = [f"VARIABLES={J(vs)}", "MISSING=LISTWISE", "PRINT=" + " ".join(pr), f"CRITERIA={crit} ITERATE(25)",
                "EXTRACTION=" + ("PC" if v["method"] == "Principal components" else "PAF"),
                "ROTATION=" + ("VARIMAX" if v["rot"] else "NOROTATE")]
        if v["scree"]:
            subs.append("PLOT=EIGEN")
        if v["save"]:
            subs.append("SAVE=REG(ALL)")
        return assemble("FACTOR", subs)

    ProcDialog(app, "Factor Analysis", [dict(key="vars", label="Variables:", numeric=True, height=10)],
               [("combo", "method", "Extraction method:", ["Principal components", "Principal axis factoring"],
                 "Principal components"),
                ("radio", "extract", "Extract:", [("eigen", "Based on eigenvalue"), ("fixed", "Fixed number of factors")], "eigen"),
                ("entry", "mineig", "Eigenvalues greater than:", "1", 5), ("entry", "n", "Factors to extract:", "", 5),
                ("check", "rot", "Varimax rotation", True), ("check", "scree", "Scree plot", True),
                ("section", "Statistics"), ("check", "desc", "Univariate descriptives", False),
                ("check", "corr", "Correlation matrix", False), ("check", "kmo", "KMO and Bartlett's test of sphericity", True),
                ("check", "save", "Save factor scores (regression method)", False)], build)


# ------------------------------------------------------------------ General Linear Model
def univariate(app):
    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        facs, covs = v["facs"], v["covs"]
        if not facs and not covs:
            raise ValueError("Select at least one fixed factor or covariate.")
        head = f"UNIANOVA {dep}" + (f" BY {J(facs)}" if facs else "") + (f" WITH {J(covs)}" if covs else "")
        pr = [kw for k, kw in (("desc", "DESCRIPTIVE"), ("eta", "ETASQ"), ("homo", "HOMOGENEITY"), ("param", "PARAMETER")) if v[k]]
        subs = ["METHOD=SSTYPE(3)", "INTERCEPT=INCLUDE"]
        if v["emm"]:
            subs += [f"EMMEANS=TABLES({f})" for f in facs]
        if pr:
            subs.append("PRINT=" + " ".join(pr))
        subs.append("CRITERIA=ALPHA(.05)")
        if v["model"] == "main" and facs:
            subs.append("DESIGN=" + " ".join(facs + covs))
        return assemble(head, subs)

    ProcDialog(app, "Univariate (GLM)", [dict(key="dep", label="Dependent Variable:", multi=False, numeric=True),
                                         dict(key="facs", label="Fixed Factor(s):", height=4),
                                         dict(key="covs", label="Covariate(s):", numeric=True, height=3)],
               [("radio", "model", "Model:", [("full", "Full factorial"), ("main", "Main effects only")], "full"),
                ("section", "Options"), ("check", "desc", "Descriptive statistics", True),
                ("check", "eta", "Estimates of effect size (partial eta squared)", True),
                ("check", "homo", "Homogeneity tests (Levene)", True), ("check", "param", "Parameter estimates", False),
                ("check", "emm", "Estimated marginal means for each factor", True),
                ("note", "Type III sums of squares. Covariates make this an ANCOVA.")], build)


def curvefit(app):
    models = ["LINEAR", "LOGARITHMIC", "INVERSE", "QUADRATIC", "CUBIC", "COMPOUND", "POWER", "S", "GROWTH", "EXPONENTIAL"]

    def build(v):
        deps = need(v, "deps", "dependent variable")
        x = need(v, "x", "independent variable")[0]
        ms = [m for m in models if v[m.lower()]] or ["LINEAR"]
        return assemble("CURVEFIT", [f"VARIABLES={J(deps)} WITH {x}", "CONSTANT", "MODEL=" + " ".join(ms),
                                     "PLOT FIT" if v["plot"] else "PLOT NONE"])

    ProcDialog(app, "Curve Estimation", [dict(key="deps", label="Dependent(s):", numeric=True),
                                         dict(key="x", label="Independent Variable:", multi=False, numeric=True)],
               [("section", "Models")] + [("check", m.lower(), m.title(), m in ("LINEAR",)) for m in models] +
               [("check", "plot", "Plot models", True)], build)


def partial_corr(app):
    def build(v):
        vs = need(v, "vars", "variable")
        if len(vs) < 2:
            raise ValueError("Select at least two variables.")
        ctl = need(v, "ctl", "control variable")
        st = [k for k, kw in (("desc", 1), ("zero", 1)) if v[k]]
        subs = [f"VARIABLES={J(vs)} BY {J(ctl)}", "SIGNIFICANCE=" + ("ONETAIL" if v["tail"] == "one" else "TWOTAIL"),
                "MISSING=LISTWISE"]
        if st:
            subs.append("STATISTICS=" + " ".join({"desc": "DESCRIPTIVES", "zero": "CORR"}[k] for k in st))
        return assemble("PARTIAL CORR", subs)

    ProcDialog(app, "Partial Correlations", [dict(key="vars", label="Variables:", numeric=True),
                                             dict(key="ctl", label="Controlling for:", numeric=True, height=4)],
               [("radio", "tail", "Test of significance:", [("two", "Two-tailed"), ("one", "One-tailed")], "two"),
                ("check", "desc", "Means and standard deviations", False),
                ("check", "zero", "Zero-order correlations", False)], build)


# ------------------------------------------------------------------ Survival
def km(app):
    def build(v):
        t = need(v, "time", "time variable")[0]
        fac = v["fac"][0] if v["fac"] else None
        subs = [_status(app, v)]
        if v["strata"]:
            subs.append(f"STRATA={v['strata'][0]}")
        subs.append("PRINT=" + " ".join(["TABLE"] * v["table"] + ["MEAN"]))
        pl = [kw for k, kw in (("psurv", "SURVIVAL"), ("poms", "OMS"), ("phaz", "HAZARD"), ("plog", "LOGSURV")) if v[k]]
        if pl:
            subs.append("PLOT=" + " ".join(pl))
        tests = [kw for k, kw in (("lr", "LOGRANK"), ("br", "BRESLOW"), ("tw", "TARONE")) if v[k]]
        if fac and tests:
            subs += ["TEST=" + " ".join(tests), "COMPARE=" + ("OVERALL" if v["cmp"] == "overall" else "PAIRWISE") + " POOLED"]
        return assemble(f"KM {t}" + (f" BY {fac}" if fac else ""), subs)

    ProcDialog(app, "Kaplan-Meier", [dict(key="time", label="Time:", multi=False, numeric=True),
                                     dict(key="status", label="Status:", multi=False),
                                     dict(key="fac", label="Factor:", multi=False),
                                     dict(key="strata", label="Strata:", multi=False)],
               [("entry", "event", "Value indicating the event has occurred:", "1", 8),
                ("check", "table", "Survival table(s)", False),
                ("section", "Compare factor levels"), ("check", "lr", "Log rank", True), ("check", "br", "Breslow", False),
                ("check", "tw", "Tarone-Ware", False),
                ("radio", "cmp", "", [("overall", "Pooled over strata"), ("pair", "Pairwise over strata")], "overall"),
                ("section", "Plots"), ("check", "psurv", "Survival", True), ("check", "poms", "One minus survival", False),
                ("check", "phaz", "Hazard", False), ("check", "plog", "Log survival", False)], build)


def coxreg(app):
    def build(v):
        t = need(v, "time", "time variable")[0]
        cov = need(v, "cov", "covariate")
        subs = [_status(app, v), f"METHOD=ENTER {J(cov)}"]
        cats = [c for c in v["cat"] if c in cov]
        if cats:
            subs.append(f"CATEGORICAL={J(cats)}")
        if v["strata"]:
            subs.append(f"STRATA={v['strata'][0]}")
        pl = [kw for k, kw in (("psurv", "SURVIVAL"), ("phaz", "HAZARD"), ("poms", "OMS")) if v[k]]
        if pl:
            subs.append("PLOT=" + " ".join(pl))
        subs += [f"PRINT=CI({v['ci']})", "CRITERIA=PIN(.05) POUT(.10) ITERATE(20)"]
        return assemble(f"COXREG {t}", subs)

    ProcDialog(app, "Cox Regression", [dict(key="time", label="Time:", multi=False, numeric=True),
                                       dict(key="status", label="Status:", multi=False),
                                       dict(key="cov", label="Covariates:"),
                                       dict(key="cat", label="Categorical covariates (also in Covariates):", height=3),
                                       dict(key="strata", label="Strata:", multi=False)],
               [("entry", "event", "Value indicating the event has occurred:", "1", 8),
                ("entry", "ci", "CI for exp(B) (%):", "95", 5),
                ("section", "Plots (at covariate means)"), ("check", "psurv", "Survival", False),
                ("check", "phaz", "Hazard", False), ("check", "poms", "One minus survival", False),
                ("note", "Ties handled by the Breslow method, as in SPSS. Categorical covariates use indicator "
                         "coding with the last category as reference.")], build)


# ------------------------------------------------------------------ Scale / agreement
def reliability_full(app):
    def build(v):
        items = need(v, "items", "item")
        if len(items) < 2:
            raise ValueError("Select at least two items.")
        stx = ["DESCRIPTIVE"] + (["FLEISS"] if v["fleiss"] else [])
        subs = [f"VARIABLES={J(items)}", "SCALE('ALL VARIABLES') ALL", "MODEL=ALPHA", "STATISTICS=" + " ".join(stx),
                "SUMMARY=TOTAL"]
        if v["icc"]:
            model = {"Two-way mixed": "MIXED", "Two-way random": "RANDOM", "One-way random": "ONEWAY"}[v["model"]]
            typ = "ABSOLUTE" if v["type"] == "Absolute agreement" else "CONSISTENCY"
            subs.append(f"ICC=MODEL({model})" + (f" TYPE({typ})" if model != "ONEWAY" else "") + f" CIN={v['cin']} TESTVAL=0")
        return assemble("RELIABILITY", subs)

    ProcDialog(app, "Reliability Analysis", [dict(key="items", label="Items / raters:", height=10)],
               [("note", "Cronbach's alpha with item statistics and 'alpha if item deleted'."),
                ("section", "Intraclass correlation"), ("check", "icc", "Intraclass correlation coefficient", False),
                ("combo", "model", "Model:", ["Two-way mixed", "Two-way random", "One-way random"], "Two-way mixed"),
                ("combo", "type", "Type:", ["Consistency", "Absolute agreement"], "Consistency"),
                ("entry", "cin", "Confidence interval (%):", "95", 5),
                ("section", "Inter-rater agreement"), ("check", "fleiss", "Fleiss' multiple rater kappa", False)], build)


def weighted_kappa(app):
    def build(v):
        vs = need(v, "vars", "rating variable")
        if len(vs) < 2:
            raise ValueError("Select at least two raters.")
        return assemble("WEIGHTED KAPPA", [f"VARIABLES={J(vs)}",
                                           f"CRITERIA=WEIGHTING({v['w'].upper()}) CILEVEL({v['ci']})"])

    ProcDialog(app, "Weighted Kappa", [dict(key="vars", label="Raters (ordinal ratings):", height=8)],
               [("radio", "w", "Weighting:", [("Linear", "Linear"), ("Quadratic", "Quadratic")], "Linear"),
                ("entry", "ci", "Confidence level (%):", "95", 5),
                ("note", "Computes Cohen's weighted kappa for every pair of raters.")], build)


# ------------------------------------------------------------------ Power analysis
def power(app):
    def build(v):
        test = v["test"]
        solve = v["solve"]
        par = [f"TEST={'NONDIRECTIONAL' if v['tails'] == 'two' else 'DIRECTIONAL'}", f"SIGNIFICANCE={v['alpha']}"]
        par.append(f"POWER={v['power']}" if solve == "n" else f"N={v['n']}")
        if test == "Means: one-sample t":
            head, par = "POWER MEANS ONESAMPLE", par + [f"NULL={v['null'] or 0}", f"MEAN={v['m1']}", f"SD={v['sd']}"]
        elif test == "Means: paired t":
            head, par = "POWER MEANS RELATED", par + [f"MEAN={v['m1']} {v['m2']}", f"SD={v['sd']}"]
        elif test == "Means: independent t":
            head, par = "POWER MEANS INDEPENDENT", par + [f"MEAN={v['m1']} {v['m2']}", f"SD={v['sd']}", f"NRATIO={v['ratio']}"]
        elif test == "One-way ANOVA":
            head, par = "POWER ONEWAY ANOVA", par + [f"GROUP_MEANS={v['gm']}", f"SD={v['sd']}"]
        elif test == "Pearson correlation":
            head, par = "POWER PEARSON ONESAMPLE", par + [f"NULL={v['null'] or 0}", f"CORR={v['m1']}"]
        elif test == "Proportion: one-sample":
            head, par = "POWER PROPORTIONS ONESAMPLE", par + [f"NULL={v['null'] or 0.5}", f"PROP={v['m1']}"]
        else:
            head, par = "POWER PROPORTIONS INDEPENDENT", par + [f"PROP={v['m1']} {v['m2']}", f"NRATIO={v['ratio']}"]
        return assemble(head, ["PARAMETERS " + " ".join(par)])

    ProcDialog(app, "Power Analysis", [],
               [("combo", "test", "Test:", ["Means: independent t", "Means: one-sample t", "Means: paired t", "One-way ANOVA",
                                            "Pearson correlation", "Proportion: one-sample", "Proportions: independent"],
                 "Means: independent t"),
                ("radio", "solve", "Estimate:", [("n", "Sample size"), ("power", "Power")], "n"),
                ("entry", "power", "Power:", "0.8", 6), ("entry", "n", "Sample size (per group):", "30", 6),
                ("entry", "alpha", "Significance level:", "0.05", 6),
                ("radio", "tails", "Test direction:", [("two", "Two-sided"), ("one", "One-sided")], "two"),
                ("section", "Parameters"),
                ("entry", "m1", "Mean / proportion / correlation (group 1):", "10", 10),
                ("entry", "m2", "Mean / proportion (group 2):", "12", 10),
                ("entry", "null", "Null value (one-sample tests):", "", 10),
                ("entry", "sd", "Standard deviation (pooled, or of differences):", "4", 10),
                ("entry", "gm", "Group means for ANOVA (space separated):", "10 12 14", 14),
                ("entry", "ratio", "Group size ratio N2/N1:", "1", 6),
                ("note", "Uses no data. Means tests use the exact noncentral t/F distributions.")], build)


# ------------------------------------------------------------------ Nonparametric
def np_binomial(app):
    def build(v):
        return assemble("NPAR TESTS", [f"BINOMIAL({v['p']})={J(need(v, 'vars', 'test variable'))}"])

    ProcDialog(app, "Binomial Test", [dict(key="vars", label="Test Variable List:")],
               [("entry", "p", "Test proportion:", "0.50", 6),
                ("note", "Two-valued variables are tested as they are; others are split at the median.")], build)


def np_runs(app):
    def build(v):
        return assemble("NPAR TESTS", [f"RUNS({v['cut'].upper()})={J(need(v, 'vars', 'test variable'))}"])

    ProcDialog(app, "Runs Test", [dict(key="vars", label="Test Variable List:", numeric=True)],
               [("combo", "cut", "Cut point:", ["Median", "Mean", "Mode"], "Median")], build)


def np_related_more(app):
    def build(v):
        a, b = need(v, "v1", "first variable"), need(v, "v2", "second variable")
        if len(a) != len(b):
            raise ValueError("Variable 1 and Variable 2 lists must have the same length.")
        tests = [kw for k, kw in (("wil", "WILCOXON"), ("sign", "SIGN"), ("mcn", "MCNEMAR")) if v[k]]
        if not tests:
            raise ValueError("Pick at least one test.")
        return assemble("NPAR TESTS", [f"{t}={J(a)} WITH {J(b)} (PAIRED)" for t in tests])

    ProcDialog(app, "Two Related Samples Tests",
               [dict(key="v1", label="Variable 1:"), dict(key="v2", label="Variable 2:")],
               [("check", "wil", "Wilcoxon", True), ("check", "sign", "Sign", False), ("check", "mcn", "McNemar", False)],
               build)


def np_k_related_more(app):
    def build(v):
        names = need(v, "vars", "test variable")
        tests = [kw for k, kw in (("fr", "FRIEDMAN"), ("kw", "KENDALL"), ("cq", "COCHRAN")) if v[k]]
        if not tests:
            raise ValueError("Pick at least one test.")
        return assemble("NPAR TESTS", [f"{t}={J(names)}" for t in tests])

    ProcDialog(app, "Tests for Several Related Samples", [dict(key="vars", label="Test Variables:", numeric=True)],
               [("check", "fr", "Friedman", True), ("check", "kw", "Kendall's W", False),
                ("check", "cq", "Cochran's Q (dichotomous variables)", False)], build)


def np_median(app):
    def build(v):
        names = need(v, "vars", "test variable")
        g = need(v, "group", "grouping variable")[0]
        return assemble("NPAR TESTS", [f"MEDIAN={J(names)} BY {g}({v['lo']} {v['hi']})"])

    ProcDialog(app, "Median Test (K Independent Samples)",
               [dict(key="vars", label="Test Variable List:", numeric=True),
                dict(key="group", label="Grouping Variable:", multi=False, numeric=True)],
               [("entry", "lo", "Range minimum:", "1", 8), ("entry", "hi", "Range maximum:", "2", 8)], build)


# ------------------------------------------------------------------ Transform
def rank_cases(app):
    funcs = [("rank", "Rank", "RANK"), ("ntiles", "Ntiles", "NTILES"), ("pct", "Fractional rank as %", "PERCENT"),
             ("frac", "Fractional rank", "RFRACTION"), ("normal", "Normal scores", "NORMAL"),
             ("prop", "Proportion estimates", "PROPORTION"), ("savage", "Savage score", "SAVAGE"),
             ("n", "Sum of case weights", "N")]

    def build(v):
        vs = need(v, "vars", "variable")
        subs = []
        for k, _, kw in funcs:
            if v[k]:
                subs.append(f"{kw}({v['k']})" if kw == "NTILES" else kw)
        if not subs:
            subs = ["RANK"]
        head = f"RANK VARIABLES={J(vs)} ({'A' if v['order'] == 'A' else 'D'})" + (f" BY {J(v['by'])}" if v["by"] else "")
        subs += ["PRINT=YES", f"TIES={v['ties'].upper()}", f"FRACTION={v['fraction'].upper()}"]
        return assemble(head, subs)

    ProcDialog(app, "Rank Cases", [dict(key="vars", label="Variable(s):", numeric=True),
                                   dict(key="by", label="By:", height=3)],
               [("radio", "order", "Assign rank 1 to:", [("A", "Smallest value"), ("D", "Largest value")], "A"),
                ("section", "Rank types")] + [("check", k, lab, k == "rank") for k, lab, _ in funcs] +
               [("entry", "k", "Number of Ntiles:", "4", 5),
                ("combo", "ties", "Rank assigned to ties:", ["Mean", "Low", "High", "Condense"], "Mean"),
                ("combo", "fraction", "Proportion estimation formula:", ["Blom", "Tukey", "Rankit", "VW"], "Blom")], build)


def replace_missing(app):
    def build(v):
        vs = need(v, "vars", "variable")
        fn = {"Series mean": "SMEAN({})", "Mean of nearby points": "MEAN({},{})", "Median of nearby points": "MEDIAN({},{})",
              "Linear interpolation": "LINT({})", "Linear trend at point": "TREND({})"}[v["method"]]
        specs = [f"{x}_1=" + fn.format(x, v["span"]) for x in vs]
        return "RMV " + "\n  /".join(specs) + "."

    ProcDialog(app, "Replace Missing Values", [dict(key="vars", label="Variables:", numeric=True)],
               [("combo", "method", "Method:", ["Series mean", "Mean of nearby points", "Median of nearby points",
                                                "Linear interpolation", "Linear trend at point"], "Series mean"),
                ("entry", "span", "Span of nearby points:", "2", 5),
                ("note", "Creates new variables named <variable>_1 holding the filled-in series.")], build)


def create_series(app):
    def build(v):
        vs = need(v, "vars", "variable")
        fn = {"Difference": "DIFF({},{})", "Lag": "LAG({},{})", "Lead": "LEAD({},{})", "Cumulative sum": "CSUM({})",
              "Centered moving average": "MA({},{})", "Prior moving average": "PMA({},{})",
              "Running median": "RMED({},{})"}[v["func"]]
        return "CREATE " + "\n  /".join(f"{x}_{v['func'][:3].lower()}=" + fn.format(x, v["order"]) for x in vs) + "."

    ProcDialog(app, "Create Time Series", [dict(key="vars", label="Variables:", numeric=True)],
               [("combo", "func", "Function:", ["Difference", "Lag", "Lead", "Cumulative sum", "Centered moving average",
                                                "Prior moving average", "Running median"], "Difference"),
                ("entry", "order", "Order / span:", "1", 5),
                ("note", "Works in the current case order. New variables are named <variable>_<function>.")], build)
