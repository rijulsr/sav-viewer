"""Dialogs for batch 5 of the SPSS Algorithms guide (stats7 / stats8): NLR / CNLR, SPECTRA,
PROXIMITIES, OPTIMAL BINNING, DCOR, VARCOMP, MULTIPLE IMPUTATION, MIPOOL and extra POWER tests."""

from .dialogs import J, ProcDialog, assemble, need
from .dialogs3 import _int, _num


def _one(v, key, what):
    return need(v, key, what)[0]


# ------------------------------------------------------------------ Nonlinear regression
def nonlinear(app):
    def build(v):
        y = _one(v, "dep", "dependent variable")
        model = str(v["model"]).strip()
        pars = str(v["params"]).strip()
        if not model:
            raise ValueError("Enter the model expression, e.g. a*EXP(b*x).")
        if "=" not in pars:
            raise ValueError("Enter parameters with starting values, e.g. a=1 b=0.5.")
        subs = [f"MODEL='{model}'", f"PARAMETERS {pars}"]
        cons = str(v["cons"]).strip()
        if cons:
            subs.append(f"CONSTRAINTS {cons}")
        if v["boot"]:
            subs.append(f"BOOTSTRAP={_int(v, 'nboot', 'Bootstrap samples', 10)}")
        subs.append(f"CRITERIA ITER={_int(v, 'iter', 'Maximum iterations', 1)}")
        sv = [k for k, key in (("PRED", "spred"), ("RESID", "sres"), ("DERIVATIVES", "sder")) if v[key]]
        if sv:
            subs.append("SAVE " + " ".join(sv))
        cmd = "CNLR" if (cons or v["boot"]) else "NLR"
        return assemble(f"{cmd} {y}", subs)

    ProcDialog(app, "Nonlinear Regression", [dict(key="dep", label="Dependent:", multi=False, numeric=True, height=1)],
               [("note", "Write the model with variable names, parameter names and functions (EXP, LN, SQRT, ABS…)."),
                ("entry", "model", "Model expression:", "", 34),
                ("entry", "params", "Parameters and starting values:", "a=1 b=0.5", 24),
                ("entry", "cons", "Constraints (optional, e.g. a >= 0; b <= 2):", "", 24),
                ("check", "boot", "Bootstrap standard errors", False), ("entry", "nboot", "Bootstrap samples:", "100", 6),
                ("entry", "iter", "Maximum iterations:", "100", 6),
                ("section", "Save"), ("check", "spred", "Predicted values", False), ("check", "sres", "Residuals", False),
                ("check", "sder", "Derivatives", False)], build)


# ------------------------------------------------------------------ Spectral analysis
def spectral(app):
    def build(v):
        vs = need(v, "vars", "series")
        win = v["win"]
        w = win if win == "NONE" else f"{win}({_int(v, 'span', 'Span', 1)})"
        subs = [f"WINDOW={w}"]
        if v["center"]:
            subs.append("CENTER")
        if v["cross"] and len(vs) > 1:
            subs.append("CROSS")
        pl = [k for k, key in (("P", "pp"), ("S", "ps")) if v[key]]
        subs.append("PLOT=" + (" ".join(pl) if pl else "NONE") + (" BY PERIOD" if v["byper"] else ""))
        return assemble(f"SPECTRA VARIABLES={J(vs)}", subs)

    ProcDialog(app, "Spectral Plots", [dict(key="vars", label="Variables (series):", numeric=True, height=6)],
               [("radio", "win", "Spectral window:", [("HAMMING", "Tukey-Hamming"), ("TUKEY", "Tukey"), ("PARZEN", "Parzen"),
                                                       ("BARTLETT", "Bartlett"), ("DANIELL", "Daniell (unit)"), ("NONE", "None")],
                 "HAMMING"),
                ("entry", "span", "Span:", "5", 4), ("check", "center", "Center variables", True),
                ("check", "cross", "Bivariate analysis: first variable with each other variable", False),
                ("section", "Plot"), ("check", "pp", "Periodogram", True), ("check", "ps", "Spectral density", True),
                ("check", "byper", "Plot by period (instead of frequency)", False)], build)


# ------------------------------------------------------------------ Distances
_INT = ["EUCLID", "SEUCLID", "BLOCK", "CHEBYCHEV", "MINKOWSKI", "POWER", "CORRELATION", "COSINE"]
_CNT = ["CHISQ", "PH2"]
_BIN = ["JACCARD", "DICE", "SM", "RR", "RT", "SS1", "SS2", "SS3", "SS4", "SS5", "K1", "K2", "HAMANN", "OCHIAI", "PHI",
        "LAMBDA", "D", "Y", "Q", "BEUCLID", "BSEUCLID", "SIZE", "PATTERN", "BSHAPE", "DISPER", "VARIANCE", "BLWMN"]


def distances(app):
    def build(v):
        vs = need(v, "vars", "variable")
        kind = v["kind"]
        meas = {"INTERVAL": v["mint"], "COUNTS": v["mcnt"], "BINARY": v["mbin"]}[kind]
        if meas in ("MINKOWSKI",):
            meas += f"({_num(v, 'p', 'Power'):g})"
        elif meas == "POWER":
            meas += f"({_num(v, 'p', 'Power'):g},{_num(v, 'r', 'Root'):g})"
        elif kind == "BINARY":
            meas += f"({_num(v, 'pres', 'Present value'):g},{_num(v, 'abs', 'Absent value'):g})"
        tr = [k for k, key in (("ABSOLUTE", "tabs"), ("REVERSE", "trev"), ("RESCALE", "tres")) if v[key]]
        subs = [f"VIEW={v['view']}", "MEASURE=" + meas + (" " + " ".join(tr) if tr else "")]
        if kind == "INTERVAL" and v["std"] != "NONE":
            subs.append(f"STANDARDIZE={v['stdby']} {v['std']}")
        if v["id"]:
            subs.append(f"ID={v['id'][0]}")
        return assemble(f"PROXIMITIES {J(vs)}", subs)

    ProcDialog(app, "Distances", [dict(key="vars", label="Variables:", numeric=True, height=6),
                                  dict(key="id", label="Label cases by (optional):", multi=False, height=1)],
               [("radio", "view", "Compute distances:", [("CASE", "Between cases"), ("VARIABLE", "Between variables")], "CASE"),
                ("radio", "kind", "Data:", [("INTERVAL", "Interval"), ("COUNTS", "Counts"), ("BINARY", "Binary")], "INTERVAL"),
                ("combo", "mint", "Interval measure:", _INT, "EUCLID"),
                ("entry", "p", "Power (Minkowski / Power):", "2", 4), ("entry", "r", "Root (Power):", "2", 4),
                ("combo", "mcnt", "Counts measure:", _CNT, "CHISQ"),
                ("combo", "mbin", "Binary measure:", _BIN, "JACCARD"),
                ("entry", "pres", "Binary present value:", "1", 4), ("entry", "abs", "Binary absent value:", "0", 4),
                ("section", "Transform values (interval)"),
                ("combo", "std", "Standardize:", ["NONE", "Z", "RANGE", "RESCALE", "MAX", "MEAN", "SD"], "NONE"),
                ("radio", "stdby", "Standardize by:", [("VARIABLE", "Variable"), ("CASE", "Case")], "VARIABLE"),
                ("section", "Transform measures"), ("check", "tabs", "Absolute values", False),
                ("check", "trev", "Change sign", False), ("check", "tres", "Rescale to 0–1 range", False)], build)


def distance_correlation(app):
    def build(v):
        vs = need(v, "vars", "variable")
        if len(vs) < 2 and not v["with"]:
            raise ValueError("Select at least two variables.")
        head = f"DCOR VARIABLES={J(vs)}" + (f" WITH {J(v['with'])}" if v["with"] else "")
        subs = [f"TEST=PERMUTATION({_int(v, 'nperm', 'Permutations', 9)})" if v["test"] else "TEST=NONE"]
        if v["bc"]:
            subs.append("BIASCORRECTED")
        return assemble(head, subs)

    ProcDialog(app, "Distance Correlation", [dict(key="vars", label="Variables:", numeric=True, height=6),
                                             dict(key="with", label="With (optional):", numeric=True, height=3)],
               [("check", "test", "Permutation test of independence", True), ("entry", "nperm", "Permutations:", "499", 6),
                ("check", "bc", "Bias-corrected distance correlation", False)], build)


# ------------------------------------------------------------------ Optimal binning
def optimal_binning(app):
    def build(v):
        bins = need(v, "bin", "variable to bin")
        guide = v["guide"][0] if v["guide"] else None
        if v["method"] == "MDLP" and not guide:
            raise ValueError("MDLP needs a guide variable (or choose equal frequency).")
        vv = (f"GUIDE={guide} " if guide else "") + f"BIN={J(bins)}" + (" SAVE=YES" if v["save"] else "")
        meth = "MDLP" if v["method"] == "MDLP" else f"EQUALFREQ(BINS={_int(v, 'nb', 'Number of bins', 2)})"
        crit = f"METHOD={meth} PREPROCESS=EQUALFREQ(BINS={_int(v, 'pre', 'Pre-binning bins', 2)}) " \
               f"FORCEMERGE={_num(v, 'merge', 'Merge threshold'):g} LOWEREND={v['lower']} UPPEREND={v['upper']}"
        return assemble("OPTIMAL BINNING", [f"VARIABLES {vv}", f"CRITERIA {crit}", "PRINT ENDPOINTS DESCRIPTIVES ENTROPY"])

    ProcDialog(app, "Optimal Binning", [dict(key="bin", label="Variables to bin:", numeric=True, height=5),
                                        dict(key="guide", label="Optimize bins with respect to (guide):", multi=False, height=1)],
               [("radio", "method", "Method:", [("MDLP", "MDLP (supervised)"), ("EQF", "Equal frequency")], "MDLP"),
                ("entry", "nb", "Bins (equal frequency):", "10", 4),
                ("entry", "pre", "Pre-bin into (MDLP, many distinct values):", "1000", 6),
                ("entry", "merge", "Merge bins with fewer than (% of cases):", "0", 4),
                ("radio", "lower", "Lowest bin lower end:", [("UNBOUNDED", "Unbounded"), ("OBSERVED", "Observed minimum")], "UNBOUNDED"),
                ("radio", "upper", "Highest bin upper end:", [("UNBOUNDED", "Unbounded"), ("OBSERVED", "Observed maximum")], "UNBOUNDED"),
                ("check", "save", "Create binned variables (name_bin)", True)], build)


# ------------------------------------------------------------------ Variance components
def variance_components(app):
    def build(v):
        y = _one(v, "dep", "dependent variable")
        fixed, rand, covs = v["fixed"], need(v, "rand", "random factor"), v["covs"]
        head = f"VARCOMP {y} BY {J(fixed + rand)}" + (f" WITH {J(covs)}" if covs else "")
        subs = [f"RANDOM={J(rand)}", f"METHOD={v['method']}"]
        if not v["intercept"]:
            subs.append("INTERCEPT=EXCLUDE")
        if str(v["design"]).strip():
            subs.append(f"DESIGN={v['design'].strip()}")
        if v["hist"] and v["method"] in ("ML", "REML"):
            subs.append("PRINT=HISTORY")
        subs.append(f"CRITERIA=ITERATE({_int(v, 'iter', 'Iterations', 1)}) CONVERGE({_num(v, 'conv', 'Convergence'):g})")
        return assemble(head, subs)

    ProcDialog(app, "Variance Components", [dict(key="dep", label="Dependent:", multi=False, numeric=True, height=1),
                                            dict(key="fixed", label="Fixed factor(s):", height=3),
                                            dict(key="rand", label="Random factor(s):", height=3),
                                            dict(key="covs", label="Covariate(s):", numeric=True, height=2)],
               [("radio", "method", "Method:", [("MINQUE(1)", "MINQUE (random-effect prior 1)"), ("MINQUE(0)", "MINQUE (prior 0)"),
                                                ("ANOVA", "ANOVA"), ("ML", "Maximum likelihood"), ("REML", "Restricted ML")], "MINQUE(1)"),
                ("radio", "sstype", "ANOVA sum of squares:", [("SSTYPE(3)", "Type III"), ("SSTYPE(1)", "Type I")], "SSTYPE(3)"),
                ("check", "intercept", "Include intercept", True),
                ("entry", "design", "Custom model terms (blank = full factorial):", "", 24),
                ("check", "hist", "Iteration history (ML / REML)", False),
                ("entry", "iter", "Maximum iterations:", "50", 6), ("entry", "conv", "Convergence:", "1e-8", 8)],
               lambda v: build({**v, "method": v["sstype"] if v["method"] == "ANOVA" else v["method"]}))


# ------------------------------------------------------------------ Multiple imputation
def impute(app):
    def build(v):
        vs = need(v, "vars", "variable")
        if len(vs) < 2:
            raise ValueError("Select at least two variables (the others act as predictors).")
        imp = (f"METHOD={v['method']} NIMPUTATIONS={_int(v, 'm', 'Number of imputations', 1)} "
               f"MAXITER={_int(v, 'iter', 'Maximum iterations', 1)} SCALEMODEL={v['scale']}")
        subs = [f"IMPUTE {imp}"]
        cons = []
        for key, kw in (("cmin", "MIN"), ("cmax", "MAX"), ("crnd", "RND")):
            if str(v[key]).strip():
                cons.append(f"{kw}={_num(v, key, kw.title()):g}")
        if cons and v["cvars"]:
            subs.append("CONSTRAINTS " + " ".join(f"{c}({' '.join(cons)})" for c in v["cvars"]))
        subs.append(f"SEED={_int(v, 'seed', 'Seed', 1)}")
        if str(v["out"]).strip():
            subs.append(f"OUTFILE IMPUTATIONS='{v['out'].strip()}'")
        return assemble(f"MULTIPLE IMPUTATION {J(vs)}", subs)

    ProcDialog(app, "Impute Missing Data Values", [dict(key="vars", label="Variables in model:", height=7),
                                                   dict(key="cvars", label="Apply the range constraint to:", numeric=True, height=3)],
               [("note", "Nominal / ordinal variables use logistic regression; scale variables use linear regression or PMM."),
                ("entry", "m", "Imputations:", "5", 4),
                ("radio", "method", "Method:", [("AUTO", "Automatic"), ("FCS", "Fully conditional specification (MCMC)"),
                                                ("MONOTONE", "Monotone")], "AUTO"),
                ("entry", "iter", "Maximum iterations (FCS):", "10", 4),
                ("radio", "scale", "Model for scale variables:", [("LINEAR", "Linear regression"), ("PMM", "Predictive mean matching")], "LINEAR"),
                ("entry", "cmin", "Constraint minimum:", "", 6), ("entry", "cmax", "Constraint maximum:", "", 6),
                ("entry", "crnd", "Round to multiple of:", "", 6),
                ("entry", "seed", "Random seed:", "2000000", 10),
                ("entry", "out", "Save stacked imputed data to (.sav path, optional):", "", 30)], build)


def pool_on(app):
    app.run_syntax("MIPOOL ON.")


def pool_off(app):
    app.run_syntax("MIPOOL OFF.")


# ------------------------------------------------------------------ Power (extra tests)
def power_more(app):
    def build(v):
        test = v["test"]
        par = [f"TEST={'NONDIRECTIONAL' if v['tails'] == 'two' else 'DIRECTIONAL'}", f"SIGNIFICANCE={_num(v, 'alpha', 'Significance'):g}"]
        par.append(f"POWER={_num(v, 'power', 'Power'):g}" if v["solve"] == "n" else f"N={_int(v, 'n', 'Sample size', 2)}")
        if test == "Linear regression (F test)":
            head = "POWER UNIVARIATE LINEAR"
            par += [f"MULTIPLE_PARTIAL_CORR={_num(v, 'rho', 'Multiple partial correlation'):g}",
                    f"TOTAL_NUM_PREDICTORS={_int(v, 'p', 'Total predictors', 1)}",
                    f"TEST_NUM_PREDICTORS={_int(v, 'p1', 'Tested predictors', 1)}", f"MODEL={v['model']}"]
        elif test == "One-sample binomial":
            head = "POWER PROPORTIONS ONESAMPLE"
            par += [f"NULL={_num(v, 'p0', 'Null proportion'):g}", f"PROP={_num(v, 'p1v', 'Alternative proportion'):g}"]
            if v["exact"]:
                par.append("METHOD=BINOMIAL")
            elif v["cc"]:
                par.append("CORRECTION=YES")
        else:
            head = "POWER PROPORTIONS RELATED"
            par.append(f"DISCORDANT={_num(v, 'd10', 'p10'):g} {_num(v, 'd01', 'p01'):g}")
        return assemble(head, ["PARAMETERS " + " ".join(par)])

    ProcDialog(app, "Power Analysis: Regression and Proportions", [],
               [("combo", "test", "Test:", ["Linear regression (F test)", "One-sample binomial", "Related proportions (McNemar)"],
                 "Linear regression (F test)"),
                ("radio", "solve", "Estimate:", [("n", "Sample size"), ("power", "Power")], "n"),
                ("entry", "power", "Power:", "0.8", 6), ("entry", "n", "Sample size:", "50", 6),
                ("entry", "alpha", "Significance level:", "0.05", 6),
                ("radio", "tails", "Test direction:", [("two", "Two-sided"), ("one", "One-sided")], "two"),
                ("section", "Regression"), ("entry", "rho", "Multiple partial correlation (ρ):", "0.3", 6),
                ("entry", "p", "Total predictors:", "3", 4), ("entry", "p1", "Tested predictors:", "1", 4),
                ("radio", "model", "Predictors:", [("FIXED", "Fixed"), ("RANDOM", "Random (multivariate normal)")], "FIXED"),
                ("section", "Binomial"), ("entry", "p0", "Null proportion:", "0.5", 6), ("entry", "p1v", "Alternative proportion:", "0.7", 6),
                ("check", "exact", "Binomial enumeration (N ≤ 500)", False), ("check", "cc", "Continuity correction", False),
                ("section", "Related proportions"), ("entry", "d10", "Discordant p10 (yes→no):", "0.25", 6),
                ("entry", "d01", "Discordant p01 (no→yes):", "0.10", 6)], build)


# ------------------------------------------------------------------ ROC analysis (compare two curves)
def roc_analysis(app):
    def build(v):
        tests = need(v, "tests", "test variable")
        state = _one(v, "state", "state variable")
        pv = str(v["pos"]).strip()
        if not pv:
            raise ValueError("Enter the value of the state variable that marks a positive case.")
        try:
            float(pv)
        except ValueError:
            pv = f"'{pv}'"
        subs = []
        if v["design"] == "IND":
            gv = _one(v, "grp", "grouping variable")
            gm = v["gmode"]
            if gm == "VALUES":
                g1, g2 = str(v["g1"]).strip(), str(v["g2"]).strip()
                if not g1 or not g2:
                    raise ValueError("Enter the two group values.")
                subs.append(f"GROUP={gv}({g1} {g2})")
            elif gm == "MIDPOINT":
                subs.append(f"GROUP={gv}(MIDPOINT)")
            else:
                subs.append(f"GROUP={gv}(CUTPOINT={_num(v, 'cut', 'Cut point'):g})")
        elif len(tests) < 2:
            raise ValueError("The paired-sample design compares two or more test variables.")
        subs.append("PLOT " + (" ".join(k for k, key in (("CURVE", "pcurve"), ("PRC", "pprc")) if v[key]) or "NONE"))
        subs.append("PRINT AUC COMPAREAUC")
        subs.append(f"CRITERIA CUTOFF({v['cutoff']}) TESTPOS({v['testpos']}) DISTRIBUTION({v['dist']}) "
                    f"CI({_num(v, 'ci', 'Confidence level'):g})")
        return assemble(f"ROC ANALYSIS {J(tests)} BY {state}({pv})", subs)

    ProcDialog(app, "ROC Analysis", [dict(key="tests", label="Test variables:", numeric=True, height=5),
                                     dict(key="state", label="State variable:", multi=False, height=1),
                                     dict(key="grp", label="Grouping variable (independent groups):", multi=False, height=1)],
               [("entry", "pos", "Value of state variable for a positive case:", "1", 8),
                ("radio", "design", "Design:", [("PAIRED", "Paired samples (compare test variables)"),
                                                ("IND", "Independent groups (compare groups)")], "PAIRED"),
                ("radio", "gmode", "Define groups by:", [("VALUES", "Two values"), ("MIDPOINT", "Midpoint"),
                                                        ("CUT", "Cut point")], "VALUES"),
                ("entry", "g1", "Group 1 value:", "1", 6), ("entry", "g2", "Group 2 value:", "2", 6),
                ("entry", "cut", "Cut point:", "", 6),
                ("section", "Options"),
                ("radio", "testpos", "Positive test result when:", [("LARGE", "Larger value"), ("SMALL", "Smaller value")], "LARGE"),
                ("radio", "cutoff", "Cut-off value:", [("INCLUDE", "Include for positive"), ("EXCLUDE", "Exclude")], "INCLUDE"),
                ("radio", "dist", "Standard error assumption (independent groups):",
                 [("FREE", "Nonparametric"), ("NEGEXPO", "Bi-negative exponential")], "FREE"),
                ("entry", "ci", "Confidence level (%):", "95", 4),
                ("section", "Plots"), ("check", "pcurve", "ROC curve", True), ("check", "pprc", "Precision-recall curve", False)],
               build)
