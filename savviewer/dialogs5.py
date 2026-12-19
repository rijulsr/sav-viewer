"""Dialogs for batch 4 of the SPSS Algorithms guide (stats5 / stats6): BOOTSTRAP, META-ANALYSIS
(continuous, binary, regression), MEDIATE, HILOGLINEAR, GENLOG, CORRESPONDENCE and CTABLES."""

from .dialogs import J, ProcDialog, assemble, need
from .dialogs3 import _int, _num


def _one(v, key, what):
    return need(v, key, what)[0]


# ------------------------------------------------------------------ Bootstrap
def bootstrap(app):
    def build(v):
        subs = []
        if v["strata"]:
            subs.append(f"SAMPLING METHOD=STRATIFIED(STRATA={J(v['strata'])})")
        subs.append(f"CRITERIA NSAMPLES={_int(v, 'nsamp', 'Number of samples', 2)} "
                    f"CILEVEL={_num(v, 'cl', 'Confidence level'):g} CITYPE={v['citype']} "
                    f"SEED={_int(v, 'seed', 'Seed', 1)}")
        return assemble("BOOTSTRAP", subs)

    ProcDialog(app, "Bootstrap", [dict(key="strata", label="Strata variables (optional):", height=4)],
               [("note", "Run this, then run the procedure to bootstrap (Descriptives, Explore, Crosstabs, Means, "
                         "T tests, One-way ANOVA, Correlations, Regression, Logistic, GLM, GENLIN, Cox, Mediation…). "
                         "Bootstrap tables are added under that procedure's output."),
                ("entry", "nsamp", "Number of samples:", "1000", 8),
                ("entry", "cl", "Confidence level (%):", "95", 6),
                ("radio", "citype", "Confidence intervals:", [("PERCENTILE", "Percentile"),
                                                             ("BCA", "Bias corrected accelerated (BCa)")], "PERCENTILE"),
                ("entry", "seed", "Random seed:", "2000000", 10)], build)


# ------------------------------------------------------------------ Meta-analysis
_METHODS = [("REML", "REML"), ("ML", "ML"), ("DL", "DerSimonian-Laird"), ("EB", "Empirical Bayes"),
            ("HS", "Hunter-Schmidt"), ("HE", "Hedges"), ("SJ", "Sidik-Jonkman")]


def _meta_tail(v, binary=False):
    subs = []
    if v["model"] == "FIXED":
        m = v.get("fmethod", "IV") if binary else "IV"
        subs.append(f"MODEL=FIXED METHOD={m}")
    else:
        subs.append(f"MODEL=RANDOM METHOD={v['method']}")
    crit = f"CILEVEL={_num(v, 'cl', 'Confidence level'):g}"
    if v["model"] == "RANDOM" and v["kh"] != "NO":
        crit += f" KH={v['kh']}"
    subs.append("CRITERIA " + crit)
    return subs


def _meta_opts(binary=False):
    opts = [("section", "Model"),
            ("radio", "model", "Model:", [("RANDOM", "Random effects"), ("FIXED", "Fixed effect")], "RANDOM"),
            ("combo", "method", "Tau² estimator (random effects):", [m for m, _ in _METHODS], "REML")]
    if binary:
        opts.append(("radio", "fmethod", "Fixed-effect method:", [("IV", "Inverse variance"), ("MH", "Mantel-Haenszel"),
                                                                 ("PETO", "Peto")], "IV"))
    opts += [("radio", "kh", "Knapp-Hartung adjustment:", [("NO", "None"), ("YES", "Yes"), ("TRUNCATED", "Truncated")], "NO"),
             ("entry", "cl", "Confidence level (%):", "95", 6)]
    return opts


def meta_continuous(app):
    def build(v):
        study = f"STUDY={v['study'][0]}" if v["study"] else ""
        if v["input"] == "PRE":
            es, se = _one(v, "es", "effect size variable"), _one(v, "se", "standard error variable")
            data = f"DATA ES={es} SE={se}"
            esub = ""
        else:
            names = [_one(v, k, w) for k, w in (("n1", "treatment N"), ("m1", "treatment mean"), ("s1", "treatment SD"),
                                                 ("n2", "control N"), ("m2", "control mean"), ("s2", "control SD"))]
            data = "DATA N1={} MEAN1={} SD1={} N2={} MEAN2={} SD2={}".format(*names)
            esub = f"ES={v['esz']}"
        return assemble("META CONTINUOUS", [data, study, esub] + _meta_tail(v))

    sl = [dict(key=k, label=lab, multi=False, numeric=True, height=1)
          for k, lab in (("n1", "Treatment N:"), ("m1", "Treatment mean:"), ("s1", "Treatment SD:"),
                         ("n2", "Control N:"), ("m2", "Control mean:"), ("s2", "Control SD:"),
                         ("es", "Effect size (pre-calculated):"), ("se", "Standard error (pre-calculated):"))]
    sl.append(dict(key="study", label="Study ID (optional):", multi=False, height=1))
    ProcDialog(app, "Meta-Analysis: Continuous Outcomes", sl,
               [("radio", "input", "Data:", [("RAW", "Raw data (N, mean, SD per group)"),
                                              ("PRE", "Pre-calculated effect size + SE")], "RAW"),
                ("combo", "esz", "Effect size (raw data):", ["HEDGESG", "COHEND", "GLASS", "MD"], "HEDGESG")]
               + _meta_opts(), build)


def meta_binary(app):
    def build(v):
        study = f"STUDY={v['study'][0]}" if v["study"] else ""
        a, b, c, d = (_one(v, k, w) for k, w in (("a", "treatment events"), ("b", "treatment non-events"),
                                                  ("c", "control events"), ("d", "control non-events")))
        return assemble("META BINARY", [f"DATA A={a} B={b} C={c} D={d}", study, f"ES={v['esz']}"] + _meta_tail(v, True))

    sl = [dict(key=k, label=lab, multi=False, numeric=True, height=1)
          for k, lab in (("a", "Treatment group: events"), ("b", "Treatment group: non-events"),
                         ("c", "Control group: events"), ("d", "Control group: non-events"))]
    sl.append(dict(key="study", label="Study ID (optional):", multi=False, height=1))
    ProcDialog(app, "Meta-Analysis: Binary Outcomes", sl,
               [("combo", "esz", "Effect size:", ["LOGOR", "LOGRR", "RD", "LOGPETOOR"], "LOGOR")] + _meta_opts(True), build)


def meta_regression(app):
    def build(v):
        es, se = _one(v, "es", "effect size variable"), _one(v, "se", "standard error variable")
        if not v["covs"] and not v["facs"]:
            raise ValueError("Select at least one covariate or factor.")
        subs = [f"DATA ES={es} SE={se}"]
        if v["covs"]:
            subs.append(f"COVARIATES={J(v['covs'])}")
        if v["facs"]:
            subs.append(f"FACTORS={J(v['facs'])}")
        return assemble("META REGRESSION", subs + _meta_tail(v))

    ProcDialog(app, "Meta-Regression", [dict(key="es", label="Effect size:", multi=False, numeric=True, height=1),
                                        dict(key="se", label="Standard error:", multi=False, numeric=True, height=1),
                                        dict(key="covs", label="Covariates:", numeric=True, height=4),
                                        dict(key="facs", label="Factors:", height=3)],
               [("note", "Effect sizes must already be computed; use Meta-Analysis: Continuous/Binary to see them.")]
               + _meta_opts(), build)


# ------------------------------------------------------------------ Mediation
def mediation(app):
    def build(v):
        y, a, m = _one(v, "y", "outcome"), _one(v, "a", "exposure"), _one(v, "m", "mediator")
        subs = []
        if v["covs"]:
            subs.append(f"COVARIATES={J(v['covs'])}")
        subs += [f"OUTCOME={v['ytype']}", f"MEDIATOR={v['mtype']}", f"INTERACTION={'YES' if v['inter'] else 'NO'}",
                 f"EXPOSURE={_num(v, 'a0', 'Reference exposure'):g} {_num(v, 'a1', 'Comparison exposure'):g}"]
        if str(v.get("mstar", "")).strip():
            subs.append(f"MSTAR={_num(v, 'mstar', 'Mediator value for CDE'):g}")
        if v["boot"]:
            subs.append(f"BOOTSTRAP={_int(v, 'nboot', 'Bootstrap samples', 20)}")
        subs.append(f"CRITERIA CILEVEL={_num(v, 'cl', 'Confidence level'):g}")
        return assemble(f"MEDIATE {y} WITH {a} {m}", subs)

    ProcDialog(app, "Mediation Analysis", [dict(key="y", label="Outcome:", multi=False, numeric=True, height=1),
                                           dict(key="a", label="Exposure (treatment):", multi=False, numeric=True, height=1),
                                           dict(key="m", label="Mediator:", multi=False, numeric=True, height=1),
                                           dict(key="covs", label="Covariates:", numeric=True, height=4)],
               [("radio", "ytype", "Outcome type:", [("CONTINUOUS", "Continuous"), ("BINARY", "Binary (0/1)")], "CONTINUOUS"),
                ("radio", "mtype", "Mediator type:", [("CONTINUOUS", "Continuous"), ("BINARY", "Binary (0/1)")], "CONTINUOUS"),
                ("check", "inter", "Include exposure × mediator interaction", True),
                ("entry", "a0", "Reference exposure value (a*):", "0", 6),
                ("entry", "a1", "Comparison exposure value (a):", "1", 6),
                ("entry", "mstar", "Mediator value for CDE (blank = mean, or 0 if binary):", "", 8),
                ("check", "boot", "Bootstrap confidence intervals", False),
                ("entry", "nboot", "Bootstrap samples:", "1000", 8),
                ("entry", "cl", "Confidence level (%):", "95", 6)], build)


# ------------------------------------------------------------------ Loglinear
def _rng_vars(v, key):
    lo, hi = str(v.get("lo", "")).strip(), str(v.get("hi", "")).strip()
    vs = v[key]
    if lo and hi:
        return " ".join(f"{x}({_num(v, 'lo', 'Minimum'):g} {_num(v, 'hi', 'Maximum'):g})" for x in vs)
    return J(vs)


def hiloglinear(app):
    def build(v):
        f = need(v, "facs", "factor")
        if len(f) < 2:
            raise ValueError("Select at least two factors.")
        subs = []
        if v["cw"]:
            subs.append(f"CWEIGHT={v['cw'][0]}")
        if v["backward"]:
            subs.append("METHOD=BACKWARD")
        subs.append(f"CRITERIA DELTA({_num(v, 'delta', 'Delta'):g}) P({_num(v, 'p', 'Removal probability'):g}) "
                    f"MAXSTEPS({_int(v, 'steps', 'Maximum steps', 1)})")
        if str(v["design"]).strip():
            subs.append(f"DESIGN={v['design'].strip()}")
        pr = [k for k, key in (("FREQ", "freq"), ("RESID", "resid"), ("ESTIM", "estim"), ("ASSOCIATION", "assoc")) if v[key]]
        subs.append("PRINT=" + (" ".join(pr) if pr else "NONE"))
        return assemble(f"HILOGLINEAR {_rng_vars(v, 'facs')}", subs)

    ProcDialog(app, "Model Selection Loglinear Analysis", [dict(key="facs", label="Factors:", height=6),
                                                            dict(key="cw", label="Cell weights (optional):", multi=False, numeric=True, height=1)],
               [("entry", "lo", "Range minimum (optional, applies to all):", "", 6),
                ("entry", "hi", "Range maximum:", "", 6),
                ("check", "backward", "Backward elimination", True),
                ("entry", "p", "Probability for removal:", "0.05", 6), ("entry", "steps", "Maximum steps:", "10", 6),
                ("entry", "design", "Custom generating class (e.g. a*b c; blank = saturated):", "", 24),
                ("entry", "delta", "Delta (added to cells, saturated model):", "0.5", 6),
                ("section", "Display"), ("check", "freq", "Frequencies", True), ("check", "resid", "Residuals", True),
                ("check", "estim", "Parameter estimates", True), ("check", "assoc", "Association table", True)], build)


def genlog(app):
    def build(v):
        need(v, "facs", "factor")
        logit = bool(v["dep"])
        subs = ["MODEL=" + ("MULTINOMIAL" if logit else v["model"])]
        if v["cs"]:
            subs.append(f"CSTRUCTURE={v['cs'][0]}")
        subs.append(f"CRITERIA DELTA({_num(v, 'delta', 'Delta'):g})")
        if str(v["design"]).strip():
            subs.append(f"DESIGN={v['design'].strip()}")
        pr = [k for k, key in (("FREQ", "freq"), ("RESID", "resid"), ("ESTIM", "estim")) if v[key]]
        subs.append("PRINT=" + (" ".join(pr) if pr else "NONE"))
        if logit:
            return assemble(f"GENLOG {J(v['dep'])} BY {_rng_vars(v, 'facs')}", subs)
        return assemble(f"GENLOG {_rng_vars(v, 'facs')}", subs)

    ProcDialog(app, "General Loglinear Analysis", [dict(key="dep", label="Dependent (logit model, optional):", height=2),
                                                   dict(key="facs", label="Factors (explanatory for logit):", height=6),
                                                   dict(key="cs", label="Cell structure (optional):", multi=False, numeric=True, height=1)],
               [("radio", "model", "Distribution of cell counts:", [("POISSON", "Poisson"), ("MULTINOMIAL", "Multinomial")],
                 "POISSON"),
                ("note", "With a dependent variable the model is a multinomial logit model."),
                ("entry", "lo", "Range minimum (optional, applies to factors):", "", 6), ("entry", "hi", "Range maximum:", "", 6),
                ("entry", "design", "Model terms (e.g. a b c a*b; logit: y y*a; blank = saturated):", "", 24),
                ("entry", "delta", "Delta (saturated model):", "0.5", 6),
                ("section", "Display"), ("check", "freq", "Frequencies", True), ("check", "resid", "Residuals", True),
                ("check", "estim", "Parameter estimates", True)], build)


# ------------------------------------------------------------------ Correspondence
def correspondence(app):
    def build(v):
        r, c = _one(v, "row", "row variable"), _one(v, "col", "column variable")
        norm = v["norm"]
        if norm == "CUSTOM":
            norm = f"{_num(v, 'q', 'Custom normalization value'):g}"
        return assemble("CORRESPONDENCE", [f"TABLE={r} BY {c}", f"DIMENSION={_int(v, 'dim', 'Dimensions', 1)}",
                                           f"NORMALIZATION={norm}"])

    ProcDialog(app, "Correspondence Analysis", [dict(key="row", label="Row:", multi=False, height=1),
                                                dict(key="col", label="Column:", multi=False, height=1)],
               [("entry", "dim", "Dimensions in solution:", "2", 4),
                ("radio", "norm", "Normalization:", [("SYMMETRICAL", "Symmetrical"), ("PRINCIPAL", "Principal"),
                                                     ("RPRINCIPAL", "Row principal"), ("CPRINCIPAL", "Column principal"),
                                                     ("CUSTOM", "Custom")], "SYMMETRICAL"),
                ("entry", "q", "Custom value (-1 to 1):", "0", 6)], build)


# ------------------------------------------------------------------ Custom tables
_STATS = [("count", "Count", "COUNT"), ("rowpct", "Row N %", "ROWPCT.COUNT"), ("colpct", "Column N %", "COLPCT.COUNT"),
          ("tabpct", "Table N %", "TABLEPCT.COUNT"), ("mean", "Mean", "MEAN"), ("median", "Median", "MEDIAN"),
          ("sd", "Std. deviation", "STDDEV"), ("sum", "Sum", "SUM"), ("min", "Minimum", "MIN"), ("max", "Maximum", "MAX"),
          ("validn", "Valid N", "VALIDN")]


def custom_tables(app):
    def build(v):
        rows, cols, scale = v["rows"], v["cols"], v["scale"]
        if not rows and not scale:
            raise ValueError("Select at least one row variable or scale variable.")
        sts = [kw for key, _, kw in _STATS if v[key]]
        cat_st = [s for s in sts if s in ("COUNT", "ROWPCT.COUNT", "COLPCT.COUNT", "TABLEPCT.COUNT")] or ["COUNT"]
        sc_st = [s for s in sts if s not in cat_st] or ["MEAN"]
        cs = f"[{' '.join(cat_st)}]"
        ss = f"[{' '.join(sc_st)}]"
        if v["nest"]:
            rexpr = " > ".join(f"{r} [C]" for r in rows)
            if scale:
                sexpr = " + ".join(f"{s} [S]{ss}" for s in scale)
                rexpr = f"{rexpr} > {sexpr}" if rexpr else sexpr
            elif rexpr:
                rexpr += cs
        else:
            rexpr = " + ".join([f"{r} [C]{cs}" for r in rows] + [f"{s} [S]{ss}" for s in scale])
        tab = rexpr + (" BY " + " + ".join(f"{c} [C]" for c in cols) if cols else "")
        subs = [f"TABLE {tab}"]
        if v["total"]:
            subs.append("CATEGORIES VARIABLES=ALL TOTAL=YES")
        if v["chisq"]:
            subs.append("SIGTEST TYPE=CHISQUARE")
        if v["cmp"] != "NONE":
            subs.append(f"COMPARETEST TYPE={v['cmp']} ALPHA={_num(v, 'alpha', 'Alpha'):g}"
                        + ("" if v["bonf"] else " ADJUST=NONE"))
        if str(v["title"]).strip():
            subs.append(f"TITLES TITLE='{v['title'].strip()}'")
        return assemble("CTABLES", subs)

    ProcDialog(app, "Custom Tables", [dict(key="rows", label="Rows (categorical):", height=4),
                                      dict(key="cols", label="Columns (categorical):", height=3),
                                      dict(key="scale", label="Scale variables (summarized in rows):", numeric=True, height=3)],
               [("check", "nest", "Nest row variables (otherwise stack)", False),
                ("section", "Summary statistics")] + [("check", k, lab, k in ("count", "mean")) for k, lab, _ in _STATS] +
               [("check", "total", "Show totals", True),
                ("section", "Tests"), ("check", "chisq", "Chi-square test of independence", False),
                ("radio", "cmp", "Compare columns:", [("NONE", "None"), ("PROP", "Proportions"), ("MEAN", "Means")], "NONE"),
                ("entry", "alpha", "Significance level:", "0.05", 6),
                ("check", "bonf", "Bonferroni adjustment", True),
                ("entry", "title", "Title:", "", 24)], build)
