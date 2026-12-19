"""Dialog boxes. Procedure dialogs build SPSS syntax; OK runs it, Paste sends it to the
Syntax Editor - the same workflow as SPSS."""

import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np

from . import charts
from .data import MEASURES, OPTIONS, num_key
from .expr import FUNCTION_NAMES
from .platform_ui import MONO, UI
from .syntax import fmt_val, q

ICON = {"scale": "◆", "ordinal": "▲", "nominal": "●"}


def var_text(ds, name):
    v = ds.vars[name]
    icon = "a" if v.type == "string" else ("📅" if v.type == "date" else ICON.get(v.measure, "◆"))
    if OPTIONS["var_display"] == "names" or not v.label:
        return f"{icon} {name}"
    return f"{icon} {v.label} [{name}]"


def fmt_input(text, string=False):
    """Format a typed value for syntax: numbers stay bare, text is quoted."""
    t = str(text).strip()
    if string:
        return q(t)
    try:
        float(t)
        return t
    except ValueError:
        return q(t)


class Dialog(tk.Toplevel):
    def __init__(self, app, title):
        super().__init__(app)
        self.app = app
        self.ds = app.ds
        self.title(title)
        self.transient(app)
        self.resizable(True, True)
        self.bind("<Escape>", lambda e: self.destroy())

    def buttons(self, parent, ok=True, paste=True, reset=None, extra=()):
        bar = ttk.Frame(parent)
        bar.pack(fill="x", pady=(10, 0))
        if ok:
            ttk.Button(bar, text="OK", command=self.on_ok, width=9).pack(side="left", padx=3)
        if paste:
            ttk.Button(bar, text="Paste", command=self.on_paste, width=9).pack(side="left", padx=3)
        if reset:
            ttk.Button(bar, text="Reset", command=reset, width=9).pack(side="left", padx=3)
        for label, fn in extra:
            ttk.Button(bar, text=label, command=fn).pack(side="left", padx=3)
        ttk.Button(bar, text="Cancel", command=self.destroy, width=9).pack(side="left", padx=3)

    def syntax(self):
        raise NotImplementedError

    def _get(self):
        try:
            return self.syntax()
        except ValueError as e:
            messagebox.showwarning(self.title(), str(e), parent=self)
            return None

    def on_ok(self):
        s = self._get()
        if s:
            self.remember()
            self.destroy()
            self.app.run_syntax(s)

    def on_paste(self):
        s = self._get()
        if s:
            self.remember()
            self.destroy()
            self.app.paste_syntax(s)

    def remember(self):
        pass


class ProcDialog(Dialog):
    """Generic dialog: a source variable list, target slots and options.

    slots:   [dict(key, label, multi=True, numeric=False, height=5)]
    options: ('section', title) | ('check', key, label, default) |
             ('entry', key, label, default[, width]) | ('radio', key, label, [(val, text)], default) |
             ('combo', key, label, [values], default) | ('note', text)
    build:   function(values: dict) -> syntax string (raise ValueError to complain)
    """

    def __init__(self, app, title, slots, options=(), build=None, presets=None):
        super().__init__(app, title)
        self.slots_def, self.opts_def, self.build = slots, options, build
        self.slot_lists, self.slot_vals, self.opt_vars = {}, {}, {}
        outer = ttk.Frame(self, padding=10)
        outer.pack(fill="both", expand=True)
        top = ttk.Frame(outer)
        top.pack(fill="both", expand=True)

        left = ttk.Frame(top)
        left.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="Variables:").pack(anchor="w")
        lf = ttk.Frame(left)
        lf.pack(fill="both", expand=True)
        self.src = tk.Listbox(lf, selectmode="extended", width=34, height=18, exportselection=False)
        sb = ttk.Scrollbar(lf, command=self.src.yview)
        self.src.configure(yscrollcommand=sb.set)
        self.src.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.names = list(self.ds.names)
        for n in self.names:
            self.src.insert("end", var_text(self.ds, n))
        self.src.bind("<Double-1>", lambda e: self._auto_move())

        right = ttk.Frame(top)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))
        for s in slots:
            row = ttk.Frame(right)
            row.pack(fill="x", pady=3)
            ttk.Button(row, text="➜", width=3, command=lambda k=s["key"]: self.move(k)).pack(
                side="left", anchor="n", pady=(18, 0))
            box = ttk.Frame(row)
            box.pack(side="left", fill="both", expand=True, padx=(4, 0))
            ttk.Label(box, text=s["label"]).pack(anchor="w")
            h = s.get("height", 5) if s.get("multi", True) else 1
            lb = tk.Listbox(box, height=h, width=34, selectmode="extended", exportselection=False)
            lb.pack(fill="x")
            lb.bind("<Double-1>", lambda e, k=s["key"]: self.remove(k))
            lb.bind("<Delete>", lambda e, k=s["key"]: self.remove(k))
            self.slot_lists[s["key"]] = lb
            self.slot_vals[s["key"]] = []

        self.opt_frame = ttk.Frame(outer)
        self.opt_frame.pack(fill="x", pady=(8, 0))
        self._build_options(options)
        if presets:
            self.apply_values(presets)
        elif title in app.dialog_memory:
            self.apply_values(app.dialog_memory[title])
        self.buttons(outer, reset=self.reset)
        self.src.focus_set()

    # ----- options -----
    def _build_options(self, options):
        parent = self.opt_frame
        col = 0
        rowf = None
        for o in options:
            kind = o[0]
            if kind == "section":
                parent = ttk.LabelFrame(self.opt_frame, text=o[1], padding=6)
                parent.pack(fill="x", pady=3)
                rowf, col = None, 0
                continue
            if kind == "check":
                if rowf is None or col >= 4:
                    rowf = ttk.Frame(parent)
                    rowf.pack(fill="x")
                    col = 0
                v = tk.BooleanVar(value=o[3])
                ttk.Checkbutton(rowf, text=o[2], variable=v).grid(row=0, column=col, sticky="w", padx=(0, 14))
                col += 1
                self.opt_vars[o[1]] = v
                continue
            rowf, col = None, 0
            fr = ttk.Frame(parent)
            fr.pack(fill="x", pady=2)
            if kind == "note":
                ttk.Label(fr, text=o[1], foreground="#555", wraplength=620).pack(anchor="w")
                continue
            ttk.Label(fr, text=o[2]).pack(side="left")
            if kind == "entry":
                v = tk.StringVar(value=o[3])
                ttk.Entry(fr, textvariable=v, width=o[4] if len(o) > 4 else 12).pack(side="left", padx=4)
            elif kind == "radio":
                v = tk.StringVar(value=o[4])
                for val, txt in o[3]:
                    ttk.Radiobutton(fr, text=txt, value=val, variable=v).pack(side="left", padx=4)
            elif kind == "combo":
                v = tk.StringVar(value=o[4])
                ttk.Combobox(fr, textvariable=v, values=o[3], state="readonly",
                             width=max(len(str(x)) for x in o[3]) + 2).pack(side="left", padx=4)
            self.opt_vars[o[1]] = v

    # ----- slots -----
    def _slot(self, key):
        return next(s for s in self.slots_def if s["key"] == key)

    def move(self, key):
        sel = [self.names[i] for i in self.src.curselection()]
        if not sel:
            return
        s = self._slot(key)
        if s.get("numeric"):
            bad = [n for n in sel if self.ds.vars[n].type == "string"]
            if bad:
                messagebox.showwarning(self.title(), f"{', '.join(bad)}: string variables cannot be "
                                       f"used in '{s['label'].rstrip(':')}'.", parent=self)
                sel = [n for n in sel if n not in bad]
        if not s.get("multi", True):
            self.slot_vals[key] = sel[:1]
        else:
            self.slot_vals[key] += [n for n in sel if n not in self.slot_vals[key]]
        self._refresh(key)

    def _auto_move(self):
        for s in self.slots_def:
            if s.get("multi", True) or not self.slot_vals[s["key"]]:
                self.move(s["key"])
                return

    def remove(self, key):
        lb = self.slot_lists[key]
        idx = set(lb.curselection()) or set(range(lb.size()))
        if not lb.curselection() and lb.size() > 1:
            return
        self.slot_vals[key] = [n for i, n in enumerate(self.slot_vals[key]) if i not in idx]
        self._refresh(key)

    def _refresh(self, key):
        lb = self.slot_lists[key]
        lb.delete(0, "end")
        for n in self.slot_vals[key]:
            lb.insert("end", var_text(self.ds, n))

    # ----- values -----
    def values(self):
        v = {k: list(x) for k, x in self.slot_vals.items()}
        for k, var in self.opt_vars.items():
            v[k] = var.get()
        return v

    def apply_values(self, vals):
        for k, x in vals.items():
            if k in self.slot_vals:
                self.slot_vals[k] = [n for n in x if n in self.ds.vars]
                self._refresh(k)
            elif k in self.opt_vars:
                try:
                    self.opt_vars[k].set(x)
                except tk.TclError:
                    pass

    def reset(self):
        for k in self.slot_vals:
            self.slot_vals[k] = []
            self._refresh(k)
        self.app.dialog_memory.pop(self.title(), None)
        for o in self.opts_def:
            if o[0] in ("check", "entry"):
                self.opt_vars[o[1]].set(o[3])
            elif o[0] in ("radio", "combo"):
                self.opt_vars[o[1]].set(o[4])

    def remember(self):
        self.app.dialog_memory[self.title()] = self.values()

    def syntax(self):
        return self.build(self.values())


def need(vals, key, what="variable"):
    if not vals.get(key):
        raise ValueError(f"Please select at least one {what}.")
    return vals[key]


def J(names):
    return " ".join(names)


def assemble(head, subs):
    return head + "".join(f"\n  /{s}" for s in subs if s) + "."


# ======================================================================== Analyze
def frequencies(app):
    stats = [("mean", "Mean", "MEAN"), ("median", "Median", "MEDIAN"), ("mode", "Mode", "MODE"),
             ("sum", "Sum", "SUM"), ("stddev", "Std. deviation", "STDDEV"),
             ("variance", "Variance", "VARIANCE"), ("range", "Range", "RANGE"),
             ("minimum", "Minimum", "MINIMUM"), ("maximum", "Maximum", "MAXIMUM"),
             ("semean", "S.E. mean", "SEMEAN"), ("skewness", "Skewness", "SKEWNESS"),
             ("kurtosis", "Kurtosis", "KURTOSIS")]

    def build(v):
        names = need(v, "vars")
        subs = []
        if not v["table"]:
            subs.append("FORMAT=NOTABLE")
        chosen = [kw for k, _, kw in stats if v[k]]
        if chosen:
            subs.append("STATISTICS=" + " ".join(chosen))
        if v["quartiles"]:
            subs.append("NTILES=4")
        if v["pcts"].strip():
            subs.append("PERCENTILES=" + " ".join(v["pcts"].replace(",", " ").split()))
        if v["chart"] == "bar":
            subs.append("BARCHART " + ("PERCENT" if v["chartval"] == "pct" else "FREQ"))
        elif v["chart"] == "pie":
            subs.append("PIECHART")
        elif v["chart"] == "hist":
            subs.append("HISTOGRAM" + (" NORMAL" if v["normal"] else ""))
        return assemble(f"FREQUENCIES VARIABLES={J(names)}", subs)

    ProcDialog(app, "Frequencies", [dict(key="vars", label="Variable(s):", height=8)],
               [("section", "Statistics")] + [("check", k, l, False) for k, l, _ in stats] +
               [("check", "quartiles", "Quartiles", False),
                ("entry", "pcts", "Percentile(s):", "", 20),
                ("section", "Charts"),
                ("radio", "chart", "Chart type:", [("none", "None"), ("bar", "Bar chart"),
                                                    ("pie", "Pie chart"), ("hist", "Histogram")], "none"),
                ("radio", "chartval", "Bar values:", [("freq", "Frequencies"), ("pct", "Percentages")], "freq"),
                ("check", "normal", "Show normal curve on histogram", False),
                ("section", "Format"), ("check", "table", "Display frequency tables", True)], build)


def descriptives(app):
    stats = [("mean", "Mean", "MEAN", True), ("sum", "Sum", "SUM", False),
             ("stddev", "Std. deviation", "STDDEV", True), ("variance", "Variance", "VARIANCE", False),
             ("range", "Range", "RANGE", False), ("min", "Minimum", "MIN", True),
             ("max", "Maximum", "MAX", True), ("semean", "S.E. mean", "SEMEAN", False),
             ("kurtosis", "Kurtosis", "KURTOSIS", False), ("skewness", "Skewness", "SKEWNESS", False)]

    def build(v):
        names = need(v, "vars")
        subs = ["STATISTICS=" + " ".join(kw for k, _, kw, _ in stats if v[k])]
        if v["save"]:
            subs.append("SAVE")
        return assemble(f"DESCRIPTIVES VARIABLES={J(names)}", subs)

    ProcDialog(app, "Descriptives", [dict(key="vars", label="Variable(s):", numeric=True, height=8)],
               [("section", "Statistics")] + [("check", k, l, d) for k, l, _, d in stats] +
               [("section", "Save"), ("check", "save", "Save standardized values as variables", False)],
               build)


def explore(app):
    def build(v):
        deps = need(v, "deps", "dependent variable")
        head = f"EXAMINE VARIABLES={J(deps)}" + (f" BY {J(v['factor'])}" if v["factor"] else "")
        plots = [k.upper() for k in ("boxplot", "histogram", "npplot") if v[k]]
        subs = [("PLOT " + " ".join(plots)) if plots and v["display"] != "stats" else "PLOT NONE",
                "STATISTICS " + ("NONE" if v["display"] == "plots" else "DESCRIPTIVES"),
                f"CRITERIA=CI({v['ci']})"]
        return assemble(head, subs)

    ProcDialog(app, "Explore", [dict(key="deps", label="Dependent List:", numeric=True),
                                dict(key="factor", label="Factor List:", multi=False)],
               [("radio", "display", "Display:", [("both", "Both"), ("stats", "Statistics"),
                                                  ("plots", "Plots")], "both"),
                ("entry", "ci", "Confidence interval for mean (%):", "95", 5),
                ("section", "Plots"), ("check", "boxplot", "Boxplot", True),
                ("check", "histogram", "Histogram", False),
                ("check", "npplot", "Normality plots with tests", False)], build)


def crosstabs(app):
    def build(v):
        rows, cols = need(v, "rows", "row variable"), need(v, "cols", "column variable")
        cells = [kw for k, kw in [("observed", "COUNT"), ("expected", "EXPECTED"), ("row", "ROW"),
                                  ("column", "COLUMN"), ("total", "TOTAL")] if v[k]]
        sts = [kw for k, kw in [("chisq", "CHISQ"), ("phi", "PHI"), ("cc", "CC"), ("corr", "CORR"),
                                ("gamma", "GAMMA"), ("btau", "BTAU"), ("ctau", "CTAU"), ("dd", "D"), ("eta", "ETA"),
                                ("kappa", "KAPPA"), ("risk", "RISK"), ("mcnemar", "MCNEMAR")] if v[k]]
        subs = [f"TABLES={J(rows)} BY {J(cols)}", "CELLS=" + (" ".join(cells) or "COUNT")]
        if sts:
            subs.append("STATISTICS=" + " ".join(sts))
        if v["bar"]:
            subs.append("BARCHART")
        return assemble("CROSSTABS", subs)

    ProcDialog(app, "Crosstabs", [dict(key="rows", label="Row(s):"), dict(key="cols", label="Column(s):")],
               [("section", "Cells"), ("check", "observed", "Observed", True),
                ("check", "expected", "Expected", False), ("check", "row", "Row %", False),
                ("check", "column", "Column %", False), ("check", "total", "Total %", False),
                ("section", "Statistics"), ("check", "chisq", "Chi-square", False),
                ("check", "phi", "Phi and Cramer's V", False), ("check", "cc", "Contingency coefficient", False),
                ("check", "corr", "Correlations (Pearson, Spearman)", False), ("check", "gamma", "Gamma", False),
                ("check", "btau", "Kendall's tau-b", False), ("check", "ctau", "Kendall's tau-c", False),
                ("check", "dd", "Somers' d", False), ("check", "eta", "Eta", False),
                ("check", "kappa", "Kappa", False), ("check", "risk", "Risk (odds ratio, relative risk)", False),
                ("check", "mcnemar", "McNemar", False),
                ("section", "Chart"), ("check", "bar", "Display clustered bar charts", False)], build)


def means(app):
    cells = [("mean", "Mean", "MEAN", True), ("count", "Number of cases", "COUNT", True),
             ("stddev", "Std. deviation", "STDDEV", True), ("median", "Median", "MEDIAN", False),
             ("semean", "S.E. mean", "SEMEAN", False), ("min", "Minimum", "MIN", False),
             ("max", "Maximum", "MAX", False), ("sum", "Sum", "SUM", False),
             ("variance", "Variance", "VARIANCE", False)]

    def build(v):
        deps = need(v, "deps", "dependent variable")
        head = f"MEANS TABLES={J(deps)}" + (f" BY {J(v['indep'])}" if v["indep"] else "")
        subs = ["CELLS=" + " ".join(kw for k, _, kw, _ in cells if v[k])]
        if v["anova"]:
            subs.append("STATISTICS=ANOVA")
        return assemble(head, subs)

    ProcDialog(app, "Means", [dict(key="deps", label="Dependent List:", numeric=True),
                              dict(key="indep", label="Independent List:")],
               [("section", "Cell statistics")] + [("check", k, l, d) for k, l, _, d in cells] +
               [("section", "Statistics for first layer"),
                ("check", "anova", "ANOVA table and eta", False)], build)


def one_sample_t(app):
    def build(v):
        names = need(v, "vars", "test variable")
        float(v["testval"])
        return assemble(f"T-TEST TESTVAL={v['testval']}",
                        [f"VARIABLES={J(names)}", f"CRITERIA=CI(.{int(float(v['ci'])):02d})"])

    ProcDialog(app, "One-Sample T Test", [dict(key="vars", label="Test Variable(s):", numeric=True)],
               [("entry", "testval", "Test Value:", "0", 8),
                ("entry", "ci", "Confidence interval (%):", "95", 5)], build)


def indep_t(app):
    def build(v):
        names = need(v, "vars", "test variable")
        g = need(v, "group", "grouping variable")[0]
        s = app.ds.vars[g].type == "string"
        if v["mode"] == "cut":
            spec = fmt_input(v["cut"])
        else:
            if not v["g1"].strip() or not v["g2"].strip():
                raise ValueError("Enter the values for Group 1 and Group 2.")
            spec = f"{fmt_input(v['g1'], s)} {fmt_input(v['g2'], s)}"
        return assemble(f"T-TEST GROUPS={g}({spec})",
                        [f"VARIABLES={J(names)}", f"CRITERIA=CI(.{int(float(v['ci'])):02d})"])

    ProcDialog(app, "Independent-Samples T Test",
               [dict(key="vars", label="Test Variable(s):", numeric=True),
                dict(key="group", label="Grouping Variable:", multi=False)],
               [("section", "Define Groups"),
                ("radio", "mode", "", [("values", "Use specified values"), ("cut", "Cut point")], "values"),
                ("entry", "g1", "Group 1:", "1", 8), ("entry", "g2", "Group 2:", "2", 8),
                ("entry", "cut", "Cut point:", "", 8),
                ("entry", "ci", "Confidence interval (%):", "95", 5)], build)


def paired_t(app):
    def build(v):
        a, b = need(v, "v1", "first variable"), need(v, "v2", "second variable")
        if len(a) != len(b):
            raise ValueError("Variable 1 and Variable 2 lists must have the same length (one pair per row).")
        return assemble(f"T-TEST PAIRS={J(a)} WITH {J(b)} (PAIRED)",
                        [f"CRITERIA=CI(.{int(float(v['ci'])):02d})"])

    ProcDialog(app, "Paired-Samples T Test",
               [dict(key="v1", label="Variable 1 (one per pair):", numeric=True),
                dict(key="v2", label="Variable 2 (one per pair):", numeric=True)],
               [("entry", "ci", "Confidence interval (%):", "95", 5)], build)


def oneway(app):
    def build(v):
        deps = need(v, "deps", "dependent variable")
        f = need(v, "factor", "factor")[0]
        sts = [kw for k, kw in [("desc", "DESCRIPTIVES"), ("homog", "HOMOGENEITY"), ("welch", "WELCH")] if v[k]]
        post = [kw for k, kw in [("tukey", "TUKEY"), ("bonf", "BONFERRONI"), ("lsd", "LSD")] if v[k]]
        subs = []
        if sts:
            subs.append("STATISTICS " + " ".join(sts))
        if v["plot"]:
            subs.append("PLOT MEANS")
        if post:
            subs.append(f"POSTHOC={' '.join(post)} ALPHA({v['alpha']})")
        return assemble(f"ONEWAY {J(deps)} BY {f}", subs)

    ProcDialog(app, "One-Way ANOVA", [dict(key="deps", label="Dependent List:", numeric=True),
                                      dict(key="factor", label="Factor:", multi=False)],
               [("section", "Options"), ("check", "desc", "Descriptive", True),
                ("check", "homog", "Homogeneity of variance test", False),
                ("check", "welch", "Welch", False), ("check", "plot", "Means plot", False),
                ("section", "Post Hoc"), ("check", "tukey", "Tukey", False),
                ("check", "bonf", "Bonferroni", False), ("check", "lsd", "LSD", False),
                ("entry", "alpha", "Significance level:", "0.05", 6)], build)


def bivariate(app):
    def build(v):
        names = need(v, "vars")
        if len(names) < 2:
            raise ValueError("Select at least two variables.")
        tail = "ONETAIL" if v["tail"] == "one" else "TWOTAIL"
        miss = "LISTWISE" if v["missing"] == "list" else "PAIRWISE"
        out = []
        if v["pearson"]:
            out.append(assemble("CORRELATIONS", [f"VARIABLES={J(names)}", f"PRINT={tail} NOSIG",
                                                 f"MISSING={miss}"]))
        np_ = "BOTH" if v["kendall"] and v["spearman"] else ("KENDALL" if v["kendall"] else
                                                             ("SPEARMAN" if v["spearman"] else None))
        if np_:
            out.append(assemble("NONPAR CORR", [f"VARIABLES={J(names)}", f"PRINT={np_} {tail} NOSIG",
                                                f"MISSING={miss}"]))
        if not out:
            raise ValueError("Choose at least one correlation coefficient.")
        return "\n".join(out)

    ProcDialog(app, "Bivariate Correlations", [dict(key="vars", label="Variables:", numeric=True, height=8)],
               [("section", "Correlation Coefficients"), ("check", "pearson", "Pearson", True),
                ("check", "kendall", "Kendall's tau-b", False), ("check", "spearman", "Spearman", False),
                ("radio", "tail", "Test of significance:", [("two", "Two-tailed"), ("one", "One-tailed")], "two"),
                ("radio", "missing", "Missing values:", [("pair", "Exclude pairwise"),
                                                         ("list", "Exclude listwise")], "pair")], build)


def linear_regression(app):
    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        ind = need(v, "ind", "independent variable")
        sts = ["COEFF", "OUTS", "R", "ANOVA"]
        if v["ci"]:
            sts.append("CI(95)")
        if v["collin"]:
            sts.append("COLLIN TOL")
        subs = ["STATISTICS " + " ".join(sts), f"DEPENDENT={dep}", f"METHOD=ENTER {J(ind)}"]
        if v["scatter"]:
            subs.append("SCATTERPLOT=(*ZRESID ,*ZPRED)")
        res = [k for k, on in [("DURBIN", v["dw"]), ("HISTOGRAM(ZRESID)", v["hist"]),
                               ("NORMPROB(ZRESID)", v["normprob"])] if on]
        if res:
            subs.append("RESIDUALS " + " ".join(res))
        save = [k for k, on in [("PRED", v["s_pred"]), ("RESID", v["s_res"]), ("ZRESID", v["s_zres"])] if on]
        if save:
            subs.append("SAVE " + " ".join(save))
        return assemble("REGRESSION", subs)

    ProcDialog(app, "Linear Regression", [dict(key="dep", label="Dependent:", multi=False, numeric=True),
                                          dict(key="ind", label="Independent(s):", numeric=True)],
               [("section", "Statistics"), ("check", "ci", "Confidence intervals", True),
                ("check", "collin", "Collinearity diagnostics", False), ("check", "dw", "Durbin-Watson", False),
                ("section", "Plots"), ("check", "hist", "Histogram of residuals", False),
                ("check", "normprob", "Normal probability plot", False),
                ("check", "scatter", "ZRESID vs ZPRED scatter", False),
                ("section", "Save"), ("check", "s_pred", "Predicted values", False),
                ("check", "s_res", "Residuals", False), ("check", "s_zres", "Standardized residuals", False)],
               build)


def logistic(app):
    def build(v):
        dep = need(v, "dep", "dependent variable")[0]
        cov = need(v, "cov", "covariate")
        subs = [f"METHOD=ENTER {J(cov)}"]
        cats = [c for c in v["cat"] if c in cov]
        if cats:
            subs.append(f"CATEGORICAL={J(cats)}")
        pr = [f"CI({v['ci']})"] + (["GOODFIT"] if v["hl"] else [])
        subs += ["PRINT=" + " ".join(pr), f"CRITERIA=CUT({v['cut']})"]
        return assemble(f"LOGISTIC REGRESSION VARIABLES {dep}", subs)

    ProcDialog(app, "Binary Logistic Regression",
               [dict(key="dep", label="Dependent (two values):", multi=False),
                dict(key="cov", label="Covariates:"),
                dict(key="cat", label="Categorical covariates (must also be in Covariates):", height=3)],
               [("entry", "ci", "CI for exp(B) (%):", "95", 5), ("entry", "cut", "Classification cutoff:", "0.5", 5),
                ("check", "hl", "Hosmer-Lemeshow goodness-of-fit", False)], build)


def reliability(app):
    def build(v):
        items = need(v, "items", "item")
        if len(items) < 2:
            raise ValueError("Select at least two items.")
        return assemble("RELIABILITY", [f"VARIABLES={J(items)}", "SCALE('ALL VARIABLES') ALL",
                                        "MODEL=ALPHA", "STATISTICS=DESCRIPTIVE", "SUMMARY=TOTAL"])

    ProcDialog(app, "Reliability Analysis", [dict(key="items", label="Items:", numeric=True, height=10)],
               [("note", "Model: Cronbach's alpha. Shows item statistics and 'alpha if item deleted'.")], build)


def np_chisq(app):
    def build(v):
        names = need(v, "vars", "test variable")
        subs = [f"CHISQUARE={J(names)}"]
        subs.append("EXPECTED=" + (" ".join(v["exp"].replace(",", " ").split()) if v["mode"] == "values"
                                   else "EQUAL"))
        return assemble("NPAR TESTS", subs)

    ProcDialog(app, "Chi-square Test", [dict(key="vars", label="Test Variable List:")],
               [("radio", "mode", "Expected values:", [("equal", "All categories equal"),
                                                       ("values", "Values")], "equal"),
                ("entry", "exp", "Expected values (in category order):", "", 20)], build)


def np_ks(app):
    def build(v):
        names = need(v, "vars", "test variable")
        return assemble("NPAR TESTS", [f"K-S(NORMAL)={J(names)}"])

    ProcDialog(app, "One-Sample Kolmogorov-Smirnov Test",
               [dict(key="vars", label="Test Variable List:", numeric=True, height=8)],
               [("note", "Tests whether each variable is normally distributed. Mean and SD are "
                         "estimated from the data, so the Lilliefors significance correction is used "
                         "(as in SPSS). Significance above .200 is shown as .200, a lower bound.")], build)


def np_two_indep(app):
    def build(v):
        names = need(v, "vars", "test variable")
        g = need(v, "group", "grouping variable")[0]
        s = app.ds.vars[g].type == "string"
        return assemble("NPAR TESTS", [f"M-W= {J(names)} BY {g}({fmt_input(v['g1'], s)} {fmt_input(v['g2'], s)})"])

    ProcDialog(app, "Two Independent Samples (Mann-Whitney U)",
               [dict(key="vars", label="Test Variable List:", numeric=True),
                dict(key="group", label="Grouping Variable:", multi=False)],
               [("entry", "g1", "Group 1:", "1", 8), ("entry", "g2", "Group 2:", "2", 8)], build)


def np_k_indep(app):
    def build(v):
        names = need(v, "vars", "test variable")
        g = need(v, "group", "grouping variable")[0]
        return assemble("NPAR TESTS", [f"K-W={J(names)} BY {g}({v['lo']} {v['hi']})"])

    ProcDialog(app, "K Independent Samples (Kruskal-Wallis)",
               [dict(key="vars", label="Test Variable List:", numeric=True),
                dict(key="group", label="Grouping Variable:", multi=False)],
               [("entry", "lo", "Range minimum:", "1", 8), ("entry", "hi", "Range maximum:", "4", 8)], build)


def np_two_related(app):
    def build(v):
        a, b = need(v, "v1", "first variable"), need(v, "v2", "second variable")
        if len(a) != len(b):
            raise ValueError("Variable 1 and Variable 2 lists must have the same length.")
        return assemble("NPAR TESTS", [f"WILCOXON={J(a)} WITH {J(b)} (PAIRED)"])

    ProcDialog(app, "Two Related Samples (Wilcoxon)",
               [dict(key="v1", label="Variable 1:", numeric=True), dict(key="v2", label="Variable 2:", numeric=True)],
               [], build)


def np_k_related(app):
    def build(v):
        names = need(v, "vars", "test variable")
        return assemble("NPAR TESTS", [f"FRIEDMAN={J(names)}"])

    ProcDialog(app, "K Related Samples (Friedman)", [dict(key="vars", label="Test Variables:", numeric=True)],
               [], build)


# ======================================================================== Graphs
def chart_builder(app, preset_type=None):
    stats_ = ["Count", "Percent", "Mean", "Median", "Sum"]

    def build(v):
        t = v["type"]
        x = v["x"][0] if v["x"] else None
        y = v["y"][0] if v["y"] else None
        g = v["group"][0] if v["group"] else None
        stat = v["stat"].upper()
        title = f"\n  /TITLE={q(v['title'])}" if v["title"].strip() else ""

        def func():
            if stat in ("MEAN", "MEDIAN", "SUM"):
                if not y:
                    raise ValueError(f"'{v['stat']}' needs a Y-axis variable.")
                return f"{stat}({y})"
            return "PCT" if stat == "PERCENT" else "COUNT"

        if t in ("Bar", "Clustered bar", "Line", "Pie"):
            if not x:
                raise ValueError("Choose an X-axis (category) variable.")
            if t == "Clustered bar" and not g:
                raise ValueError("A clustered bar chart needs a Group/cluster variable.")
            if t == "Pie":
                return f"GRAPH\n  /PIE={func()} BY {x}{title}."
            kind = "BAR" if "bar" in t.lower() else "LINE"
            mode = ("GROUPED" if kind == "BAR" else "MULTIPLE") if g else "SIMPLE"
            return f"GRAPH\n  /{kind}({mode})={func()} BY {x}" + (f" BY {g}" if g else "") + f"{title}."
        if t == "Histogram":
            var = x or y
            if not var:
                raise ValueError("Choose a variable.")
            return f"GRAPH\n  /HISTOGRAM{'(NORMAL)' if v['normal'] else ''}={var}{title}."
        if t == "Scatter":
            if not (x and y):
                raise ValueError("A scatterplot needs X-axis and Y-axis variables.")
            return (f"GRAPH\n  /SCATTERPLOT(BIVAR)={x} WITH {y}" + (f" BY {g}" if g else "") +
                    ("\n  /FITLINE" if v["fit"] else "") + f"{title}.")
        if t == "Boxplot":
            if not y:
                raise ValueError("A boxplot needs a Y-axis (scale) variable.")
            return f"GRAPH\n  /BOXPLOT={y}" + (f" BY {x}" if x else "") + f"{title}."
        if t == "Error bar":
            if not (x and y):
                raise ValueError("An error bar chart needs X (category) and Y (scale) variables.")
            return f"GRAPH\n  /ERRORBAR(CI 95)={y} BY {x}{title}."
        raise ValueError("Choose a chart type.")

    presets = None
    if preset_type:
        presets = dict(app.dialog_memory.get("Chart Builder", {}))
        presets["type"] = preset_type
    ProcDialog(app, "Chart Builder",
               [dict(key="x", label="X-axis / category variable:", multi=False),
                dict(key="y", label="Y-axis variable (scale):", multi=False, numeric=True),
                dict(key="group", label="Group / cluster / colour by:", multi=False)],
               [("combo", "type", "Chart type:", charts.CHART_TYPES, "Bar"),
                ("combo", "stat", "Statistic (bar / line / pie):", stats_, "Count"),
                ("entry", "title", "Title:", "", 40),
                ("check", "normal", "Normal curve (histogram)", False),
                ("check", "fit", "Fit line (scatter)", False),
                ("note", "Tip: right-click or double-click a chart in the Output Viewer to edit its "
                         "titles, colours and data labels.")], build, presets)


class ChartEditor(tk.Toplevel):
    def __init__(self, parent, spec, on_apply):
        super().__init__(parent)
        self.title("Chart Editor")
        self.transient(parent)
        self.spec, self.on_apply = spec, on_apply
        fr = ttk.Frame(self, padding=10)
        fr.pack(fill="both", expand=True)
        self.v = {}
        rows = [("title", "Title"), ("xlabel", "X-axis label"), ("ylabel", "Y-axis label")]
        for i, (k, lab) in enumerate(rows):
            ttk.Label(fr, text=lab + ":").grid(row=i, column=0, sticky="w", pady=2)
            self.v[k] = tk.StringVar(value=spec.get(k) or "")
            ttk.Entry(fr, textvariable=self.v[k], width=50).grid(row=i, column=1, sticky="we", pady=2)
        r = len(rows)
        ttk.Label(fr, text="Colour:").grid(row=r, column=0, sticky="w")
        inv = {c: n for n, c in charts.COLORS.items()}
        self.v["color"] = tk.StringVar(value=inv.get(spec.get("color"), "Blue"))
        ttk.Combobox(fr, textvariable=self.v["color"], values=list(charts.COLORS), state="readonly",
                     width=12).grid(row=r, column=1, sticky="w")
        checks = [("grid", "Grid lines"), ("data_labels", "Data value labels")]
        if spec["type"] == "hist":
            checks.append(("normal", "Normal curve"))
            ttk.Label(fr, text="Number of bins (blank = auto):").grid(row=r + 1, column=0, sticky="w")
            self.v["bins"] = tk.StringVar(value=str(spec.get("bins") or ""))
            ttk.Entry(fr, textvariable=self.v["bins"], width=6).grid(row=r + 1, column=1, sticky="w")
        if spec["type"] == "scatter":
            checks.append(("fit", "Fit line"))
        cf = ttk.Frame(fr)
        cf.grid(row=r + 2, column=0, columnspan=2, sticky="w", pady=6)
        for k, lab in checks:
            self.v[k] = tk.BooleanVar(value=bool(spec.get(k)))
            ttk.Checkbutton(cf, text=lab, variable=self.v[k]).pack(side="left", padx=(0, 10))
        bf = ttk.Frame(fr)
        bf.grid(row=r + 3, column=0, columnspan=2, sticky="w")
        ttk.Button(bf, text="Apply", command=self.apply).pack(side="left", padx=3)
        ttk.Button(bf, text="OK", command=lambda: (self.apply(), self.destroy())).pack(side="left", padx=3)
        ttk.Button(bf, text="Cancel", command=self.destroy).pack(side="left", padx=3)

    def apply(self):
        for k, var in self.v.items():
            val = var.get()
            if k == "color":
                self.spec["color"] = charts.COLORS.get(val)
            elif k == "bins":
                self.spec["bins"] = int(val) if val.strip().isdigit() else None
            else:
                self.spec[k] = val
        self.on_apply()


# ======================================================================== Transform
class ComputeDialog(Dialog):
    def __init__(self, app):
        super().__init__(app, "Compute Variable")
        mem = app.dialog_memory.get("Compute Variable", {})
        fr = ttk.Frame(self, padding=10)
        fr.pack(fill="both", expand=True)
        top = ttk.Frame(fr)
        top.pack(fill="x")
        ttk.Label(top, text="Target Variable:").grid(row=0, column=0, sticky="w")
        self.target = tk.StringVar(value=mem.get("target", ""))
        ttk.Entry(top, textvariable=self.target, width=22).grid(row=1, column=0, sticky="w")
        ttk.Label(top, text="Label (optional):").grid(row=0, column=1, sticky="w", padx=(12, 0))
        self.label = tk.StringVar(value=mem.get("label", ""))
        ttk.Entry(top, textvariable=self.label, width=40).grid(row=1, column=1, sticky="w", padx=(12, 0))
        ttk.Label(fr, text="Numeric Expression:").pack(anchor="w", pady=(8, 0))
        self.expr = tk.Text(fr, height=4, width=70, font=(MONO, 10), wrap="word")
        self.expr.pack(fill="x")
        self.expr.insert("1.0", mem.get("expr", ""))

        mid = ttk.Frame(fr)
        mid.pack(fill="both", expand=True, pady=6)
        vf = ttk.Frame(mid)
        vf.pack(side="left", fill="both", expand=True)
        ttk.Label(vf, text="Variables (double-click to insert):").pack(anchor="w")
        self.vlist = tk.Listbox(vf, height=12, width=32, exportselection=False)
        self.vlist.pack(fill="both", expand=True)
        self.names = app.ds.names
        for n in self.names:
            self.vlist.insert("end", var_text(app.ds, n))
        self.vlist.bind("<Double-1>", lambda e: self._ins(self.names[self.vlist.curselection()[0]] + " "))

        kp = ttk.Frame(mid)
        kp.pack(side="left", padx=8)
        keys = ["+", "<", ">", "7", "8", "9", "-", "<=", ">=", "4", "5", "6", "*", "=", "~=", "1", "2", "3",
                "/", "&", "|", "0", ".", "**", "(", ")", "~", "'", ",", " "]
        for i, k in enumerate(keys):
            ttk.Button(kp, text=k if k.strip() else "␣", width=4,
                       command=lambda k=k: self._ins(f" {k} " if len(k) > 1 or k in "<>=&|~+-*/" else k)
                       ).grid(row=i // 6, column=i % 6, padx=1, pady=1)

        ff = ttk.Frame(mid)
        ff.pack(side="left", fill="both", expand=True)
        ttk.Label(ff, text="Functions (double-click):").pack(anchor="w")
        self.flist = tk.Listbox(ff, height=12, width=22, exportselection=False)
        self.flist.pack(fill="both", expand=True)
        for fn in FUNCTION_NAMES:
            self.flist.insert("end", fn)
        self.flist.bind("<Double-1>", lambda e: self._ins(FUNCTION_NAMES[self.flist.curselection()[0]] + "("))

        cf = ttk.LabelFrame(fr, text="If… (optional case selection condition)", padding=6)
        cf.pack(fill="x")
        self.cond = tk.StringVar(value=mem.get("cond", ""))
        ttk.Entry(cf, textvariable=self.cond, width=80, font=(MONO, 10)).pack(fill="x")
        ttk.Label(cf, text="Leave blank to compute for all cases. Example: AGE >= 65 AND GENDER_CODE = 1",
                  foreground="#555").pack(anchor="w")
        self.buttons(fr, reset=self._reset)

    def _reset(self):
        self.target.set("")
        self.label.set("")
        self.cond.set("")
        self.expr.delete("1.0", "end")

    def _ins(self, s):
        self.expr.insert("insert", s)
        self.expr.focus_set()

    def remember(self):
        self.app.dialog_memory["Compute Variable"] = {
            "target": self.target.get(), "label": self.label.get(), "cond": self.cond.get(),
            "expr": self.expr.get("1.0", "end").strip()}

    def syntax(self):
        t = self.target.get().strip()
        e = " ".join(self.expr.get("1.0", "end").split())
        if not t:
            raise ValueError("Enter a target variable name.")
        if not e:
            raise ValueError("Enter an expression.")
        c = self.cond.get().strip()
        s = f"IF ({c}) {t} = {e}." if c else f"COMPUTE {t} = {e}."
        if self.label.get().strip():
            s += f"\nVARIABLE LABELS {t} {q(self.label.get().strip())}."
        return s + "\nEXECUTE."


class RecodeDialog(Dialog):
    def __init__(self, app, into):
        super().__init__(app, "Recode into Different Variables" if into else "Recode into Same Variables")
        self.into = into
        self.rules = []
        fr = ttk.Frame(self, padding=10)
        fr.pack(fill="both", expand=True)
        top = ttk.Frame(fr)
        top.pack(fill="both", expand=True)
        lf = ttk.Frame(top)
        lf.pack(side="left", fill="both", expand=True)
        ttk.Label(lf, text="Variables:").pack(anchor="w")
        self.names = app.ds.names
        self.src = tk.Listbox(lf, height=12, width=32, selectmode="extended", exportselection=False)
        self.src.pack(fill="both", expand=True)
        for n in self.names:
            self.src.insert("end", var_text(app.ds, n))
        mid = ttk.Frame(top)
        mid.pack(side="left", padx=6)
        ttk.Button(mid, text="➜", width=3, command=self._add_vars).pack(pady=40)
        rf = ttk.Frame(top)
        rf.pack(side="left", fill="both", expand=True)
        ttk.Label(rf, text="Input Variable(s)" + (" → Output Variable:" if into else ":")).pack(anchor="w")
        self.sel = tk.Listbox(rf, height=8, width=36, exportselection=False)
        self.sel.pack(fill="both", expand=True)
        self.sel.bind("<Double-1>", lambda e: self._del_var())
        self.pairs = []    # [src, out_name, out_label]
        if into:
            of = ttk.LabelFrame(rf, text="Output Variable", padding=4)
            of.pack(fill="x", pady=4)
            ttk.Label(of, text="Name:").grid(row=0, column=0, sticky="w")
            self.out_name = tk.StringVar()
            ttk.Entry(of, textvariable=self.out_name, width=18).grid(row=0, column=1, sticky="w")
            ttk.Label(of, text="Label:").grid(row=1, column=0, sticky="w")
            self.out_label = tk.StringVar()
            ttk.Entry(of, textvariable=self.out_label, width=28).grid(row=1, column=1, sticky="w")
            ttk.Button(of, text="Change", command=self._set_out).grid(row=0, column=2, rowspan=2, padx=4)
            self.sel.bind("<<ListboxSelect>>", lambda e: self._load_out())

        rule = ttk.LabelFrame(fr, text="Old and New Values", padding=6)
        rule.pack(fill="x", pady=6)
        old = ttk.Frame(rule)
        old.pack(side="left", fill="y")
        ttk.Label(old, text="Old Value", font=(UI, 9, "bold")).grid(row=0, column=0, sticky="w")
        self.old_kind = tk.StringVar(value="value")
        self.e = {k: tk.StringVar() for k in ("val", "lo", "hi", "lowest", "highest", "new")}
        opts = [("value", "Value:", ["val"]), ("sysmis", "System-missing", []),
                ("missing", "System- or user-missing", []), ("range", "Range:", ["lo", "hi"]),
                ("lowest", "Range, LOWEST through:", ["lowest"]),
                ("highest", "Range, value through HIGHEST:", ["highest"]), ("else", "All other values", [])]
        for i, (k, txt, ents) in enumerate(opts, start=1):
            ttk.Radiobutton(old, text=txt, value=k, variable=self.old_kind).grid(row=i, column=0, sticky="w")
            for j, en in enumerate(ents):
                if j == 1:
                    ttk.Label(old, text="through").grid(row=i, column=2)
                ttk.Entry(old, textvariable=self.e[en], width=8).grid(row=i, column=1 + 2 * j, sticky="w")
        new = ttk.Frame(rule)
        new.pack(side="left", fill="y", padx=14)
        ttk.Label(new, text="New Value", font=(UI, 9, "bold")).grid(row=0, column=0, sticky="w")
        self.new_kind = tk.StringVar(value="value")
        ttk.Radiobutton(new, text="Value:", value="value", variable=self.new_kind).grid(row=1, column=0, sticky="w")
        ttk.Entry(new, textvariable=self.e["new"], width=10).grid(row=1, column=1)
        ttk.Radiobutton(new, text="System-missing", value="sysmis", variable=self.new_kind).grid(row=2, column=0, sticky="w")
        if into:
            ttk.Radiobutton(new, text="Copy old value(s)", value="copy", variable=self.new_kind).grid(row=3, column=0, sticky="w")
            self.as_string = tk.BooleanVar(value=False)
            ttk.Checkbutton(new, text="Output variables are strings", variable=self.as_string).grid(row=4, column=0, columnspan=2, sticky="w")
        lst = ttk.Frame(rule)
        lst.pack(side="left", fill="both", expand=True)
        ttk.Label(lst, text="Old → New:").pack(anchor="w")
        self.rule_list = tk.Listbox(lst, height=8, width=30, exportselection=False)
        self.rule_list.pack(fill="both", expand=True)
        bf = ttk.Frame(lst)
        bf.pack(fill="x")
        ttk.Button(bf, text="Add", command=self._add_rule).pack(side="left")
        ttk.Button(bf, text="Remove", command=self._del_rule).pack(side="left")
        self.buttons(fr)

    def _is_str_src(self):
        return any(self.app.ds.vars[p[0]].type == "string" for p in self.pairs)

    def _add_vars(self):
        for i in self.src.curselection():
            n = self.names[i]
            if n not in [p[0] for p in self.pairs]:
                self.pairs.append([n, "", ""])
        self._show_vars()

    def _del_var(self):
        for i in reversed(self.sel.curselection()):
            self.pairs.pop(i)
        self._show_vars()

    def _show_vars(self):
        self.sel.delete(0, "end")
        for s, o, _ in self.pairs:
            self.sel.insert("end", f"{s} → {o or '?'}" if self.into else s)

    def _load_out(self):
        i = self.sel.curselection()
        if i:
            self.out_name.set(self.pairs[i[0]][1])
            self.out_label.set(self.pairs[i[0]][2])

    def _set_out(self):
        i = self.sel.curselection()
        if not i and len(self.pairs) == 1:
            i = (0,)
        if not i:
            messagebox.showinfo(self.title(), "Select an input variable first.", parent=self)
            return
        self.pairs[i[0]][1:] = [self.out_name.get().strip(), self.out_label.get().strip()]
        self._show_vars()

    def _add_rule(self):
        s = self._is_str_src()
        k = self.old_kind.get()
        e = {x: v.get().strip() for x, v in self.e.items()}
        try:
            if k == "value":
                if not e["val"] and not s:
                    raise ValueError("Enter an old value.")
                old = fmt_input(e["val"], s)
            elif k == "range":
                float(e["lo"]), float(e["hi"])
                old = f"{e['lo']} THRU {e['hi']}"
            elif k == "lowest":
                float(e["lowest"])
                old = f"LO THRU {e['lowest']}"
            elif k == "highest":
                float(e["highest"])
                old = f"{e['highest']} THRU HI"
            else:
                old = {"sysmis": "SYSMIS", "missing": "MISSING", "else": "ELSE"}[k]
            nk = self.new_kind.get()
            if nk == "value":
                as_str = (s and not self.into) or (self.into and self.as_string.get())
                if not e["new"] and not as_str:
                    raise ValueError("Enter a new value.")
                new = fmt_input(e["new"], as_str)
            else:
                new = {"sysmis": "SYSMIS", "copy": "COPY"}[nk]
        except ValueError as ex:
            messagebox.showwarning(self.title(), str(ex) if str(ex) else "Ranges need numbers.", parent=self)
            return
        self.rules.append(f"({old}={new})")
        self.rule_list.insert("end", f"{old} → {new}")

    def _del_rule(self):
        for i in reversed(self.rule_list.curselection()):
            self.rules.pop(i)
            self.rule_list.delete(i)

    def syntax(self):
        if not self.pairs:
            raise ValueError("Select at least one variable.")
        if not self.rules:
            raise ValueError("Add at least one Old → New rule.")
        srcs = " ".join(p[0] for p in self.pairs)
        rules = " ".join(self.rules)
        if not self.into:
            return f"RECODE {srcs} {rules}.\nEXECUTE."
        if any(not p[1] for p in self.pairs):
            raise ValueError("Give every input variable an output name (select it, type a name, press Change).")
        s = f"RECODE {srcs} {rules} INTO {' '.join(p[1] for p in self.pairs)}."
        for _, o, lab in self.pairs:
            if lab:
                s += f"\nVARIABLE LABELS {o} {q(lab)}."
        return s + "\nEXECUTE."


def visual_binning(app):
    def build(v):
        var = need(v, "var", "variable")[0]
        name = v["name"].strip()
        if not name:
            raise ValueError("Enter a name for the binned variable.")
        x = app.ds.numeric(var, app.ds.active()).dropna().to_numpy()
        if len(x) == 0:
            raise ValueError("The variable has no valid values.")
        if v["method"] == "custom":
            cuts = sorted(float(t) for t in v["cuts"].replace(",", " ").split())
        else:
            k = int(v["bins"])
            if k < 2:
                raise ValueError("Use at least 2 bins.")
            if v["method"] == "width":
                cuts = list(np.linspace(x.min(), x.max(), k + 1)[1:-1])
            else:
                cuts = sorted(set(np.percentile(x, np.linspace(0, 100, k + 1)[1:-1])))
            d = app.ds.vars[var].decimals
            d = 2 if d is None else d
            cuts = [round(c, d) for c in cuts]
        rules = ["(MISSING=SYSMIS)"] + [f"(LO THRU {fmt_val(float(c))}={i + 1})" for i, c in enumerate(cuts)]
        rules.append(f"(ELSE={len(cuts) + 1})")
        s = f"RECODE {var} {' '.join(rules)} INTO {name}."
        lab = v["label"].strip() or f"{app.ds.var_label(var)} (Binned)"
        s += f"\nVARIABLE LABELS {name} {q(lab)}."
        if v["labels"]:
            labs, prev = [], None
            for i, c in enumerate(cuts):
                labs.append(f"{i + 1} {q(f'<= {c:g}' if prev is None else f'{prev:g}+ - {c:g}')}")
                prev = c
            labs.append(f"{len(cuts) + 1} {q(f'{prev:g}+')}")
            s += f"\nVALUE LABELS {name} " + " ".join(labs) + "."
        s += f"\nVARIABLE LEVEL {name} (ORDINAL).\nFORMATS {name} (F5.0).\nEXECUTE."
        return s

    ProcDialog(app, "Visual Binning", [dict(key="var", label="Variable to bin (scale):", multi=False, numeric=True)],
               [("entry", "name", "Binned variable name:", "", 18), ("entry", "label", "Label:", "", 30),
                ("radio", "method", "Cutpoints:", [("width", "Equal width intervals"),
                                                   ("pct", "Equal percentiles (equal counts)"),
                                                   ("custom", "Custom")], "pct"),
                ("entry", "bins", "Number of bins:", "4", 5),
                ("entry", "cuts", "Custom cutpoints (upper end of each bin, e.g. 40 60 75):", "", 25),
                ("check", "labels", "Make value labels", True),
                ("note", "Upper endpoints are included in each bin (<=). Cutpoints are computed from "
                         "the currently selected cases.")], build)


def autorecode(app):
    def build(v):
        names = need(v, "vars")
        outs = v["into"].split()
        if len(outs) != len(names):
            raise ValueError(f"Enter {len(names)} new name(s), separated by spaces.")
        return assemble(f"AUTORECODE VARIABLES={J(names)}",
                        [f"INTO {' '.join(outs)}"] + (["DESCENDING"] if v["order"] == "desc" else []))

    ProcDialog(app, "Automatic Recode", [dict(key="vars", label="Variable(s):")],
               [("entry", "into", "New variable name(s), in order:", "", 30),
                ("radio", "order", "Recode starting from:", [("asc", "Lowest value"), ("desc", "Highest value")], "asc")],
               build)


def date_wizard(app):
    units = ["years", "months", "weeks", "days", "hours", "minutes", "seconds"]
    parts = {"Year": "XDATE.YEAR", "Month": "XDATE.MONTH", "Day of month": "XDATE.MDAY",
             "Day of week (1=Sunday)": "XDATE.WKDAY", "Quarter": "XDATE.QUARTER", "Day of year": "XDATE.JDAY"}

    def build(v):
        name = v["name"].strip()
        if not name:
            raise ValueError("Enter a name for the result variable.")
        task = v["task"]
        if task == "diff":
            d1 = need(v, "d1", "later date")[0]
            d2 = need(v, "d2", "earlier date")[0]
            e = f"DATEDIFF({d1}, {d2}, {q(v['unit'])})"
        elif task == "add":
            d1 = need(v, "d1", "date")[0]
            amt = v["dur"][0] if v["dur"] else v["const"].strip()
            if not amt:
                raise ValueError("Choose a duration variable or type a constant.")
            if v["sub"]:
                amt = f"-1 * {amt}"
            e = f"DATESUM({d1}, {amt}, {q(v['unit'])})"
        else:
            d1 = need(v, "d1", "date")[0]
            e = f"{parts[v['part']]}({d1})"
        s = f"COMPUTE {name} = {e}."
        if v["label"].strip():
            s += f"\nVARIABLE LABELS {name} {q(v['label'].strip())}."
        if task == "add":
            s += f"\nFORMATS {name} (DATE11)."
        return s + "\nEXECUTE."

    ProcDialog(app, "Date and Time Wizard",
               [dict(key="d1", label="Date (later date for differences):", multi=False),
                dict(key="d2", label="Earlier date (differences only):", multi=False),
                dict(key="dur", label="Duration variable (add/subtract only):", multi=False, numeric=True)],
               [("radio", "task", "Task:", [("diff", "Time between two dates"),
                                            ("add", "Add/subtract a duration"),
                                            ("part", "Extract part of a date")], "diff"),
                ("combo", "unit", "Unit:", units, "years"),
                ("entry", "const", "…or constant duration:", "", 8),
                ("check", "sub", "Subtract the duration", False),
                ("combo", "part", "Part to extract:", list(parts), "Year"),
                ("entry", "name", "Result variable name:", "", 18), ("entry", "label", "Label:", "", 30),
                ("note", "Differences are truncated to whole units, like SPSS DATEDIFF.")], build)


# ======================================================================== Data
def sort_cases(app):
    def build(v):
        names = need(v, "vars")
        o = "A" if v["order"] == "A" else "D"
        return "SORT CASES BY " + " ".join(f"{n}({o})" for n in names) + "."

    ProcDialog(app, "Sort Cases", [dict(key="vars", label="Sort by:")],
               [("radio", "order", "Sort Order:", [("A", "Ascending"), ("D", "Descending")], "A")], build)


def weight_cases(app):
    def build(v):
        if v["mode"] == "off":
            return "WEIGHT OFF."
        w = need(v, "wvar", "frequency variable")[0]
        return f"WEIGHT BY {w}."

    cur = app.ds.weight_var
    presets = {"mode": "on", "wvar": [cur]} if cur else {"mode": "off", "wvar": []}
    ProcDialog(app, "Weight Cases", [dict(key="wvar", label="Frequency Variable:", multi=False, numeric=True)],
               [("radio", "mode", "", [("off", "Do not weight cases"), ("on", "Weight cases by")], "off"),
                ("note", "Each case counts as many times as its weight (frequency weights). Cases with "
                         "zero, negative or missing weights are left out; non-integer weights are rounded. "
                         f"Current status: {'weight by ' + cur if cur else 'weighting off'}.")], build, presets)


def split_file(app):
    def build(v):
        if v["mode"] == "off":
            return "SPLIT FILE OFF."
        names = need(v, "vars", "grouping variable")
        s = (f"SORT CASES BY {J(names)}.\n" if v["sort"] else "")
        return s + f"SPLIT FILE {'LAYERED' if v['mode'] == 'compare' else 'SEPARATE'} BY {J(names)}."

    cur = app.ds.split
    presets = {"vars": list(cur), "mode": ("compare" if app.ds.split_mode == "LAYERED" else "organize")
               if cur else "off"} if cur else None
    ProcDialog(app, "Split File", [dict(key="vars", label="Groups Based on:")],
               [("radio", "mode", "", [("off", "Analyze all cases, do not create groups"),
                                       ("compare", "Compare groups"),
                                       ("organize", "Organize output by groups")], "off"),
                ("check", "sort", "Sort the file by grouping variables", True)], build, presets)


class SelectCasesDialog(Dialog):
    def __init__(self, app):
        super().__init__(app, "Select Cases")
        mem = app.dialog_memory.get("Select Cases", {})
        fr = ttk.Frame(self, padding=10)
        fr.pack(fill="both", expand=True)
        top = ttk.Frame(fr)
        top.pack(fill="both", expand=True)
        lf = ttk.Frame(top)
        lf.pack(side="left", fill="both")
        ttk.Label(lf, text="Variables (double-click inserts into condition):").pack(anchor="w")
        self.names = app.ds.names
        self.vl = tk.Listbox(lf, height=16, width=32, exportselection=False)
        self.vl.pack(fill="both", expand=True)
        for n in self.names:
            self.vl.insert("end", var_text(app.ds, n))
        self.vl.bind("<Double-1>", lambda e: self._insert())
        rf = ttk.Frame(top)
        rf.pack(side="left", fill="both", expand=True, padx=10)
        ttk.Label(rf, text="Select", font=(UI, 9, "bold")).pack(anchor="w")
        self.mode = tk.StringVar(value=mem.get("mode", "all"))
        self.v = {k: tk.StringVar(value=mem.get(k, d)) for k, d in
                  [("cond", ""), ("pct", "10"), ("n", ""), ("m", ""), ("first", "1"),
                   ("last", str(len(app.ds.df))), ("out", "filter")]}
        self.fvar = tk.StringVar(value=mem.get("fvar", ""))
        ttk.Radiobutton(rf, text="All cases", value="all", variable=self.mode).pack(anchor="w")
        ttk.Radiobutton(rf, text="If condition is satisfied:", value="if", variable=self.mode).pack(anchor="w")
        ttk.Entry(rf, textvariable=self.v["cond"], width=50, font=(MONO, 10)).pack(anchor="w", padx=20)
        ttk.Label(rf, text="e.g.  AGE > 65 AND GENDER_CODE = 1", foreground="#555").pack(anchor="w", padx=20)
        ttk.Radiobutton(rf, text="Random sample of cases:", value="random", variable=self.mode).pack(anchor="w")
        r1 = ttk.Frame(rf)
        r1.pack(anchor="w", padx=20)
        ttk.Label(r1, text="Approximately").pack(side="left")
        ttk.Entry(r1, textvariable=self.v["pct"], width=5).pack(side="left")
        ttk.Label(r1, text="% of all cases").pack(side="left")
        r2 = ttk.Frame(rf)
        r2.pack(anchor="w", padx=20)
        ttk.Label(r2, text="or exactly").pack(side="left")
        ttk.Entry(r2, textvariable=self.v["n"], width=5).pack(side="left")
        ttk.Label(r2, text="cases from the first").pack(side="left")
        ttk.Entry(r2, textvariable=self.v["m"], width=5).pack(side="left")
        ttk.Label(r2, text="cases (Delete only)").pack(side="left")
        ttk.Radiobutton(rf, text="Based on case range:", value="range", variable=self.mode).pack(anchor="w")
        r3 = ttk.Frame(rf)
        r3.pack(anchor="w", padx=20)
        ttk.Label(r3, text="First case").pack(side="left")
        ttk.Entry(r3, textvariable=self.v["first"], width=6).pack(side="left")
        ttk.Label(r3, text="Last case").pack(side="left", padx=(6, 0))
        ttk.Entry(r3, textvariable=self.v["last"], width=6).pack(side="left")
        ttk.Radiobutton(rf, text="Use filter variable (cases where it is not 0 or missing):",
                        value="fvar", variable=self.mode).pack(anchor="w")
        ttk.Combobox(rf, textvariable=self.fvar, values=[n for n in self.names
                                                         if app.ds.vars[n].type == "numeric"],
                     state="readonly", width=28).pack(anchor="w", padx=20)
        of = ttk.LabelFrame(rf, text="Output", padding=4)
        of.pack(fill="x", pady=6)
        ttk.Radiobutton(of, text="Filter out unselected cases", value="filter",
                        variable=self.v["out"]).pack(anchor="w")
        ttk.Radiobutton(of, text="Delete unselected cases", value="delete",
                        variable=self.v["out"]).pack(anchor="w")
        cur = f"Current status: filter by {app.ds.filter_var}" if app.ds.filter_var else \
            "Current status: do not filter cases"
        ttk.Label(rf, text=cur, foreground="#555").pack(anchor="w")
        self.buttons(fr)

    def _insert(self):
        i = self.vl.curselection()
        if i:
            self.mode.set("if")
            self.v["cond"].set((self.v["cond"].get() + " " + self.names[i[0]]).strip())

    def remember(self):
        self.app.dialog_memory["Select Cases"] = {"mode": self.mode.get(), "fvar": self.fvar.get(),
                                                  **{k: v.get() for k, v in self.v.items()}}

    def syntax(self):
        m, v = self.mode.get(), {k: x.get().strip() for k, x in self.v.items()}
        delete = v["out"] == "delete"
        if m == "all":
            return "FILTER OFF.\nUSE ALL.\nEXECUTE."
        if m == "fvar":
            if not self.fvar.get():
                raise ValueError("Choose a filter variable.")
            return f"FILTER BY {self.fvar.get()}.\nEXECUTE."
        if m == "if":
            if not v["cond"]:
                raise ValueError("Enter a condition.")
            cond, label = v["cond"], v["cond"]
        elif m == "random":
            if delete and v["n"] and v["m"]:
                return f"SAMPLE {int(v['n'])} FROM {int(v['m'])}.\nEXECUTE."
            p = float(v["pct"]) / 100
            if not 0 < p < 1:
                raise ValueError("Percentage must be between 0 and 100.")
            if delete:
                return f"SAMPLE {p:g}.\nEXECUTE."
            cond, label = f"UNIFORM(1) <= {p:g}", f"Approximately {v['pct']}% of the cases (SAMPLE)"
        else:
            a, b = int(v["first"]), int(v["last"])
            cond, label = f"$CASENUM >= {a} AND $CASENUM <= {b}", f"Cases {a} to {b}"
        if delete:
            return f"SELECT IF ({cond}).\nEXECUTE."
        return (f"USE ALL.\nCOMPUTE filter_$ = ({cond}).\nVARIABLE LABELS filter_$ {q(label + ' (FILTER)')}.\n"
                f"VALUE LABELS filter_$ 0 'Not Selected' 1 'Selected'.\nFORMATS filter_$ (F1.0).\n"
                f"FILTER BY filter_$.\nEXECUTE.")


# ======================================================================== Variable View editors
class ValueLabelsDialog(tk.Toplevel):
    def __init__(self, app, name, on_ok):
        super().__init__(app)
        self.title(f"Value Labels — {name}")
        self.transient(app)
        self.var = app.ds.vars[name]
        self.labels = dict(self.var.values)
        self.on_ok = on_ok
        fr = ttk.Frame(self, padding=10)
        fr.pack(fill="both", expand=True)
        ttk.Label(fr, text="Value:").grid(row=0, column=0, sticky="w")
        self.val = tk.StringVar()
        ttk.Entry(fr, textvariable=self.val, width=14).grid(row=0, column=1, sticky="w")
        ttk.Label(fr, text="Label:").grid(row=1, column=0, sticky="w")
        self.lab = tk.StringVar()
        ttk.Entry(fr, textvariable=self.lab, width=40).grid(row=1, column=1, sticky="w")
        bf = ttk.Frame(fr)
        bf.grid(row=2, column=0, sticky="n")
        for t, fn in [("Add", self.add), ("Change", self.add), ("Remove", self.remove)]:
            ttk.Button(bf, text=t, command=fn, width=8).pack(pady=2)
        self.lb = tk.Listbox(fr, height=10, width=46, exportselection=False)
        self.lb.grid(row=2, column=1, sticky="nsew", pady=4)
        self.lb.bind("<<ListboxSelect>>", self.pick)
        ob = ttk.Frame(fr)
        ob.grid(row=3, column=0, columnspan=2, sticky="e")
        ttk.Button(ob, text="OK", command=self.ok).pack(side="left", padx=3)
        ttk.Button(ob, text="Cancel", command=self.destroy).pack(side="left", padx=3)
        self.show()

    def _key(self, text):
        if self.var.type == "string":
            return text
        return num_key(float(text))

    def show(self):
        self.lb.delete(0, "end")
        self.keys = sorted(self.labels, key=lambda k: (str(type(k)), k))
        for k in self.keys:
            kt = f"{k:g}" if isinstance(k, float) else str(k)
            self.lb.insert("end", f'{kt} = "{self.labels[k]}"')

    def pick(self, _e=None):
        i = self.lb.curselection()
        if i:
            k = self.keys[i[0]]
            self.val.set(f"{k:g}" if isinstance(k, float) else str(k))
            self.lab.set(self.labels[k])

    def add(self):
        try:
            k = self._key(self.val.get().strip())
        except ValueError:
            messagebox.showwarning("Value Labels", "Value must be a number for numeric variables.", parent=self)
            return
        if not self.lab.get().strip():
            return
        self.labels[k] = self.lab.get().strip()
        self.val.set("")
        self.lab.set("")
        self.show()

    def remove(self):
        i = self.lb.curselection()
        if i:
            self.labels.pop(self.keys[i[0]], None)
            self.show()

    def ok(self):
        if self.val.get().strip() and self.lab.get().strip():
            self.add()
        self.on_ok(self.labels)
        self.destroy()


class MissingDialog(tk.Toplevel):
    def __init__(self, app, name, on_ok):
        super().__init__(app)
        self.title(f"Missing Values — {name}")
        self.transient(app)
        self.var = app.ds.vars[name]
        self.on_ok = on_ok
        fr = ttk.Frame(self, padding=10)
        fr.pack(fill="both", expand=True)
        disc = [r["lo"] for r in self.var.missing if r["lo"] == r["hi"]]
        rng = [r for r in self.var.missing if r["lo"] != r["hi"]]
        self.mode = tk.StringVar(value="range" if rng else ("discrete" if disc else "none"))
        ttk.Radiobutton(fr, text="No missing values", value="none", variable=self.mode).pack(anchor="w")
        ttk.Radiobutton(fr, text="Discrete missing values", value="discrete", variable=self.mode).pack(anchor="w")
        df = ttk.Frame(fr)
        df.pack(anchor="w", padx=20)
        self.d = [tk.StringVar(value=self._t(disc[i]) if i < len(disc) and not rng else "") for i in range(3)]
        for v in self.d:
            ttk.Entry(df, textvariable=v, width=10).pack(side="left", padx=2)
        if self.var.type == "numeric":
            ttk.Radiobutton(fr, text="Range plus one optional discrete missing value", value="range",
                            variable=self.mode).pack(anchor="w")
            rf = ttk.Frame(fr)
            rf.pack(anchor="w", padx=20)
            self.lo = tk.StringVar(value=self._t(rng[0]["lo"]) if rng else "")
            self.hi = tk.StringVar(value=self._t(rng[0]["hi"]) if rng else "")
            self.one = tk.StringVar(value=self._t(disc[0]) if rng and disc else "")
            for lab, v in [("Low:", self.lo), ("High:", self.hi), ("Discrete value:", self.one)]:
                ttk.Label(rf, text=lab).pack(side="left")
                ttk.Entry(rf, textvariable=v, width=8).pack(side="left", padx=(0, 6))
        bf = ttk.Frame(fr)
        bf.pack(anchor="e", pady=(8, 0))
        ttk.Button(bf, text="OK", command=self.ok).pack(side="left", padx=3)
        ttk.Button(bf, text="Cancel", command=self.destroy).pack(side="left", padx=3)

    @staticmethod
    def _t(x):
        return f"{x:g}" if isinstance(x, float) else str(x)

    def ok(self):
        conv = (lambda s: s) if self.var.type == "string" else float
        try:
            out = []
            if self.mode.get() == "discrete":
                out = [{"lo": conv(v.get().strip()), "hi": conv(v.get().strip())} for v in self.d if v.get().strip()]
            elif self.mode.get() == "range":
                out = [{"lo": float(self.lo.get()), "hi": float(self.hi.get())}]
                if self.one.get().strip():
                    out.append({"lo": float(self.one.get()), "hi": float(self.one.get())})
        except ValueError:
            messagebox.showwarning("Missing Values", "Enter numbers for a numeric variable.", parent=self)
            return
        self.on_ok(out)
        self.destroy()


class TypeDialog(tk.Toplevel):
    def __init__(self, app, name, on_ok):
        super().__init__(app)
        self.title(f"Variable Type — {name}")
        self.transient(app)
        v = app.ds.vars[name]
        self.on_ok = on_ok
        fr = ttk.Frame(self, padding=10)
        fr.pack(fill="both", expand=True)
        self.t = tk.StringVar(value=v.type)
        for val, txt in [("numeric", "Numeric"), ("string", "String"), ("date", "Date (dd-mmm-yyyy)")]:
            ttk.Radiobutton(fr, text=txt, value=val, variable=self.t).pack(anchor="w")
        ttk.Label(fr, text="Converting a type changes the stored data; values that cannot be "
                           "converted become missing. Undo with Ctrl+Z.", foreground="#555",
                  wraplength=300).pack(anchor="w", pady=6)
        bf = ttk.Frame(fr)
        bf.pack(anchor="e")
        ttk.Button(bf, text="OK", command=lambda: (self.on_ok(self.t.get()), self.destroy())).pack(side="left", padx=3)
        ttk.Button(bf, text="Cancel", command=self.destroy).pack(side="left", padx=3)


class OptionsDialog(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.title("Options")
        self.transient(app)
        self.app = app
        fr = ttk.Frame(self, padding=12)
        fr.pack(fill="both", expand=True)
        lf = ttk.LabelFrame(fr, text="Output labels", padding=8)
        lf.pack(fill="x")
        self.vd = tk.StringVar(value=OPTIONS["var_display"])
        self.vl = tk.StringVar(value=OPTIONS["val_display"])
        ttk.Label(lf, text="Variables in item labels shown as:").grid(row=0, column=0, sticky="w")
        ttk.Combobox(lf, textvariable=self.vd, values=["labels", "names", "both"], state="readonly",
                     width=10).grid(row=0, column=1, padx=6)
        ttk.Label(lf, text="Variable values shown as:").grid(row=1, column=0, sticky="w")
        ttk.Combobox(lf, textvariable=self.vl, values=["labels", "values", "both"], state="readonly",
                     width=10).grid(row=1, column=1, padx=6)
        ttk.Label(fr, text="Applies to new output and to dialog variable lists.",
                  foreground="#555").pack(anchor="w", pady=6)
        bf = ttk.Frame(fr)
        bf.pack(anchor="e")
        ttk.Button(bf, text="OK", command=self.ok).pack(side="left", padx=3)
        ttk.Button(bf, text="Cancel", command=self.destroy).pack(side="left", padx=3)

    def ok(self):
        OPTIONS["var_display"], OPTIONS["val_display"] = self.vd.get(), self.vl.get()
        self.app.save_settings()
        self.destroy()


MEASURE_CHOICES = list(MEASURES)
