"""Main window: Data Editor (Data View + Variable View) and the analysis menus."""

import json
import math
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np
import pandas as pd

from . import dialogs as D
from . import dialogs2 as D2
from . import dialogs3 as D3
from . import dialogs4 as D4
from . import dialogs5 as D5
from . import dialogs6 as D6
from .data import MEASURES, OPEN_TYPES, OPTIONS, SAVE_TYPES, Dataset, Var
from .output import OutputDoc
from . import PROJECT_URL, __version__
from .platform_ui import ASSETS, IS_MAC, UI, accel_variants, system_description
from .outwin import OutputWindow, SyntaxWindow
from .syntax import Engine, q

PAGE = 500
# Per-user settings (recent files, display options) live outside the program folder, so that they
# never end up in a copy or repository of the code.
_CFG_DIR = Path(os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "SAVViewer"
SETTINGS = _CFG_DIR / "settings.json"
_OLD_SETTINGS = Path(__file__).resolve().parent.parent / "settings.json"  # pre-1.0 location, read once
VAR_COLS = ["Name", "Type", "Width", "Decimals", "Label", "Values", "Missing", "Measure"]


class App(tk.Tk):
    def __init__(self, path=None):
        super().__init__(className="SAVViewer")
        self.title("SAV Viewer")
        try:
            self._icon = tk.PhotoImage(file=str(ASSETS / "icon.png"))
            self.iconphoto(True, self._icon)
        except tk.TclError:
            pass
        self.geometry("1280x760")
        self.ds = Dataset()
        self.doc = OutputDoc()
        self.engine = Engine(lambda: self.ds, self.doc)
        self.engine.on_data_change = lambda: None
        self.engine.on_new_dataset = self._set_dataset
        self.doc.listeners.append(self._on_block)
        self.undo_stack = []
        self.dialog_memory = {}
        self.page = 0
        self.show_labels = tk.BooleanVar(value=False)
        self.outwin = None
        self.synwin = None
        self._editor = None
        self._new_output = False
        self.recent = []
        self._load_settings()
        self._style()
        self._menus()
        self._layout()
        self._bind_keys()
        self.protocol("WM_DELETE_WINDOW", self.quit_app)
        self.refresh_all()
        self._welcome_fr = None
        if path:
            self.after(60, lambda: self.open_data(path))
        else:
            self.show_welcome()

    # ================================================================ setup
    def _style(self):
        st = ttk.Style(self)
        try:
            st.theme_use("vista" if sys.platform == "win32" else ("aqua" if IS_MAC else "clam"))
        except tk.TclError:
            pass
        st.configure("Data.Treeview", rowheight=22, font=(UI, 9))
        st.configure("Data.Treeview.Heading", font=(UI, 9, "bold"))

    def _load_settings(self):
        try:
            src = SETTINGS if SETTINGS.exists() else _OLD_SETTINGS
            s = json.loads(src.read_text(encoding="utf-8"))
            OPTIONS.update(s.get("options", {}))
            self.recent = [p for p in s.get("recent", []) if Path(p).exists()][:8]
        except (OSError, ValueError):
            pass

    def save_settings(self):
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps({"options": OPTIONS, "recent": self.recent}, indent=1),
                                encoding="utf-8")
        except OSError:
            pass

    def _menus(self):
        mb = tk.Menu(self)
        A = self.add_menu

        self.file_menu = A(mb, "File", [
            ("New dataset", self.new_data, "Ctrl+N"),
            ("Open data…", self.open_dialog, "Ctrl+O"),
            ("Open syntax…", lambda: (self.show_syntax(), self.synwin.open())),
            None,
            ("Save", self.save, "Ctrl+S"),
            ("Save as…", self.save_as),
            None,
            ("Recent files", None),
            None,
            ("Exit", self.quit_app)])
        self.recent_menu = tk.Menu(self.file_menu, tearoff=0)
        self.file_menu.entryconfigure("Recent files", menu=self.recent_menu)
        self._fill_recent()

        A(mb, "Edit", [
            ("Undo", self.undo, "Ctrl+Z"),
            None,
            ("Insert variable", self.insert_variable),
            ("Insert case", self.insert_case),
            ("Delete selected case(s)", self.delete_cases),
            ("Delete selected variable(s) (Variable View)", self.delete_variables),
            None,
            ("Find…", self.find_dialog, "Ctrl+F"),
            ("Go to case…", self.goto_case_dialog, "Ctrl+G"),
            None,
            ("Options…", lambda: D.OptionsDialog(self))])

        vm = A(mb, "View", [
            ("Data View", lambda: self.nb.select(0)),
            ("Variable View", lambda: self.nb.select(1)),
            None])
        vm.add_checkbutton(label="Value labels", variable=self.show_labels, accelerator="Ctrl+L",
                           command=self.render_page)

        A(mb, "Data", [
            ("Define variable properties (Variable View)", lambda: self.nb.select(1)),
            None,
            ("Sort cases…", lambda: D.sort_cases(self)),
            ("Split file…", lambda: D.split_file(self)),
            ("Weight cases…", lambda: D.weight_cases(self)),
            ("Select cases…", lambda: D.SelectCasesDialog(self)),
            None,
            ("Go to case…", self.goto_case_dialog)])

        A(mb, "Transform", [
            ("Compute variable…", lambda: D.ComputeDialog(self)),
            None,
            ("Recode into same variables…", lambda: D.RecodeDialog(self, False)),
            ("Recode into different variables…", lambda: D.RecodeDialog(self, True)),
            ("Automatic recode…", lambda: D.autorecode(self)),
            ("Visual binning…", lambda: D.visual_binning(self)),
            ("Rank cases…", lambda: D2.rank_cases(self)),
            None,
            ("Replace missing values…", lambda: D2.replace_missing(self)),
            ("Optimal binning…", lambda: self._need_data(D6.optimal_binning)),
            ("Create time series…", lambda: D2.create_series(self)),
            None,
            ("Date and time wizard…", lambda: D.date_wizard(self))])

        am = tk.Menu(mb, tearoff=0)
        self.sub(am, "Power analysis", [("Means, proportions, correlation, ANOVA…", D2.power),
                                        ("Linear regression, exact binomial, related proportions…", D6.power_more)],
                 need_data=False)
        self.sub(am, "Descriptive statistics", [
            ("Frequencies…", D.frequencies), ("Descriptives…", D.descriptives),
            ("Explore…", D.explore), ("Crosstabs…", D.crosstabs), None,
            ("P-P plots…", D3.pp_plot), ("Q-Q plots…", D3.qq_plot), None,
            ("Ratio statistics…", D4.ratio)])
        self.sub(am, "Tables", [("Custom tables…", D5.custom_tables)])
        self.sub(am, "Compare means", [
            ("Means…", D.means), ("One-sample T test…", D.one_sample_t),
            ("Independent-samples T test…", D.indep_t), ("Paired-samples T test…", D.paired_t),
            ("One-way ANOVA…", D.oneway)])
        self.sub(am, "General linear model", [("Univariate (ANOVA / ANCOVA)…", D2.univariate),
                                              ("Multivariate (MANOVA)…", D3.multivariate),
                                              ("Repeated measures…", D3.repeated), None,
                                              ("Variance components…", D6.variance_components)])
        self.sub(am, "Generalized linear models", [("Generalized linear models (Poisson, negative binomial, gamma…)…",
                                                    D3.genlin)])
        self.sub(am, "Mixed models", [("Linear…", D3.mixed)])
        self.sub(am, "Correlate", [("Bivariate…", D.bivariate), ("Partial…", D2.partial_corr),
                                   ("Distances…", D6.distances), ("Distance correlation…", D6.distance_correlation)])
        self.sub(am, "Regression", [("Linear…", D.linear_regression),
                                    ("Curve estimation…", D2.curvefit),
                                    ("Binary logistic…", D.logistic),
                                    ("Multinomial logistic…", D3.multinomial),
                                    ("Ordinal…", D3.ordinal), ("Probit…", D4.probit), None,
                                    ("Weight estimation (WLS)…", D4.wls),
                                    ("Two-stage least squares…", D4.tsls),
                                    ("Quantile…", D4.quantile), ("Nonlinear…", D6.nonlinear), None,
                                    ("Mediation…", D5.mediation)])
        self.sub(am, "Loglinear", [("Model selection (hierarchical)…", D5.hiloglinear),
                                   ("General (Poisson)…", D5.genlog)])
        self.sub(am, "Classify", [("K-means cluster…", D2.kmeans), ("Hierarchical cluster…", D2.hcluster),
                                  ("Discriminant…", D2.discriminant)])
        self.sub(am, "Dimension reduction", [("Factor…", D2.factor), ("Correspondence analysis…", D5.correspondence)])
        self.sub(am, "Scale", [("Reliability analysis (alpha, ICC, Fleiss kappa)…", D2.reliability_full),
                               ("Weighted kappa…", D2.weighted_kappa)])
        self.sub(am, "Nonparametric tests", [
            ("Chi-square…", D.np_chisq), ("1-sample K-S (normality)…", D.np_ks),
            ("2 independent samples (Mann-Whitney)…", D.np_two_indep),
            ("K independent samples (Kruskal-Wallis)…", D.np_k_indep),
            ("2 related samples (Wilcoxon)…", D.np_two_related),
            ("K related samples (Friedman)…", D.np_k_related),
            None,
            ("Binomial…", D2.np_binomial), ("Runs…", D2.np_runs),
            ("2 related samples (Wilcoxon, sign, McNemar)…", D2.np_related_more),
            ("K related samples (Friedman, Kendall's W, Cochran's Q)…", D2.np_k_related_more),
            ("Median test (K independent samples)…", D2.np_median)])
        self.sub(am, "Forecasting", [("Autocorrelations…", D3.autocorrelations),
                                     ("Cross-correlations…", D3.cross_correlations),
                                     ("Seasonal decomposition…", D3.seasonal_decomposition),
                                     ("Exponential smoothing…", D3.exp_smoothing), ("ARIMA…", D3.arima), None,
                                     ("Spectral analysis…", D6.spectral)])
        self.sub(am, "Survival", [("Life tables…", D3.life_tables), ("Kaplan-Meier…", D2.km),
                                  ("Cox regression…", D2.coxreg)])
        self.sub(am, "Meta analysis", [("Continuous outcomes…", D5.meta_continuous),
                                       ("Binary outcomes…", D5.meta_binary), None,
                                       ("Meta-regression…", D5.meta_regression)])
        self.sub(am, "Multiple imputation", [("Impute missing data values…", D6.impute), None,
                                             ("Pool analyses over imputations (on)", D6.pool_on),
                                             ("Stop pooling (off)", D6.pool_off)])
        self.sub(am, "Quality control", [("Control charts…", D4.control_charts)])
        am.add_command(label="ROC curve…", command=lambda: self._need_data(D2.roc))
        am.add_command(label="ROC analysis (compare curves)…", command=lambda: self._need_data(D6.roc_analysis))
        am.add_command(label="Missing value analysis…", command=lambda: self._need_data(D4.missing_values))
        am.add_separator()
        am.add_command(label="Bootstrap (applies to the next procedure)…", command=lambda: self._need_data(D5.bootstrap))
        mb.add_cascade(label="Analyze", menu=am)

        gm = tk.Menu(mb, tearoff=0)
        gm.add_command(label="Chart Builder…", command=lambda: D.chart_builder(self))
        gm.add_separator()
        for t in ["Bar", "Clustered bar", "Line", "Pie", "Histogram", "Scatter", "Boxplot", "Error bar"]:
            gm.add_command(label=f"{t}…", command=lambda t=t: D.chart_builder(self, t))
        mb.add_cascade(label="Graphs", menu=gm)

        A(mb, "Window", [
            ("Output Viewer", self.show_output),
            ("Syntax Editor", self.show_syntax)])
        A(mb, "Help", [
            ("Getting started", self.show_welcome),
            ("Report a problem…", lambda: self.report_issue("bug")),
            ("Suggest an improvement…", lambda: self.report_issue("idea")),
            None,
            ("Supported syntax commands", lambda: (self.show_syntax(), self.synwin.show_help())),
            ("About", lambda: messagebox.showinfo(
                "About SAV Viewer",
                f"SAV Viewer {__version__} — a small local data editor and statistics tool.\n\n"
                "Reads .sav/.zsav/.por, Excel, CSV and Stata files. Built with Python, "
                "pandas, pyreadstat, SciPy and matplotlib. Licensed under the Apache License 2.0; "
                "provided as is, without warranty.", parent=self))])
        self.config(menu=mb)

    def add_menu(self, mb, label, items):
        m = tk.Menu(mb, tearoff=0)
        for it in items:
            if it is None:
                m.add_separator()
            elif it[1] is None:
                m.add_cascade(label=it[0])
            else:
                m.add_command(label=it[0], command=it[1], accelerator=it[2] if len(it) > 2 else "")
        mb.add_cascade(label=label, menu=m)
        return m

    def sub(self, parent, label, items, need_data=True):
        m = tk.Menu(parent, tearoff=0)
        for item in items:
            if item is None:
                m.add_separator()
                continue
            lab, fn = item
            m.add_command(label=lab, command=(lambda f=fn: self._need_data(f)) if need_data else (lambda f=fn: f(self)))
        parent.add_cascade(label=label, menu=m)

    def _need_data(self, fn):
        if not self.ds.names:
            messagebox.showinfo("No data", "Open a data file first (File > Open data).", parent=self)
            return
        fn(self)

    def _fill_recent(self):
        self.recent_menu.delete(0, "end")
        if not self.recent:
            self.recent_menu.add_command(label="(none)", state="disabled")
        for p in self.recent:
            self.recent_menu.add_command(label=p, command=lambda p=p: self.open_data(p))

    def _layout(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        # ----- Data View -----
        dv = ttk.Frame(self.nb)
        self.nb.add(dv, text="  Data View  ")
        bar = ttk.Frame(dv)
        bar.pack(fill="x", padx=4, pady=3)
        for txt, fn in [("⏮", lambda: self.goto_page(0)), ("◀", lambda: self.goto_page(self.page - 1))]:
            ttk.Button(bar, text=txt, width=3, command=fn).pack(side="left")
        self.page_lbl = ttk.Label(bar, text="", width=26, anchor="center")
        self.page_lbl.pack(side="left")
        for txt, fn in [("▶", lambda: self.goto_page(self.page + 1)), ("⏭", lambda: self.goto_page(10 ** 9))]:
            ttk.Button(bar, text=txt, width=3, command=fn).pack(side="left")
        ttk.Checkbutton(bar, text="Value labels", variable=self.show_labels,
                        command=self.render_page).pack(side="left", padx=12)
        ttk.Label(bar, text="Double-click a cell to edit • right-click a column heading for quick "
                            "analyses", foreground="#666").pack(side="left", padx=8)
        self.data_tree = self._tree(dv)
        self.data_tree.tag_configure("off", foreground="#A0A0A0")
        self.data_tree.bind("<Double-1>", self._data_dbl)
        self.data_tree.bind("<Button-3>", self._data_right)
        # ----- Variable View -----
        vv = ttk.Frame(self.nb)
        self.nb.add(vv, text="  Variable View  ")
        ttk.Label(vv, text="Double-click a cell to edit. Select rows and press Delete to remove variables.",
                  foreground="#666").pack(anchor="w", padx=6, pady=3)
        self.var_tree = self._tree(vv)
        self.var_tree["columns"] = VAR_COLS
        widths = [150, 80, 60, 70, 300, 260, 140, 90]
        for c, w in zip(VAR_COLS, widths):
            self.var_tree.heading(c, text=c)
            self.var_tree.column(c, width=w, stretch=c in ("Label", "Values"))
        self.var_tree.bind("<Double-1>", self._var_dbl)
        self.var_tree.bind("<Delete>", lambda e: self.delete_variables())
        # ----- status -----
        sf = ttk.Frame(self)
        sf.pack(fill="x", side="bottom")
        self.status = ttk.Label(sf, text="", anchor="w")
        self.status.pack(side="left", fill="x", expand=True, padx=4)
        self.status_r = ttk.Label(sf, text="", anchor="e")
        self.status_r.pack(side="right", padx=8)

    def _tree(self, parent):
        fr = ttk.Frame(parent)
        fr.pack(fill="both", expand=True)
        t = ttk.Treeview(fr, show="headings", selectmode="extended", style="Data.Treeview")
        ys = ttk.Scrollbar(fr, orient="vertical", command=t.yview)
        xs = ttk.Scrollbar(fr, orient="horizontal", command=t.xview)
        t.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        t.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        fr.rowconfigure(0, weight=1)
        fr.columnconfigure(0, weight=1)
        return t

    def _bind_keys(self):
        for seq, fn in [("<Control-o>", self.open_dialog), ("<Control-s>", self.save),
                        ("<Control-n>", self.new_data), ("<Control-z>", self.undo),
                        ("<Control-f>", self.find_dialog), ("<Control-g>", self.goto_case_dialog)]:
            for s_ in accel_variants(seq):
                self.bind(s_, lambda e, f=fn: f())
        for s_ in accel_variants("<Control-l>"):
            self.bind(s_, lambda e: (self.show_labels.set(not self.show_labels.get()), self.render_page()))

    # ================================================================ file
    def _confirm_discard(self):
        if self.ds.dirty and self.ds.names:
            r = messagebox.askyesnocancel("Unsaved changes", "Save changes to the current data first?",
                                          parent=self)
            if r is None:
                return False
            if r:
                return self.save()
        return True

    def new_data(self):
        if self._confirm_discard():
            self._set_dataset(Dataset())
            self.hide_welcome()

    # ================================================================ welcome page
    def show_welcome(self):
        """Start page with plain first steps, shown until data is opened (Help > Getting started)."""
        self.hide_welcome()
        bg, blue, grey = "#FFFFFF", "#1F4FA8", "#5F6368"
        fr = tk.Frame(self, bg=bg)
        fr.place(x=0, y=0, relwidth=1, relheight=1)
        self._welcome_fr = fr
        inner = tk.Frame(fr, bg=bg)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        icon = getattr(self, "_icon", None)
        if icon is not None:
            self._welcome_logo = icon.subsample(6)
            tk.Label(inner, image=self._welcome_logo, bg=bg).pack()
        tk.Label(inner, text="Welcome to SAV Viewer", font=(UI, 20, "bold"), fg=blue, bg=bg).pack(pady=(6, 2))
        tk.Label(inner, text="Open, edit and analyse data files. Everything stays on this computer.",
                 font=(UI, 11), fg=grey, bg=bg).pack(pady=(0, 10))
        st = ttk.Style(self)
        st.configure("Welcome.TButton", font=(UI, 12), padding=(18, 5))
        has_data = bool(self.ds.names)
        choices = [("Open a data file…", ".sav, .zsav, .por, Excel, CSV or Stata", self.open_dialog),
                   ("Try it with sample data", "A made-up study of 210 people to explore", self.open_sample),
                   ("Back to my data" if has_data else "Start with an empty sheet",
                    "Close this page" if has_data else "Type in your own data", self.hide_welcome)]
        for i, (title, sub, fn) in enumerate(choices):
            b = ttk.Button(inner, text=title, style="Welcome.TButton", width=26, command=fn)
            b.pack(pady=(2, 0))
            if i == 0:
                b.focus_set()
            tk.Label(inner, text=sub, font=(UI, 9), fg=grey, bg=bg).pack(pady=(0, 4))
        recent = [r for r in self.recent if Path(r).exists()][:3]
        if recent:
            tk.Label(inner, text="Recent files", font=(UI, 10, "bold"), bg=bg).pack(pady=(6, 0))
            for r in recent:
                lk = tk.Label(inner, text=Path(r).name, font=(UI, 10, "underline"), fg=blue, bg=bg,
                              cursor="hand2")
                lk.pack()
                lk.bind("<Button-1>", lambda e, r=r: self.open_data(r))
        steps = tk.Frame(inner, bg=bg)
        steps.pack(pady=(16, 0))
        for n, txt in enumerate(["Open your data", "Choose an analysis from the\nAnalyze or Graphs menu",
                                 "Results appear in the Output window;\nexport them to Word, Excel or PDF"], 1):
            cell = tk.Frame(steps, bg=bg)
            cell.pack(side="left", padx=14, anchor="n")
            tk.Label(cell, text=str(n), font=(UI, 14, "bold"), fg="#FFFFFF", bg=blue, width=2).pack()
            tk.Label(cell, text=txt, font=(UI, 9), fg=grey, bg=bg, justify="center").pack(pady=(4, 0))
        self.bind("<Escape>", lambda e: self.hide_welcome())

    def report_issue(self, kind):
        """Open the project's problem / suggestion form in the web browser, with the version and
        computer type filled in. Nothing about the data or files is sent."""
        import urllib.parse
        import webbrowser
        bug = kind == "bug"
        title = "Report a problem" if bug else "Suggest an improvement"
        msg = ("This opens a form on the SAV Viewer project page in your web browser "
               "(a free GitHub account is needed to send it).\n\n"
               + ("Say what you did, what you expected and what happened. " if bug else "")
               + "Please do not include confidential or personal data. If a file is needed, "
               "use a small made-up example or the built-in sample data.")
        if not messagebox.askokcancel(title, msg, parent=self):
            return
        q = urllib.parse.urlencode({"template": "bug_report.yml" if bug else "feedback.yml",
                                    "version": __version__, "os": system_description()})
        url = f"{PROJECT_URL}/issues/new?{q}"
        if not webbrowser.open(url):
            messagebox.showinfo(title, f"Open this address in your web browser:\n\n{url}", parent=self)

    def hide_welcome(self):
        if getattr(self, "_welcome_fr", None) is not None:
            self._welcome_fr.destroy()
            self._welcome_fr = None
            self.unbind("<Escape>")

    def open_sample(self):
        """Open the built-in synthetic dataset. It is not tied to a file, so Save asks where to keep it."""
        import tempfile

        from .sample import write_sample
        p = Path(tempfile.gettempdir()) / "Sample data.sav"
        try:
            write_sample(p)
        except Exception as e:  # e.g. temp folder not writable
            messagebox.showerror("Sample data", str(e), parent=self)
            return
        self.open_data(p)
        if self.ds.source == p:
            self.ds.path = None
            self.recent = [r for r in self.recent if r != str(p)]
            self._fill_recent()
            self.save_settings()

    def open_dialog(self):
        p = filedialog.askopenfilename(parent=self, title="Open data", filetypes=OPEN_TYPES)
        if p:
            self.open_data(p)

    def open_data(self, path):
        if not self._confirm_discard():
            return
        path = Path(path)
        sheet = 0
        if path.suffix.lower() in (".xlsx", ".xls", ".xlsm"):
            try:
                sheets = pd.ExcelFile(path).sheet_names
            except Exception as e:  # unreadable workbook
                messagebox.showerror("Open failed", str(e), parent=self)
                return
            if len(sheets) > 1:
                sheet = self._choose("Excel sheet", "Read which worksheet?", sheets)
                if sheet is None:
                    return
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            ds = Dataset.open(path, sheet)
        except Exception as e:  # show any read error to the user
            messagebox.showerror("Could not open file", f"{path}\n\n{e}", parent=self)
            return
        finally:
            self.config(cursor="")
        self._set_dataset(ds)
        b = self.doc.new_block("Open Data", f"GET FILE={q(str(path))}.")
        b.text("Log", f"{path.name}: {len(ds.df):,} cases, {len(ds.names)} variables.")
        self.doc.notify(b)
        p = str(path)
        self.recent = [p] + [r for r in self.recent if r != p][:7]
        self._fill_recent()
        self.save_settings()

    def _choose(self, title, prompt, values):
        w = tk.Toplevel(self)
        w.title(title)
        w.transient(self)
        ttk.Label(w, text=prompt).pack(padx=12, pady=(10, 4))
        v = tk.StringVar(value=values[0])
        ttk.Combobox(w, textvariable=v, values=values, state="readonly").pack(padx=12)
        res = {"v": None}
        ttk.Button(w, text="OK", command=lambda: (res.update(v=v.get()), w.destroy())).pack(pady=10)
        w.grab_set()
        self.wait_window(w)
        return res["v"]

    def _set_dataset(self, ds):
        self.ds = ds
        self.undo_stack.clear()
        self.page = 0
        self.refresh_all()
        if ds.names:
            self.hide_welcome()

    def save(self):
        if not self.ds.names:
            return True
        if self.ds.path and self.ds.path.suffix.lower() in (".sav", ".zsav"):
            return self._write(self.ds.path)
        return self.save_as()

    def save_as(self):
        if not self.ds.names:
            return False
        init = (self.ds.source.stem if getattr(self.ds, "source", None) else "untitled") + ".sav"
        p = filedialog.asksaveasfilename(parent=self, defaultextension=".sav", filetypes=SAVE_TYPES,
                                         initialfile=init)
        return self._write(Path(p)) if p else False

    def _write(self, p):
        try:
            self.ds.save(p)
        except Exception as e:  # report write errors
            messagebox.showerror("Save failed", str(e), parent=self)
            return False
        if p.suffix.lower() in (".sav", ".zsav"):
            self.ds.source = p
        self.refresh_status()
        self.status.config(text=f"Saved {p}")
        return True

    def quit_app(self):
        if self._confirm_discard():
            self.save_settings()
            self.destroy()

    # ================================================================ syntax / output
    def run_syntax(self, text):
        snap = self.ds.snapshot()
        version = self.ds.version
        start = len(self.doc.blocks)
        self.config(cursor="watch")
        self.update_idletasks()
        try:
            errors = self.engine.run(text)
        finally:
            self.config(cursor="")
        if self.ds.version != version:
            self.undo_stack.append(snap)
            del self.undo_stack[:-15]
        new = self.doc.blocks[start:]
        if any(it.kind in ("table", "chart", "error") for b in new for it in b.items):
            self.show_output()
        self.refresh_all()
        return errors

    def paste_syntax(self, text):
        self.show_syntax()
        self.synwin.append(text)

    def _on_block(self, block):
        if self.outwin is not None:
            self.outwin.add_block(block)

    def show_output(self):
        if self.outwin is None or not self.outwin.winfo_exists():
            self.outwin = OutputWindow(self)
        self.outwin.deiconify()
        self.outwin.lift()

    def show_syntax(self):
        if self.synwin is None or not self.synwin.winfo_exists():
            self.synwin = SyntaxWindow(self)
        self.synwin.deiconify()
        self.synwin.lift()
        self.synwin.text.focus_set()

    def lift_main(self):
        self.deiconify()
        self.lift()

    # ================================================================ undo
    def push_undo(self):
        self.undo_stack.append(self.ds.snapshot())
        del self.undo_stack[:-15]

    def undo(self):
        if not self.undo_stack:
            self.status.config(text="Nothing to undo.")
            return
        self.ds.restore(self.undo_stack.pop())
        self.refresh_all()
        self.status.config(text="Undone.")

    def mark_changed(self):
        self.ds.dirty = True
        self.ds.version += 1

    # ================================================================ rendering
    def refresh_all(self):
        self._setup_columns()
        self.render_page()
        self.render_variables()
        self.refresh_status()

    def refresh_status(self):
        ds = self.ds
        name = ds.path.name if ds.path else (ds.source.name if getattr(ds, "source", None) else "Untitled")
        self.title(f"SAV Viewer — {name}{' *' if ds.dirty else ''}")
        bits = []
        if ds.filter_var:
            bits.append(f"Filter on ({ds.filter_var}: {int(ds.active_mask().sum()):,} selected)")
        if ds.split:
            bits.append(f"Split by {', '.join(ds.split)}")
        if ds.weight_var:
            bits.append(f"Weight on ({ds.weight_var})")
        bits.append(f"{len(ds.df):,} cases × {len(ds.names)} variables")
        self.status_r.config(text="   |   ".join(bits))
        if not ds.names:
            self.status.config(text="File > Open data (Ctrl+O), or Edit > Insert variable to start a new dataset.")
        elif not self.status.cget("text").startswith("Saved"):
            self.status.config(text=str(ds.source) if getattr(ds, "source", None) else "")

    def _setup_columns(self):
        t = self.data_tree
        t.delete(*t.get_children())
        cols = ["#"] + self.ds.names
        t["columns"] = [f"c{i}" for i in range(len(cols))]
        for i, name in enumerate(cols):
            t.heading(f"c{i}", text=name)
            v = self.ds.vars.get(name)
            w = 56 if i == 0 else max(70, min(200, 8 * max(len(name), v.width if v else 6) + 16))
            t.column(f"c{i}", width=w, minwidth=40, stretch=False,
                     anchor="e" if (i == 0 or (v and v.type != "string")) else "w")

    def n_pages(self):
        return max(1, math.ceil(len(self.ds.df) / PAGE))

    def goto_page(self, p):
        self.page = max(0, min(p, self.n_pages() - 1))
        self.render_page()

    def _cell(self, col, val):
        if val is None or (not isinstance(val, str) and pd.isna(val)):
            return ""
        if self.show_labels.get():
            lab = self.ds.vars[col].values.get(float(val) if isinstance(val, (int, float, np.number)) else val)
            if lab is not None:
                return str(lab)
        return self.ds.format_value(col, val)

    def render_page(self):
        self._close_editor()
        t = self.data_tree
        t.delete(*t.get_children())
        df = self.ds.df
        if df.empty and not len(df.columns):
            self.page_lbl.config(text="no data")
            return
        start = self.page * PAGE
        end = min(start + PAGE, len(df))
        active = self.ds.active_mask().to_numpy() if self.ds.filter_var else None
        cols = list(df.columns)
        sub = df.iloc[start:end]
        for pos, row in enumerate(sub.itertuples(index=False, name=None), start=start):
            off = active is not None and not active[pos]
            vals = [f"{'⊘ ' if off else ''}{pos + 1}"] + [self._cell(c, v) for c, v in zip(cols, row)]
            t.insert("", "end", iid=str(pos), values=vals, tags=("off",) if off else ())
        self.page_lbl.config(text=f"cases {start + 1:,}–{end:,} of {len(df):,}" if end else "no cases")

    def render_variables(self):
        t = self.var_tree
        t.delete(*t.get_children())
        for n in self.ds.names:
            v = self.ds.vars[n]
            vals = "; ".join(f"{k:g}={l}" if isinstance(k, float) else f"{k}={l}" for k, l in v.values.items())
            miss = ", ".join(self._fmt_m(r) for r in v.missing)
            t.insert("", "end", iid=n, values=[n, v.type.title(), v.width,
                                               "" if v.decimals is None else v.decimals, v.label,
                                               vals or "None", miss or "None", v.measure.title()])

    @staticmethod
    def _fmt_m(r):
        f = lambda x: f"{x:g}" if isinstance(x, float) else str(x)
        if r["lo"] == r["hi"]:
            return f(r["lo"])
        lo = "LO" if r["lo"] <= -1e299 else f(r["lo"])
        hi = "HI" if r["hi"] >= 1e299 else f(r["hi"])
        return f"{lo} – {hi}"

    # ================================================================ Data View editing
    def _close_editor(self):
        if self._editor is not None:
            self._editor.destroy()
            self._editor = None

    def _data_dbl(self, e):
        t = self.data_tree
        if t.identify_region(e.x, e.y) != "cell":
            return
        row, col = t.identify_row(e.y), t.identify_column(e.x)
        if row and col and col != "#1":
            self._edit_cell(row, int(col[1:]) - 1)

    def _edit_cell(self, iid, ci):
        self._close_editor()
        t = self.data_tree
        if ci < 1 or ci > len(self.ds.names) or not t.exists(iid):
            return
        col = self.ds.names[ci - 1]
        t.see(iid)
        self.update_idletasks()
        bbox = t.bbox(iid, f"#{ci + 1}")
        if not bbox:
            return
        pos = int(iid)
        cur = self._cell(col, self.ds.df.iat[pos, ci - 1])
        var = self.ds.vars[col]
        if self.show_labels.get() and var.values:
            ed = ttk.Combobox(t, values=[str(l) for l in var.values.values()])
        else:
            ed = ttk.Entry(t)
        ed.place(x=bbox[0], y=bbox[1], width=max(bbox[2], 90), height=bbox[3])
        ed.insert(0, cur)
        ed.select_range(0, "end")
        ed.focus_set()
        self._editor = ed

        def commit(move=None):
            text = ed.get()
            if text != cur:
                try:
                    val = self.ds.parse_value(col, text, use_labels=self.show_labels.get())
                except (ValueError, TypeError):
                    messagebox.showwarning("Invalid value", f"'{text}' is not valid for {col} "
                                           f"({var.type}).", parent=self)
                    ed.focus_set()
                    return
                self.push_undo()
                df = self.ds.df
                if var.type == "numeric":
                    df[col] = df[col].astype(float)
                df.iat[pos, ci - 1] = val
                self.mark_changed()
                t.set(iid, f"#{ci + 1}", self._cell(col, df.iat[pos, ci - 1]))
                self.refresh_status()
            self._close_editor()
            if move == "down" and pos + 1 < len(self.ds.df):
                nxt = str(pos + 1)
                if not t.exists(nxt):
                    self.goto_page(self.page + 1)
                self._edit_cell(nxt, ci)
            elif move == "right" and ci < len(self.ds.names):
                self._edit_cell(iid, ci + 1)

        ed.bind("<Return>", lambda e: commit("down"))
        ed.bind("<Tab>", lambda e: (commit("right"), "break")[1])
        ed.bind("<Escape>", lambda e: self._close_editor())
        ed.bind("<FocusOut>", lambda e: self.after(10, lambda: commit() if self._editor is ed else None))

    def _data_right(self, e):
        t = self.data_tree
        region = t.identify_region(e.x, e.y)
        col = t.identify_column(e.x)
        ci = int(col[1:]) - 1 if col else 0
        m = tk.Menu(self, tearoff=0)
        if region == "heading" and ci >= 1:
            name = self.ds.names[ci - 1]
            m.add_command(label=f"Sort ascending by {name}",
                          command=lambda: self.run_syntax(f"SORT CASES BY {name} (A)."))
            m.add_command(label=f"Sort descending by {name}",
                          command=lambda: self.run_syntax(f"SORT CASES BY {name} (D)."))
            m.add_separator()
            m.add_command(label="Frequencies", command=lambda: self.run_syntax(
                f"FREQUENCIES VARIABLES={name}."))
            if self.ds.vars[name].type == "numeric":
                m.add_command(label="Descriptive statistics", command=lambda: self.run_syntax(
                    f"DESCRIPTIVES VARIABLES={name} /STATISTICS=MEAN STDDEV MIN MAX SKEWNESS."))
                m.add_command(label="Histogram", command=lambda: self.run_syntax(
                    f"GRAPH /HISTOGRAM(NORMAL)={name}."))
            m.add_separator()
            m.add_command(label="Variable properties…", command=lambda: (
                self.nb.select(1), self.var_tree.selection_set(name), self.var_tree.see(name)))
        else:
            row = t.identify_row(e.y)
            if row and row not in t.selection():
                t.selection_set(row)
            m.add_command(label="Insert case here", command=lambda: self.insert_case(int(row) if row else None))
            m.add_command(label="Delete selected case(s)", command=self.delete_cases)
            m.add_separator()
            m.add_command(label="Copy selected rows", command=self.copy_rows)
        m.tk_popup(e.x_root, e.y_root)

    def copy_rows(self):
        sel = sorted(int(i) for i in self.data_tree.selection())
        if not sel:
            return
        sub = self.ds.df.iloc[sel]
        self.clipboard_clear()
        self.clipboard_append(sub.to_csv(sep="\t", index=False))

    def insert_case(self, at=None):
        if not self.ds.names:
            messagebox.showinfo("Insert case", "Define at least one variable first (Edit > Insert variable).",
                                parent=self)
            return
        self.push_undo()
        df = self.ds.df
        blank = pd.DataFrame([{c: ("" if self.ds.vars[c].type == "string" else np.nan) for c in df.columns}])
        if at is None:
            sel = self.data_tree.selection()
            at = int(sel[0]) if sel else len(df)
        self.ds.df = pd.concat([df.iloc[:at], blank.astype(df.dtypes.to_dict(), errors="ignore"),
                                df.iloc[at:]], ignore_index=True)
        self.mark_changed()
        self.goto_page(at // PAGE)
        self.refresh_status()
        if self.data_tree.exists(str(at)):
            self.data_tree.selection_set(str(at))
            self.data_tree.see(str(at))

    def delete_cases(self):
        sel = sorted(int(i) for i in self.data_tree.selection())
        if not sel:
            messagebox.showinfo("Delete cases", "Select one or more rows in Data View first.", parent=self)
            return
        if not messagebox.askyesno("Delete cases", f"Delete {len(sel)} case(s)? (Ctrl+Z to undo)", parent=self):
            return
        self.push_undo()
        self.ds.df = self.ds.df.drop(index=self.ds.df.index[sel]).reset_index(drop=True)
        self.mark_changed()
        self.render_page()
        self.refresh_status()

    def insert_variable(self):
        self.push_undo()
        i = 1
        while self.ds.find(f"VAR{i:05d}"):
            i += 1
        name = f"VAR{i:05d}"
        n = len(self.ds.df)
        if not self.ds.names:
            self.ds.df = pd.DataFrame({name: pd.Series(dtype=float)})
            self.ds.vars = {name: Var(name, "numeric", "F8.2")}
        else:
            self.ds.add_var(name, pd.Series(np.full(n, np.nan), index=self.ds.df.index),
                            Var(name, "numeric", "F8.2"))
        self.mark_changed()
        self.refresh_all()
        self.nb.select(1)
        self.var_tree.selection_set(name)
        self.var_tree.see(name)

    def delete_variables(self):
        sel = list(self.var_tree.selection())
        if not sel:
            messagebox.showinfo("Delete variables", "Select variables in Variable View first.", parent=self)
            return
        if not messagebox.askyesno("Delete variables", f"Delete {', '.join(sel)}? (Ctrl+Z to undo)", parent=self):
            return
        self.push_undo()
        for n in sel:
            self.ds.delete_var(n)
        self.mark_changed()
        self.refresh_all()

    # ================================================================ Variable View editing
    def _var_dbl(self, e):
        t = self.var_tree
        row, col = t.identify_row(e.y), t.identify_column(e.x)
        if not row or not col:
            return
        field = VAR_COLS[int(col[1:]) - 1]
        name = row
        v = self.ds.vars[name]

        def apply(fn):
            self.push_undo()
            try:
                fn()
            except ValueError as ex:
                self.undo_stack.pop()
                messagebox.showwarning("Variable View", str(ex), parent=self)
                return
            self.mark_changed()
            self.refresh_all()
            self.nb.select(1)

        if field == "Type":
            D.TypeDialog(self, name, lambda t_: apply(lambda: self.ds.set_type(name, t_)))
        elif field == "Values":
            D.ValueLabelsDialog(self, name, lambda labels: apply(lambda: setattr(v, "values", labels)))
        elif field == "Missing":
            D.MissingDialog(self, name, lambda miss: apply(lambda: setattr(v, "missing", miss)))
        elif field == "Measure":
            self._inline(row, col, v.measure, lambda s: apply(lambda: setattr(v, "measure", s.lower())),
                         choices=[m.title() for m in MEASURES])
        elif field == "Name":
            def rename(s):
                apply(lambda: self.ds.rename_var(name, s.strip()))
            self._inline(row, col, name, rename)
        elif field == "Label":
            self._inline(row, col, v.label, lambda s: apply(lambda: setattr(v, "label", s)))
        elif field == "Width":
            self._inline(row, col, str(v.width), lambda s: apply(lambda: v.set_format(width=int(s))))
        elif field == "Decimals":
            if v.type != "numeric":
                return
            self._inline(row, col, str(v.decimals or 0), lambda s: apply(lambda: v.set_format(decimals=int(s))))

    def _inline(self, row, col, cur, done, choices=None):
        t = self.var_tree
        bbox = t.bbox(row, col)
        if not bbox:
            return
        ed = ttk.Combobox(t, values=choices, state="readonly") if choices else ttk.Entry(t)
        ed.place(x=bbox[0], y=bbox[1], width=max(bbox[2], 100), height=bbox[3])
        if choices:
            ed.set(cur.title())
        else:
            ed.insert(0, cur)
            ed.select_range(0, "end")
        ed.focus_set()
        state = {"done": False}

        def ok(_e=None):
            if state["done"]:
                return
            state["done"] = True
            val = ed.get()
            ed.destroy()
            if val != cur and (val != cur.title() or not choices):
                done(val)

        ed.bind("<Return>", ok)
        ed.bind("<Escape>", lambda e: (state.update(done=True), ed.destroy()))
        ed.bind("<FocusOut>", ok)
        if choices:
            ed.bind("<<ComboboxSelected>>", ok)

    # ================================================================ find / go to
    def goto_case_dialog(self):
        if self.ds.df.empty:
            return
        n = simpledialog.askinteger("Go to case", f"Case number (1–{len(self.ds.df)}):", parent=self,
                                    minvalue=1, maxvalue=len(self.ds.df))
        if n:
            self.show_case(n - 1)

    def show_case(self, pos):
        self.nb.select(0)
        self.goto_page(pos // PAGE)
        iid = str(pos)
        if self.data_tree.exists(iid):
            self.data_tree.selection_set(iid)
            self.data_tree.see(iid)

    def find_dialog(self):
        if not self.ds.names:
            return
        w = tk.Toplevel(self)
        w.title("Find")
        w.transient(self)
        fr = ttk.Frame(w, padding=10)
        fr.pack()
        ttk.Label(fr, text="Variable:").grid(row=0, column=0, sticky="w")
        var = tk.StringVar(value=self.ds.names[0])
        ttk.Combobox(fr, textvariable=var, values=self.ds.names, state="readonly", width=30).grid(row=0, column=1)
        ttk.Label(fr, text="Find (value or label text):").grid(row=1, column=0, sticky="w")
        what = tk.StringVar()
        ent = ttk.Entry(fr, textvariable=what, width=32)
        ent.grid(row=1, column=1)
        ent.focus_set()
        msg = ttk.Label(fr, text="", foreground="#555")
        msg.grid(row=3, column=0, columnspan=2, sticky="w")
        state = {"from": -1}

        def nxt(_e=None):
            col, s = var.get(), what.get().strip().lower()
            if not s:
                return
            df = self.ds.df
            n = len(df)
            for k in range(1, n + 1):
                pos = (state["from"] + k) % n
                val = df.iat[pos, df.columns.get_loc(col)]
                txt = self.ds.format_value(col, val).lower()
                lab = str(self.ds.vars[col].values.get(val, "")).lower() if not isinstance(val, str) \
                    else str(self.ds.vars[col].values.get(val, "")).lower()
                if s == txt or s in lab or (isinstance(val, str) and s in val.lower()):
                    state["from"] = pos
                    self.show_case(pos)
                    msg.config(text=f"Found at case {pos + 1}.")
                    return
            msg.config(text="Not found.")

        ent.bind("<Return>", nxt)
        bf = ttk.Frame(fr)
        bf.grid(row=2, column=1, sticky="e", pady=6)
        ttk.Button(bf, text="Find next", command=nxt).pack(side="left", padx=3)
        ttk.Button(bf, text="Close", command=w.destroy).pack(side="left")


def _selftest():
    """Smoke test for packaged builds: `SAVViewer --selftest` exits 0 when the bundled libraries work
    (statistics, charts, .sav read/write, Word/Excel/PDF/HTML export and the Tk window)."""
    import tempfile
    import traceback

    from . import charts
    from .output import export_excel, export_html, export_pdf, export_word
    log = None
    if sys.stdout is None:  # windowed build: no console, so report to a log file instead
        log = open(Path(tempfile.gettempdir()) / "savviewer-selftest.log", "w", encoding="utf-8")
        sys.stdout = sys.stderr = log
    try:
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"x": rng.normal(size=60), "g": rng.integers(1, 3, 60).astype(float)})
        ds = Dataset(df, {c: Var(c, "numeric", "F8.2") for c in df})
        doc = OutputDoc()
        eng = Engine(lambda: ds, doc)
        eng.run("DESCRIPTIVES x.\nT-TEST GROUPS=g(1 2) /VARIABLES=x.\nEXAMINE VARIABLES=x /PLOT HISTOGRAM.\n"
                "REGRESSION /DEPENDENT x /METHOD=ENTER g.")
        errs = [it.text for bl in doc.blocks for it in bl.items if it.kind == "error"]
        if errs:
            raise RuntimeError(errs)
        for bl in doc.blocks:
            for it in bl.items:
                if it.kind == "chart":
                    charts.render(it.spec)
        with tempfile.TemporaryDirectory() as td:
            sav = Path(td) / "t.sav"
            ds.save(sav)
            back = Dataset.open(sav)
            assert len(back.df) == 60, "round trip"
            for fn, ext in ((export_word, "docx"), (export_excel, "xlsx"), (export_pdf, "pdf"), (export_html, "html")):
                fn(doc, Path(td) / f"out.{ext}")
        app = App()
        app.update()
        app.destroy()
        print("selftest ok")
        return 0
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1
    finally:
        if log:
            log.close()


def main():
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    # macOS may pass a '-psn_...' process serial number; ignore any option-like argument
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    app = App(args[0] if args else None)
    if IS_MAC:
        # Finder sends double-clicked / dropped documents as an Apple Event, not as argv
        app.createcommand("::tk::mac::OpenDocument", lambda *paths: paths and app.open_data(paths[0]))
    app.mainloop()
