"""Main window: Data Editor (Data View + Variable View) and the analysis menus."""

import json
import os
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter import font as tkfont

import numpy as np
import pandas as pd

from . import charts
from . import dialogs as D
from . import dialogs2 as D2
from . import dialogs3 as D3
from . import dialogs4 as D4
from . import dialogs5 as D5
from . import dialogs6 as D6
from .data import OPEN_TYPES, OPTIONS, SAVE_TYPES, Dataset, Var
from .dataview import DataModel, VarModel, confirm_list
from .grid import Grid
from .output import OutputDoc
from . import PROJECT_URL, __version__
from .platform_ui import ASSETS, IS_MAC, UI, accel_variants, enable_high_dpi, system_description, ui_scale
from .outwin import OutputWindow, SyntaxWindow
from .syntax import Engine, Stopped, q

# Per-user settings (recent files, display options) live outside the program folder, so that they
# never end up in a copy or repository of the code.
_CFG_DIR = Path(os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "SAVViewer"
SETTINGS = _CFG_DIR / "settings.json"
_OLD_SETTINGS = Path(__file__).resolve().parent.parent / "settings.json"  # pre-1.0 location, read once


class App(tk.Tk):
    def __init__(self, path=None):
        super().__init__(className="SAVViewer")
        self.title("SAV Viewer")
        try:
            self._icon = tk.PhotoImage(file=str(ASSETS / "icon.png"))
            self.iconphoto(True, self._icon)
        except tk.TclError:
            pass
        k = ui_scale(self)
        self.geometry(f"{min(int(1280 * k), int(self.winfo_screenwidth() * .95))}x"
                      f"{min(int(760 * k), int(self.winfo_screenheight() * .85))}")
        self.ds = Dataset()
        self.doc = OutputDoc()
        self.engine = Engine(lambda: self.ds, self.doc)
        self.engine.on_data_change = lambda: None
        self.engine.tick = self._working
        self._work = None
        self.engine.on_new_dataset = self._set_dataset
        self.doc.listeners.append(self._on_block)
        self.undo_stack = []
        self.dialog_memory = {}
        self.show_labels = tk.BooleanVar(value=False)
        self.outwin = None
        self.synwin = None
        self._error_win = None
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
        st.configure("Treeview", rowheight=tkfont.nametofont("TkDefaultFont").metrics("linespace") + 6)

    def _load_settings(self):
        try:
            src = SETTINGS if SETTINGS.exists() else _OLD_SETTINGS
            s = json.loads(src.read_text(encoding="utf-8"))
            OPTIONS.update(s.get("options", {}))
            charts.STYLE.update({k: v for k, v in s.get("charts", {}).items() if k in charts.STYLE_KEYS})
            self.recent = [p for p in s.get("recent", []) if Path(p).exists()][:8]
        except (OSError, ValueError):
            pass

    def save_settings(self):
        try:
            SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps({"options": OPTIONS, "recent": self.recent, "charts": charts.STYLE}, indent=1),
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
            ("Cut", lambda: self.current_grid().cut(), "Ctrl+X"),
            ("Copy", lambda: self.current_grid().copy(), "Ctrl+C"),
            ("Copy with variable names", lambda: self.data_grid.copy(heading=True)),
            ("Paste", lambda: self.current_grid().paste(), "Ctrl+V"),
            None,
            ("Insert variable", self.insert_variable),
            ("Insert case", self.insert_case),
            ("Delete selected case(s)", self.delete_cases),
            ("Delete selected variable(s)", self.delete_variables),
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
            ("Sort cases…", lambda: self._need_data(D.sort_cases)),
            ("Split file…", lambda: self._need_data(D.split_file)),
            ("Weight cases…", lambda: self._need_data(D.weight_cases)),
            ("Select cases…", lambda: self._need_data(D.SelectCasesDialog)),
            None,
            ("Go to case…", self.goto_case_dialog)])

        A(mb, "Transform", [
            ("Compute variable…", lambda: self._need_data(D.ComputeDialog)),
            None,
            ("Recode into same variables…", lambda: self._need_data(lambda a: D.RecodeDialog(a, False))),
            ("Recode into different variables…", lambda: self._need_data(lambda a: D.RecodeDialog(a, True))),
            ("Automatic recode…", lambda: self._need_data(D.autorecode)),
            ("Visual binning…", lambda: self._need_data(D.visual_binning)),
            ("Rank cases…", lambda: self._need_data(D2.rank_cases)),
            None,
            ("Replace missing values…", lambda: self._need_data(D2.replace_missing)),
            ("Optimal binning…", lambda: self._need_data(D6.optimal_binning)),
            ("Create time series…", lambda: self._need_data(D2.create_series)),
            None,
            ("Date and time wizard…", lambda: self._need_data(D.date_wizard))])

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
        gm.add_command(label="Chart Builder…", command=lambda: self._need_data(D.chart_builder))
        gm.add_separator()
        for t in ["Bar", "Clustered bar", "Line", "Pie", "Histogram", "Scatter", "Boxplot", "Error bar"]:
            gm.add_command(label=f"{t}…", command=lambda t=t: self._need_data(lambda a: D.chart_builder(a, t)))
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
                m.add_command(label=it[0], command=self._after_edit(it[1]), accelerator=it[2] if len(it) > 2 else "")
        mb.add_cascade(label=label, menu=m)
        return m

    def sub(self, parent, label, items, need_data=True):
        m = tk.Menu(parent, tearoff=0)
        for item in items:
            if item is None:
                m.add_separator()
                continue
            lab, fn = item
            run = (lambda f=fn: self._need_data(f)) if need_data else (lambda f=fn: f(self))
            m.add_command(label=lab, command=self._after_edit(run))
        parent.add_cascade(label=label, menu=m)

    def finish_edits(self):
        """Store a cell that is still being typed in. False if the entry was not accepted."""
        return all(g.finish_edit(refocus=False) for g in (self.data_grid, self.var_grid))

    def _after_edit(self, fn):
        return lambda: fn() if self.finish_edits() else None

    def _need_data(self, fn):
        if not self.finish_edits():
            return
        if not self.ds.names or not len(self.ds.df):
            messagebox.showinfo("No data yet", "Type some data into the cells, paste it from a spreadsheet, or open "
                                "a file (File > Open data).", parent=self)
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
        self.cell_name = ttk.Label(bar, width=24, anchor="w", relief="groove", padding=(5, 2))
        self.cell_name.pack(side="left")
        ttk.Checkbutton(bar, text="Value labels", variable=self.show_labels,
                        command=self.render_page).pack(side="right", padx=8)
        self.cell_value = ttk.Label(bar, anchor="w", relief="groove", padding=(5, 2))
        self.cell_value.pack(side="left", fill="x", expand=True, padx=(4, 8))
        self.data_grid = Grid(dv, DataModel(self))
        self.data_grid.pack(fill="both", expand=True)
        # ----- Variable View -----
        vv = ttk.Frame(self.nb)
        self.nb.add(vv, text="  Variable View  ")
        ttk.Label(vv, text="One row per variable. Type a name in an empty row to add one; double-click a cell to "
                  "change it.", foreground="#666").pack(anchor="w", padx=6, pady=5)
        self.var_grid = Grid(vv, VarModel(self))
        self.var_grid.pack(fill="both", expand=True)
        self.nb.bind("<<NotebookTabChanged>>", self._tab_changed)
        self.data_grid.on_touch = self.var_grid.on_touch = self.hide_welcome
        # ----- status -----
        sf = ttk.Frame(self)
        sf.pack(fill="x", side="bottom")
        self.status = ttk.Label(sf, text="", anchor="w")
        self.status.pack(side="left", fill="x", expand=True, padx=4)
        self.status_r = ttk.Label(sf, text="", anchor="e")
        self.status_r.pack(side="right", padx=8)

    def current_grid(self):
        return self.var_grid if self.nb.index("current") == 1 else self.data_grid

    def _tab_changed(self, _e=None):
        if self.finish_edits():
            self.current_grid().cv.focus_set()
        else:  # an entry was not accepted: go back to it
            self.nb.select(0 if self.data_grid._ed is not None else 1)

    def show_cell_info(self):
        """Cell reference and full content of the cursor cell, above the Data View."""
        if not hasattr(self, "data_grid"):
            return
        (r, c), ds, g = self.data_grid.cur, self.ds, self.data_grid
        name = ds.names[c] if c < len(ds.names) else ""
        r0, r1, c0, c1 = g.selection()
        size = f"  ({r1 - r0 + 1:,} × {c1 - c0 + 1:,})" if (r0, c0) != (r1, c1) else ""
        self.cell_name.config(text=f"{r + 1:,} : {name}{size}" if name else f"{r + 1:,} :{size}")
        text = ""
        if name and r < len(ds.df):
            val = ds.df.iat[r, c]
            text = ds.full_text(name, val)
            lab = ds.value_label(name, val, "labels") if ds.vars[name].values else None
            if lab and str(lab) != text:
                text = f"{text}   ({lab})"
        self.cell_value.config(text=" ".join(text.split())[:300])

    def _bind_keys(self):
        for seq, fn in [("<Control-o>", self.open_dialog), ("<Control-s>", self.save),
                        ("<Control-n>", self.new_data), ("<Control-z>", self.undo),
                        ("<Control-f>", self.find_dialog), ("<Control-g>", self.goto_case_dialog)]:
            for s_ in accel_variants(seq):
                self.bind(s_, lambda e, f=self._after_edit(fn): f())
        for s_ in accel_variants("<Control-l>"):
            self.bind(s_, lambda e: (self.show_labels.set(not self.show_labels.get()), self.render_page()))

    def report_callback_exception(self, exc, val, tb):
        """An unexpected error in any window. The installed program has no console, so without this the
        error would be invisible and the program would just seem to ignore the click."""
        import traceback
        text = "".join(traceback.format_exception(exc, val, tb))
        if sys.stderr is not None:
            sys.stderr.write(text)
        try:
            self.config(cursor="")
            if self._error_win is not None and self._error_win.winfo_exists():
                return
            self._error_win = w = tk.Toplevel(self)
            w.title("Something went wrong")
            w.transient(self)
            fr = ttk.Frame(w, padding=14)
            fr.pack(fill="both", expand=True)
            ttk.Label(fr, text="Something went wrong", font=(UI, 12, "bold")).pack(anchor="w")
            ttk.Label(fr, justify="left", wraplength=560, text="SAV Viewer could not finish that step. Your data is "
                      "still open; it is a good idea to save a copy now (File > Save as).\n\nPlease report it so it can "
                      "be fixed. The details below may help; check that they contain nothing confidential before "
                      "you paste them into the report.").pack(anchor="w", pady=(4, 8))
            box = tk.Text(fr, width=86, height=10, wrap="none", font=("TkFixedFont",))
            details = f"SAV Viewer {__version__}, {system_description()}\n\n{text}"
            box.insert("1.0", details)
            box.see("end")
            box.config(state="disabled")
            box.pack(fill="both", expand=True)
            bf = ttk.Frame(fr)
            bf.pack(anchor="e", pady=(10, 0))
            ttk.Button(bf, text="Copy details", command=lambda: (self.clipboard_clear(),
                                                                 self.clipboard_append(details))).pack(side="left", padx=3)
            ttk.Button(bf, text="Report a problem…", command=lambda: self.report_issue("bug")).pack(side="left", padx=3)
            ttk.Button(bf, text="Close", command=w.destroy).pack(side="left", padx=3)
        except tk.TclError:  # the program is closing
            pass

    # ================================================================ file
    def _confirm_discard(self):
        if not self.finish_edits():
            return False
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
        """Card with plain first steps on top of the empty sheet (Help > Getting started). Clicking or
        typing in the sheet closes it."""
        self.hide_welcome()
        bg, blue, grey = "#FFFFFF", "#1F4FA8", "#5F6368"
        fr = tk.Frame(self, bg=bg, highlightthickness=1, highlightbackground="#9DB2D3")
        fr.place(relx=0.5, rely=0.52, anchor="center")
        self._welcome_fr = fr
        x = tk.Label(fr, text="✕", font=(UI, 12), fg=grey, bg=bg, cursor="hand2", padx=10, pady=4)
        x.place(relx=1, y=0, anchor="ne")
        x.bind("<Button-1>", lambda e: self.hide_welcome())
        inner = tk.Frame(fr, bg=bg)
        inner.pack(padx=44, pady=(18, 20))
        icon = getattr(self, "_icon", None)
        if icon is not None:
            self._welcome_logo = icon.subsample(8)
            tk.Label(inner, image=self._welcome_logo, bg=bg).pack()
        tk.Label(inner, text="Welcome to SAV Viewer", font=(UI, 17, "bold"), fg=blue, bg=bg).pack(pady=(4, 0))
        tk.Label(inner, text="Open, edit and analyse data files. Everything stays on this computer.",
                 font=(UI, 10), fg=grey, bg=bg).pack(pady=(0, 10))
        st = ttk.Style(self)
        st.configure("Welcome.TButton", font=(UI, 11), padding=(16, 4))
        has_data = bool(self.ds.names)
        choices = [("Open a data file…", ".sav, .zsav, .por, Excel, CSV or Stata", self.open_dialog),
                   ("Try it with sample data", "A made-up study of 210 people to explore", self.open_sample),
                   ("Back to my data" if has_data else "Start with an empty sheet", "Close this card" if has_data else
                    "Type in the cells, or paste from a spreadsheet", self.hide_welcome)]
        for title, sub, fn in choices:
            ttk.Button(inner, text=title, style="Welcome.TButton", width=26, command=fn).pack(pady=(2, 0))
            tk.Label(inner, text=sub, font=(UI, 9), fg=grey, bg=bg).pack(pady=(0, 4))
        recent = [r for r in self.recent if Path(r).exists()][:3]
        if recent:
            tk.Label(inner, text="Recent files", font=(UI, 10, "bold"), bg=bg).pack(pady=(4, 0))
            for r in recent:
                lk = tk.Label(inner, text=Path(r).name, font=(UI, 10, "underline"), fg=blue, bg=bg,
                              cursor="hand2")
                lk.pack()
                lk.bind("<Button-1>", lambda e, r=r: self.open_data(r))
        tk.Label(inner, text="Then choose an analysis from the Analyze or Graphs menu. Results appear in the\n"
                 "Output window, where you can export them to Word, Excel or PDF.", font=(UI, 9), fg=grey,
                 bg=bg).pack(pady=(10, 0))
        self.bind("<Escape>", lambda e: self.hide_welcome())
        self.data_grid.cv.focus_set()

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
            self.current_grid().cv.focus_set()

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
        self.data_grid.refresh(reset=True)
        self.var_grid.refresh(reset=True)
        self.nb.select(0)
        self.refresh_all()
        if ds.names:
            self.hide_welcome()

    def save(self):
        if not self.finish_edits():
            return False
        if not self.ds.names:
            return True
        if self.ds.path and self.ds.path.suffix.lower() in (".sav", ".zsav"):
            return self._write(self.ds.path)
        return self.save_as()

    def save_as(self):
        if not self.finish_edits():
            return False
        if not self.ds.names:
            messagebox.showinfo("Save", "There is no data to save yet.", parent=self)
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
        if not self.finish_edits():
            return 1
        snap = self.ds.snapshot()
        version = self.ds.version
        start = len(self.doc.blocks)
        self.config(cursor="watch")
        self.update_idletasks()
        self._work = {"start": time.monotonic(), "last": 0.0, "win": None, "stop": False}
        try:
            errors = self.engine.run(text)
        except Exception:
            self.refresh_all()
            raise
        finally:
            win, self._work = self._work["win"], None
            if win is not None and win.winfo_exists():
                win.grab_release()
                win.destroy()
            self.config(cursor="")
        if self.ds.version != version:
            self.undo_stack.append(snap)
            del self.undo_stack[:-15]
        new = self.doc.blocks[start:]
        if any(it.kind != "text" or it.title != "Log" for b in new for it in b.items):
            self.show_output()
        self.refresh_all()
        return errors

    def _working(self):
        """Keeps the window alive during a long computation and offers a Stop button after 3 seconds."""
        w, now = self._work, time.monotonic()
        if w is None or now - w["last"] < 0.1 or now - w["start"] < 3:
            return
        w["last"] = now
        if w["win"] is None:
            def stop():
                w["stop"] = True
                button.config(text="Stopping…", state="disabled")
            w["win"] = win = tk.Toplevel(self)
            win.title("Working…")
            win.transient(self)
            win.resizable(False, False)
            fr = ttk.Frame(win, padding=16)
            fr.pack()
            w["label"] = ttk.Label(fr, width=44)
            w["label"].pack(anchor="w", pady=(0, 10))
            button = ttk.Button(fr, text="Stop", command=stop)
            button.pack(anchor="e")
            win.protocol("WM_DELETE_WINDOW", stop)
            win.bind("<Escape>", lambda e: stop())
            win.geometry(f"+{self.winfo_rootx() + self.winfo_width() // 3}+{self.winfo_rooty() + self.winfo_height() // 3}")
            win.update_idletasks()
            try:
                win.grab_set()      # nothing else can be changed while the analysis is running
            except tk.TclError:
                pass
        w["label"].config(text=f"This analysis takes a while ({now - w['start']:.0f} seconds so far).")
        self.update()
        if w["stop"]:
            raise Stopped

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

    def roll_back(self):
        """Take back a step that failed half-way."""
        dirty = self.ds.dirty
        self.ds.restore(self.undo_stack.pop())
        self.ds.dirty = dirty

    def data_changed(self):
        self.mark_changed()
        self.refresh_all()

    # ================================================================ rendering
    def refresh_all(self):
        self.data_grid.refresh()
        self.var_grid.refresh()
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
            self.status.config(text="Click a cell and type, paste from a spreadsheet (Ctrl+V), or open a file (Ctrl+O).")
        elif not self.status.cget("text").startswith("Saved"):
            self.status.config(text=str(ds.source) if getattr(ds, "source", None) else "")

    def cell_text(self, col, val):
        if val is None or (not isinstance(val, str) and pd.isna(val)):
            return ""
        if self.show_labels.get():
            lab = self.ds.vars[col].values.get(float(val) if isinstance(val, (int, float, np.number)) else val)
            if lab is not None:
                return str(lab)
        return self.ds.format_value(col, val)

    def render_page(self):
        """Redraw the Data View, e.g. after switching value labels on or off."""
        self.finish_edits()
        self.data_grid.refresh()

    # ================================================================ cases and variables
    def insert_case(self, at=None):
        """Blank case above the cursor (after the last case if the cursor is below the data)."""
        n = len(self.ds.df)
        at = min(self.data_grid.selection()[0] if at is None else at, n)
        self.push_undo()
        if not self.ds.names:
            self.ds.new_var()
        self.ds.insert_rows(at)
        self.data_changed()
        self.nb.select(0)
        self.data_grid.select(at, self.data_grid.cur[1])

    def delete_cases(self):
        rows = self.data_grid.rows_selected() if self.nb.index("current") == 0 else []
        if not rows:
            messagebox.showinfo("Delete cases", "Select one or more cases in the Data View first (click the row "
                                "numbers).", parent=self)
            return
        what = f"case {rows[0] + 1:,}" if len(rows) == 1 else f"{len(rows):,} cases ({rows[0] + 1:,}–{rows[-1] + 1:,})"
        if not messagebox.askyesno("Delete cases", f"Delete {what}? (Ctrl+Z to undo)", parent=self):
            return
        self.push_undo()
        self.ds.df = self.ds.df.drop(index=self.ds.df.index[rows]).reset_index(drop=True)
        self.data_changed()
        self.data_grid.select(rows[0], self.data_grid.cur[1])

    def insert_variable(self):
        """New empty variable before the cursor (after the last one if the cursor is past the data)."""
        g = self.current_grid()
        at = min(g.selection()[0 if g is self.var_grid else 2], len(self.ds.names))
        self.push_undo()
        name = self.ds.new_var(at=at)
        self.data_changed()
        g.select(at, 0) if g is self.var_grid else g.select(g.cur[0], at)
        self.status.config(text=f"Added {name}. Rename it in the Variable View.")

    def delete_variables(self):
        g = self.current_grid()
        picked = g.rows_selected() if g is self.var_grid else g.cols_selected()
        names = [self.ds.names[i] for i in picked]
        if not names:
            messagebox.showinfo("Delete variables", "Select one or more variables first (click the column headings, "
                                "or the row numbers in the Variable View).", parent=self)
            return
        if not messagebox.askyesno("Delete variables", f"Delete {confirm_list(names)}? (Ctrl+Z to undo)", parent=self):
            return
        self.push_undo()
        for n in names:
            self.ds.delete_var(n)
        self.data_changed()
        g.select(picked[0], 0) if g is self.var_grid else g.select(g.cur[0], picked[0])

    def show_variable(self, i):
        self.nb.select(1)
        self.var_grid.select(i, 0)

    def rename_dialog(self, name):
        new = simpledialog.askstring("Rename variable", f"New name for {name}:", initialvalue=name, parent=self)
        if new is None or not new.strip() or new.strip() == name:
            return
        self.var_grid.model.commit(self.ds.names.index(name), 0, new)

    # ================================================================ find / go to
    def goto_case_dialog(self):
        if self.ds.df.empty:
            return
        n = simpledialog.askinteger("Go to case", f"Case number (1–{len(self.ds.df)}):", parent=self,
                                    minvalue=1, maxvalue=len(self.ds.df))
        if n:
            self.show_case(n - 1)

    def show_case(self, pos, col=None):
        self.nb.select(0)
        self.data_grid.select(pos, self.data_grid.cur[1] if col is None else col)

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
                    self.show_case(pos, df.columns.get_loc(col))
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

    from .chartview import ChartEditor, ChartView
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
        app.data_grid.model.commit(0, 0, "5")
        app.data_grid.model.commit(1, 1, "text")
        app.update()
        assert app.ds.df.shape == (2, 2) and app.data_grid.cv.find_all(), "data grid"
        view = ChartView(tk.Toplevel(app), {"type": "bar", "cats": ["One", "Two"], "series": [("a", [1, 2]), ("b", [3, 1])], "title": "Test"})
        view.pack()
        app.update()
        view.toggle("a")
        view.widget.event_generate("<Motion>", x=view.photo.width() // 2, y=view.photo.height() // 2)
        ChartEditor(app, view.spec, lambda: None).update()
        assert view.photo.width() > 300 and view.spec["hidden"] == ["a"], "chart window"
        assert not charts.failures, f"charts: {charts.failures}"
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
    enable_high_dpi()
    app = App(args[0] if args else None)
    if IS_MAC:
        # Finder sends double-clicked / dropped documents as an Apple Event, not as argv
        app.createcommand("::tk::mac::OpenDocument", lambda *paths: paths and app.open_data(paths[0]))
    app.mainloop()
