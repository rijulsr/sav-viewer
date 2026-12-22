"""Output Viewer (outline + tables + charts, pivot/edit, export) and Syntax Editor."""

import copy
import re
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from tkinter import font as tkfont

from . import output
from .chartview import ChartEditor, ChartView
from .platform_ui import MONO, UI, accel_variants, bind_right_click, bind_wheel, ui_scale
from .syntax import split_commands

BG = "white"


class OutputWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.doc = app.doc
        self.title("Output — SAV Viewer")
        self.px = ui_scale(self)      # pixel sizes below are for a screen at 100 %
        self.geometry(f"{min(int(1100 * self.px), self.winfo_screenwidth() - 40)}x"
                      f"{min(int(760 * self.px), self.winfo_screenheight() - 90)}")
        self.protocol("WM_DELETE_WINDOW", self.withdraw)
        self.show_log = tk.BooleanVar(value=True)
        self.widget_of = {}       # outline node -> widget
        self.node_of_item = {}    # id(item) -> outline node
        self._build()
        for b in self.doc.blocks:
            self.add_block(b, scroll=False)

    # ---------------- layout ----------------
    def _build(self):
        mb = tk.Menu(self)
        fm = tk.Menu(mb, tearoff=0)
        for label, fn in [("Export to HTML…", "html"), ("Export to Word (.docx)…", "docx"),
                          ("Export to Excel (.xlsx)…", "xlsx"), ("Export to PDF…", "pdf"),
                          ("Export to Text…", "txt")]:
            fm.add_command(label=label, command=lambda k=fn: self.export(k))
        fm.add_separator()
        fm.add_command(label="Close", command=self.withdraw)
        mb.add_cascade(label="File", menu=fm)
        em = tk.Menu(mb, tearoff=0)
        em.add_command(label="Clear all output", command=self.clear)
        mb.add_cascade(label="Edit", menu=em)
        vm = tk.Menu(mb, tearoff=0)
        vm.add_checkbutton(label="Show commands (log) in output", variable=self.show_log,
                           command=self.rebuild)
        vm.add_command(label="Expand outline", command=lambda: self._outline_open(True))
        vm.add_command(label="Collapse outline", command=lambda: self._outline_open(False))
        mb.add_cascade(label="View", menu=vm)
        wm = tk.Menu(mb, tearoff=0)
        wm.add_command(label="Data Editor", command=self.app.lift_main)
        wm.add_command(label="Syntax Editor", command=self.app.show_syntax)
        mb.add_cascade(label="Window", menu=wm)
        self.config(menu=mb)

        pw = ttk.PanedWindow(self, orient="horizontal")
        pw.pack(fill="both", expand=True)
        left = ttk.Frame(pw)
        self.outline = ttk.Treeview(left, show="tree", selectmode="browse")
        osb = ttk.Scrollbar(left, command=self.outline.yview)
        self.outline.configure(yscrollcommand=osb.set)
        self.outline.pack(side="left", fill="both", expand=True)
        osb.pack(side="right", fill="y")
        self.outline.bind("<<TreeviewSelect>>", self._goto)
        self.outline.bind("<Delete>", lambda e: self._delete_selected())
        pw.add(left, weight=1)

        right = ttk.Frame(pw)
        self.canvas = tk.Canvas(right, bg=BG, highlightthickness=0)
        vsb = ttk.Scrollbar(right, orient="vertical", command=self.canvas.yview)
        hsb = ttk.Scrollbar(right, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        hsb.grid(row=1, column=0, sticky="ew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        self.inner = tk.Frame(self.canvas, bg=BG)
        self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        pw.add(right, weight=5)
        bind_wheel(self, self._wheel)

        self.cell_font = tkfont.Font(self, family=UI, size=9)
        self.head_font = tkfont.Font(self, family=UI, size=9, weight="bold")
        st = ttk.Style(self)
        st.configure("Out.Treeview", font=(UI, 9), rowheight=self.cell_font.metrics("linespace") + 5)
        st.configure("Out.Treeview.Heading", font=(UI, 9, "bold"))

    def _wheel(self, n, horizontal, e):
        if str(e.widget).startswith(str(self.outline)):
            return
        (self.canvas.xview_scroll if horizontal else self.canvas.yview_scroll)(n * 3, "units")
        return "break"

    def _outline_open(self, flag):
        for n in self.outline.get_children():
            self.outline.item(n, open=flag)

    # ---------------- rendering ----------------
    def rebuild(self):
        for w in self.inner.winfo_children():
            w.destroy()
        self.outline.delete(*self.outline.get_children())
        self.widget_of.clear()
        self.node_of_item.clear()
        for b in self.doc.blocks:
            self.add_block(b, scroll=False)

    def clear(self):
        if messagebox.askyesno("Clear output", "Delete all output?", parent=self):
            self.doc.clear()
            self.rebuild()

    def add_block(self, block, scroll=True):
        head = tk.Label(self.inner, text=block.name, font=(UI, 13, "bold"), bg=BG,
                        fg="#1F3B63", anchor="w")
        head.pack(fill="x", padx=14, pady=(16, 2))
        node = self.outline.insert("", "end", text=block.name, open=True)
        self.widget_of[node] = head
        if self.show_log.get() and block.syntax:
            tk.Label(self.inner, text=block.syntax, font=(MONO, 9), fg="#6A6A6A", bg=BG,
                     justify="left", anchor="w", wraplength=int(950 * self.px)).pack(fill="x", padx=18)
        for it in block.items:
            fr = tk.Frame(self.inner, bg=BG)
            fr.pack(fill="x", padx=18, pady=(8, 4), anchor="w")
            self._fill(fr, it, block)
            child = self.outline.insert(node, "end", text=it.title or it.kind.title())
            self.widget_of[child] = fr
            self.node_of_item[id(it)] = child
        if scroll:
            self.update_idletasks()
            self._scroll_to(head)

    def _fill(self, fr, it, block):
        for w in fr.winfo_children():
            w.destroy()
        if it.kind == "table":
            self._fill_table(fr, it, block)
        elif it.kind == "chart":
            self._fill_chart(fr, it, block)
        else:
            color = "#B00020" if it.kind == "error" else "#333"
            if it.kind not in ("text",) or it.title not in ("Log",):
                tk.Label(fr, text=it.title, font=(UI, 10, "bold"), bg=BG, fg=color,
                         anchor="w").pack(anchor="w")
            tk.Label(fr, text=it.text, font=(UI, 9), bg=BG, fg=color, justify="left",
                     anchor="w", wraplength=int(900 * self.px)).pack(anchor="w")

    def _fill_table(self, fr, it, block):
        title = tk.Label(fr, text=it.title, font=(UI, 10, "bold"), bg=BG, anchor="w")
        title.pack(anchor="w")
        rows = it.visible_rows()
        ncol = max([len(it.columns)] + [len(r) for r in rows]) if (rows or it.columns) else 1
        cols = [f"c{j}" for j in range(ncol)]
        holder = tk.Frame(fr, bg=BG)
        holder.pack(anchor="w")
        height = max(1, min(len(rows), 45))
        tv = ttk.Treeview(holder, columns=cols, show="headings", height=height,
                          style="Out.Treeview", selectmode="extended")
        for j, c in enumerate(cols):
            head = str(it.columns[j]) if j < len(it.columns) else ""
            longest = sorted({str(r[j]) for r in rows if j < len(r)}, key=len)[-4:]
            width = max([self.head_font.measure(head)] + [self.cell_font.measure(x) for x in longest]) + int(18 * self.px)
            tv.heading(c, text=head, anchor="w" if j < it.stub else "e")
            tv.column(c, width=min(width, int(420 * self.px)), minwidth=30, stretch=False,
                      anchor="w" if j < it.stub else "e")
        for r in rows:
            vals = [str(x) for x in r] + [""] * (ncol - len(r))
            tv.insert("", "end", values=vals)
        tv.pack(side="left")
        if len(rows) > 45:
            sb = ttk.Scrollbar(holder, command=tv.yview)
            tv.configure(yscrollcommand=sb.set)
            sb.pack(side="left", fill="y")
        for fn in it.footnotes:
            tk.Label(fr, text=fn, font=(UI, 8), fg="#555", bg=BG, anchor="w",
                     justify="left", wraplength=int(900 * self.px)).pack(anchor="w")
        menu = tk.Menu(self, tearoff=0)
        menu.add_command(label="Transpose rows and columns",
                         command=lambda: (it.transpose(), self._fill(fr, it, block)))
        menu.add_command(label="Hide selected rows",
                         command=lambda: self._hide_rows(tv, it, fr, block))
        menu.add_command(label="Show all rows",
                         command=lambda: (it.hidden_rows.clear(), self._fill(fr, it, block)))
        menu.add_command(label="Decimal places…", command=lambda: self._decimals(it, fr, block))
        menu.add_command(label="Edit title…", command=lambda: self._retitle(it, fr, block))
        menu.add_separator()
        menu.add_command(label="Copy table (paste into Excel/Word)", command=lambda: self._copy(it))
        menu.add_command(label="Delete table", command=lambda: self._delete_item(it, fr, block))
        for w in (tv, title):
            bind_right_click(w, lambda e: menu.tk_popup(e.x_root, e.y_root))
        tv.bind("<Double-1>", lambda e: self._edit_cell(e, tv, it, fr, block))

    def _hide_rows(self, tv, it, fr, block):
        visible = [i for i in range(len(it.rows)) if i not in it.hidden_rows]
        for iid in tv.selection():
            it.hidden_rows.add(visible[tv.index(iid)])
        self._fill(fr, it, block)

    def _decimals(self, it, fr, block):
        d = simpledialog.askinteger("Decimal places", "Show numbers with how many decimals?",
                                    parent=self, minvalue=0, maxvalue=10, initialvalue=3)
        if d is not None:
            it.set_decimals(d)
            self._fill(fr, it, block)

    def _retitle(self, it, fr, block):
        t = simpledialog.askstring("Edit title", "Table title:", initialvalue=it.title, parent=self)
        if t is not None:
            it.title = t
            self._fill(fr, it, block)
            node = self.node_of_item.get(id(it))
            if node:
                self.outline.item(node, text=t)

    def _edit_cell(self, e, tv, it, fr, block):
        row, col = tv.identify_row(e.y), tv.identify_column(e.x)
        if not row or not col:
            return
        j = int(col[1:]) - 1
        visible = [i for i in range(len(it.rows)) if i not in it.hidden_rows]
        i = visible[tv.index(row)]
        cur = it.rows[i][j] if j < len(it.rows[i]) else ""
        new = simpledialog.askstring("Edit cell", "Cell text:", initialvalue=str(cur), parent=self)
        if new is not None:
            while len(it.rows[i]) <= j:
                it.rows[i].append("")
            it.rows[i][j] = new
            self._fill(fr, it, block)

    def _copy(self, it):
        lines = ["\t".join(map(str, it.columns))] + ["\t".join(map(str, r)) for r in it.visible_rows()]
        self.clipboard_clear()
        self.clipboard_append(it.title + "\n" + "\n".join(lines))

    def _fill_chart(self, fr, it, block):
        if not hasattr(it, "original"):
            it.original = copy.deepcopy(it.spec)
        view = ChartView(fr, it.spec, on_change=lambda: self._retitle_node(it), on_case=lambda case: self._show_case(it, case),
                         on_edit=lambda part=None: self._edit_chart(it, view, part),
                         commands=[("Delete chart", lambda: self._delete_item(it, fr, block))])
        view.pack(anchor="w", fill="x")

    def _edit_chart(self, it, view, part=None):
        def done():
            if view.winfo_exists():
                view.redraw()
                self._retitle_node(it)
            else:                           # the output was drawn again in the meantime
                self.rebuild()
        self.editor = ChartEditor(self, it.spec, done, it.original, part)

    def _show_case(self, it, case):
        """From a point in a chart to its row in the data."""
        ds, version = it.data
        if ds() is not self.app.ds:
            messagebox.showinfo("Go to case", "This chart was made from other data than the data that are open now.", parent=self)
            return
        if version != ds().version:
            if case > len(ds().df):
                messagebox.showinfo("Go to case", f"There is no case {case} any more: the data have changed since this chart was made.",
                                    parent=self)
                return
            if not messagebox.askokcancel("Go to case", "The data have changed since this chart was made, so another case may now be "
                                          f"number {case}. Go there anyway?", parent=self):
                return
        self.app.lift_main()
        self.app.show_case(case - 1)

    def _retitle_node(self, it):
        it.title = it.spec.get("title") or it.title
        node = self.node_of_item.get(id(it))
        if node:
            self.outline.item(node, text=it.title)

    def _delete_item(self, it, fr, block):
        if it in block.items:
            block.items.remove(it)
        node = self.node_of_item.pop(id(it), None)
        if node:
            self.outline.delete(node)
            self.widget_of.pop(node, None)
        fr.destroy()

    def _delete_selected(self):
        sel = self.outline.selection()
        if not sel:
            return
        node = sel[0]
        parent = self.outline.parent(node)
        if parent == "":
            idx = self.outline.index(node)
            block = self.doc.blocks[idx]
            if messagebox.askyesno("Delete", f"Delete '{block.name}' output?", parent=self):
                self.doc.blocks.remove(block)
                self.rebuild()

    # ---------------- navigation ----------------
    def _goto(self, _e=None):
        sel = self.outline.selection()
        if sel and sel[0] in self.widget_of:
            self._scroll_to(self.widget_of[sel[0]])

    def _scroll_to(self, w):
        self.update_idletasks()
        total = max(1, self.inner.winfo_height())
        self.canvas.yview_moveto(max(0, w.winfo_y() - 6) / total)

    # ---------------- export ----------------
    def export(self, kind):
        if not self.doc.blocks:
            messagebox.showinfo("Export", "There is no output to export.", parent=self)
            return
        types = {"html": ("HTML", "*.html"), "docx": ("Word document", "*.docx"),
                 "xlsx": ("Excel workbook", "*.xlsx"), "pdf": ("PDF", "*.pdf"),
                 "txt": ("Text", "*.txt")}
        p = filedialog.asksaveasfilename(parent=self, defaultextension="." + kind,
                                         filetypes=[types[kind]], initialfile=f"output.{kind}")
        if not p:
            return
        self.config(cursor="watch")
        self.update()
        try:
            {"html": lambda: output.export_html(self.doc, p, self.show_log.get()),
             "docx": lambda: output.export_word(self.doc, p),
             "xlsx": lambda: output.export_excel(self.doc, p),
             "pdf": lambda: output.export_pdf(self.doc, p),
             "txt": lambda: output.export_text(self.doc, p, self.show_log.get())}[kind]()
        except Exception as e:  # report any export problem to the user
            messagebox.showerror("Export failed", str(e), parent=self)
            return
        finally:
            self.config(cursor="")
        messagebox.showinfo("Exported", f"Output saved to\n{p}", parent=self)


# ============================================================== syntax editor
COMMAND_WORDS = ["FREQUENCIES", "DESCRIPTIVES", "EXAMINE", "CROSSTABS", "MEANS", "T-TEST",
                 "ONEWAY", "CORRELATIONS", "NONPAR CORR", "REGRESSION", "LOGISTIC REGRESSION",
                 "RELIABILITY", "NPAR TESTS", "GRAPH", "COMPUTE", "IF", "RECODE", "AUTORECODE",
                 "SORT CASES", "WEIGHT", "SPLIT FILE", "RANK", "RMV", "CREATE", "ROC", "KM", "COXREG", "PARTIAL CORR", "WEIGHTED KAPPA", "FACTOR", "UNIANOVA", "GLM", "QUICK CLUSTER", "CLUSTER", "DISCRIMINANT", "CURVEFIT", "POWER", "SURVIVAL", "PPLOT", "PLUM", "NOMREG", "GENLIN", "MIXED", "ACF", "PACF", "CCF", "SEASON", "EXSMOOTH", "ARIMA", "MVA", "PROBIT", "WLS", "2SLS", "QUANTILE REGRESSION", "RATIO STATISTICS", "SPCHART", "BOOTSTRAP", "META", "MEDIATE", "HILOGLINEAR", "GENLOG", "CORRESPONDENCE", "CTABLES", "NLR", "CNLR", "SPECTRA", "PROXIMITIES", "OPTIMAL BINNING", "DCOR", "VARCOMP", "MULTIPLE IMPUTATION", "MIPOOL", "ROC ANALYSIS", "SELECT IF", "FILTER", "SAMPLE", "VARIABLE LABELS",
                 "VALUE LABELS", "ADD VALUE LABELS", "MISSING VALUES", "VARIABLE LEVEL",
                 "FORMATS", "DELETE VARIABLES", "RENAME VARIABLES", "GET FILE", "SAVE OUTFILE",
                 "EXECUTE", "TITLE", "USE"]

HELP_TEXT = """Supported commands (end each with a period):

Data:  GET FILE='path'.  SAVE OUTFILE='path'.
       COMPUTE x = expression.   IF (condition) x = expression.
       RECODE v (1 THRU 3=1) (ELSE=0) [INTO newv].   AUTORECODE VARIABLES=s /INTO n.
       SORT CASES BY a (A) b (D).   WEIGHT BY v.   WEIGHT OFF.   SPLIT FILE LAYERED|SEPARATE BY v.  SPLIT FILE OFF.
       SELECT IF (condition).   FILTER BY v.   FILTER OFF.   SAMPLE .10.  SAMPLE 50 FROM 200.
       VARIABLE LABELS v 'label'.   VALUE LABELS v 1 'a' 2 'b'.   MISSING VALUES v (9, 99).
       VARIABLE LEVEL v (NOMINAL|ORDINAL|SCALE).   FORMATS v (F8.2).
       DELETE VARIABLES v.   RENAME VARIABLES (old=new).
       RANK VARIABLES=x (A) BY g /RANK /NTILES(4) /NORMAL /PERCENT /TIES=MEAN /FRACTION=BLOM
       RMV new=SMEAN(x) /new2=LINT(x) /new3=MEAN(x,2) /new4=MEDIAN(x,2) /new5=TREND(x)
       CREATE new=DIFF(x,1) /new2=LAG(x,1) /new3=LEAD(x,1) /new4=CSUM(x) /new5=MA(x,3) /new6=PMA(x,3)
Analysis:
       FREQUENCIES VARIABLES=v /STATISTICS=ALL /PERCENTILES=25 75 /BARCHART /PIECHART /HISTOGRAM NORMAL
       DESCRIPTIVES VARIABLES=v /STATISTICS=MEAN STDDEV MIN MAX /SAVE
       EXAMINE VARIABLES=y BY g /PLOT BOXPLOT HISTOGRAM NPPLOT
       CROSSTABS /TABLES=r BY c /CELLS=COUNT ROW COLUMN EXPECTED /BARCHART
                 /STATISTICS=CHISQ PHI CC CORR GAMMA BTAU CTAU D ETA KAPPA RISK MCNEMAR
       MEANS TABLES=y BY g /CELLS=MEAN COUNT STDDEV /STATISTICS=ANOVA
       T-TEST TESTVAL=0 /VARIABLES=y      T-TEST GROUPS=g(1 2) /VARIABLES=y
       T-TEST PAIRS=a WITH b (PAIRED)
       ONEWAY y BY g /STATISTICS DESCRIPTIVES HOMOGENEITY WELCH /POSTHOC=TUKEY BONFERRONI /PLOT MEANS
       CORRELATIONS /VARIABLES=a b c      NONPAR CORR /VARIABLES=a b /PRINT=SPEARMAN|KENDALL|BOTH
       REGRESSION /DEPENDENT=y /METHOD=ENTER x1 x2 /STATISTICS COLLIN /RESIDUALS HISTOGRAM(ZRESID) DURBIN
                  /SCATTERPLOT=(*ZRESID,*ZPRED) /SAVE PRED ZRESID
       LOGISTIC REGRESSION VARIABLES y /METHOD=ENTER x1 x2 /CATEGORICAL=x2 /PRINT=GOODFIT CI(95)
       RELIABILITY /VARIABLES=i1 i2 i3 /ICC=MODEL(MIXED|RANDOM|ONEWAY) TYPE(CONSISTENCY|ABSOLUTE) CIN=95
                   /STATISTICS=FLEISS      WEIGHTED KAPPA VARIABLES=r1 r2 /CRITERIA=WEIGHTING(LINEAR|QUADRATIC)
       PARTIAL CORR /VARIABLES=a b BY c /STATISTICS=CORR DESCRIPTIVES /SIGNIFICANCE=TWOTAIL
       UNIANOVA y BY f1 f2 WITH cov /PRINT=DESCRIPTIVE ETASQ HOMOGENEITY PARAMETER /EMMEANS=TABLES(f1)
                /DESIGN=f1 f2 f1*f2 cov        (GLM with one dependent is the same)
       GLM y1 y2 y3 BY f WITH cov /PRINT=DESCRIPTIVE ETASQ HOMOGENEITY      (MANOVA: Pillai, Wilks, Hotelling, Roy)
       GLM t1 t2 t3 BY g /WSFACTOR=time 3 Polynomial /PRINT=ETASQ     (repeated measures, Mauchly, GG/HF)
       MIXED y BY f WITH x /FIXED=f x f*x /RANDOM=INTERCEPT x | SUBJECT(id) COVTYPE(VC|ID|UN|DIAG)
             /REPEATED=time | SUBJECT(id) COVTYPE(DIAG|ID|CS|AR1|UN) /METHOD=REML|ML /PRINT=SOLUTION
       GENLIN y BY f WITH x /MODEL f x DISTRIBUTION=POISSON|NEGBIN|GAMMA|IGAUSS|BINOMIAL|NORMAL LINK=LOG|LOGIT|...
              NEGBIN(MLE) /CRITERIA SCALE=MLE|PEARSON|DEVIANCE /PRINT FIT SOLUTION /SAVE MEANPRED PEARSONRESID
       PLUM y BY f WITH x /LINK=LOGIT|PROBIT|CLOGLOG|NLOGLOG|CAUCHIT /PRINT=FIT PARAMETER SUMMARY TPARALLEL
       NOMREG y (BASE=LAST|FIRST) BY f WITH x /PRINT=PARAMETER SUMMARY LRT FIT CLASSTABLE
       PPLOT /VARIABLES=x /TYPE=Q-Q|P-P /DIST=NORMAL|EXPONENTIAL|UNIFORM|LNORMAL /FRACTION=BLOM
       CURVEFIT /VARIABLES=y WITH x /MODEL=LINEAR QUADRATIC CUBIC LOGARITHMIC INVERSE POWER COMPOUND S GROWTH EXPONENTIAL
       FACTOR /VARIABLES=a b c /EXTRACTION=PC|PAF /ROTATION=VARIMAX|NOROTATE /CRITERIA=MINEIGEN(1)|FACTORS(2)
              /PRINT=INITIAL KMO UNIVARIATE CORRELATION /PLOT=EIGEN /SAVE=REG(ALL)
       QUICK CLUSTER a b /CRITERIA=CLUSTER(3) MXITER(10) /METHOD=KMEANS(NOUPDATE) /PRINT=INITIAL ANOVA /SAVE=CLUSTER DISTANCE
       CLUSTER a b /METHOD=BAVERAGE|SINGLE|COMPLETE|WARD /MEASURE=SEUCLID|EUCLID /PRINT=SCHEDULE CLUSTER(3)
               /PLOT=DENDROGRAM /SAVE=CLUSTER(3) /ID=name
       DISCRIMINANT /GROUPS=g(1 3) /VARIABLES=a b /STATISTICS=MEAN STDDEV UNIVF BOXM COEFF RAW TABLE /SAVE=CLASS SCORES PROBS
       ROC test BY state (1) /PLOT=CURVE(REFERENCE) /PRINT=SE COORDINATES /CRITERIA=TESTPOS(LARGE) CI(95)
       KM time BY g /STATUS=s(1) /STRATA=st /PRINT=TABLE MEAN /PLOT=SURVIVAL OMS HAZARD LOGSURV
          /TEST=LOGRANK BRESLOW TARONE /COMPARE=OVERALL|PAIRWISE POOLED
       COXREG time /STATUS=s(1) /METHOD=ENTER x1 g /CATEGORICAL=g /STRATA=st /PLOT=SURVIVAL HAZARD /PRINT=CI(95)
       SURVIVAL TABLES=time BY g(1 2) /INTERVAL=THRU 60 BY 12 /STATUS=s(1) /PRINT=TABLE /PLOTS(SURVIVAL HAZARD)=time
                /COMPARE=time BY g
       POWER MEANS INDEPENDENT|ONESAMPLE|RELATED /PARAMETERS TEST=NONDIRECTIONAL SIGNIFICANCE=0.05 POWER=0.8 MEAN=10 12 SD=4
       POWER ONEWAY ANOVA /PARAMETERS POWER=0.8 GROUP_MEANS=10 12 14 SD=5      (N=30 instead of POWER= gives power)
       POWER PEARSON ONESAMPLE /PARAMETERS POWER=0.8 NULL=0 CORR=0.3   POWER PROPORTIONS INDEPENDENT /PARAMETERS POWER=0.8 PROP=.3 .5
       NPAR TESTS /CHISQUARE=v /K-S(NORMAL)=y /M-W=y BY g(1 2) /K-W=y BY g(1 4) /WILCOXON=a WITH b (PAIRED) /FRIEDMAN=a b c
                  /BINOMIAL(.5)=v /RUNS(MEDIAN)=y /SIGN=a WITH b (PAIRED) /MCNEMAR=a WITH b (PAIRED)
                  /COCHRAN=a b c /KENDALL=a b c /MEDIAN=y BY g(1 3)
Missing data, special regression, quality:
       MVA VARIABLES=a b c /CATEGORICAL=g /TTEST(PERCENT=5) /TPATTERN(PERCENT=1) /LISTWISE /PAIRWISE
           /EM(CONVERGENCE=0.0001 ITERATIONS=25) /SAVE=EM        (EM output includes Little's MCAR test)
       PROBIT r OF n BY g(1 2) WITH dose /LOG=10 /MODEL=PROBIT|LOGIT|BOTH /NATRES[=0.1] /PRINT=FREQ CI RMP PARALL
       WLS y WITH x1 x2 /SOURCE=s /POWER=-2 TO 2 BY 0.5 /SAVE=WEIGHT      (or /WEIGHT=w)
       2SLS y WITH endog x1 /INSTRUMENTS=z1 z2 x1 /SAVE=PRED RESID
       QUANTILE REGRESSION y BY f WITH x /CRITERIA=QUANTILE(0.25 0.5 0.75) IID(TRUE) BANDWIDTH=BOFINGER|HALL /SAVE=PRED RESID
       RATIO STATISTICS appraised WITH price BY area /PRINT=MEDIAN MEAN WGTMEAN CIN(95) AAD COD PRD PRB MNCOV MDCOV
                        BCOC((0.8,1.2)) WCOC(10) MIN MAX RANGE STDDEV
       SPCHART /XR=x BY sub | /XS=x BY sub | /XR=s1 s2 s3 s4 | /IR=x | /I=x | /P=defective BY lot | /NP=..
               /C=defects BY lot | /U=defects BY lot [/N=size] /SIGMAS=3 /SPAN=2 /MINSAMPLE=2 /RULES=ALL
               /LSL=4 /USL=16 /TARGET=10 /CAPSIGMA=RBAR|SBAR|MRBAR|WITHIN
Tables, bootstrap, meta-analysis, mediation, loglinear, correspondence:
       CTABLES /TABLE a [C] > b [C][COUNT ROWPCT.COUNT] + y [S][MEAN STDDEV] BY g [C] /CATEGORIES VARIABLES=ALL TOTAL=YES
               /SIGTEST TYPE=CHISQUARE /COMPARETEST TYPE=PROP|MEAN ALPHA=0.05 [ADJUST=NONE] /TITLES TITLE='Title'
               (> nests, + stacks; summaries COUNT ROWPCT.COUNT COLPCT.COUNT TABLEPCT.COUNT MEAN MEDIAN SUM STDDEV
                VARIANCE SEMEAN MIN MAX RANGE MODE VALIDN)
       BOOTSTRAP /SAMPLING METHOD=SIMPLE|STRATIFIED(STRATA=g) /CRITERIA NSAMPLES=1000 CILEVEL=95 CITYPE=PERCENTILE|BCA
                 SEED=2000000          (then run the procedure to bootstrap, e.g. REGRESSION ... ; adds Bootstrap tables)
       META CONTINUOUS /DATA N1=n1 MEAN1=m1 SD1=s1 N2=n2 MEAN2=m2 SD2=s2 (or ES=es SE=se) /STUDY=id
            /ES=HEDGESG|COHEND|GLASS|MD /MODEL=RANDOM METHOD=REML|ML|DL|EB|HS|HE|SJ | /MODEL=FIXED
            /CRITERIA CILEVEL=95 KH=YES|TRUNCATED
       META BINARY /DATA A=ev1 B=nonev1 C=ev2 D=nonev2 /ES=LOGOR|LOGRR|RD|LOGPETOOR /MODEL=FIXED METHOD=IV|MH|PETO
       META REGRESSION /DATA ES=es SE=se /COVARIATES=x /FACTORS=g /MODEL=RANDOM METHOD=REML /CRITERIA KH=YES
       MEDIATE y WITH exposure mediator /COVARIATES=c /OUTCOME=CONTINUOUS|BINARY /MEDIATOR=CONTINUOUS|BINARY
               /INTERACTION=YES|NO /EXPOSURE=0 1 /MSTAR=m /BOOTSTRAP=1000 /CRITERIA CILEVEL=95
       HILOGLINEAR a(1 2) b(1 3) c /METHOD=BACKWARD /CRITERIA DELTA(0.5) P(0.05) MAXSTEPS(10) /DESIGN=a*b c
                   /CWEIGHT=w /PRINT=FREQ RESID ESTIM ASSOCIATION
       GENLOG a b c /MODEL=POISSON /CSTRUCTURE=w /DESIGN=a b c a*b /CRITERIA DELTA(0.5) /PRINT=FREQ RESID ESTIM
       CORRESPONDENCE /TABLE=r(1 4) BY c(1 5) /DIMENSION=2 /NORMALIZATION=SYMMETRICAL|PRINCIPAL|RPRINCIPAL|CPRINCIPAL|q
Nonlinear, distances, variance components, imputation:
       NLR y /MODEL='a*EXP(b*x)+c' /PARAMETERS a=1 b=-0.5 c=0 /CRITERIA ITER=100 /SAVE PRED RESID DERIVATIVES
       CNLR y /MODEL='...' /PARAMETERS a=1 b=0.5 /CONSTRAINTS a >= 0; a + b <= 2 /BOOTSTRAP=100
       SPECTRA VARIABLES=x y /WINDOW=HAMMING(5)|TUKEY|PARZEN|BARTLETT|DANIELL|NONE /CENTER /CROSS /PLOT=P S [BY PERIOD]
       PROXIMITIES a b c /VIEW=CASE|VARIABLE /MEASURE=EUCLID|SEUCLID|BLOCK|CHEBYCHEV|MINKOWSKI(p)|POWER(p,r)|CORRELATION
                   |COSINE|CHISQ|PH2|JACCARD(1,0)|DICE|SM|PHI|... [ABSOLUTE REVERSE RESCALE] /STANDARDIZE=VARIABLE Z /ID=name
       DCOR VARIABLES=x y z [WITH w] /TEST=PERMUTATION(499) /BIASCORRECTED
       OPTIMAL BINNING /VARIABLES GUIDE=g BIN=x1 x2 SAVE=YES /CRITERIA METHOD=MDLP|EQUALFREQ(BINS=10)
                       PREPROCESS=EQUALFREQ(BINS=1000) FORCEMERGE=0 LOWEREND=UNBOUNDED UPPEREND=UNBOUNDED
       VARCOMP y BY fixed random WITH x /RANDOM=random /METHOD=MINQUE(1)|MINQUE(0)|ML|REML|SSTYPE(1)|SSTYPE(3)
               /DESIGN=fixed random /PRINT=HISTORY /CRITERIA=ITERATE(50) CONVERGE(1e-8)
       MULTIPLE IMPUTATION y x1 x2 g /IMPUTE METHOD=AUTO|FCS|MONOTONE NIMPUTATIONS=5 MAXITER=10 SCALEMODEL=LINEAR|PMM
                           /CONSTRAINTS x2(MIN=0 MAX=100 RND=1 ROLE=BOTH|IND|DEP) /SEED=2000000
                           /OUTFILE IMPUTATIONS='stacked.sav'
       ROC ANALYSIS t1 t2 BY state(1) [/GROUP=g(1 2)|g(MIDPOINT)|g(CUTPOINT=5)] /PRINT AUC COMPAREAUC /PLOT CURVE PRC
                    /CRITERIA CUTOFF(INCLUDE) TESTPOS(LARGE|SMALL) DISTRIBUTION(FREE|NEGEXPO) CI(95)
       GENLOG y BY a b /MODEL=MULTINOMIAL /DESIGN=y y*a y*b      (logit model; without BY: multinomial loglinear)
       MVA x1 x2 x3 /REGRESSION ADDTYPE=RESIDUAL|NORMAL|T(5)|NONE NPREDICTORS=4 FLIMIT=4 SEED=n /SAVE=REGRESSION
       MIPOOL [ON|OFF]          (while ON, every analysis runs on each imputation and is pooled by Rubin's rules)
       POWER UNIVARIATE LINEAR /PARAMETERS MULTIPLE_PARTIAL_CORR=0.3 TOTAL_NUM_PREDICTORS=3 TEST_NUM_PREDICTORS=1
                               MODEL=FIXED|RANDOM POWER=0.8 (or N=80)
       POWER PROPORTIONS ONESAMPLE /PARAMETERS NULL=0.5 PROP=0.7 METHOD=BINOMIAL N=40   (or CORRECTION=YES)
       POWER PROPORTIONS RELATED /PARAMETERS DISCORDANT=0.25 0.10 POWER=0.8
Time series (cases in file order):
       ACF VARIABLES=x /MXAUTO=16 /SERROR=IND|MA /PACF /DIFF=1 /SDIFF=1 /PERIOD=12 /LN     PACF VARIABLES=x
       CCF VARIABLES=x y /MXCROSS=7          SEASON VARIABLES=x /MODEL=MULTIPLICATIVE|ADDITIVE /PERIOD=12 /MA=EQUAL|CENTERED
       EXSMOOTH VARIABLES=x /MODEL=NN|NA|NM|LN|LA|LM|EN|EA|EM|DN|DA|DM /PERIOD=12 /ALPHA=0.3 /GAMMA=GRID(0.1,0.9,0.1)
       ARIMA x /MODEL=(1,0,1)(0,1,1) CONSTANT|NOCONSTANT [LN] /PERIOD=12
       GRAPH /BAR(SIMPLE)=COUNT BY x   /BAR(GROUPED)=MEAN(y) BY x BY g   /LINE(SIMPLE)=MEAN(y) BY x
             /PIE=COUNT BY x   /HISTOGRAM(NORMAL)=y   /SCATTERPLOT(BIVAR)=x WITH y BY g /FITLINE
             /ERRORBAR(CI 95)=y BY x   /BOXPLOT=y BY x   /TITLE='My chart'

Expression functions: MEAN SUM MIN MAX SD VARIANCE MEDIAN (with .n for minimum valid, e.g. MEAN.2),
  SQRT ABS LN LG10 EXP RND TRUNC MOD, MISSING SYSMIS NMISS NVALID RANGE ANY,
  CONCAT UPPER LOWER LTRIM RTRIM LENGTH SUBSTR INDEX REPLACE NUMBER STRING,
  DATEDIFF(d2,d1,'years') DATESUM(d,n,'days') XDATE.YEAR/MONTH/MDAY/WKDAY/QUARTER DATE.DMY DATE.MDY,
  UNIFORM(max) NORMAL(sd), $CASENUM.  Operators: + - * / ** = ~= < > <= >= AND OR NOT.

Run: Ctrl+R runs the selection (or the command at the cursor); Ctrl+Shift+R or F5 runs all.
"""


class SyntaxWindow(tk.Toplevel):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.path = None
        self.title("Syntax Editor — SAV Viewer")
        self.geometry(f"{int(900 * ui_scale(self))}x{int(600 * ui_scale(self))}")
        self.protocol("WM_DELETE_WINDOW", self.withdraw)
        mb = tk.Menu(self)
        fm = tk.Menu(mb, tearoff=0)
        fm.add_command(label="New", command=self.new)
        fm.add_command(label="Open…", command=self.open)
        fm.add_command(label="Save", accelerator="Ctrl+S", command=self.save)
        fm.add_command(label="Save As…", command=lambda: self.save(True))
        fm.add_separator()
        fm.add_command(label="Close", command=self.withdraw)
        mb.add_cascade(label="File", menu=fm)
        rm = tk.Menu(mb, tearoff=0)
        rm.add_command(label="Selection / current command", accelerator="Ctrl+R",
                       command=self.run_selection)
        rm.add_command(label="All", accelerator="Ctrl+Shift+R / F5", command=self.run_all)
        rm.add_command(label="To End", command=self.run_to_end)
        mb.add_cascade(label="Run", menu=rm)
        hm = tk.Menu(mb, tearoff=0)
        hm.add_command(label="Supported commands", command=self.show_help)
        mb.add_cascade(label="Help", menu=hm)
        self.config(menu=mb)

        fr = ttk.Frame(self)
        fr.pack(fill="both", expand=True)
        self.text = tk.Text(fr, font=(MONO, 11), undo=True, wrap="none")
        ys = ttk.Scrollbar(fr, command=self.text.yview)
        xs = ttk.Scrollbar(fr, orient="horizontal", command=self.text.xview)
        self.text.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        ys.grid(row=0, column=1, sticky="ns")
        xs.grid(row=1, column=0, sticky="ew")
        fr.rowconfigure(0, weight=1)
        fr.columnconfigure(0, weight=1)
        self.status = ttk.Label(self, text="Ctrl+R: run selection or current command   •   F5: run all",
                                anchor="w")
        self.status.pack(fill="x")
        self.text.tag_configure("cmd", foreground="#1F4FA8", font=(MONO, 11, "bold"))
        self.text.tag_configure("str", foreground="#A31515")
        self.text.tag_configure("comment", foreground="#808080")
        self.text.tag_configure("sub", foreground="#007070")
        self.text.bind("<KeyRelease>", lambda e: self.highlight())
        for seq, fn in [("<Control-r>", self.run_selection), ("<Control-R>", self.run_all),
                        ("<F5>", self.run_all), ("<Control-s>", self.save)]:
            for s_ in accel_variants(seq):
                self.text.bind(s_, lambda e, f=fn: (f(), "break")[1])

    def highlight(self):
        t = self.text
        for tag in ("cmd", "str", "comment", "sub"):
            t.tag_remove(tag, "1.0", "end")
        content = t.get("1.0", "end")
        for m in re.finditer(r"/\s*[A-Za-z\-]+", content):
            t.tag_add("sub", f"1.0+{m.start()}c", f"1.0+{m.end()}c")
        for m in re.finditer(r"(?m)^\s*(" + "|".join(re.escape(w) for w in
                                                    sorted(COMMAND_WORDS, key=len, reverse=True)) + r")\b",
                             content, re.I):
            t.tag_add("cmd", f"1.0+{m.start(1)}c", f"1.0+{m.end(1)}c")
        for m in re.finditer(r"'[^'\n]*'|\"[^\"\n]*\"", content):
            t.tag_add("str", f"1.0+{m.start()}c", f"1.0+{m.end()}c")
        for m in re.finditer(r"(?m)^\s*\*.*$", content):
            t.tag_add("comment", f"1.0+{m.start()}c", f"1.0+{m.end()}c")

    def append(self, syntax):
        cur = self.text.get("1.0", "end").rstrip()
        if cur:
            self.text.insert("end", "\n")
        self.text.insert("end", syntax.rstrip() + "\n")
        self.text.see("end")
        self.highlight()

    def _run(self, text):
        if not split_commands(text):
            self.status.config(text="Nothing to run.")
            return
        n = self.app.run_syntax(text)
        self.status.config(text=f"Run finished — {n} error(s)." if n else "Run finished.")

    def run_all(self):
        self._run(self.text.get("1.0", "end"))

    def run_to_end(self):
        self._run(self.text.get(self._command_start(), "end"))

    def run_selection(self):
        try:
            self._run(self.text.get("sel.first", "sel.last"))
            return
        except tk.TclError:
            pass
        start = self._command_start()
        content = self.text.get(start, "end")
        m = re.search(r"\.[ \t]*(\n|$)", content)
        end = f"{start}+{m.end()}c" if m else "end"
        self._run(self.text.get(start, end))

    def _command_start(self):
        before = self.text.get("1.0", "insert")
        # if the cursor sits right after a terminating period, take that command
        stripped = before.rstrip()
        cut = len(stripped) - 1 if stripped.endswith(".") else len(before)
        ends = [m.end() for m in re.finditer(r"\.[ \t]*\n", before[:cut])]
        return f"1.0+{ends[-1]}c" if ends else "1.0"

    def new(self):
        if self.text.get("1.0", "end").strip() and not messagebox.askyesno(
                "New syntax", "Discard the current syntax?", parent=self):
            return
        self.text.delete("1.0", "end")
        self.path = None

    def open(self):
        p = filedialog.askopenfilename(parent=self, filetypes=[("Syntax files", "*.sps"),
                                                                ("Text", "*.txt"), ("All", "*.*")])
        if p:
            raw = Path(p).read_bytes()
            for enc in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    txt = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            self.text.delete("1.0", "end")
            self.text.insert("1.0", txt)
            self.path = p
            self.title(f"Syntax Editor — {Path(p).name}")
            self.highlight()

    def save(self, ask=False):
        if ask or not self.path:
            p = filedialog.asksaveasfilename(parent=self, defaultextension=".sps",
                                             filetypes=[("Syntax files", "*.sps")])
            if not p:
                return
            self.path = p
        Path(self.path).write_text(self.text.get("1.0", "end"), encoding="utf-8")
        self.title(f"Syntax Editor — {Path(self.path).name}")
        self.status.config(text=f"Saved {self.path}")

    def show_help(self):
        w = tk.Toplevel(self)
        w.title("Supported commands")
        t = tk.Text(w, font=(MONO, 10), wrap="none", width=118, height=45)
        t.insert("1.0", HELP_TEXT)
        t.configure(state="disabled")
        t.pack(fill="both", expand=True)
