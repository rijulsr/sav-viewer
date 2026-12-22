"""What the spreadsheet grid shows and does in the Data View and the Variable View."""

import copy
import tkinter as tk
from tkinter import messagebox

from . import dialogs as D
from .data import MEASURES, NeedsText, clean_name, column_from_text, valid_name
from .grid import GridModel

VAR_COLS = ["Name", "Type", "Width", "Decimals", "Label", "Values", "Missing", "Measure"]


def num_text(x):
    return f"{x:.15g}" if isinstance(x, float) else str(x)


def missing_text(r):
    if r["lo"] == r["hi"]:
        return num_text(r["lo"])
    lo = "LO" if r["lo"] <= -1e299 else num_text(r["lo"])
    hi = "HI" if r["hi"] >= 1e299 else num_text(r["hi"])
    return f"{lo} – {hi}"


def _popup(app, items, event):
    m = tk.Menu(app, tearoff=0)
    for it in items:
        if it is None:
            m.add_separator()
        else:
            m.add_command(label=it[0], command=it[1])
    m.tk_popup(event.x_root, event.y_root)


class DataModel(GridModel):
    """Rows are cases, columns are variables. Typing past the end adds cases and variables."""

    def __init__(self, app):
        self.app = app

    @property
    def ds(self):
        return self.app.ds

    def _name(self, c):
        names = self.ds.df.columns
        return names[c] if c < len(names) else None

    def shape(self):
        return self.ds.df.shape

    def header(self, c):
        n = self._name(c)
        return ("var", False) if n is None else (n, True)

    def _labels(self):
        return self.app.show_labels.get()

    def block(self, r0, r1, c0, c1):
        part = self.ds.df.iloc[r0:r1, c0:c1]
        cell, names = self.app.cell_text, list(part.columns)
        return [[cell(n, v) for n, v in zip(names, row)] for row in part.itertuples(index=False, name=None)]

    def right_aligned(self, c):
        n = self._name(c)
        v = self.ds.vars.get(n)
        return bool(v) and v.type != "string" and not (self._labels() and v.values)

    def dim_rows(self, r0, r1):
        if not self.ds.filter_var:
            return set()
        on = self.ds.active_mask().to_numpy()[r0:r1]
        return {r0 + i for i, ok in enumerate(on) if not ok}

    def width_key(self, c):
        return self._name(c) or f"\0{c}"

    def auto_width(self, c, grid):
        n = self._name(c)
        if n is None:
            return grid.chars(9)
        last = len(self.ds.df)
        rows = self.block(0, min(60, last), c, c + 1)
        if grid.top > 60:
            rows += self.block(grid.top, min(grid.top + 60, last), c, c + 1)
        return grid.width_for(n, [r[0] for r in rows])

    # ---------------------------------------------------------------- editing
    def editor(self, r, c, typed):
        n = self._name(c)
        if n is None:
            return {"text": ""}
        v = self.ds.vars[n]
        val = self.ds.df.iat[r, c] if r < len(self.ds.df) else None
        text = "" if val is None else self.ds.full_text(n, val)
        if self._labels() and v.values:
            shown = "" if val is None else self.app.cell_text(n, val)
            labels = [str(x) for x in v.values.values()]
            return {"text": shown if shown in labels else text, "choices": labels}
        return {"text": text}

    def commit(self, r, c, text):
        ds, app = self.ds, self.app
        blank = not text.strip()
        if blank and (r >= len(ds.df) or c >= len(ds.names)):
            return True
        app.push_undo()
        try:
            ds.enter(r, c, text, self._labels())
        except NeedsText:
            n = self._name(c)
            if not messagebox.askyesno(
                    "Change to text?", f"{n} holds numbers so far, and “{text}” is text.\n\nChange {n} to a text "
                    "variable? Its numbers stay visible but can no longer be used in calculations.", parent=app):
                app.undo_stack.pop()
                return False
            ds.enter(r, c, text, self._labels(), to_text=True)
        except (ValueError, OverflowError) as ex:
            app.undo_stack.pop()
            n = self._name(c)
            v = ds.vars[n]
            what = {"date": "Enter a date such as 2024-03-31 or 31-Mar-2024."}.get(
                v.type, f"{n} holds numbers. To store text in it, change its Type to String in the Variable View.")
            messagebox.showwarning("Entry not accepted", f"{str(ex) or 'This entry does not fit.'}\n\n{what}",
                                   parent=app)
            return False
        app.data_changed()
        return True

    def clear(self, r0, r1, c0, c1):
        self.app.push_undo()
        self.ds.clear_cells(r0, r1, c0, c1)
        self.app.data_changed()

    def delete_whole(self, mode):
        self.app.delete_cases() if mode == "rows" else self.app.delete_variables()

    def copy_text(self, r0, r1, c0, c1):
        if self._labels():
            return self.block(r0, r1 + 1, c0, c1 + 1)
        part = self.ds.df.iloc[r0:r1 + 1, c0:c1 + 1]
        full, names = self.ds.full_text, list(part.columns)
        return [[full(n, v) for n, v in zip(names, row)] for row in part.itertuples(index=False, name=None)]

    @staticmethod
    def looks_like_names(rows):
        head = [str(t).strip() for t in rows[0]]
        filled = [t for t in head if t]
        if len(rows) < 2 or not filled or len({t.lower() for t in filled}) < len(filled):
            return False
        if any(column_from_text([t])[0] != "string" for t in filled):
            return False
        body = [column_from_text([r[j] if j < len(r) else "" for r in rows[1:]])[0] for j in range(len(head))]
        return any(k != "string" for k in body)

    def paste(self, r, c, rows):
        ds, app = self.ds, self.app
        width = max(len(x) for x in rows)
        names = ds.names
        header = None
        if r == 0 and self.looks_like_names(rows) and all(
                c + j >= len(names) or ds.is_open_ended(names[c + j]) for j in range(width)):
            first = ", ".join(t for t in rows[0] if t.strip())
            header = messagebox.askyesnocancel(
                "Paste", f"The first line looks like headings:\n\n{first[:200]}\n\nUse it as variable names?", parent=app)
            if header is None:
                return None
        app.push_undo()
        app.config(cursor="watch")
        app.update_idletasks()
        try:
            bad = ds.paste(r, c, rows, self._labels(), bool(header))
        finally:
            app.config(cursor="")
        app.data_changed()
        if bad:
            messagebox.showinfo("Paste", f"{bad:,} pasted entr{'y does' if bad == 1 else 'ies do'} not fit the "
                                "variable's type and became missing. Ctrl+Z undoes the paste.", parent=app)
        return max(1, len(rows) - bool(header)), width

    # ---------------------------------------------------------------- menus
    def header_double(self, c):
        if c < len(self.ds.names):
            self.app.show_variable(c)

    def menu(self, kind, r, c, event):
        app, g = self.app, self.grid
        n = self._name(c)
        if kind == "col" and n:
            v = self.ds.vars[n]
            run = app.run_syntax
            items = [("Rename…", lambda: app.rename_dialog(n)),
                     ("Variable properties…", lambda: app.show_variable(c)), None,
                     ("Sort ascending", lambda: run(f"SORT CASES BY {n} (A).")),
                     ("Sort descending", lambda: run(f"SORT CASES BY {n} (D).")), None,
                     ("Frequencies", lambda: run(f"FREQUENCIES VARIABLES={n}."))]
            if v.type == "numeric":
                items += [("Descriptive statistics", lambda: run(
                    f"DESCRIPTIVES VARIABLES={n} /STATISTICS=MEAN STDDEV MIN MAX SKEWNESS.")),
                          ("Histogram", lambda: run(f"GRAPH /HISTOGRAM(NORMAL)={n}."))]
            items += [None, ("Copy", g.copy), ("Copy with variable names", lambda: g.copy(heading=True)),
                      ("Paste", g.paste), None,
                      ("Insert variable", app.insert_variable), ("Delete variable(s)", app.delete_variables)]
        else:
            items = [("Cut", g.cut), ("Copy", g.copy), ("Copy with variable names", lambda: g.copy(heading=True)),
                     ("Paste", g.paste), ("Clear", lambda: self._clear_cells()), None,
                     ("Insert case", app.insert_case), ("Delete case(s)", app.delete_cases)]
            if kind != "row":
                items += [None, ("Insert variable", app.insert_variable)]
        _popup(app, items, event)

    def _clear_cells(self):
        nr, nc = self.shape()
        r0, r1, c0, c1 = self.grid.selection()
        if r0 < nr and c0 < nc:
            self.clear(r0, min(r1, nr - 1), c0, min(c1, nc - 1))

    def selected(self):
        self.app.show_cell_info()


class VarModel(GridModel):
    """One row per variable. Typing a name in the first empty row makes a new variable."""
    fixed_cols = True
    stretch = (4, 5)
    WIDTHS = (16, 9, 7, 9, 26, 26, 14, 10)

    def __init__(self, app):
        self.app = app
        self._clip = None

    @property
    def ds(self):
        return self.app.ds

    def shape(self):
        return len(self.ds.df.columns), len(VAR_COLS)

    def header(self, c):
        return VAR_COLS[c], True

    def width_key(self, c):
        return VAR_COLS[c]

    def auto_width(self, c, grid):
        if c:
            return grid.chars(self.WIDTHS[c])
        return grid.width_for("Name", self.ds.names[:300], least=self.WIDTHS[0])

    def right_aligned(self, c):
        return VAR_COLS[c] in ("Width", "Decimals")

    def block(self, r0, r1, c0, c1):
        out = []
        for n in self.ds.names[r0:r1]:
            v = self.ds.vars[n]
            row = [n, v.type.title(), str(v.width), "" if v.decimals is None else str(v.decimals), v.label or "",
                   "; ".join(f"{num_text(k)}={lab}" for k, lab in v.values.items()) or "None",
                   ", ".join(missing_text(m) for m in v.missing) or "None", v.measure.title()]
            out.append(row[c0:c1])
        return out

    # ---------------------------------------------------------------- editing
    def editor(self, r, c, typed):
        field, n = VAR_COLS[c], len(self.ds.names)
        if r >= n:
            if field != "Name":
                self.app.status.config(text="Give the new variable a name first.")
                self.app.after_idle(lambda: (self.grid.select(n, 0), self.grid.begin_edit()))
                return None
            return {"text": ""}
        name = self.ds.names[r]
        v = self.ds.vars[name]
        if field in ("Type", "Values", "Missing"):
            dialog, store = {
                "Type": (D.TypeDialog, lambda t: self.ds.set_type(name, t)),
                "Values": (D.ValueLabelsDialog, lambda x: setattr(v, "values", x)),
                "Missing": (D.MissingDialog, lambda x: setattr(v, "missing", x))}[field]
            w = dialog(self.app, name, lambda x: self._apply(lambda: store(x)))
            w.bind("<Escape>", lambda e: w.destroy())
            w.bind("<Destroy>", lambda e: self.grid.cv.focus_set() if e.widget is w else None)
            w.grab_set()
            w.focus_set()
            return None
        if field == "Measure":
            return {"text": v.measure.title(), "choices": [m.title() for m in MEASURES], "fixed": True}
        if field == "Decimals" and v.decimals is None:
            self.app.status.config(text="Only numeric variables have decimals.")
            return None
        return {"text": self.block(r, r + 1, c, c + 1)[0][0]}

    def _apply(self, fn):
        app = self.app
        app.push_undo()
        try:
            fn()
        except ValueError as ex:
            app.roll_back()
            messagebox.showwarning("Variable View", str(ex), parent=app)
            return False
        except Exception:
            app.roll_back()
            raise
        app.data_changed()
        return True

    def _good_name(self, text):
        """(name, label) for a typed name, offering a valid spelling when it has spaces and the like."""
        text = text.strip()
        if not text or valid_name(text):
            return text, ""
        clean = clean_name(text, {x.upper() for x in self.ds.names})
        if messagebox.askyesno("Variable name", f"“{text}” cannot be a name: names start with a letter and have no "
                               f"spaces or special characters.\n\nUse “{clean}” and keep “{text}” as the label?",
                               parent=self.app):
            return clean, text
        return None, ""

    def set_field(self, r, field, text):
        """Store typed text; raises ValueError with a readable message."""
        name = self.ds.names[r]
        v = self.ds.vars[name]
        text = text.strip()
        if field == "Name":
            self.ds.rename_var(name, text)
        elif field == "Label":
            v.label = text
        elif field == "Measure":
            if text.lower() not in MEASURES:
                raise ValueError("Measure is Nominal, Ordinal or Scale.")
            v.measure = text.lower()
        elif field == "Type":
            if text.lower() not in ("numeric", "string", "date"):
                raise ValueError("Type is Numeric, String or Date.")
            self.ds.set_type(name, text.lower())
        elif field in ("Width", "Decimals"):
            most = 16 if field == "Decimals" else (32767 if v.type == "string" else 40)
            least = 0 if field == "Decimals" else 1
            if not text.isdigit() or not least <= int(text) <= most:
                raise ValueError(f"{field} is a whole number from {least} to {most}.")
            if field == "Decimals" and v.decimals is None:
                return
            v.set_format(**{field.lower(): int(text)})
            if field == "Decimals":
                v.set_format(width=max(v.width, int(text) + 2))
            v.auto = False

    def commit(self, r, c, text):
        field, n = VAR_COLS[c], len(self.ds.names)
        if field == "Name":
            if not text.strip():
                return r >= n or not messagebox.showinfo("Variable name", "A variable needs a name. To remove the "
                                                         "variable, right-click it.", parent=self.app)
            name, label = self._good_name(text)
            if name is None:
                return False

            def store():
                if r >= n:
                    if self.ds.find(name):
                        raise ValueError(f"There is already a variable called {name}.")
                    self.ds.new_var(name)
                else:
                    self.ds.rename_var(self.ds.names[r], name)
                if label and not self.ds.vars[name].label:
                    self.ds.vars[name].label = label
            ok = self._apply(store)
            if ok and r > n:                    # typed further down: it became the next variable
                self.grid.cur = self.grid.anc = (n, 0)
            return ok
        return self._apply(lambda: self.set_field(r, field, text))

    def clear(self, r0, r1, c0, c1):
        fields = [f for f in VAR_COLS[c0:c1 + 1] if f in ("Label", "Values", "Missing")]
        if not fields:
            self.app.status.config(text="Labels, values and missing values can be cleared here. To remove a "
                                        "variable, click its row number and press Delete.")
            return

        def store():
            for n in self.ds.names[r0:r1 + 1]:
                for f in fields:
                    setattr(self.ds.vars[n], f.lower(), {"Label": "", "Values": {}, "Missing": []}[f])
        self._apply(store)

    def delete_whole(self, mode):
        if mode == "rows":
            self.app.delete_variables()

    def copy_text(self, r0, r1, c0, c1):
        rows = self.block(r0, r1 + 1, c0, c1 + 1)
        self._clip = (rows, [copy.deepcopy(self.ds.vars[n]) for n in self.ds.names[r0:r1 + 1]], c0)
        return rows

    def paste(self, r, c, rows):
        """Cells copied from here bring value labels and missing values along; other text goes into the
        text fields. One copied row fills all selected rows."""
        r0, r1, _, _ = self.grid.selection()
        n = len(self.ds.names)
        own = self._clip if self._clip and self._clip[0] == rows and self._clip[2] == c else None
        if len(rows) == 1 and r1 > r0:
            rows = rows * (min(r1, n - 1) - r0 + 1)

        def store():
            for i, line in enumerate(rows):
                if r + i >= len(self.ds.names):
                    self.ds.new_var()
                for j, text in enumerate(line[:len(VAR_COLS) - c]):
                    field = VAR_COLS[c + j]
                    if field in ("Values", "Missing"):
                        if own:
                            src, v = own[1][min(i, len(own[1]) - 1)], self.ds.vars[self.ds.names[r + i]]
                            if src.type != v.type:
                                raise ValueError(f"{src.name} and {v.name} have different types.")
                            setattr(v, field.lower(), copy.deepcopy(getattr(src, field.lower())))
                    elif field == "Name":
                        if text.strip() and text != self.ds.names[r + i]:
                            used = {x.upper() for x in self.ds.names if x != self.ds.names[r + i]}
                            self.ds.rename_var(self.ds.names[r + i], clean_name(text, used))
                    elif text.strip() or field == "Label":
                        self.set_field(r + i, field, text)
        ok = self._apply(store)
        return (len(rows), min(len(rows[0]), len(VAR_COLS) - c)) if ok else None

    def menu(self, kind, r, c, event):
        app, g = self.app, self.grid
        _popup(app, [("Copy", g.copy), ("Paste", g.paste), None, ("Insert variable", app.insert_variable),
                     ("Delete variable(s)", app.delete_variables)], event)


def confirm_list(names, most=8):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")

