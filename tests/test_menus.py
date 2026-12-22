"""Runs every menu command, fills in its dialog with plausible variables and presses OK.
python tests/test_menus.py [empty|typed|awkward|sample][:part/parts] …   (without arguments: everything)
Fails on unexpected errors, and on messages that show a raw Python error to the user."""

import os
import re
import sys
import tempfile
import time
import tkinter as tk
import webbrowser
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")            # several of these run side by side
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import ui

from savviewer import charts
from savviewer import dialogs as D
from savviewer.data import Dataset
from savviewer.sample import write_sample
from savviewer.syntax import Stopped

webbrowser.open = lambda url: True
SAMPLE = Path(tempfile.mkdtemp()) / "sample.sav"
RAW = re.compile(r"(Key|Type|Value|Index|Attribute|ZeroDivision|LinAlg|Name|Runtime|Unbound\w*)Error|Traceback|NoneType|out of bounds|"
                 r"dtype|ndarray|numpy|pandas|unsupported operand|not subscriptable|could not convert|truth value|zero-size|"
                 r"cannot reindex|singular matrix|unexpected keyword|positional|broadcast|shapes?\b.*\(|index \d+|arg(max|min)", re.I)

# plain-words message with the technical reason in brackets at the end (syntax.explain); LinAlgError and the
# like are normal for the arbitrary variables chosen here, errors that point to a mistake in the code are not
EXPLAINED = re.compile(r"could not be completed with these data.*\[(LinAlg|Value|ZeroDivision|Overflow)Error", re.S)


def data(kind):
    if kind == "empty":
        return Dataset()
    if kind == "typed":
        ds = Dataset()
        for r, row in enumerate([("5", "1", "a"), ("6.5", "2", "b"), ("7", "1", "a")]):
            for c, t in enumerate(row):
                ds.enter(r, c, t)
        return ds
    if kind == "awkward":
        n = 12
        df = pd.DataFrame({"const": np.ones(n), "gone": np.full(n, np.nan), "few": [1.0, 2, 3] + [np.nan] * (n - 3),
                           "grp": [1.0, 2.0] * (n // 2), "txt": ["a", ""] * (n // 2),
                           "when": pd.to_datetime(["2024-01-31", None] * (n // 2)), "big": np.arange(n) * 1e9})
        ds = Dataset(df)
        ds.vars["grp"].values = {1.0: "Control group", 2.0: "Käse & \"quotes\""}
        ds.vars["big"].label = "A label, with 'quotes' and 100%"
        return ds
    if not SAMPLE.exists():
        write_sample(SAMPLE)
    return Dataset.open(SAMPLE)


def commands(menu, path=()):
    for i in range((menu.index("end") if menu.index("end") is not None else -1) + 1):
        kind = menu.type(i)
        if kind == "cascade" and menu.entrycget(i, "menu"):
            yield from commands(menu.nametowidget(menu.entrycget(i, "menu")), path + (menu.entrycget(i, "label"),))
        elif kind == "command":
            yield " > ".join(path + (menu.entrycget(i, "label"),)), menu, i


def fill(d, ds, turn):
    """Put suitable variables in each slot, different ones on each turn."""
    nums = [n for n in ds.names if ds.vars[n].type == "numeric"]
    nums = nums[turn % max(1, len(nums)):] + nums[:turn % max(1, len(nums))]
    pool = list(nums) + [n for n in ds.names if n not in nums]
    vals, i = d.values(), 0
    for s in d.slots_def:
        src = nums if s.get("numeric") else pool
        k = 3 if s.get("multi", True) else 1
        vals[s["key"]] = [src[(i + j) % len(src)] for j in range(min(k, len(src)))] if src else []
        i += k
    d.apply_values({s["key"]: vals[s["key"]] for s in d.slots_def})


def main(arg):
    kind, _, part = arg.partition(":")
    part, parts = (int(x) for x in part.split("/")) if part else (1, 1)
    slow = []
    a = ui.make(focus=False)
    a.withdraw()

    def give_up():  # models made of arbitrary variables can take minutes: press Stop after 4 seconds
        if a._work and time.monotonic() - a._work["start"] > 4:
            stopped.append(label)
            raise Stopped
    a.engine.tick = give_up
    stopped = []
    bad, seen, n, t0 = [], set(), 0, time.time()
    for turn in range(1 if kind in ("empty", "sample") else 2):
        for k, (label, menu, i) in enumerate(list(commands(a.nametowidget(a["menu"])))):
            if label.startswith(("File > Exit", "File > Recent", "Help > About")) or k % parts != part - 1:
                continue
            ds = data(kind)
            a.ds.dirty = False
            a._set_dataset(ds)
            a.doc.blocks.clear()
            del ui.asked[:], ui.errors[:]
            n += 1
            t1 = time.time()
            del charts.failures[:]
            try:
                menu.invoke(i)
                a.update()
                for w in [w for w in a.winfo_children() if isinstance(w, D.ProcDialog)]:
                    fill(w, ds, turn)
                    w.on_ok()
                    a.update()
            except Exception as e:  # noqa: BLE001 - this is what the test looks for
                import traceback
                last = traceback.extract_tb(e.__traceback__)[-1]
                ui.errors.append(f"{type(e).__name__}: {e} at {os.path.basename(last.filename)}:{last.lineno}")
            msgs = [it.text for b in a.doc.blocks for it in b.items if it.kind == "error"] + [str(m[1]) for m in ui.asked]
            for m in [("CRASH", e.strip().splitlines()[-1]) for e in ui.errors] + \
                    [("CHART", repr(e)) for e in charts.failures] + [("RAW MESSAGE", m) for m in msgs
                                                                               if RAW.search(m) and not EXPLAINED.search(m)]:
                if (label, m[1][:60]) not in seen:
                    seen.add((label, m[1][:60]))
                    bad.append((label, *m))
                    print(f"{kind:8} {m[0]:12} {label}: {m[1][:100]} … {m[1][-160:]}", flush=True)
            slow.append((time.time() - t1, label))
            if list(a.ds.vars) != list(a.ds.df.columns):
                bad.append((label, "CRASH", "data and dictionary differ"))
            for w in a.winfo_children():
                if isinstance(w, tk.Toplevel) and w not in (a.outwin, a.synwin):
                    w.destroy()
            if a.outwin is not None and a.outwin.winfo_exists():
                a.outwin.destroy()
            a.outwin = None
            a.update()
    print(f"{arg}: {n} commands in {time.time() - t0:.0f} s, {len(bad)} problems; slowest: " +
          ", ".join(f"{lab.split(' > ')[-1]} {s:.1f} s" for s, lab in sorted(slow, reverse=True)[:4]) +
          (f"; stopped: {', '.join(stopped)}" if stopped else ""), flush=True)
    a.destroy()
    return len(bad)


if __name__ == "__main__":
    sys.exit(bool(sum(main(k) for k in (sys.argv[1:] or ["empty", "typed", "awkward", "sample"]))))
