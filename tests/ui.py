"""Shared helpers for the window tests: an invisible app, scripted message boxes, a private clipboard, and
a list of every unexpected error."""

import sys
import tkinter as tk
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tkinter import filedialog, messagebox, simpledialog

from savviewer import app as appmod

warnings.simplefilter("ignore")
errors, asked, answers = [], [], []
clip = {"text": ""}


def _ask(default):
    def fn(title=None, message=None, **_k):
        asked.append((title, message))
        return answers.pop(0) if answers else default
    return fn


for _n, _d in [("showinfo", "ok"), ("showwarning", "ok"), ("showerror", "ok"), ("askyesno", True),
               ("askokcancel", False), ("askyesnocancel", False)]:
    setattr(messagebox, _n, _ask(_d))
filedialog.askopenfilename = filedialog.asksaveasfilename = lambda **k: ""
simpledialog.askinteger = simpledialog.askstring = lambda *a, **k: None
appmod.App._load_settings = appmod.App.save_settings = lambda self: None
appmod.App.report_callback_exception = lambda self, e, v, tb: errors.append("".join(traceback.format_exception(e, v, tb)))
tk.Misc.clipboard_clear = lambda self, **k: clip.update(text="")
tk.Misc.clipboard_append = lambda self, s, **k: clip.update(text=clip["text"] + s)
tk.Misc.clipboard_get = lambda self, **k: clip["text"]


def make(focus=True):
    a = appmod.App()
    a.attributes("-alpha", 0)
    a.geometry("1200x700+30+30")
    a.update()
    if focus:
        a.focus_force()
        a.data_grid.cv.focus_force()
    a.update()
    return a


def pump(a, ms=60):
    v = tk.IntVar(a)
    a.after(ms, lambda: v.set(1))
    a.wait_variable(v)
    a.update()


def keys(a, *seq):
    """Send key presses to whatever has the keyboard: 'abc' types text, '<Return>' presses a key."""
    for s in seq:
        for k in ([s] if s.startswith("<") else list(s)):
            w = str(a.tk.call("focus")) or "."   # may be a drop-down list, which tkinter has no object for
            if k.startswith("<"):
                a.tk.call("event", "generate", w, k)
            else:
                a.tk.call("event", "generate", w, "<Key>", "-keysym", {" ": "space", ".": "period", ",": "comma", "-": "minus"}.get(k, k))
            a.update()


def click(a, g, r, c, event="<Button-1>", **k):
    x, y, w, h = g.cell_box(r, c)
    g.cv.event_generate(event, x=x + w // 2, y=y + h // 2, **k)
    if event == "<Button-1>":
        g.cv.event_generate("<ButtonRelease-1>", x=x + w // 2, y=y + h // 2)
    a.update()


def run(tests):
    bad = 0
    for name, fn in tests:
        del errors[:], asked[:], answers[:]
        try:
            fn()
            assert not errors, "unexpected error in a window:\n" + errors[0]
            print("ok  ", name, flush=True)
        except Exception:  # noqa: BLE001 - report every failure
            bad += 1
            print("FAIL", name, flush=True)
            traceback.print_exc(file=sys.stdout)
        for w in list(tk._default_root.children.values()) if tk._default_root else []:
            if isinstance(w, tk.Toplevel):
                w.destroy()
    print(f"{bad} failed" if bad else "all passed", flush=True)
    sys.exit(bool(bad))
