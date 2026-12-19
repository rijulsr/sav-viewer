"""Write build/THIRD_PARTY_LICENSES.txt: the license texts of everything a packaged build ships.

Starts from requirements.txt, follows each package's runtime dependencies, and copies the license
files from their installed metadata (numpy/scipy's include the notices of the libraries their wheels
bundle, such as OpenBLAS). Python itself and Tcl/Tk (bundled for tkinter) are added too.
Run with the same interpreter that runs PyInstaller.
"""
import re
import sys
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "THIRD_PARTY_LICENSES.txt"
LICENSE_NAME = re.compile(r"(LICEN[CS]E|COPYING|NOTICE|AUTHORS)", re.I)


def runtime_closure(names):
    seen, todo = {}, list(names)
    while todo:
        name = todo.pop()
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in seen:
            continue
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        seen[key] = dist
        for spec in dist.requires or []:
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue  # optional extra or not for this platform
            todo.append(req.name)
    return seen


def license_texts(dist):
    texts = []
    for f in dist.files or []:
        parts = Path(str(f)).parts
        if any(p.endswith(".dist-info") for p in parts[:-1]) and LICENSE_NAME.search(parts[-1]):
            try:
                texts.append((parts[-1], Path(dist.locate_file(f)).read_text(encoding="utf-8", errors="replace")))
            except OSError:
                pass
    if not texts:
        lic = dist.metadata.get("License-Expression") or dist.metadata.get("License") or "see project page"
        texts.append(("License (from package metadata)", lic))
    return texts


def interpreter_licenses():
    out = []
    base = Path(sys.base_prefix)
    for cand in [base / "LICENSE.txt", base / "LICENSE", *base.glob("lib/python3*/LICENSE.txt")]:
        if cand.is_file():
            out.append((f"Python {sys.version.split()[0]}", cand.read_text(encoding="utf-8", errors="replace")))
            break
    try:
        import tkinter
        root = tkinter.Tcl()
        for lib, var in (("Tcl", "tcl_library"), ("Tk", "tk_library")):
            try:
                d = Path(root.eval(f"set {var}"))
            except tkinter.TclError:
                continue
            for name in ("license.terms", "../license.terms"):
                if (d / name).is_file():
                    out.append((lib, (d / name).read_text(encoding="utf-8", errors="replace")))
                    break
        if not any(n == "Tk" for n, _ in out):
            out.append(("Tk", "Tcl/Tk are distributed under a BSD-style license: https://www.tcl.tk/software/tcltk/license.html"))
    except Exception:  # noqa: BLE001 - headless build hosts may lack Tk; the notice above still applies
        pass
    return out


def main():
    reqs = [ln.split("#")[0].strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()]
    dists = runtime_closure([Requirement(r).name for r in reqs if r])
    sep = "=" * 78
    chunks = ["Third-party software bundled with SAV Viewer and its license terms.",
              "SAV Viewer itself is licensed under the Apache License 2.0 (see LICENSE).",
              "The program launcher is built with PyInstaller, whose bootloader is GPL-2.0 with an exception",
              "that permits distributing it with programs under any license.", ""]
    for name, text in interpreter_licenses():
        chunks += [sep, name, sep, text.strip(), ""]
    for key in sorted(dists):
        d = dists[key]
        for fname, text in license_texts(d):
            chunks += [sep, f"{d.metadata['Name']} {d.version}  ({fname})", sep, text.strip(), ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(chunks), encoding="utf-8")
    print(f"wrote {OUT} ({len(dists)} packages)")


if __name__ == "__main__":
    main()
