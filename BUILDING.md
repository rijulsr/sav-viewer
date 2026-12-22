# Building SAV Viewer

## Run from source

Tested with Python 3.13 and 3.14. Earlier Python 3 versions may work but are untested. On Linux
install Tk first if your Python lacks it (`sudo apt install python3-tk`).

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # Windows
.venv\Scripts\python sav_viewer.py [file.sav]
```

On macOS or Linux use `.venv/bin/pip` and `.venv/bin/python`.
On Windows, `register_sav.ps1` associates `.sav`, `.zsav` and `.por` files with the source
checkout for the current user. Run `register_sav.ps1 -Remove` to undo it.

## Tests

```
python tests/test_data_entry.py     # typing, pasting, dates, file formats
python tests/test_grid.py           # the data sheet, with real keys and clicks: leave the computer alone for 20 seconds
python tests/test_charts.py         # every chart type and option: no overlapping labels (options 1/4 runs a quarter)
python tests/test_chartview.py      # pointer, zoom, menu and editor of charts in the Output window
python tests/test_menus.py sample   # every menu command; also: empty, typed, awkward (sample:1/2 runs half)
```

They use made-up data only.

## Build the installers

Each installer is built on its own system (PyInstaller cannot cross-compile). Install the build
tools with `pip install -r requirements.txt pyinstaller`, then from the repository root:

| System | Command | Also needs |
|---|---|---|
| Windows | `powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1` | [Inno Setup 6](https://jrsoftware.org/isinfo.php) |
| macOS | `sh packaging/macos/build_macos.sh python3` | a Python with Tk (python.org installer) |
| Linux | `sh packaging/linux/build_linux.sh python3` | `curl` (fetches appimagetool), `dpkg-deb` for the `.deb`; a display, or `xvfb-run` |

Results go to `dist/installers/`. Each script first runs the frozen program's `--selftest`
(statistics, charts, `.sav` read/write, exports and the window) and stops if it fails.

Without access to all three systems, use the GitHub Actions workflow in
`.github/workflows/build-installers.yml`: run it from the *Actions* tab to get all installers as
downloadable artifacts, or push a version tag (`git tag v1.0.0 && git push --tags`) to also get a
**draft** release with them attached, which you review and publish yourself.
The version number comes from `savviewer/__init__.py`.

**Signing (optional).** To remove the first-start warnings, sign the Windows installer with a
code-signing certificate (`signtool`), and sign the macOS app with an Apple Developer ID
certificate and notarize it (`codesign` with hardened runtime, then `xcrun notarytool`).
Both need paid certificates held by the publisher.

Every build includes `LICENSE`, `NOTICE` and `THIRD_PARTY_LICENSES.txt` (the license texts of all
bundled libraries, collected by `packaging/collect_licenses.py`). Keep them when redistributing.

## File names and the download page

The installers have fixed names without a version number (`SAVViewer-Windows-Setup.exe`,
`SAVViewer-Mac-AppleSilicon.dmg`, `SAVViewer-Mac-Intel.dmg`, `SAVViewer-Linux.deb`,
`SAVViewer-Linux.AppImage`), so `https://github.com/<owner>/<repo>/releases/latest/download/<file>`
always fetches the newest published release. `docs/index.html` uses those links and picks the file
for the visitor's system. To publish it: *Settings → Pages → Deploy from a branch → main, /docs*.
Release downloads and Pages work for the public only when the repository is public (Pages on a
private repository needs a paid GitHub plan).

