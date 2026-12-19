# SAV Viewer

A small, local desktop data editor and statistics tool written in Python. It opens and saves
`.sav`, `.zsav` and `.por` data files, as well as Excel, CSV and Stata files. It runs analyses
from menus and dialogs or from a command syntax that is compatible with SPSS-style syntax.
Everything runs on your own computer; the program makes no network connections.

> SPSS is a registered trademark of IBM Corp. SAV Viewer is an independent project and is not
> affiliated with, sponsored by or endorsed by IBM.

## Features

- **Data Editor** with Data View and Variable View: labels, value labels, missing values, measure
  levels, weights, filters and split files.
- **Transformations:** compute, recode, rank, date and time functions, sort and select cases,
  replace missing values and optimal binning.
- **Analyses:** descriptive statistics, crosstabs, t tests, ANOVA and GLM, regression (linear,
  logistic, ordinal, multinomial, nonlinear, quantile), mixed and generalized linear models,
  nonparametric tests, factor, cluster and discriminant analysis, survival analysis, time series,
  ROC analysis, reliability, power analysis, meta-analysis, mediation, loglinear models,
  correspondence analysis, missing-value analysis, multiple imputation with pooling, bootstrap
  and more. [ALGORITHMS_COVERAGE.md](ALGORITHMS_COVERAGE.md) lists every procedure and its known
  differences.
- **Output Viewer** with tables and charts; export to HTML, Word, Excel, PDF or text.
- **Syntax Editor** to run and save command files (`.sps`).

## Install

Download the installer for your system from the project's **Releases** page. Python is not
needed; everything the program uses is bundled.

| System | File | How to install |
|---|---|---|
| Windows 10/11 (64-bit) | `SAVViewer-<version>-windows-x64-setup.exe` | Run it. Installs for your account without administrator rights, adds a Start menu entry and (optionally) opens `.sav`, `.zsav` and `.por` files with SAV Viewer. Remove it from *Settings → Apps*. |
| macOS, Apple silicon | `SAVViewer-<version>-macos-arm64.dmg` | Open the disk image and drag **SAV Viewer** to *Applications*. |
| macOS, Intel | `SAVViewer-<version>-macos-x86_64.dmg` | As above. |
| Ubuntu, Debian, Mint | `savviewer_<version>_amd64.deb` | Double-click it, or `sudo apt install ./savviewer_<version>_amd64.deb`. Remove with `sudo apt remove savviewer`. |
| Other Linux (x86_64) | `SAVViewer-<version>-linux-x86_64.tar.gz` | Extract it and run `./install.sh` (your account) or `sudo ./install.sh` (all users). `./uninstall.sh` removes it. |

The Linux builds need glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 or later).

**First start of an unsigned build.** Release builds are not code-signed unless the project has
signing certificates, so the system asks for confirmation once:
- *Windows:* SmartScreen says "Windows protected your PC". Click **More info → Run anyway**.
- *macOS:* the app "cannot be opened because Apple cannot check it". Open *System Settings →
  Privacy & Security*, scroll down and click **Open Anyway** next to SAV Viewer.

Settings (recent files, display options) are stored per user in `%APPDATA%\SAVViewer` on Windows
or `~/.config/SAVViewer` on macOS and Linux. Uninstalling leaves them in place.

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

## Build the installers

Each installer is built on its own system (PyInstaller cannot cross-compile). Install the build
tools with `pip install -r requirements.txt pyinstaller`, then from the repository root:

| System | Command | Also needs |
|---|---|---|
| Windows | `powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1` | [Inno Setup 6](https://jrsoftware.org/isinfo.php) |
| macOS | `sh packaging/macos/build_macos.sh python3` | a Python with Tk (python.org installer) |
| Linux | `sh packaging/linux/build_linux.sh python3` | `dpkg-deb` for the `.deb`; a display, or `xvfb-run` |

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

## Accuracy and intended use

The statistical procedures were implemented from published algorithm descriptions and the
statistical literature. They were checked against independent open-source implementations (SciPy,
statsmodels, scikit-learn, lifelines) and against worked examples from the literature. Known
differences and conventions are documented in [ALGORITHMS_COVERAGE.md](ALGORITHMS_COVERAGE.md).

SAV Viewer is provided **as is, without warranty** (see [LICENSE](LICENSE)). It has not been
validated for regulatory use, such as submissions governed by FDA 21 CFR Part 11 or GxP.
Cross-check results that matter with a second tool.

## How this project was made

- **Independent implementation.** No code, binaries, output or sample data from IBM SPSS
  Statistics were used. Compatibility with the `.sav` file format comes from the open-source
  ReadStat library, through pyreadstat. Command-syntax compatibility covers the command language
  only, not any IBM text.
- **Sources.** The algorithms follow public documentation and textbooks. IBM's documents are
  cited by title where relevant, but are not copied or redistributed here.
- **AI assistance.** Much of the code was written with the help of an AI coding assistant
  (Claude, by Anthropic) and reviewed and tested by the maintainers.

## Data privacy

Never commit real data to this repository. The `.gitignore` excludes data files (`*.sav`, `*.csv`,
`*.xlsx` and others), document exports and the `Data/` folder. Tests and examples should use
generated data only.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party packages are
installed separately and keep their own licenses, which NOTICE lists.
