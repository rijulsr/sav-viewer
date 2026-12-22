# SAV Viewer

A small, local desktop data editor and statistics tool written in Python. It opens and saves
`.sav`, `.zsav` and `.por` data files, as well as Excel, CSV and Stata files. It runs analyses
from menus and dialogs or from a built-in command syntax (scripts are saved as `.sps` files).
Everything runs on your own computer; the program makes no network connections.

## Features

- **Data Editor** with Data View and Variable View, where you type and paste as in a spreadsheet:
  labels, value labels, missing values, measure levels, weights, filters and split files.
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
- **Interactive charts**: point at a bar or dot for its values, drag to zoom, click the legend to hide a group,
  double-click a dot to go to its case, and choose *Edit chart* for colours, labels, axes, order, fit lines and more.
- **Syntax Editor** to run and save command files (`.sps`).

## Download and install

**[Download SAV Viewer](https://rijulsr.github.io/sav-viewer/)**: the big button on that page picks
the right file for your computer. All files are also on the
[Releases page](https://github.com/rijulsr/sav-viewer/releases/latest). No Python or other
software is needed.

| Your computer | Download | Then |
|---|---|---|
| Windows 10 or 11 | `SAVViewer-Windows-Setup.exe` | Open it and click *Next* until it finishes. |
| Mac with an Apple chip (M1 or newer) | `SAVViewer-Mac-AppleSilicon.dmg` | Open it and drag **SAV Viewer** onto **Applications**. |
| Mac with an Intel processor | `SAVViewer-Mac-Intel.dmg` | Same as above. |
| Ubuntu, Debian, Linux Mint | `SAVViewer-Linux.deb` | Double-click it; your software centre installs it. |
| Other Linux | `SAVViewer-Linux.AppImage` | Right-click → *Properties* → allow running it as a program, then double-click it. |

Not sure which Mac you have? Apple menu → *About This Mac*: "Chip: Apple M…" or "Processor: Intel".

**The first time you start it**, your computer may warn you, because the program is not yet
signed with a paid certificate. This happens only once:
- **Windows:** "Windows protected your PC" → click **More info**, then **Run anyway**.
- **Mac:** "cannot check it for malicious software" → click **Done**, open *System Settings →
  Privacy & Security*, scroll down and click **Open Anyway**.

When SAV Viewer opens, its start page offers three choices: open your own file, **try it with
sample data** (a made-up study of 210 people), or start with an empty sheet. Choose an analysis
from the **Analyze** or **Graphs** menu; results appear in the Output window, where *File* exports
them to Word, Excel or PDF.

To uninstall: *Settings → Apps* on Windows; drag the app to the Bin on a Mac; `sudo apt remove
savviewer` or delete the AppImage on Linux. Your settings (recent files, display options) stay in
`%APPDATA%\SAVViewer` or `~/.config/SAVViewer`; delete that folder to remove them too.

Developers: see [BUILDING.md](BUILDING.md) to run from source or build the installers.

## Feedback

Found a problem or have an idea? In the program choose **Help → Report a problem** (or
**Suggest an improvement**): it opens a short form with your version and computer type filled in.
You can also use the [problem form](https://github.com/rijulsr/sav-viewer/issues/new?template=bug_report.yml)
or the [suggestion form](https://github.com/rijulsr/sav-viewer/issues/new?template=feedback.yml)
directly; sending needs a free GitHub account. Please don't include confidential or personal data.

## Accuracy and intended use

The statistical procedures were implemented from published algorithm descriptions and the
statistical literature. They were checked against independent open-source implementations (SciPy,
statsmodels, scikit-learn, lifelines) and against worked examples from the literature. Known
differences and conventions are documented in [ALGORITHMS_COVERAGE.md](ALGORITHMS_COVERAGE.md).

SAV Viewer is provided **as is, without warranty** (see [LICENSE](LICENSE)). It has not been
validated for regulatory use, such as submissions governed by FDA 21 CFR Part 11 or GxP.
Cross-check results that matter with a second tool.

## How this project was made

- **Independent implementation.** No code, binaries, output or sample data from any commercial
  statistics package were used. Compatibility with the `.sav` file format comes from the open-source
  ReadStat library, through pyreadstat. The command syntax is an independent
  implementation; no third-party documentation text is reproduced.
- **Sources.** The algorithms follow public documentation and textbooks, which are not copied or
  redistributed here.
- **AI assistance.** Much of the code was written with the help of an AI coding assistant
  (Claude, by Anthropic) and reviewed and tested by the maintainers.

## Data privacy

Never commit real data to this repository. The `.gitignore` excludes data files (`*.sav`, `*.csv`,
`*.xlsx` and others), document exports and the `Data/` folder. Tests and examples should use
generated data only.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Third-party packages are
installed separately and keep their own licenses, which NOTICE lists.
