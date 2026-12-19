"""SAV Viewer launcher.

Usage:
    python sav_viewer.py [path/to/file.sav]

The application lives in the savviewer/ package:
    data.py     dataset model, file I/O, missing values
    expr.py     expression evaluator (COMPUTE / IF / SELECT IF)
    syntax.py   command parser + data transformations
    stats.py    statistical procedures and charts
    output.py   output document + HTML/Word/Excel/PDF/Text export
    outwin.py   Output Viewer and Syntax Editor windows
    dialogs*.py dialog boxes
    app.py      main Data Editor window
"""

from savviewer.app import main

if __name__ == "__main__":
    main()
