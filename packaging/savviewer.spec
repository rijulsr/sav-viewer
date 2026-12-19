# PyInstaller spec for SAV Viewer: one spec for Windows, macOS and Linux.
# Build from the repository root:   pyinstaller packaging/savviewer.spec --noconfirm --clean
# Output: dist/SAVViewer/ (Windows, Linux) or dist/SAV Viewer.app (macOS).
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821  (SPECPATH is provided by PyInstaller)
PKG = ROOT / "packaging"
VERSION = re.search(r'__version__ = "([^"]+)"', (ROOT / "savviewer" / "__init__.py").read_text()).group(1)
APP_NAME = "SAV Viewer"
EXE_NAME = "SAVViewer"

datas = [
    (str(ROOT / "savviewer" / "assets"), "savviewer/assets"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "NOTICE"), "."),
    (str(ROOT / "README.md"), "."),
    (str(ROOT / "build" / "THIRD_PARTY_LICENSES.txt"), "."),   # made by packaging/collect_licenses.py
]
datas += collect_data_files("docx")          # python-docx needs its default template
datas += collect_data_files("openpyxl")

hiddenimports = collect_submodules("savviewer") + collect_submodules("pyreadstat")

a = Analysis(  # noqa: F821
    [str(ROOT / "sav_viewer.py")],
    pathex=[str(ROOT)],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=["pytest", "IPython", "jupyter", "notebook", "PyQt5", "PyQt6", "PySide2", "PySide6",
              "tornado", "sphinx", "statsmodels", "sklearn", "pingouin", "lifelines"],
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

if sys.platform == "win32":
    icon = str(PKG / "icon.ico")
else:
    icon = str(PKG / "icon.png")   # PyInstaller converts it to .icns on macOS (needs Pillow)

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=EXE_NAME,
    console=False,
    icon=icon,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name=EXE_NAME, upx=False)  # noqa: F821

if sys.platform == "darwin":
    doc_types = [{
        "CFBundleTypeName": "Statistics data file",
        "CFBundleTypeRole": "Editor",
        "LSHandlerRank": "Alternate",
        "CFBundleTypeExtensions": ["sav", "zsav", "por"],
    }]
    app = BUNDLE(  # noqa: F821
        coll,
        name=f"{APP_NAME}.app",
        icon=icon,
        bundle_identifier="io.github.savviewer",
        version=VERSION,
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "CFBundleDocumentTypes": doc_types,
            "NSHighResolutionCapable": True,
            "NSHumanReadableCopyright": "Apache License 2.0. SPSS is a trademark of IBM Corp.; not affiliated.",
        },
    )
