#!/bin/sh
# Build the macOS app and disk image:  sh packaging/macos/build_macos.sh [python]
# Needs: pip install -r requirements.txt pyinstaller (with a Python that includes Tk, e.g. python.org's).
# Output: dist/SAV Viewer.app and dist/installers/SAVViewer-<version>-macos-<arch>.dmg
# The app is ad-hoc signed only. For distribution without Gatekeeper warnings, sign it with a
# Developer ID certificate and notarize it (see README, "Signing").
set -e
PY=${1:-python3}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' savviewer/__init__.py)
ARCH=$(uname -m)
"$PY" packaging/collect_licenses.py
"$PY" -m PyInstaller packaging/savviewer.spec --noconfirm --clean --log-level WARN
APP="dist/SAV Viewer.app"
codesign --force --deep --sign - "$APP"
"$APP/Contents/MacOS/SAVViewer" --selftest

OUT=dist/installers
mkdir -p "$OUT"
STAGE=build/dmg
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
cp LICENSE "$STAGE/LICENSE.txt"
DMG="$OUT/SAVViewer-$VERSION-macos-$ARCH.dmg"
rm -f "$DMG"
hdiutil create -volname "SAV Viewer $VERSION" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
ls -lh "$OUT"
