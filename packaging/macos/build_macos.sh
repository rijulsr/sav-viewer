#!/bin/sh
# Build the macOS app and disk image:  sh packaging/macos/build_macos.sh [python]
# Needs: pip install -r requirements.txt pyinstaller (with a Python that includes Tk, e.g. python.org's).
# Output: dist/SAV Viewer.app and dist/installers/SAVViewer-Mac-AppleSilicon.dmg (or -Intel.dmg)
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
case "$ARCH" in arm64) KIND=AppleSilicon ;; *) KIND=Intel ;; esac
DMG="$OUT/SAVViewer-Mac-$KIND.dmg"
rm -f "$DMG"
# Disk image with a background that shows where to drag the app, and first-start help
if "$PY" -m pip install --quiet dmgbuild && "$PY" -m dmgbuild -s packaging/macos/dmg_settings.py \
        -D app="$APP" -D background="$ROOT/packaging/macos/dmg_background.png" "SAV Viewer" "$DMG"; then
    echo "built $DMG with dmgbuild"
else
    echo "dmgbuild failed; building a plain disk image" >&2
    STAGE=build/dmg
    rm -rf "$STAGE"; mkdir -p "$STAGE"
    cp -R "$APP" "$STAGE/"
    ln -s /Applications "$STAGE/Applications"
    hdiutil create -volname "SAV Viewer" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
fi
hdiutil verify "$DMG"
ls -lh "$OUT"
