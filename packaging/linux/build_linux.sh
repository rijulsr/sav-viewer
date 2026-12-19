#!/bin/sh
# Build the Linux packages:  sh packaging/linux/build_linux.sh [python]
# Needs: pip install -r requirements.txt pyinstaller ; dpkg-deb for the .deb (Debian/Ubuntu hosts).
# Output: dist/installers/SAVViewer-<version>-linux-x86_64.tar.gz and savviewer_<version>_amd64.deb
# Build on the OLDEST distro you want to support (the binary needs that glibc or newer).
set -e
PY=${1:-python3}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
VERSION=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' savviewer/__init__.py)
ARCH=$(uname -m)
"$PY" packaging/collect_licenses.py
"$PY" -m PyInstaller packaging/savviewer.spec --noconfirm --clean --log-level WARN

# smoke test (needs a display: run under xvfb-run on headless machines)
dist/SAVViewer/SAVViewer --selftest

OUT=dist/installers
mkdir -p "$OUT"
L=packaging/linux

# 1) tar.gz with install script: works on any distro
STAGE="build/SAVViewer-$VERSION-linux-$ARCH"
rm -rf "$STAGE"; mkdir -p "$STAGE"
cp -R dist/SAVViewer "$STAGE/SAVViewer"
cp $L/install.sh $L/uninstall.sh $L/savviewer.desktop $L/savviewer-mime.xml "$STAGE/"
cp packaging/icon.png "$STAGE/savviewer.png"
cp LICENSE NOTICE README.md "$STAGE/"
chmod +x "$STAGE/install.sh" "$STAGE/uninstall.sh"
tar -C build -czf "$OUT/SAVViewer-$VERSION-linux-$ARCH.tar.gz" "SAVViewer-$VERSION-linux-$ARCH"

# 2) .deb for Debian / Ubuntu / Mint (menu entry, icon and file types via dpkg triggers)
if command -v dpkg-deb >/dev/null; then
    DEBARCH=$(dpkg --print-architecture)
    D="build/deb"
    rm -rf "$D"
    mkdir -p "$D/DEBIAN" "$D/opt/savviewer" "$D/usr/bin" "$D/usr/share/applications" \
             "$D/usr/share/icons/hicolor/512x512/apps" "$D/usr/share/mime/packages" "$D/usr/share/doc/savviewer"
    cp -R dist/SAVViewer/. "$D/opt/savviewer/"
    ln -s /opt/savviewer/SAVViewer "$D/usr/bin/savviewer"
    cp $L/savviewer.desktop "$D/usr/share/applications/"
    cp packaging/icon.png "$D/usr/share/icons/hicolor/512x512/apps/savviewer.png"
    cp $L/savviewer-mime.xml "$D/usr/share/mime/packages/savviewer.xml"
    cp LICENSE NOTICE "$D/usr/share/doc/savviewer/"
    cp build/THIRD_PARTY_LICENSES.txt "$D/usr/share/doc/savviewer/"
    SIZE=$(du -sk "$D" | cut -f1)
    cat > "$D/DEBIAN/control" <<CTRL
Package: savviewer
Version: $VERSION
Section: science
Priority: optional
Architecture: $DEBARCH
Installed-Size: $SIZE
Depends: libc6, libx11-6, libxft2, libxss1, libfontconfig1
Maintainer: The SAV Viewer authors <noreply@invalid>
Description: Local data editor and statistics tool for .sav files
 SAV Viewer opens, edits and analyses statistics data files (.sav, .zsav, .por,
 plus CSV and Excel) with descriptive statistics, tests, regression models and
 charts. Everything runs locally. Not affiliated with IBM; SPSS is a trademark of IBM Corp.
CTRL
    find "$D" -type d -exec chmod 755 {} +
    dpkg-deb --root-owner-group --build "$D" "$OUT/savviewer_${VERSION}_${DEBARCH}.deb"
fi
ls -lh "$OUT"
