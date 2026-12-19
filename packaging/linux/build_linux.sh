#!/bin/sh
# Build the Linux packages:  sh packaging/linux/build_linux.sh [python]
# Needs: pip install -r requirements.txt pyinstaller ; curl (fetches appimagetool) ; dpkg-deb for the .deb.
# Output: dist/installers/SAVViewer-Linux.AppImage and SAVViewer-Linux.deb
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

# 1) AppImage: one file that runs on most distributions (make it executable, then double-click)
AD=build/SAVViewer.AppDir
rm -rf "$AD"
mkdir -p "$AD/usr/lib/savviewer" "$AD/usr/share/metainfo"
cp -R dist/SAVViewer/. "$AD/usr/lib/savviewer/"
cat > "$AD/AppRun" <<'RUN'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
exec "$HERE/usr/lib/savviewer/SAVViewer" "$@"
RUN
chmod +x "$AD/AppRun"
cp $L/savviewer.desktop "$AD/savviewer.desktop"
cp packaging/icon.png "$AD/savviewer.png"
cp $L/io.github.savviewer.metainfo.xml "$AD/usr/share/metainfo/savviewer.appdata.xml"
TOOL=build/appimagetool
if [ ! -x "$TOOL" ]; then
    curl -fsSL -o "$TOOL" "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-$ARCH.AppImage"
    chmod +x "$TOOL"
fi
APPIMAGE="$OUT/SAVViewer-Linux.AppImage"
ARCH=$ARCH APPIMAGE_EXTRACT_AND_RUN=1 "$TOOL" --no-appstream "$AD" "$APPIMAGE"
APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGE" --selftest   # the packed file itself starts and works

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
    mkdir -p "$D/usr/share/metainfo"
    cp $L/io.github.savviewer.metainfo.xml "$D/usr/share/metainfo/"   # description shown in software centres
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
    dpkg-deb --root-owner-group --build "$D" "$OUT/SAVViewer-Linux.deb"
fi
ls -lh "$OUT"
