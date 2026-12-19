#!/bin/sh
# Install SAV Viewer from this extracted folder.
#   ./install.sh          installs for the current user (~/.local), no root needed
#   sudo ./install.sh     installs for all users (/opt and /usr/local)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
if [ "$(id -u)" = 0 ]; then
    APPDIR=/opt/savviewer; BINDIR=/usr/local/bin; SHARE=/usr/local/share
else
    APPDIR="$HOME/.local/opt/savviewer"; BINDIR="$HOME/.local/bin"; SHARE="${XDG_DATA_HOME:-$HOME/.local/share}"
fi
rm -rf "$APPDIR"
mkdir -p "$APPDIR" "$BINDIR" "$SHARE/applications" "$SHARE/icons/hicolor/512x512/apps" "$SHARE/mime/packages"
cp -R "$HERE/SAVViewer/." "$APPDIR/"
ln -sf "$APPDIR/SAVViewer" "$BINDIR/savviewer"
cp "$HERE/savviewer.desktop" "$SHARE/applications/savviewer.desktop"
cp "$HERE/savviewer.png" "$SHARE/icons/hicolor/512x512/apps/savviewer.png"
cp "$HERE/savviewer-mime.xml" "$SHARE/mime/packages/savviewer.xml"
command -v update-mime-database >/dev/null && update-mime-database "$SHARE/mime" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null && update-desktop-database "$SHARE/applications" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q -t "$SHARE/icons/hicolor" >/dev/null 2>&1 || true
echo "SAV Viewer installed in $APPDIR"
echo "Start it from your applications menu, or run: savviewer"
case ":$PATH:" in *":$BINDIR:"*) ;; *) echo "(Add $BINDIR to your PATH to use the 'savviewer' command.)";; esac
