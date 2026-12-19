#!/bin/sh
# Remove SAV Viewer installed by install.sh (run with sudo if it was installed for all users).
set -e
if [ "$(id -u)" = 0 ]; then
    APPDIR=/opt/savviewer; BINDIR=/usr/local/bin; SHARE=/usr/local/share
else
    APPDIR="$HOME/.local/opt/savviewer"; BINDIR="$HOME/.local/bin"; SHARE="${XDG_DATA_HOME:-$HOME/.local/share}"
fi
rm -rf "$APPDIR"
rm -f "$BINDIR/savviewer" "$SHARE/applications/savviewer.desktop" \
      "$SHARE/icons/hicolor/512x512/apps/savviewer.png" "$SHARE/mime/packages/savviewer.xml"
command -v update-mime-database >/dev/null && update-mime-database "$SHARE/mime" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null && update-desktop-database "$SHARE/applications" >/dev/null 2>&1 || true
echo "SAV Viewer removed. Your settings are kept in ~/.config/SAVViewer (delete that folder to remove them)."
