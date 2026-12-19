# dmgbuild settings for the SAV Viewer disk image (used by build_macos.sh):
#   dmgbuild -s dmg_settings.py -D app="dist/SAV Viewer.app" -D background=path/to/dmg_background.png "SAV Viewer" out.dmg
import os.path

app = defines["app"]  # noqa: F821  (dmgbuild provides `defines`)
appname = os.path.basename(app)

format = "UDZO"
files = [app]
symlinks = {"Applications": "/Applications"}
background = defines["background"]  # noqa: F821  (a matching @2x file is used on Retina screens)
window_rect = ((200, 140), (600, 400))
icon_size = 112
text_size = 13
icon_locations = {appname: (150, 190), "Applications": (450, 190)}
default_view = "icon-view"
show_status_bar = False
show_tab_view = False
show_toolbar = False
show_pathbar = False
show_sidebar = False
