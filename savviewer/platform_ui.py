"""Per-platform fonts, keyboard accelerators and bundled resources (works from source and when frozen)."""

import sys
from pathlib import Path

IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

# Tk silently substitutes a default for a missing family, which loses the monospace look of the
# Syntax Editor on macOS and Linux; pick fonts that each platform actually ships.
UI = "Segoe UI" if IS_WIN else ("Helvetica Neue" if IS_MAC else "DejaVu Sans")
MONO = "Consolas" if IS_WIN else ("Menlo" if IS_MAC else "DejaVu Sans Mono")

ASSETS = Path(__file__).resolve().parent / "assets"


def accel_variants(seq):
    """'<Control-o>' -> ['<Control-o>', '<Command-o>'] on macOS (Cmd is the native modifier there)."""
    return [seq, seq.replace("<Control-", "<Command-")] if IS_MAC and "<Control-" in seq else [seq]


def system_description():
    """Short, non-identifying description of this computer for problem reports, e.g. 'Windows 11 (AMD64)'."""
    import platform
    arch = platform.machine() or "?"
    if IS_WIN:
        name = f"Windows {platform.release()}"
    elif IS_MAC:
        name = f"macOS {platform.mac_ver()[0]}" + (" (Apple chip)" if arch == "arm64" else " (Intel)")
        return name
    else:
        try:
            name = platform.freedesktop_os_release().get("PRETTY_NAME", "Linux")
        except OSError:
            name = "Linux"
    return f"{name} ({arch})"


GRID_SIZE = 12 if IS_MAC else (9 if IS_WIN else 10)  # points; macOS draws 1 pt as 1 px, so 9 would be tiny


def enable_high_dpi():
    """Sharp text on Windows screens scaled to 125 % or more; call before the first window is made."""
    if IS_WIN:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass


def ui_scale(widget):
    """1.0 on a standard screen, 1.5 on one set to 150 %, and so on."""
    return 1.0 if IS_MAC else max(1.0, widget.winfo_fpixels("1i") / 96)


def bind_right_click(widget, fn):
    """The secondary button is Button-2 on macOS, where Ctrl+click means the same."""
    widget.bind("<Button-3>", fn)
    if IS_MAC:
        widget.bind("<Button-2>", fn)
        widget.bind("<Control-Button-1>", fn)


def copy_picture(png):
    """Puts a PNG picture on the clipboard. False if this system offers no way to do that."""
    import shutil
    import subprocess
    import tempfile
    if IS_WIN:
        return _copy_picture_windows(png)
    if IS_MAC:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(png)
        try:
            return subprocess.run(["osascript", "-e", f'set the clipboard to (read (POSIX file "{f.name}") as «class PNGf»)'],
                                  capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False
        finally:
            Path(f.name).unlink(missing_ok=True)
    for tool in (["wl-copy", "--type", "image/png"], ["xclip", "-selection", "clipboard", "-t", "image/png"]):
        if shutil.which(tool[0]):
            try:
                # the tool stays in the background to serve the picture, so its output must not be waited for
                subprocess.run(tool, input=png, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20, check=True)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def _copy_picture_windows(png):
    import ctypes
    import io
    import time
    from ctypes import wintypes

    from PIL import Image
    buf = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(buf, "BMP")
    u, k = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    k.GlobalAlloc.restype, k.GlobalAlloc.argtypes = ctypes.c_void_p, [wintypes.UINT, ctypes.c_size_t]
    k.GlobalLock.restype, k.GlobalLock.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    k.GlobalUnlock.argtypes = k.GlobalFree.argtypes = [ctypes.c_void_p]
    u.SetClipboardData.restype, u.SetClipboardData.argtypes = ctypes.c_void_p, [wintypes.UINT, ctypes.c_void_p]
    u.OpenClipboard.argtypes = [ctypes.c_void_p]
    for _ in range(10):                 # another program may be using the clipboard for a moment
        if u.OpenClipboard(None):
            break
        time.sleep(0.05)
    else:
        return False
    try:
        u.EmptyClipboard()
        done = False
        for fmt, data in ((8, buf.getvalue()[14:]), (u.RegisterClipboardFormatW("PNG"), png)):      # 8 = CF_DIB
            h = k.GlobalAlloc(2, len(data))
            if not h:
                continue
            ctypes.memmove(k.GlobalLock(h), data, len(data))
            k.GlobalUnlock(h)
            if u.SetClipboardData(fmt, h):
                done = True
            else:
                k.GlobalFree(h)
        return done
    finally:
        u.CloseClipboard()


def bind_wheel(widget, fn):
    """Call fn(steps, horizontal, event) for wheel and touchpad scrolling on every platform.
    Windows sends multiples of 120 (less from touchpads), macOS small line counts, X11 buttons 4 and 5."""
    acc = {False: 0.0, True: 0.0}

    def wheel(e, horizontal):
        acc[horizontal] -= e.delta if IS_MAC else e.delta / 120
        n = int(acc[horizontal])
        if n:
            acc[horizontal] -= n
            return fn(n, horizontal, e)

    widget.bind("<MouseWheel>", lambda e: wheel(e, False))
    widget.bind("<Shift-MouseWheel>", lambda e: wheel(e, True))
    if not IS_WIN and not IS_MAC:
        for btn, n in (("4", -1), ("5", 1)):
            widget.bind(f"<Button-{btn}>", lambda e, n=n: fn(n, False, e))
            widget.bind(f"<Shift-Button-{btn}>", lambda e, n=n: fn(n, True, e))
