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
