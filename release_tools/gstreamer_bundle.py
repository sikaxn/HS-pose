"""Collect a self-contained 64-bit MSVC GStreamer runtime for PyInstaller."""

from __future__ import annotations

import os
from pathlib import Path


def find_gstreamer_root() -> Path:
    candidates = [
        os.environ.get("HS_POSE_GSTREAMER_ROOT"),
        os.environ.get("GSTREAMER_1_0_ROOT_MSVC_X86_64"),
        str(Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
            / "gstreamer" / "1.0" / "msvc_x86_64"),
    ]
    required = (
        "bin/gstreamer-1.0-0.dll",
        "lib/gstreamer-1.0/gstcoreelements.dll",
        "lib/girepository-1.0/Gst-1.0.typelib",
        "libexec/gstreamer-1.0/gst-plugin-scanner.exe",
    )
    for value in candidates:
        if value:
            root = Path(value).resolve()
            if all((root / relative).is_file() for relative in required):
                return root
    raise FileNotFoundError(
        "Install the 64-bit MSVC GStreamer runtime and development files on the "
        "build PC, or set HS_POSE_GSTREAMER_ROOT to their installation directory."
    )


def collect_gstreamer_runtime(root: Path) -> list[tuple[str, str]]:
    """Return PyInstaller data entries, preserving the runtime's directory layout."""
    groups = (
        ("bin", "*.dll"),
        ("lib/gstreamer-1.0", "*.dll"),
        ("lib/girepository-1.0", "*.typelib"),
        ("lib/gio/modules", "*.dll"),
        ("libexec/gstreamer-1.0", "gst-plugin-scanner.exe"),
        ("share/glib-2.0/schemas", "*"),
        ("share/gstreamer", "**/*"),
        ("share/gstreamer-1.0", "**/*"),
        ("etc/ssl", "**/*"),
    )
    entries: list[tuple[str, str]] = []
    for relative, pattern in groups:
        source = root / relative
        if not source.is_dir():
            continue
        for file in sorted(source.glob(pattern)):
            if file.is_file():
                destination = (Path("gstreamer") / file.parent.relative_to(root)).as_posix()
                entries.append((str(file), destination))
    if not entries:
        raise FileNotFoundError(f"No GStreamer runtime files found in {root}")
    return entries
