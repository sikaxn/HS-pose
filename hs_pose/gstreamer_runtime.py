"""Point a frozen Windows app at its bundled GStreamer installation."""

from __future__ import annotations

import os
from pathlib import Path
import sys


_DLL_DIRECTORY_HANDLE = None
_CONFIGURED_ROOT: Path | None = None


def configure_frozen_gstreamer() -> Path | None:
    global _DLL_DIRECTORY_HANDLE, _CONFIGURED_ROOT
    if not getattr(sys, "frozen", False):
        return None
    if _CONFIGURED_ROOT is not None:
        return _CONFIGURED_ROOT

    root = Path(sys._MEIPASS) / "gstreamer"
    bin_dir = root / "bin"
    plugin_dir = root / "lib" / "gstreamer-1.0"
    typelib_dir = root / "lib" / "girepository-1.0"
    scanner = root / "libexec" / "gstreamer-1.0" / "gst-plugin-scanner.exe"
    required = (
        bin_dir / "gstreamer-1.0-0.dll",
        plugin_dir / "gstcoreelements.dll",
        typelib_dir / "Gst-1.0.typelib",
        scanner,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError("Bundled GStreamer runtime is incomplete: " + ", ".join(missing))

    if hasattr(os, "add_dll_directory"):
        _DLL_DIRECTORY_HANDLE = os.add_dll_directory(str(bin_dir))
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    os.environ["GI_TYPELIB_PATH"] = str(typelib_dir)
    os.environ["GST_PLUGIN_PATH_1_0"] = str(plugin_dir)
    os.environ["GST_PLUGIN_SYSTEM_PATH_1_0"] = str(plugin_dir)
    os.environ["GST_PLUGIN_PATH"] = str(plugin_dir)
    os.environ["GST_PLUGIN_SYSTEM_PATH"] = str(plugin_dir)
    os.environ["GST_PLUGIN_SCANNER"] = str(scanner)
    os.environ["GST_REGISTRY_FORK"] = "no"
    cache_root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "HS-Pose"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["GST_REGISTRY"] = str(cache_root / "gstreamer-registry.bin")
    schemas = root / "share" / "glib-2.0" / "schemas"
    if schemas.is_dir():
        os.environ["GSETTINGS_SCHEMA_DIR"] = str(schemas)
    gio_modules = root / "lib" / "gio" / "modules"
    if gio_modules.is_dir():
        os.environ["GIO_EXTRA_MODULES"] = str(gio_modules)
    certs = root / "etc" / "ssl" / "certs" / "ca-certificates.crt"
    if certs.is_file():
        os.environ["SSL_CERT_FILE"] = str(certs)

    _CONFIGURED_ROOT = root
    return root


def check_gstreamer(output: Path) -> int:
    """Write a hardware-free packaged-runtime probe for release verification."""
    import json

    report: dict[str, object] = {"ready": False, "pipeline_ok": False, "elements": {}}
    try:
        from hs_pose.gstreamer import Gst, ensure_gst_initialized

        ensure_gst_initialized()
        required = (
            "rtspsrc", "rtph264depay", "h264parse", "videoconvert",
            "appsink", "avdec_h264", "videotestsrc",
        )
        optional = ("nvh264dec", "d3d11h264dec")
        registry = Gst.Registry.get()
        bundled_plugins = True
        root = _CONFIGURED_ROOT
        for name in (*required, *optional):
            factory = Gst.ElementFactory.find(name)
            plugin = registry.find_plugin(factory.get_plugin_name()) if factory else None
            filename = plugin.get_filename() if plugin else None
            report["elements"][name] = filename
            if factory and root is not None and filename is not None:
                try:
                    Path(filename).resolve().relative_to(root.resolve())
                except ValueError:
                    bundled_plugins = False
        report["bundled_plugins"] = bundled_plugins
        missing = [name for name in required if not report["elements"][name]]
        if missing:
            raise RuntimeError("Missing GStreamer elements: " + ", ".join(missing))
        pipeline = Gst.parse_launch(
            "videotestsrc num-buffers=1 ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink name=probe sync=false"
        )
        try:
            if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                raise RuntimeError("GStreamer test pipeline could not start")
            sample = pipeline.get_by_name("probe").emit("try-pull-sample", 5_000_000_000)
            if sample is None:
                raise RuntimeError("GStreamer test pipeline produced no frame")
            report["pipeline_ok"] = True
        finally:
            pipeline.set_state(Gst.State.NULL)
        if root is not None and not bundled_plugins:
            raise RuntimeError("GStreamer loaded a plugin outside the package")
        report["ready"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["ready"] else 1
