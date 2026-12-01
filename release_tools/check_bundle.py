"""Verify that the frozen app loads only its own GStreamer runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> int:
    release = Path(sys.argv[1]).resolve()
    exe = release / "HS-Pose.exe"
    if not exe.is_file():
        raise FileNotFoundError(exe)
    env = dict(os.environ)
    for key in list(env):
        if (key.startswith(("GST_", "GSTREAMER_", "GI_", "GIO_", "GSETTINGS_", "QT_"))
                or key in ("PYTHONPATH", "PYTHONHOME", "SSL_CERT_FILE")):
            env.pop(key, None)
    windows = Path(env.get("SystemRoot", r"C:\Windows"))
    env["PATH"] = os.pathsep.join((str(windows / "System32"), str(windows)))
    with tempfile.TemporaryDirectory(prefix="hs-pose-gst-check-") as directory:
        scratch = Path(directory)
        env["LOCALAPPDATA"] = str(scratch / "local-app-data")
        Path(env["LOCALAPPDATA"]).mkdir()
        result_path = scratch / "result.json"
        process = subprocess.run(
            [str(exe), "--check-gstreamer", str(result_path)],
            env=env, cwd=release, timeout=60, check=False,
        )
        if not result_path.is_file():
            raise RuntimeError(
                f"Frozen GStreamer check exited {process.returncode} without a result file"
            )
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if process.returncode or not result.get("ready") or not result.get("bundled_plugins"):
            raise RuntimeError(f"Frozen GStreamer check failed: {result}")
        print("Bundled GStreamer passed a clean-environment pipeline check.")
        print("Decoders:", ", ".join(
            name for name in ("nvh264dec", "d3d11h264dec", "avdec_h264")
            if result["elements"].get(name)
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
