"""Add a portable, secret-free starter profile to a PyInstaller folder."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from urllib.parse import urlsplit, urlunsplit


def without_url_credentials(value: str) -> str:
    parsed = urlsplit(value)
    if not parsed.username and not parsed.password:
        return value
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if parsed.port is not None:
        host += f":{parsed.port}"
    return urlunsplit((parsed.scheme, host, parsed.path, parsed.query, parsed.fragment))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    release = Path(sys.argv[1]).resolve()
    release.mkdir(parents=True, exist_ok=True)
    source = root / "visca_cameras.json"
    if source.is_file():
        profile = json.loads(source.read_text(encoding="utf-8"))
        profile["api_enabled"] = False
        profile["api_token"] = ""
        for camera in profile.get("cameras", []):
            camera["rtsp_url"] = without_url_credentials(camera.get("rtsp_url", ""))
        (release / "visca_cameras.json").write_text(
            json.dumps(profile, indent=2) + "\n", encoding="utf-8"
        )

    (release / "START-HERE.txt").write_text(
        "HS-Pose Windows camera control\n\n"
        "Run HS-Pose.exe from this extracted folder. Keep the _internal folder beside it.\n"
        "A starter camera profile is imported on first launch if present.\n"
        "Live settings and preview diagnostics are saved in %LOCALAPPDATA%\\HS-Pose.\n"
        "Use the camera settings and Companion settings in the app to adjust this PC.\n"
        "The AI pose model loads only when you enable AI tracking.\n"
        "This package includes CUDA PyTorch for NVIDIA inference and its own\n"
        "GStreamer runtime, plugins, and Python bindings for video preview.\n"
        "No GStreamer installation or environment-variable setup is needed on this PC.\n"
        "Preview tries NVIDIA and Direct3D 11 decoders, then GStreamer CPU decoding.\n"
        "For a runtime check, run HS-Pose.exe --check-gstreamer result.json.\n"
        "For a demo without cameras, run HS-Pose.exe --demo.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
