"""Manual Windows preview probe. Camera motion requires --move."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

from PyQt5 import QtCore, QtWidgets

from hs_pose.preview_worker import DEFAULT_FFMPEG_CAPTURE_OPTIONS, PreviewWorker
from hs_pose.ui.visca_control_window import ViscaControlWindow
from hs_pose.visca_over_ip import ViscaOverIpClient


class NoJoystick:
    error = ""

    def refresh(self):
        return []

    def poll(self, _index):
        return None


def use_cpu_decoder() -> None:
    def open_cpu(self, cv2):
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", DEFAULT_FFMPEG_CAPTURE_OPTIONS)
        self.decode_backend = "CPU"
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1000,
        ])

    PreviewWorker._open_capture = open_cpu


def use_gstreamer_decoder() -> None:
    from hs_pose.gstreamer import GstRtspCapture

    class GstCaptureAdapter:
        def __init__(self, url: str) -> None:
            self.capture = GstRtspCapture(url)
            self.capture.start()

        def isOpened(self) -> bool:
            return self.capture.pipeline is not None

        def read(self):
            frame = self.capture.read_latest(timeout_ms=1000)
            return frame is not None, frame

        def release(self) -> None:
            self.capture.stop()

    def open_gstreamer(self, _cv2):
        adapter = GstCaptureAdapter(self.url)
        self.decode_backend = f"GST {adapter.capture.active_decoder}"
        return adapter

    PreviewWorker._open_capture = open_gstreamer
    PreviewWorker.set_decode_mode = lambda _self, _mode: None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decoder", choices=("auto", "cpu", "gst"), default="auto")
    parser.add_argument("--move", action="store_true", help="Move both configured cameras briefly")
    args = parser.parse_args()
    if args.decoder == "cpu":
        use_cpu_decoder()
    elif args.decoder == "gst":
        use_gstreamer_decoder()

    root = Path(__file__).resolve().parent.parent
    settings = json.loads((root / "visca_cameras.json").read_text(encoding="utf-8"))
    settings["api_enabled"] = False
    settings["companion"]["enabled"] = False
    settings["selected_camera_id"] = settings["cameras"][0]["id"]
    output = Path(os.environ["LOCALAPPDATA"]) / "HS-Pose" / (
        "live_probe_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(parents=True)
    clients = [ViscaOverIpClient(c["host"], c["port"]) for c in settings["cameras"][:2]]
    threads: list[threading.Thread] = []

    def move(client: ViscaOverIpClient, direction: str) -> None:
        def work() -> None:
            try:
                if direction == "right":
                    client.pan_right(18)
                else:
                    client.pan_left(18)
                time.sleep(0.55)
            finally:
                client.pan_tilt_stop()

        thread = threading.Thread(target=work)
        threads.append(thread)
        thread.start()

    with tempfile.TemporaryDirectory(prefix="hs_pose_live_probe_") as directory:
        profile_path = Path(directory) / "visca_cameras.json"
        profile_path.write_text(json.dumps(settings), encoding="utf-8")
        app = QtWidgets.QApplication([])
        window = ViscaControlWindow(profile_path=profile_path, joystick=NoJoystick())
        window.show()
        QtCore.QTimer.singleShot(7000, lambda: window.ai_action.setChecked(True))
        if args.move:
            for ms, camera, direction in (
                (16000, 0, "right"), (18500, 0, "left"),
                (21000, 1, "right"), (23500, 1, "left"),
            ):
                QtCore.QTimer.singleShot(
                    ms, lambda camera=camera, direction=direction: move(clients[camera], direction)
                )
                QtCore.QTimer.singleShot(ms + 350, window._mark_preview_glitch)
        QtCore.QTimer.singleShot(34000, app.quit)
        print(f"Live probe running ({args.decoder}); output: {output}", flush=True)
        try:
            app.exec_()
        finally:
            for thread in threads:
                thread.join(timeout=2)
            for client in clients:
                client.pan_tilt_stop()
            window.close()

        log_path = profile_path.parent / "preview_diagnostics.log"
        shutil.copy2(log_path, output / log_path.name)
        image_dir = profile_path.parent / "preview_diagnostics"
        if image_dir.exists():
            shutil.copytree(image_dir, output / image_dir.name)

    events = [json.loads(line) for line in (output / "preview_diagnostics.log").read_text(
        encoding="utf-8"
    ).splitlines()]
    for camera in settings["cameras"][:2]:
        for enabled in (False, True):
            rows = [
                event for event in events
                if event.get("event") == "decode_summary"
                and event.get("camera_id") == camera["id"]
                and event.get("analysis_enabled") is enabled
            ]
            if rows:
                print(
                    camera["name"], "analysis", enabled,
                    "fps", round(sum(row["fps"] for row in rows) / len(rows), 1),
                    "pts_gaps", sum(row["pts_gaps"] for row in rows),
                    "analysis_fps", round(sum(row.get("analysis_fps", 0) for row in rows) / len(rows), 1),
                    flush=True,
                )
    print("markers", sum(event.get("event") == "glitch_mark" for event in events), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
