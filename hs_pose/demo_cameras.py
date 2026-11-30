"""No-hardware PTZ cameras and synthetic previews for Windows development."""

from __future__ import annotations

import threading
import time
from urllib.parse import urlparse

from PyQt5 import QtCore, QtGui

from hs_pose.frame_buffer import LatestFrameBuffer
from hs_pose.multi_visca import Camera
from hs_pose.preview_worker import PreviewSignals


class DemoCameraState:
    def __init__(self, number: int) -> None:
        self.number = number
        self._lock = threading.Lock()
        self._updated = time.monotonic()
        self.pan = 0.0
        self.tilt = 0.0
        self.zoom = 0.0
        self.pan_drive = 0.0
        self.tilt_drive = 0.0
        self.zoom_drive = 0.0
        self.focus_mode = "Auto"
        self.exposure_mode = "Full Auto"
        self.white_balance_mode = "Auto"
        self.gain_steps = 0
        self.presets: dict[int, tuple[float, float, float]] = {}

    def snapshot(self) -> tuple[float, float, float, str, str]:
        with self._lock:
            now = time.monotonic()
            elapsed = min(0.2, now - self._updated)
            self._updated = now
            self.pan = max(-1.0, min(1.0, self.pan + self.pan_drive * elapsed))
            self.tilt = max(-1.0, min(1.0, self.tilt + self.tilt_drive * elapsed))
            self.zoom = max(0.0, min(1.0, self.zoom + self.zoom_drive * elapsed))
            return self.pan, self.tilt, self.zoom, self.focus_mode, self.exposure_mode

    def set_pan_tilt(self, pan_speed: int, tilt_speed: int, pan_dir: int, tilt_dir: int) -> None:
        self.snapshot()
        with self._lock:
            self.pan_drive = (1 if pan_dir == 2 else -1 if pan_dir == 1 else 0) * pan_speed / 24
            self.tilt_drive = (1 if tilt_dir == 2 else -1 if tilt_dir == 1 else 0) * tilt_speed / 20

    def set_zoom(self, speed: int, direction: str) -> None:
        self.snapshot()
        with self._lock:
            self.zoom_drive = (1 if direction == "in" else -1 if direction == "out" else 0) * speed / 7


class DemoViscaClient:
    def __init__(self, camera: Camera, state: DemoCameraState) -> None:
        self.camera = camera
        self.state = state

    def pan_tilt(self, pan_speed: int, tilt_speed: int, pan_dir: int, tilt_dir: int) -> None:
        self.state.set_pan_tilt(pan_speed, tilt_speed, pan_dir, tilt_dir)

    def pan_tilt_stop(self) -> None:
        self.state.set_pan_tilt(1, 1, 3, 3)

    def zoom(self, speed: int, direction: str) -> None:
        self.state.set_zoom(speed, direction)

    def zoom_stop(self) -> None:
        self.state.set_zoom(0, "stop")

    def zoom_wide(self) -> None:
        self.zoom_stop()
        with self.state._lock:
            self.state.zoom = 0.0

    def home(self) -> None:
        self.pan_tilt_stop()
        with self.state._lock:
            self.state.pan = 0.0
            self.state.tilt = 0.0

    def preset_save(self, number: int) -> None:
        pan, tilt, zoom, _focus, _exposure = self.state.snapshot()
        with self.state._lock:
            self.state.presets[number] = (pan, tilt, zoom)

    def preset_clear(self, number: int) -> None:
        with self.state._lock:
            self.state.presets.pop(number, None)

    def preset_recall(self, number: int) -> None:
        self.pan_tilt_stop()
        self.zoom_stop()
        with self.state._lock:
            if number not in self.state.presets:
                raise ValueError(f"Preset {number} is empty.")
            self.state.pan, self.state.tilt, self.state.zoom = self.state.presets[number]

    def focus_near(self) -> None:
        self.state.focus_mode = "Manual"

    def focus_far(self) -> None:
        self.state.focus_mode = "Manual"

    def focus_stop(self) -> None:
        pass

    def autofocus_on(self) -> None:
        self.state.focus_mode = "Auto"

    def autofocus_off(self) -> None:
        self.state.focus_mode = "Manual"

    def iris_open(self) -> None:
        pass

    def iris_close(self) -> None:
        pass

    def gain_up(self) -> None:
        with self.state._lock:
            self.state.gain_steps += 1

    def gain_down(self) -> None:
        with self.state._lock:
            self.state.gain_steps -= 1

    def white_balance_mode(self, mode: str) -> None:
        self.state.white_balance_mode = mode

    def white_balance_one_push(self) -> None:
        self.state.white_balance_mode = "One Push"

    def exposure_manual(self) -> None:
        self.state.exposure_mode = "Manual"

    def exposure_auto(self) -> None:
        self.state.exposure_mode = "Full Auto"

    def inquiry_power(self) -> bool:
        return True

    def inquiry_focus_mode(self) -> str:
        return self.state.focus_mode

    def inquiry_exposure_mode(self) -> str:
        return self.state.exposure_mode

    def inquiry_white_balance_mode(self) -> str:
        return self.state.white_balance_mode


class DemoPreviewWorker(threading.Thread):
    def __init__(self, url: str, token: int, states: dict[str, DemoCameraState]) -> None:
        super().__init__(daemon=True, name=f"demo-preview-{token}")
        host = urlparse(url).hostname
        self.state = states[host]
        self.token = token
        self.signals = PreviewSignals()
        self.frame_buffer = LatestFrameBuffer()
        self.analysis_frame_buffer = LatestFrameBuffer()
        self._analysis_enabled = False
        self.published_frames = 0
        self._stopped = threading.Event()
        self._max_size = (640, 360)

    def stop(self) -> None:
        self._stopped.set()
        self.analysis_frame_buffer.clear()

    def set_analysis_enabled(self, enabled: bool) -> None:
        self._analysis_enabled = bool(enabled)
        if not enabled:
            self.analysis_frame_buffer.clear()

    def set_max_size(self, width: int, height: int) -> None:
        self._max_size = (max(1, width), max(1, height))

    def run(self) -> None:
        self.signals.status_changed.emit(self.token, "Simulated live preview")
        try:
            while not self._stopped.is_set():
                pan, tilt, zoom, _focus, _exposure = self.state.snapshot()
                width = max(320, min(640, self._max_size[0]))
                height = max(180, min(360, self._max_size[1]))
                image = QtGui.QImage(width, height, QtGui.QImage.Format_RGB32)
                image.fill(QtGui.QColor("#243443"))
                painter = QtGui.QPainter(image)
                painter.setRenderHint(QtGui.QPainter.Antialiasing)
                painter.fillRect(0, int(height * 0.67), width, height, QtGui.QColor("#36453b"))
                scale = 1.0 + zoom * 1.5
                for offset, color in ((-0.7, "#dc9b68"), (0.0, "#d4b08a"), (0.7, "#b98169")):
                    x = width * (0.5 + (offset - pan) * 0.55 * scale)
                    y = height * (0.52 - tilt * 0.45 * scale)
                    size = width * 0.11 * scale
                    painter.setPen(QtCore.Qt.NoPen)
                    painter.setBrush(QtGui.QColor(color))
                    painter.drawEllipse(QtCore.QRectF(x - size * 0.22, y - size, size * 0.44, size * 0.44))
                    painter.setBrush(QtGui.QColor("#596b78"))
                    painter.drawRoundedRect(QtCore.QRectF(x - size * 0.35, y - size * 0.47, size * 0.7, size), 8, 8)
                painter.setPen(QtGui.QPen(QtGui.QColor("#dbe9f0"), 2))
                painter.drawLine(width // 2 - 10, height // 2, width // 2 + 10, height // 2)
                painter.drawLine(width // 2, height // 2 - 10, width // 2, height // 2 + 10)
                painter.fillRect(0, 0, width, 30, QtGui.QColor(8, 16, 24, 210))
                painter.setPen(QtGui.QColor("white"))
                painter.drawText(10, 21, f"DEMO CAMERA {self.state.number}   PAN {pan:+.2f}   TILT {tilt:+.2f}   ZOOM {zoom:.2f}")
                painter.end()
                now = time.monotonic()
                self.frame_buffer.put(image, now)
                if self._analysis_enabled:
                    import numpy as np

                    self.analysis_frame_buffer.put(np.zeros((height, width, 3), dtype=np.uint8), now)
                self.published_frames += 1
                self._stopped.wait(0.05)
        finally:
            self.signals.finished.emit(self.token)


class DemoPoseModel:
    def __init__(self, states: dict[str, DemoCameraState], camera_hosts: dict[str, str]) -> None:
        self.states = states
        self.camera_hosts = camera_hosts

    def detect(self, _frame, camera_id: str) -> list[tuple[float, float, float, float, float]]:
        state = self.states[self.camera_hosts[camera_id]]
        pan, tilt, zoom, _focus, _exposure = state.snapshot()
        scale = 1.0 + zoom * 1.5
        boxes = []
        for offset in (-0.7, 0.0, 0.7):
            x = 0.5 + (offset - pan) * 0.55 * scale
            y = 0.52 - tilt * 0.45 * scale
            size = 0.11 * scale
            bbox = (
                max(0.0, x - size * 0.35), max(0.0, y - size),
                min(1.0, x + size * 0.35), min(1.0, y + size * 0.53),
            )
            if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                boxes.append((*bbox, 0.95))
        return boxes


def demo_profile():
    from hs_pose.multi_visca import ControllerProfile

    cameras = [
        Camera(str(number), f"Demo camera {number}", f"127.0.0.{number}", rtsp_url=f"rtsp://127.0.0.{number}/demo")
        for number in range(1, 5)
    ]
    return ControllerProfile(cameras=cameras, selected_camera_id="1")
