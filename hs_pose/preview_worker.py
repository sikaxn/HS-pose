"""Decode one RTSP camera in a background thread for the control desk."""

from __future__ import annotations

import threading
import time
from typing import Callable

from PyQt5 import QtCore, QtGui

from hs_pose.frame_buffer import LatestFrameBuffer


class PreviewSignals(QtCore.QObject):
    status_changed = QtCore.pyqtSignal(int, str)
    finished = QtCore.pyqtSignal(int)


class PreviewWorker(threading.Thread):
    def __init__(
        self,
        url: str,
        token: int,
        capture_factory: Callable[[str], object] | None = None,
        retry_seconds: float = 2.0,
        max_size: tuple[int, int] = (1280, 720),
    ) -> None:
        super().__init__(name=f"visca-preview-{token}", daemon=True)
        self.url = url
        self.token = token
        self.signals = PreviewSignals()
        self._capture_factory = capture_factory
        self._retry_seconds = retry_seconds
        self._stopped = threading.Event()
        self._max_size = max_size
        self.frame_buffer = LatestFrameBuffer()
        self.analysis_frame_buffer = LatestFrameBuffer()
        self._analysis_enabled = False
        self.published_frames = 0

    def stop(self) -> None:
        self._stopped.set()
        self.analysis_frame_buffer.clear()

    def set_analysis_enabled(self, enabled: bool) -> None:
        self._analysis_enabled = bool(enabled)
        if not enabled:
            self.analysis_frame_buffer.clear()

    def set_max_size(self, width: int, height: int) -> None:
        # A tuple assignment is atomic under the GIL; the decoder reads one
        # complete size even when the PyQt window is being resized.
        self._max_size = (max(1, width), max(1, height))

    def run(self) -> None:
        try:
            import cv2  # Keep video decoding and its import off the UI startup path.
        except ImportError:
            self.signals.status_changed.emit(self.token, "Preview needs opencv-python.")
            self.signals.finished.emit(self.token)
            return

        try:
            while not self._stopped.is_set():
                self.frame_buffer.clear()
                self.analysis_frame_buffer.clear()
                capture = None
                try:
                    self.signals.status_changed.emit(self.token, "Connecting to video…")
                    capture = (
                        self._capture_factory(self.url)
                        if self._capture_factory is not None
                        else cv2.VideoCapture(
                            self.url,
                            cv2.CAP_FFMPEG,
                            [
                                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500,
                                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1000,
                            ],
                        )
                    )
                    if not capture.isOpened():
                        raise RuntimeError("RTSP stream could not be opened")
                    self.signals.status_changed.emit(self.token, "Live preview")
                    while not self._stopped.is_set():
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            raise RuntimeError("RTSP stream stopped")
                        now = time.monotonic()
                        # Replace the buffered frame on every decode. The UI
                        # draws only the newest one, without a frame queue.
                        height, width = frame.shape[:2]
                        max_width, max_height = self._max_size
                        scale = min(1.0, max_width / width, max_height / height)
                        if scale < 1.0:
                            frame = cv2.resize(
                                frame,
                                (max(1, round(width * scale)), max(1, round(height * scale))),
                                interpolation=cv2.INTER_AREA,
                            )
                        if self._analysis_enabled:
                            self.analysis_frame_buffer.put(frame.copy(), now)
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        height, width, channels = rgb.shape
                        image = QtGui.QImage(
                            rgb.data, width, height, width * channels, QtGui.QImage.Format_RGB888
                        ).copy()
                        self.frame_buffer.put(image, now)
                        self.published_frames += 1
                except Exception:
                    if not self._stopped.is_set():
                        self.signals.status_changed.emit(
                            self.token, "Preview unavailable. Retrying… Check the RTSP URL."
                        )
                finally:
                    if capture is not None:
                        try:
                            capture.release()
                        except Exception:
                            pass
                if self._stopped.wait(self._retry_seconds):
                    break
        finally:
            self.signals.finished.emit(self.token)
