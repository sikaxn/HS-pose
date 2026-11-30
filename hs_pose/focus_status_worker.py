"""Read autofocus and exposure state without blocking the Qt event loop."""

from __future__ import annotations

import threading
from typing import Callable

from PyQt5 import QtCore

from hs_pose.multi_visca import Camera
from hs_pose.visca_over_ip import ViscaOverIpClient


class FocusStatusSignals(QtCore.QObject):
    changed = QtCore.pyqtSignal(str, int, object)
    exposure_changed = QtCore.pyqtSignal(str, int, object)
    white_balance_changed = QtCore.pyqtSignal(str, int, object)


class FocusStatusWorker(threading.Thread):
    def __init__(
        self, camera: Camera, token: int,
        client_factory: Callable[[Camera], ViscaOverIpClient] | None = None,
        interval: float = 2.0,
    ) -> None:
        super().__init__(daemon=True, name=f"focus-status-{camera.id[:8]}")
        self.camera = camera
        self.token = token
        self.signals = FocusStatusSignals()
        self._client_factory = client_factory or (
            lambda item: ViscaOverIpClient(item.host, item.port, timeout=0.3)
        )
        self._interval = interval
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        client = self._client_factory(self.camera)
        while not self._stop_event.is_set():
            try:
                mode = client.inquiry_focus_mode()
            except (OSError, TimeoutError, ValueError):
                mode = None
            if not self._stop_event.is_set():
                self.signals.changed.emit(self.camera.id, self.token, mode)
            try:
                exposure_mode = client.inquiry_exposure_mode()
            except (OSError, TimeoutError, ValueError):
                exposure_mode = None
            if not self._stop_event.is_set():
                self.signals.exposure_changed.emit(self.camera.id, self.token, exposure_mode)
            try:
                white_balance_mode = client.inquiry_white_balance_mode()
            except (OSError, TimeoutError, ValueError, AttributeError):
                white_balance_mode = None
            if not self._stop_event.is_set():
                self.signals.white_balance_changed.emit(self.camera.id, self.token, white_balance_mode)
            self._stop_event.wait(self._interval)
