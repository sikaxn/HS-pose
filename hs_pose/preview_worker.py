"""Decode one RTSP camera in a background thread for the control desk."""

from __future__ import annotations

import os
import threading
import time
from typing import Callable

from PyQt5 import QtCore, QtGui

from hs_pose.frame_buffer import LatestFrameBuffer


DEFAULT_FFMPEG_CAPTURE_OPTIONS = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
ANALYSIS_MAX_SIZE = (640, 360)
ANALYSIS_INTERVAL_SECONDS = 1 / 15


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
        self._next_analysis_at = 0.0
        self.analysis_published_frames = 0
        # Use the same decoder for preview and tracking sessions so toggling
        # AI only changes analysis, never the live RTSP connection.
        self.decode_mode = "gstreamer"
        self._reconnect_requested = threading.Event()
        self.pipeline_lag_ms: float | None = None
        self.published_frames = 0
        self.decode_backend = ""
        self.active_decoder = ""
        self._diagnostics = None
        self._camera_id = ""
        self._camera_name = ""
        self.open_attempts = 0
        self.read_failures = 0
        self.last_frame_at: float | None = None
        self.last_pts: float | None = None

    def set_diagnostics(self, sink, camera_id: str, camera_name: str) -> None:
        self._diagnostics = sink
        self._camera_id = camera_id
        self._camera_name = camera_name

    def diagnostics_snapshot(self) -> dict:
        return {
            "backend": self.decode_backend,
            "decoder": self.active_decoder,
            "decode_mode": self.decode_mode,
            "pipeline_lag_ms": self.pipeline_lag_ms,
            "open_attempts": self.open_attempts,
            "read_failures": self.read_failures,
            "decoded_frames": self.published_frames,
            "analysis_frames": self.analysis_published_frames,
            "last_frame_at": self.last_frame_at,
            "last_pts": self.last_pts,
            "analysis_enabled": self._analysis_enabled,
        }

    def _log(self, event: str, **details) -> None:
        if self._diagnostics is not None:
            self._diagnostics.record(
                event, camera_id=self._camera_id, camera=self._camera_name,
                token=self.token, **details,
            )

    def stop(self) -> None:
        self._stopped.set()
        self.analysis_frame_buffer.clear()

    def set_analysis_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and not self._analysis_enabled:
            self._next_analysis_at = 0.0
        self._analysis_enabled = enabled
        if not enabled:
            self.analysis_frame_buffer.clear()

    def set_decode_mode(self, mode: str) -> None:
        if mode not in ("auto", "gstreamer", "cpu"):
            raise ValueError(f"Unknown preview decode mode: {mode}")
        if mode != self.decode_mode:
            self.decode_mode = mode
            self._reconnect_requested.set()

    def set_max_size(self, width: int, height: int) -> None:
        # A tuple assignment is atomic under the GIL; the decoder reads one
        # complete size even when the PyQt window is being resized.
        self._max_size = (max(1, width), max(1, height))

    def _open_capture(self, cv2):
        if self._capture_factory is not None:
            self.active_decoder = "custom"
            return self._capture_factory(self.url)

        # OpenCV reads these FFmpeg options when each capture opens. Keep a
        # caller-supplied override, and use one low-latency policy for every
        # preview thread in this process.
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", DEFAULT_FFMPEG_CAPTURE_OPTIONS)
        params = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1000,
        ]
        if self.decode_mode == "gstreamer":
            try:
                from hs_pose.gstreamer import GstPreviewCapture

                capture = GstPreviewCapture(self.url)
                self.decode_backend = (
                    "CPU GStreamer" if capture.active_decoder == "avdec_h264"
                    else "GPU GStreamer"
                )
                self.active_decoder = capture.active_decoder
                return capture
            except (ImportError, OSError) as exc:
                self._log(
                    "gstreamer_unavailable", error_type=type(exc).__name__,
                    detail=str(exc),
                )
                self.decode_mode = "cpu"
        if self.decode_mode == "auto" and os.name == "nt" and hasattr(cv2, "VIDEO_ACCELERATION_D3D11"):
            accelerated = None
            try:
                accelerated = cv2.VideoCapture(
                    self.url, cv2.CAP_FFMPEG,
                    [*params, cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11],
                )
                if accelerated.isOpened():
                    reported = accelerated.get(cv2.CAP_PROP_HW_ACCELERATION)
                    self.decode_backend = "GPU" if reported == cv2.VIDEO_ACCELERATION_D3D11 else "CPU"
                    self.active_decoder = (
                        "opencv_d3d11" if reported == cv2.VIDEO_ACCELERATION_D3D11
                        else "opencv_ffmpeg"
                    )
                    return accelerated
            except Exception:
                pass
            if accelerated is not None:
                try:
                    accelerated.release()
                except Exception:
                    pass

        self.decode_backend = "CPU"
        self.active_decoder = "opencv_ffmpeg"
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)

    def run(self) -> None:
        try:
            import cv2  # Keep video decoding and its import off the UI startup path.
        except ImportError:
            self.signals.status_changed.emit(self.token, "Preview needs opencv-python.")
            self.signals.finished.emit(self.token)
            return

        try:
            while not self._stopped.is_set():
                self._reconnect_requested.clear()
                self.frame_buffer.clear()
                self.analysis_frame_buffer.clear()
                capture = None
                try:
                    self.open_attempts += 1
                    open_started = time.monotonic()
                    self._log("connect_start", attempt=self.open_attempts)
                    self.signals.status_changed.emit(self.token, "Connecting to video…")
                    capture = self._open_capture(cv2)
                    if not capture.isOpened():
                        raise RuntimeError("RTSP stream could not be opened")
                    source = {}
                    getter = getattr(capture, "get", None)
                    if getter is not None:
                        for label, property_name in (
                            ("source_fps", "CAP_PROP_FPS"),
                            ("source_width", "CAP_PROP_FRAME_WIDTH"),
                            ("source_height", "CAP_PROP_FRAME_HEIGHT"),
                        ):
                            property_id = getattr(cv2, property_name, None)
                            if property_id is not None:
                                try:
                                    source[label] = round(float(getter(property_id)), 2)
                                except Exception:
                                    pass
                    self._log(
                        "connect_ok", backend=self.decode_backend, decoder=self.active_decoder,
                        open_ms=round((time.monotonic() - open_started) * 1000),
                        ffmpeg_options="default_low_latency" if self._capture_factory is None
                        and os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS") == DEFAULT_FFMPEG_CAPTURE_OPTIONS
                        else "custom_or_test", **source,
                    )
                    self.last_frame_at = None
                    self.last_pts = None
                    self.pipeline_lag_ms = None
                    backend = f" · {self.decode_backend}" if self.decode_backend else ""
                    self.signals.status_changed.emit(self.token, f"Live preview{backend}")
                    period_started = time.monotonic()
                    period_frames = 0
                    period_analysis_frames = 0
                    max_read_ms = 0.0
                    max_gap_ms = 0.0
                    pts_gaps = 0
                    while not self._stopped.is_set():
                        if self._reconnect_requested.is_set():
                            break
                        read_started = time.monotonic()
                        ok, frame = capture.read()
                        self.pipeline_lag_ms = getattr(capture, "pipeline_lag_ms", None)
                        if not ok or frame is None:
                            self.read_failures += 1
                            raise RuntimeError("RTSP stream stopped")
                        now = time.monotonic()
                        read_ms = (now - read_started) * 1000
                        max_read_ms = max(max_read_ms, read_ms)
                        if self.last_frame_at is not None:
                            gap_ms = (now - self.last_frame_at) * 1000
                            max_gap_ms = max(max_gap_ms, gap_ms)
                            if gap_ms > 250:
                                self._log("decode_stall", gap_ms=round(gap_ms), backend=self.decode_backend)
                        self.last_frame_at = now
                        if getter is not None and hasattr(cv2, "CAP_PROP_PTS"):
                            try:
                                pts = float(getter(cv2.CAP_PROP_PTS))
                                if self.last_pts is not None and pts - self.last_pts > 1.5:
                                    pts_gaps += 1
                                self.last_pts = pts
                            except Exception:
                                pass
                        # Inference runs at most 15 times a second. Resize its
                        # separate input before publishing it so decoding does
                        # not copy a full preview frame on every video frame.
                        source_height, source_width = frame.shape[:2]
                        if self._analysis_enabled and now >= self._next_analysis_at:
                            analysis_scale = min(
                                1.0,
                                ANALYSIS_MAX_SIZE[0] / source_width,
                                ANALYSIS_MAX_SIZE[1] / source_height,
                            )
                            if analysis_scale < 1.0:
                                analysis = cv2.resize(
                                    frame,
                                    (max(1, round(source_width * analysis_scale)),
                                     max(1, round(source_height * analysis_scale))),
                                    interpolation=cv2.INTER_AREA,
                                )
                            else:
                                analysis = frame.copy()
                            self.analysis_frame_buffer.put(analysis, now)
                            self.analysis_published_frames += 1
                            period_analysis_frames += 1
                            self._next_analysis_at = now + ANALYSIS_INTERVAL_SECONDS

                        # Replace the buffered preview frame on every decode.
                        # The UI draws only the newest one, without a queue.
                        max_width, max_height = self._max_size
                        scale = min(1.0, max_width / source_width, max_height / source_height)
                        if scale < 1.0:
                            frame = cv2.resize(
                                frame,
                                (max(1, round(source_width * scale)), max(1, round(source_height * scale))),
                                interpolation=cv2.INTER_AREA,
                            )
                        height, width, channels = frame.shape
                        if hasattr(QtGui.QImage, "Format_BGR888"):
                            image = QtGui.QImage(
                                frame.data, width, height, width * channels, QtGui.QImage.Format_BGR888
                            ).copy()
                        else:
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            image = QtGui.QImage(
                                rgb.data, width, height, width * channels, QtGui.QImage.Format_RGB888
                            ).copy()
                        self.frame_buffer.put(image, now)
                        self.published_frames += 1
                        period_frames += 1
                        elapsed = now - period_started
                        if elapsed >= 5.0:
                            self._log(
                                "decode_summary", backend=self.decode_backend,
                                decoder=self.active_decoder,
                                fps=round(period_frames / elapsed, 1),
                                max_read_ms=round(max_read_ms),
                                max_frame_gap_ms=round(max_gap_ms),
                                pts_gaps=pts_gaps, last_pts=self.last_pts,
                                source_width=source_width, source_height=source_height,
                                analysis_enabled=self._analysis_enabled,
                                analysis_fps=round(period_analysis_frames / elapsed, 1),
                                pipeline_lag_ms=round(self.pipeline_lag_ms)
                                if self.pipeline_lag_ms is not None else None,
                            )
                            period_started = now
                            period_frames = 0
                            period_analysis_frames = 0
                            max_read_ms = 0.0
                            max_gap_ms = 0.0
                            pts_gaps = 0
                except Exception as exc:
                    if not self._stopped.is_set() and not self._reconnect_requested.is_set():
                        self._log(
                            "connect_or_read_failed", backend=self.decode_backend,
                            error_type=type(exc).__name__,
                            detail=str(exc) if isinstance(exc, RuntimeError) else "",
                            decoded_frames=self.published_frames,
                        )
                        self.signals.status_changed.emit(
                            self.token, "Preview unavailable. Retrying… Check the RTSP URL."
                        )
                finally:
                    if capture is not None:
                        try:
                            capture.release()
                        except Exception:
                            pass
                if self._reconnect_requested.is_set():
                    self._log("decode_mode_change", mode=self.decode_mode)
                    continue
                if self._stopped.wait(self._retry_seconds):
                    break
        finally:
            self._log("worker_stopped", decoded_frames=self.published_frames)
            self.signals.finished.emit(self.token)
