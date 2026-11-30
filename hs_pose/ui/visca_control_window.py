"""Standalone PyQt control desk for multiple VISCA-over-IP cameras."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Callable

from PyQt5 import QtCore, QtGui, QtWidgets

from hs_pose.joystick_input import JoystickDevice, JoystickInput
from hs_pose.focus_status_worker import FocusStatusWorker
from hs_pose.multi_visca import (
    Camera, ControllerProfile, JoystickMapping, Motion, PROFILE_PATH, ViscaRouter,
    LEGACY_BUTTON_FIELDS, PRESET_SLOTS,
    button_down, farmstick_mapping, load_profile, motion_from_joystick, save_profile,
)
from hs_pose.command_dispatcher import CameraCommandDispatcher
from hs_pose.companion_integration import CompanionMonitor
from hs_pose.http_api import HttpApiServer
from hs_pose.multi_camera_tracking import POSE_SKELETON, PoseModel, TrackingCoordinator
from hs_pose.preview_worker import PreviewWorker
from hs_pose.preview_diagnostics import PreviewDiagnostics
from hs_pose.visca_over_ip import ViscaOverIpClient, WHITE_BALANCE_MODES
from hs_pose.ui.control_settings_dialog import ControlSettingsDialog, HOLD_ACTIONS
from hs_pose.ui.dark_theme import apply_dark_theme


MAX_CAMERAS = 4


class PreviewWidget(QtWidgets.QWidget):
    """Draw the latest frame with its aspect ratio intact."""

    size_changed = QtCore.pyqtSignal(int, int)
    clicked = QtCore.pyqtSignal()
    clicked_at = QtCore.pyqtSignal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(200, 150)
        self._image = QtGui.QImage()
        self._message = "Select a camera to preview"
        self._candidates: list[dict] = []
        self._selected_target_id: int | None = None
        self._tracked_target_id: int | None = None
        self._show_skeleton = False

    def set_tracking(self, state: dict | None) -> None:
        state = state or {}
        self._candidates = state.get("candidates", [])
        self._selected_target_id = state.get("selected_candidate_id")
        self._tracked_target_id = state.get("target_id")
        self._show_skeleton = bool(state.get("show_skeleton", False))
        self.update()

    def set_frame(self, image: QtGui.QImage) -> None:
        self._image = image
        self._message = ""
        self.update()

    def set_message(self, message: str) -> None:
        self._image = QtGui.QImage()
        self._message = message
        self.update()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        self.size_changed.emit(self.width(), self.height())
        super().resizeEvent(event)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.clicked.emit()
            rect = self._image_rect()
            if not rect.isNull() and rect.contains(event.pos()):
                self.clicked_at.emit(
                    (event.x() - rect.x()) / rect.width(),
                    (event.y() - rect.y()) / rect.height(),
                )
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("#111820"))
        if self._image.isNull():
            painter.setPen(QtGui.QColor("#dce5ed"))
            painter.drawText(self.rect().adjusted(18, 18, -18, -18),
                             QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self._message)
            return
        target = self._image_rect()
        painter.drawImage(target, self._image)
        self._paint_targets(painter, target)

    def _image_rect(self) -> QtCore.QRect:
        if self._image.isNull():
            return QtCore.QRect()
        size = self._image.size().scaled(self.size(), QtCore.Qt.KeepAspectRatio)
        return QtCore.QRect(
            (self.width() - size.width()) // 2,
            (self.height() - size.height()) // 2,
            size.width(), size.height(),
        )

    def _paint_targets(self, painter: QtGui.QPainter, rect: QtCore.QRect) -> None:
        painter.save()
        target_font = painter.font()
        target_font.setPointSize(11)
        target_font.setBold(True)
        painter.setFont(target_font)
        for candidate in self._candidates:
            x1, y1, x2, y2 = candidate["bbox"]
            target = QtCore.QRectF(
                rect.x() + x1 * rect.width(), rect.y() + y1 * rect.height(),
                (x2 - x1) * rect.width(), (y2 - y1) * rect.height(),
            )
            target_id = candidate["id"]
            color = "#47dd75" if target_id == self._tracked_target_id else (
                "#ffd05a" if target_id == self._selected_target_id else "#7dd7f7"
            )
            if self._show_skeleton:
                points = candidate.get("keypoints", ())
                visible = {
                    index: QtCore.QPointF(rect.x() + point[0] * rect.width(),
                                          rect.y() + point[1] * rect.height())
                    for index, point in enumerate(points)
                    if len(point) >= 3 and point[2] >= 0.5
                }
                painter.setPen(QtGui.QPen(QtGui.QColor(color), 2))
                for start, end in POSE_SKELETON:
                    if start in visible and end in visible:
                        painter.drawLine(visible[start], visible[end])
                painter.setPen(QtCore.Qt.NoPen)
                painter.setBrush(QtGui.QColor(color))
                for point in visible.values():
                    painter.drawEllipse(point, 3, 3)
            painter.setPen(QtGui.QPen(QtGui.QColor(color), 3 if target_id in (
                self._tracked_target_id, self._selected_target_id
            ) else 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRect(target)
            painter.fillRect(QtCore.QRectF(target.left(), target.top(), 86, 30), QtGui.QColor(color))
            painter.setPen(QtGui.QColor("#15202b"))
            painter.drawText(QtCore.QRectF(target.left() + 5, target.top(), 80, 30),
                             QtCore.Qt.AlignVCenter, f"Person {target_id}")
        painter.restore()

class CameraPreviewTile(QtWidgets.QFrame):
    selected = QtCore.pyqtSignal(str)
    stop_requested = QtCore.pyqtSignal(str)
    reconnect_requested = QtCore.pyqtSignal(str)
    size_changed = QtCore.pyqtSignal(str, int, int)
    target_clicked = QtCore.pyqtSignal(str, float, float)

    def __init__(self, slot: int) -> None:
        super().__init__()
        self.slot = slot
        self.camera_id: str | None = None
        self.setObjectName("cameraPreviewTile")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        header = QtWidgets.QHBoxLayout()
        self.title_button = QtWidgets.QPushButton()
        self.title_button.setFlat(True)
        self.title_button.setMinimumHeight(46)
        self.title_button.setStyleSheet("text-align: left; font-weight: bold; font-size: 12pt;")
        self.title_button.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.af_label = QtWidgets.QLabel("AF ?")
        self.af_label.setMinimumWidth(82)
        self.af_label.setMinimumHeight(42)
        self.af_label.setAlignment(QtCore.Qt.AlignCenter)
        self.af_label.setStyleSheet("font-size: 13pt; font-weight: bold;")
        self.af_label.setToolTip("Autofocus state reported by the camera")
        self.iris_label = QtWidgets.QLabel("IRIS ?\nWB ?\nGAIN ?")
        self.iris_label.setMinimumWidth(116)
        self.iris_label.setMinimumHeight(74)
        self.iris_label.setAlignment(QtCore.Qt.AlignCenter)
        self.iris_label.setStyleSheet("font-size: 12pt; font-weight: bold;")
        self.iris_label.setToolTip("Iris, white balance, and gain state reported by the camera")
        self._exposure_mode: str | None = None
        self._white_balance_mode: str | None = None
        self.reconnect_button = QtWidgets.QPushButton("↻")
        self.reconnect_button.setToolTip("Reconnect this camera preview")
        self.reconnect_button.setFixedSize(40, 40)
        self.stop_motion_button = QtWidgets.QPushButton("■")
        self.stop_motion_button.setToolTip("Stop motion on this camera")
        self.stop_motion_button.setFixedSize(40, 40)
        self.stop_motion_button.setStyleSheet("color: #f06c57; font-weight: bold; font-size: 14pt;")
        header.addWidget(self.title_button, 1)
        header.addWidget(self.stop_motion_button)
        header.addWidget(self.reconnect_button)
        layout.addLayout(header)

        self.preview_widget = PreviewWidget()
        layout.addWidget(self.preview_widget, 1)

        self.selection_label = QtWidgets.QLabel("STANDBY")
        self.selection_label.setAlignment(QtCore.Qt.AlignCenter)
        self.selection_label.setMinimumHeight(38)
        layout.addWidget(self.selection_label)

        status_row = QtWidgets.QHBoxLayout()
        status_row.addWidget(self.af_label, 1)
        status_row.addWidget(self.iris_label, 1)
        layout.addLayout(status_row)

        flags_row = QtWidgets.QHBoxLayout()
        flags_row.setSpacing(4)
        self.motion_label = QtWidgets.QLabel()
        self.tally_labels = {name: QtWidgets.QLabel(name) for name in ("PGM", "PVW", "MON")}
        for badge in (self.motion_label, *self.tally_labels.values()):
            badge.setAlignment(QtCore.Qt.AlignCenter)
            badge.setMinimumHeight(38)
            flags_row.addWidget(badge, 1)
        layout.addLayout(flags_row)
        self._moving: bool | None = None
        self._tally_flags: set[str] | None = None
        self.set_moving(False)
        self.set_tally([])

        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(27)
        self.status_label.setStyleSheet("color: #E4EBF3; font-weight: bold; font-size: 11pt;")
        layout.addWidget(self.status_label)
        self.tracking_label = QtWidgets.QLabel("AI off")
        self.tracking_label.setMinimumHeight(30)
        self.tracking_label.setStyleSheet(
            "background: #3B4653; color: white; border-radius: 3px; "
            "padding: 4px 8px; font-weight: bold; font-size: 11pt;"
        )
        layout.addWidget(self.tracking_label)

        self.title_button.clicked.connect(self._emit_selected)
        self.preview_widget.clicked.connect(self._emit_selected)
        self.preview_widget.clicked_at.connect(self._emit_target_clicked)
        self.preview_widget.size_changed.connect(self._emit_size_changed)
        self.reconnect_button.clicked.connect(self._emit_reconnect)
        self.stop_motion_button.clicked.connect(self._emit_stop)
        self.set_camera(None)

    def set_camera(self, camera: Camera | None) -> None:
        previous_id = self.camera_id
        self.camera_id = camera.id if camera else None
        self._camera_title = (
            f"{self.slot + 1}  {camera.name}" if camera
            else f"{self.slot + 1}  Camera not configured"
        )
        self.title_button.setText(self._camera_title)
        self.title_button.setToolTip(f"{camera.name} · {camera.host}" if camera else "")
        self.title_button.setEnabled(camera is not None)
        self.reconnect_button.setEnabled(camera is not None and bool(camera.rtsp_url))
        self.stop_motion_button.setEnabled(camera is not None)
        if previous_id != self.camera_id or camera is None:
            message = "Connecting to video…" if camera and camera.rtsp_url else (
                "Edit this camera to add an RTSP URL." if camera else "Add a camera to fill this slot."
            )
            self.preview_widget.set_message(message)
            self.status_label.setText(message if camera else "Empty slot")
            self.set_af_mode(None)
            self.set_exposure_mode(None)
            self.set_white_balance_mode(None)
            self.set_moving(False)
            self.preview_widget.set_tracking(None)
            self.set_tally([])

    def set_af_mode(self, mode: str | None) -> None:
        if mode == "Auto":
            self.af_label.setText("AF ON")
            self.af_label.setStyleSheet("background: #187E58; color: white; font-weight: bold; font-size: 13pt; border-radius: 3px; padding: 3px;")
        elif mode == "Manual":
            self.af_label.setText("AF OFF")
            self.af_label.setStyleSheet("background: #AD5621; color: white; font-weight: bold; font-size: 13pt; border-radius: 3px; padding: 3px;")
        else:
            self.af_label.setText("AF ?")
            self.af_label.setStyleSheet("background: #52606D; color: white; font-weight: bold; font-size: 13pt; border-radius: 3px; padding: 3px;")

    def set_exposure_mode(self, mode: str | None) -> None:
        self._exposure_mode = mode
        self._render_lens_badge()

    def set_white_balance_mode(self, mode: str | None) -> None:
        self._white_balance_mode = mode
        self._render_lens_badge()

    def _render_lens_badge(self) -> None:
        mode = self._exposure_mode
        if mode in ("Full Auto", "Shutter Priority"):
            iris, gain = "AUTO", "AUTO"
        elif mode == "Iris Priority":
            iris, gain = "MANUAL", "AUTO"
        elif mode == "Manual":
            iris, gain = "MANUAL", "MANUAL"
        else:
            iris, gain = "?", "?"
        wb = (self._white_balance_mode or "?").upper()
        if iris == "MANUAL" or gain == "MANUAL" or wb == "MANUAL":
            color = "#AD5621"
        elif iris == "?" or wb == "?":
            color = "#52606D"
        elif wb in ("AUTO", "ATW"):
            color = "#187E58"
        else:
            color = "#285B91"
        self.iris_label.setText(f"IRIS {iris}\nWB {wb}\nGAIN {gain}")
        self.iris_label.setStyleSheet(
            f"background: {color}; color: white; font-weight: bold; font-size: 12pt; border-radius: 3px; padding: 3px;"
        )
        self.iris_label.setToolTip(
            f"Exposure mode: {mode or 'unavailable'}. White balance: {self._white_balance_mode or 'unavailable'}. "
            f"Iris: {iris.lower()}; gain: {gain.lower()}."
        )

    def set_selection_state(self, active: bool, pending: bool, stick_protected: bool = False) -> None:
        if pending:
            self.setStyleSheet(
                "QFrame#cameraPreviewTile { border: 4px solid #f4a340; border-radius: 5px; }"
            )
            label, color = f"NEXT CAMERA {self.slot + 1}", "#8A5D16"
        elif active:
            self.setStyleSheet(
                "QFrame#cameraPreviewTile { border: 4px solid #27a8ff; border-radius: 5px; }"
            )
            label, color = (
                ("CENTER JOYSTICK · PTZ PROTECTED", "#A43A38") if stick_protected
                else (f"ACTIVE CAMERA {self.slot + 1}", "#195B91")
            )
        else:
            self.setStyleSheet(
                "QFrame#cameraPreviewTile { border: 2px solid #65717c; border-radius: 5px; }"
            )
            label, color = (
                (f"CAMERA {self.slot + 1} · STANDBY", "#3B4653") if self.camera_id else
                (f"CAMERA {self.slot + 1} · UNUSED", "#3B4653")
            )
        self.title_button.setText(self._camera_title)
        if self.selection_label.text() != label:
            self.selection_label.setText(label)
        if self.selection_label.property("statusColor") != color:
            self.selection_label.setProperty("statusColor", color)
            self.selection_label.setStyleSheet(
                f"background: {color}; color: white; font-weight: bold; "
                "font-size: 12pt; border-radius: 3px; padding: 4px;"
            )

    def set_moving(self, moving: bool) -> None:
        if self._moving == moving:
            return
        self._moving = moving
        self.motion_label.setText("MOVING" if moving else "STILL")
        color = "#A43A38" if moving else "#3B4653"
        self.motion_label.setStyleSheet(
            f"background: {color}; color: white; font-weight: bold; "
            "font-size: 11pt; border-radius: 3px;"
        )

    def set_tally(self, flags: list[str]) -> None:
        visible = set(flags)
        if self._tally_flags == visible:
            return
        self._tally_flags = visible
        colors = {"PGM": "#B52D33", "PVW": "#187E58", "MON": "#8A5D16"}
        for name, badge in self.tally_labels.items():
            active = name in visible
            background = colors[name] if active else "#2C3037"
            foreground = "white" if active else "#B1BBC6"
            badge.setStyleSheet(
                f"background: {background}; color: {foreground}; font-weight: bold; "
                "font-size: 11pt; border-radius: 3px;"
            )
            badge.setToolTip(f"{name} tally {'active' if active else 'inactive'}")

    def _emit_selected(self) -> None:
        if self.camera_id:
            self.selected.emit(self.camera_id)

    def _emit_reconnect(self) -> None:
        if self.camera_id:
            self.reconnect_requested.emit(self.camera_id)

    def _emit_stop(self) -> None:
        if self.camera_id:
            self.stop_requested.emit(self.camera_id)

    def _emit_size_changed(self, width: int, height: int) -> None:
        if self.camera_id:
            self.size_changed.emit(self.camera_id, width, height)

    def _emit_target_clicked(self, x: float, y: float) -> None:
        if self.camera_id:
            self.target_clicked.emit(self.camera_id, x, y)


def _spin(minimum: int, maximum: int, value: int, tooltip: str = "") -> QtWidgets.QSpinBox:
    spin = QtWidgets.QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setToolTip(tooltip)
    return spin


class ViscaControlWindow(QtWidgets.QMainWindow):
    def __init__(
        self,
        profile_path: Path = PROFILE_PATH,
        joystick: JoystickInput | None = None,
        router: ViscaRouter | None = None,
        preview_factory: Callable[[str, int], PreviewWorker] | None = None,
        status_client_factory: Callable[[Camera], object] | None = None,
        tracking_model_factory: Callable[[], object] = PoseModel,
    ) -> None:
        super().__init__()
        apply_dark_theme(QtWidgets.QApplication.instance())
        self.setWindowTitle("VISCA Camera Control")
        self.resize(1760, 960)
        self.profile_path = profile_path
        self.profile: ControllerProfile = load_profile(profile_path)
        self.router = router if isinstance(router, CameraCommandDispatcher) else CameraCommandDispatcher(router)
        self.router.set_cameras(self.profile.cameras)
        self.router.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
        self.tracking = TrackingCoordinator(self.router, model_factory=tracking_model_factory)
        self.tracking.configure_cameras([camera.id for camera in self.profile.cameras])
        self.tracking.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
        self.tracking.set_options(
            use_face=self.profile.tracking.use_face,
            anchor_mode=self.profile.tracking.anchor_mode,
            sensitivity=self.profile.tracking.sensitivity,
            show_skeleton=self.profile.tracking.show_skeleton,
            use_zoom=self.profile.tracking.use_zoom,
        )
        self.companion_monitor = CompanionMonitor(self.profile.companion)
        self._remote_selection_sync = False
        self._last_control_epoch = self.router.control_epoch
        self._api_server: HttpApiServer | None = None
        self.joystick = joystick or JoystickInput()
        self._preview_factory = preview_factory or PreviewWorker
        self._status_client_factory = status_client_factory
        self._preview_workers: dict[int, PreviewWorker] = {}
        self._preview_token = 0
        self._preview_tokens_by_camera: dict[str, int] = {}
        self._preview_camera_by_token: dict[int, str] = {}
        self._preview_urls_by_camera: dict[str, str] = {}
        self._preview_tiles_by_camera: dict[str, CameraPreviewTile] = {}
        self._last_preview_timestamps: dict[str, float] = {}
        self._preview_fps_started: dict[str, float] = {}
        self._preview_frames_drawn: dict[str, int] = {}
        self._preview_displayed_total: dict[str, int] = {}
        self._preview_recent_frames: dict[str, deque] = {}
        self._preview_last_ui_fps: dict[str, float] = {}
        self._preview_diag_last_at: dict[str, float] = {}
        self._preview_diag_last_counts: dict[str, tuple[int, int]] = {}
        self.preview_diagnostics: PreviewDiagnostics | None = None
        if self.profile.preview_logging_enabled:
            try:
                self.preview_diagnostics = PreviewDiagnostics(profile_path)
                self.preview_diagnostics.record("app_started", camera_count=len(self.profile.cameras))
            except OSError:
                self.profile.preview_logging_enabled = False
        self._pending_camera_id: str | None = None
        self._focus_workers: dict[str, FocusStatusWorker] = {}
        self._focus_tokens: dict[str, int] = {}
        self._focus_token = 0
        self._af_modes: dict[str, str | None] = {}
        self._exposure_modes: dict[str, str | None] = {}
        self._white_balance_modes: dict[str, str | None] = {}
        self._mapping_dialog: ControlSettingsDialog | None = None
        self._devices: list[JoystickDevice] = []
        self._device_index: int | None = None
        self._last_axes: list[float] = []
        self._last_buttons: list[bool] = []
        self._companion_last_buttons: list[bool] | None = None
        self._connected = False
        self._farmstick_mode: str | None = None
        self._takeover_pending = True
        self._takeover_axes: list[float] | None = None
        self._takeover_buttons: list[bool] | None = None
        self._stick_protection_reason: str | None = None
        self._notice_message = ""
        self._notice_level = "warning"
        self._notice_until = 0.0
        self._last_companion_error = ""
        self._manual: set[str] = set()
        self._manual_focus: str | None = None
        self._manual_focus_source: str | None = None
        self._joystick_neutral_since: dict[str, float] = {}
        self._pressed_keyboard: dict[int, str] = {}
        self._keyboard_hold_sequences: dict[str, str] = {}
        self._keyboard_speed_holds: set[str] = set()
        self._preset_operation: str | None = None
        self._preset_armed_camera_id: str | None = None
        self._preset_hold_button: int | None = None
        self._preset_hold_slot: str | None = None
        self._preset_hold_started = 0.0
        self._preset_notice = ""
        self._preset_notice_until = 0.0
        self._preview_layout_signature: tuple | None = None

        self._build_ui()
        self._load_mapping()
        self._connect_signals()
        self._apply_view_preferences()
        self._update_preset_prompt()
        self._remote_selection_sync = True
        try:
            self._refresh_camera_list(self.profile.selected_camera_id)
        finally:
            self._remote_selection_sync = False
        self._refresh_devices()

        self.poll_timer = QtCore.QTimer(self)
        self.poll_timer.timeout.connect(self._poll)
        self.poll_timer.start(40)
        self.device_timer = QtCore.QTimer(self)
        self.device_timer.timeout.connect(self._refresh_devices)
        self.device_timer.start(1500)
        self.preview_timer = QtCore.QTimer(self)
        self.preview_timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.preview_timer.timeout.connect(self._draw_preview_frame)
        self.preview_timer.start(10)
        self.motion_timer = QtCore.QTimer(self)
        self.motion_timer.timeout.connect(self._refresh_motion_state)
        self.motion_timer.start(100)
        self.companion_monitor.start()
        self._start_api()
        self.ai_startup_timer = QtCore.QTimer(self)
        self.ai_startup_timer.setSingleShot(True)
        self.ai_startup_timer.timeout.connect(self._start_ai_after_delay)
        self._ai_startup_pending = self.profile.load_ai_on_startup
        if self._ai_startup_pending:
            self.ai_startup_timer.start(10_000)

    def _build_ui(self) -> None:
        toolbar = self.addToolBar("View")
        toolbar.setObjectName("viewToolbar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        view_menu = QtWidgets.QMenu(self)
        self.controls_action = view_menu.addAction("Show control palette")
        self.empty_cameras_action = view_menu.addAction("Show empty slots")
        for action, checked in (
            (self.controls_action, self.profile.show_controls),
            (self.empty_cameras_action, self.profile.show_empty_cameras),
        ):
            action.setCheckable(True)
            action.setChecked(checked)
        view_menu.addSeparator()
        self.mark_preview_glitch_action = view_menu.addAction(
            "Mark preview glitch (Ctrl+Shift+G)"
        )
        self.mark_preview_glitch_action.setEnabled(self.preview_diagnostics is not None)
        self.open_preview_log_action = view_menu.addAction("Open preview log")
        view_button = QtWidgets.QToolButton()
        view_button.setText("View")
        view_button.setMenu(view_menu)
        view_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        toolbar.addWidget(view_button)
        toolbar.addSeparator()
        self.map_controller_action = toolbar.addAction("Options")
        self.map_controller_action.setToolTip("Cameras, controller, presets, AI, Companion, API and display options")
        self.log_button = QtWidgets.QPushButton()
        self.log_button.setCheckable(True)
        self.log_button.setChecked(self.preview_diagnostics is not None)
        self.log_button.setToolTip("Toggle preview diagnostic logging and glitch capture")
        toolbar.addWidget(self.log_button)
        self._update_log_button()
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        toolbar.addWidget(spacer)
        self.active_camera_label = QtWidgets.QLabel("No camera selected")
        self.active_camera_label.setContentsMargins(8, 0, 8, 0)
        self.active_camera_label.setMaximumWidth(280)
        self.statusBar().addPermanentWidget(self.active_camera_label)
        self.api_status_label = QtWidgets.QLabel("API off")
        self.api_status_label.setContentsMargins(8, 0, 0, 0)
        self.statusBar().addPermanentWidget(self.api_status_label)
        self.ai_status_label = QtWidgets.QLabel("AI off")
        self.ai_status_label.setContentsMargins(8, 0, 0, 0)
        self.statusBar().addPermanentWidget(self.ai_status_label)
        self.companion_status_label = QtWidgets.QLabel("Companion off")
        self.companion_status_label.setContentsMargins(8, 0, 0, 0)
        self.statusBar().addPermanentWidget(self.companion_status_label)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QHBoxLayout(central)

        # The list remains an internal selection model. Camera management is in Options.
        self.camera_list = QtWidgets.QListWidget(central)
        self.camera_list.hide()

        right_side = QtWidgets.QWidget()
        right_stack = QtWidgets.QHBoxLayout(right_side)
        right_stack.setContentsMargins(0, 0, 0, 0)

        preview_group = QtWidgets.QGroupBox("Live camera previews")
        self.preview_group = preview_group
        preview_group.installEventFilter(self)
        preview_layout = QtWidgets.QVBoxLayout(preview_group)
        self.preview_layout = preview_layout
        preview_header = QtWidgets.QHBoxLayout()
        self.ai_action = QtWidgets.QPushButton("AI OFF")
        self.ai_action.setCheckable(True)
        self.ai_action.setToolTip("Enable or disable person tracking")
        preview_header.addWidget(self.ai_action)
        self.authority_action = QtWidgets.QPushButton("KEYPAD OFF")
        self.authority_action.setCheckable(True)
        self.authority_action.setToolTip("Give the external PTZ keypad control")
        preview_header.addWidget(self.authority_action)
        grid_hint = QtWidgets.QLabel("Click a preview to select · blue: active · orange: queued")
        grid_hint.setWordWrap(True)
        grid_hint.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        preview_header.addWidget(grid_hint, 1)
        self.notice_banner = QtWidgets.QLabel()
        self.notice_banner.setMinimumHeight(40)
        self.notice_banner.setMinimumWidth(260)
        self.notice_banner.setMaximumWidth(400)
        self.notice_banner.setWordWrap(True)
        self.notice_banner.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        self.notice_banner.setAlignment(QtCore.Qt.AlignCenter)
        self.notice_banner.hide()
        self.preset_banner = self.notice_banner
        preview_header.addWidget(self.notice_banner)
        self.preview_selected_button = QtWidgets.QPushButton("PREVIEW")
        self.preview_selected_button.setToolTip("Press this camera's mapped Companion preview button")
        self.preview_selected_button.setStyleSheet("background: #285B91; color: white; font-weight: bold;")
        preview_header.addWidget(self.preview_selected_button)
        self.switch_mode_button = QtWidgets.QPushButton()
        self.switch_mode_button.setCheckable(True)
        self.switch_mode_button.setChecked(self.profile.switch_mode == "transition")
        self.switch_mode_button.setToolTip("Toggle the trigger between direct cut and transition")
        preview_header.addWidget(self.switch_mode_button)
        self.switch_current_button = QtWidgets.QPushButton("SWITCH CURRENT")
        self.switch_current_button.setToolTip("Switch the selected camera to program using the displayed mode")
        self.switch_current_button.setStyleSheet("background: #285B91; color: white; font-weight: bold;")
        preview_header.addWidget(self.switch_current_button)
        self.stop_all_button = QtWidgets.QPushButton("STOP ALL")
        self.stop_all_button.setToolTip("Stop motion on every configured camera")
        self.stop_all_button.setStyleSheet("background: #A43A38; color: white; font-weight: bold;")
        preview_header.addWidget(self.stop_all_button)
        for button in (
            self.ai_action, self.authority_action, self.preview_selected_button,
            self.switch_mode_button, self.switch_current_button, self.stop_all_button,
        ):
            button.setMinimumHeight(44)
            header_font = button.font()
            header_font.setPointSize(11)
            header_font.setBold(True)
            button.setFont(header_font)
        preview_layout.addLayout(preview_header)
        self.empty_preview_label = QtWidgets.QLabel("Add a camera in Options → Cameras to start its preview.")
        self.empty_preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.empty_preview_label.setWordWrap(True)
        preview_layout.addWidget(self.empty_preview_label, 1)
        self.preview_grid = QtWidgets.QGridLayout()
        self.preview_grid.setSpacing(6)
        self.preview_tiles = [CameraPreviewTile(slot) for slot in range(MAX_CAMERAS)]
        for slot, tile in enumerate(self.preview_tiles):
            self.preview_grid.addWidget(tile, slot // 2, slot % 2)
        preview_layout.addLayout(self.preview_grid, 1)
        right_stack.addWidget(preview_group, 1)

        self.controls_scroll = QtWidgets.QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
        self.controls_scroll.setMinimumWidth(315)
        self.controls_scroll.setMaximumWidth(390)
        self.controls_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.controls_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        content = QtWidgets.QWidget()
        self.controls_scroll.setWidget(content)
        right = QtWidgets.QVBoxLayout(content)

        self.selected_label = QtWidgets.QLabel("No camera selected")
        self.selected_label.setWordWrap(True)
        font = self.selected_label.font()
        font.setPointSize(font.pointSize() + 3)
        font.setBold(True)
        self.selected_label.setFont(font)
        right.addWidget(self.selected_label)

        manual_group = QtWidgets.QGroupBox("Manual PTZ")
        manual_layout = QtWidgets.QVBoxLayout(manual_group)
        pad = QtWidgets.QGridLayout()
        self.up_button = QtWidgets.QPushButton("▲")
        self.down_button = QtWidgets.QPushButton("▼")
        self.left_button = QtWidgets.QPushButton("◀")
        self.right_button = QtWidgets.QPushButton("▶")
        self.stop_button = QtWidgets.QPushButton("STOP CAM")
        self.stop_button.setToolTip("Stop motion on the selected camera")
        self.stop_button.setStyleSheet("font-weight: bold; color: #a02020;")
        for button in (self.up_button, self.down_button, self.left_button, self.right_button, self.stop_button):
            button.setMinimumSize(70, 40)
        pad.addWidget(self.up_button, 0, 1)
        pad.addWidget(self.left_button, 1, 0)
        pad.addWidget(self.stop_button, 1, 1)
        pad.addWidget(self.right_button, 1, 2)
        pad.addWidget(self.down_button, 2, 1)
        manual_layout.addLayout(pad)

        actions = QtWidgets.QGridLayout()
        self.zoom_out_button = QtWidgets.QPushButton("Zoom −")
        self.zoom_in_button = QtWidgets.QPushButton("Zoom +")
        self.home_button = QtWidgets.QPushButton("Home")
        self.autofocus_button = QtWidgets.QPushButton("AF On / Off")
        for index, button in enumerate((
            self.zoom_out_button, self.zoom_in_button, self.home_button, self.autofocus_button,
        )):
            button.setMinimumHeight(36)
            actions.addWidget(button, index // 2, index % 2)
        manual_layout.addLayout(actions)

        lens_actions = QtWidgets.QGridLayout()
        self.iris_close_button = QtWidgets.QPushButton("WB ◀")
        self.iris_open_button = QtWidgets.QPushButton("WB ▶")
        self.gain_down_button = QtWidgets.QPushButton("Gain −")
        self.gain_up_button = QtWidgets.QPushButton("Gain +")
        self.exposure_auto_button = QtWidgets.QPushButton("ONE TOUCH")
        self.exposure_auto_button.setToolTip("Run the actions selected in Options → One touch")
        self.focus_near_button = QtWidgets.QPushButton("Focus near")
        self.focus_far_button = QtWidgets.QPushButton("Focus far")
        for index, button in enumerate((
            self.iris_close_button, self.iris_open_button,
            self.gain_down_button, self.gain_up_button,
        )):
            button.setMinimumHeight(36)
            lens_actions.addWidget(button, index // 2, index % 2)
        self.exposure_auto_button.setMinimumHeight(36)
        lens_actions.addWidget(self.exposure_auto_button, 2, 0, 1, 2)
        for column, button in enumerate((self.focus_near_button, self.focus_far_button)):
            button.setMinimumHeight(36)
            lens_actions.addWidget(button, 3, column)
        manual_layout.addLayout(lens_actions)

        speed_row = QtWidgets.QFormLayout()
        self.pan_speed = _spin(1, 24, self.profile.pan_speed, "Pan/tilt speed at full stick with Z centered; tilt is capped at 20")
        self.zoom_speed = _spin(0, 7, self.profile.zoom_speed)
        speed_row.addRow("Pan / tilt speed (Z centered)", self.pan_speed)
        speed_row.addRow("Zoom speed (Z centered)", self.zoom_speed)
        manual_layout.addLayout(speed_row)
        right.addWidget(manual_group)

        preset_group = QtWidgets.QGroupBox("Presets")
        preset_layout = QtWidgets.QVBoxLayout(preset_group)
        self.preset_prompt = QtWidgets.QLabel("Press A–D to recall a preset.")
        self.preset_prompt.setWordWrap(True)
        self.preset_prompt.setMinimumHeight(54)
        preset_layout.addWidget(self.preset_prompt)
        preset_grid = QtWidgets.QGridLayout()
        self.preset_buttons: dict[str, QtWidgets.QPushButton] = {}
        for index, slot in enumerate(("A", "B", "C", "D")):
            button = QtWidgets.QPushButton(f"PRESET {slot}")
            button.setMinimumHeight(40)
            preset_grid.addWidget(button, index // 2, index % 2)
            self.preset_buttons[slot] = button
        preset_layout.addLayout(preset_grid)
        preset_mode_row = QtWidgets.QHBoxLayout()
        self.preset_save_button = QtWidgets.QPushButton("SAVE")
        self.preset_clear_button = QtWidgets.QPushButton("CLEAR")
        for button in (self.preset_save_button, self.preset_clear_button):
            button.setMinimumHeight(36)
            preset_mode_row.addWidget(button)
        preset_layout.addLayout(preset_mode_row)
        right.addWidget(preset_group)

        tracking_group = QtWidgets.QGroupBox("AI person tracking")
        tracking_layout = QtWidgets.QVBoxLayout(tracking_group)
        tracking_buttons = QtWidgets.QGridLayout()
        self.previous_target_button = QtWidgets.QPushButton("Previous person")
        self.next_target_button = QtWidgets.QPushButton("Next person")
        self.confirm_target_button = QtWidgets.QPushButton("Track selected")
        self.release_target_button = QtWidgets.QPushButton("Release tracking")
        for index, button in enumerate((
            self.previous_target_button, self.next_target_button,
            self.confirm_target_button, self.release_target_button,
        )):
            tracking_buttons.addWidget(button, index // 2, index % 2)
        tracking_layout.addLayout(tracking_buttons)

        tracking_options = QtWidgets.QGridLayout()
        self.track_use_face = QtWidgets.QCheckBox("Use face")
        self.track_use_face.setChecked(self.profile.tracking.use_face)
        self.track_reset_face = QtWidgets.QPushButton("Reset face")
        self.track_use_zoom = QtWidgets.QCheckBox("Use zoom")
        self.track_use_zoom.setChecked(self.profile.tracking.use_zoom)
        self.track_anchor_mode = QtWidgets.QComboBox()
        for label, mode in (("Head", "head"), ("Half body", "half_body"),
                            ("Full body", "full_body")):
            self.track_anchor_mode.addItem(label, mode)
        self.track_anchor_mode.setCurrentIndex(
            max(0, self.track_anchor_mode.findData(self.profile.tracking.anchor_mode))
        )
        self.track_show_skeleton = QtWidgets.QCheckBox("Show skeleton")
        self.track_show_skeleton.setChecked(self.profile.tracking.show_skeleton)
        tracking_options.addWidget(self.track_use_face, 0, 0)
        tracking_options.addWidget(self.track_reset_face, 0, 1)
        tracking_options.addWidget(self.track_use_zoom, 1, 0)
        tracking_options.addWidget(self.track_show_skeleton, 1, 1)
        tracking_options.addWidget(QtWidgets.QLabel("Anchor"), 2, 0)
        tracking_options.addWidget(self.track_anchor_mode, 2, 1)
        tracking_layout.addLayout(tracking_options)

        sensitivity_row = QtWidgets.QHBoxLayout()
        self.track_sensitivity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.track_sensitivity.setRange(1, 100)
        self.track_sensitivity.setValue(self.profile.tracking.sensitivity)
        self.track_sensitivity_value = QtWidgets.QLabel(str(self.profile.tracking.sensitivity))
        sensitivity_row.addWidget(QtWidgets.QLabel("Sensitivity"))
        sensitivity_row.addWidget(self.track_sensitivity, 1)
        sensitivity_row.addWidget(self.track_sensitivity_value)
        tracking_layout.addLayout(sensitivity_row)
        right.addWidget(tracking_group)

        joystick_group = QtWidgets.QGroupBox("Joystick")
        joystick_layout = QtWidgets.QVBoxLayout(joystick_group)
        device_row = QtWidgets.QHBoxLayout()
        self.device_combo = QtWidgets.QComboBox()
        self.refresh_button = QtWidgets.QPushButton("Refresh")
        device_row.addWidget(self.device_combo, 1)
        device_row.addWidget(self.refresh_button)
        joystick_layout.addLayout(device_row)
        self.joystick_label = QtWidgets.QLabel("No joystick connected")
        self.joystick_label.setWordWrap(True)
        joystick_layout.addWidget(self.joystick_label)

        self.mapping_summary = QtWidgets.QLabel()
        self.mapping_summary.setWordWrap(True)
        joystick_layout.addWidget(self.mapping_summary)
        right.addWidget(joystick_group)
        right.addStretch()
        right_stack.addWidget(self.controls_scroll, 0)
        outer.addWidget(right_side, 1)

        self.statusBar().showMessage("Ready")

    def _load_mapping(self) -> None:
        mapping = self.profile.mapping
        self.mapping_summary.setText(
            f"Axes: pan {mapping.pan_axis}, tilt {mapping.tilt_axis}, "
            f"zoom {mapping.zoom_axis}, speed {mapping.speed_axis}. "
            "Use Options to learn up to five buttons per action and assign shortcuts."
        )
        if hasattr(self, "_shortcuts"):
            self._refresh_keyboard_shortcuts()

    def _connect_signals(self) -> None:
        self.camera_list.currentRowChanged.connect(self._select_camera)
        for tile in self.preview_tiles:
            tile.selected.connect(self._select_camera_by_id)
            tile.stop_requested.connect(self._stop_camera_by_id)
            tile.reconnect_requested.connect(self._restart_camera_preview)
            tile.size_changed.connect(self._on_preview_size)
            tile.target_clicked.connect(self._choose_target_at)
        self.refresh_button.clicked.connect(self._refresh_devices)
        self.device_combo.currentIndexChanged.connect(self._device_changed)
        self.map_controller_action.triggered.connect(lambda: self._open_mapping_dialog())
        self.log_button.toggled.connect(self._set_preview_logging)
        self.authority_action.toggled.connect(self._set_authority)
        self.ai_action.toggled.connect(self._toggle_ai)
        self.mark_preview_glitch_action.triggered.connect(self._mark_preview_glitch)
        self.open_preview_log_action.triggered.connect(self._open_preview_log)
        self.preview_selected_button.clicked.connect(self._preview_current)
        self.switch_mode_button.toggled.connect(self._set_switch_mode)
        self.switch_current_button.clicked.connect(self._switch_current)
        self.previous_target_button.clicked.connect(lambda: self._cycle_target(-1))
        self.next_target_button.clicked.connect(lambda: self._cycle_target(1))
        self.confirm_target_button.clicked.connect(self._confirm_target)
        self.release_target_button.clicked.connect(self._release_target)
        for slot, button in self.preset_buttons.items():
            button.clicked.connect(lambda _checked=False, slot=slot: self._activate_preset(slot))
        self.preset_save_button.clicked.connect(lambda: self._set_preset_operation("save"))
        self.preset_clear_button.clicked.connect(lambda: self._set_preset_operation("clear"))
        self.track_use_face.toggled.connect(self._tracking_options_changed)
        self.track_use_zoom.toggled.connect(self._tracking_options_changed)
        self.track_anchor_mode.currentIndexChanged.connect(self._tracking_options_changed)
        self.track_show_skeleton.toggled.connect(self._tracking_options_changed)
        self.track_sensitivity.valueChanged.connect(self._tracking_options_changed)
        self.track_reset_face.clicked.connect(self._reset_selected_face)
        for action in (self.controls_action, self.empty_cameras_action):
            action.toggled.connect(self._view_changed)

        for button, direction in (
            (self.up_button, "up"), (self.down_button, "down"),
            (self.left_button, "left"), (self.right_button, "right"),
            (self.zoom_in_button, "zoom_in"), (self.zoom_out_button, "zoom_out"),
        ):
            button.pressed.connect(lambda direction=direction: self._manual_pressed(direction))
            button.released.connect(lambda direction=direction: self._manual_released(direction))
        self.stop_button.clicked.connect(self._stop_now)
        self.stop_all_button.clicked.connect(self._stop_all_now)
        self.home_button.clicked.connect(lambda: self._send_action("home"))
        self.autofocus_button.clicked.connect(self._toggle_autofocus)
        self.iris_close_button.clicked.connect(lambda: self._cycle_white_balance(-1))
        self.iris_open_button.clicked.connect(lambda: self._cycle_white_balance(1))
        self.gain_down_button.clicked.connect(lambda: self._gain_step("down"))
        self.gain_up_button.clicked.connect(lambda: self._gain_step("up"))
        self.exposure_auto_button.clicked.connect(self._one_touch)
        self.focus_near_button.pressed.connect(lambda: self._manual_focus_pressed("near"))
        self.focus_near_button.released.connect(lambda: self._manual_focus_released("near"))
        self.focus_far_button.pressed.connect(lambda: self._manual_focus_pressed("far"))
        self.focus_far_button.released.connect(lambda: self._manual_focus_released("far"))

        for widget in (self.pan_speed, self.zoom_speed):
            widget.valueChanged.connect(self._save_settings)

        self._shortcuts = []
        self._refresh_keyboard_shortcuts()
        QtWidgets.QApplication.instance().installEventFilter(self)

    def _refresh_keyboard_shortcuts(self) -> None:
        for shortcut in getattr(self, "_shortcuts", []):
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self._shortcuts = []
        self._keyboard_hold_sequences = {}
        for action in LEGACY_BUTTON_FIELDS:
            sequence = self.profile.mapping.shortcut_for(action)
            if not sequence:
                continue
            parsed = QtGui.QKeySequence(sequence)
            if parsed.isEmpty() or parsed.count() != 1:
                continue
            portable = parsed.toString(QtGui.QKeySequence.PortableText)
            if action in HOLD_ACTIONS:
                self._keyboard_hold_sequences[portable.lower()] = action
                continue
            shortcut = QtWidgets.QShortcut(parsed, self)
            shortcut.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(
                lambda action=action: self._dispatch_keyboard_action(action)
            )
            self._shortcuts.append(shortcut)

    def _dispatch_keyboard_action(self, action: str) -> None:
        if action == "stop_all":
            self._stop_all_now()
        elif action == "stop_selected":
            self._stop_now()
        elif action in ("stop_1", "stop_2", "stop_3", "stop_4"):
            index = int(action[-1]) - 1
            if index < len(self.profile.cameras):
                self._stop_camera_by_id(self.profile.cameras[index].id)
        elif action in ("camera_1", "camera_2", "camera_3", "camera_4"):
            self._select_row(int(action[-1]) - 1)
        elif action in ("previous_camera", "next_camera") and self.camera_list.count():
            delta = -1 if action == "previous_camera" else 1
            self.camera_list.setCurrentRow((self.camera_list.currentRow() + delta) % self.camera_list.count())
        elif action in ("wheel_previous", "wheel_next"):
            self._queue_camera_selection(-1 if action == "wheel_previous" else 1)
        elif action == "wheel_confirm" and self._pending_camera_id:
            self._select_camera_by_id(self._pending_camera_id)
        elif action == "home":
            self._send_action("home")
        elif action == "zoom_wide":
            self._send_action("zoom_wide")
        elif action == "autofocus":
            self._toggle_autofocus()
        elif action == "iris_close":
            self._iris_step("close")
        elif action == "iris_open":
            self._iris_step("open")
        elif action == "wb_previous":
            self._cycle_white_balance(-1)
        elif action == "wb_next":
            self._cycle_white_balance(1)
        elif action == "gain_up":
            self._gain_step("up")
        elif action == "gain_down":
            self._gain_step("down")
        elif action == "auto_exposure":
            self._one_touch()
        elif action == "target_previous":
            self._cycle_target(-1)
        elif action == "target_next":
            self._cycle_target(1)
        elif action == "target_confirm":
            self._confirm_target()
        elif action == "tracking_release":
            self._release_target()
        elif action == "switch_camera":
            self._switch_current()
        elif action == "switch_mode":
            self.switch_mode_button.setChecked(not self.switch_mode_button.isChecked())
        elif action == "preview_glitch":
            self._mark_preview_glitch()
        elif action == "preset_save":
            self._set_preset_operation("save")
        elif action == "preset_clear":
            self._set_preset_operation("clear")
        elif action in ("preset_a", "preset_b", "preset_c", "preset_d"):
            self._activate_preset(action[-1].upper())

    def _save_settings(self, *_args) -> None:
        self.profile.pan_speed = self.pan_speed.value()
        self.profile.zoom_speed = self.zoom_speed.value()
        self.router.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
        self.tracking.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
        self._save_profile()

    def _tracking_options_changed(self, *_args) -> None:
        settings = self.profile.tracking
        settings.use_face = self.track_use_face.isChecked()
        settings.use_zoom = self.track_use_zoom.isChecked()
        settings.anchor_mode = str(self.track_anchor_mode.currentData())
        settings.show_skeleton = self.track_show_skeleton.isChecked()
        settings.sensitivity = self.track_sensitivity.value()
        self.track_sensitivity_value.setText(str(settings.sensitivity))
        self.tracking.set_options(
            use_face=settings.use_face, anchor_mode=settings.anchor_mode,
            sensitivity=settings.sensitivity, show_skeleton=settings.show_skeleton,
            use_zoom=settings.use_zoom,
        )
        self._save_profile()

    def _reset_selected_face(self) -> None:
        camera_id = self.router.selected_id
        if camera_id is not None:
            self.tracking.reset_face(camera_id)
            self.statusBar().showMessage("Face identity reset for the selected camera.")

    def _set_switch_mode(self, transition: bool) -> None:
        self.profile.switch_mode = "transition" if transition else "cut"
        self._update_switch_ui()
        self._save_profile()

    def _update_switch_ui(self) -> None:
        transition = self.profile.switch_mode == "transition"
        with QtCore.QSignalBlocker(self.switch_mode_button):
            self.switch_mode_button.setChecked(transition)
        self.switch_mode_button.setText("MODE: TRANS" if transition else "MODE: CUT")
        self.switch_mode_button.setStyleSheet(
            "background: #187E58; color: white; font-weight: bold;" if transition else
            "background: #A43A38; color: white; font-weight: bold;"
        )
        camera = self._current_camera()
        self.preview_selected_button.setEnabled(camera is not None)
        self.switch_current_button.setEnabled(camera is not None)
        for button in self.preset_buttons.values():
            button.setEnabled(camera is not None)
        self.preset_save_button.setEnabled(camera is not None)
        self.preset_clear_button.setEnabled(camera is not None)
        self.switch_current_button.setText(f"TAKE · {'TRANS' if transition else 'CUT'}")
        self.switch_current_button.setToolTip(
            f"Switch {camera.name} to program" if camera else "Select a camera to switch"
        )

    def _preview_current(self) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            location = self.companion_monitor.preview_camera(camera.id)
        except (ValueError, RuntimeError) as exc:
            self._report_error(str(exc))
            return
        self.statusBar().showMessage(f"{camera.name} preview queued on Companion ({location}).")

    def _switch_current(self) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            location = self.companion_monitor.switch_camera(camera.id, self.profile.switch_mode)
        except (ValueError, RuntimeError) as exc:
            self._report_error(str(exc))
            return
        mode = "transition" if self.profile.switch_mode == "transition" else "direct cut"
        self.statusBar().showMessage(f"{camera.name} {mode} queued on Companion ({location}).")

    def _open_preview_log(self) -> None:
        path = self.profile_path.parent / "preview_diagnostics.log"
        if not path.is_file():
            self.statusBar().showMessage("No preview log yet. Turn on LOG to start recording.")
            return
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path))):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path.parent)))
        self.statusBar().showMessage(f"Preview log: {path}")

    def _update_log_button(self) -> None:
        enabled = self.preview_diagnostics is not None
        with QtCore.QSignalBlocker(self.log_button):
            self.log_button.setChecked(enabled)
        self.log_button.setText("LOG ON" if enabled else "LOG OFF")
        color = "#187E58" if enabled else "#343942"
        self.log_button.setStyleSheet(
            f"background: {color}; color: white; font-weight: bold; "
            "border: 1px solid #9FB0C0; border-radius: 4px; padding: 6px 12px;"
        )
        self.mark_preview_glitch_action.setEnabled(enabled)

    def _set_preview_logging(self, enabled: bool, persist: bool = True) -> bool:
        enabled = bool(enabled)
        if enabled and self.preview_diagnostics is None:
            try:
                diagnostics = PreviewDiagnostics(self.profile_path)
                diagnostics.record("logging_started", camera_count=len(self.profile.cameras))
            except OSError as exc:
                self._report_error(f"Could not start preview log: {exc}")
                self._update_log_button()
                return False
            self.preview_diagnostics = diagnostics
            now = time.monotonic()
            for camera_id, token in self._preview_tokens_by_camera.items():
                worker = self._preview_workers.get(token)
                camera = next((item for item in self.profile.cameras if item.id == camera_id), None)
                if worker is not None and camera is not None and hasattr(worker, "set_diagnostics"):
                    worker.set_diagnostics(diagnostics, camera.id, camera.name)
                self._preview_recent_frames[camera_id] = deque(maxlen=6)
                self._preview_diag_last_at[camera_id] = now
                self._preview_diag_last_counts[camera_id] = (
                    self._preview_displayed_total.get(camera_id, 0),
                    getattr(worker, "published_frames", 0),
                )
            self.statusBar().showMessage("Preview diagnostic logging enabled.")
        elif not enabled and self.preview_diagnostics is not None:
            diagnostics = self.preview_diagnostics
            self.preview_diagnostics = None
            for worker in self._preview_workers.values():
                if hasattr(worker, "set_diagnostics"):
                    worker.set_diagnostics(None, "", "")
            diagnostics.record("logging_stopped")
            diagnostics.close()
            self._preview_recent_frames.clear()
            self._preview_diag_last_at.clear()
            self._preview_diag_last_counts.clear()
            self.statusBar().showMessage("Preview diagnostic logging disabled.")
        self.profile.preview_logging_enabled = self.preview_diagnostics is not None
        self._update_log_button()
        if persist:
            self._save_profile()
        return True

    def _mark_preview_glitch(self) -> None:
        diagnostics = self.preview_diagnostics
        if diagnostics is None:
            self.statusBar().showMessage("Turn on LOG before marking a preview glitch.")
            return
        mark = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        now = time.monotonic()
        diagnostics.record(
            "glitch_mark", mark=mark, selected_camera_id=self.profile.selected_camera_id,
            ai_status=self.tracking.snapshot()["model_status"],
        )
        image_count = 0
        try:
            for camera in self.profile.cameras:
                tile = self._preview_tiles_by_camera.get(camera.id)
                if tile is None:
                    continue
                token = self._preview_tokens_by_camera.get(camera.id)
                worker = self._preview_workers.get(token)
                saved = []
                for index, (timestamp, image) in enumerate(self._preview_recent_frames.get(camera.id, ())):
                    path = diagnostics.save_image(mark, camera.id, f"frame_{index}", image)
                    if path is not None:
                        saved.append({"file": path.name, "age_ms": round((now - timestamp) * 1000)})
                        image_count += 1
                path = diagnostics.save_image(mark, camera.id, "widget", tile.preview_widget.grab())
                if path is not None:
                    saved.append({"file": path.name, "age_ms": 0})
                    image_count += 1
                diagnostics.record(
                    "glitch_camera", mark=mark, camera_id=camera.id, camera=camera.name,
                    selected=camera.id == self.profile.selected_camera_id,
                    moving=self.router.is_moving(camera.id),
                    displayed_fps=round(self._preview_last_ui_fps.get(camera.id, 0), 1),
                    last_frame_age_ms=round((now - self._last_preview_timestamps[camera.id]) * 1000)
                    if camera.id in self._last_preview_timestamps else None,
                    worker=worker.diagnostics_snapshot() if hasattr(worker, "diagnostics_snapshot") else None,
                    images=saved,
                )
        except OSError as exc:
            diagnostics.record("glitch_save_failed", mark=mark, error_type=type(exc).__name__)
            self._report_error(f"Could not save preview images: {exc}")
            return
        self.statusBar().showMessage(
            f"Saved preview glitch marker and {image_count} images. Log: {diagnostics.path}"
        )

    def _toggle_ai(self, enabled: bool) -> None:
        if self._ai_startup_pending:
            self._ai_startup_pending = False
            self.ai_startup_timer.stop()
        try:
            if enabled:
                self.tracking.start()
            else:
                self.tracking.stop()
        except (RuntimeError, OSError) as exc:
            with QtCore.QSignalBlocker(self.ai_action):
                self.ai_action.setChecked(False)
            if not enabled:
                for worker in self._preview_workers.values():
                    worker.set_analysis_enabled(False)
            self._report_error(f"AI tracking error: {exc}")
            return
        self._sync_analysis_sources()
        if enabled:
            self._arm_takeover()
            self._protect_if_off_center("ai")
        elif self._stick_protection_reason == "ai":
            self._clear_stick_protection()
            self._takeover_pending = False
            self.statusBar().showMessage("AI off. Joystick control restored.")
        self._update_integrations()

    def _start_ai_after_delay(self) -> None:
        if not self._ai_startup_pending:
            return
        self._ai_startup_pending = False
        if not self.ai_action.isChecked():
            self.ai_action.setChecked(True)

    def _choose_target_at(self, camera_id: str, x: float, y: float) -> None:
        if not self.tracking.snapshot()["enabled"]:
            return
        target = self.tracking.choose_at(camera_id, x, y)
        if target is not None:
            self.statusBar().showMessage(f"Person {target} selected. Press Track selected to follow.")

    def _cycle_target(self, direction: int) -> None:
        camera_id = self.router.selected_id
        if camera_id is None:
            return
        target = self.tracking.cycle(camera_id, direction)
        self.statusBar().showMessage(
            f"Person {target} selected. Press Track selected to follow."
            if target is not None else "No detected people in the selected preview."
        )

    def _confirm_target(self) -> None:
        camera_id = self.router.selected_id
        if camera_id is None:
            return
        if self.tracking.snapshot(camera_id)["cameras"].get(camera_id, {}).get("target_id") is not None:
            self._release_target()
            return
        try:
            target = self.tracking.confirm(camera_id)
            self._arm_takeover()
            self.statusBar().showMessage(f"Following person {target} on the selected camera.")
        except (ValueError, OSError, PermissionError) as exc:
            self.statusBar().showMessage(f"Tracking could not start: {exc}")

    def _release_target(self) -> None:
        camera_id = self.router.selected_id
        if camera_id is None:
            return
        try:
            self.tracking.release(camera_id)
            self._arm_takeover()
            self.statusBar().showMessage("Tracking released on the selected camera.")
        except OSError as exc:
            self.statusBar().showMessage(f"Could not release tracking: {exc}")

    def _start_api(self) -> None:
        if not self.profile.api_enabled:
            self.api_status_label.setText("API off")
            return
        try:
            server = HttpApiServer(
                self.router, self.profile.api_host, self.profile.api_port, self.profile.api_token,
                tracking=self.tracking, companion=self.companion_monitor,
            )
            server.start()
            self._api_server = server
            self.api_status_label.setText(f"API {server.host}:{server.port}")
        except (OSError, ValueError) as exc:
            self.api_status_label.setText("API error")
            self.statusBar().showMessage(f"Could not start HTTP API: {exc}")

    def _stop_api(self) -> None:
        if self._api_server is not None:
            self._api_server.stop()
            self._api_server = None
        self.api_status_label.setText("API off")

    def _save_profile(self) -> None:
        try:
            save_profile(self.profile, self.profile_path)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save camera settings: {exc}")

    def _view_changed(self, *_args) -> None:
        if self.profile.show_controls and not self.controls_action.isChecked():
            self._stop_now()
        self.profile.show_controls = self.controls_action.isChecked()
        self.profile.show_empty_cameras = self.empty_cameras_action.isChecked()
        self._apply_view_preferences()
        self._save_profile()

    def _apply_view_preferences(self) -> None:
        self.controls_scroll.setVisible(self.profile.show_controls)
        self.controls_action.setToolTip(
            "Hide the right control palette" if self.profile.show_controls else "Show the right control palette"
        )
        self.empty_cameras_action.setToolTip(
            "Hide unconfigured camera slots" if self.profile.show_empty_cameras
            else "Show unconfigured camera slots"
        )
        self._layout_preview_tiles()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if watched is getattr(self, "preview_group", None) and event.type() == QtCore.QEvent.Resize:
            QtCore.QTimer.singleShot(0, self._layout_preview_tiles)
        if watched is self and event.type() == QtCore.QEvent.WindowDeactivate:
            self._release_keyboard_holds()
        if (event.type() in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease)
                and QtWidgets.QApplication.activeWindow() is self):
            key = int(event.key())
            if event.type() == QtCore.QEvent.KeyRelease:
                action = self._pressed_keyboard.get(key)
                if action is not None:
                    if not event.isAutoRepeat():
                        self._pressed_keyboard.pop(key, None)
                        self._keyboard_hold(action, False)
                    return True
            else:
                sequence = QtGui.QKeySequence(
                    int(event.modifiers()) | key
                ).toString(QtGui.QKeySequence.PortableText).lower()
                action = self._keyboard_hold_sequences.get(sequence)
                if action is not None:
                    if key not in self._pressed_keyboard and not event.isAutoRepeat():
                        self._pressed_keyboard[key] = action
                        self._keyboard_hold(action, True)
                    return True
        return super().eventFilter(watched, event)

    def _keyboard_hold(self, action: str, pressed: bool) -> None:
        directions = {
            "pan_left": "left", "pan_right": "right",
            "tilt_up": "up", "tilt_down": "down",
            "zoom_in": "zoom_in", "zoom_out": "zoom_out",
        }
        if action in directions:
            if pressed:
                self._manual_pressed(directions[action])
            else:
                self._manual_released(directions[action])
        elif action in ("focus_near", "focus_far"):
            direction = "near" if action == "focus_near" else "far"
            if pressed:
                self._manual_focus_pressed(direction, source="keyboard")
            else:
                self._manual_focus_released(direction)
        elif action in ("speed_faster", "speed_slower"):
            if pressed:
                self._keyboard_speed_holds.add(action)
            else:
                self._keyboard_speed_holds.discard(action)
            self._apply_inputs(self._last_axes, self._last_buttons, self._connected)

    def _release_keyboard_holds(self) -> None:
        actions = list(self._pressed_keyboard.values())
        self._pressed_keyboard.clear()
        for action in actions:
            self._keyboard_hold(action, False)

    def _layout_preview_tiles(self) -> None:
        visible_tiles = [
            tile for tile in self.preview_tiles
            if tile.camera_id is not None or self.profile.show_empty_cameras
        ]
        width = max(1, self.preview_group.width() - 30)
        height = max(1, self.preview_group.height() - 80)

        def frame_area(tile_width: float, tile_height: float) -> float:
            frame_height = max(1.0, tile_height - 220)  # Title and status rows below video.
            frame_width = min(tile_width, frame_height * 16 / 9)
            return frame_width * min(frame_height, frame_width * 9 / 16)

        vertical_pair = (
            len(visible_tiles) == 2
            and frame_area(width, (height - 6) / 2)
            > frame_area((width - 6) / 2, height) * 1.05
        )
        columns = 3 if len(visible_tiles) == 3 else (
            1 if vertical_pair or len(visible_tiles) <= 1 else 2
        )
        signature = (
            tuple(tile.slot for tile in visible_tiles), self.profile.show_empty_cameras, columns
        )
        if signature == self._preview_layout_signature:
            return
        self._preview_layout_signature = signature
        for tile in self.preview_tiles:
            self.preview_grid.removeWidget(tile)
            tile.hide()
        for position, tile in enumerate(visible_tiles):
            row, column = divmod(position, columns)
            self.preview_grid.addWidget(tile, row, column)
            tile.show()
        rows = (len(visible_tiles) + columns - 1) // columns
        for column in range(3):
            self.preview_grid.setColumnStretch(column, 1 if column < columns else 0)
        for row in range(4):
            self.preview_grid.setRowStretch(row, 1 if row < rows else 0)
        self.empty_preview_label.setVisible(not visible_tiles)
        self.preview_layout.setStretch(1, 0 if visible_tiles else 1)
        self.preview_layout.setStretch(2, 1 if visible_tiles else 0)

    def _open_mapping_dialog(self, page: str | None = None) -> None:
        if self._mapping_dialog is not None:
            if page:
                self._mapping_dialog.page_list.setCurrentRow(self._mapping_dialog._page_index(page))
            self._mapping_dialog.raise_()
            self._mapping_dialog.activateWindow()
            return
        self._release_keyboard_holds()
        self._cancel_preset_operation()
        self._stop_now()
        dialog = ControlSettingsDialog(
            self.profile.mapping, self.profile.tracking,
            {
                "show_controls": self.profile.show_controls,
                "show_empty_cameras": self.profile.show_empty_cameras,
                "preview_logging_enabled": self.profile.preview_logging_enabled,
            }, self, profile=self.profile,
            companion_status=self.companion_monitor.snapshot(),
        )
        dialog.reset_face_requested.connect(self._reset_selected_face)
        dialog.test_camera_requested.connect(self._test_camera)
        if page:
            dialog.page_list.setCurrentRow(dialog._page_index(page))
        device = next((item for item in self._devices if item.index == self._device_index), None)
        dialog.set_device(device.name if device else None)
        reading = self.joystick.poll(self._device_index) if self._device_index is not None else None
        dialog.receive_input(reading)
        dialog.finished.connect(self._mapping_finished)
        self._mapping_dialog = dialog
        dialog.show()

    def _mapping_finished(self, result: int) -> None:
        dialog = self._mapping_dialog
        if dialog is None:
            return
        if result == QtWidgets.QDialog.Accepted and dialog.mapping_result is not None:
            if dialog.cameras_result is not None and dialog.cameras_result != self.profile.cameras:
                previous = {camera.id: camera for camera in self.profile.cameras}
                try:
                    for camera in dialog.cameras_result:
                        if camera.id in previous and camera != previous[camera.id]:
                            self.tracking.reset_camera(camera.id)
                    self.router.set_cameras(dialog.cameras_result)
                except OSError as exc:
                    self._report_error(f"Could not update cameras: {exc}")
                    self._mapping_dialog = None
                    dialog.deleteLater()
                    return
                selected = self.profile.selected_camera_id
                self.profile.cameras = dialog.cameras_result
                self._refresh_camera_list(selected)
            if dialog.home_method_result is not None:
                self.profile.home_method = dialog.home_method_result
                self.profile.home_preset = dialog.home_preset_result
                self.profile.preset_slots = dialog.preset_slots_result or {}
            self.profile.mapping = dialog.mapping_result
            if dialog.one_touch_result is not None:
                for field_name, value in dialog.one_touch_result.items():
                    setattr(self.profile, field_name, value)
            device = next((item for item in self._devices if item.index == self._device_index), None)
            if device is not None and "simtask farmstick" in device.name.lower():
                self.profile.farmstick_controls_configured = True
            if dialog.tracking_result is not None:
                self.profile.tracking = dialog.tracking_result
                for widget, value in (
                    (self.track_use_face, self.profile.tracking.use_face),
                    (self.track_use_zoom, self.profile.tracking.use_zoom),
                    (self.track_show_skeleton, self.profile.tracking.show_skeleton),
                ):
                    with QtCore.QSignalBlocker(widget):
                        widget.setChecked(value)
                with QtCore.QSignalBlocker(self.track_anchor_mode):
                    self.track_anchor_mode.setCurrentIndex(
                        max(0, self.track_anchor_mode.findData(self.profile.tracking.anchor_mode))
                    )
                with QtCore.QSignalBlocker(self.track_sensitivity):
                    self.track_sensitivity.setValue(self.profile.tracking.sensitivity)
                self.track_sensitivity_value.setText(str(self.profile.tracking.sensitivity))
                self.tracking.set_options(**asdict(self.profile.tracking))
            if dialog.ai_startup_result is not None:
                self.profile.load_ai_on_startup = dialog.ai_startup_result
                if not dialog.ai_startup_result and self._ai_startup_pending:
                    self._ai_startup_pending = False
                    self.ai_startup_timer.stop()
            if dialog.view_result is not None:
                for key, value in dialog.view_result.items():
                    if key != "preview_logging_enabled":
                        setattr(self.profile, key, value)
                for action, value in (
                    (self.controls_action, self.profile.show_controls),
                    (self.empty_cameras_action, self.profile.show_empty_cameras),
                ):
                    with QtCore.QSignalBlocker(action):
                        action.setChecked(value)
                self._apply_view_preferences()
                logging_ok = self._set_preview_logging(
                    dialog.view_result["preview_logging_enabled"], persist=False,
                )
            else:
                logging_ok = True
            restart_api = False
            if dialog.api_result is not None:
                api = dialog.api_result
                old_api = (
                    self.profile.api_enabled, self.profile.api_host,
                    self.profile.api_port, self.profile.api_token,
                )
                new_api = (api["enabled"], api["host"], api["port"], api["token"])
                if new_api != old_api:
                    self.profile.api_enabled, self.profile.api_host, \
                        self.profile.api_port, self.profile.api_token = new_api
                    restart_api = True
            if (dialog.companion_result is not None
                    and dialog.companion_result != self.profile.companion):
                self.companion_monitor.stop()
                self.profile.companion = dialog.companion_result
                self.companion_monitor = CompanionMonitor(self.profile.companion)
                self.companion_monitor.start()
                restart_api = True
            if restart_api:
                self._stop_api()
                self._start_api()
            self._load_mapping()
            self._save_profile()
            self._update_integrations()
            if logging_ok:
                self.statusBar().showMessage("Options saved. Move the joystick to take control.")
        self._mapping_dialog = None
        self._last_buttons = []
        self._arm_takeover()
        dialog.deleteLater()

    def _refresh_camera_list(self, selected_id: str | None) -> None:
        self.tracking.configure_cameras([camera.id for camera in self.profile.cameras])
        with QtCore.QSignalBlocker(self.camera_list):
            self.camera_list.clear()
            selected_row = -1
            for row, camera in enumerate(self.profile.cameras[:MAX_CAMERAS]):
                item = QtWidgets.QListWidgetItem(f"{camera.name}\n{camera.host}:{camera.port}")
                item.setData(QtCore.Qt.UserRole, camera.id)
                self.camera_list.addItem(item)
                if camera.id == selected_id:
                    selected_row = row
            self.camera_list.setCurrentRow(selected_row if selected_row >= 0 else (0 if self.camera_list.count() else -1))
        self._pending_camera_id = None
        self._sync_preview_tiles()
        self._select_camera()

    def _current_camera(self) -> Camera | None:
        item = self.camera_list.currentItem()
        camera_id = item.data(QtCore.Qt.UserRole) if item else None
        return next((camera for camera in self.profile.cameras if camera.id == camera_id), None)

    def _select_camera(self, *_args) -> None:
        camera = self._current_camera()
        camera_id = camera.id if camera else None
        previous_id = self.profile.selected_camera_id
        if (self._preset_operation is not None
                and camera_id != self._preset_armed_camera_id):
            self._cancel_preset_operation("Camera changed; preset operation cancelled.")
        self.router.select(camera_id)
        self.tracking.set_selected(camera_id)
        self.profile.selected_camera_id = camera_id
        self._sync_analysis_sources()
        if camera_id is not None and camera_id != previous_id and not self._remote_selection_sync:
            self.companion_monitor.route_selection(camera_id)
        self._pending_camera_id = None
        self._joystick_neutral_since.clear()
        self._manual.clear()
        self._manual_focus = None
        self._manual_focus_source = None
        self.selected_label.setText(
            f"Controlling: {camera.name} ({camera.host})" if camera else "No camera selected"
        )
        self._arm_takeover()
        if camera is not None:
            self._protect_if_off_center("camera")
        else:
            self._clear_stick_protection()
        self._save_profile()
        if self._stick_protection_reason is None:
            self.statusBar().showMessage(
                "Move the joystick to take control. Existing motion continues."
                if camera else "Add a camera to begin."
            )
        self._highlight_preview_tiles()
        self._update_switch_ui()

    def _highlight_preview_tiles(self) -> None:
        for tile in self.preview_tiles:
            tile.set_selection_state(
                active=tile.camera_id is not None and tile.camera_id == self.profile.selected_camera_id,
                pending=tile.camera_id is not None and tile.camera_id == self._pending_camera_id,
                stick_protected=self._stick_protection_reason is not None,
            )
        active = next(
            (camera for camera in self.profile.cameras if camera.id == self.profile.selected_camera_id), None
        )
        pending = next(
            (camera for camera in self.profile.cameras if camera.id == self._pending_camera_id), None
        )
        label = f"Active: {active.name}" if active else "No camera selected"
        if pending is not None:
            label += f"  ·  Next: {pending.name}"
        self.active_camera_label.setText(label)

    def _select_camera_by_id(self, camera_id: str) -> None:
        for row in range(self.camera_list.count()):
            item = self.camera_list.item(row)
            if item.data(QtCore.Qt.UserRole) == camera_id:
                self.camera_list.setCurrentRow(row)
                return

    def _queue_camera_selection(self, delta: int) -> None:
        count = self.camera_list.count()
        if count < 2:
            return
        base_id = self._pending_camera_id or self.profile.selected_camera_id
        base_row = next(
            (
                row for row in range(count)
                if self.camera_list.item(row).data(QtCore.Qt.UserRole) == base_id
            ),
            self.camera_list.currentRow(),
        )
        candidate_row = (base_row + delta) % count
        candidate_id = self.camera_list.item(candidate_row).data(QtCore.Qt.UserRole)
        self._pending_camera_id = (
            None if candidate_id == self.profile.selected_camera_id else candidate_id
        )
        self._highlight_preview_tiles()
        if self._pending_camera_id:
            camera = self.profile.cameras[candidate_row]
            self.statusBar().showMessage(
                f"{camera.name} queued. Press the orange wheel to confirm."
            )
        else:
            self.statusBar().showMessage("Camera selection canceled.")

    def _sync_preview_tiles(self) -> None:
        visible = self.profile.cameras[:MAX_CAMERAS]
        visible_ids = {camera.id for camera in visible}
        for camera_id in list(self._preview_tokens_by_camera):
            if camera_id not in visible_ids:
                self._stop_camera_preview(camera_id)
        for camera_id in list(self._focus_workers):
            if camera_id not in visible_ids:
                self._stop_focus_worker(camera_id)
                self._af_modes.pop(camera_id, None)
                self._exposure_modes.pop(camera_id, None)
                self._white_balance_modes.pop(camera_id, None)
        self._preview_tiles_by_camera = {}
        for slot, tile in enumerate(self.preview_tiles):
            camera = visible[slot] if slot < len(visible) else None
            tile.set_camera(camera)
            if camera is None:
                continue
            self._preview_tiles_by_camera[camera.id] = tile
            focus_worker = self._focus_workers.get(camera.id)
            if focus_worker is None or (focus_worker.camera.host, focus_worker.camera.port) != (camera.host, camera.port):
                self._stop_focus_worker(camera.id)
                self._af_modes[camera.id] = None
                self._exposure_modes[camera.id] = None
                self._white_balance_modes[camera.id] = None
                self._start_focus_worker(camera)
            tile.set_af_mode(self._af_modes.get(camera.id))
            tile.set_exposure_mode(self._exposure_modes.get(camera.id))
            tile.set_white_balance_mode(self._white_balance_modes.get(camera.id))
            if (
                camera.id not in self._preview_tokens_by_camera
                or self._preview_urls_by_camera.get(camera.id) != camera.rtsp_url
            ):
                self._restart_camera_preview(camera.id)
            else:
                worker = self._preview_workers.get(self._preview_tokens_by_camera[camera.id])
                if worker is not None:
                    worker.set_max_size(tile.preview_widget.width(), tile.preview_widget.height())
        self._layout_preview_tiles()

    def _start_focus_worker(self, camera: Camera) -> None:
        self._focus_token += 1
        token = self._focus_token
        worker = FocusStatusWorker(camera, token, client_factory=self._status_client_factory)
        worker.signals.changed.connect(self._on_focus_status)
        worker.signals.exposure_changed.connect(self._on_exposure_status)
        worker.signals.white_balance_changed.connect(self._on_white_balance_status)
        self._focus_tokens[camera.id] = token
        self._focus_workers[camera.id] = worker
        worker.start()

    def _stop_focus_worker(self, camera_id: str) -> None:
        worker = self._focus_workers.pop(camera_id, None)
        self._focus_tokens.pop(camera_id, None)
        if worker is not None:
            worker.stop()

    def _on_focus_status(self, camera_id: str, token: int, mode: str | None) -> None:
        if self._focus_tokens.get(camera_id) != token:
            return
        self._set_af_mode(camera_id, mode)

    def _set_af_mode(self, camera_id: str, mode: str | None) -> None:
        self._af_modes[camera_id] = mode
        tile = self._preview_tiles_by_camera.get(camera_id)
        if tile is not None:
            tile.set_af_mode(mode)

    def _on_exposure_status(self, camera_id: str, token: int, mode: str | None) -> None:
        if self._focus_tokens.get(camera_id) != token:
            return
        self._set_exposure_mode(camera_id, mode)

    def _set_exposure_mode(self, camera_id: str, mode: str | None) -> None:
        self._exposure_modes[camera_id] = mode
        tile = self._preview_tiles_by_camera.get(camera_id)
        if tile is not None:
            tile.set_exposure_mode(mode)

    def _on_white_balance_status(self, camera_id: str, token: int, mode: str | None) -> None:
        if self._focus_tokens.get(camera_id) != token:
            return
        self._set_white_balance_mode(camera_id, mode)

    def _set_white_balance_mode(self, camera_id: str, mode: str | None) -> None:
        self._white_balance_modes[camera_id] = mode
        tile = self._preview_tiles_by_camera.get(camera_id)
        if tile is not None:
            tile.set_white_balance_mode(mode)

    def _restart_camera_preview(self, camera_id: str) -> None:
        self._stop_camera_preview(camera_id)
        camera = next((item for item in self.profile.cameras if item.id == camera_id), None)
        tile = self._preview_tiles_by_camera.get(camera_id)
        if camera is None or tile is None:
            return
        self._preview_urls_by_camera[camera_id] = camera.rtsp_url
        self._preview_fps_started[camera_id] = time.monotonic()
        self._preview_frames_drawn[camera_id] = 0
        self._preview_displayed_total[camera_id] = 0
        if self.preview_diagnostics is not None:
            self._preview_recent_frames[camera_id] = deque(maxlen=6)
            self._preview_diag_last_at[camera_id] = time.monotonic()
            self._preview_diag_last_counts[camera_id] = (0, 0)
        self._preview_last_ui_fps[camera_id] = 0.0
        if not camera.rtsp_url:
            message = "Edit this camera to add an RTSP URL."
            tile.preview_widget.set_message(message)
            tile.status_label.setText(message)
            return
        self._preview_token += 1
        token = self._preview_token
        worker = self._preview_factory(camera.rtsp_url, token)
        if hasattr(worker, "set_decode_mode"):
            worker.set_decode_mode("gstreamer")
        if self.preview_diagnostics is not None and hasattr(worker, "set_diagnostics"):
            worker.set_diagnostics(self.preview_diagnostics, camera.id, camera.name)
        tracking = self.tracking.snapshot()
        worker.set_analysis_enabled(
            tracking["enabled"] and (
                camera_id == self.profile.selected_camera_id
                or tracking["cameras"].get(camera_id, {}).get("target_id") is not None
            )
        )
        self.tracking.set_source(camera_id, worker.analysis_frame_buffer)
        worker.set_max_size(tile.preview_widget.width(), tile.preview_widget.height())
        worker.signals.status_changed.connect(self._on_preview_status)
        worker.signals.finished.connect(self._on_preview_finished)
        self._preview_workers[token] = worker
        self._preview_camera_by_token[token] = camera_id
        self._preview_tokens_by_camera[camera_id] = token
        tile.preview_widget.set_message("Connecting to video…")
        tile.status_label.setText("Connecting to video…")
        worker.start()

    def _stop_camera_preview(self, camera_id: str) -> None:
        try:
            self.tracking.remove_source(camera_id)
        except OSError as exc:
            self._report_error(f"Could not stop tracking before preview reconnect: {exc}")
        token = self._preview_tokens_by_camera.pop(camera_id, None)
        if token is not None:
            worker = self._preview_workers.get(token)
            if worker is not None:
                worker.stop()
        self._preview_urls_by_camera.pop(camera_id, None)
        self._last_preview_timestamps.pop(camera_id, None)
        self._preview_fps_started.pop(camera_id, None)
        self._preview_frames_drawn.pop(camera_id, None)
        self._preview_displayed_total.pop(camera_id, None)
        self._preview_recent_frames.pop(camera_id, None)
        self._preview_last_ui_fps.pop(camera_id, None)
        self._preview_diag_last_at.pop(camera_id, None)
        self._preview_diag_last_counts.pop(camera_id, None)

    def _on_preview_size(self, camera_id: str, width: int, height: int) -> None:
        token = self._preview_tokens_by_camera.get(camera_id)
        worker = self._preview_workers.get(token)
        if worker is not None:
            worker.set_max_size(width, height)

    def _draw_preview_frame(self) -> None:
        now = time.monotonic()
        for camera_id, token in list(self._preview_tokens_by_camera.items()):
            worker = self._preview_workers.get(token)
            tile = self._preview_tiles_by_camera.get(camera_id)
            if worker is None or tile is None:
                continue
            latest = worker.frame_buffer.get_latest(
                after_timestamp=self._last_preview_timestamps.get(camera_id)
            )
            if latest is not None:
                image, timestamp = latest
                self._last_preview_timestamps[camera_id] = timestamp
                tile.preview_widget.set_frame(image)
                self._preview_frames_drawn[camera_id] = self._preview_frames_drawn.get(camera_id, 0) + 1
                self._preview_displayed_total[camera_id] = self._preview_displayed_total.get(camera_id, 0) + 1
                recent = self._preview_recent_frames.get(camera_id)
                if recent is not None and (not recent or timestamp - recent[-1][0] >= 0.2):
                    recent.append((timestamp, image))
            elapsed = now - self._preview_fps_started.get(camera_id, now)
            frames = self._preview_frames_drawn.get(camera_id, 0)
            if elapsed >= 1.0 and frames:
                ui_fps = frames / elapsed
                self._preview_last_ui_fps[camera_id] = ui_fps
                backend = f" · {worker.decode_backend}" if getattr(worker, "decode_backend", "") else ""
                tile.status_label.setText(f"Live preview · {ui_fps:.0f} FPS{backend}")
                self._preview_fps_started[camera_id] = now
                self._preview_frames_drawn[camera_id] = 0
            last_log = self._preview_diag_last_at.get(camera_id, now)
            if self.preview_diagnostics is not None and now - last_log >= 5.0:
                displayed = self._preview_displayed_total.get(camera_id, 0)
                decoded = getattr(worker, "published_frames", 0)
                previous_displayed, previous_decoded = self._preview_diag_last_counts.get(camera_id, (0, 0))
                self.preview_diagnostics.record(
                    "display_summary", camera_id=camera_id,
                    displayed_fps=round((displayed - previous_displayed) / (now - last_log), 1),
                    decoded_fps=round((decoded - previous_decoded) / (now - last_log), 1),
                    last_frame_age_ms=round((now - self._last_preview_timestamps[camera_id]) * 1000)
                    if camera_id in self._last_preview_timestamps else None,
                    backend=getattr(worker, "decode_backend", ""),
                    moving=self.router.is_moving(camera_id),
                    selected=camera_id == self.profile.selected_camera_id,
                )
                self._preview_diag_last_at[camera_id] = now
                self._preview_diag_last_counts[camera_id] = (displayed, decoded)

    def _refresh_motion_state(self) -> None:
        try:
            self.router.refresh_motion()
        except OSError as exc:
            self._report_error(f"Could not refresh camera motion: {exc}")
        self._sync_dispatcher_state()
        self._update_motion_indicators()
        self._update_preset_prompt()
        self._update_integrations()

    def _update_integrations(self) -> None:
        tracking = self.tracking.snapshot()
        self._sync_analysis_sources(tracking)
        production = self.companion_monitor.snapshot()
        companion_error = str(production.get("error") or "")
        if production["enabled"] and companion_error and companion_error != self._last_companion_error:
            self._show_notice(f"Companion: {companion_error}", level="error")
        self._last_companion_error = companion_error
        self.tracking.set_program(set(production["matched"]["program"]))
        status = tracking["model_status"]
        self.ai_status_label.setText(
            "AI error" if status == "error" else f"AI {status}"
        )
        ai_text = {
            "ready": "AI ON", "loading": "AI LOADING", "error": "AI ERROR",
        }.get(status, "AI OFF")
        if self.ai_action.text() != ai_text:
            self.ai_action.setText(ai_text)
        ai_color = {
            "ready": "#187E58", "loading": "#8A5D16", "error": "#B52D33",
        }.get(status, "#343942")
        if self.ai_action.property("statusColor") != ai_color:
            self.ai_action.setProperty("statusColor", ai_color)
            self.ai_action.setStyleSheet(
                f"background: {ai_color}; color: white; font-weight: bold; "
                "border: 1px solid #9FB0C0; border-radius: 4px; padding: 6px 12px;"
            )
        self.ai_status_label.setToolTip(tracking["error"])
        if status == "error" and self.ai_action.isChecked():
            with QtCore.QSignalBlocker(self.ai_action):
                self.ai_action.setChecked(False)
            for worker in self._preview_workers.values():
                worker.set_analysis_enabled(False)
            if self._stick_protection_reason == "ai":
                self._clear_stick_protection()
                self._takeover_pending = False
            self._report_error(f"AI tracking failed: {tracking['error']}")
        selected_state = tracking["cameras"].get(self.router.selected_id, {})
        tracking_selected = selected_state.get("target_id") is not None
        target_text = "STOP TRACKING" if tracking_selected else "Track selected"
        if self.confirm_target_button.text() != target_text:
            self.confirm_target_button.setText(target_text)
            self.confirm_target_button.setStyleSheet(
                "background: #187E58; color: white; font-weight: bold;"
                if tracking_selected else ""
            )
        if production["enabled"]:
            self.companion_status_label.setText(
                "Companion connected" if production["connected"] else "Companion offline"
            )
        else:
            self.companion_status_label.setText("Companion off")
        self.companion_status_label.setToolTip(production["error"])
        for camera_id, tile in self._preview_tiles_by_camera.items():
            state = tracking["cameras"].get(camera_id, {})
            tile.preview_widget.set_tracking(state)
            if status == "ready":
                count = len(state.get("candidates", []))
                face_status = state.get("face_status", "off")
                face_note = (
                    " · Face learned" if state.get("face_learned") else
                    " · Face unavailable" if face_status.startswith("unavailable:") else
                    " · Face waiting" if tracking["options"]["use_face"] else ""
                )
                tile.tracking_label.setText(
                    f"AI {state.get('status', 'idle')} · {state.get('inference_fps', 0):.0f} FPS"
                    f" · {count} person{'s' if count != 1 else ''}{face_note}"
                )
                tile.tracking_label.setToolTip(face_status)
            else:
                tile.tracking_label.setText(f"AI {status}")
                tile.tracking_label.setToolTip("")
            tracking_status = state.get("status") if status == "ready" else status
            tracking_color = {
                "tracking": "#187E58", "manual control": "#8A5D16",
                "target lost": "#A43A38", "waiting for target": "#8A5D16",
                "loading": "#8A5D16", "error": "#A43A38",
            }.get(tracking_status, "#3B4653")
            if tile.tracking_label.property("statusColor") != tracking_color:
                tile.tracking_label.setProperty("statusColor", tracking_color)
                tile.tracking_label.setStyleSheet(
                    f"background: {tracking_color}; color: white; border-radius: 3px; "
                    "padding: 4px 8px; font-weight: bold; font-size: 11pt;"
                )
            tile.set_tally([
                label for group, label in (("program", "PGM"), ("preview", "PVW"), ("monitor", "MON"))
                if camera_id in production["matched"][group]
            ])

    def _sync_analysis_sources(self, tracking: dict | None = None) -> None:
        tracking = tracking if tracking is not None else self.tracking.snapshot()
        for camera_id, token in self._preview_tokens_by_camera.items():
            worker = self._preview_workers.get(token)
            if worker is None:
                continue
            state = tracking["cameras"].get(camera_id, {})
            worker.set_analysis_enabled(
                tracking["enabled"] and (
                    camera_id == self.profile.selected_camera_id
                    or state.get("target_id") is not None
                )
            )

    def _sync_dispatcher_state(self) -> None:
        epoch = self.router.control_epoch
        if epoch != self._last_control_epoch:
            self._last_control_epoch = epoch
            camera_id = self.router.selected_id
            if camera_id != self.profile.selected_camera_id and camera_id is not None:
                self._remote_selection_sync = True
                try:
                    self._select_camera_by_id(camera_id)
                finally:
                    self._remote_selection_sync = False
            elif self.router.control_target in (None, camera_id):
                self._manual.clear()
                self._manual_focus = None
                self._manual_focus_source = None
                self._arm_takeover()
        with QtCore.QSignalBlocker(self.authority_action):
            self.authority_action.setChecked(self.router.authority == "external")
        authority_text = "KEYPAD ACTIVE" if self.router.authority == "external" else "KEYPAD OFF"
        if self.authority_action.text() != authority_text:
            self.authority_action.setText(authority_text)
            self.authority_action.setStyleSheet(
                "background: #8A5D16; color: white; font-weight: bold;"
                if self.router.authority == "external" else
                "background: #343942; color: white; font-weight: bold;"
            )
        self.authority_action.setToolTip(
            "Reclaim software control from the external PTZ keypad"
            if self.router.authority == "external" else
            "Stop software motion and give the external PTZ keypad control"
        )

    def _set_authority(self, external: bool) -> None:
        try:
            if external:
                self.router.handover()
                self.statusBar().showMessage("Hardware keypad has control. Software PTZ is paused.")
            else:
                self.router.reclaim()
                self.statusBar().showMessage("Software control restored. Center the joystick before moving.")
            self._sync_dispatcher_state()
            self._update_motion_indicators()
        except OSError as exc:
            self._report_error(f"Control handover failed: {exc}")
            with QtCore.QSignalBlocker(self.authority_action):
                self.authority_action.setChecked(self.router.authority == "external")

    def _update_motion_indicators(self) -> None:
        for camera_id, tile in self._preview_tiles_by_camera.items():
            tile.set_moving(self.router.is_moving(camera_id))

    def _on_preview_status(self, token: int, message: str) -> None:
        camera_id = self._preview_camera_by_token.get(token)
        if camera_id is None or self._preview_tokens_by_camera.get(camera_id) != token:
            return
        tile = self._preview_tiles_by_camera.get(camera_id)
        if tile is None:
            return
        tile.status_label.setText(message)
        if self.preview_diagnostics is not None:
            self.preview_diagnostics.record(
                "preview_status", camera_id=camera_id, token=token, status=message
            )
        self._preview_fps_started[camera_id] = time.monotonic()
        self._preview_frames_drawn[camera_id] = 0
        if not message.startswith("Live preview"):
            tile.preview_widget.set_message(message)

    def _on_preview_finished(self, token: int) -> None:
        camera_id = self._preview_camera_by_token.pop(token, None)
        self._preview_workers.pop(token, None)
        if camera_id and self._preview_tokens_by_camera.get(camera_id) == token:
            self._preview_tokens_by_camera.pop(camera_id, None)

    def _select_row(self, row: int) -> None:
        if row < self.camera_list.count():
            self.camera_list.setCurrentRow(row)

    def _test_camera(self, camera: Camera | None = None) -> None:
        camera = camera or self._current_camera()
        if camera is None:
            return
        try:
            client = (
                self._status_client_factory(camera) if self._status_client_factory is not None
                else ViscaOverIpClient(camera.host, camera.port)
            )
            power = client.inquiry_power()
            if power is None:
                message = f"{camera.name}: camera replied, power state unknown."
            else:
                message = f"{camera.name}: reachable, power {'on' if power else 'off'}."
        except (OSError, TimeoutError, ValueError) as exc:
            message = f"{camera.name}: no VISCA reply ({exc})."
        self.statusBar().showMessage(message)
        if self._mapping_dialog is not None:
            self._mapping_dialog.learn_status.setText(message)

    def _refresh_devices(self) -> None:
        previous_index = self._device_index
        preferred_guid = self.profile.joystick_guid
        devices = self.joystick.refresh()
        self._devices = devices
        with QtCore.QSignalBlocker(self.device_combo):
            self.device_combo.clear()
            if not devices:
                self.device_combo.addItem("No joystick detected", None)
            else:
                self.device_combo.addItem("Select joystick", None)
                for device in devices:
                    self.device_combo.addItem(f"{device.name} ({device.index})", device.index)
                preferred = next(
                    (
                        row + 1 for row, device in enumerate(devices)
                        if device.guid == preferred_guid and device.index == previous_index
                    ),
                    next(
                        (row + 1 for row, device in enumerate(devices) if device.guid == preferred_guid),
                        0 if preferred_guid else 1,
                    ),
                )
                self.device_combo.setCurrentIndex(preferred)
        selected_index = self.device_combo.currentData()
        if selected_index != previous_index:
            self._device_changed()
        if not devices:
            self.joystick_label.setText(self.joystick.error or "No joystick detected; manual controls remain available.")
        if self._mapping_dialog is not None:
            device = next((item for item in self._devices if item.index == self._device_index), None)
            self._mapping_dialog.set_device(device.name if device else None)

    def _device_changed(self, *_args) -> None:
        new_index = self.device_combo.currentData()
        if new_index != self._device_index:
            try:
                self.router.stop_source("joystick")
            except OSError as exc:
                self.statusBar().showMessage(f"Camera stop failed: {exc}")
            self._device_index = new_index
            self._last_axes = []
            self._last_buttons = []
            self._companion_last_buttons = None
            self._connected = False
            self._farmstick_mode = None
            self._clear_stick_protection()
            self._arm_takeover()
        device = next((item for item in self._devices if item.index == new_index), None)
        if device is not None:
            self.profile.joystick_guid = device.guid
            if "simtask farmstick" in device.name.lower():
                mapping = self.profile.mapping
                if not self.profile.farmstick_controls_configured:
                    defaults = JoystickMapping()
                    preset = farmstick_mapping(mapping)
                    updates = {
                        field.name: getattr(preset, field.name)
                        for field in fields(JoystickMapping)
                        if getattr(mapping, field.name) == getattr(defaults, field.name)
                        and getattr(preset, field.name) != getattr(mapping, field.name)
                        and (field.name != "invert_zoom" or mapping.zoom_axis == -1)
                    }
                    mapping = replace(mapping, **updates)
                    self.profile.farmstick_controls_configured = True
                if mapping != self.profile.mapping:
                    self.profile.mapping = mapping
                    self._load_mapping()
        elif self._devices:
            self.profile.joystick_guid = ""
        self._save_profile()

    def _observe_farmstick_mode(self, device: JoystickDevice | None, buttons: list[bool]) -> None:
        if device is None or "simtask farmstick" not in device.name.lower():
            return
        # The physical MODE key is not a numbered SDL button. B31 is separate.
        drive_active = any(button_down(buttons, i) for i in (26, 27, 28, 29, 31, 32))
        work_active = any(button_down(buttons, i) for i in (33, 34, 35, 36, 37, 38))
        if drive_active != work_active:
            self._farmstick_mode = "drive" if drive_active else "work"

    def _poll(self) -> None:
        self._sync_dispatcher_state()
        reading = self.joystick.poll(self._device_index) if self._device_index is not None else None
        if reading is None:
            self._companion_last_buttons = None
            if self._preset_hold_button is not None:
                self._cancel_preset_operation("Controller disconnected; preset operation cancelled.")
            self._clear_stick_protection()
            if self._mapping_dialog is not None:
                self._mapping_dialog.receive_input(None)
            if self._connected:
                try:
                    self.router.stop_source("joystick")
                except OSError as exc:
                    self.statusBar().showMessage(f"Camera stop failed after joystick disconnect: {exc}")
                self._connected = False
                self._farmstick_mode = None
                self._last_axes = []
                self._last_buttons = []
                self._clear_stick_protection()
                self._arm_takeover()
                self.joystick_label.setText("Joystick disconnected; joystick driven cameras stopped.")
                self._show_notice("JOYSTICK DISCONNECTED · joystick driven cameras stopped")
            self._apply_inputs([], [], connected=False)
            return

        axes, buttons = reading
        device = next((item for item in self._devices if item.index == self._device_index), None)
        self._observe_farmstick_mode(device, buttons)
        if self._mapping_dialog is not None:
            self._mapping_dialog.receive_input(reading)
            self._last_axes = axes
            self._last_buttons = buttons
            self._companion_last_buttons = list(buttons)
            return
        if not self._connected:
            self._connected = True
            self._arm_takeover(axes, buttons)
            self._protect_if_off_center("connect", axes, buttons)
        mapping = self.profile.mapping

        self._route_companion_button_edges(buttons)

        def pressed_edge(index: int) -> bool:
            return button_down(buttons, index) and not button_down(self._last_buttons, index)

        is_farmstick = device is not None and "simtask farmstick" in device.name.lower()
        if is_farmstick:
            # The wheel directions differ by hardware mode, but its press is B25 in both.
            if (pressed_edge(24) and self._farmstick_mode is None
                    and 24 in mapping.buttons_for("target_confirm")
                    and 24 in mapping.buttons_for("auto_exposure")):
                self._show_notice("FARMSTICK MODE UNKNOWN · move the wheel once before pressing it")

        def pressed_action(action: str) -> bool:
            indices = mapping.buttons_for(action)
            if (is_farmstick and action in ("target_confirm", "auto_exposure")
                    and 24 in mapping.buttons_for("target_confirm")
                    and 24 in mapping.buttons_for("auto_exposure")):
                required = "drive" if action == "target_confirm" else "work"
                indices = tuple(i for i in indices if i != 24 or self._farmstick_mode == required)
            return any(pressed_edge(index) for index in indices)

        def down_action(action: str) -> bool:
            return any(button_down(buttons, index) for index in mapping.buttons_for(action))

        if pressed_action("stop_all"):
            self._stop_all_now()
            self._arm_takeover(axes, buttons)
            self._last_axes = axes
            self._last_buttons = buttons
            return
        if pressed_action("stop_selected"):
            self._stop_now()
            self._arm_takeover(axes, buttons)
            self._last_axes = axes
            self._last_buttons = buttons
            return
        for slot in range(MAX_CAMERAS):
            if pressed_action(f"stop_{slot + 1}"):
                if slot < len(self.profile.cameras):
                    self._stop_camera_by_id(self.profile.cameras[slot].id)
                    if self.profile.cameras[slot].id == self.router.selected_id:
                        self._arm_takeover(axes, buttons)
                self._last_axes = axes
                self._last_buttons = buttons
                return

        self._poll_preset_buttons(buttons, self._last_buttons, mapping)

        selected_before = self.router.selected_id
        previous_edge = pressed_action("previous_camera")
        next_edge = pressed_action("next_camera")
        if previous_edge != next_edge and self.camera_list.count():
            delta = -1 if previous_edge else 1
            self.camera_list.setCurrentRow((self.camera_list.currentRow() + delta) % self.camera_list.count())
        wheel_previous = pressed_action("wheel_previous")
        wheel_next = pressed_action("wheel_next")
        if wheel_previous != wheel_next:
            self._queue_camera_selection(-1 if wheel_previous else 1)
        if pressed_action("wheel_confirm") and self._pending_camera_id:
            self._select_camera_by_id(self._pending_camera_id)
        if pressed_action("home"):
            self._send_action("home")
        if pressed_action("zoom_wide"):
            self._send_action("zoom_wide")
        if pressed_action("autofocus"):
            self._toggle_autofocus()
        if pressed_action("switch_mode"):
            self.switch_mode_button.setChecked(not self.switch_mode_button.isChecked())
        if pressed_action("switch_camera"):
            self._switch_current()
        if pressed_action("preview_glitch"):
            self._mark_preview_glitch()
        if pressed_action("target_previous"):
            self._cycle_target(-1)
        if pressed_action("target_next"):
            self._cycle_target(1)
        if pressed_action("target_confirm"):
            self._confirm_target()
        if pressed_action("tracking_release"):
            self._release_target()
        if pressed_action("iris_close"):
            self._iris_step("close")
        if pressed_action("iris_open"):
            self._iris_step("open")
        if pressed_action("wb_previous"):
            self._cycle_white_balance(-1)
        if pressed_action("wb_next"):
            self._cycle_white_balance(1)
        if pressed_action("gain_up"):
            self._gain_step("up")
        if pressed_action("gain_down"):
            self._gain_step("down")
        if pressed_action("auto_exposure"):
            self._one_touch()
        switch_buttons = set(mapping.buttons_for("switch_camera"))
        for slot in range(MAX_CAMERAS):
            if any(pressed_edge(index) for index in mapping.buttons_for(f"camera_{slot + 1}")
                   if index not in switch_buttons):
                self._select_row(slot)
                break
        if self.router.selected_id != selected_before:
            self._arm_takeover(axes, buttons)
        near_buttons = mapping.buttons_for("focus_near")
        far_buttons = mapping.buttons_for("focus_far")
        near_down = down_action("focus_near")
        far_down = down_action("focus_far")
        if self._manual_focus_source == "joystick" and self._manual_focus == "near" and (not near_down or far_down):
            self._manual_focus_released("near")
        if self._manual_focus_source == "joystick" and self._manual_focus == "far" and (not far_down or near_down):
            self._manual_focus_released("far")
        if near_down != far_down and self._manual_focus_source != "keyboard":
            direction = "near" if near_down else "far"
            if any(pressed_edge(index) for index in (near_buttons if near_down else far_buttons)):
                self._manual_focus_pressed(direction, source="joystick")
            elif self._manual_focus == direction:
                try:
                    self.router.focus(direction)
                except OSError as exc:
                    self.statusBar().showMessage(f"VISCA focus send failed: {exc}")
        self._last_axes = axes
        self._last_buttons = buttons
        name = device.name if device else "Joystick"
        axis_text = ", ".join(f"{index}:{value:+.2f}" for index, value in enumerate(axes))
        pressed = ", ".join(str(index + 1) for index, down in enumerate(buttons) if down) or "none"
        mode_text = f" | {self._farmstick_mode.upper() if self._farmstick_mode else 'MODE ?'}" if is_farmstick else ""
        self.joystick_label.setText(f"{name}{mode_text} | axes {axis_text or 'none'} | pressed buttons {pressed}")
        self._apply_inputs(axes, buttons, connected=True)

    def _route_companion_button_edges(self, buttons: list[bool]) -> None:
        previous = self._companion_last_buttons
        self._companion_last_buttons = list(buttons)
        if previous is None or not self.profile.companion.enabled:
            return
        for index, location in sorted(self.profile.companion.controller_buttons.items()):
            if button_down(buttons, index) and not button_down(previous, index):
                try:
                    self.companion_monitor.press_button(location)
                except (RuntimeError, ValueError) as exc:
                    self._report_error(f"Companion button {index + 1} failed: {exc}")

    def _apply_inputs(self, axes: list[float], buttons: list[bool], connected: bool) -> None:
        stick_motion = motion_from_joystick(
            axes, buttons, self.profile.mapping, self.pan_speed.value(), self.zoom_speed.value()
        ) if connected else Motion()
        if connected:
            self.router.observe_joystick(stick_motion)
        if self._stick_protection_reason is not None and connected:
            if CameraCommandDispatcher._is_neutral(stick_motion):
                self._clear_stick_protection()
                self._arm_takeover(axes, buttons)
                self.statusBar().showMessage(
                    "Joystick centered. Move it again to take control; existing motion continues."
                )
                if not self._manual:
                    return
            elif not self._manual:
                return
        motion = Motion() if self._stick_protection_reason is not None else stick_motion
        if self._manual:
            pan_dir = 2 if "right" in self._manual else (1 if "left" in self._manual else 3)
            tilt_dir = 2 if "down" in self._manual else (1 if "up" in self._manual else 3)
            if any(direction in self._manual for direction in ("left", "right", "up", "down")):
                motion = replace(
                    motion,
                    pan_dir=pan_dir,
                    tilt_dir=tilt_dir,
                    pan_speed=self.pan_speed.value(),
                    tilt_speed=min(20, self.pan_speed.value()),
                )
            if "zoom_in" in self._manual or "zoom_out" in self._manual:
                direction = "in" if "zoom_in" in self._manual else "out"
                motion = replace(motion, zoom_dir=direction, zoom_speed=self.zoom_speed.value())
        faster = "speed_faster" in self._keyboard_speed_holds
        slower = "speed_slower" in self._keyboard_speed_holds
        if faster != slower:
            motion = replace(
                motion,
                pan_speed=(24 if faster else 1) if motion.pan_dir != 3 else 1,
                tilt_speed=(20 if faster else 1) if motion.tilt_dir != 3 else 1,
                zoom_speed=(7 if faster else 1) if motion.zoom_dir != "stop" else 0,
            )
        if self._takeover_pending:
            if self._manual:
                pass
            elif not connected:
                return
            elif self._takeover_axes is None or self._takeover_buttons is None:
                self._takeover_axes = list(axes)
                self._takeover_buttons = list(buttons)
                return
            elif not self._takeover_input_changed(axes, buttons):
                return
            self._takeover_pending = False
        camera_id = self.router.selected_id
        tracking_state = (
            self.tracking.snapshot(camera_id)["cameras"].get(camera_id, {})
            if camera_id is not None else {}
        )
        tracked = bool(camera_id and tracking_state.get("target_id") is not None)
        neutral = CameraCommandDispatcher._is_neutral(motion)
        if tracked and (connected or self._manual):
            if neutral:
                if not tracking_state.get("manual_paused"):
                    return
                if self._manual_focus_source == "joystick" and self._manual_focus:
                    self._joystick_neutral_since.pop(camera_id, None)
                    return
                self._joystick_neutral_since.setdefault(camera_id, time.monotonic())
            else:
                self._joystick_neutral_since.pop(camera_id, None)
                try:
                    self.tracking.pause_for_manual(camera_id)
                except OSError as exc:
                    self.statusBar().showMessage(f"Could not pause AI tracking: {exc}")
                    return
        try:
            applied = self.router.apply(motion, source="manual" if self._manual else "joystick")
            self._update_motion_indicators()
            if (applied and tracked and connected and neutral and not self._manual
                    and time.monotonic() - self._joystick_neutral_since[camera_id] >= 0.25):
                self.tracking.resume_after_manual(camera_id)
                self._joystick_neutral_since.pop(camera_id, None)
        except (OSError, PermissionError) as exc:
            self._report_error(f"VISCA send failed: {exc}")
            self._arm_takeover(axes, buttons)

    def _protect_if_off_center(
        self, reason: str, axes: list[float] | None = None,
        buttons: list[bool] | None = None,
    ) -> bool:
        if axes is None or buttons is None:
            if self._device_index is None:
                return False
            reading = self.joystick.poll(self._device_index)
            if reading is None:
                return False
            axes, buttons = reading
        motion = motion_from_joystick(
            axes, buttons, self.profile.mapping, self.pan_speed.value(), self.zoom_speed.value()
        )
        if CameraCommandDispatcher._is_neutral(motion):
            return False
        if self._stick_protection_reason != "camera" or reason == "camera":
            self._stick_protection_reason = reason
        self._highlight_preview_tiles()
        self._update_notice_banner()
        self.statusBar().showMessage(
            "Center joystick to unlock PTZ. Existing camera motion continues."
        )
        return True

    def _clear_stick_protection(self) -> None:
        if self._stick_protection_reason is None:
            return
        self._stick_protection_reason = None
        self._highlight_preview_tiles()
        self._update_notice_banner()

    def _arm_takeover(
        self, axes: list[float] | None = None, buttons: list[bool] | None = None,
    ) -> None:
        self._takeover_pending = True
        if self._connected and (axes is None or buttons is None) and self._device_index is not None:
            reading = self.joystick.poll(self._device_index)
            if reading is not None:
                axes, buttons = reading
        self._takeover_axes = list(axes if axes is not None else self._last_axes) if self._connected else None
        self._takeover_buttons = list(buttons if buttons is not None else self._last_buttons) if self._connected else None

    def _takeover_input_changed(self, axes: list[float], buttons: list[bool]) -> bool:
        mapping = self.profile.mapping
        baseline_axes = self._takeover_axes or []
        baseline_buttons = self._takeover_buttons or []
        for index in (mapping.pan_axis, mapping.tilt_axis, mapping.zoom_axis):
            if 0 <= index < len(axes) and index < len(baseline_axes):
                before, after = baseline_axes[index], axes[index]
                if abs(after - before) >= 0.08:
                    return True
        return any(
            button_down(baseline_buttons, index) != button_down(buttons, index)
            for action in ("zoom_in", "zoom_out", "pan_left", "pan_right", "tilt_up", "tilt_down")
            for index in mapping.buttons_for(action)
        )

    def _manual_pressed(self, direction: str) -> None:
        self._manual.add(direction)
        self._apply_inputs(self._last_axes, self._last_buttons, self._connected)

    def _manual_released(self, direction: str) -> None:
        if direction not in self._manual:
            return
        self._manual.discard(direction)
        if self._manual:
            self._apply_inputs(self._last_axes, self._last_buttons, self._connected)
            return
        try:
            self.router.apply(Motion(), source="manual")
            self._update_motion_indicators()
        except OSError as exc:
            self.statusBar().showMessage(f"VISCA stop failed: {exc}")
        camera_id = self.router.selected_id
        if camera_id is not None:
            self._schedule_manual_resume(camera_id)
        self._arm_takeover()

    def _schedule_manual_resume(self, camera_id: str) -> None:
        QtCore.QTimer.singleShot(260, lambda: self._resume_manual_if_idle(camera_id))

    def _resume_manual_if_idle(self, camera_id: str) -> None:
        if camera_id != self.router.selected_id or self._manual or self._manual_focus:
            return
        if self._connected:
            motion = motion_from_joystick(
                self._last_axes, self._last_buttons, self.profile.mapping,
                self.pan_speed.value(), self.zoom_speed.value(),
            )
            if not CameraCommandDispatcher._is_neutral(motion):
                return
        try:
            self.tracking.resume_after_manual(camera_id)
        except (OSError, PermissionError) as exc:
            self._report_error(f"Could not resume AI tracking: {exc}")

    def _set_preset_operation(self, operation: str) -> None:
        camera = self._current_camera()
        if camera is None:
            self.statusBar().showMessage("Select a camera before using presets.")
            return
        if self._preset_operation == operation and self._preset_armed_camera_id == camera.id:
            self._cancel_preset_operation("Preset operation cancelled.")
            return
        self._preset_operation = operation
        self._preset_armed_camera_id = camera.id
        self._preset_hold_button = None
        self._preset_hold_slot = None
        self._preset_hold_started = 0.0
        self._preset_notice = ""
        self._update_preset_prompt()

    def _cancel_preset_operation(self, message: str = "") -> None:
        self._preset_operation = None
        self._preset_armed_camera_id = None
        self._preset_hold_button = None
        self._preset_hold_slot = None
        self._preset_hold_started = 0.0
        self._preset_notice = message
        self._preset_notice_until = time.monotonic() + 4 if message else 0.0
        if hasattr(self, "preset_prompt"):
            self._update_preset_prompt()

    def _show_notice(self, message: str, level: str = "warning", seconds: float = 5.0) -> None:
        self._notice_message = message
        self._notice_level = level
        self._notice_until = time.monotonic() + seconds
        self._update_notice_banner()

    def _report_error(self, message: str) -> None:
        self.statusBar().showMessage(message)
        self._show_notice(message, level="error")

    def _update_notice_banner(self) -> None:
        operation = self._preset_operation
        now = time.monotonic()
        notice_active = bool(self._notice_message and now < self._notice_until)
        if operation is not None and self._preset_hold_button is not None:
            remaining = max(0.0, 3.0 - (now - self._preset_hold_started))
            text = (
                f"{operation.upper()} {self._preset_hold_slot}: {remaining:.1f}s · HOLD"
                if remaining > 0 else
                f"{operation.upper()} {self._preset_hold_slot}: RELEASE NOW"
            )
            color = "#8A5D16" if operation == "save" else "#A43A38"
        elif notice_active and self._notice_level == "error":
            text, color = self._notice_message, "#A43A38"
        elif self._stick_protection_reason is not None:
            text, color = "CENTER JOYSTICK · PTZ PROTECTED", "#A43A38"
        elif operation is not None:
            text = f"{operation.upper()} ARMED · hold A–D for 3s"
            color = "#8A5D16" if operation == "save" else "#A43A38"
        elif notice_active:
            text, color = self._notice_message, "#8A5D16"
        else:
            self.notice_banner.hide()
            return
        if self.notice_banner.text() != text:
            self.notice_banner.setText(text)
            self.notice_banner.setToolTip(text)
        if self.notice_banner.property("bannerColor") != color:
            self.notice_banner.setProperty("bannerColor", color)
            self.notice_banner.setStyleSheet(
                f"background: {color}; color: white; font-weight: bold; "
                "font-size: 11pt; border-radius: 4px; padding: 6px 10px;"
            )
        if self.notice_banner.isHidden():
            self.notice_banner.show()

    def _update_preset_prompt(self) -> None:
        operation = self._preset_operation
        if operation is not None:
            camera = self._current_camera()
            if self._preset_hold_button is not None:
                remaining = max(0.0, 3.0 - (time.monotonic() - self._preset_hold_started))
                text = (
                    f"{operation.upper()} {self._preset_hold_slot}: "
                    f"{remaining:.1f}s — hold, then release to confirm."
                    if remaining > 0 else
                    f"{operation.upper()} {self._preset_hold_slot}: ready — release to confirm."
                )
            else:
                text = (
                    f"{operation.upper()} ARMED for {camera.name if camera else 'camera'}: "
                    "hold preset A–D for 3 seconds on the controller, then release. "
                    "Click A–D on screen to apply immediately. Press the same mode again to cancel."
                )
            color = "#8A5D16" if operation == "save" else "#A43A38"
        elif self._preset_notice and time.monotonic() < self._preset_notice_until:
            text = self._preset_notice
            color = "#187E58" if "saved" in text.lower() or "recalled" in text.lower() else "#52606D"
        else:
            text = "Press A–D to recall. Press SAVE or CLEAR to arm the next preset."
            color = "#343942"
        if self.preset_prompt.text() != text:
            self.preset_prompt.setText(text)
        self._update_notice_banner()
        if self.preset_prompt.property("promptColor") != color:
            self.preset_prompt.setProperty("promptColor", color)
            self.preset_prompt.setStyleSheet(
                f"background: {color}; color: white; font-weight: bold; "
                "border-radius: 4px; padding: 7px;"
            )
        if getattr(self, "_preset_button_mode", None) != operation:
            self._preset_button_mode = operation
            self.preset_save_button.setStyleSheet(
                "background: #8A5D16; color: white; font-weight: bold;"
                if operation == "save" else ""
            )
            self.preset_clear_button.setStyleSheet(
                "background: #A43A38; color: white; font-weight: bold;"
                if operation == "clear" else ""
            )

    def _activate_preset(self, slot: str) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        operation = self._preset_operation or "recall"
        if self._preset_operation and camera.id != self._preset_armed_camera_id:
            self._cancel_preset_operation("Camera changed; preset operation cancelled.")
            return
        number = self.profile.preset_number(camera.id, slot)
        if operation in ("recall", "save") and not self._stop_now():
            return
        try:
            client = self.router.client()
            if client is None:
                return
            getattr(client, f"preset_{operation}")(number)
        except (OSError, ValueError, AttributeError) as exc:
            self._cancel_preset_operation(f"Preset {operation} failed: {exc}")
            self._report_error(f"Preset {operation} failed: {exc}")
            return
        past = {"recall": "recalled", "save": "saved", "clear": "cleared"}[operation]
        message = f"{camera.name}: preset {slot} (VISCA {number}) {past}."
        self._cancel_preset_operation(message)
        self.statusBar().showMessage(message)

    def _poll_preset_buttons(
        self, buttons: list[bool], previous: list[bool], mapping: JoystickMapping,
    ) -> None:
        def edge(action: str) -> bool:
            return any(
                button_down(buttons, index) and not button_down(previous, index)
                for index in mapping.buttons_for(action)
            )

        if edge("preset_save"):
            self._set_preset_operation("save")
        if edge("preset_clear"):
            self._set_preset_operation("clear")
        if self._preset_hold_button is not None:
            if button_down(buttons, self._preset_hold_button):
                self._update_preset_prompt()
                return
            slot = self._preset_hold_slot
            elapsed = time.monotonic() - self._preset_hold_started
            self._preset_hold_button = None
            self._preset_hold_slot = None
            self._preset_hold_started = 0.0
            if elapsed >= 3.0 and slot is not None:
                self._activate_preset(slot)
            else:
                self._update_preset_prompt()
            return
        for slot in PRESET_SLOTS:
            action = f"preset_{slot.lower()}"
            for index in mapping.buttons_for(action):
                if not button_down(buttons, index) or button_down(previous, index):
                    continue
                if self._preset_operation is None:
                    self._activate_preset(slot)
                else:
                    self._preset_hold_button = index
                    self._preset_hold_slot = slot
                    self._preset_hold_started = time.monotonic()
                    self._update_preset_prompt()
                return

    def _stop_now(self) -> bool:
        self._cancel_preset_operation()
        self._manual.clear()
        self._manual_focus = None
        self._manual_focus_source = None
        self._arm_takeover()
        try:
            if not self.router.stop():
                self.statusBar().showMessage("External hardware control is active.")
                return False
            if self.router.selected_id is not None:
                self.tracking.release(self.router.selected_id)
            self._update_motion_indicators()
            self.statusBar().showMessage("Selected camera stopped. Move the joystick to resume.")
            return True
        except OSError as exc:
            self._report_error(f"Camera stop failed: {exc}")
            return False

    def _stop_camera_by_id(self, camera_id: str) -> bool:
        camera = next((item for item in self.profile.cameras if item.id == camera_id), None)
        if camera is None:
            return False
        if camera_id == self.router.selected_id:
            self._cancel_preset_operation()
            self._manual.clear()
            self._manual_focus = None
            self._manual_focus_source = None
            self._arm_takeover()
        try:
            if not self.router.stop_camera(camera_id):
                self.statusBar().showMessage("External hardware control is active.")
                return False
            self.tracking.release(camera_id)
            self._update_motion_indicators()
            self.statusBar().showMessage(f"{camera.name} stopped.")
            return True
        except OSError as exc:
            self._report_error(f"Could not stop {camera.name}: {exc}")
            return False

    def _stop_all_now(self) -> bool:
        self._cancel_preset_operation()
        self._manual.clear()
        self._manual_focus = None
        self._manual_focus_source = None
        self._arm_takeover()
        try:
            if not self.router.stop_all():
                self.statusBar().showMessage("External hardware control is active.")
                return False
            self.tracking.release_all()
            self._update_motion_indicators()
            self.statusBar().showMessage("All cameras stopped. Move the joystick to resume.")
            return True
        except OSError as exc:
            self._report_error(f"One or more camera stops failed: {exc}")
            return False

    def _send_action(self, method: str) -> None:
        if self._current_camera() is None:
            return
        if not self._stop_now():
            return
        try:
            client = self.router.client()
            if client is not None:
                if method == "home" and self.profile.home_method == "preset":
                    client.preset_recall(self.profile.home_preset)
                    self.statusBar().showMessage(
                        f"Home recalled VISCA preset {self.profile.home_preset}."
                    )
                else:
                    getattr(client, method)()
                    self.statusBar().showMessage("Command sent.")
        except (OSError, ValueError, AttributeError) as exc:
            self._report_error(f"VISCA send failed: {exc}")

    def _send_lens_action(self, method: str) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            client = self.router.client()
            if client is not None:
                getattr(client, method)()
                if method == "exposure_auto":
                    self._set_exposure_mode(camera.id, "Full Auto")
                self.statusBar().showMessage(f"{camera.name}: {method.replace('_', ' ')} sent.")
        except OSError as exc:
            self._report_error(f"VISCA send failed: {exc}")

    def _toggle_autofocus(self) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            client = self.router.client()
            if client is None:
                return
            mode = self._af_modes.get(camera.id)
            if mode is None:
                mode = client.inquiry_focus_mode()
            if mode not in ("Auto", "Manual"):
                self.statusBar().showMessage(f"{camera.name}: autofocus state unavailable.")
                return
            if mode == "Manual":
                self.router.focus(None)
                self._manual_focus = None
                self._manual_focus_source = None
                client.autofocus_on()
                self._set_af_mode(camera.id, "Auto")
                self.statusBar().showMessage(f"{camera.name}: autofocus on.")
            else:
                client.autofocus_off()
                self._set_af_mode(camera.id, "Manual")
                self.statusBar().showMessage(f"{camera.name}: autofocus off.")
        except OSError as exc:
            self._report_error(f"VISCA send failed: {exc}")

    def _ensure_manual_focus(self) -> bool:
        camera = self._current_camera()
        if camera is None:
            return False
        try:
            client = self.router.client()
            if client is None:
                return False
            client.autofocus_off()
            self._set_af_mode(camera.id, "Manual")
            return True
        except OSError as exc:
            self._report_error(f"VISCA send failed: {exc}")
            return False

    def _iris_step(self, direction: str) -> None:
        if not self._ensure_manual_focus():
            return
        try:
            client = self.router.client()
            if client is not None:
                client.exposure_manual()
                camera = self._current_camera()
                if camera is not None:
                    self._set_exposure_mode(camera.id, "Manual")
                getattr(client, f"iris_{direction}")()
                self.statusBar().showMessage(f"Iris {direction}; AF off, exposure manual.")
        except OSError as exc:
            self._report_error(f"VISCA send failed: {exc}")

    def _gain_step(self, direction: str) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            client = self.router.client()
            if client is None:
                return
            if self._exposure_modes.get(camera.id) != "Manual":
                client.exposure_manual()
                self._set_exposure_mode(camera.id, "Manual")
            getattr(client, f"gain_{direction}")()
            self.statusBar().showMessage(f"{camera.name}: gain {direction}; iris and gain manual.")
        except OSError as exc:
            self._report_error(f"VISCA gain failed: {exc}")

    def _cycle_white_balance(self, delta: int) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            client = self.router.client()
            if client is None:
                return
            current = self._white_balance_modes.get(camera.id)
            if current not in WHITE_BALANCE_MODES:
                current = client.inquiry_white_balance_mode()
            names = tuple(WHITE_BALANCE_MODES)
            next_index = (names.index(current) + delta) % len(names) if current in names else 0
            mode = names[next_index]
            client.white_balance_mode(mode)
            self._set_white_balance_mode(camera.id, mode)
            self.statusBar().showMessage(f"{camera.name}: white balance {mode}.")
        except (OSError, ValueError) as exc:
            self._report_error(f"VISCA white balance failed: {exc}")

    def _one_touch(self) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            client = self.router.client()
            if client is None:
                return
            actions = []
            if self.profile.one_touch_auto_exposure:
                client.exposure_auto()
                self._set_exposure_mode(camera.id, "Full Auto")
                actions.append("iris/gain auto")
            if self.profile.one_touch_white_balance == "one_push":
                client.white_balance_mode("One Push")
                client.white_balance_one_push()
                self._set_white_balance_mode(camera.id, "One Push")
                actions.append("one push WB")
            elif self.profile.one_touch_white_balance == "auto":
                client.white_balance_mode("Auto")
                self._set_white_balance_mode(camera.id, "Auto")
                actions.append("WB auto")
            if self.profile.one_touch_autofocus:
                self.router.focus(None)
                self._manual_focus = None
                self._manual_focus_source = None
                client.autofocus_on()
                self._set_af_mode(camera.id, "Auto")
                actions.append("AF on")
            if actions:
                self.statusBar().showMessage(f"{camera.name}: {', '.join(actions)}.")
        except (OSError, ValueError) as exc:
            self._report_error(f"VISCA one touch failed: {exc}")

    def _manual_focus_pressed(self, direction: str, source: str = "manual") -> None:
        if not self._ensure_manual_focus():
            return
        if self.router.selected_id is not None:
            try:
                if self.tracking.pause_for_manual(self.router.selected_id):
                    self._joystick_neutral_since.pop(self.router.selected_id, None)
            except OSError as exc:
                self.statusBar().showMessage(f"Could not pause AI tracking: {exc}")
                return
        try:
            self.router.focus(direction, source=source)
            self._manual_focus = direction
            self._manual_focus_source = source
        except OSError as exc:
            self._report_error(f"VISCA send failed: {exc}")

    def _manual_focus_released(self, direction: str) -> None:
        if self._manual_focus != direction:
            return
        try:
            self.router.focus(None)
        except OSError as exc:
            self._report_error(f"VISCA focus stop failed: {exc}")
        self._manual_focus = None
        self._manual_focus_source = None
        camera_id = self.router.selected_id
        if camera_id is not None:
            self._schedule_manual_resume(camera_id)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._mapping_dialog is not None:
            self._mapping_dialog.reject()
        QtWidgets.QApplication.instance().removeEventFilter(self)
        self._release_keyboard_holds()
        self.poll_timer.stop()
        self.ai_startup_timer.stop()
        self.device_timer.stop()
        self.preview_timer.stop()
        self.motion_timer.stop()
        self._stop_api()
        self.companion_monitor.stop()
        try:
            self.tracking.stop()
        except OSError as exc:
            self.statusBar().showMessage(f"Could not stop AI motion: {exc}")
        self._stop_all_now()
        for camera_id in list(self._preview_tokens_by_camera):
            self._stop_camera_preview(camera_id)
        focus_workers = list(self._focus_workers.values())
        for camera_id in list(self._focus_workers):
            self._stop_focus_worker(camera_id)
        for worker in self._preview_workers.values():
            worker.stop()
        deadline = time.monotonic() + 2.7
        for worker in list(self._preview_workers.values()):
            if worker.is_alive():
                worker.join(max(0.0, deadline - time.monotonic()))
        for worker in focus_workers:
            if worker.is_alive():
                worker.join(max(0.0, deadline - time.monotonic()))
        self._save_settings()
        if self.preview_diagnostics is not None:
            self.preview_diagnostics.record("app_closed")
            self.preview_diagnostics.close()
        super().closeEvent(event)
