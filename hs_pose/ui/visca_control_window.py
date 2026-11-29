"""Standalone PyQt control desk for multiple VISCA-over-IP cameras."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path
import time
from typing import Callable
from uuid import uuid4

from PyQt5 import QtCore, QtGui, QtWidgets

from hs_pose.joystick_input import JoystickDevice, JoystickInput
from hs_pose.constants import DEFAULT_VISCA_PORT
from hs_pose.focus_status_worker import FocusStatusWorker
from hs_pose.multi_visca import (
    Camera, ControllerProfile, JoystickMapping, Motion, PROFILE_PATH, ViscaRouter,
    button_down, farmstick_mapping, load_profile, motion_from_joystick, save_profile,
)
from hs_pose.command_dispatcher import CameraCommandDispatcher
from hs_pose.companion_integration import CompanionMonitor
from hs_pose.http_api import HttpApiServer
from hs_pose.multi_camera_tracking import PoseModel, TrackingCoordinator
from hs_pose.preview_worker import PreviewWorker
from hs_pose.ui.api_settings_dialog import ApiSettingsDialog
from hs_pose.ui.companion_settings_dialog import CompanionSettingsDialog
from hs_pose.ui.controller_map_dialog import ControllerMapDialog


MAX_CAMERAS = 4


class PreviewWidget(QtWidgets.QWidget):
    """Draw the latest frame with its aspect ratio intact."""

    size_changed = QtCore.pyqtSignal(int, int)
    clicked = QtCore.pyqtSignal()
    clicked_at = QtCore.pyqtSignal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(280, 160)
        self._image = QtGui.QImage()
        self._message = "Select a camera to preview"
        self._moving = False
        self._candidates: list[dict] = []
        self._selected_target_id: int | None = None
        self._tracked_target_id: int | None = None
        self._tracking_status = ""
        self._tally_flags: list[str] = []

    def set_tracking(self, state: dict | None) -> None:
        state = state or {}
        self._candidates = state.get("candidates", [])
        self._selected_target_id = state.get("selected_candidate_id")
        self._tracked_target_id = state.get("target_id")
        self._tracking_status = state.get("status", "")
        self.update()

    def set_tally(self, flags: list[str]) -> None:
        if flags != self._tally_flags:
            self._tally_flags = flags
            self.update()

    def set_moving(self, moving: bool) -> None:
        if self._moving != moving:
            self._moving = moving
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
            self._paint_motion_badge(painter)
            self._paint_tally(painter)
            return
        target = self._image_rect()
        painter.drawImage(target, self._image)
        self._paint_targets(painter, target)
        self._paint_motion_badge(painter)
        self._paint_tally(painter)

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
            painter.setPen(QtGui.QPen(QtGui.QColor(color), 3 if target_id in (
                self._tracked_target_id, self._selected_target_id
            ) else 2))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRect(target)
            painter.fillRect(QtCore.QRectF(target.left(), target.top(), 66, 22), QtGui.QColor(color))
            painter.setPen(QtGui.QColor("#15202b"))
            painter.drawText(QtCore.QRectF(target.left() + 4, target.top(), 60, 22),
                             QtCore.Qt.AlignVCenter, f"Person {target_id}")

    def _paint_tally(self, painter: QtGui.QPainter) -> None:
        if not self._tally_flags and self._tracking_status not in ("tracking", "target lost"):
            return
        labels = self._tally_flags[:]
        if self._tracking_status == "tracking":
            labels.append("TRACKING")
        elif self._tracking_status == "target lost":
            labels.append("TARGET LOST")
        x = self.width() - 10
        for label in reversed(labels):
            width = 92 if len(label) > 4 else 52
            x -= width
            color = "#9f2727" if label == "PGM" else (
                "#286645" if label in ("PVW", "TRACKING") else "#6b5220"
            )
            painter.fillRect(x, 10, width - 4, 25, QtGui.QColor(color))
            painter.setPen(QtGui.QColor("white"))
            painter.drawText(QtCore.QRect(x, 10, width - 4, 25), QtCore.Qt.AlignCenter, label)

    def _paint_motion_badge(self, painter: QtGui.QPainter) -> None:
        if not self._moving:
            return
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor("#aa3825"))
        painter.drawRoundedRect(10, 10, 94, 26, 4, 4)
        painter.setPen(QtGui.QColor("#ffffff"))
        painter.drawText(QtCore.QRect(10, 10, 94, 26), QtCore.Qt.AlignCenter, "MOVING")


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
        self.title_button.setStyleSheet("text-align: left; font-weight: bold;")
        self.title_button.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.af_label = QtWidgets.QLabel("AF ?")
        self.af_label.setMinimumWidth(66)
        self.af_label.setAlignment(QtCore.Qt.AlignCenter)
        self.af_label.setToolTip("Autofocus state reported by the camera")
        self.iris_label = QtWidgets.QLabel("IRIS ?")
        self.iris_label.setFixedWidth(112)
        self.iris_label.setAlignment(QtCore.Qt.AlignCenter)
        self.iris_label.setToolTip("Iris control state reported by the camera")
        self.reconnect_button = QtWidgets.QPushButton("↻")
        self.reconnect_button.setToolTip("Reconnect this camera preview")
        self.reconnect_button.setFixedWidth(34)
        self.stop_motion_button = QtWidgets.QPushButton("■")
        self.stop_motion_button.setToolTip("Stop motion on this camera")
        self.stop_motion_button.setFixedWidth(34)
        self.stop_motion_button.setStyleSheet("color: #aa3825; font-weight: bold;")
        header.addWidget(self.title_button, 1)
        header.addWidget(self.af_label)
        header.addWidget(self.iris_label)
        header.addWidget(self.stop_motion_button)
        header.addWidget(self.reconnect_button)
        layout.addLayout(header)

        self.preview_widget = PreviewWidget()
        layout.addWidget(self.preview_widget, 1)
        self.status_label = QtWidgets.QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.tracking_label = QtWidgets.QLabel("AI off")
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
        self.title_button.setText(
            f"{self.slot + 1}  {camera.name}" if camera
            else f"{self.slot + 1}  Camera not configured"
        )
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
            self.preview_widget.set_moving(False)
            self.preview_widget.set_tracking(None)
            self.preview_widget.set_tally([])

    def set_af_mode(self, mode: str | None) -> None:
        if mode == "Auto":
            self.af_label.setText("AF ON")
            self.af_label.setStyleSheet("background: #145d40; color: white; border-radius: 3px; padding: 3px;")
        elif mode == "Manual":
            self.af_label.setText("AF OFF")
            self.af_label.setStyleSheet("background: #8a431b; color: white; border-radius: 3px; padding: 3px;")
        else:
            self.af_label.setText("AF ?")
            self.af_label.setStyleSheet("background: #4c5863; color: white; border-radius: 3px; padding: 3px;")

    def set_exposure_mode(self, mode: str | None) -> None:
        if mode in ("Full Auto", "Shutter Priority"):
            self.iris_label.setText("IRIS AUTO")
            color = "#145d40"
            detail = "Iris is automatic."
        elif mode in ("Manual", "Iris Priority"):
            self.iris_label.setText("IRIS MANUAL")
            color = "#8a431b"
            detail = "Iris is manually controlled."
        else:
            self.iris_label.setText("IRIS ?")
            color = "#4c5863"
            detail = "Iris control cannot be determined from this exposure mode."
        self.iris_label.setStyleSheet(
            f"background: {color}; color: white; border-radius: 3px; padding: 3px;"
        )
        self.iris_label.setToolTip(
            f"Exposure mode: {mode or 'unavailable'}. {detail}"
        )

    def set_selection_state(self, active: bool, pending: bool) -> None:
        title = self.title_button.text().removeprefix("● ACTIVE  ").removeprefix("○ NEXT  ")
        if pending:
            self.setStyleSheet(
                "QFrame#cameraPreviewTile { border: 3px solid #f4a340; border-radius: 5px; }"
            )
            self.title_button.setText("○ NEXT  " + title)
        elif active:
            self.setStyleSheet(
                "QFrame#cameraPreviewTile { border: 3px solid #27a8ff; border-radius: 5px; }"
            )
            self.title_button.setText("● ACTIVE  " + title)
        else:
            self.setStyleSheet(
                "QFrame#cameraPreviewTile { border: 2px solid #65717c; border-radius: 5px; }"
            )
            self.title_button.setText(title)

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


class CameraDialog(QtWidgets.QDialog):
    def __init__(self, parent: QtWidgets.QWidget, camera: Camera | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit camera" if camera else "Add camera")
        self.setMinimumWidth(520)
        self.camera_id = camera.id if camera else uuid4().hex
        self.camera: Camera | None = None

        form = QtWidgets.QFormLayout(self)
        self.name_input = QtWidgets.QLineEdit(camera.name if camera else "")
        self.name_input.setPlaceholderText("e.g. Stage left")
        self.host_input = QtWidgets.QLineEdit(camera.host if camera else "")
        self.host_input.setPlaceholderText("192.168.1.100")
        self.port_input = QtWidgets.QSpinBox()
        self.port_input.setRange(1, 65535)
        self.port_input.setValue(camera.port if camera else DEFAULT_VISCA_PORT)
        self.rtsp_input = QtWidgets.QLineEdit(camera.rtsp_url if camera else "")
        self.rtsp_input.setPlaceholderText("rtsp://192.168.1.100:554/live/av0")
        self._suggested_rtsp = ""
        if camera is None:
            self.host_input.textChanged.connect(self._suggest_rtsp_url)
        form.addRow("Name", self.name_input)
        form.addRow("IPv4 address", self.host_input)
        form.addRow("VISCA UDP port", self.port_input)
        form.addRow("Preview RTSP URL", self.rtsp_input)

        help_text = QtWidgets.QLabel("Use the camera's actual RTSP path. All configured previews stay live.")
        help_text.setWordWrap(True)
        form.addRow(help_text)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _suggest_rtsp_url(self, host: str) -> None:
        if self.rtsp_input.text() not in ("", self._suggested_rtsp):
            return
        self._suggested_rtsp = f"rtsp://{host.strip()}:554/live/av0" if host.strip() else ""
        self.rtsp_input.setText(self._suggested_rtsp)

    def _accept(self) -> None:
        try:
            self.camera = Camera(
                id=self.camera_id,
                name=self.name_input.text().strip(),
                host=self.host_input.text().strip(),
                port=self.port_input.value(),
                rtsp_url=self.rtsp_input.text().strip(),
            )
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid camera", str(exc))
            return
        self.accept()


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
        self.setWindowTitle("VISCA Camera Control")
        self.resize(1280, 900)
        self.profile_path = profile_path
        self.profile: ControllerProfile = load_profile(profile_path)
        self.router = router if isinstance(router, CameraCommandDispatcher) else CameraCommandDispatcher(router)
        self.router.set_cameras(self.profile.cameras)
        self.router.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
        self.tracking = TrackingCoordinator(self.router, model_factory=tracking_model_factory)
        self.tracking.configure_cameras([camera.id for camera in self.profile.cameras])
        self.tracking.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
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
        self._pending_camera_id: str | None = None
        self._focus_workers: dict[str, FocusStatusWorker] = {}
        self._focus_tokens: dict[str, int] = {}
        self._focus_token = 0
        self._af_modes: dict[str, str | None] = {}
        self._exposure_modes: dict[str, str | None] = {}
        self._mapping_dialog: ControllerMapDialog | None = None
        self._devices: list[JoystickDevice] = []
        self._device_index: int | None = None
        self._last_axes: list[float] = []
        self._last_buttons: list[bool] = []
        self._connected = False
        self._takeover_pending = True
        self._takeover_axes: list[float] | None = None
        self._takeover_buttons: list[bool] | None = None
        self._manual: set[str] = set()
        self._manual_focus: str | None = None
        self._preview_layout_signature: tuple | None = None

        self._build_ui()
        self._load_mapping()
        self._connect_signals()
        self._apply_view_preferences()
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

    def _build_ui(self) -> None:
        toolbar = self.addToolBar("View")
        toolbar.setObjectName("viewToolbar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        view_menu = QtWidgets.QMenu(self)
        self.sidebar_action = view_menu.addAction("Show sidebar")
        self.controls_action = view_menu.addAction("Show buttons")
        self.empty_cameras_action = view_menu.addAction("Show empty slots")
        for action, checked in (
            (self.sidebar_action, self.profile.show_sidebar),
            (self.controls_action, self.profile.show_controls),
            (self.empty_cameras_action, self.profile.show_empty_cameras),
        ):
            action.setCheckable(True)
            action.setChecked(checked)
        view_button = QtWidgets.QToolButton()
        view_button.setText("View")
        view_button.setMenu(view_menu)
        view_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        toolbar.addWidget(view_button)
        toolbar.addSeparator()
        self.map_controller_action = toolbar.addAction("Map controller")
        self.map_controller_action.setToolTip("Open the controller mapping window")
        self.authority_action = toolbar.addAction("Keypad")
        self.authority_action.setToolTip("Stop software motion and give the external PTZ keypad control")
        self.authority_action.setCheckable(True)
        self.api_settings_action = toolbar.addAction("HTTP API")
        self.api_settings_action.setToolTip("Configure local or LAN control for Companion and other software")
        self.ai_action = toolbar.addAction("AI tracking")
        self.ai_action.setCheckable(True)
        self.ai_action.setToolTip("Load the pose model and detect people in live previews")
        self.companion_action = toolbar.addAction("Companion")
        self.companion_action.setToolTip("Configure production tally and switcher button routing")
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

        self.camera_group = QtWidgets.QGroupBox("Cameras")
        self.camera_group.setMinimumWidth(290)
        self.camera_group.setMaximumWidth(340)
        camera_layout = QtWidgets.QVBoxLayout(self.camera_group)
        self.camera_list = QtWidgets.QListWidget()
        self.camera_list.setAlternatingRowColors(True)
        self.camera_list.setToolTip("Select the camera controlled by the joystick and manual buttons")
        camera_layout.addWidget(self.camera_list, 1)

        camera_buttons = QtWidgets.QHBoxLayout()
        self.add_button = QtWidgets.QPushButton("Add")
        self.edit_button = QtWidgets.QPushButton("Edit")
        self.remove_button = QtWidgets.QPushButton("Remove")
        for button in (self.add_button, self.edit_button, self.remove_button):
            camera_buttons.addWidget(button)
        camera_layout.addLayout(camera_buttons)
        self.test_button = QtWidgets.QPushButton("Check selected camera")
        camera_layout.addWidget(self.test_button)
        camera_hint = QtWidgets.QLabel(
            "Select a camera in this list or click its preview. Ctrl+1…4 also switches.\n"
            "The highlighted camera receives new controls. Other cameras keep moving until stopped."
        )
        camera_hint.setWordWrap(True)
        camera_layout.addWidget(camera_hint)
        outer.addWidget(self.camera_group)

        right_side = QtWidgets.QWidget()
        right_stack = QtWidgets.QVBoxLayout(right_side)
        right_stack.setContentsMargins(0, 0, 0, 0)

        preview_group = QtWidgets.QGroupBox("Live camera previews")
        self.preview_group = preview_group
        preview_group.installEventFilter(self)
        preview_layout = QtWidgets.QVBoxLayout(preview_group)
        self.preview_layout = preview_layout
        preview_header = QtWidgets.QHBoxLayout()
        grid_hint = QtWidgets.QLabel("Blue: selected · orange: queued")
        grid_hint.setWordWrap(True)
        grid_hint.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        preview_header.addWidget(grid_hint, 1)
        self.preview_selected_button = QtWidgets.QPushButton("PREVIEW")
        self.preview_selected_button.setToolTip("Press this camera's mapped Companion preview button")
        preview_header.addWidget(self.preview_selected_button)
        self.switch_mode_button = QtWidgets.QPushButton()
        self.switch_mode_button.setCheckable(True)
        self.switch_mode_button.setChecked(self.profile.switch_mode == "transition")
        self.switch_mode_button.setToolTip("Toggle the trigger between direct cut and transition")
        preview_header.addWidget(self.switch_mode_button)
        self.switch_current_button = QtWidgets.QPushButton("SWITCH CURRENT")
        self.switch_current_button.setToolTip("Switch the selected camera to program using the displayed mode")
        preview_header.addWidget(self.switch_current_button)
        self.stop_all_button = QtWidgets.QPushButton("STOP ALL")
        self.stop_all_button.setToolTip("Stop motion on every configured camera")
        self.stop_all_button.setStyleSheet("color: #aa3825; font-weight: bold;")
        preview_header.addWidget(self.stop_all_button)
        preview_layout.addLayout(preview_header)
        self.empty_preview_label = QtWidgets.QLabel("Add a camera from the sidebar to start its preview.")
        self.empty_preview_label.setAlignment(QtCore.Qt.AlignCenter)
        self.empty_preview_label.setWordWrap(True)
        preview_layout.addWidget(self.empty_preview_label, 1)
        self.preview_grid = QtWidgets.QGridLayout()
        self.preview_grid.setSpacing(6)
        self.preview_tiles = [CameraPreviewTile(slot) for slot in range(MAX_CAMERAS)]
        for slot, tile in enumerate(self.preview_tiles):
            self.preview_grid.addWidget(tile, slot // 2, slot % 2)
        preview_layout.addLayout(self.preview_grid, 1)
        right_stack.addWidget(preview_group, 4)

        self.controls_scroll = QtWidgets.QScrollArea()
        self.controls_scroll.setWidgetResizable(True)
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

        actions = QtWidgets.QHBoxLayout()
        self.zoom_out_button = QtWidgets.QPushButton("Zoom −")
        self.zoom_in_button = QtWidgets.QPushButton("Zoom +")
        self.home_button = QtWidgets.QPushButton("Home")
        self.autofocus_button = QtWidgets.QPushButton("AF On / Off")
        for button in (self.zoom_out_button, self.zoom_in_button, self.home_button, self.autofocus_button):
            button.setMinimumHeight(36)
            actions.addWidget(button)
        manual_layout.addLayout(actions)

        lens_actions = QtWidgets.QHBoxLayout()
        self.iris_close_button = QtWidgets.QPushButton("Iris −")
        self.iris_open_button = QtWidgets.QPushButton("Iris +")
        self.exposure_auto_button = QtWidgets.QPushButton("Auto exposure")
        self.focus_near_button = QtWidgets.QPushButton("Focus near")
        self.focus_far_button = QtWidgets.QPushButton("Focus far")
        for button in (self.iris_close_button, self.iris_open_button, self.exposure_auto_button,
                       self.focus_near_button, self.focus_far_button):
            button.setMinimumHeight(36)
            lens_actions.addWidget(button)
        manual_layout.addLayout(lens_actions)

        speed_row = QtWidgets.QFormLayout()
        self.pan_speed = _spin(1, 24, self.profile.pan_speed, "Pan/tilt speed at full stick with Z centered; tilt is capped at 20")
        self.zoom_speed = _spin(0, 7, self.profile.zoom_speed)
        speed_row.addRow("Pan / tilt speed (Z centered)", self.pan_speed)
        speed_row.addRow("Zoom speed (Z centered)", self.zoom_speed)
        manual_layout.addLayout(speed_row)
        right.addWidget(manual_group)

        tracking_group = QtWidgets.QGroupBox("AI person tracking")
        tracking_layout = QtWidgets.QHBoxLayout(tracking_group)
        self.previous_target_button = QtWidgets.QPushButton("Previous person")
        self.next_target_button = QtWidgets.QPushButton("Next person")
        self.confirm_target_button = QtWidgets.QPushButton("Track selected")
        self.release_target_button = QtWidgets.QPushButton("Release tracking")
        for button in (self.previous_target_button, self.next_target_button,
                       self.confirm_target_button, self.release_target_button):
            tracking_layout.addWidget(button)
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
        right_stack.addWidget(self.controls_scroll, 2)
        outer.addWidget(right_side, 1)

        self.statusBar().showMessage("Ready")

    def _load_mapping(self) -> None:
        mapping = self.profile.mapping
        self.mapping_summary.setText(
            f"Axes: pan {mapping.pan_axis}, tilt {mapping.tilt_axis}, "
            f"zoom {mapping.zoom_axis}, speed {mapping.speed_axis}. "
            "Use Map controller to learn buttons and invert analog directions."
        )

    def _connect_signals(self) -> None:
        self.camera_list.currentRowChanged.connect(self._select_camera)
        self.add_button.clicked.connect(self._add_camera)
        self.edit_button.clicked.connect(self._edit_camera)
        self.remove_button.clicked.connect(self._remove_camera)
        self.test_button.clicked.connect(self._test_camera)
        for tile in self.preview_tiles:
            tile.selected.connect(self._select_camera_by_id)
            tile.stop_requested.connect(self._stop_camera_by_id)
            tile.reconnect_requested.connect(self._restart_camera_preview)
            tile.size_changed.connect(self._on_preview_size)
            tile.target_clicked.connect(self._choose_target_at)
        self.refresh_button.clicked.connect(self._refresh_devices)
        self.device_combo.currentIndexChanged.connect(self._device_changed)
        self.map_controller_action.triggered.connect(self._open_mapping_dialog)
        self.authority_action.toggled.connect(self._set_authority)
        self.api_settings_action.triggered.connect(self._configure_api)
        self.ai_action.toggled.connect(self._toggle_ai)
        self.companion_action.triggered.connect(self._configure_companion)
        self.preview_selected_button.clicked.connect(self._preview_current)
        self.switch_mode_button.toggled.connect(self._set_switch_mode)
        self.switch_current_button.clicked.connect(self._switch_current)
        self.previous_target_button.clicked.connect(lambda: self._cycle_target(-1))
        self.next_target_button.clicked.connect(lambda: self._cycle_target(1))
        self.confirm_target_button.clicked.connect(self._confirm_target)
        self.release_target_button.clicked.connect(self._release_target)
        for action in (self.sidebar_action, self.controls_action, self.empty_cameras_action):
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
        self.iris_close_button.clicked.connect(lambda: self._iris_step("close"))
        self.iris_open_button.clicked.connect(lambda: self._iris_step("open"))
        self.exposure_auto_button.clicked.connect(lambda: self._send_lens_action("exposure_auto"))
        self.focus_near_button.pressed.connect(lambda: self._manual_focus_pressed("near"))
        self.focus_near_button.released.connect(lambda: self._manual_focus_released("near"))
        self.focus_far_button.pressed.connect(lambda: self._manual_focus_pressed("far"))
        self.focus_far_button.released.connect(lambda: self._manual_focus_released("far"))

        for widget in (self.pan_speed, self.zoom_speed):
            widget.valueChanged.connect(self._save_settings)

        self._shortcuts = []
        for index in range(MAX_CAMERAS):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(f"Ctrl+{index + 1}"), self)
            shortcut.activated.connect(lambda index=index: self._select_row(index))
            self._shortcuts.append(shortcut)
        stop_shortcut = QtWidgets.QShortcut(QtGui.QKeySequence("Ctrl+Space"), self)
        stop_shortcut.activated.connect(self._stop_now)
        self._shortcuts.append(stop_shortcut)

    def _save_settings(self, *_args) -> None:
        self.profile.pan_speed = self.pan_speed.value()
        self.profile.zoom_speed = self.zoom_speed.value()
        self.router.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
        self.tracking.set_speed_limits(self.profile.pan_speed, self.profile.zoom_speed)
        self._save_profile()

    def _configure_api(self) -> None:
        dialog = ApiSettingsDialog(self.profile, self)
        if dialog.exec_() != QtWidgets.QDialog.Accepted:
            return
        self._stop_api()
        self.profile.api_enabled = dialog.enabled.isChecked()
        self.profile.api_host = dialog.scope.currentData()
        self.profile.api_port = dialog.port.value()
        self.profile.api_token = dialog.token.text()
        self._save_profile()
        self._start_api()

    def _configure_companion(self) -> None:
        dialog = CompanionSettingsDialog(
            self.profile.companion, self.profile.cameras,
            self.companion_monitor.snapshot(), self,
        )
        if dialog.exec_() != QtWidgets.QDialog.Accepted or dialog.config_result is None:
            return
        self.companion_monitor.stop()
        self.profile.companion = dialog.config_result
        self.companion_monitor = CompanionMonitor(self.profile.companion)
        self.companion_monitor.start()
        self._save_profile()
        if self._api_server is not None:
            self._stop_api()
            self._start_api()
        self._update_integrations()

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
            "font-weight: bold; color: #0c6547;" if transition else
            "font-weight: bold; color: #a84220;"
        )
        camera = self._current_camera()
        self.preview_selected_button.setEnabled(camera is not None)
        self.switch_current_button.setEnabled(camera is not None)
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
            self.statusBar().showMessage(str(exc))
            return
        self.statusBar().showMessage(f"{camera.name} preview queued on Companion ({location}).")

    def _switch_current(self) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            location = self.companion_monitor.switch_camera(camera.id, self.profile.switch_mode)
        except (ValueError, RuntimeError) as exc:
            self.statusBar().showMessage(str(exc))
            return
        mode = "transition" if self.profile.switch_mode == "transition" else "direct cut"
        self.statusBar().showMessage(f"{camera.name} {mode} queued on Companion ({location}).")

    def _toggle_ai(self, enabled: bool) -> None:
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
            self.statusBar().showMessage(str(exc))
            return
        for worker in self._preview_workers.values():
            worker.set_analysis_enabled(enabled)
        if enabled:
            self._arm_takeover()
        self._update_integrations()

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
        self.profile.show_sidebar = self.sidebar_action.isChecked()
        self.profile.show_controls = self.controls_action.isChecked()
        self.profile.show_empty_cameras = self.empty_cameras_action.isChecked()
        self._apply_view_preferences()
        self._save_profile()

    def _apply_view_preferences(self) -> None:
        self.camera_group.setVisible(self.profile.show_sidebar)
        self.controls_scroll.setVisible(self.profile.show_controls)
        self.sidebar_action.setToolTip(
            "Hide camera sidebar" if self.profile.show_sidebar else "Show camera sidebar"
        )
        self.controls_action.setToolTip(
            "Hide buttons and controls" if self.profile.show_controls else "Show buttons and controls"
        )
        self.empty_cameras_action.setToolTip(
            "Hide unconfigured camera slots" if self.profile.show_empty_cameras
            else "Show unconfigured camera slots"
        )
        self._layout_preview_tiles()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if watched is getattr(self, "preview_group", None) and event.type() == QtCore.QEvent.Resize:
            QtCore.QTimer.singleShot(0, self._layout_preview_tiles)
        return super().eventFilter(watched, event)

    def _layout_preview_tiles(self) -> None:
        visible_tiles = [
            tile for tile in self.preview_tiles
            if tile.camera_id is not None or self.profile.show_empty_cameras
        ]
        width = max(1, self.preview_group.width() - 30)
        height = max(1, self.preview_group.height() - 80)

        def frame_area(tile_width: float, tile_height: float) -> float:
            frame_height = max(1.0, tile_height - 58)  # Tile title and status.
            frame_width = min(tile_width, frame_height * 16 / 9)
            return frame_width * min(frame_height, frame_width * 9 / 16)

        vertical_pair = (
            len(visible_tiles) == 2
            and frame_area(width, (height - 6) / 2)
            > frame_area((width - 6) / 2, height) * 1.05
        )
        signature = (
            tuple(tile.slot for tile in visible_tiles), self.profile.show_empty_cameras, vertical_pair
        )
        if signature == self._preview_layout_signature:
            return
        self._preview_layout_signature = signature
        for tile in self.preview_tiles:
            self.preview_grid.removeWidget(tile)
            tile.hide()
        for position, tile in enumerate(visible_tiles):
            row, column = (position, 0) if vertical_pair else divmod(position, 2)
            span = 2 if vertical_pair or (position == len(visible_tiles) - 1 and len(visible_tiles) % 2) else 1
            self.preview_grid.addWidget(tile, row, column, 1, span)
            tile.show()
        self.preview_grid.setColumnStretch(0, 1)
        self.preview_grid.setColumnStretch(1, 1)
        self.preview_grid.setRowStretch(0, 1 if visible_tiles else 0)
        self.preview_grid.setRowStretch(1, 1 if len(visible_tiles) > 2 or vertical_pair else 0)
        self.empty_preview_label.setVisible(not visible_tiles)
        self.preview_layout.setStretch(1, 0 if visible_tiles else 1)
        self.preview_layout.setStretch(2, 1 if visible_tiles else 0)

    def _open_mapping_dialog(self) -> None:
        if self._mapping_dialog is not None:
            self._mapping_dialog.raise_()
            self._mapping_dialog.activateWindow()
            return
        self._stop_now()
        dialog = ControllerMapDialog(self.profile.mapping, self)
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
            self.profile.mapping = dialog.mapping_result
            device = next((item for item in self._devices if item.index == self._device_index), None)
            if device is not None and "simtask farmstick" in device.name.lower():
                self.profile.farmstick_controls_configured = True
            self._load_mapping()
            self._save_profile()
            self.statusBar().showMessage("Controller mapping saved. Move the joystick to take control.")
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
        self.add_button.setEnabled(len(self.profile.cameras) < MAX_CAMERAS)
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
        self.router.select(camera_id)
        self.tracking.set_selected(camera_id)
        self.profile.selected_camera_id = camera_id
        if camera_id is not None and camera_id != previous_id and not self._remote_selection_sync:
            self.companion_monitor.route_selection(camera_id)
        self._pending_camera_id = None
        self._manual.clear()
        self._manual_focus = None
        self.selected_label.setText(
            f"Controlling: {camera.name} ({camera.host})" if camera else "No camera selected"
        )
        self._arm_takeover()
        self._save_profile()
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
                self._start_focus_worker(camera)
            tile.set_af_mode(self._af_modes.get(camera.id))
            tile.set_exposure_mode(self._exposure_modes.get(camera.id))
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

    def _restart_camera_preview(self, camera_id: str) -> None:
        self._stop_camera_preview(camera_id)
        camera = next((item for item in self.profile.cameras if item.id == camera_id), None)
        tile = self._preview_tiles_by_camera.get(camera_id)
        if camera is None or tile is None:
            return
        self._preview_urls_by_camera[camera_id] = camera.rtsp_url
        self._preview_fps_started[camera_id] = time.monotonic()
        self._preview_frames_drawn[camera_id] = 0
        if not camera.rtsp_url:
            message = "Edit this camera to add an RTSP URL."
            tile.preview_widget.set_message(message)
            tile.status_label.setText(message)
            return
        self._preview_token += 1
        token = self._preview_token
        worker = self._preview_factory(camera.rtsp_url, token)
        worker.set_analysis_enabled(self.tracking.snapshot()["enabled"])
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
            self.statusBar().showMessage(f"Could not stop tracking before preview reconnect: {exc}")
        token = self._preview_tokens_by_camera.pop(camera_id, None)
        if token is not None:
            worker = self._preview_workers.get(token)
            if worker is not None:
                worker.stop()
        self._preview_urls_by_camera.pop(camera_id, None)
        self._last_preview_timestamps.pop(camera_id, None)
        self._preview_fps_started.pop(camera_id, None)
        self._preview_frames_drawn.pop(camera_id, None)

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
            elapsed = now - self._preview_fps_started.get(camera_id, now)
            frames = self._preview_frames_drawn.get(camera_id, 0)
            if elapsed >= 1.0 and frames:
                tile.status_label.setText(f"Live preview · {frames / elapsed:.0f} FPS")
                self._preview_fps_started[camera_id] = now
                self._preview_frames_drawn[camera_id] = 0

    def _refresh_motion_state(self) -> None:
        try:
            self.router.refresh_motion()
        except OSError as exc:
            self.statusBar().showMessage(f"Could not refresh camera motion: {exc}")
        self._sync_dispatcher_state()
        self._update_motion_indicators()
        self._update_integrations()

    def _update_integrations(self) -> None:
        tracking = self.tracking.snapshot()
        production = self.companion_monitor.snapshot()
        self.tracking.set_program(set(production["matched"]["program"]))
        status = tracking["model_status"]
        self.ai_status_label.setText(
            "AI error" if status == "error" else f"AI {status}"
        )
        self.ai_status_label.setToolTip(tracking["error"])
        if status == "error" and self.ai_action.isChecked():
            with QtCore.QSignalBlocker(self.ai_action):
                self.ai_action.setChecked(False)
            for worker in self._preview_workers.values():
                worker.set_analysis_enabled(False)
            self.statusBar().showMessage(f"AI tracking failed: {tracking['error']}")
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
                tile.tracking_label.setText(
                    f"AI {state.get('status', 'idle')} · {state.get('inference_fps', 0):.0f} FPS"
                    f" · {count} person{'s' if count != 1 else ''}"
                )
            else:
                tile.tracking_label.setText(f"AI {status}")
            tile.preview_widget.set_tally([
                label for group, label in (("program", "PGM"), ("preview", "PVW"), ("monitor", "MON"))
                if camera_id in production["matched"][group]
            ])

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
                self._arm_takeover()
        with QtCore.QSignalBlocker(self.authority_action):
            self.authority_action.setChecked(self.router.authority == "external")
        self.authority_action.setText("Reclaim" if self.router.authority == "external" else "Keypad")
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
            self.statusBar().showMessage(f"Control handover failed: {exc}")
            with QtCore.QSignalBlocker(self.authority_action):
                self.authority_action.setChecked(self.router.authority == "external")

    def _update_motion_indicators(self) -> None:
        for camera_id, tile in self._preview_tiles_by_camera.items():
            tile.preview_widget.set_moving(self.router.is_moving(camera_id))

    def _on_preview_status(self, token: int, message: str) -> None:
        camera_id = self._preview_camera_by_token.get(token)
        if camera_id is None or self._preview_tokens_by_camera.get(camera_id) != token:
            return
        tile = self._preview_tiles_by_camera.get(camera_id)
        if tile is None:
            return
        tile.status_label.setText(message)
        self._preview_fps_started[camera_id] = time.monotonic()
        self._preview_frames_drawn[camera_id] = 0
        if message != "Live preview":
            tile.preview_widget.set_message(message)

    def _on_preview_finished(self, token: int) -> None:
        camera_id = self._preview_camera_by_token.pop(token, None)
        self._preview_workers.pop(token, None)
        if camera_id and self._preview_tokens_by_camera.get(camera_id) == token:
            self._preview_tokens_by_camera.pop(camera_id, None)

    def _select_row(self, row: int) -> None:
        if row < self.camera_list.count():
            self.camera_list.setCurrentRow(row)

    def _add_camera(self) -> None:
        if len(self.profile.cameras) >= MAX_CAMERAS:
            QtWidgets.QMessageBox.information(
                self, "Four-camera limit", "This controller supports up to four cameras."
            )
            return
        dialog = CameraDialog(self)
        if dialog.exec_() != QtWidgets.QDialog.Accepted or dialog.camera is None:
            return
        self.profile.cameras.append(dialog.camera)
        self.router.set_cameras(self.profile.cameras)
        self._refresh_camera_list(dialog.camera.id)

    def _edit_camera(self) -> None:
        old = self._current_camera()
        if old is None:
            return
        dialog = CameraDialog(self, old)
        if dialog.exec_() != QtWidgets.QDialog.Accepted or dialog.camera is None:
            return
        try:
            self.tracking.reset_camera(old.id)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not stop tracking before camera edit: {exc}")
            return
        try:
            self.router.set_cameras([
                dialog.camera if camera.id == old.id else camera for camera in self.profile.cameras
            ])
        except OSError as exc:
            self.statusBar().showMessage(f"Could not stop camera before editing: {exc}")
            return
        self.profile.cameras = [
            dialog.camera if camera.id == old.id else camera for camera in self.profile.cameras
        ]
        self._refresh_camera_list(dialog.camera.id)

    def _remove_camera(self) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        remaining = [item for item in self.profile.cameras if item.id != camera.id]
        try:
            self.router.set_cameras(remaining)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not stop camera before removing: {exc}")
            return
        self.profile.cameras = remaining
        self._refresh_camera_list(remaining[0].id if remaining else None)

    def _test_camera(self) -> None:
        camera = self._current_camera()
        if camera is None:
            return
        try:
            client = self.router.client()
            if client is None:
                return
            power = client.inquiry_power()
            if power is None:
                self.statusBar().showMessage(f"{camera.name}: camera replied, power state unknown.")
            else:
                self.statusBar().showMessage(f"{camera.name}: reachable, power {'on' if power else 'off'}.")
        except (OSError, TimeoutError, ValueError) as exc:
            self.statusBar().showMessage(f"{camera.name}: no VISCA reply ({exc}).")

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
            self._connected = False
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

    def _poll(self) -> None:
        self._sync_dispatcher_state()
        reading = self.joystick.poll(self._device_index) if self._device_index is not None else None
        if reading is None:
            if self._mapping_dialog is not None:
                self._mapping_dialog.receive_input(None)
            if self._connected:
                try:
                    self.router.stop_source("joystick")
                except OSError as exc:
                    self.statusBar().showMessage(f"Camera stop failed after joystick disconnect: {exc}")
                self._connected = False
                self._last_axes = []
                self._last_buttons = []
                self._arm_takeover()
                self.joystick_label.setText("Joystick disconnected; joystick driven cameras stopped.")
            self._apply_inputs([], [], connected=False)
            return

        axes, buttons = reading
        device = next((item for item in self._devices if item.index == self._device_index), None)
        if self._mapping_dialog is not None:
            self._mapping_dialog.receive_input(reading)
            self._last_axes = axes
            self._last_buttons = buttons
            return
        if not self._connected:
            self._connected = True
            self._arm_takeover(axes, buttons)
        mapping = self.profile.mapping

        def pressed_edge(index: int) -> bool:
            return button_down(buttons, index) and not button_down(self._last_buttons, index)

        if pressed_edge(mapping.stop_all_button):
            self._stop_all_now()
            self._arm_takeover(axes, buttons)
            self._last_axes = axes
            self._last_buttons = buttons
            return
        if pressed_edge(mapping.stop_button):
            self._stop_now()
            self._arm_takeover(axes, buttons)
            self._last_axes = axes
            self._last_buttons = buttons
            return
        for slot, button_index in enumerate((
            mapping.stop_1_button, mapping.stop_2_button,
            mapping.stop_3_button, mapping.stop_4_button,
        )):
            if pressed_edge(button_index):
                if slot < len(self.profile.cameras):
                    self._stop_camera_by_id(self.profile.cameras[slot].id)
                    if self.profile.cameras[slot].id == self.router.selected_id:
                        self._arm_takeover(axes, buttons)
                self._last_axes = axes
                self._last_buttons = buttons
                return

        selected_before = self.router.selected_id
        previous_edge = pressed_edge(mapping.previous_button)
        next_edge = pressed_edge(mapping.next_button)
        if previous_edge != next_edge and self.camera_list.count():
            delta = -1 if previous_edge else 1
            self.camera_list.setCurrentRow((self.camera_list.currentRow() + delta) % self.camera_list.count())
        wheel_previous = any(pressed_edge(index) for index in (
            mapping.wheel_previous_drive_button, mapping.wheel_previous_work_button
        ))
        wheel_next = any(pressed_edge(index) for index in (
            mapping.wheel_next_drive_button, mapping.wheel_next_work_button
        ))
        if wheel_previous != wheel_next:
            self._queue_camera_selection(-1 if wheel_previous else 1)
        if pressed_edge(mapping.wheel_confirm_button) and self._pending_camera_id:
            self._select_camera_by_id(self._pending_camera_id)
        if pressed_edge(mapping.home_button):
            self._send_action("home")
        if pressed_edge(mapping.zoom_wide_button):
            self._send_action("zoom_wide")
        if pressed_edge(mapping.autofocus_toggle_button):
            self._toggle_autofocus()
        if pressed_edge(mapping.switch_mode_button):
            self.switch_mode_button.setChecked(not self.switch_mode_button.isChecked())
        if pressed_edge(mapping.trigger_switch_button):
            self._switch_current()
        if pressed_edge(mapping.target_previous_button):
            self._cycle_target(-1)
        if pressed_edge(mapping.target_next_button):
            self._cycle_target(1)
        if pressed_edge(mapping.target_confirm_button):
            self._confirm_target()
        if pressed_edge(mapping.tracking_release_button):
            self._release_target()
        if any(pressed_edge(index) for index in (
            mapping.iris_close_button, mapping.iris_close_drive_button
        )):
            self._iris_step("close")
        if any(pressed_edge(index) for index in (
            mapping.iris_open_button, mapping.iris_open_drive_button
        )):
            self._iris_step("open")
        if pressed_edge(mapping.auto_exposure_button):
            self._send_lens_action("exposure_auto")
        for slot, button_index in enumerate((
            mapping.camera_1_button, mapping.camera_2_button,
            mapping.camera_3_button, mapping.camera_4_button,
        )):
            if button_index != mapping.trigger_switch_button and pressed_edge(button_index):
                self._select_row(slot)
                break
        if self.router.selected_id != selected_before:
            self._arm_takeover(axes, buttons)
        near_buttons = (mapping.focus_near_button, mapping.focus_near_drive_button)
        far_buttons = (mapping.focus_far_button, mapping.focus_far_drive_button)
        near_down = any(button_down(buttons, index) for index in near_buttons)
        far_down = any(button_down(buttons, index) for index in far_buttons)
        if self._manual_focus == "near" and (not near_down or far_down):
            self._manual_focus_released("near")
        if self._manual_focus == "far" and (not far_down or near_down):
            self._manual_focus_released("far")
        if near_down != far_down:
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
        pressed = ", ".join(str(index) for index, down in enumerate(buttons) if down) or "none"
        self.joystick_label.setText(f"{name} | axes {axis_text or 'none'} | pressed buttons {pressed}")
        self._apply_inputs(axes, buttons, connected=True)

    def _apply_inputs(self, axes: list[float], buttons: list[bool], connected: bool) -> None:
        motion = motion_from_joystick(
            axes, buttons, self.profile.mapping, self.pan_speed.value(), self.zoom_speed.value()
        ) if connected else Motion()
        if connected:
            self.router.observe_joystick(motion)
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
        if (camera_id and not self._manual
                and self.tracking.snapshot(camera_id)["cameras"].get(camera_id, {}).get("target_id") is not None
                and CameraCommandDispatcher._is_neutral(motion)):
            return
        try:
            self.router.apply(motion, source="manual" if self._manual else "joystick")
            self._update_motion_indicators()
        except OSError as exc:
            self.statusBar().showMessage(f"VISCA send failed: {exc}")
            self._arm_takeover(axes, buttons)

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
            for index in (mapping.zoom_in_button, mapping.zoom_out_button)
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
        self._arm_takeover()

    def _stop_now(self) -> bool:
        self._manual.clear()
        self._manual_focus = None
        self._arm_takeover()
        try:
            if not self.router.stop():
                self.statusBar().showMessage("External hardware control is active.")
                return False
            self._update_motion_indicators()
            self.statusBar().showMessage("Selected camera stopped. Move the joystick to resume.")
            return True
        except OSError as exc:
            self.statusBar().showMessage(f"Camera stop failed: {exc}")
            return False

    def _stop_camera_by_id(self, camera_id: str) -> bool:
        camera = next((item for item in self.profile.cameras if item.id == camera_id), None)
        if camera is None:
            return False
        if camera_id == self.router.selected_id:
            self._manual.clear()
            self._manual_focus = None
            self._arm_takeover()
        try:
            if not self.router.stop_camera(camera_id):
                self.statusBar().showMessage("External hardware control is active.")
                return False
            self._update_motion_indicators()
            self.statusBar().showMessage(f"{camera.name} stopped.")
            return True
        except OSError as exc:
            self.statusBar().showMessage(f"Could not stop {camera.name}: {exc}")
            return False

    def _stop_all_now(self) -> bool:
        self._manual.clear()
        self._manual_focus = None
        self._arm_takeover()
        try:
            if not self.router.stop_all():
                self.statusBar().showMessage("External hardware control is active.")
                return False
            self._update_motion_indicators()
            self.statusBar().showMessage("All cameras stopped. Move the joystick to resume.")
            return True
        except OSError as exc:
            self.statusBar().showMessage(f"One or more camera stops failed: {exc}")
            return False

    def _send_action(self, method: str) -> None:
        if self._current_camera() is None:
            return
        if not self._stop_now():
            return
        try:
            client = self.router.client()
            if client is not None:
                getattr(client, method)()
                self.statusBar().showMessage("Command sent.")
        except OSError as exc:
            self.statusBar().showMessage(f"VISCA send failed: {exc}")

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
            self.statusBar().showMessage(f"VISCA send failed: {exc}")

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
                client.autofocus_on()
                self._set_af_mode(camera.id, "Auto")
                self.statusBar().showMessage(f"{camera.name}: autofocus on.")
            else:
                client.autofocus_off()
                self._set_af_mode(camera.id, "Manual")
                self.statusBar().showMessage(f"{camera.name}: autofocus off.")
        except OSError as exc:
            self.statusBar().showMessage(f"VISCA send failed: {exc}")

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
            self.statusBar().showMessage(f"VISCA send failed: {exc}")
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
            self.statusBar().showMessage(f"VISCA send failed: {exc}")

    def _manual_focus_pressed(self, direction: str, source: str = "manual") -> None:
        if not self._ensure_manual_focus():
            return
        try:
            self.router.focus(direction, source=source)
            self._manual_focus = direction
        except OSError as exc:
            self.statusBar().showMessage(f"VISCA send failed: {exc}")

    def _manual_focus_released(self, direction: str) -> None:
        if self._manual_focus != direction:
            return
        try:
            self.router.focus(None)
        except OSError as exc:
            self.statusBar().showMessage(f"VISCA focus stop failed: {exc}")
        self._manual_focus = None

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._mapping_dialog is not None:
            self._mapping_dialog.reject()
        self.poll_timer.stop()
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
        super().closeEvent(event)
