"""Unified control settings with joystick learning and keyboard shortcuts."""

from __future__ import annotations

from dataclasses import asdict, replace
from uuid import uuid4

from PyQt5 import QtCore, QtGui, QtWidgets

from hs_pose.multi_visca import (
    Camera, ControllerProfile, LEGACY_BUTTON_FIELDS, MAX_VISCA_PRESET,
    PRESET_SLOTS, JoystickMapping, TrackingSettings, farmstick_mapping,
)
from hs_pose.constants import DEFAULT_VISCA_PORT
from hs_pose.ui.api_settings_dialog import ApiSettingsDialog
from hs_pose.ui.companion_settings_dialog import CompanionSettingsDialog
from hs_pose.ui.controller_map_dialog import AXIS_BINDINGS, InputLearner


ACTION_GROUPS = (
    ("Movement", (
        ("pan_left", "Pan left · hold"), ("pan_right", "Pan right · hold"),
        ("tilt_up", "Tilt up · hold"), ("tilt_down", "Tilt down · hold"),
        ("zoom_in", "Zoom in · hold"), ("zoom_out", "Zoom out · hold"),
        ("speed_faster", "PTZ speed fast · hold"),
        ("speed_slower", "PTZ speed slow · hold"),
    )),
    ("Selection", (
        ("wheel_previous", "Queue previous camera"),
        ("wheel_next", "Queue next camera"),
        ("wheel_confirm", "Confirm queued camera"),
        ("previous_camera", "Previous camera immediately"),
        ("next_camera", "Next camera immediately"),
        ("camera_1", "Select camera 1"), ("camera_2", "Select camera 2"),
        ("camera_3", "Select camera 3"), ("camera_4", "Select camera 4"),
    )),
    ("Lens", (
        ("home", "Home selected camera"), ("zoom_wide", "Full wide zoom"),
        ("autofocus", "Toggle autofocus"),
        ("iris_close", "Iris close"), ("iris_open", "Iris open"),
        ("wb_previous", "Previous white balance mode"),
        ("wb_next", "Next white balance mode"),
        ("gain_up", "Gain up · Work wheel"),
        ("gain_down", "Gain down · Work wheel"),
        ("auto_exposure", "One touch · Work wheel press"),
        ("focus_near", "Focus near · hold"),
        ("focus_far", "Focus far · hold"),
    )),
    ("Tracking", (
        ("target_previous", "Previous person"),
        ("target_next", "Next person"),
        ("target_confirm", "Track selected person"),
        ("tracking_release", "Release tracking"),
    )),
    ("Presets", (
        ("preset_a", "Recall preset A"), ("preset_b", "Recall preset B"),
        ("preset_c", "Recall preset C"), ("preset_d", "Recall preset D"),
        ("preset_save", "Arm / cancel preset save"),
        ("preset_clear", "Arm / cancel preset clear"),
    )),
    ("Production", (
        ("switch_camera", "Switch selected camera to program"),
        ("switch_mode", "Toggle CUT / TRANSITION"),
    )),
    ("Safety", (
        ("stop_selected", "Stop selected camera"),
        ("stop_1", "Stop camera 1"), ("stop_2", "Stop camera 2"),
        ("stop_3", "Stop camera 3"), ("stop_4", "Stop camera 4"),
        ("stop_all", "Stop all cameras"),
        ("preview_glitch", "Mark preview glitch"),
    )),
)
ACTION_LABELS = {key: label for _group, rows in ACTION_GROUPS for key, label in rows}
HOLD_ACTIONS = frozenset({
    "pan_left", "pan_right", "tilt_up", "tilt_down",
    "zoom_in", "zoom_out", "focus_near", "focus_far",
    "speed_faster", "speed_slower",
})


class ControlSettingsDialog(QtWidgets.QDialog):
    reset_face_requested = QtCore.pyqtSignal()
    test_camera_requested = QtCore.pyqtSignal(object)

    def __init__(
        self, mapping: JoystickMapping, tracking: TrackingSettings,
        view: dict[str, bool], parent: QtWidgets.QWidget | None = None,
        profile: ControllerProfile | None = None, companion_status: dict | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Options")
        self.setModal(True)
        self.resize(1180, 800)
        self.setMinimumSize(920, 620)
        self._source_mapping = mapping
        self.profile = profile or ControllerProfile()
        self.mapping_result: JoystickMapping | None = None
        self.tracking_result: TrackingSettings | None = None
        self.ai_startup_result: bool | None = None
        self.one_touch_result: dict[str, object] | None = None
        self.view_result: dict[str, bool] | None = None
        self.cameras_result: list[Camera] | None = None
        self.api_result: dict | None = None
        self.companion_result = None
        self.home_method_result: str | None = None
        self.home_preset_result: int | None = None
        self.preset_slots_result: dict[str, dict[str, int]] | None = None
        self._preset_values = {
            camera_id: dict(slots) for camera_id, slots in self.profile.preset_slots.items()
        }
        self._preset_current_camera: str | None = None
        self._axis_widgets: dict[str, tuple[QtWidgets.QSpinBox, QtWidgets.QCheckBox]] = {}
        self._button_slots: dict[str, list[QtWidgets.QSpinBox]] = {}
        self._button_widgets: dict[str, QtWidgets.QSpinBox] = {}
        self._shortcut_widgets: dict[str, QtWidgets.QKeySequenceEdit] = {}
        self._learn_buttons: dict[tuple[str, int], QtWidgets.QPushButton] = {}
        self._learn_target: tuple[str, int] | None = None
        self._learner: InputLearner | None = None
        self._last_axes: list[float] | None = None
        self._last_buttons: list[bool] | None = None

        root = QtWidgets.QVBoxLayout(self)
        heading = QtWidgets.QLabel("OPTIONS")
        heading.setObjectName("settingsHeading")
        root.addWidget(heading)
        content = QtWidgets.QHBoxLayout()
        root.addLayout(content, 1)
        self.page_list = QtWidgets.QListWidget()
        self.page_list.setFixedWidth(195)
        self.stack = QtWidgets.QStackedWidget()
        content.addWidget(self.page_list)
        content.addWidget(self.stack, 1)

        self._add_page("Cameras", self._build_cameras_page())
        self._add_page("Analog axes", self._build_axes_page())
        for group, rows in ACTION_GROUPS:
            self._add_page(group, self._build_button_page(group, rows))
        self._add_page("One touch", self._build_one_touch_page())
        self._add_page("Preset numbers", self._build_preset_numbers_page())
        self._add_page("Keyboard", self._build_keyboard_page())
        self._add_page("Display", self._build_display_page(view))
        self.api_page = ApiSettingsDialog(self.profile, self)
        self.api_page.setWindowFlags(QtCore.Qt.Widget)
        self.api_page.findChild(QtWidgets.QDialogButtonBox).hide()
        self._add_page("HTTP API", self.api_page)
        self.companion_page = CompanionSettingsDialog(
            self.profile.companion, self.profile.cameras, companion_status, self,
        )
        self.companion_page.setWindowFlags(QtCore.Qt.Widget)
        self.companion_page.findChild(QtWidgets.QDialogButtonBox).hide()
        self._add_page("Companion", self.companion_page)
        self.page_list.currentRowChanged.connect(self._show_page)
        self.page_list.setCurrentRow(0)

        footer = QtWidgets.QHBoxLayout()
        self.device_label = QtWidgets.QLabel("No joystick selected")
        footer.addWidget(self.device_label, 1)
        self.learn_status = QtWidgets.QLabel("Select Learn, then move an axis or press a button.")
        self.learn_status.setWordWrap(True)
        footer.addWidget(self.learn_status, 2)
        cancel_learn = QtWidgets.QPushButton("Cancel Learn")
        cancel_learn.clicked.connect(self._cancel_learn)
        footer.addWidget(cancel_learn)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        root.addLayout(footer)

        self.setStyleSheet("""
            QDialog { background: #24272D; color: #F2F2F2; }
            QScrollArea, QWidget#settingsPage { background: #24272D; border: none; }
            QLabel { color: #F2F2F2; }
            QLabel#settingsHeading { color: #82BCFF; font-size: 16pt; font-weight: bold; padding: 6px; }
            QListWidget { background: #1B1D22; color: #E7EEF7; border: 1px solid #44505F;
                          border-radius: 6px; padding: 4px; }
            QListWidget::item { padding: 10px; border-radius: 4px; }
            QListWidget::item:selected { background: #3B76B4; color: white; }
            QGroupBox { background: #2C3037; border: 1px solid #44505F; border-radius: 7px; margin-top: 12px;
                        padding: 8px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QSpinBox, QComboBox, QKeySequenceEdit, QLineEdit { background: #1B1D22; color: #F2F2F2;
                border: 1px solid #44505F; border-radius: 4px; padding: 5px; }
            QTableWidget { background: #1B1D22; alternate-background-color: #24272D;
                color: #F2F2F2; gridline-color: #44505F; }
            QHeaderView::section { background: #343942; color: #F2F2F2;
                border: 1px solid #44505F; padding: 6px; }
            QKeySequenceEdit QLineEdit { background: #1B1D22; color: #F2F2F2;
                border: none; selection-background-color: #3B76B4; }
            QPushButton { background: #343942; color: #F2F2F2; border: 1px solid #52606D;
                          border-radius: 4px; padding: 6px 10px; }
            QPushButton:hover { background: #3B76B4; }
        """)
        self.set_mapping(mapping)
        self._set_tracking(tracking)
        self._refresh_preset_camera_choices()

    def _add_page(self, label: str, widget: QtWidgets.QWidget) -> None:
        self.page_list.addItem(label)
        self.stack.addWidget(widget)

    def _show_page(self, index: int) -> None:
        if index == self._page_index("Companion"):
            self._cancel_learn()
            self._sync_companion_cameras()
        else:
            self.companion_page.cancel_learn()
        self.stack.setCurrentIndex(index)

    def _sync_companion_cameras(self) -> None:
        self.companion_page.sync_cameras([
            (camera_id, self.camera_table.cellWidget(row, 0).text().strip() or f"Camera {row + 1}")
            for row, camera_id in enumerate(self._camera_ids)
        ])

    @staticmethod
    def _axis_spin(maximum: int) -> QtWidgets.QSpinBox:
        widget = QtWidgets.QSpinBox()
        widget.setRange(-1, maximum)
        widget.setSpecialValueText("Off")
        widget.setFixedWidth(58)
        return widget

    @staticmethod
    def _button_spin() -> QtWidgets.QSpinBox:
        widget = QtWidgets.QSpinBox()
        widget.setRange(0, 128)
        widget.setSpecialValueText("Off")
        widget.setFixedWidth(58)
        widget.setToolTip("Physical button number shown on the controller")
        return widget

    @staticmethod
    def _scroll_page() -> tuple[QtWidgets.QScrollArea, QtWidgets.QVBoxLayout]:
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        content = QtWidgets.QWidget()
        content.setObjectName("settingsPage")
        layout = QtWidgets.QVBoxLayout(content)
        layout.setSpacing(10)
        scroll.setWidget(content)
        return scroll, layout

    def _build_cameras_page(self) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        hint = QtWidgets.QLabel(
            "Configure up to four cameras here. Preview and VISCA connections update when you save Options."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.camera_table = QtWidgets.QTableWidget(0, 4)
        self.camera_table.setHorizontalHeaderLabels((
            "Name", "VISCA IPv4 address", "UDP port", "RTSP preview URL",
        ))
        self.camera_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.camera_table.setMinimumHeight(230)
        header = self.camera_table.horizontalHeader()
        for column in (0, 1, 2):
            header.setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        self._camera_ids: list[str] = []
        for camera in self.profile.cameras[:4]:
            self._append_camera_row(camera)
        layout.addWidget(self.camera_table)
        buttons = QtWidgets.QHBoxLayout()
        add = QtWidgets.QPushButton("Add camera")
        remove = QtWidgets.QPushButton("Remove selected camera")
        check = QtWidgets.QPushButton("Check selected camera")
        add.clicked.connect(self._add_camera_row)
        remove.clicked.connect(self._remove_camera_row)
        check.clicked.connect(self._request_camera_test)
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addWidget(check)
        buttons.addStretch()
        layout.addLayout(buttons)
        layout.addStretch()
        return page

    def _append_camera_row(self, camera: Camera | None) -> None:
        row = self.camera_table.rowCount()
        self.camera_table.insertRow(row)
        self._camera_ids.append(camera.id if camera else uuid4().hex)
        name = QtWidgets.QLineEdit(camera.name if camera else "")
        host = QtWidgets.QLineEdit(camera.host if camera else "")
        port = QtWidgets.QSpinBox()
        port.setRange(1, 65535)
        port.setValue(camera.port if camera else DEFAULT_VISCA_PORT)
        rtsp = QtWidgets.QLineEdit(camera.rtsp_url if camera else "")
        rtsp.setPlaceholderText("rtsp://camera-ip:554/live/av0")
        for column, widget in enumerate((name, host, port, rtsp)):
            self.camera_table.setCellWidget(row, column, widget)
        name.textChanged.connect(lambda _text: self._refresh_preset_camera_choices())
        host.textChanged.connect(lambda text, edit=rtsp: self._suggest_camera_rtsp(edit, text))
        if row == 0:
            self.camera_table.selectRow(0)

    @staticmethod
    def _suggest_camera_rtsp(edit: QtWidgets.QLineEdit, host: str) -> None:
        previous = edit.property("suggestedRtsp") or ""
        if edit.text().strip() and edit.text() != previous:
            return
        suggested = f"rtsp://{host.strip()}:554/live/av0" if host.strip() else ""
        edit.setProperty("suggestedRtsp", suggested)
        edit.setText(suggested)

    def _add_camera_row(self) -> None:
        if self.camera_table.rowCount() >= 4:
            self.learn_status.setText("The camera desk supports up to four cameras.")
            return
        self._append_camera_row(None)
        self.camera_table.selectRow(self.camera_table.rowCount() - 1)
        self._refresh_preset_camera_choices()

    def _remove_camera_row(self) -> None:
        row = self.camera_table.currentRow()
        if row < 0:
            return
        camera_id = self._camera_ids.pop(row)
        self.camera_table.removeRow(row)
        self._preset_values.pop(camera_id, None)
        if self.camera_table.rowCount():
            self.camera_table.selectRow(min(row, self.camera_table.rowCount() - 1))
        self._refresh_preset_camera_choices()

    def _request_camera_test(self) -> None:
        row = self.camera_table.currentRow()
        if row < 0:
            self.learn_status.setText("Select a camera row to check.")
            return
        try:
            camera = self._camera_at_row(row)
        except ValueError as exc:
            self.learn_status.setText(f"Camera {row + 1}: {exc}")
            return
        self.test_camera_requested.emit(camera)

    def _camera_at_row(self, row: int) -> Camera:
        return Camera(
            id=self._camera_ids[row],
            name=self.camera_table.cellWidget(row, 0).text().strip(),
            host=self.camera_table.cellWidget(row, 1).text().strip(),
            port=self.camera_table.cellWidget(row, 2).value(),
            rtsp_url=self.camera_table.cellWidget(row, 3).text().strip(),
        )

    def _collect_cameras(self) -> list[Camera]:
        cameras = []
        for row, camera_id in enumerate(self._camera_ids):
            try:
                cameras.append(self._camera_at_row(row))
            except ValueError as exc:
                self.page_list.setCurrentRow(self._page_index("Cameras"))
                raise ValueError(f"Camera {row + 1}: {exc}") from exc
        return cameras

    def _build_preset_numbers_page(self) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        hint = QtWidgets.QLabel(
            "A–D are four quick slots. Choose the actual VISCA preset number for each camera. "
            "The Save and Clear buttons on the control palette arm the next A–D press."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        home = QtWidgets.QGroupBox("Home button")
        home_form = QtWidgets.QFormLayout(home)
        self.home_method = QtWidgets.QComboBox()
        self.home_method.addItem("Send VISCA Home", "visca_home")
        self.home_method.addItem("Recall a preset", "preset")
        self.home_method.setCurrentIndex(
            max(0, self.home_method.findData(self.profile.home_method))
        )
        self.home_preset = QtWidgets.QSpinBox()
        self.home_preset.setRange(1, MAX_VISCA_PRESET)
        self.home_preset.setValue(self.profile.home_preset)
        self.home_method.currentIndexChanged.connect(
            lambda: self.home_preset.setEnabled(self.home_method.currentData() == "preset")
        )
        self.home_preset.setEnabled(self.profile.home_method == "preset")
        home_form.addRow("Method", self.home_method)
        home_form.addRow("Preset number", self.home_preset)
        layout.addWidget(home)
        group = QtWidgets.QGroupBox("Camera preset slots")
        form = QtWidgets.QFormLayout(group)
        self.preset_camera = QtWidgets.QComboBox()
        self.preset_camera.currentIndexChanged.connect(self._change_preset_camera)
        form.addRow("Camera", self.preset_camera)
        self.preset_spins = {}
        for slot in PRESET_SLOTS:
            spin = QtWidgets.QSpinBox()
            spin.setRange(1, MAX_VISCA_PRESET)
            form.addRow(f"Preset {slot}", spin)
            self.preset_spins[slot] = spin
        layout.addWidget(group)
        layout.addStretch()
        return page

    def _save_preset_editor(self) -> None:
        if self._preset_current_camera is not None:
            self._preset_values[self._preset_current_camera] = {
                slot: spin.value() for slot, spin in self.preset_spins.items()
            }

    def _change_preset_camera(self, _index: int) -> None:
        self._save_preset_editor()
        camera_id = self.preset_camera.currentData()
        self._preset_current_camera = camera_id
        for index, (slot, spin) in enumerate(self.preset_spins.items(), 1):
            spin.setEnabled(camera_id is not None)
            spin.setValue(self._preset_values.get(camera_id, {}).get(slot, index))

    def _refresh_preset_camera_choices(self) -> None:
        if not hasattr(self, "preset_camera"):
            return
        self._save_preset_editor()
        previous = self._preset_current_camera
        with QtCore.QSignalBlocker(self.preset_camera):
            self.preset_camera.clear()
            for row, camera_id in enumerate(self._camera_ids):
                name = self.camera_table.cellWidget(row, 0).text().strip()
                self.preset_camera.addItem(name or f"Camera {row + 1}", camera_id)
            selected = self.preset_camera.findData(previous)
            self.preset_camera.setCurrentIndex(selected if selected >= 0 else 0)
        self._preset_current_camera = None
        self._change_preset_camera(self.preset_camera.currentIndex())

    def _page_index(self, name: str) -> int:
        return self.page_list.row(self.page_list.findItems(name, QtCore.Qt.MatchExactly)[0])

    def _build_axes_page(self) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        hint = QtWidgets.QLabel(
            "Learn an analog axis by moving it in the named direction. Each movement axis also has "
            "button alternatives on the Movement page."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        group = QtWidgets.QGroupBox("Analog inputs")
        grid = QtWidgets.QGridLayout(group)
        for row, (key, label, instruction, invert_key) in enumerate(AXIS_BINDINGS):
            spin = self._axis_spin(31)
            invert = QtWidgets.QCheckBox("Invert")
            learn = QtWidgets.QPushButton("Learn")
            learn.setToolTip(instruction)
            learn.clicked.connect(lambda _checked=False, key=key: self._start_learn(key, "axis"))
            grid.addWidget(QtWidgets.QLabel(label), row, 0)
            grid.addWidget(spin, row, 1)
            grid.addWidget(invert, row, 2)
            grid.addWidget(learn, row, 3)
            self._axis_widgets[key] = (spin, invert)
            self._learn_buttons[(key, 0)] = learn
        grid.setColumnStretch(0, 1)
        layout.addWidget(group)
        deadzone_row = QtWidgets.QHBoxLayout()
        deadzone_row.addWidget(QtWidgets.QLabel("Deadzone"))
        self.deadzone = QtWidgets.QSpinBox()
        self.deadzone.setRange(0, 80)
        self.deadzone.setSuffix(" %")
        deadzone_row.addWidget(self.deadzone)
        deadzone_row.addStretch(1)
        layout.addLayout(deadzone_row)
        self.live_label = QtWidgets.QLabel("Waiting for joystick input")
        self.live_label.setWordWrap(True)
        layout.addWidget(self.live_label)
        preset = QtWidgets.QPushButton("Load SimTask FarmStick X preset")
        preset.clicked.connect(self._load_farmstick)
        layout.addWidget(preset)
        layout.addStretch()
        return page

    def _build_button_page(self, title: str, rows: tuple) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        hint = QtWidgets.QLabel(
            "Assign up to five physical buttons per action. Learn captures the next new press. "
            "All assignments work in either physical controller mode."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        group = QtWidgets.QGroupBox(title)
        grid = QtWidgets.QGridLayout(group)
        grid.addWidget(QtWidgets.QLabel("Action"), 0, 0)
        for slot in range(5):
            grid.addWidget(QtWidgets.QLabel(f"Slot {slot + 1}"), 0, slot + 1)
        for row, (action, label) in enumerate(rows, 1):
            title = QtWidgets.QLabel(label)
            title.setFixedWidth(190)
            title.setWordWrap(True)
            grid.addWidget(title, row, 0)
            slots = []
            for slot in range(5):
                cell = QtWidgets.QHBoxLayout()
                spin = self._button_spin()
                learn = QtWidgets.QPushButton("Learn")
                learn.setFixedWidth(58)
                learn.clicked.connect(
                    lambda _checked=False, action=action, slot=slot:
                    self._start_learn(action, "button", slot)
                )
                cell.addWidget(spin)
                cell.addWidget(learn)
                grid.addLayout(cell, row, slot + 1)
                slots.append(spin)
                self._learn_buttons[(action, slot)] = learn
            self._button_slots[action] = slots
            legacy = LEGACY_BUTTON_FIELDS[action]
            if legacy:
                self._button_widgets[legacy[0]] = slots[0]
        layout.addWidget(group)
        layout.addStretch()
        return page

    def _build_one_touch_page(self) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        hint = QtWidgets.QLabel(
            "Choose what the ONE TOUCH button does. The FarmStick Work mode wheel press "
            "uses this action by default; Drive mode wheel press confirms the selected AI target."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        group = QtWidgets.QGroupBox("One touch actions")
        form = QtWidgets.QFormLayout(group)
        self.one_touch_exposure = QtWidgets.QCheckBox("Set iris and gain to automatic exposure")
        self.one_touch_exposure.setChecked(self.profile.one_touch_auto_exposure)
        form.addRow(self.one_touch_exposure)
        self.one_touch_wb = QtWidgets.QComboBox()
        self.one_touch_wb.addItem("Leave white balance as is", "off")
        self.one_touch_wb.addItem("Measure once (one push)", "one_push")
        self.one_touch_wb.addItem("Set continuous auto", "auto")
        self.one_touch_wb.setCurrentIndex(max(0, self.one_touch_wb.findData(
            self.profile.one_touch_white_balance
        )))
        form.addRow("White balance", self.one_touch_wb)
        self.one_touch_af = QtWidgets.QCheckBox("Turn autofocus on")
        self.one_touch_af.setChecked(self.profile.one_touch_autofocus)
        form.addRow(self.one_touch_af)
        layout.addWidget(group)
        layout.addStretch()
        return page

    def _build_keyboard_page(self) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        hint = QtWidgets.QLabel(
            "Click a field and press a key combination. Movement, zoom and focus keys work while held. "
            "Shortcuts act only while the camera desk is active."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        for title, rows in ACTION_GROUPS:
            group = QtWidgets.QGroupBox(title)
            grid = QtWidgets.QGridLayout(group)
            for row, (action, label) in enumerate(rows):
                edit = QtWidgets.QKeySequenceEdit()
                clear = QtWidgets.QPushButton("Clear")
                clear.clicked.connect(edit.clear)
                grid.addWidget(QtWidgets.QLabel(label), row, 0)
                grid.addWidget(edit, row, 1)
                grid.addWidget(clear, row, 2)
                self._shortcut_widgets[action] = edit
            grid.setColumnStretch(1, 1)
            layout.addWidget(group)
        layout.addStretch()
        return page

    def _build_display_page(self, view: dict[str, bool]) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        display = QtWidgets.QGroupBox("Camera desk")
        form = QtWidgets.QVBoxLayout(display)
        self.show_controls = QtWidgets.QCheckBox("Show control palette on the right")
        self.show_empty_cameras = QtWidgets.QCheckBox("Show unused camera slots")
        self.preview_logging = QtWidgets.QCheckBox("Record preview diagnostics log and glitch images")
        for key, widget in (("show_controls", self.show_controls),
                            ("show_empty_cameras", self.show_empty_cameras),
                            ("preview_logging_enabled", self.preview_logging)):
            widget.setChecked(bool(view.get(key, False)))
            form.addWidget(widget)
        layout.addWidget(display)
        layout.addStretch()
        return page

    def _set_tracking(self, settings: TrackingSettings) -> None:
        group = QtWidgets.QGroupBox("Person tracking")
        form = QtWidgets.QFormLayout(group)
        self.use_face = QtWidgets.QCheckBox("Use face identity to reacquire a person")
        self.use_face.setChecked(settings.use_face)
        self.load_ai_on_startup = QtWidgets.QCheckBox("Load AI 10 seconds after startup")
        self.load_ai_on_startup.setChecked(self.profile.load_ai_on_startup)
        self.load_ai_on_startup.setToolTip("Takes effect on the next launch. Manual AI control remains available.")
        self.use_zoom = QtWidgets.QCheckBox("Allow AI to control zoom")
        self.use_zoom.setChecked(settings.use_zoom)
        self.show_skeleton = QtWidgets.QCheckBox("Show pose skeleton on previews")
        self.show_skeleton.setChecked(settings.show_skeleton)
        self.anchor_mode = QtWidgets.QComboBox()
        for label, mode in (("Head", "head"), ("Half body", "half_body"),
                            ("Full body", "full_body")):
            self.anchor_mode.addItem(label, mode)
        self.anchor_mode.setCurrentIndex(max(0, self.anchor_mode.findData(settings.anchor_mode)))
        self.sensitivity = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sensitivity.setRange(1, 100)
        self.sensitivity.setValue(settings.sensitivity)
        value = QtWidgets.QLabel(str(settings.sensitivity))
        self.sensitivity.valueChanged.connect(lambda number: value.setText(str(number)))
        sensitivity_row = QtWidgets.QHBoxLayout()
        sensitivity_row.addWidget(self.sensitivity, 1)
        sensitivity_row.addWidget(value)
        form.addRow(self.load_ai_on_startup)
        form.addRow(self.use_face)
        form.addRow(self.use_zoom)
        form.addRow(self.show_skeleton)
        form.addRow("Anchor", self.anchor_mode)
        form.addRow("Sensitivity", sensitivity_row)
        reset_face = QtWidgets.QPushButton("Reset selected camera face")
        reset_face.clicked.connect(self.reset_face_requested.emit)
        form.addRow(reset_face)
        item = self.page_list.findItems("Tracking", QtCore.Qt.MatchExactly)[0]
        page = self.stack.widget(self.page_list.row(item))
        page.widget().layout().insertWidget(1, group)

    def set_mapping(self, mapping: JoystickMapping) -> None:
        for key, _label, _instruction, invert_key in AXIS_BINDINGS:
            spin, checkbox = self._axis_widgets[key]
            spin.setValue(getattr(mapping, key))
            checkbox.setChecked(getattr(mapping, invert_key))
        for action, slots in self._button_slots.items():
            assigned = mapping.buttons_for(action)
            for index, spin in enumerate(slots):
                spin.setValue(assigned[index] + 1 if index < len(assigned) else 0)
        for action, widget in self._shortcut_widgets.items():
            widget.setKeySequence(QtGui.QKeySequence(mapping.shortcut_for(action)))
        self.deadzone.setValue(round(mapping.deadzone * 100))

    def set_device(self, name: str | None) -> None:
        self.device_label.setText(f"Controller: {name}" if name else "No joystick selected")

    def receive_input(self, reading: tuple[list[float], list[bool]] | None) -> None:
        self.companion_page.receive_input(reading)
        if reading is None:
            self._last_axes = None
            self._last_buttons = None
            self.live_label.setText("Waiting for joystick input")
            return
        axes, buttons = reading
        self.live_label.setText(
            "Axes: " + (", ".join(f"{i}: {value:+.2f}" for i, value in enumerate(axes)) or "none")
            + "    Pressed: "
            + (", ".join(str(i + 1) for i, down in enumerate(buttons) if down) or "none")
        )
        self._last_axes = list(axes)
        self._last_buttons = list(buttons)
        if self._learner is None or self._learn_target is None:
            return
        captured = self._learner.observe(axes, buttons)
        if captured is None:
            return
        index, inverted = captured
        action, slot = self._learn_target
        if action in self._axis_widgets:
            spin, checkbox = self._axis_widgets[action]
            spin.setValue(index)
            checkbox.setChecked(inverted)
            message = f"Learned axis {index}."
        else:
            self._button_slots[action][slot].setValue(index + 1)
            message = f"Learned physical button {index + 1} for {ACTION_LABELS[action]}."
        self._cancel_learn()
        self.learn_status.setText(message)

    def _start_learn(self, action: str, kind: str, slot: int = 0) -> None:
        if self._last_axes is None or self._last_buttons is None:
            self.learn_status.setText("Connect a joystick before using Learn.")
            return
        self._cancel_learn()
        self._learn_target = (action, slot)
        self._learner = InputLearner(kind, self._last_axes, self._last_buttons)
        self._learn_buttons[(action, slot)].setText("…")
        self.learn_status.setText(
            "Move the axis deliberately." if kind == "axis" else
            f"Release all buttons, then press a button for {ACTION_LABELS[action]}."
        )

    def _cancel_learn(self) -> None:
        self.companion_page.cancel_learn()
        if self._learn_target is not None:
            self._learn_buttons[self._learn_target].setText("Learn")
        self._learn_target = None
        self._learner = None

    def _load_farmstick(self) -> None:
        self._cancel_learn()
        preset = replace(
            farmstick_mapping(),
            keyboard_shortcuts={
                action: widget.keySequence().toString(QtGui.QKeySequence.PortableText)
                for action, widget in self._shortcut_widgets.items()
            },
        )
        self.set_mapping(preset)
        self.learn_status.setText("Loaded FarmStick X button alternatives for both physical modes.")

    def _collect_mapping(self) -> JoystickMapping:
        values = asdict(self._source_mapping)
        for key, _label, _instruction, invert_key in AXIS_BINDINGS:
            spin, checkbox = self._axis_widgets[key]
            values[key] = spin.value()
            values[invert_key] = checkbox.isChecked()
        for fields in LEGACY_BUTTON_FIELDS.values():
            for field_name in fields:
                values[field_name] = -1
        bindings = {}
        for action, slots in self._button_slots.items():
            buttons = tuple(dict.fromkeys(spin.value() - 1 for spin in slots if spin.value() > 0))
            bindings[action] = buttons
            legacy = LEGACY_BUTTON_FIELDS[action]
            if legacy and buttons:
                values[legacy[0]] = buttons[0]
        values["button_bindings"] = bindings
        values["keyboard_shortcuts"] = {
            action: widget.keySequence().toString(QtGui.QKeySequence.PortableText)
            for action, widget in self._shortcut_widgets.items()
        }
        values["deadzone"] = self.deadzone.value() / 100.0
        return JoystickMapping(**values)

    def _save(self) -> None:
        if (not self.one_touch_exposure.isChecked()
                and self.one_touch_wb.currentData() == "off"
                and not self.one_touch_af.isChecked()):
            self.page_list.setCurrentRow(self._page_index("One touch"))
            self.learn_status.setText("Choose at least one action for ONE TOUCH.")
            return
        mapping = self._collect_mapping()
        shortcuts = {}
        for action, sequence in mapping.keyboard_shortcuts.items():
            parsed = QtGui.QKeySequence(sequence)
            if parsed.count() > 1:
                self.page_list.setCurrentRow(self._page_index("Keyboard"))
                self.learn_status.setText("Use one key combination per action.")
                return
            if sequence:
                normalized = parsed.toString(QtGui.QKeySequence.PortableText).lower()
                if normalized in shortcuts:
                    self.learn_status.setText(
                        f"Keyboard shortcut {sequence} is assigned to both "
                        f"{ACTION_LABELS[shortcuts[normalized]]} and {ACTION_LABELS[action]}."
                    )
                    return
                shortcuts[normalized] = action
        try:
            cameras = self._collect_cameras()
        except ValueError as exc:
            self.learn_status.setText(str(exc))
            return
        if (self.api_page.enabled.isChecked() and self.api_page.scope.currentData() == "0.0.0.0"
                and len(self.api_page.token.text()) < 16):
            self.page_list.setCurrentRow(self._page_index("HTTP API"))
            self.learn_status.setText("A LAN HTTP API needs a bearer token of at least 16 characters.")
            return
        self._sync_companion_cameras()
        self.companion_page.config_result = None
        self.companion_page._save()
        if self.companion_page.config_result is None:
            self.page_list.setCurrentRow(self._page_index("Companion"))
            return
        self._save_preset_editor()
        self.cameras_result = cameras
        self.api_result = {
            "enabled": self.api_page.enabled.isChecked(),
            "host": self.api_page.scope.currentData(),
            "port": self.api_page.port.value(),
            "token": self.api_page.token.text(),
        }
        self.companion_result = self.companion_page.config_result
        self.home_method_result = str(self.home_method.currentData())
        self.home_preset_result = self.home_preset.value()
        self.preset_slots_result = {
            camera.id: self._preset_values.get(camera.id, {}) for camera in cameras
        }
        self.mapping_result = mapping
        self.tracking_result = TrackingSettings(
            use_face=self.use_face.isChecked(),
            anchor_mode=str(self.anchor_mode.currentData()),
            sensitivity=self.sensitivity.value(),
            show_skeleton=self.show_skeleton.isChecked(),
            use_zoom=self.use_zoom.isChecked(),
        )
        self.ai_startup_result = self.load_ai_on_startup.isChecked()
        self.one_touch_result = {
            "one_touch_auto_exposure": self.one_touch_exposure.isChecked(),
            "one_touch_white_balance": str(self.one_touch_wb.currentData()),
            "one_touch_autofocus": self.one_touch_af.isChecked(),
        }
        self.view_result = {
            "show_controls": self.show_controls.isChecked(),
            "show_empty_cameras": self.show_empty_cameras.isChecked(),
            "preview_logging_enabled": self.preview_logging.isChecked(),
        }
        self.accept()
