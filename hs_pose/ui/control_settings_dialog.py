"""Unified control settings with joystick learning and keyboard shortcuts."""

from __future__ import annotations

from dataclasses import asdict, replace

from PyQt5 import QtCore, QtGui, QtWidgets

from hs_pose.multi_visca import (
    LEGACY_BUTTON_FIELDS, JoystickMapping, TrackingSettings, farmstick_mapping,
)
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
        ("auto_exposure", "Automatic exposure"),
        ("focus_near", "Focus near · hold"),
        ("focus_far", "Focus far · hold"),
    )),
    ("Tracking", (
        ("target_previous", "Previous person"),
        ("target_next", "Next person"),
        ("target_confirm", "Track selected person"),
        ("tracking_release", "Release tracking"),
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
    companion_requested = QtCore.pyqtSignal()
    api_requested = QtCore.pyqtSignal()
    camera_requested = QtCore.pyqtSignal()
    reset_face_requested = QtCore.pyqtSignal()

    def __init__(
        self, mapping: JoystickMapping, tracking: TrackingSettings,
        view: dict[str, bool], parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.resize(1180, 800)
        self.setMinimumSize(920, 620)
        self._source_mapping = mapping
        self.mapping_result: JoystickMapping | None = None
        self.tracking_result: TrackingSettings | None = None
        self.view_result: dict[str, bool] | None = None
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
        heading = QtWidgets.QLabel("CONTROL SETTINGS")
        heading.setObjectName("settingsHeading")
        root.addWidget(heading)
        content = QtWidgets.QHBoxLayout()
        root.addLayout(content, 1)
        self.page_list = QtWidgets.QListWidget()
        self.page_list.setFixedWidth(195)
        self.stack = QtWidgets.QStackedWidget()
        content.addWidget(self.page_list)
        content.addWidget(self.stack, 1)

        self._add_page("Analog axes", self._build_axes_page())
        for group, rows in ACTION_GROUPS:
            self._add_page(group, self._build_button_page(group, rows))
        self._add_page("Keyboard", self._build_keyboard_page())
        self._add_page("Display", self._build_display_page(view))
        self._add_page("Connections", self._build_connections_page())
        self.page_list.currentRowChanged.connect(self.stack.setCurrentIndex)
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
            QSpinBox, QComboBox, QKeySequenceEdit { background: #1B1D22; color: #F2F2F2;
                border: 1px solid #44505F; border-radius: 4px; padding: 5px; }
            QKeySequenceEdit QLineEdit { background: #1B1D22; color: #F2F2F2;
                border: none; selection-background-color: #3B76B4; }
            QPushButton { background: #343942; color: #F2F2F2; border: 1px solid #52606D;
                          border-radius: 4px; padding: 6px 10px; }
            QPushButton:hover { background: #3B76B4; }
        """)
        self.set_mapping(mapping)
        self._set_tracking(tracking)

    def _add_page(self, label: str, widget: QtWidgets.QWidget) -> None:
        self.page_list.addItem(label)
        self.stack.addWidget(widget)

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
        self.show_sidebar = QtWidgets.QCheckBox("Show camera sidebar")
        self.show_controls = QtWidgets.QCheckBox("Show control buttons")
        self.show_empty_cameras = QtWidgets.QCheckBox("Show unused camera slots")
        for key, widget in (("show_sidebar", self.show_sidebar),
                            ("show_controls", self.show_controls),
                            ("show_empty_cameras", self.show_empty_cameras)):
            widget.setChecked(bool(view.get(key, False)))
            form.addWidget(widget)
        layout.addWidget(display)
        layout.addStretch()
        return page

    def _build_connections_page(self) -> QtWidgets.QWidget:
        page, layout = self._scroll_page()
        for label, signal in (
            ("Edit selected camera", self.camera_requested),
            ("Companion settings", self.companion_requested),
            ("HTTP API settings", self.api_requested),
        ):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(lambda _checked=False, signal=signal: signal.emit())
            layout.addWidget(button)
        layout.addStretch()
        return page

    def _set_tracking(self, settings: TrackingSettings) -> None:
        group = QtWidgets.QGroupBox("Person tracking")
        form = QtWidgets.QFormLayout(group)
        self.use_face = QtWidgets.QCheckBox("Use face identity to reacquire a person")
        self.use_face.setChecked(settings.use_face)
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
        mapping = self._collect_mapping()
        shortcuts = {}
        for action, sequence in mapping.keyboard_shortcuts.items():
            parsed = QtGui.QKeySequence(sequence)
            if parsed.count() > 1:
                self.page_list.setCurrentRow(self.page_list.count() - 3)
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
        self.mapping_result = mapping
        self.tracking_result = TrackingSettings(
            use_face=self.use_face.isChecked(),
            anchor_mode=str(self.anchor_mode.currentData()),
            sensitivity=self.sensitivity.value(),
            show_skeleton=self.show_skeleton.isChecked(),
            use_zoom=self.use_zoom.isChecked(),
        )
        self.view_result = {
            "show_sidebar": self.show_sidebar.isChecked(),
            "show_controls": self.show_controls.isChecked(),
            "show_empty_cameras": self.show_empty_cameras.isChecked(),
        }
        self.accept()
