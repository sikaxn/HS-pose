"""Interactive joystick mapping editor with separate axis and button learning."""

from __future__ import annotations

from dataclasses import asdict

from PyQt5 import QtCore, QtWidgets

from hs_pose.multi_visca import JoystickMapping, farmstick_mapping


AXIS_BINDINGS = (
    ("pan_axis", "Pan", "Move the main stick RIGHT", "invert_pan"),
    ("tilt_axis", "Tilt", "Move the main stick DOWN", "invert_tilt"),
    ("zoom_axis", "Zoom", "Move the mini-stick toward ZOOM IN", "invert_zoom"),
    ("speed_axis", "PTZ speed", "Twist toward FASTER speed", "invert_speed"),
)

BUTTON_GROUPS = (
    ("Diagnostics", (
        ("preview_glitch_button", "Mark preview glitch and save recent frames"),
    )),
    ("Production switching", (
        ("trigger_switch_button", "Trigger · switch selected camera"),
        ("switch_mode_button", "Toggle CUT / TRANSITION mode"),
    )),
    ("Camera selection", (
        ("wheel_previous_drive_button", "Orange wheel up · Drive mode"),
        ("wheel_next_drive_button", "Orange wheel down · Drive mode"),
        ("wheel_previous_work_button", "Orange wheel up · Work mode"),
        ("wheel_next_work_button", "Orange wheel down · Work mode"),
        ("wheel_confirm_button", "Orange wheel press · confirm"),
        ("previous_button", "Previous camera · immediate"),
        ("next_button", "Next camera · immediate"),
        ("camera_1_button", "Select camera 1"),
        ("camera_2_button", "Select camera 2"),
        ("camera_3_button", "Select camera 3"),
        ("camera_4_button", "Select camera 4"),
    )),
    ("Stop motion", (
        ("stop_button", "Stop selected camera"),
        ("stop_1_button", "Stop camera 1"),
        ("stop_2_button", "Stop camera 2"),
        ("stop_3_button", "Stop camera 3"),
        ("stop_4_button", "Stop camera 4"),
        ("stop_all_button", "Stop all cameras"),
    )),
    ("AI tracking", (
        ("target_previous_button", "Previous detected person"),
        ("target_next_button", "Next detected person"),
        ("target_confirm_button", "Track selected person"),
        ("tracking_release_button", "Release selected camera tracking"),
    )),
    ("Movement and lens", (
        ("home_button", "Home selected camera"),
        ("zoom_wide_button", "Full wide zoom"),
        ("zoom_in_button", "Zoom in · hold"),
        ("zoom_out_button", "Zoom out · hold"),
        ("autofocus_toggle_button", "Autofocus on / off"),
        ("iris_close_drive_button", "Iris close · Drive mode"),
        ("iris_open_drive_button", "Iris open · Drive mode"),
        ("iris_close_button", "Iris close · Work mode"),
        ("iris_open_button", "Iris open · Work mode"),
        ("wb_previous_drive_button", "Previous WB mode · Drive rocker"),
        ("wb_next_drive_button", "Next WB mode · Drive rocker"),
        ("wb_previous_work_button", "Previous WB mode · Work rocker"),
        ("wb_next_work_button", "Next WB mode · Work rocker"),
        ("gain_up_drive_button", "Gain up · thumb wheel Drive mode"),
        ("gain_down_drive_button", "Gain down · thumb wheel Drive mode"),
        ("gain_up_work_button", "Gain up · thumb wheel Work mode"),
        ("gain_down_work_button", "Gain down · thumb wheel Work mode"),
        ("auto_exposure_button", "One touch · Work wheel press"),
        ("focus_near_drive_button", "Focus near · Drive mode · hold"),
        ("focus_far_drive_button", "Focus far · Drive mode · hold"),
        ("focus_near_button", "Focus near · Work mode · hold"),
        ("focus_far_button", "Focus far · Work mode · hold"),
    )),
)


class InputLearner:
    """Capture one intentional axis move or one newly pressed button."""

    def __init__(self, kind: str, axes: list[float], buttons: list[bool]) -> None:
        self.kind = kind
        self.baseline_axes = list(axes)
        self.previous_buttons = list(buttons)
        self.waiting_for_release = kind == "button" and any(buttons)
        self.candidate: tuple[int, bool] | None = None
        self.stable_samples = 0

    def observe(self, axes: list[float], buttons: list[bool]) -> tuple[int, bool] | None:
        if self.kind == "button":
            if self.waiting_for_release:
                self.waiting_for_release = any(buttons)
                self.previous_buttons = list(buttons)
                return None
            for index, down in enumerate(buttons):
                was_down = index < len(self.previous_buttons) and self.previous_buttons[index]
                if down and not was_down:
                    self.previous_buttons = list(buttons)
                    return index, False
            self.previous_buttons = list(buttons)
            return None

        changes = [
            (abs(value - self.baseline_axes[index]), index, value - self.baseline_axes[index])
            for index, value in enumerate(axes[:len(self.baseline_axes)])
        ]
        if not changes:
            return None
        magnitude, index, delta = max(changes)
        if magnitude < 0.5:
            self.candidate = None
            self.stable_samples = 0
            return None
        candidate = (index, delta < 0)
        self.stable_samples = self.stable_samples + 1 if candidate == self.candidate else 1
        self.candidate = candidate
        return candidate if self.stable_samples >= 2 else None


class ControllerMapDialog(QtWidgets.QDialog):
    def __init__(self, mapping: JoystickMapping, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Map controller")
        self.setModal(True)
        self.resize(760, 720)
        self.setMinimumSize(600, 520)
        self.mapping_result: JoystickMapping | None = None
        self._axis_widgets: dict[str, tuple[QtWidgets.QSpinBox, QtWidgets.QCheckBox]] = {}
        self._button_widgets: dict[str, QtWidgets.QSpinBox] = {}
        self._learn_buttons: dict[str, QtWidgets.QPushButton] = {}
        self._learning_key: str | None = None
        self._learner: InputLearner | None = None
        self._last_axes: list[float] | None = None
        self._last_buttons: list[bool] | None = None
        self._device_name = ""

        root = QtWidgets.QVBoxLayout(self)
        self.device_label = QtWidgets.QLabel("No joystick selected")
        root.addWidget(self.device_label)
        self.live_label = QtWidgets.QLabel("Waiting for joystick input")
        self.live_label.setWordWrap(True)
        root.addWidget(self.live_label)
        self.learn_status = QtWidgets.QLabel(
            "Choose Learn, then move an axis or press a button. Numbers shown here are zero based."
        )
        self.learn_status.setWordWrap(True)
        root.addWidget(self.learn_status)

        tabs = QtWidgets.QTabWidget()
        root.addWidget(tabs, 1)
        axis_page = QtWidgets.QWidget()
        axis_layout = QtWidgets.QVBoxLayout(axis_page)
        axis_hint = QtWidgets.QLabel(
            "Axes are continuous. Learn detects a deliberate move and sets the direction. "
            "Use Invert to flip an axis at any time. Off disables that axis."
        )
        axis_hint.setWordWrap(True)
        axis_layout.addWidget(axis_hint)
        axis_grid = QtWidgets.QGridLayout()
        for column, text in enumerate(("Action", "Axis index", "Direction", "")):
            axis_grid.addWidget(QtWidgets.QLabel(f"<b>{text}</b>"), 0, column)
        for row, (key, label, instruction, invert_key) in enumerate(AXIS_BINDINGS, 1):
            index = self._index_spin(31)
            invert = QtWidgets.QCheckBox("Invert")
            learn = QtWidgets.QPushButton("Learn")
            learn.setToolTip(instruction)
            learn.clicked.connect(lambda _checked=False, key=key: self._start_learn(key, "axis"))
            axis_grid.addWidget(QtWidgets.QLabel(label), row, 0)
            axis_grid.addWidget(index, row, 1)
            axis_grid.addWidget(invert, row, 2)
            axis_grid.addWidget(learn, row, 3)
            self._axis_widgets[key] = (index, invert)
            self._learn_buttons[key] = learn
        axis_layout.addLayout(axis_grid)
        self.deadzone = QtWidgets.QSpinBox()
        self.deadzone.setRange(0, 80)
        self.deadzone.setSuffix(" %")
        axis_layout.addWidget(QtWidgets.QLabel("Deadzone: ignore small stick movements"))
        axis_layout.addWidget(self.deadzone)
        axis_layout.addStretch()
        tabs.addTab(axis_page, "Analog axes")

        button_page = QtWidgets.QScrollArea()
        button_page.setWidgetResizable(True)
        button_content = QtWidgets.QWidget()
        button_page.setWidget(button_content)
        button_layout = QtWidgets.QVBoxLayout(button_content)
        button_hint = QtWidgets.QLabel(
            "Buttons are discrete presses. Learn captures the next fresh press. "
            "For the orange wheel, learn Drive and Work positions separately. Off disables a button."
        )
        button_hint.setWordWrap(True)
        button_layout.addWidget(button_hint)
        for title, bindings in BUTTON_GROUPS:
            group = QtWidgets.QGroupBox(title)
            grid = QtWidgets.QGridLayout(group)
            for row, (key, label) in enumerate(bindings):
                index = self._index_spin(127)
                learn = QtWidgets.QPushButton("Learn")
                learn.clicked.connect(lambda _checked=False, key=key: self._start_learn(key, "button"))
                grid.addWidget(QtWidgets.QLabel(label), row, 0)
                grid.addWidget(index, row, 1)
                grid.addWidget(learn, row, 2)
                self._button_widgets[key] = index
                self._learn_buttons[key] = learn
            grid.setColumnStretch(0, 1)
            button_layout.addWidget(group)
        button_layout.addStretch()
        tabs.addTab(button_page, "Buttons")

        footer = QtWidgets.QHBoxLayout()
        self.farmstick_button = QtWidgets.QPushButton("Load FarmStick X preset")
        self.farmstick_button.clicked.connect(self._load_farmstick)
        footer.addWidget(self.farmstick_button)
        self.cancel_learn_button = QtWidgets.QPushButton("Cancel Learn")
        self.cancel_learn_button.clicked.connect(self._cancel_learn)
        self.cancel_learn_button.setEnabled(False)
        footer.addWidget(self.cancel_learn_button)
        footer.addStretch()
        actions = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        actions.accepted.connect(self._save)
        actions.rejected.connect(self.reject)
        footer.addWidget(actions)
        root.addLayout(footer)
        self.set_mapping(mapping)

    @staticmethod
    def _index_spin(maximum: int) -> QtWidgets.QSpinBox:
        spin = QtWidgets.QSpinBox()
        spin.setRange(-1, maximum)
        spin.setSpecialValueText("Off")
        spin.setToolTip("Zero based index. Physical button number is usually index + 1.")
        return spin

    def set_mapping(self, mapping: JoystickMapping) -> None:
        for key, _label, _instruction, invert_key in AXIS_BINDINGS:
            index, invert = self._axis_widgets[key]
            index.setValue(getattr(mapping, key))
            invert.setChecked(getattr(mapping, invert_key))
        for key, widget in self._button_widgets.items():
            widget.setValue(getattr(mapping, key))
        self.deadzone.setValue(round(mapping.deadzone * 100))

    def set_device(self, name: str | None) -> None:
        self._device_name = name or ""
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
            + (", ".join(f"button {i + 1} (index {i})" for i, down in enumerate(buttons) if down) or "none")
        )
        self._last_axes = list(axes)
        self._last_buttons = list(buttons)
        if self._learner is None or self._learning_key is None:
            return
        capture = self._learner.observe(axes, buttons)
        if capture is None:
            return
        index, inverted = capture
        key = self._learning_key
        if key in self._axis_widgets:
            spin, checkbox = self._axis_widgets[key]
            spin.setValue(index)
            checkbox.setChecked(inverted)
            message = f"Learned axis {index}; {'inverted' if inverted else 'normal'} direction."
        else:
            self._button_widgets[key].setValue(index)
            message = f"Learned physical button {index + 1} (index {index})."
        self._cancel_learn()
        self.learn_status.setText(message)

    def _start_learn(self, key: str, kind: str) -> None:
        if self._last_axes is None or self._last_buttons is None:
            self.learn_status.setText("Select and connect a joystick before using Learn.")
            return
        self._cancel_learn()
        self._learning_key = key
        self._learner = InputLearner(kind, self._last_axes, self._last_buttons)
        self._learn_buttons[key].setText("Listening…")
        self.cancel_learn_button.setEnabled(True)
        if kind == "axis":
            instruction = next(item[2] for item in AXIS_BINDINGS if item[0] == key)
            self.learn_status.setText(f"{instruction} and hold briefly.")
        else:
            label = next(label for _title, group in BUTTON_GROUPS for item_key, label in group if item_key == key)
            self.learn_status.setText(f"Release all buttons, then press: {label}.")

    def _cancel_learn(self) -> None:
        if self._learning_key:
            self._learn_buttons[self._learning_key].setText("Learn")
        self._learning_key = None
        self._learner = None
        self.cancel_learn_button.setEnabled(False)

    def _load_farmstick(self) -> None:
        self._cancel_learn()
        self.set_mapping(farmstick_mapping(self._collect_mapping()))
        self.learn_status.setText("Loaded SimTask FarmStick X mappings for Drive and Work modes.")

    def _collect_mapping(self) -> JoystickMapping:
        values = asdict(JoystickMapping())
        for key, _label, _instruction, invert_key in AXIS_BINDINGS:
            index, invert = self._axis_widgets[key]
            values[key] = index.value()
            values[invert_key] = invert.isChecked()
        for key, widget in self._button_widgets.items():
            values[key] = widget.value()
        values["deadzone"] = self.deadzone.value() / 100.0
        return JoystickMapping(**values)

    def _save(self) -> None:
        self.mapping_result = self._collect_mapping()
        self.accept()
