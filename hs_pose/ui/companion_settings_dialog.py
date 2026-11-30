"""Switcher-independent Companion configuration for the camera desk."""

from __future__ import annotations

from urllib.parse import urlparse

from PyQt5 import QtCore, QtWidgets

from hs_pose.companion_integration import ACTION_PATTERN, VARIABLE_PATTERN, CompanionConfig
from hs_pose.multi_visca import Camera


class CompanionSettingsDialog(QtWidgets.QDialog):
    def __init__(
        self, config: CompanionConfig, cameras: list[Camera],
        status: dict | None = None, parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Companion integration")
        self.resize(1180, 680)
        self.config_result: CompanionConfig | None = None
        self._initial_config = config
        self._camera_ids = [camera.id for camera in cameras]
        self._camera_rows: dict[str, dict[str, QtWidgets.QLineEdit]] = {}
        self._command_rows: dict[str, dict[str, QtWidgets.QLineEdit]] = {}
        self._flag_rows: dict[str, dict[str, QtWidgets.QLineEdit]] = {}
        self._controller_learn_target: QtWidgets.QSpinBox | None = None
        self._controller_learn_button: QtWidgets.QPushButton | None = None
        self._last_controller_buttons: list[bool] | None = None
        layout = QtWidgets.QVBoxLayout(self)

        intro = QtWidgets.QLabel(
            "Read Companion variables and match their values to PTZ cameras, including individual live flags. "
            "Map each camera to Companion buttons for preview, program cut, and program transition. "
            "Companion is optional; manual PTZ and AI continue if it disconnects."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QtWidgets.QFormLayout()
        self.enabled = QtWidgets.QCheckBox("Enable Companion integration")
        self.enabled.setChecked(config.enabled)
        form.addRow(self.enabled)
        self.base_url = QtWidgets.QLineEdit(config.base_url)
        self.base_url.setPlaceholderText("http://127.0.0.1:8000")
        form.addRow("Companion address", self.base_url)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("Single operator → preview", "single")
        self.mode.addItem("Split operator → AUX / monitor", "split")
        self.mode.setCurrentIndex(1 if config.operator_mode == "split" else 0)
        form.addRow("Operator mode", self.mode)
        self.interval = QtWidgets.QSpinBox()
        self.interval.setRange(200, 5000)
        self.interval.setSuffix(" ms")
        self.interval.setValue(config.poll_interval_ms)
        form.addRow("Poll interval", self.interval)
        self.variables = {}
        for group, label in (("program", "Program variable"), ("preview", "Preview variable"), ("monitor", "AUX / monitor variable")):
            edit = QtWidgets.QLineEdit(getattr(config, f"{group}_variable"))
            edit.setPlaceholderText("$(connection:variable_name)")
            form.addRow(label, edit)
            self.variables[group] = edit
        layout.addLayout(form)
        if status:
            values = status.get("values", {})
            current = QtWidgets.QLabel(
                "Current values: " + " · ".join(
                    f"{group}={values.get(group)!s}" for group in ("program", "preview", "monitor")
                )
            )
            current.setWordWrap(True)
            layout.addWidget(current)

        tabs = QtWidgets.QTabWidget()
        table = QtWidgets.QTableWidget(len(cameras), 4)
        table.setHorizontalHeaderLabels((
            "Camera", "Program matches", "Preview matches", "Monitor matches",
        ))
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        table.verticalHeader().setVisible(False)
        for row, camera in enumerate(cameras):
            name = QtWidgets.QTableWidgetItem(camera.name)
            name.setFlags(name.flags() & ~QtCore.Qt.ItemIsEditable)
            table.setItem(row, 0, name)
            edits = {}
            for column, group in enumerate(("program", "preview", "monitor"), 1):
                defaults = [str(row + 1), camera.name]
                aliases = config.matches.get(camera.id, {}).get(group, defaults)
                edit = QtWidgets.QLineEdit(", ".join(aliases))
                edit.setToolTip("Exact values accepted from this variable, separated by commas")
                table.setCellWidget(row, column, edit)
                edits[group] = edit
            self._camera_rows[camera.id] = edits
        tabs.addTab(table, "Shared source values")
        self.matches_table = table

        commands = QtWidgets.QTableWidget(len(cameras), 5)
        commands.setHorizontalHeaderLabels((
            "Camera", "Switch to preview", "Program · direct cut",
            "Program · transition", "AUX / monitor",
        ))
        commands.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        commands.verticalHeader().setVisible(False)
        for row, camera in enumerate(cameras):
            name = QtWidgets.QTableWidgetItem(camera.name)
            name.setFlags(name.flags() & ~QtCore.Qt.ItemIsEditable)
            commands.setItem(row, 0, name)
            edits = {}
            for column, key, locations in (
                (1, "preview_action", config.preview_actions),
                (2, "program_cut_action", config.program_cut_actions),
                (3, "program_transition_action", config.program_transition_actions),
                (4, "monitor_action", config.monitor_actions),
            ):
                edit = QtWidgets.QLineEdit(locations.get(camera.id, ""))
                edit.setPlaceholderText("17/1/1")
                edit.setToolTip("Companion page/row/column button location")
                commands.setCellWidget(row, column, edit)
                edits[key] = edit
            self._command_rows[camera.id] = edits
        tabs.addTab(commands, "Camera commands")
        self.commands_table = commands

        controller_page = QtWidgets.QWidget()
        controller_layout = QtWidgets.QVBoxLayout(controller_page)
        controller_hint = QtWidgets.QLabel(
            "Press any physical controller button to trigger a Companion button. "
            "These mappings also work when that button has a camera desk action. "
            "Controller buttons are numbered from 1."
        )
        controller_hint.setWordWrap(True)
        controller_layout.addWidget(controller_hint)
        self.controller_button_table = QtWidgets.QTableWidget(0, 3)
        self.controller_button_table.setHorizontalHeaderLabels((
            "Controller button", "Companion page/row/column", "Learn",
        ))
        self.controller_button_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.controller_button_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.controller_button_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        self.controller_button_table.verticalHeader().setVisible(False)
        controller_layout.addWidget(self.controller_button_table, 1)
        for index, location in sorted(config.controller_buttons.items()):
            self._append_controller_button_row(index, location)
        controller_actions = QtWidgets.QHBoxLayout()
        add_mapping = QtWidgets.QPushButton("Add button mapping")
        add_mapping.clicked.connect(self._add_controller_button_row)
        remove_mapping = QtWidgets.QPushButton("Remove selected mapping")
        remove_mapping.clicked.connect(self._remove_controller_button_row)
        controller_actions.addWidget(add_mapping)
        controller_actions.addWidget(remove_mapping)
        controller_actions.addStretch()
        controller_layout.addLayout(controller_actions)
        self.controller_learn_status = QtWidgets.QLabel("Select Learn, then press a controller button.")
        controller_layout.addWidget(self.controller_learn_status)
        tabs.addTab(controller_page, "Controller buttons")

        flags = QtWidgets.QTableWidget(len(cameras), 7)
        flags.setHorizontalHeaderLabels((
            "Camera", "Program flag", "Live values", "Preview flag", "Live values",
            "Monitor flag", "Live values",
        ))
        flags.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        flags.verticalHeader().setVisible(False)
        for row, camera in enumerate(cameras):
            name = QtWidgets.QTableWidgetItem(camera.name)
            name.setFlags(name.flags() & ~QtCore.Qt.ItemIsEditable)
            flags.setItem(row, 0, name)
            edits = {}
            for group, variable_column, values_column in (
                ("program", 1, 2), ("preview", 3, 4), ("monitor", 5, 6),
            ):
                reference = QtWidgets.QLineEdit(
                    config.individual_variables.get(camera.id, {}).get(group, "")
                )
                reference.setPlaceholderText("$(connection:input_tally)")
                flags.setCellWidget(row, variable_column, reference)
                edits[f"{group}_variable"] = reference
                accepted = QtWidgets.QLineEdit(
                    ", ".join(config.individual_values.get(camera.id, {}).get(
                        group, ["true", "1", "on"]
                    ))
                )
                flags.setCellWidget(row, values_column, accepted)
                edits[f"{group}_values"] = accepted
            self._flag_rows[camera.id] = edits
        tabs.addTab(flags, "Per-camera tally flags")
        self.flags_table = flags
        layout.addWidget(tabs, 1)
        hint = QtWidgets.QLabel(
            "Matching is exact after trimming spaces. Unmatched sources are valid. "
            "Enter button locations as page/row/column, for example 17/1/1. "
            "Selection routes preview or AUX when mapped; the trigger uses CUT or TRANS mode."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        actions = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        actions.accepted.connect(self._save)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)

    def _append_controller_button_row(self, index: int, location: str) -> None:
        row = self.controller_button_table.rowCount()
        self.controller_button_table.insertRow(row)
        button_number = QtWidgets.QSpinBox()
        button_number.setRange(1, 128)
        button_number.setValue(index + 1)
        button_number.setToolTip("Physical controller button number, starting at 1")
        target = QtWidgets.QLineEdit(location)
        target.setPlaceholderText("17/1/1")
        target.setToolTip("Companion page/row/column button location")
        learn = QtWidgets.QPushButton("Learn")
        learn.clicked.connect(
            lambda _checked=False, spin=button_number, trigger=learn:
            self._learn_controller_button(spin, trigger)
        )
        self.controller_button_table.setCellWidget(row, 0, button_number)
        self.controller_button_table.setCellWidget(row, 1, target)
        self.controller_button_table.setCellWidget(row, 2, learn)

    def _add_controller_button_row(self) -> None:
        if self.controller_button_table.rowCount() >= 128:
            return
        used = {
            self.controller_button_table.cellWidget(row, 0).value()
            for row in range(self.controller_button_table.rowCount())
        }
        number = next(number for number in range(1, 129) if number not in used)
        self._append_controller_button_row(number - 1, "")
        self.controller_button_table.selectRow(self.controller_button_table.rowCount() - 1)

    def _remove_controller_button_row(self) -> None:
        row = self.controller_button_table.currentRow()
        if row < 0:
            return
        if self.controller_button_table.cellWidget(row, 0) is self._controller_learn_target:
            self.cancel_learn()
        self.controller_button_table.removeRow(row)

    def _learn_controller_button(self, spin: QtWidgets.QSpinBox, trigger: QtWidgets.QPushButton) -> None:
        if self._controller_learn_target is spin:
            self.cancel_learn()
            return
        self.cancel_learn()
        self._controller_learn_target = spin
        self._controller_learn_button = trigger
        trigger.setText("Cancel")
        self.controller_learn_status.setText("Release the button, then press it to assign this row.")

    def cancel_learn(self) -> None:
        if self._controller_learn_button is not None:
            self._controller_learn_button.setText("Learn")
        self._controller_learn_target = None
        self._controller_learn_button = None

    def receive_input(self, reading: tuple[list[float], list[bool]] | None) -> None:
        if reading is None:
            self._last_controller_buttons = None
            return
        buttons = reading[1]
        previous = self._last_controller_buttons
        self._last_controller_buttons = list(buttons)
        if self._controller_learn_target is None or previous is None:
            return
        for index, down in enumerate(buttons[:128]):
            if down and (index >= len(previous) or not previous[index]):
                self._controller_learn_target.setValue(index + 1)
                self.controller_learn_status.setText(f"Assigned controller button {index + 1}.")
                self.cancel_learn()
                return

    def sync_cameras(self, cameras: list[tuple[str, str]]) -> None:
        """Reflect camera edits made elsewhere in Options without losing field edits."""
        values = {
            "matches": {
                camera_id: {key: edit.text() for key, edit in edits.items()}
                for camera_id, edits in self._camera_rows.items()
            },
            "commands": {
                camera_id: {key: edit.text() for key, edit in edits.items()}
                for camera_id, edits in self._command_rows.items()
            },
            "flags": {
                camera_id: {key: edit.text() for key, edit in edits.items()}
                for camera_id, edits in self._flag_rows.items()
            },
        }
        if cameras == [
            (camera_id, self.matches_table.item(row, 0).text())
            for row, camera_id in enumerate(self._camera_ids)
        ]:
            return
        self._camera_ids = [camera_id for camera_id, _name in cameras]
        self._camera_rows.clear()
        self._command_rows.clear()
        self._flag_rows.clear()
        for table in (self.matches_table, self.commands_table, self.flags_table):
            table.setRowCount(0)
            table.setRowCount(len(cameras))

        config = self._initial_config
        for row, (camera_id, name) in enumerate(cameras):
            for table in (self.matches_table, self.commands_table, self.flags_table):
                item = QtWidgets.QTableWidgetItem(name)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                table.setItem(row, 0, item)

            match_edits = {}
            for column, group in enumerate(("program", "preview", "monitor"), 1):
                default = ", ".join(config.matches.get(camera_id, {}).get(group, [str(row + 1), name]))
                edit = QtWidgets.QLineEdit(values["matches"].get(camera_id, {}).get(group, default))
                edit.setToolTip("Exact values accepted from this variable, separated by commas")
                self.matches_table.setCellWidget(row, column, edit)
                match_edits[group] = edit
            self._camera_rows[camera_id] = match_edits

            command_edits = {}
            for column, key, locations in (
                (1, "preview_action", config.preview_actions),
                (2, "program_cut_action", config.program_cut_actions),
                (3, "program_transition_action", config.program_transition_actions),
                (4, "monitor_action", config.monitor_actions),
            ):
                edit = QtWidgets.QLineEdit(
                    values["commands"].get(camera_id, {}).get(key, locations.get(camera_id, ""))
                )
                edit.setPlaceholderText("17/1/1")
                edit.setToolTip("Companion page/row/column button location")
                self.commands_table.setCellWidget(row, column, edit)
                command_edits[key] = edit
            self._command_rows[camera_id] = command_edits

            flag_edits = {}
            for group, variable_column, values_column in (
                ("program", 1, 2), ("preview", 3, 4), ("monitor", 5, 6),
            ):
                reference_key = f"{group}_variable"
                reference_default = config.individual_variables.get(camera_id, {}).get(group, "")
                reference = QtWidgets.QLineEdit(
                    values["flags"].get(camera_id, {}).get(reference_key, reference_default)
                )
                reference.setPlaceholderText("$(connection:input_tally)")
                self.flags_table.setCellWidget(row, variable_column, reference)
                flag_edits[reference_key] = reference
                accepted_key = f"{group}_values"
                accepted_default = ", ".join(
                    config.individual_values.get(camera_id, {}).get(group, ["true", "1", "on"])
                )
                accepted = QtWidgets.QLineEdit(
                    values["flags"].get(camera_id, {}).get(accepted_key, accepted_default)
                )
                self.flags_table.setCellWidget(row, values_column, accepted)
                flag_edits[accepted_key] = accepted
            self._flag_rows[camera_id] = flag_edits

    def _save(self) -> None:
        url = self.base_url.text().strip().rstrip("/")
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            QtWidgets.QMessageBox.warning(self, "Invalid address", "Enter a Companion HTTP address.")
            return
        variables = {group: edit.text().strip() for group, edit in self.variables.items()}
        if any(value and not VARIABLE_PATTERN.fullmatch(value) for value in variables.values()):
            QtWidgets.QMessageBox.warning(
                self, "Invalid variable", "Use references like $(atem:pgm1_input_id)."
            )
            return
        matches = {}
        individual_variables = {}
        individual_values = {}
        preview_actions = {}
        program_cut_actions = {}
        program_transition_actions = {}
        monitor_actions = {}
        controller_buttons = {}
        for camera_id, edits in self._camera_rows.items():
            matches[camera_id] = {
                group: [value.strip() for value in edits[group].text().split(",") if value.strip()]
                for group in ("program", "preview", "monitor")
            }
        for camera_id, edits in self._command_rows.items():
            for group, target in (
                ("preview_action", preview_actions),
                ("program_cut_action", program_cut_actions),
                ("program_transition_action", program_transition_actions),
                ("monitor_action", monitor_actions),
            ):
                location = edits[group].text().strip()
                if location and not ACTION_PATTERN.fullmatch(location):
                    QtWidgets.QMessageBox.warning(
                        self, "Invalid button location", "Use page/row/column, such as 1/0/2."
                    )
                    return
                if location:
                    target[camera_id] = location
        for camera_id, edits in self._flag_rows.items():
            for group in ("program", "preview", "monitor"):
                reference = edits[f"{group}_variable"].text().strip()
                if reference and not VARIABLE_PATTERN.fullmatch(reference):
                    QtWidgets.QMessageBox.warning(
                        self, "Invalid variable", "Use references like $(vmix:input_3_mix_1_tally_program)."
                    )
                    return
                if reference:
                    individual_variables.setdefault(camera_id, {})[group] = reference
                    individual_values.setdefault(camera_id, {})[group] = [
                        value.strip() for value in edits[f"{group}_values"].text().split(",")
                        if value.strip()
                    ]
        for row in range(self.controller_button_table.rowCount()):
            index = self.controller_button_table.cellWidget(row, 0).value() - 1
            location = self.controller_button_table.cellWidget(row, 1).text().strip()
            if not ACTION_PATTERN.fullmatch(location):
                QtWidgets.QMessageBox.warning(
                    self, "Invalid button location", "Use page/row/column, such as 17/1/1."
                )
                self.controller_button_table.setCurrentCell(row, 1)
                return
            if index in controller_buttons:
                QtWidgets.QMessageBox.warning(
                    self, "Duplicate controller button", "Map each physical button only once."
                )
                self.controller_button_table.setCurrentCell(row, 0)
                return
            controller_buttons[index] = location
        self.config_result = CompanionConfig(
            enabled=self.enabled.isChecked(), base_url=url,
            poll_interval_ms=self.interval.value(), operator_mode=self.mode.currentData(),
            program_variable=variables["program"], preview_variable=variables["preview"],
            monitor_variable=variables["monitor"], matches=matches,
            individual_variables=individual_variables,
            individual_values=individual_values,
            preview_actions=preview_actions, program_cut_actions=program_cut_actions,
            program_transition_actions=program_transition_actions,
            monitor_actions=monitor_actions, controller_buttons=controller_buttons,
        )
        self.accept()
