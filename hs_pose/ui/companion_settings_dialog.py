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
        self.config_result = CompanionConfig(
            enabled=self.enabled.isChecked(), base_url=url,
            poll_interval_ms=self.interval.value(), operator_mode=self.mode.currentData(),
            program_variable=variables["program"], preview_variable=variables["preview"],
            monitor_variable=variables["monitor"], matches=matches,
            individual_variables=individual_variables,
            individual_values=individual_values,
            preview_actions=preview_actions, program_cut_actions=program_cut_actions,
            program_transition_actions=program_transition_actions,
            monitor_actions=monitor_actions,
        )
        self.accept()
