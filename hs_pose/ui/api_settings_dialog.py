"""Configure the optional HTTP control server from the desktop app."""

from __future__ import annotations

import secrets

from PyQt5 import QtWidgets

from hs_pose.multi_visca import ControllerProfile


class ApiSettingsDialog(QtWidgets.QDialog):
    def __init__(self, profile: ControllerProfile, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("HTTP API settings")
        self.setMinimumWidth(440)
        layout = QtWidgets.QFormLayout(self)
        self.enabled = QtWidgets.QCheckBox("Enable HTTP control API")
        self.enabled.setChecked(profile.api_enabled)
        layout.addRow(self.enabled)

        self.scope = QtWidgets.QComboBox()
        self.scope.addItem("This computer only (127.0.0.1)", "127.0.0.1")
        self.scope.addItem("Local network (0.0.0.0)", "0.0.0.0")
        self.scope.setCurrentIndex(1 if profile.api_host == "0.0.0.0" else 0)
        layout.addRow("Listen on", self.scope)

        self.port = QtWidgets.QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(profile.api_port)
        layout.addRow("Port", self.port)

        token_row = QtWidgets.QHBoxLayout()
        self.token = QtWidgets.QLineEdit(profile.api_token)
        self.token.setEchoMode(QtWidgets.QLineEdit.Password)
        self.token.setPlaceholderText("Required for local network access")
        token_row.addWidget(self.token, 1)
        generate = QtWidgets.QPushButton("Generate")
        generate.clicked.connect(lambda: self.token.setText(secrets.token_urlsafe(32)))
        token_row.addWidget(generate)
        layout.addRow("Bearer token", token_row)

        hint = QtWidgets.QLabel(
            "Local access starts off by default. Enable network access only on a trusted LAN. "
            "The token is saved in the local camera profile. Restart Companion requests after changing it."
        )
        hint.setWordWrap(True)
        layout.addRow(hint)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _accept(self) -> None:
        if self.enabled.isChecked() and self.scope.currentData() == "0.0.0.0" and len(self.token.text()) < 16:
            QtWidgets.QMessageBox.warning(
                self, "Token required", "Use a bearer token of at least 16 characters for LAN access."
            )
            return
        self.accept()
