"""Launch the lightweight multi-camera VISCA control desk."""

import sys

from PyQt5 import QtWidgets

from hs_pose.ui.visca_control_window import ViscaControlWindow


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    window = ViscaControlWindow()
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
