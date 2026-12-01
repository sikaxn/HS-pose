"""Launch the lightweight multi-camera VISCA control desk."""

import argparse
import sys
import tempfile
from pathlib import Path

from PyQt5 import QtWidgets

from hs_pose.multi_visca import ViscaRouter, save_profile
from hs_pose.ui.visca_control_window import ViscaControlWindow


def main() -> int:
    parser = argparse.ArgumentParser(description="HS-pose camera control")
    parser.add_argument("--demo", action="store_true", help="Use four simulated cameras; no camera network traffic")
    parser.add_argument("--check-gstreamer", type=Path, metavar="JSON_PATH",
                        help="Write a packaged GStreamer runtime check and exit")
    args = parser.parse_args()
    if args.check_gstreamer:
        from hs_pose.gstreamer_runtime import check_gstreamer

        return check_gstreamer(args.check_gstreamer)
    app = QtWidgets.QApplication([sys.argv[0]])
    if not args.demo:
        window = ViscaControlWindow()
        window.show()
        return app.exec_()

    from hs_pose.demo_cameras import (
        DemoCameraState, DemoPoseModel, DemoPreviewWorker, DemoViscaClient, demo_profile,
    )

    profile = demo_profile()
    states = {camera.host: DemoCameraState(number) for number, camera in enumerate(profile.cameras, 1)}
    client_factory = lambda camera: DemoViscaClient(camera, states[camera.host])
    with tempfile.TemporaryDirectory(prefix="hs-pose-demo-") as directory:
        profile_path = Path(directory) / "demo_cameras.json"
        save_profile(profile, profile_path)
        window = ViscaControlWindow(
            profile_path=profile_path,
            router=ViscaRouter(client_factory=client_factory),
            preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
            status_client_factory=client_factory,
            tracking_model_factory=lambda: DemoPoseModel(
                states, {camera.id: camera.host for camera in profile.cameras}
            ),
        )
        window.setWindowTitle("HS-pose camera control — demo")
        for button in (window.add_button, window.edit_button, window.remove_button):
            button.setEnabled(False)
            button.setToolTip("Demo cameras are fixed; launch without --demo to configure real cameras")
        window.show()
        return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
