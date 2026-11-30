"""The transfer build must find its model and preserve editable settings."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hs_pose import multi_visca
from release_tools.prepare_release import without_url_credentials


class TestWindowsPackaging(unittest.TestCase):
    def test_frozen_profile_path_uses_local_appdata(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(multi_visca.sys, "frozen", True, create=True):
                with patch.dict(os.environ, {"LOCALAPPDATA": directory}):
                    self.assertEqual(
                        multi_visca.default_profile_path(),
                        Path(directory) / "HS-Pose" / "visca_cameras.json",
                    )

    def test_starter_profile_is_imported_only_when_user_profile_is_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            starter = root / "visca_cameras.json"
            user_profile = root / "settings" / "visca_cameras.json"
            starter.write_text(json.dumps({
                "cameras": [{"id": "one", "name": "Cam One", "host": "10.0.0.181"}],
            }), encoding="utf-8")
            with patch.object(multi_visca.sys, "frozen", True, create=True), \
                    patch.object(multi_visca.sys, "executable", str(root / "HS-Pose.exe")), \
                    patch.object(multi_visca, "PROFILE_PATH", user_profile):
                self.assertEqual(load_profile(user_profile).cameras[0].name, "Cam One")
                save_profile(multi_visca.ControllerProfile(), user_profile)
                self.assertEqual(load_profile(user_profile).cameras, [])

    def test_release_profile_url_removes_credentials(self):
        self.assertEqual(
            without_url_credentials("rtsp://user:secret@10.0.0.181:554/live/av0"),
            "rtsp://10.0.0.181:554/live/av0",
        )


load_profile = multi_visca.load_profile
save_profile = multi_visca.save_profile


if __name__ == "__main__":
    unittest.main()
