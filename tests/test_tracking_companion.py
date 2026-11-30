"""Isolated AI and Companion integration checks; no camera traffic."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import tempfile
import time
import unittest
from urllib.request import Request, urlopen

import numpy as np
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtWidgets

from hs_pose.joystick_input import JoystickDevice
from hs_pose.command_dispatcher import CameraCommandDispatcher
from hs_pose.companion_integration import (
    CompanionClient, CompanionConfig, CompanionMonitor,
)
from hs_pose.http_api import HttpApiServer
from hs_pose.multi_camera_tracking import TrackingCoordinator
from hs_pose.multi_visca import (
    Camera, ControllerProfile, JoystickMapping, Motion, ViscaRouter, load_profile, save_profile,
)
from hs_pose.demo_cameras import (
    DemoCameraState, DemoPoseModel, DemoPreviewWorker, DemoViscaClient, demo_profile,
)
from hs_pose.ui.companion_settings_dialog import CompanionSettingsDialog
from hs_pose.ui.visca_control_window import ViscaControlWindow


class RecordingCamera:
    def __init__(self, camera):
        self.camera = camera
        self.commands = []

    def pan_tilt(self, *args):
        self.commands.append(("pan_tilt", *args))

    def pan_tilt_stop(self):
        self.commands.append(("pan_stop",))

    def zoom(self, *args):
        self.commands.append(("zoom", *args))

    def zoom_stop(self):
        self.commands.append(("zoom_stop",))

    def focus_stop(self):
        self.commands.append(("focus_stop",))


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.clients = {}
        self.loads = []

        def camera_factory(camera):
            client = RecordingCamera(camera)
            self.clients[camera.id] = client
            return client

        self.dispatcher = CameraCommandDispatcher(ViscaRouter(client_factory=camera_factory))
        self.dispatcher.set_cameras([
            Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2"),
        ])
        self.tracking = TrackingCoordinator(
            self.dispatcher, model_factory=lambda: self.loads.append(1) or object(),
        )
        self.tracking.configure_cameras(["a", "b"])

    def tearDown(self):
        self.tracking.stop()

    def _ready(self):
        self.assertEqual(self.loads, [])
        self.assertEqual(self.tracking.snapshot()["model_status"], "off")
        self.tracking.start()
        deadline = time.monotonic() + 1
        while self.tracking.snapshot()["model_status"] == "loading" and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.loads, [1])
        self.assertEqual(self.tracking.snapshot()["model_status"], "ready")

    def _lock(self, camera_id):
        self.tracking.accept_detections(camera_id, [(0.40, 0.30, 0.50, 0.70, 0.9)])
        self.assertEqual(self.tracking.cycle(camera_id, 1), 1)
        self.assertEqual(self.tracking.confirm(camera_id), 1)
        self.tracking.accept_detections(camera_id, [(0.48, 0.30, 0.58, 0.70, 0.9)])
        self.assertEqual(self.dispatcher.owner(camera_id), "ai")

    def test_lazy_model_independent_locks_manual_override_and_stop(self):
        self._ready()
        self.dispatcher.select("a")
        self._lock("a")
        self.dispatcher.select("b")
        self.tracking.set_selected("b")
        self.assertEqual(self.dispatcher.owner("a"), "ai")
        self._lock("b")
        self.assertEqual(self.dispatcher.owner("a"), "ai")
        self.dispatcher.move_camera("a", Motion(1, 3, 4, 1), 300)
        self.assertIsNone(self.tracking.snapshot("a")["cameras"]["a"]["target_id"])
        self.assertEqual(self.tracking.snapshot("b")["cameras"]["b"]["target_id"], 1)
        self.dispatcher.stop_camera("b")
        self.assertIsNone(self.tracking.snapshot("b")["cameras"]["b"]["target_id"])

    def test_lost_and_stale_preview_stop_motion(self):
        self._ready()
        self._lock("a")
        self.tracking.accept_detections("a", [])
        self.assertFalse(self.dispatcher.is_moving("a"))
        self.assertEqual(self.tracking.snapshot("a")["cameras"]["a"]["status"], "target lost")
        self.assertEqual(self.tracking.snapshot("a")["cameras"]["a"]["candidates"], [])
        self.tracking.accept_detections("a", [(0.48, 0.30, 0.58, 0.70, 0.9)])
        self.assertTrue(self.dispatcher.is_moving("a"))
        self.tracking._states["a"].last_frame_at = time.monotonic() - 1
        self.tracking._check_stale("a")
        self.assertFalse(self.dispatcher.is_moving("a"))
        self.tracking.remove_source("a")
        self.assertIsNone(self.tracking.snapshot("a")["cameras"]["a"]["target_id"])

    def test_joystick_pause_keeps_target_and_resumes_after_neutral(self):
        self._ready()
        self.dispatcher.select("a")
        self._lock("a")
        self.assertTrue(self.tracking.pause_for_manual("a"))
        self.assertEqual(self.tracking.snapshot("a")["cameras"]["a"]["target_id"], 1)
        self.assertEqual(self.tracking.snapshot("a")["cameras"]["a"]["status"], "manual control")
        self.dispatcher.apply(Motion(2, 3, 6, 1), source="joystick")
        self.tracking.accept_detections("a", [(0.50, 0.30, 0.60, 0.70, 0.9)])
        self.assertEqual(self.dispatcher.owner("a"), "joystick")
        self.dispatcher.apply(Motion(), source="joystick")
        self.assertTrue(self.tracking.resume_after_manual("a"))
        state = self.tracking.snapshot("a")["cameras"]["a"]
        self.assertEqual(state["target_id"], 1)
        self.assertFalse(state["manual_paused"])
        self.assertEqual(state["status"], "tracking")
        self.tracking.accept_detections("a", [(0.51, 0.30, 0.61, 0.70, 0.9)])
        self.assertNotEqual(self.dispatcher.owner("a"), "joystick")

    def test_face_can_reacquire_target_after_manual_pan(self):
        self._ready()
        self.dispatcher.select("a")
        self._lock("a")
        self.tracking.set_options(
            use_face=True, anchor_mode="head", sensitivity=75,
            show_skeleton=True, use_zoom=False,
        )

        class FaceMatcher:
            load_error = None

            def learn_from_pose_bbox(self, _frame, _bbox):
                return np.ones(4, dtype=np.float32), None

            def find_pose_for_identity(self, _frame, poses, _embedding):
                return poses[0] if poses else None

        self.tracking._face_recognizer = FaceMatcher()
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.tracking._process_face("a", frame)
        deadline = time.monotonic() + 1
        while (not self.tracking.snapshot("a")["cameras"]["a"]["face_learned"]
               and time.monotonic() < deadline):
            time.sleep(0.01)
        self.assertTrue(self.tracking.snapshot("a")["cameras"]["a"]["face_learned"])
        self.tracking.pause_for_manual("a")
        self.dispatcher.apply(Motion(2, 3, 6, 1), source="joystick")
        points = tuple((0.8, 0.4, 0.9) for _ in range(17))
        self.tracking.accept_detections("a", [(0.75, 0.30, 0.85, 0.70, 0.9, points)])
        self.dispatcher.apply(Motion(), source="joystick")
        self.tracking.resume_after_manual("a")
        self.assertEqual(self.tracking.snapshot("a")["cameras"]["a"]["status"], "waiting for target")
        self.tracking._states["a"].last_face_attempt = 0.0
        self.tracking._process_face("a", frame)
        deadline = time.monotonic() + 1
        while (self.tracking.snapshot("a")["cameras"]["a"]["target_id"] != 2
               and time.monotonic() < deadline):
            time.sleep(0.01)
        state = self.tracking.snapshot("a")["cameras"]["a"]
        self.assertEqual(state["target_id"], 2)
        self.assertEqual(state["status"], "tracking")
        self.assertEqual(len(state["candidates"][0]["keypoints"]), 17)
        self.assertEqual(self.tracking.snapshot()["options"]["anchor_mode"], "head")
        self.assertFalse(self.tracking.snapshot()["options"]["use_zoom"])

    def test_face_work_does_not_block_pose_tracking(self):
        self._ready()
        self._lock("a")
        self.tracking.set_options(
            use_face=True, anchor_mode="full_body", sensitivity=50,
            show_skeleton=False, use_zoom=True,
        )
        started = threading.Event()
        release = threading.Event()

        class SlowFaceMatcher:
            load_error = None

            def learn_from_pose_bbox(self, _frame, _bbox):
                started.set()
                release.wait(1)
                return np.ones(4, dtype=np.float32), None

        self.tracking._face_recognizer = SlowFaceMatcher()
        try:
            self.tracking._process_face("a", np.zeros((32, 32, 3), dtype=np.uint8))
            self.assertTrue(started.wait(0.5))
            before = time.monotonic()
            self.tracking.accept_detections("a", [(0.49, 0.30, 0.59, 0.70, 0.9)])
            self.assertLess(time.monotonic() - before, 0.1)
            self.assertEqual(self.tracking.snapshot("a")["cameras"]["a"]["status"], "tracking")
            self.tracking.reset_face("a")
        finally:
            release.set()
            face_thread = self.tracking._face_thread
            if face_thread is not None:
                face_thread.join(timeout=1)
        self.assertFalse(self.tracking.snapshot("a")["cameras"]["a"]["face_learned"])

    def test_camera_endpoint_change_revokes_ai_token(self):
        self._ready()
        self._lock("a")
        self.dispatcher.set_cameras([
            Camera("a", "A", "127.0.0.3"), Camera("b", "B", "127.0.0.2"),
        ])
        self.assertIsNone(self.tracking.snapshot("a")["cameras"]["a"]["target_id"])
        self.assertIsNone(self.dispatcher.owner("a"))

    def test_one_failed_stop_still_releases_other_camera(self):
        self._ready()
        self._lock("a")
        self._lock("b")
        self.clients["a"].pan_tilt_stop = lambda: (_ for _ in ()).throw(OSError("offline"))
        with self.assertRaises(OSError):
            self.tracking.stop()
        self.assertIsNone(self.tracking.snapshot("a")["cameras"]["a"]["target_id"])
        self.assertIsNone(self.tracking.snapshot("b")["cameras"]["b"]["target_id"])
        self.assertIsNone(self.dispatcher.owner("b"))

    def test_http_target_and_production_routes(self):
        self._ready()

        class Production:
            def snapshot(self):
                return {"enabled": True, "matched": {"program": ["b"]}}

        server = HttpApiServer(
            self.dispatcher, port=0, tracking=self.tracking, companion=Production(),
        )
        server.start()

        def call(method, path):
            request = Request(
                f"http://127.0.0.1:{server.port}{path}",
                data=b"{}" if method == "POST" else None, method=method,
            )
            with urlopen(request, timeout=2) as response:
                return json.load(response)

        try:
            self.assertEqual(call("GET", "/api/v1/tracking")["model_status"], "ready")
            self.assertEqual(call("GET", "/api/v1/production")["matched"]["program"], ["b"])
            self.tracking.accept_detections("a", [(0.4, 0.3, 0.5, 0.7, 0.9)])
            self.assertEqual(call("POST", "/api/v1/cameras/a/targets/next")["selected_target_id"], 1)
            self.assertEqual(call("POST", "/api/v1/cameras/a/tracking/confirm")["target_id"], 1)
            self.assertEqual(call("GET", "/api/v1/cameras/a/targets")["target_id"], 1)
            self.assertFalse(call("POST", "/api/v1/cameras/a/tracking/release")["tracking"])
        finally:
            server.stop()


class CompanionTests(unittest.TestCase):
    def test_http_variable_paths_button_and_tally_mapping(self):
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                received.append(("GET", self.path))
                values = {
                    "/api/variable/switcher/pgm/value": "2",
                    "/api/custom-variable/preview/value": "Camera A",
                    "/api/custom-variable/camA_live/value": "true",
                    "/api/custom-variable/camB_preview/value": "true",
                    "/api/connections": "[]",
                }
                content = values[self.path].encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_POST(self):
                received.append(("POST", self.path))
                self.send_response(200)
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = CompanionConfig(
                enabled=True, base_url=f"http://127.0.0.1:{server.server_address[1]}",
                poll_interval_ms=200, operator_mode="single",
                program_variable="$(switcher:pgm)",
                preview_variable="$(custom:preview)",
                matches={"a": {"preview": ["Camera A"]}, "b": {"program": ["2"]}},
                individual_variables={
                    "a": {"program": "$(custom:camA_live)"},
                    "b": {"preview": "$(custom:camB_preview)"},
                },
                individual_values={"a": {"program": ["true", "1"]}},
                preview_actions={"a": "1/0/2"}, monitor_actions={"a": "2/0/1"},
                program_cut_actions={"a": "17/1/1"},
                program_transition_actions={"a": "17/2/1"},
            )
            monitor = CompanionMonitor(config)
            monitor.poll_once()
            state = monitor.snapshot()
            self.assertTrue(state["connected"])
            self.assertEqual(state["matched"]["program"], ["a", "b"])
            self.assertEqual(state["matched"]["preview"], ["a", "b"])
            self.assertEqual(received[:2], [
                ("GET", "/api/variable/switcher/pgm/value"),
                ("GET", "/api/custom-variable/preview/value"),
            ])
            monitor.start()
            monitor.route_selection("a")
            deadline = time.monotonic() + 1
            while ("POST", "/api/location/1/0/2/press") not in received and time.monotonic() < deadline:
                time.sleep(0.01)
            monitor.stop()
            self.assertIn(("POST", "/api/location/1/0/2/press"), received)
            self.assertNotIn(("POST", "/api/location/2/0/1/press"), received)
            config.operator_mode = "split"
            split = CompanionMonitor(config)
            split.start()
            split.route_selection("a")
            deadline = time.monotonic() + 1
            while ("POST", "/api/location/2/0/1/press") not in received and time.monotonic() < deadline:
                time.sleep(0.01)
            split.stop()
            self.assertIn(("POST", "/api/location/2/0/1/press"), received)
            switching = CompanionMonitor(config)
            switching.start()
            self.assertEqual(switching.switch_camera("a", "cut"), "17/1/1")
            self.assertEqual(switching.switch_camera("a", "transition"), "17/2/1")
            self.assertEqual(switching.press_button("17/3/1"), "17/3/1")
            deadline = time.monotonic() + 1
            while ("POST", "/api/location/17/3/1/press") not in received and time.monotonic() < deadline:
                time.sleep(0.01)
            switching.stop()
            self.assertIn(("POST", "/api/location/17/1/1/press"), received)
            self.assertIn(("POST", "/api/location/17/2/1/press"), received)
            self.assertIn(("POST", "/api/location/17/3/1/press"), received)
            self.assertEqual(CompanionClient(config.base_url).read_variable("$(custom:preview)"), "Camera A")
            outgoing_only = CompanionMonitor(CompanionConfig(
                enabled=True, base_url=config.base_url, preview_actions={"a": "1/0/2"},
            ))
            outgoing_only.poll_once()
            self.assertTrue(outgoing_only.snapshot()["connected"])
        finally:
            server.shutdown()
            thread.join(timeout=1)
            server.server_close()

    def test_disconnect_clears_tally_and_config_round_trip(self):
        class BrokenClient:
            def __init__(self, _url):
                pass

            def read_variable(self, _reference):
                raise OSError("offline")

        config = CompanionConfig.from_dict({
            "enabled": True, "operator_mode": "split", "program_variable": "$(custom:live)",
            "matches": {"a": {"program": ["true", "A"]}},
            "monitor_actions": {"a": "2/1/3"},
            "controller_buttons": {"0": "17/4/1", "3": "bad", "129": "17/1/1"},
        })
        monitor = CompanionMonitor(config, client_factory=BrokenClient)
        monitor.poll_once()
        self.assertFalse(monitor.snapshot()["connected"])
        self.assertEqual(monitor.snapshot()["matched"]["program"], [])
        self.assertEqual(config.monitor_actions["a"], "2/1/3")
        self.assertEqual(config.controller_buttons, {0: "17/4/1"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            save_profile(ControllerProfile(companion=config), path)
            self.assertEqual(load_profile(path).companion.matches["a"]["program"], ["true", "A"])
            self.assertEqual(load_profile(path).companion.operator_mode, "split")
            self.assertEqual(load_profile(path).companion.controller_buttons, {0: "17/4/1"})

    def test_one_bad_variable_keeps_other_tally(self):
        class PartialClient:
            def __init__(self, _url):
                pass

            def read_variable(self, reference):
                if reference == "$(custom:bad)":
                    raise OSError("missing variable")
                return "2"

        config = CompanionConfig(
            enabled=True, program_variable="$(custom:pgm)",
            preview_variable="$(custom:bad)",
            matches={"b": {"program": ["2"]}},
        )
        monitor = CompanionMonitor(config, client_factory=PartialClient)
        monitor.poll_once()
        self.assertTrue(monitor.snapshot()["connected"])
        self.assertEqual(monitor.snapshot()["matched"]["program"], ["b"])
        self.assertEqual(monitor.snapshot()["matched"]["preview"], [])


class IntegrationUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_tracking_loads_only_on_enable_and_survives_selection(self):
        profile = demo_profile()
        states = {camera.host: DemoCameraState(number) for number, camera in enumerate(profile.cameras, 1)}
        clients = lambda camera: DemoViscaClient(camera, states[camera.host])
        loads = []

        class NoJoystick:
            error = ""

            def refresh(self):
                return []

            def poll(self, _index):
                return None

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            window = ViscaControlWindow(
                path, NoJoystick(), ViscaRouter(client_factory=clients),
                preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
                status_client_factory=clients,
                tracking_model_factory=lambda: loads.append(1) or DemoPoseModel(
                    states, {camera.id: camera.host for camera in profile.cameras}
                ),
            )
            try:
                window.show()
                self.app.processEvents()
                toolbar = window.findChild(QtWidgets.QToolBar, "viewToolbar")
                self.assertGreaterEqual(toolbar.actionGeometry(window.map_controller_action).x(), 0)
                self.assertTrue(window.ai_action.isVisible())
                self.assertTrue(window.authority_action.isVisible())
                self.assertEqual(loads, [])
                self.assertEqual(window.tracking.snapshot()["model_status"], "off")
                window.ai_action.setChecked(True)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    state = window.tracking.snapshot("1")
                    if state["model_status"] == "ready" and state["cameras"]["1"]["candidates"]:
                        break
                    time.sleep(0.01)
                self.assertEqual(loads, [1])
                self.assertTrue(window.tracking.snapshot("1")["cameras"]["1"]["candidates"])
                window._cycle_target(1)
                window._confirm_target()
                self.assertIsNotNone(window.tracking.snapshot("1")["cameras"]["1"]["target_id"])
                window._select_row(1)
                self.assertEqual(window.router.selected_id, "2")
                self.assertIsNotNone(window.tracking.snapshot("1")["cameras"]["1"]["target_id"])
                window._stop_camera_by_id("1")
                self.assertIsNone(window.tracking.snapshot("1")["cameras"]["1"]["target_id"])
            finally:
                window.close()

    def test_companion_dialog_saves_generic_values(self):
        camera = Camera("a", "Camera A", "127.0.0.1")
        dialog = CompanionSettingsDialog(CompanionConfig(), [camera])
        dialog.enabled.setChecked(True)
        dialog.mode.setCurrentIndex(1)
        dialog.variables["program"].setText("$(custom:live)")
        dialog._camera_rows["a"]["program"].setText("1, Camera A")
        dialog._flag_rows["a"]["program_variable"].setText("$(custom:camA_live)")
        dialog._flag_rows["a"]["program_values"].setText("true, on")
        dialog._flag_rows["a"]["preview_variable"].setText("$(vmix:input_3_mix_1_tally_preview)")
        dialog._command_rows["a"]["monitor_action"].setText("2/0/4")
        dialog._command_rows["a"]["preview_action"].setText("17/0/1")
        dialog._command_rows["a"]["program_cut_action"].setText("17/1/1")
        dialog._command_rows["a"]["program_transition_action"].setText("17/2/1")
        dialog._add_controller_button_row()
        dialog.receive_input(([], [False] * 8))
        dialog.controller_button_table.cellWidget(0, 2).click()
        pressed = [False] * 8
        pressed[4] = True
        dialog.receive_input(([], pressed))
        self.assertEqual(dialog.controller_button_table.cellWidget(0, 0).value(), 5)
        dialog.controller_button_table.cellWidget(0, 1).setText("17/4/1")
        dialog._save()
        self.assertEqual(dialog.config_result.operator_mode, "split")
        self.assertEqual(dialog.config_result.matches["a"]["program"], ["1", "Camera A"])
        self.assertEqual(dialog.config_result.individual_values["a"]["program"], ["true", "on"])
        self.assertEqual(
            dialog.config_result.individual_variables["a"]["preview"],
            "$(vmix:input_3_mix_1_tally_preview)",
        )
        self.assertEqual(dialog.config_result.monitor_actions["a"], "2/0/4")
        self.assertEqual(dialog.config_result.program_cut_actions["a"], "17/1/1")
        self.assertEqual(dialog.config_result.program_transition_actions["a"], "17/2/1")
        self.assertEqual(dialog.config_result.controller_buttons, {4: "17/4/1"})
        dialog.close()

    def test_trigger_switches_selected_camera_and_mode_button_persists(self):
        profile = demo_profile()
        profile.mapping = JoystickMapping(
            trigger_switch_button=0, switch_mode_button=1, camera_1_button=0,
        )
        states = {camera.host: DemoCameraState(number) for number, camera in enumerate(profile.cameras, 1)}
        clients = lambda camera: DemoViscaClient(camera, states[camera.host])

        class Joystick:
            error = ""

            def __init__(self):
                self.reading = ([0.0, 0.0], [False, False, False])

            def refresh(self):
                return [JoystickDevice(0, "Test joystick", "test-guid", 2, 3)]

            def poll(self, _index):
                return self.reading

        class CompanionSpy:
            def __init__(self):
                self.calls = []

            def switch_camera(self, camera_id, mode):
                self.calls.append((camera_id, mode))
                return "17/1/1"

            def stop(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            joystick = Joystick()
            window = ViscaControlWindow(
                path, joystick, ViscaRouter(client_factory=clients),
                preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
                status_client_factory=clients,
            )
            spy = CompanionSpy()
            window.companion_monitor = spy
            try:
                window._poll()
                joystick.reading = ([0.0, 0.0], [True, False, False])
                window._poll()
                self.assertEqual(spy.calls, [(profile.cameras[0].id, "cut")])
                self.assertEqual(window.router.selected_id, profile.cameras[0].id)
                joystick.reading = ([0.0, 0.0], [False, False, False])
                window._poll()
                joystick.reading = ([0.0, 0.0], [False, True, False])
                window._poll()
                self.assertEqual(window.profile.switch_mode, "transition")
                self.assertIn("TRANS", window.switch_mode_button.text())
                joystick.reading = ([0.0, 0.0], [False, False, False])
                window._poll()
                joystick.reading = ([0.0, 0.0], [True, False, False])
                window._poll()
                self.assertEqual(spy.calls[-1], (profile.cameras[0].id, "transition"))
                self.assertEqual(load_profile(path).switch_mode, "transition")
            finally:
                window.close()

    def test_controller_button_triggers_companion_alongside_desk_action(self):
        profile = demo_profile()
        profile.cameras = profile.cameras[:1]
        profile.mapping = JoystickMapping(stop_all_button=0)
        profile.companion = CompanionConfig(
            enabled=False, controller_buttons={0: "17/4/1", 2: "17/4/3"},
        )
        states = {profile.cameras[0].host: DemoCameraState(1)}
        clients = lambda camera: DemoViscaClient(camera, states[camera.host])

        class Joystick:
            error = ""

            def __init__(self):
                self.reading = ([0.0, 0.0], [False] * 3)

            def refresh(self):
                return [JoystickDevice(0, "Test joystick", "test-guid", 2, 3)]

            def poll(self, _index):
                return self.reading

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            joystick = Joystick()
            window = ViscaControlWindow(
                path, joystick, ViscaRouter(client_factory=clients),
                preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
                status_client_factory=clients,
            )
            presses = []
            window.profile.companion.enabled = True
            window.companion_monitor.press_button = presses.append
            try:
                window._poll()  # Baseline; held buttons on connect do not fire.
                window.router.apply(Motion(2, 3, 8, 1))
                joystick.reading = ([0.0, 0.0], [True, False, False])
                window._poll()
                self.assertEqual(presses, ["17/4/1"])
                self.assertFalse(window.router.is_moving(profile.cameras[0].id))
                window._poll()
                self.assertEqual(len(presses), 1)
                joystick.reading = ([0.0, 0.0], [False, False, False])
                window._poll()
                joystick.reading = ([0.0, 0.0], [False, False, True])
                window._poll()
                self.assertEqual(presses, ["17/4/1", "17/4/3"])
            finally:
                window.profile.companion.enabled = False
                window.close()


if __name__ == "__main__":
    unittest.main()
