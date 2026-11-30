import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib import error as url_error, request as url_request

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from hs_pose.joystick_input import JoystickDevice
from hs_pose.command_dispatcher import CameraCommandDispatcher, ControlAuthorityError
from hs_pose.demo_cameras import DemoCameraState, DemoPoseModel, DemoPreviewWorker, DemoViscaClient, demo_profile
from hs_pose.http_api import HttpApiServer
from hs_pose.multi_visca import (
    Camera, ControllerProfile, JoystickMapping, Motion, TrackingSettings, ViscaRouter,
    farmstick_mapping, load_profile, motion_from_joystick, save_profile,
)
from hs_pose.preview_worker import PreviewWorker
from hs_pose.ui.controller_map_dialog import ControllerMapDialog, InputLearner
from hs_pose.ui.control_settings_dialog import ControlSettingsDialog
from hs_pose.ui.visca_control_window import CameraDialog, ViscaControlWindow
from hs_pose.visca_over_ip import ViscaOverIpClient


class FakeClient:
    def __init__(self, camera):
        self.camera = camera
        self.commands = []
        self.af_mode = "Auto"
        self.exposure_mode = "Full Auto"

    def pan_tilt(self, pan_speed, tilt_speed, pan_dir, tilt_dir):
        self.commands.append(("pan_tilt", pan_speed, tilt_speed, pan_dir, tilt_dir))

    def pan_tilt_stop(self):
        self.commands.append(("pan_stop",))

    def zoom(self, speed, direction):
        self.commands.append(("zoom", speed, direction))

    def zoom_stop(self):
        self.commands.append(("zoom_stop",))

    def home(self):
        self.commands.append(("home",))

    def autofocus_on(self):
        self.commands.append(("autofocus_on",))
        self.af_mode = "Auto"

    def autofocus_off(self):
        self.commands.append(("autofocus_off",))
        self.af_mode = "Manual"

    def inquiry_focus_mode(self):
        return self.af_mode

    def iris_open(self):
        self.commands.append(("iris_open",))

    def iris_close(self):
        self.commands.append(("iris_close",))

    def exposure_manual(self):
        self.commands.append(("exposure_manual",))
        self.exposure_mode = "Manual"

    def exposure_auto(self):
        self.commands.append(("exposure_auto",))
        self.exposure_mode = "Full Auto"

    def inquiry_exposure_mode(self):
        return self.exposure_mode

    def focus_near(self):
        self.commands.append(("focus_near",))

    def focus_far(self):
        self.commands.append(("focus_far",))

    def focus_stop(self):
        self.commands.append(("focus_stop",))

    def zoom_wide(self):
        self.commands.append(("zoom_wide",))


class FakeJoystick:
    error = ""

    def __init__(self):
        self.reading = ([0.0, 0.0], [False] * 8)
        self.devices = [JoystickDevice(0, "Test joystick", "test-guid", 2, 8)]

    def refresh(self):
        return self.devices

    def poll(self, index):
        return self.reading if index == 0 and self.devices else None


class TestMotion(unittest.TestCase):
    def test_analog_axes_deadzone_and_zoom_buttons(self):
        mapping = JoystickMapping(deadzone=0.2)
        neutral = motion_from_joystick([0.1, -0.1], [], mapping, 24, 7)
        self.assertEqual((neutral.pan_dir, neutral.tilt_dir, neutral.zoom_dir), (3, 3, "stop"))
        buttons = [False] * 8
        buttons[4] = True
        moving = motion_from_joystick([1.0, -1.0], buttons, mapping, 24, 7)
        self.assertEqual((moving.pan_dir, moving.tilt_dir), (2, 1))
        self.assertEqual((moving.pan_speed, moving.tilt_speed), (24, 20))
        self.assertEqual((moving.zoom_dir, moving.zoom_speed), ("in", 7))
        buttons[5] = True
        self.assertEqual(motion_from_joystick([0, 0], buttons, mapping, 8, 2).zoom_dir, "stop")

    def test_inversion_and_disabled_zoom_axis(self):
        mapping = JoystickMapping(invert_pan=True, invert_tilt=True, zoom_axis=-1)
        moving = motion_from_joystick([0.8, -0.8, 1.0], [], mapping, 8, 2)
        self.assertEqual((moving.pan_dir, moving.tilt_dir, moving.zoom_dir), (1, 2, "stop"))

    def test_farmstick_ministick_zoom_and_twist_speed(self):
        mapping = JoystickMapping(zoom_axis=4, invert_zoom=True, speed_axis=2)
        neutral_twist = motion_from_joystick([1, -1, 0, 0, -1], [], mapping, 8, 2)
        self.assertEqual((neutral_twist.pan_speed, neutral_twist.tilt_speed), (8, 8))
        self.assertEqual((neutral_twist.zoom_dir, neutral_twist.zoom_speed), ("in", 2))
        fast = motion_from_joystick([1, -1, 1, 0, -1], [], mapping, 8, 2)
        slow = motion_from_joystick([1, -1, -1, 0, -1], [], mapping, 8, 2)
        self.assertEqual((fast.pan_speed, fast.tilt_speed), (24, 20))
        self.assertEqual((slow.pan_speed, slow.tilt_speed), (1, 1))
        self.assertEqual((fast.zoom_dir, fast.zoom_speed), ("in", 7))
        self.assertEqual((slow.zoom_dir, slow.zoom_speed), ("in", 0))

    def test_farmstick_defaults_cover_both_modes_and_lens_buttons(self):
        mapping = farmstick_mapping()
        self.assertEqual((mapping.zoom_axis, mapping.speed_axis, mapping.invert_zoom), (4, 2, True))
        self.assertEqual(
            (mapping.wheel_previous_drive_button, mapping.wheel_next_drive_button,
             mapping.wheel_previous_work_button, mapping.wheel_next_work_button,
             mapping.wheel_confirm_button),
            (31, 32, 37, 38, 24),
        )
        self.assertEqual((mapping.autofocus_toggle_button, mapping.iris_close_button,
                          mapping.iris_open_button, mapping.focus_near_button,
                          mapping.focus_far_button), (18, 33, 34, 35, 36))
        self.assertEqual((mapping.iris_close_drive_button, mapping.iris_open_drive_button,
                          mapping.focus_near_drive_button, mapping.focus_far_drive_button),
                         (26, 27, 28, 29))

    def test_five_buttons_can_share_an_action_and_drive_analog_direction(self):
        mapping = JoystickMapping(
            pan_axis=0, button_bindings={
                "pan_right": (10, 11, 12, 13, 14),
                "wheel_previous": (31, 37),
                "zoom_in": (20, 26),
            },
        )
        self.assertEqual(mapping.buttons_for("pan_right"), (10, 11, 12, 13, 14))
        self.assertEqual(mapping.buttons_for("wheel_previous"), (31, 37))
        buttons = [False] * 40
        buttons[14] = True
        buttons[26] = True
        motion = motion_from_joystick([0.0, 0.0], buttons, mapping, 8, 2)
        self.assertEqual((motion.pan_dir, motion.pan_speed, motion.zoom_dir), (2, 8, "in"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            save_profile(ControllerProfile(mapping=mapping), path)
            loaded = load_profile(path).mapping
            self.assertEqual(loaded.buttons_for("pan_right"), mapping.buttons_for("pan_right"))
            self.assertEqual(loaded.buttons_for("wheel_previous"), (31, 37))


class TestInputLearner(unittest.TestCase):
    def test_axis_learning_sets_invert_from_requested_direction(self):
        learner = InputLearner("axis", [0.0, 0.0, 0.0], [False] * 4)
        self.assertIsNone(learner.observe([0.02, -0.8, 0.01], [False] * 4))
        self.assertEqual(learner.observe([0.01, -0.85, 0.02], [False] * 4), (1, True))

    def test_button_learning_waits_for_release_and_new_press(self):
        learner = InputLearner("button", [0.0], [False, True, False])
        self.assertIsNone(learner.observe([0.0], [False, True, False]))
        self.assertIsNone(learner.observe([0.0], [False, False, False]))
        self.assertEqual(learner.observe([0.0], [False, False, True]), (2, False))


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.clients = {}

        def factory(camera):
            client = FakeClient(camera)
            self.clients[camera.id] = client
            return client

        self.router = ViscaRouter(client_factory=factory, clock=lambda: 10.0)
        self.a = Camera("a", "A", "127.0.0.1")
        self.b = Camera("b", "B", "127.0.0.2")
        self.router.set_cameras([self.a, self.b])

    def test_switch_keeps_old_camera_moving_and_routes_new_input(self):
        self.router.select("a")
        self.router.apply(Motion(2, 3, 8, 1, "in", 2))
        a = self.clients["a"]
        before_switch = len(a.commands)
        self.router.select("b")
        self.assertEqual(a.commands[before_switch:], [])
        self.assertTrue(self.router.is_moving("a"))
        self.router.apply(Motion(1, 3, 4, 1))
        self.assertIn(("pan_tilt", 4, 1, 1, 3), self.clients["b"].commands)
        self.assertEqual(len(a.commands), before_switch)
        self.router.select("a")
        self.router.apply(Motion(2, 3, 1, 1))
        self.assertIn(("pan_tilt", 1, 1, 2, 3), a.commands[before_switch:])
        self.assertIn(("zoom_stop",), a.commands[before_switch:])
        self.assertTrue(self.router.is_moving("b"))

    def test_editing_endpoint_stops_old_client(self):
        self.router.select("a")
        self.router.apply(Motion(2, 3, 8, 1))
        old_client = self.clients["a"]
        self.router.set_cameras([Camera("a", "A", "127.0.0.3"), self.b])
        self.assertEqual(old_client.commands[-1], ("focus_stop",))
        self.assertIn(("pan_stop",), old_client.commands)
        self.router.apply(Motion(1, 3, 8, 1))
        self.assertIsNot(old_client, self.clients["a"])
        self.assertEqual(self.clients["a"].camera.host, "127.0.0.3")

    def test_camera_handoff_keeps_manual_focus_until_explicit_stop(self):
        self.router.select("a")
        self.router.focus("near")
        self.router.select("b")
        self.assertEqual(self.clients["a"].commands[-1], ("focus_near",))
        self.assertTrue(self.router.is_moving("a"))
        self.router.stop_camera("a")
        self.assertEqual(self.clients["a"].commands[-1], ("focus_stop",))
        self.assertFalse(self.router.is_moving("a"))

    def test_stop_camera_is_scoped_and_stop_all_covers_every_camera(self):
        self.router.select("a")
        self.router.apply(Motion(2, 3, 8, 1))
        self.router.select("b")
        self.router.apply(Motion(1, 3, 8, 1))
        self.router.stop_camera("a")
        self.assertFalse(self.router.is_moving("a"))
        self.assertTrue(self.router.is_moving("b"))
        self.router.stop_all()
        self.assertFalse(self.router.is_moving("b"))
        self.assertEqual(self.clients["b"].commands[-1], ("focus_stop",))

    def test_deselected_camera_receives_motion_refresh(self):
        tick = [10.0]
        self.router._clock = lambda: tick[0]
        self.router.select("a")
        self.router.apply(Motion(2, 3, 8, 1))
        self.router.select("b")
        before = len(self.clients["a"].commands)
        tick[0] = 10.31
        self.router.refresh_motion()
        self.assertEqual(self.clients["a"].commands[before:], [("pan_tilt", 8, 1, 2, 3)])


class TestCommandDispatcher(unittest.TestCase):
    def setUp(self):
        self.tick = [10.0]
        self.clients = {}

        def factory(camera):
            self.clients[camera.id] = FakeClient(camera)
            return self.clients[camera.id]

        self.dispatcher = CameraCommandDispatcher(
            ViscaRouter(client_factory=factory, clock=lambda: self.tick[0]),
            clock=lambda: self.tick[0],
        )
        self.dispatcher.set_cameras([
            Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2"),
        ])
        self.dispatcher.select("a")

    def test_joystick_disconnect_stops_its_latched_cameras_only(self):
        self.dispatcher.apply(Motion(2, 3, 8, 1))
        self.dispatcher.select("b")
        self.dispatcher.move_camera("b", Motion(1, 3, 8, 1), 300)
        self.dispatcher.stop_source("joystick")
        self.assertFalse(self.dispatcher.is_moving("a"))
        self.assertTrue(self.dispatcher.is_moving("b"))
        self.assertEqual(self.dispatcher.owner("b"), "api")

    def test_remote_motion_expires_but_manual_takeover_cancels_expiry(self):
        self.dispatcher.move_camera("a", Motion(2, 3, 8, 1), 300)
        self.tick[0] = 10.31
        self.dispatcher.expire_remote_moves()
        self.assertFalse(self.dispatcher.is_moving("a"))
        self.dispatcher.move_camera("a", Motion(2, 3, 8, 1), 300)
        self.dispatcher.apply(Motion(1, 3, 4, 1))
        self.tick[0] = 11.0
        self.dispatcher.expire_remote_moves()
        self.assertTrue(self.dispatcher.is_moving("a"))
        self.assertEqual(self.dispatcher.owner("a"), "joystick")

    def test_handover_stops_all_and_blocks_new_packets_until_reclaim_and_neutral(self):
        self.dispatcher.apply(Motion(2, 3, 8, 1))
        self.dispatcher.select("b")
        self.dispatcher.apply(Motion(1, 3, 8, 1))
        self.dispatcher.handover()
        self.assertEqual(self.dispatcher.authority, "external")
        self.assertFalse(self.dispatcher.is_moving("a"))
        self.assertFalse(self.dispatcher.is_moving("b"))
        counts = {key: len(client.commands) for key, client in self.clients.items()}
        self.assertFalse(self.dispatcher.apply(Motion(2, 3, 8, 1)))
        self.assertFalse(self.dispatcher.stop_all())
        with self.assertRaises(ControlAuthorityError):
            self.dispatcher.client().home()
        self.dispatcher.refresh_motion()
        self.assertEqual({key: len(client.commands) for key, client in self.clients.items()}, counts)
        self.dispatcher.reclaim()
        self.assertFalse(self.dispatcher.apply(Motion(2, 3, 8, 1)))
        self.dispatcher.observe_joystick(Motion())
        self.assertTrue(self.dispatcher.apply(Motion(2, 3, 8, 1)))
        self.assertTrue(self.dispatcher.is_moving("b"))

    def test_api_selection_does_not_stop_previous_camera(self):
        self.dispatcher.apply(Motion(2, 3, 8, 1))
        before = len(self.clients["a"].commands)
        self.dispatcher.select("b", source="api")
        self.assertEqual(len(self.clients["a"].commands), before)
        self.assertTrue(self.dispatcher.is_moving("a"))
        self.assertEqual(self.dispatcher.control_epoch, 1)

    def test_failed_stop_during_handover_still_blocks_new_software_motion(self):
        self.dispatcher.apply(Motion(2, 3, 8, 1))
        self.clients["a"].pan_tilt_stop = lambda: (_ for _ in ()).throw(OSError("send failed"))
        with self.assertRaises(OSError):
            self.dispatcher.handover()
        self.assertEqual(self.dispatcher.authority, "external")
        self.assertFalse(self.dispatcher.apply(Motion(2, 3, 8, 1)))


class TestHttpApi(unittest.TestCase):
    def test_local_api_auth_selection_move_stop_and_handover(self):
        clients = {}

        def factory(camera):
            clients[camera.id] = FakeClient(camera)
            return clients[camera.id]

        dispatcher = CameraCommandDispatcher(ViscaRouter(client_factory=factory))
        dispatcher.set_cameras([Camera("a", "A", "127.0.0.1")])
        server = HttpApiServer(dispatcher, port=0, token="test-secret")
        server.start()

        def call(method, path, body=None, token="test-secret"):
            payload = json.dumps(body).encode() if body is not None else None
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            if payload is not None:
                headers["Content-Type"] = "application/json"
            req = url_request.Request(
                f"http://127.0.0.1:{server.port}{path}",
                data=payload, headers=headers, method=method,
            )
            with url_request.urlopen(req, timeout=2) as response:
                return json.load(response)

        try:
            with self.assertRaises(url_error.HTTPError) as unauthorized:
                call("GET", "/api/v1/status", token="")
            self.assertEqual(unauthorized.exception.code, 401)
            self.assertEqual(call("GET", "/api/v1/status")["authority"], "software")
            call("POST", "/api/v1/cameras/select", {"camera_id": "a"})
            call("POST", "/api/v1/cameras/a/move", {
                "pan": 0.5, "tilt": 0, "zoom": 0, "duration_ms": 300,
            })
            self.assertTrue(dispatcher.is_moving("a"))
            call("POST", "/api/v1/cameras/a/stop")
            self.assertFalse(dispatcher.is_moving("a"))
            call("PUT", "/api/v1/control-authority", {"authority": "external"})
            with self.assertRaises(url_error.HTTPError) as blocked:
                call("POST", "/api/v1/cameras/a/move", {"pan": 1})
            self.assertEqual(blocked.exception.code, 409)
            call("PUT", "/api/v1/control-authority", {"authority": "software"})
            self.assertEqual(call("GET", "/api/v1/control-authority")["authority"], "software")
            with self.assertRaises(url_error.HTTPError) as invalid:
                call("POST", "/api/v1/cameras/a/move", {"pan": 1, "duration_ms": 3000})
            self.assertEqual(invalid.exception.code, 400)
        finally:
            server.stop()

    def test_lan_api_requires_token(self):
        with self.assertRaises(ValueError):
            HttpApiServer(CameraCommandDispatcher(), host="0.0.0.0", port=0)
        with self.assertRaises(ValueError):
            HttpApiServer(CameraCommandDispatcher(), host="0.0.0.0", port=0, token="short")


class FakeSocket:
    packets = []

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def settimeout(self, timeout):
        pass

    def sendto(self, packet, address):
        self.packets.append((packet, address))

    def recvfrom(self, size):
        return bytes([1, 0x11, 0, 4, 0, 0, 0, 2, 0x90, 0x50, 0x02, 0xff]), ("127.0.0.1", 52381)


class TestTransport(unittest.TestCase):
    def test_inquiry_uses_visca_inquiry_header_and_increasing_sequence(self):
        FakeSocket.packets = []
        with patch("hs_pose.visca_over_ip.socket.socket", return_value=FakeSocket()):
            client = ViscaOverIpClient("127.0.0.1")
            client.pan_left()
            self.assertTrue(client.inquiry_power())
        self.assertEqual(FakeSocket.packets[0][0][:2], bytes([1, 0]))
        self.assertEqual(FakeSocket.packets[1][0][:2], bytes([1, 0x10]))
        self.assertEqual(FakeSocket.packets[0][0][4:8], bytes([0, 0, 0, 1]))
        self.assertEqual(FakeSocket.packets[1][0][4:8], bytes([0, 0, 0, 2]))

    def test_lens_packets_and_full_wide(self):
        FakeSocket.packets = []
        with patch("hs_pose.visca_over_ip.socket.socket", return_value=FakeSocket()):
            client = ViscaOverIpClient("127.0.0.1")
            client.autofocus_off()
            client.exposure_manual()
            client.iris_open()
            client.focus_near()
            client.focus_stop()
            client.zoom_wide()
        payloads = [packet[8:] for packet, _address in FakeSocket.packets]
        self.assertEqual(payloads, [
            bytes.fromhex(text) for text in (
                "81 01 04 38 03 FF", "81 01 04 39 03 FF", "81 01 04 0B 02 FF",
                "81 01 04 08 03 FF", "81 01 04 08 00 FF", "81 01 04 47 00 00 00 00 FF",
            )
        ])

    def test_exposure_mode_inquiry_decodes_iris_control_modes(self):
        client = ViscaOverIpClient("127.0.0.1")
        for code, expected in (
            (0x00, "Full Auto"), (0x03, "Manual"),
            (0x0A, "Shutter Priority"), (0x0B, "Iris Priority"),
            (0x0D, "Bright"), (0x7F, None),
        ):
            with self.subTest(code=code), patch.object(
                client, "_send_inquiry", return_value=bytes([0x90, 0x50, code, 0xFF])
            ) as inquiry:
                self.assertEqual(client.inquiry_exposure_mode(), expected)
                inquiry.assert_called_once_with(bytes.fromhex("81 09 04 39 FF"))


class TestPreviewWorker(unittest.TestCase):
    def test_d3d11_open_failure_falls_back_to_software(self):
        captures = []

        class FakeCapture:
            def __init__(self, opened):
                self.opened = opened
                self.released = False

            def isOpened(self):
                return self.opened

            def release(self):
                self.released = True

        def open_capture(_url, _backend, params):
            capture = FakeCapture(opened=len(captures) > 0)
            captures.append((capture, params))
            return capture

        fake_cv2 = SimpleNamespace(
            CAP_FFMPEG=1900, CAP_PROP_OPEN_TIMEOUT_MSEC=1,
            CAP_PROP_READ_TIMEOUT_MSEC=2, CAP_PROP_HW_ACCELERATION=3,
            VIDEO_ACCELERATION_D3D11=4, VideoCapture=open_capture,
        )
        fake_os = SimpleNamespace(name="nt", environ={})
        with patch("hs_pose.preview_worker.os", fake_os):
            worker = PreviewWorker("rtsp://example.test/live", 1)
            self.assertEqual(worker.decode_mode, "gstreamer")
            worker.set_decode_mode("auto")
            capture = worker._open_capture(fake_cv2)

        self.assertIs(capture, captures[1][0])
        self.assertTrue(captures[0][0].released)
        self.assertEqual(captures[0][1][-2:], [3, 4])
        self.assertNotIn(3, captures[1][1])
        self.assertEqual(worker.decode_backend, "CPU")
        self.assertIn("rtsp_transport;tcp", fake_os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"])

        cpu_worker = PreviewWorker("rtsp://example.test/live", 2)
        cpu_worker.set_decode_mode("cpu")
        with patch("hs_pose.preview_worker.os", fake_os):
            self.assertTrue(cpu_worker._open_capture(fake_cv2).isOpened())
        self.assertNotIn(fake_cv2.CAP_PROP_HW_ACCELERATION, captures[-1][1])
        self.assertEqual(cpu_worker.decode_backend, "CPU")

        gst_worker = PreviewWorker("rtsp://example.test/live", 3)
        gst_worker.set_decode_mode("gstreamer")
        with patch("hs_pose.preview_worker.os", fake_os), \
                patch.dict("sys.modules", {"hs_pose.gstreamer": None}):
            self.assertTrue(gst_worker._open_capture(fake_cv2).isOpened())
        self.assertEqual(gst_worker.decode_mode, "cpu")
        self.assertEqual(gst_worker.decode_backend, "CPU")
        self.assertNotIn(fake_cv2.CAP_PROP_HW_ACCELERATION, captures[-1][1])

        retry_worker = PreviewWorker("rtsp://example.test/live", 4)
        retry_worker.set_decode_mode("gstreamer")
        capture_count = len(captures)

        def stream_unavailable(_url):
            raise RuntimeError("RTSP stream is temporarily unavailable")

        fake_gst = SimpleNamespace(GstPreviewCapture=stream_unavailable)
        with patch("hs_pose.preview_worker.os", fake_os), \
                patch.dict("sys.modules", {"hs_pose.gstreamer": fake_gst}):
            with self.assertRaisesRegex(RuntimeError, "temporarily unavailable"):
                retry_worker._open_capture(fake_cv2)
        self.assertEqual(retry_worker.decode_mode, "gstreamer")
        self.assertEqual(len(captures), capture_count)

    def test_latest_frame_buffer_can_publish_faster_than_15_fps(self):
        frame = np.zeros((24, 32, 3), dtype=np.uint8)

        class FastCapture:
            def isOpened(self):
                return True

            def read(self):
                time.sleep(0.005)
                return True, frame

            def release(self):
                pass

        worker = PreviewWorker("rtsp://127.0.0.1/test", 1, capture_factory=lambda _: FastCapture())
        worker.start()
        time.sleep(0.8)
        worker.stop()
        worker.join(2.0)
        self.assertFalse(worker.is_alive())
        self.assertGreater(worker.published_frames, 18)
        self.assertIsNotNone(worker.frame_buffer.get_latest())

    def test_ai_feed_is_small_and_rate_limited_without_slowing_preview(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        class FastCapture:
            def isOpened(self):
                return True

            def read(self):
                time.sleep(0.005)
                return True, frame

            def release(self):
                pass

        worker = PreviewWorker("rtsp://127.0.0.1/test", 1, capture_factory=lambda _: FastCapture())
        worker.set_analysis_enabled(True)
        worker.start()
        try:
            time.sleep(0.65)
            latest = worker.analysis_frame_buffer.get_latest()
        finally:
            worker.stop()
            worker.join(2.0)

        self.assertIsNotNone(latest)
        self.assertEqual(latest[0].shape, (360, 480, 3))
        self.assertGreater(worker.published_frames, worker.analysis_published_frames * 3)
        self.assertGreaterEqual(worker.analysis_published_frames, 3)
        self.assertLessEqual(worker.analysis_published_frames, 11)


class TestProfileAndUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_demo_previews_and_clients_work_without_camera_network(self):
        profile = demo_profile()
        states = {camera.host: DemoCameraState(number) for number, camera in enumerate(profile.cameras, 1)}
        client_factory = lambda camera: DemoViscaClient(camera, states[camera.host])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            joystick = FakeJoystick()
            joystick.devices = []
            window = ViscaControlWindow(
                path, joystick, ViscaRouter(client_factory=client_factory),
                preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
                status_client_factory=client_factory,
            )
            self.assertEqual(len(window._preview_tokens_by_camera), 4)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                self.app.processEvents()
                window._draw_preview_frame()
                if all(worker.published_frames for worker in window._preview_workers.values()):
                    break
                time.sleep(0.01)
            self.assertTrue(all(worker.published_frames for worker in window._preview_workers.values()))
            client_factory(profile.cameras[0]).pan_tilt(24, 1, 2, 3)
            time.sleep(0.08)
            self.assertGreater(states[profile.cameras[0].host].snapshot()[0], 0)
            window.close()

    def test_ai_feed_only_copies_selected_or_tracked_cameras(self):
        profile = demo_profile()
        profile.cameras = profile.cameras[:2]
        states = {camera.host: DemoCameraState(number) for number, camera in enumerate(profile.cameras, 1)}

        class RecordingPreviewWorker(DemoPreviewWorker):
            decode_mode = "auto"

            def __init__(self, url, token, states):
                super().__init__(url, token, states)
                self.mode_changes = []

            def set_decode_mode(self, mode):
                self.decode_mode = mode
                self.mode_changes.append(mode)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            window = ViscaControlWindow(
                path, FakeJoystick(),
                ViscaRouter(client_factory=lambda camera: DemoViscaClient(camera, states[camera.host])),
                preview_factory=lambda url, token: RecordingPreviewWorker(url, token, states),
                tracking_model_factory=lambda: DemoPoseModel(
                    states, {camera.id: camera.host for camera in profile.cameras}
                ),
            )
            try:
                workers = {
                    camera.id: window._preview_workers[window._preview_tokens_by_camera[camera.id]]
                    for camera in profile.cameras
                }
                self.assertTrue(all(worker.decode_mode == "gstreamer" for worker in workers.values()))
                self.assertTrue(all(worker.mode_changes == ["gstreamer"] for worker in workers.values()))

                window.ai_action.setChecked(True)
                self.assertTrue(workers[profile.cameras[0].id]._analysis_enabled)
                self.assertFalse(workers[profile.cameras[1].id]._analysis_enabled)
                self.assertTrue(all(worker.decode_mode == "gstreamer" for worker in workers.values()))
                self.assertTrue(all(worker.mode_changes == ["gstreamer"] for worker in workers.values()))

                window._select_camera_by_id(profile.cameras[1].id)
                self.assertFalse(workers[profile.cameras[0].id]._analysis_enabled)
                self.assertTrue(workers[profile.cameras[1].id]._analysis_enabled)

                tracking = window.tracking.snapshot()
                tracking["cameras"][profile.cameras[0].id]["target_id"] = 1
                window._sync_analysis_sources(tracking)
                self.assertTrue(workers[profile.cameras[0].id]._analysis_enabled)
                self.assertTrue(workers[profile.cameras[1].id]._analysis_enabled)
                window.ai_action.setChecked(False)
                self.assertTrue(all(worker.decode_mode == "gstreamer" for worker in workers.values()))
                self.assertTrue(all(worker.mode_changes == ["gstreamer"] for worker in workers.values()))
            finally:
                window.close()

    def test_glitch_marker_saves_recent_frames_and_log(self):
        profile = demo_profile()
        states = {camera.host: DemoCameraState(number) for number, camera in enumerate(profile.cameras, 1)}
        client_factory = lambda camera: DemoViscaClient(camera, states[camera.host])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            joystick = FakeJoystick()
            joystick.devices = []
            window = ViscaControlWindow(
                path, joystick, ViscaRouter(client_factory=client_factory),
                preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
                status_client_factory=client_factory,
            )
            try:
                window.show()
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    window._draw_preview_frame()
                    if window._preview_recent_frames.get(profile.cameras[0].id):
                        break
                    time.sleep(0.01)
                self.assertTrue(window._preview_recent_frames.get(profile.cameras[0].id))
                window._mark_preview_glitch()
                log_text = window.preview_diagnostics.path.read_text(encoding="utf-8")
                events = [json.loads(line) for line in log_text.splitlines()]
                self.assertIn("glitch_mark", [event["event"] for event in events])
                self.assertTrue(any(event["event"] == "glitch_camera" and event["images"] for event in events))
                self.assertTrue(list(window.preview_diagnostics.image_dir.glob("*.jpg")))
            finally:
                window.close()

    def test_profile_round_trip_and_invalid_camera_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            profile = ControllerProfile(
                cameras=[Camera("a", "Stage left", "127.0.0.1")],
                selected_camera_id="a",
                mapping=JoystickMapping(zoom_axis=2, preview_glitch_button=7),
                api_enabled=True, api_host="0.0.0.0", api_port=9000, api_token="test-token",
            )
            save_profile(profile, path)
            loaded = load_profile(path)
            self.assertEqual(loaded.cameras, profile.cameras)
            self.assertEqual(loaded.mapping.zoom_axis, 2)
            self.assertEqual(
                (loaded.api_enabled, loaded.api_host, loaded.api_port, loaded.api_token),
                (True, "0.0.0.0", 9000, "test-token"),
            )
            data = json.loads(path.read_text())
            data["cameras"].append({"id": "bad", "name": "Bad", "host": "not an IP"})
            path.write_text(json.dumps(data))
            self.assertEqual(len(load_profile(path).cameras), 1)

    def test_existing_farmstick_profile_receives_new_drive_bindings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(
                mapping=farmstick_mapping(), farmstick_controls_configured=True
            ), path)
            data = json.loads(path.read_text())
            del data["mapping"]["iris_close_drive_button"]
            del data["mapping"]["focus_far_drive_button"]
            data["mapping"]["iris_open_drive_button"] = -1
            path.write_text(json.dumps(data))
            mapping = load_profile(path).mapping
            self.assertEqual(mapping.iris_close_drive_button, 26)
            self.assertEqual(mapping.focus_far_drive_button, 29)
            self.assertEqual(mapping.iris_open_drive_button, -1)

    def test_new_camera_suggests_rtsp_url_but_preserves_custom_path(self):
        dialog = CameraDialog(None)
        dialog.host_input.setText("192.168.1.100")
        self.assertEqual(dialog.rtsp_input.text(), "rtsp://192.168.1.100:554/live/av0")
        dialog.rtsp_input.setText("rtsp://192.168.1.100:8554/stream1")
        dialog.host_input.setText("192.168.1.101")
        self.assertEqual(dialog.rtsp_input.text(), "rtsp://192.168.1.100:8554/stream1")
        dialog.close()

    def test_farmstick_device_gets_ministick_and_z_axis_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(), path)
            joystick = FakeJoystick()
            joystick.devices = [JoystickDevice(0, "SimTask FarmStick X Right", "farmstick", 8, 39)]
            window = ViscaControlWindow(path, joystick, ViscaRouter())
            self.assertEqual(window.profile.mapping.zoom_axis, 4)
            self.assertTrue(window.profile.mapping.invert_zoom)
            self.assertEqual(window.profile.mapping.speed_axis, 2)
            self.assertEqual(window.profile.mapping.autofocus_toggle_button, 18)
            window.close()

    def test_farmstick_preset_preserves_existing_custom_bindings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(
                mapping=JoystickMapping(zoom_axis=3, invert_zoom=False, home_button=9)
            ), path)
            joystick = FakeJoystick()
            joystick.devices = [JoystickDevice(0, "SimTask FarmStick X Right", "farmstick", 8, 39)]
            window = ViscaControlWindow(path, joystick, ViscaRouter())
            self.assertEqual(window.profile.mapping.zoom_axis, 3)
            self.assertFalse(window.profile.mapping.invert_zoom)
            self.assertEqual(window.profile.mapping.home_button, 9)
            self.assertEqual(window.profile.mapping.wheel_confirm_button, 24)
            window.close()

    def test_four_slots_and_lens_badges_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            cameras = [Camera(str(i), f"Camera {i}", f"127.0.0.{i}") for i in range(1, 5)]
            save_profile(ControllerProfile(cameras=cameras, selected_camera_id="1"), path)
            window = ViscaControlWindow(
                path, FakeJoystick(), ViscaRouter(client_factory=FakeClient)
            )
            self.assertEqual([tile.camera_id for tile in window.preview_tiles], ["1", "2", "3", "4"])
            self.assertFalse(window.add_button.isEnabled())
            token = window._focus_tokens["3"]
            window._on_focus_status("3", token, "Manual")
            self.assertEqual(window._preview_tiles_by_camera["3"].af_label.text(), "AF OFF")
            window._on_focus_status("3", token - 1, "Auto")
            self.assertEqual(window._preview_tiles_by_camera["3"].af_label.text(), "AF OFF")
            window._on_exposure_status("3", token, "Iris Priority")
            self.assertEqual(window._preview_tiles_by_camera["3"].iris_label.text(), "IRIS MANUAL")
            window._on_exposure_status("3", token - 1, "Full Auto")
            self.assertEqual(window._preview_tiles_by_camera["3"].iris_label.text(), "IRIS MANUAL")
            window._on_exposure_status("4", window._focus_tokens["4"], "Shutter Priority")
            self.assertEqual(window._preview_tiles_by_camera["4"].iris_label.text(), "IRIS AUTO")
            window._on_exposure_status("2", window._focus_tokens["2"], "Bright")
            self.assertEqual(window._preview_tiles_by_camera["2"].iris_label.text(), "IRIS ?")
            window._select_row(3)
            self.assertEqual(window.router.selected_id, "4")
            self.assertIn("ACTIVE", window._preview_tiles_by_camera["4"].title_button.text())
            window.close()

    def test_view_toggles_hide_panels_and_empty_tiles_and_persist(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(
                cameras=[Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2")],
                selected_camera_id="a",
            ), path)
            window = ViscaControlWindow(
                path, FakeJoystick(), ViscaRouter(client_factory=FakeClient)
            )
            window.show()
            self.app.processEvents()
            self.assertTrue(window.preview_tiles[2].isHidden())
            self.assertTrue(window.preview_tiles[3].isHidden())
            preview_height = window.preview_group.height()
            window.controls_action.setChecked(False)
            self.app.processEvents()
            self.assertTrue(window.controls_scroll.isHidden())
            self.assertGreater(window.preview_group.height(), preview_height)
            preview_width = window.preview_group.width()
            window.sidebar_action.setChecked(False)
            self.app.processEvents()
            self.assertTrue(window.camera_group.isHidden())
            self.assertGreater(window.preview_group.width(), preview_width)
            self.assertIn("Active: A", window.active_camera_label.text())
            window.preview_tiles[1]._emit_selected()
            self.assertEqual(window.router.selected_id, "b")
            self.assertIn("Active: B", window.active_camera_label.text())
            window.empty_cameras_action.setChecked(True)
            self.app.processEvents()
            self.assertFalse(window.preview_tiles[2].isHidden())
            self.assertFalse(window.preview_tiles[3].isHidden())
            self.assertEqual(window.preview_grid.count(), 4)
            window.close()
            saved = load_profile(path)
            self.assertFalse(saved.show_controls)
            self.assertFalse(saved.show_sidebar)
            self.assertTrue(saved.show_empty_cameras)

    def test_mapping_dialog_learns_axes_and_buttons_and_keeps_invert(self):
        dialog = ControllerMapDialog(JoystickMapping())
        dialog.set_device("Test joystick")
        dialog.receive_input(([0.0, 0.0, 0.0], [False] * 4))
        dialog._start_learn("zoom_axis", "axis")
        dialog.receive_input(([0.0, 0.0, -0.75], [False] * 4))
        dialog.receive_input(([0.0, 0.0, -0.8], [False] * 4))
        self.assertEqual(dialog._axis_widgets["zoom_axis"][0].value(), 2)
        self.assertTrue(dialog._axis_widgets["zoom_axis"][1].isChecked())
        dialog._start_learn("home_button", "button")
        dialog.receive_input(([0.0] * 3, [False, True, False, False]))
        self.assertEqual(dialog._button_widgets["home_button"].value(), 1)
        dialog._save()
        self.assertEqual(dialog.mapping_result.zoom_axis, 2)
        self.assertTrue(dialog.mapping_result.invert_zoom)
        self.assertEqual(dialog.mapping_result.home_button, 1)
        dialog.close()

    def test_settings_panel_saves_five_buttons_shortcuts_tracking_and_display(self):
        dialog = ControlSettingsDialog(
            farmstick_mapping(), TrackingSettings(),
            {"show_sidebar": True, "show_controls": True,
             "show_empty_cameras": False},
        )
        try:
            self.assertEqual(dialog.page_list.count(), 10)
            self.assertEqual(dialog._button_slots["wheel_previous"][0].value(), 32)
            self.assertEqual(dialog._button_slots["wheel_previous"][1].value(), 38)
            for slot, number in enumerate((3, 5, 7, 9, 11)):
                dialog._button_slots["pan_right"][slot].setValue(number)
            dialog.receive_input(([0.0] * 5, [False] * 40))
            dialog._start_learn("home", "button", 1)
            pressed = [False] * 40
            pressed[11] = True
            dialog.receive_input(([0.0] * 5, pressed))
            self.assertEqual(dialog._button_slots["home"][1].value(), 12)
            dialog._shortcut_widgets["home"].setKeySequence(QtGui.QKeySequence("Ctrl+H"))
            dialog.use_face.setChecked(True)
            dialog.anchor_mode.setCurrentIndex(dialog.anchor_mode.findData("head"))
            dialog.sensitivity.setValue(74)
            dialog.show_skeleton.setChecked(True)
            dialog.show_sidebar.setChecked(False)
            dialog._save()
            self.assertEqual(dialog.mapping_result.buttons_for("pan_right"), (2, 4, 6, 8, 10))
            self.assertEqual(dialog.mapping_result.buttons_for("wheel_previous"), (31, 37))
            self.assertEqual(dialog.mapping_result.buttons_for("home"), (20, 11))
            self.assertEqual(dialog.mapping_result.shortcut_for("home"), "Ctrl+H")
            self.assertTrue(dialog.tracking_result.use_face)
            self.assertEqual(dialog.tracking_result.anchor_mode, "head")
            self.assertEqual(dialog.tracking_result.sensitivity, 74)
            self.assertTrue(dialog.tracking_result.show_skeleton)
            self.assertFalse(dialog.view_result["show_sidebar"])
        finally:
            dialog.close()

    def test_joystick_motion_pauses_and_neutral_resumes_selected_person(self):
        profile = demo_profile()
        states = {camera.host: DemoCameraState(number) for number, camera in enumerate(profile.cameras, 1)}
        clients = lambda camera: DemoViscaClient(camera, states[camera.host])

        class FixedModel:
            def detect(self, _frame, _camera_id):
                return [(0.35, 0.25, 0.55, 0.75, 0.9)]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            window = ViscaControlWindow(
                path, FakeJoystick(), ViscaRouter(client_factory=clients),
                preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
                status_client_factory=clients, tracking_model_factory=FixedModel,
            )
            try:
                window.ai_action.setChecked(True)
                camera_id = profile.cameras[0].id
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    snapshot = window.tracking.snapshot(camera_id)
                    if snapshot["model_status"] == "ready" and snapshot["cameras"][camera_id]["candidates"]:
                        break
                    time.sleep(0.01)
                window._cycle_target(1)
                window._confirm_target()
                self.assertEqual(window.tracking.snapshot(camera_id)["cameras"][camera_id]["target_id"], 1)
                window._takeover_pending = False
                window._apply_inputs([0.8, 0.0], [False] * 8, connected=True)
                state = window.tracking.snapshot(camera_id)["cameras"][camera_id]
                self.assertEqual(state["target_id"], 1)
                self.assertTrue(state["manual_paused"])
                self.assertEqual(window.router.owner(camera_id), "joystick")
                window._apply_inputs([0.0, 0.0], [False] * 8, connected=True)
                time.sleep(0.27)
                window._apply_inputs([0.0, 0.0], [False] * 8, connected=True)
                state = window.tracking.snapshot(camera_id)["cameras"][camera_id]
                self.assertEqual(state["target_id"], 1)
                self.assertFalse(state["manual_paused"])
                self.assertEqual(state["status"], "tracking")
            finally:
                window.close()

    def test_keyboard_movement_pauses_and_resumes_tracking(self):
        profile = demo_profile()
        profile.cameras = profile.cameras[:1]
        profile.mapping = JoystickMapping(keyboard_shortcuts={"pan_right": "R"})
        states = {camera.host: DemoCameraState(1) for camera in profile.cameras}
        clients = lambda camera: DemoViscaClient(camera, states[camera.host])

        class FixedModel:
            def detect(self, _frame, _camera_id):
                return [(0.35, 0.25, 0.55, 0.75, 0.9)]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.json"
            save_profile(profile, path)
            window = ViscaControlWindow(
                path, FakeJoystick(), ViscaRouter(client_factory=clients),
                preview_factory=lambda url, token: DemoPreviewWorker(url, token, states),
                status_client_factory=clients, tracking_model_factory=FixedModel,
            )
            try:
                window.show()
                window.activateWindow()
                window.ai_action.setChecked(True)
                camera_id = profile.cameras[0].id
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    snapshot = window.tracking.snapshot(camera_id)
                    if snapshot["model_status"] == "ready" and snapshot["cameras"][camera_id]["candidates"]:
                        break
                    time.sleep(0.01)
                window._cycle_target(1)
                window._confirm_target()
                QtTest.QTest.keyPress(window, QtCore.Qt.Key_R)
                self.app.processEvents()
                state = window.tracking.snapshot(camera_id)["cameras"][camera_id]
                self.assertTrue(state["manual_paused"])
                self.assertEqual(state["target_id"], 1)
                QtTest.QTest.keyRelease(window, QtCore.Qt.Key_R)
                deadline = time.monotonic() + 1
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    state = window.tracking.snapshot(camera_id)["cameras"][camera_id]
                    if state["status"] == "tracking":
                        break
                    time.sleep(0.01)
                self.assertEqual(state["status"], "tracking")
                self.assertEqual(state["target_id"], 1)
            finally:
                window.close()

    def test_window_switch_latches_motion_and_gentle_joystick_takes_over(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(
                ControllerProfile(
                    cameras=[Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2")],
                    selected_camera_id="a",
                ),
                path,
            )
            clients = {}

            def factory(camera):
                clients[camera.id] = FakeClient(camera)
                return clients[camera.id]

            joystick = FakeJoystick()
            window = ViscaControlWindow(path, joystick, ViscaRouter(client_factory=factory))
            joystick.reading = ([0.0, 0.0], [False] * 8)
            window._poll()  # Establish a joystick baseline.
            joystick.reading = ([1.0, 0.0], [False] * 8)
            window._poll()
            self.assertIn(("pan_tilt", 8, 1, 2, 3), clients["a"].commands)
            a_commands = len(clients["a"].commands)
            window.camera_list.setCurrentRow(1)
            self.assertEqual(len(clients["a"].commands), a_commands)
            self.assertTrue(window.router.is_moving("a"))
            window._poll()  # A stationary deflected stick leaves both cameras unchanged.
            self.assertNotIn("b", clients)
            joystick.reading = ([0.9, 0.0], [False] * 8)
            window._poll()
            self.assertTrue(window.router.is_moving("a"))
            self.assertIn(("pan_tilt", 7, 1, 2, 3), clients["b"].commands)
            b_commands = len(clients["b"].commands)
            window.camera_list.setCurrentRow(0)
            self.assertEqual(len(clients["b"].commands), b_commands)
            window._poll()
            self.assertEqual(len(clients["a"].commands), a_commands)
            joystick.reading = ([0.8, 0.0], [False] * 8)
            window._poll()
            self.assertIn(("pan_tilt", 6, 1, 2, 3), clients["a"].commands[a_commands:])
            self.assertTrue(window.router.is_moving("b"))
            window._refresh_motion_state()
            self.assertTrue(window._preview_tiles_by_camera["b"].preview_widget._moving)
            window.camera_list.setCurrentRow(1)
            joystick.reading = ([0.2, 0.0], [False] * 8)
            window._poll()  # This nudge takes over B and reduces its speed.
            self.assertTrue(window.router.is_moving("b"))
            window.camera_list.setCurrentRow(0)
            joystick.reading = ([0.0, 0.0], [False] * 8)
            window._poll()  # Moving to neutral takes over A and stops it.
            self.assertFalse(window.router.is_moving("a"))
            self.assertTrue(window.router.is_moving("b"))
            window.camera_list.setCurrentRow(1)
            joystick.reading = ([0.1, 0.0], [False] * 8)
            window._poll()  # A gentle nudge within the deadzone stops B.
            self.assertFalse(window.router.is_moving("b"))
            window._stop_all_now()
            self.assertFalse(window.router.is_moving("a"))
            self.assertFalse(window.router.is_moving("b"))
            window.close()

    def test_joystick_stop_bindings_target_current_slots_and_all(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            cameras = [Camera(str(i), f"Camera {i}", f"127.0.0.{i}") for i in range(1, 5)]
            mapping = JoystickMapping(
                stop_button=8, stop_1_button=9, stop_2_button=10,
                stop_3_button=11, stop_4_button=12, stop_all_button=13,
            )
            save_profile(ControllerProfile(
                cameras=cameras, selected_camera_id="1", mapping=mapping,
            ), path)
            joystick = FakeJoystick()
            joystick.devices = [JoystickDevice(0, "Test joystick", "test-guid", 2, 14)]
            joystick.reading = ([0.0, 0.0], [False] * 14)
            window = ViscaControlWindow(
                path, joystick, ViscaRouter(client_factory=FakeClient)
            )
            window._poll()
            for slot in range(4):
                window.camera_list.setCurrentRow(slot)
                window.router.apply(Motion(2, 3, 8, 1))
            self.assertTrue(all(window.router.is_moving(str(i)) for i in range(1, 5)))

            def tap(index):
                buttons = [False] * 14
                buttons[index] = True
                joystick.reading = ([0.0, 0.0], buttons)
                window._poll()
                joystick.reading = ([0.0, 0.0], [False] * 14)
                window._poll()

            for slot in range(4):
                tap(9 + slot)
                self.assertFalse(window.router.is_moving(str(slot + 1)))
                self.assertTrue(all(
                    window.router.is_moving(str(other)) for other in range(slot + 2, 5)
                ))
                self.assertEqual(window.router.selected_id, "4")
            window.camera_list.setCurrentRow(0)
            window.router.apply(Motion(2, 3, 8, 1))
            window.camera_list.setCurrentRow(1)
            window.router.apply(Motion(2, 3, 8, 1))
            tap(8)
            self.assertTrue(window.router.is_moving("1"))
            self.assertFalse(window.router.is_moving("2"))
            tap(13)
            self.assertFalse(window.router.is_moving("1"))
            self.assertFalse(window.router.is_moving("2"))
            self.assertEqual(load_profile(path).mapping.stop_all_button, 13)
            window.close()

    def test_joystick_camera_button_changes_selection_once_per_press(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(
                ControllerProfile(
                    cameras=[Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2")],
                    selected_camera_id="a",
                ),
                path,
            )
            joystick = FakeJoystick()
            window = ViscaControlWindow(
                path, joystick, ViscaRouter(client_factory=lambda camera: FakeClient(camera))
            )
            window._poll()
            buttons = [False] * 8
            buttons[7] = True
            joystick.reading = ([0.0, 0.0], buttons)
            window._poll()
            self.assertEqual(window.router.selected_id, "b")
            window._poll()
            self.assertEqual(window.router.selected_id, "b")
            joystick.reading = ([0.0, 0.0], [False] * 8)
            window._poll()
            joystick.reading = ([0.0, 0.0], buttons)
            window._poll()
            self.assertEqual(window.router.selected_id, "a")
            window.close()

    def test_farmstick_wheel_queues_in_both_modes_and_click_confirms(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(
                cameras=[Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2")],
                selected_camera_id="a", mapping=farmstick_mapping(),
                farmstick_controls_configured=True,
            ), path)
            joystick = FakeJoystick()
            joystick.devices = [JoystickDevice(0, "SimTask FarmStick X Right", "farmstick", 5, 39)]
            joystick.reading = ([0.0] * 5, [False] * 39)
            window = ViscaControlWindow(path, joystick, ViscaRouter(client_factory=FakeClient))
            window._poll()

            def tap(index):
                buttons = [False] * 39
                buttons[index] = True
                joystick.reading = ([0.0] * 5, buttons)
                window._poll()
                joystick.reading = ([0.0] * 5, [False] * 39)
                window._poll()

            tap(32)  # Drive mode wheel down
            self.assertEqual(window.router.selected_id, "a")
            self.assertEqual(window._pending_camera_id, "b")
            self.assertIn("NEXT", window._preview_tiles_by_camera["b"].title_button.text())
            tap(24)  # Press wheel inward
            self.assertEqual(window.router.selected_id, "b")
            tap(37)  # Work mode wheel up
            self.assertEqual(window._pending_camera_id, "a")
            self.assertEqual(window.router.selected_id, "b")
            tap(24)
            self.assertEqual(window.router.selected_id, "a")
            window.close()

    def test_farmstick_lens_buttons_and_mapping_window_suspends_control(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(
                cameras=[Camera("a", "A", "127.0.0.1")], selected_camera_id="a",
                mapping=farmstick_mapping(), farmstick_controls_configured=True,
            ), path)
            clients = {}
            def factory(camera):
                clients[camera.id] = FakeClient(camera)
                return clients[camera.id]
            joystick = FakeJoystick()
            joystick.devices = [JoystickDevice(0, "SimTask FarmStick X Right", "farmstick", 5, 39)]
            joystick.reading = ([0.0] * 5, [False] * 39)
            window = ViscaControlWindow(path, joystick, ViscaRouter(client_factory=factory))
            window._poll()

            def tap(index):
                buttons = [False] * 39
                buttons[index] = True
                joystick.reading = ([0.0] * 5, buttons)
                window._poll()
                joystick.reading = ([0.0] * 5, [False] * 39)
                window._poll()

            tap(18)
            self.assertEqual(clients["a"].af_mode, "Manual")
            self.assertEqual(window._preview_tiles_by_camera["a"].af_label.text(), "AF OFF")
            tap(18)
            self.assertEqual(clients["a"].af_mode, "Auto")
            tap(33)
            self.assertEqual(clients["a"].commands[-3:], [
                ("autofocus_off",), ("exposure_manual",), ("iris_close",)
            ])
            self.assertEqual(window._preview_tiles_by_camera["a"].iris_label.text(), "IRIS MANUAL")
            tap(27)  # Same iris rocker in Drive mode.
            self.assertEqual(clients["a"].commands[-3:], [
                ("autofocus_off",), ("exposure_manual",), ("iris_open",)
            ])
            window.exposure_auto_button.click()
            self.assertEqual(window._preview_tiles_by_camera["a"].iris_label.text(), "IRIS AUTO")
            buttons = [False] * 39
            buttons[35] = True
            joystick.reading = ([0.0] * 5, buttons)
            window._poll()
            self.assertEqual(clients["a"].commands[-2:], [("autofocus_off",), ("focus_near",)])
            joystick.reading = ([0.0] * 5, [False] * 39)
            window._poll()
            self.assertEqual(clients["a"].commands[-1], ("focus_stop",))
            buttons = [False] * 39
            buttons[29] = True  # Same focus rocker in Drive mode.
            joystick.reading = ([0.0] * 5, buttons)
            window._poll()
            self.assertEqual(clients["a"].commands[-2:], [("autofocus_off",), ("focus_far",)])
            joystick.reading = ([0.0] * 5, [False] * 39)
            window._poll()
            self.assertEqual(clients["a"].commands[-1], ("focus_stop",))
            tap(25)
            self.assertIn(("zoom_wide",), clients["a"].commands)
            tap(20)
            self.assertIn(("home",), clients["a"].commands)

            window._open_mapping_dialog()
            home_count = clients["a"].commands.count(("home",))
            tap(20)
            self.assertEqual(clients["a"].commands.count(("home",)), home_count)
            window._mapping_dialog.reject()
            window.close()

    def test_manual_button_works_without_joystick_and_stops_on_release(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(
                ControllerProfile(cameras=[Camera("a", "A", "127.0.0.1")], selected_camera_id="a"),
                path,
            )
            clients = {}

            def factory(camera):
                clients[camera.id] = FakeClient(camera)
                return clients[camera.id]

            joystick = FakeJoystick()
            joystick.devices = []
            window = ViscaControlWindow(path, joystick, ViscaRouter(client_factory=factory))
            window._manual_pressed("left")
            self.assertIn(("pan_tilt", 8, 8, 1, 3), clients["a"].commands)
            window._manual_released("left")
            self.assertEqual(clients["a"].commands[-1], ("pan_stop",))
            window.close()

    def test_manual_button_release_after_switch_does_not_stop_new_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(
                cameras=[Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2")],
                selected_camera_id="a",
            ), path)
            clients = {}

            def factory(camera):
                clients[camera.id] = FakeClient(camera)
                return clients[camera.id]

            joystick = FakeJoystick()
            joystick.devices = []
            window = ViscaControlWindow(path, joystick, ViscaRouter(client_factory=factory))
            window._manual_pressed("left")
            self.assertTrue(window.router.is_moving("a"))
            window.camera_list.setCurrentRow(1)
            window.router.apply(Motion(2, 3, 8, 1))
            b_commands = len(clients["b"].commands)
            window._manual_released("left")
            self.assertEqual(len(clients["b"].commands), b_commands)
            self.assertTrue(window.router.is_moving("a"))
            self.assertTrue(window.router.is_moving("b"))
            window.close()

    def test_remote_selection_and_handover_sync_to_window_without_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(ControllerProfile(
                cameras=[Camera("a", "A", "127.0.0.1"), Camera("b", "B", "127.0.0.2")],
                selected_camera_id="a",
            ), path)
            joystick = FakeJoystick()
            joystick.devices = []
            window = ViscaControlWindow(
                path, joystick, ViscaRouter(client_factory=FakeClient)
            )
            window._manual_pressed("left")
            window.router.move_camera("b", Motion(2, 3, 8, 1))
            window._poll()
            self.assertIn("left", window._manual)
            self.assertEqual(window.camera_list.currentRow(), 0)
            window.router.select("b", source="api")
            window._poll()
            self.assertEqual(window.camera_list.currentRow(), 1)
            self.assertEqual(window.profile.selected_camera_id, "b")
            window.router.handover()
            window._poll()
            self.assertTrue(window.authority_action.isChecked())
            self.assertFalse(window.router.is_moving("a"))
            self.assertFalse(window.router.is_moving("b"))
            window.authority_action.trigger()
            self.assertEqual(window.router.authority, "software")
            window.close()

    def test_previews_stay_live_during_camera_selection(self):
        class FakeCapture:
            def __init__(self, color):
                self.frame = np.zeros((24, 32, 3), dtype=np.uint8)
                self.frame[:] = color

            def isOpened(self):
                return True

            def read(self):
                time.sleep(0.01)
                return True, self.frame

            def release(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cameras.json"
            save_profile(
                ControllerProfile(
                    cameras=[
                        Camera("a", "A", "127.0.0.1", rtsp_url="rtsp://127.0.0.1/a"),
                        Camera("b", "B", "127.0.0.2", rtsp_url="rtsp://127.0.0.2/b"),
                    ],
                    selected_camera_id="a",
                ),
                path,
            )

            def preview_factory(url, token):
                color = (0, 0, 255) if url.endswith("/a") else (0, 255, 0)
                return PreviewWorker(url, token, capture_factory=lambda _url: FakeCapture(color))

            window = ViscaControlWindow(
                path,
                FakeJoystick(),
                ViscaRouter(client_factory=lambda camera: FakeClient(camera)),
                preview_factory,
            )

            def wait_for_color(camera_id, expected):
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    self.app.processEvents()
                    window._draw_preview_frame()
                    image = window._preview_tiles_by_camera[camera_id].preview_widget._image
                    if not image.isNull() and image.pixelColor(0, 0) == expected:
                        return
                    time.sleep(0.01)
                self.fail(f"Camera {camera_id} did not appear in its preview")

            wait_for_color("a", QtGui.QColor(255, 0, 0))
            wait_for_color("b", QtGui.QColor(0, 255, 0))
            tokens_before = dict(window._preview_tokens_by_camera)
            self.assertIn("ACTIVE", window._preview_tiles_by_camera["a"].title_button.text())
            window.camera_list.setCurrentRow(1)
            self.assertEqual(tokens_before, window._preview_tokens_by_camera)
            self.assertIn("ACTIVE", window._preview_tiles_by_camera["b"].title_button.text())
            wait_for_color("a", QtGui.QColor(255, 0, 0))
            wait_for_color("b", QtGui.QColor(0, 255, 0))
            window.close()


if __name__ == "__main__":
    unittest.main()
