"""Camera profiles, joystick mapping, and motion routing for VISCA over IP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ipaddress
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Callable, Sequence
from urllib.parse import urlparse
from uuid import uuid4

from hs_pose.constants import BASE_DIR, DEFAULT_VISCA_PORT
from hs_pose.companion_integration import CompanionConfig
from hs_pose.visca_over_ip import ViscaOverIpClient


def default_profile_path() -> Path:
    """Keep a frozen app's settings and diagnostics in a writable location."""
    if getattr(sys, "frozen", False):
        app_data = os.environ.get("LOCALAPPDATA")
        root = Path(app_data) if app_data else Path.home() / "AppData" / "Local"
        return root / "HS-Pose" / "visca_cameras.json"
    return BASE_DIR / "visca_cameras.json"


PROFILE_PATH = default_profile_path()
PRESET_SLOTS = ("A", "B", "C", "D")
MAX_VISCA_PRESET = 100

LEGACY_BUTTON_FIELDS = {
    "wheel_previous": ("wheel_previous_drive_button", "wheel_previous_work_button"),
    "wheel_next": ("wheel_next_drive_button", "wheel_next_work_button"),
    "wheel_confirm": ("wheel_confirm_button",),
    "previous_camera": ("previous_button",),
    "next_camera": ("next_button",),
    "camera_1": ("camera_1_button",), "camera_2": ("camera_2_button",),
    "camera_3": ("camera_3_button",), "camera_4": ("camera_4_button",),
    "stop_selected": ("stop_button",), "stop_1": ("stop_1_button",),
    "stop_2": ("stop_2_button",), "stop_3": ("stop_3_button",),
    "stop_4": ("stop_4_button",), "stop_all": ("stop_all_button",),
    "target_previous": ("target_previous_button",),
    "target_next": ("target_next_button",),
    "target_confirm": ("target_confirm_button",),
    "tracking_release": ("tracking_release_button",),
    "switch_camera": ("trigger_switch_button",),
    "switch_mode": ("switch_mode_button",),
    "preview_glitch": ("preview_glitch_button",),
    "home": ("home_button",), "zoom_wide": ("zoom_wide_button",),
    "zoom_in": ("zoom_in_button",), "zoom_out": ("zoom_out_button",),
    "autofocus": ("autofocus_toggle_button",),
    "iris_close": ("iris_close_button", "iris_close_drive_button"),
    "iris_open": ("iris_open_button", "iris_open_drive_button"),
    "wb_previous": ("wb_previous_drive_button", "wb_previous_work_button"),
    "wb_next": ("wb_next_drive_button", "wb_next_work_button"),
    "gain_up": ("gain_up_drive_button", "gain_up_work_button"),
    "gain_down": ("gain_down_drive_button", "gain_down_work_button"),
    "auto_exposure": ("auto_exposure_button",),
    "focus_near": ("focus_near_button", "focus_near_drive_button"),
    "focus_far": ("focus_far_button", "focus_far_drive_button"),
    "pan_left": (), "pan_right": (), "tilt_up": (), "tilt_down": (),
    "speed_faster": (), "speed_slower": (),
    "preset_a": (), "preset_b": (), "preset_c": (), "preset_d": (),
    "preset_save": (), "preset_clear": (),
}

DEFAULT_KEYBOARD_SHORTCUTS = {
    "camera_1": "Ctrl+1", "camera_2": "Ctrl+2",
    "camera_3": "Ctrl+3", "camera_4": "Ctrl+4",
    "stop_selected": "Ctrl+Space", "preview_glitch": "Ctrl+Shift+G",
}


@dataclass(frozen=True)
class Camera:
    id: str
    name: str
    host: str
    port: int = DEFAULT_VISCA_PORT
    rtsp_url: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.name.strip():
            raise ValueError("A camera needs an ID and a name.")
        try:
            ipaddress.IPv4Address(self.host.strip())
        except ipaddress.AddressValueError as exc:
            raise ValueError("Enter a valid IPv4 address for the camera.") from exc
        if not 1 <= self.port <= 65535:
            raise ValueError("The VISCA port must be between 1 and 65535.")
        if self.rtsp_url:
            try:
                parsed = urlparse(self.rtsp_url)
                valid = parsed.scheme.lower() == "rtsp" and bool(parsed.hostname)
            except ValueError:
                valid = False
            if not valid:
                raise ValueError("Enter a valid RTSP URL for the preview.")

    @classmethod
    def from_dict(cls, data: dict) -> Camera:
        return cls(
            id=str(data.get("id") or uuid4().hex),
            name=str(data.get("name", "")).strip(),
            host=str(data.get("host", "")).strip(),
            port=int(data.get("port", DEFAULT_VISCA_PORT)),
            rtsp_url=str(data.get("rtsp_url") or "").strip(),
        )


@dataclass(frozen=True)
class JoystickMapping:
    pan_axis: int = 0
    tilt_axis: int = 1
    zoom_axis: int = -1
    speed_axis: int = -1
    zoom_in_button: int = 4
    zoom_out_button: int = 5
    previous_button: int = 6
    next_button: int = 7
    wheel_previous_drive_button: int = -1
    wheel_next_drive_button: int = -1
    wheel_previous_work_button: int = -1
    wheel_next_work_button: int = -1
    wheel_confirm_button: int = -1
    zoom_wide_button: int = -1
    home_button: int = -1
    stop_button: int = -1
    stop_1_button: int = -1
    stop_2_button: int = -1
    stop_3_button: int = -1
    stop_4_button: int = -1
    stop_all_button: int = -1
    target_previous_button: int = -1
    target_next_button: int = -1
    target_confirm_button: int = -1
    tracking_release_button: int = -1
    trigger_switch_button: int = -1
    switch_mode_button: int = -1
    preview_glitch_button: int = -1
    autofocus_toggle_button: int = -1
    iris_close_button: int = -1
    iris_open_button: int = -1
    iris_close_drive_button: int = -1
    iris_open_drive_button: int = -1
    wb_previous_drive_button: int = -1
    wb_next_drive_button: int = -1
    wb_previous_work_button: int = -1
    wb_next_work_button: int = -1
    gain_up_drive_button: int = -1
    gain_down_drive_button: int = -1
    gain_up_work_button: int = -1
    gain_down_work_button: int = -1
    auto_exposure_button: int = -1
    focus_near_button: int = -1
    focus_far_button: int = -1
    focus_near_drive_button: int = -1
    focus_far_drive_button: int = -1
    camera_1_button: int = -1
    camera_2_button: int = -1
    camera_3_button: int = -1
    camera_4_button: int = -1
    invert_pan: bool = False
    invert_tilt: bool = False
    invert_zoom: bool = False
    invert_speed: bool = False
    deadzone: float = 0.15
    button_bindings: dict[str, tuple[int, ...]] = field(default_factory=dict)
    keyboard_shortcuts: dict[str, str] = field(default_factory=dict)

    def buttons_for(self, action: str) -> tuple[int, ...]:
        if action in self.button_bindings:
            return tuple(self.button_bindings[action])
        return tuple(
            index for field_name in LEGACY_BUTTON_FIELDS.get(action, ())
            if (index := getattr(self, field_name)) >= 0
        )[:5]

    def shortcut_for(self, action: str) -> str:
        return self.keyboard_shortcuts.get(action, DEFAULT_KEYBOARD_SHORTCUTS.get(action, ""))

    @classmethod
    def from_dict(cls, data: dict) -> JoystickMapping:
        defaults = cls()

        def index(key: str, minimum: int, maximum: int) -> int:
            try:
                return max(minimum, min(maximum, int(data.get(key, getattr(defaults, key)))))
            except (TypeError, ValueError):
                return getattr(defaults, key)

        try:
            deadzone = max(0.0, min(0.8, float(data.get("deadzone", defaults.deadzone))))
        except (TypeError, ValueError):
            deadzone = defaults.deadzone
        button_bindings = {}
        raw_bindings = data.get("button_bindings", {})
        if isinstance(raw_bindings, dict):
            for action, indices in raw_bindings.items():
                if action not in LEGACY_BUTTON_FIELDS or not isinstance(indices, (list, tuple)):
                    continue
                valid = []
                for value in indices:
                    try:
                        index_value = int(value)
                    except (TypeError, ValueError):
                        continue
                    if 0 <= index_value <= 127 and index_value not in valid:
                        valid.append(index_value)
                button_bindings[action] = tuple(valid[:5])
        raw_shortcuts = data.get("keyboard_shortcuts", {})
        keyboard_shortcuts = {
            action: value.strip()[:64]
            for action, value in raw_shortcuts.items()
            if action in LEGACY_BUTTON_FIELDS and isinstance(value, str)
        } if isinstance(raw_shortcuts, dict) else {}
        return cls(
            pan_axis=index("pan_axis", -1, 31),
            tilt_axis=index("tilt_axis", -1, 31),
            zoom_axis=index("zoom_axis", -1, 31),
            speed_axis=index("speed_axis", -1, 31),
            zoom_in_button=index("zoom_in_button", -1, 127),
            zoom_out_button=index("zoom_out_button", -1, 127),
            previous_button=index("previous_button", -1, 127),
            next_button=index("next_button", -1, 127),
            wheel_previous_drive_button=index("wheel_previous_drive_button", -1, 127),
            wheel_next_drive_button=index("wheel_next_drive_button", -1, 127),
            wheel_previous_work_button=index("wheel_previous_work_button", -1, 127),
            wheel_next_work_button=index("wheel_next_work_button", -1, 127),
            wheel_confirm_button=index("wheel_confirm_button", -1, 127),
            zoom_wide_button=index("zoom_wide_button", -1, 127),
            home_button=index("home_button", -1, 127),
            stop_button=index("stop_button", -1, 127),
            stop_1_button=index("stop_1_button", -1, 127),
            stop_2_button=index("stop_2_button", -1, 127),
            stop_3_button=index("stop_3_button", -1, 127),
            stop_4_button=index("stop_4_button", -1, 127),
            stop_all_button=index("stop_all_button", -1, 127),
            target_previous_button=index("target_previous_button", -1, 127),
            target_next_button=index("target_next_button", -1, 127),
            target_confirm_button=index("target_confirm_button", -1, 127),
            tracking_release_button=index("tracking_release_button", -1, 127),
            trigger_switch_button=index("trigger_switch_button", -1, 127),
            switch_mode_button=index("switch_mode_button", -1, 127),
            preview_glitch_button=index("preview_glitch_button", -1, 127),
            autofocus_toggle_button=index("autofocus_toggle_button", -1, 127),
            iris_close_button=index("iris_close_button", -1, 127),
            iris_open_button=index("iris_open_button", -1, 127),
            iris_close_drive_button=index("iris_close_drive_button", -1, 127),
            iris_open_drive_button=index("iris_open_drive_button", -1, 127),
            wb_previous_drive_button=index("wb_previous_drive_button", -1, 127),
            wb_next_drive_button=index("wb_next_drive_button", -1, 127),
            wb_previous_work_button=index("wb_previous_work_button", -1, 127),
            wb_next_work_button=index("wb_next_work_button", -1, 127),
            gain_up_drive_button=index("gain_up_drive_button", -1, 127),
            gain_down_drive_button=index("gain_down_drive_button", -1, 127),
            gain_up_work_button=index("gain_up_work_button", -1, 127),
            gain_down_work_button=index("gain_down_work_button", -1, 127),
            auto_exposure_button=index("auto_exposure_button", -1, 127),
            focus_near_button=index("focus_near_button", -1, 127),
            focus_far_button=index("focus_far_button", -1, 127),
            focus_near_drive_button=index("focus_near_drive_button", -1, 127),
            focus_far_drive_button=index("focus_far_drive_button", -1, 127),
            camera_1_button=index("camera_1_button", -1, 127),
            camera_2_button=index("camera_2_button", -1, 127),
            camera_3_button=index("camera_3_button", -1, 127),
            camera_4_button=index("camera_4_button", -1, 127),
            invert_pan=bool(data.get("invert_pan", defaults.invert_pan)),
            invert_tilt=bool(data.get("invert_tilt", defaults.invert_tilt)),
            invert_zoom=bool(data.get("invert_zoom", defaults.invert_zoom)),
            invert_speed=bool(data.get("invert_speed", defaults.invert_speed)),
            deadzone=deadzone,
            button_bindings=button_bindings,
            keyboard_shortcuts=keyboard_shortcuts,
        )


def farmstick_mapping(base: JoystickMapping | None = None) -> JoystickMapping:
    """Known SDL indices for the SimTask FarmStick X in both physical modes."""
    mapping = base or JoystickMapping()
    return JoystickMapping(
        **{
            **asdict(mapping),
            "zoom_axis": 4,
            "speed_axis": 2,
            "invert_zoom": True,
            "zoom_in_button": -1,
            "zoom_out_button": -1,
            "previous_button": -1,
            "next_button": -1,
            "wheel_previous_drive_button": -1,
            "wheel_next_drive_button": -1,
            "wheel_previous_work_button": -1,
            "wheel_next_work_button": -1,
            "wheel_confirm_button": -1,
            "target_next_button": 31,
            "target_previous_button": 32,
            "target_confirm_button": 24,
            "gain_up_drive_button": -1,
            "gain_down_drive_button": -1,
            "gain_up_work_button": 37,
            "gain_down_work_button": 38,
            "auto_exposure_button": 24,
            "zoom_wide_button": 25,
            "home_button": 20,
            "autofocus_toggle_button": 18,
            "iris_close_button": -1,
            "iris_open_button": -1,
            "iris_close_drive_button": -1,
            "iris_open_drive_button": -1,
            "wb_previous_drive_button": 26,
            "wb_next_drive_button": 27,
            "wb_previous_work_button": 33,
            "wb_next_work_button": 34,
            "focus_near_button": 35,
            "focus_far_button": 36,
            "focus_near_drive_button": 28,
            "focus_far_drive_button": 29,
            "trigger_switch_button": 0,
        }
    )


@dataclass
class TrackingSettings:
    use_face: bool = False
    anchor_mode: str = "full_body"
    sensitivity: int = 50
    show_skeleton: bool = False
    use_zoom: bool = True

    @classmethod
    def from_dict(cls, data: object) -> TrackingSettings:
        if not isinstance(data, dict):
            return cls()
        mode = data.get("anchor_mode")
        if mode not in ("head", "half_body", "full_body"):
            mode = "full_body"
        try:
            sensitivity = max(1, min(100, int(data.get("sensitivity", 50))))
        except (TypeError, ValueError):
            sensitivity = 50
        return cls(
            use_face=bool(data.get("use_face", False)),
            anchor_mode=mode,
            sensitivity=sensitivity,
            show_skeleton=bool(data.get("show_skeleton", False)),
            use_zoom=bool(data.get("use_zoom", True)),
        )


@dataclass
class ControllerProfile:
    cameras: list[Camera] = field(default_factory=list)
    selected_camera_id: str | None = None
    joystick_guid: str = ""
    mapping: JoystickMapping = field(default_factory=JoystickMapping)
    pan_speed: int = 8
    zoom_speed: int = 2
    farmstick_controls_configured: bool = False
    show_sidebar: bool = True
    show_controls: bool = True
    show_empty_cameras: bool = False
    preview_logging_enabled: bool = False
    api_enabled: bool = False
    api_host: str = "127.0.0.1"
    api_port: int = 8765
    api_token: str = ""
    companion: CompanionConfig = field(default_factory=CompanionConfig)
    switch_mode: str = "cut"
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    load_ai_on_startup: bool = False
    one_touch_auto_exposure: bool = True
    one_touch_white_balance: str = "one_push"
    one_touch_autofocus: bool = False
    home_method: str = "visca_home"
    home_preset: int = 1
    preset_slots: dict[str, dict[str, int]] = field(default_factory=dict)

    def preset_number(self, camera_id: str, slot: str) -> int:
        if slot not in PRESET_SLOTS:
            raise ValueError(f"Unknown preset slot: {slot}")
        return self.preset_slots.get(camera_id, {}).get(slot, PRESET_SLOTS.index(slot) + 1)


def load_profile(path: Path = PROFILE_PATH) -> ControllerProfile:
    source_path = path
    if not path.exists() and path == PROFILE_PATH and getattr(sys, "frozen", False):
        # A transfer package may contain a starter profile beside the exe.
        # Saving still targets PROFILE_PATH under LocalAppData.
        starter = Path(sys.executable).resolve().parent / "visca_cameras.json"
        if starter.is_file():
            source_path = starter
    if not source_path.exists():
        # Importing the old configuration does not import or load any AI model.
        from hs_pose.config import load_config

        legacy = load_config()
        visca = legacy.get("visca", {})
        rtsp_url = str(legacy.get("rtsp_url") or "").strip()
        try:
            if urlparse(rtsp_url).hostname != str(visca.get("address", "")).strip():
                rtsp_url = ""
        except ValueError:
            rtsp_url = ""
        try:
            camera = Camera(
                id=uuid4().hex,
                name="Camera 1",
                host=str(visca.get("address", "")).strip(),
                port=int(visca.get("port", DEFAULT_VISCA_PORT)),
                rtsp_url=rtsp_url,
            )
            cameras = [camera]
        except (ValueError, TypeError):
            cameras = []
        return ControllerProfile(
            cameras=cameras,
            selected_camera_id=cameras[0].id if cameras else None,
            pan_speed=max(1, min(24, int(visca.get("ptz_speed", 8)))),
            zoom_speed=max(0, min(7, int(visca.get("zoom_speed", 2)))),
        )

    try:
        data = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ControllerProfile()
    if not isinstance(data, dict):
        return ControllerProfile()

    cameras = []
    ids = set()
    raw_cameras = data.get("cameras", [])
    if not isinstance(raw_cameras, list):
        raw_cameras = []
    for raw in raw_cameras:
        if not isinstance(raw, dict):
            continue
        try:
            camera = Camera.from_dict(raw)
        except (ValueError, TypeError):
            continue
        if camera.id not in ids:
            cameras.append(camera)
            ids.add(camera.id)

    # Profiles created before preview support have no RTSP field. Reuse the
    # pose viewer's URL only when it points to the same camera address.
    if any(not camera.rtsp_url for camera in cameras):
        from hs_pose.config import load_config

        legacy_url = str(load_config().get("rtsp_url") or "").strip()
        try:
            parsed = urlparse(legacy_url)
            legacy_host = parsed.hostname if parsed.scheme.lower() == "rtsp" else None
        except ValueError:
            legacy_host = None
        cameras = [
            Camera(camera.id, camera.name, camera.host, camera.port, legacy_url)
            if not camera.rtsp_url and camera.host == legacy_host else camera
            for camera in cameras
        ]

    mapping_data = data.get("mapping", {})
    if not isinstance(mapping_data, dict):
        mapping_data = {}
    if bool(data.get("farmstick_controls_configured", False)):
        # Fill mappings added after a FarmStick profile was first saved.
        preset = farmstick_mapping()
        mapping_data = dict(mapping_data)
        old_mapping = JoystickMapping.from_dict(mapping_data)
        old_bindings = mapping_data.get("button_bindings", {})
        bindings = dict(old_bindings) if isinstance(old_bindings, dict) else {}
        if (set(old_mapping.buttons_for("wheel_previous")) == {31, 37}
                and set(old_mapping.buttons_for("wheel_next")) == {32, 38}
                and old_mapping.buttons_for("wheel_confirm") == (24,)):
            # The former factory wheel layout selected cameras in both modes.
            # Replace only that exact layout with Drive target selection and Work gain.
            for action in ("wheel_previous", "wheel_next", "wheel_confirm"):
                bindings[action] = []
                for field_name in LEGACY_BUTTON_FIELDS[action]:
                    mapping_data[field_name] = -1
            for action, indices in (
                ("target_previous", (32,)), ("target_next", (31,)),
                ("target_confirm", (24,)), ("gain_up", (37,)),
                ("gain_down", (38,)),
            ):
                if not old_mapping.buttons_for(action):
                    bindings[action] = list(indices)
            one_touch = list(old_mapping.buttons_for("auto_exposure"))
            if 24 not in one_touch and len(one_touch) < 5:
                one_touch.append(24)
            bindings["auto_exposure"] = one_touch
        if (set(old_mapping.buttons_for("iris_close")) == {26, 33}
                and set(old_mapping.buttons_for("iris_open")) == {27, 34}
                and not old_mapping.buttons_for("wb_previous")
                and not old_mapping.buttons_for("wb_next")):
            # Previous factory rocker assignments controlled iris.
            for action in ("iris_close", "iris_open"):
                bindings[action] = []
                for field_name in LEGACY_BUTTON_FIELDS[action]:
                    mapping_data[field_name] = -1
            bindings["wb_previous"] = [26, 33]
            bindings["wb_next"] = [27, 34]
        mapping_data["button_bindings"] = bindings
        for key in (
            "wheel_previous_drive_button", "wheel_next_drive_button",
            "wheel_previous_work_button", "wheel_next_work_button",
            "wheel_confirm_button", "zoom_wide_button", "home_button",
            "autofocus_toggle_button", "iris_close_button", "iris_open_button",
            "focus_near_button", "focus_far_button",
            "iris_close_drive_button", "iris_open_drive_button",
            "focus_near_drive_button", "focus_far_drive_button",
            "trigger_switch_button",
        ):
            mapping_data.setdefault(key, getattr(preset, key))
        existing = JoystickMapping.from_dict(mapping_data)
        raw_bindings = mapping_data.get("button_bindings", {})
        explicit_bindings = raw_bindings if isinstance(raw_bindings, dict) else {}
        claimed: dict[int, set[str]] = {}
        for action in LEGACY_BUTTON_FIELDS:
            for index in existing.buttons_for(action):
                claimed.setdefault(index, set()).add(action)
        for action, defaults in (
            ("target_previous", (("target_previous_button", 32),)),
            ("target_next", (("target_next_button", 31),)),
            ("target_confirm", (("target_confirm_button", 24),)),
            ("gain_up", (("gain_up_work_button", 37),)),
            ("gain_down", (("gain_down_work_button", 38),)),
            ("auto_exposure", (("auto_exposure_button", 24),)),
            ("wb_previous", (("wb_previous_drive_button", 26), ("wb_previous_work_button", 33))),
            ("wb_next", (("wb_next_drive_button", 27), ("wb_next_work_button", 34))),
        ):
            if action in explicit_bindings:
                continue
            for key, index in defaults:
                owners = claimed.get(index, set())
                can_share_press = index == 24 and owners <= {"target_confirm", "auto_exposure"}
                if not owners or can_share_press:
                    mapping_data.setdefault(key, index)
                    if mapping_data[key] == index:
                        claimed.setdefault(index, set()).add(action)

    def speed(key: str, default: int, minimum: int, maximum: int) -> int:
        try:
            return max(minimum, min(maximum, int(data.get(key, default))))
        except (TypeError, ValueError):
            return default

    selected = data.get("selected_camera_id")
    if selected not in ids:
        selected = cameras[0].id if cameras else None
    raw_preset_slots = data.get("preset_slots", {})
    preset_slots: dict[str, dict[str, int]] = {}
    if isinstance(raw_preset_slots, dict):
        for camera_id, slots in raw_preset_slots.items():
            if camera_id not in ids or not isinstance(slots, dict):
                continue
            cleaned = {}
            for slot in PRESET_SLOTS:
                try:
                    number = int(slots[slot])
                except (KeyError, TypeError, ValueError):
                    continue
                if 1 <= number <= MAX_VISCA_PRESET:
                    cleaned[slot] = number
            if cleaned:
                preset_slots[camera_id] = cleaned

    return ControllerProfile(
        cameras=cameras,
        selected_camera_id=selected,
        joystick_guid=str(data.get("joystick_guid") or ""),
        mapping=JoystickMapping.from_dict(mapping_data),
        pan_speed=speed("pan_speed", 8, 1, 24),
        zoom_speed=speed("zoom_speed", 2, 0, 7),
        farmstick_controls_configured=bool(data.get("farmstick_controls_configured", False)),
        show_sidebar=bool(data.get("show_sidebar", True)),
        show_controls=bool(data.get("show_controls", True)),
        show_empty_cameras=bool(data.get("show_empty_cameras", False)),
        preview_logging_enabled=bool(data.get("preview_logging_enabled", False)),
        api_enabled=bool(data.get("api_enabled", False)),
        api_host=str(data.get("api_host", "127.0.0.1"))
        if data.get("api_host") in ("127.0.0.1", "0.0.0.0") else "127.0.0.1",
        api_port=speed("api_port", 8765, 1, 65535),
        api_token=str(data.get("api_token") or ""),
        companion=CompanionConfig.from_dict(data.get("companion", {})),
        switch_mode=data.get("switch_mode") if data.get("switch_mode") in ("cut", "transition") else "cut",
        tracking=TrackingSettings.from_dict(data.get("tracking", {})),
        load_ai_on_startup=bool(data.get("load_ai_on_startup", False)),
        one_touch_auto_exposure=bool(data.get("one_touch_auto_exposure", True)),
        one_touch_white_balance=data.get("one_touch_white_balance")
        if data.get("one_touch_white_balance") in ("off", "one_push", "auto") else "one_push",
        one_touch_autofocus=bool(data.get("one_touch_autofocus", False)),
        home_method=data.get("home_method") if data.get("home_method") in ("visca_home", "preset") else "visca_home",
        home_preset=speed("home_preset", 1, 1, MAX_VISCA_PRESET),
        preset_slots=preset_slots,
    )


def save_profile(profile: ControllerProfile, path: Path = PROFILE_PATH) -> None:
    data = {
        "cameras": [asdict(camera) for camera in profile.cameras],
        "selected_camera_id": profile.selected_camera_id,
        "joystick_guid": profile.joystick_guid,
        "mapping": asdict(profile.mapping),
        "pan_speed": profile.pan_speed,
        "zoom_speed": profile.zoom_speed,
        "farmstick_controls_configured": profile.farmstick_controls_configured,
        "show_sidebar": profile.show_sidebar,
        "show_controls": profile.show_controls,
        "show_empty_cameras": profile.show_empty_cameras,
        "preview_logging_enabled": profile.preview_logging_enabled,
        "api_enabled": profile.api_enabled,
        "api_host": profile.api_host,
        "api_port": profile.api_port,
        "api_token": profile.api_token,
        "companion": asdict(profile.companion),
        "switch_mode": profile.switch_mode,
        "tracking": asdict(profile.tracking),
        "load_ai_on_startup": profile.load_ai_on_startup,
        "one_touch_auto_exposure": profile.one_touch_auto_exposure,
        "one_touch_white_balance": profile.one_touch_white_balance,
        "one_touch_autofocus": profile.one_touch_autofocus,
        "home_method": profile.home_method,
        "home_preset": profile.home_preset,
        "preset_slots": profile.preset_slots,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".visca-", suffix=".tmp", delete=False
        ) as temporary:
            temporary_name = temporary.name
            json.dump(data, temporary, indent=2)
            temporary.write("\n")
        os.replace(temporary_name, path)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


@dataclass(frozen=True)
class Motion:
    pan_dir: int = 3
    tilt_dir: int = 3
    pan_speed: int = 1
    tilt_speed: int = 1
    zoom_dir: str = "stop"
    zoom_speed: int = 0


def button_down(buttons: Sequence[bool], index: int) -> bool:
    return 0 <= index < len(buttons) and bool(buttons[index])


def _axis(axes: Sequence[float], index: int, invert: bool) -> float:
    if not 0 <= index < len(axes):
        return 0.0
    value = max(-1.0, min(1.0, float(axes[index])))
    return -value if invert else value


def _speed(value: float, deadzone: float, limit: int) -> int:
    magnitude = (abs(value) - deadzone) / (1.0 - deadzone)
    return max(1, min(limit, round(1 + max(0.0, magnitude) * (limit - 1))))


def motion_from_joystick(
    axes: Sequence[float], buttons: Sequence[bool], mapping: JoystickMapping,
    pan_limit: int, zoom_limit: int,
) -> Motion:
    x = _axis(axes, mapping.pan_axis, mapping.invert_pan)
    y = _axis(axes, mapping.tilt_axis, mapping.invert_tilt)
    def held(action: str) -> bool:
        return any(button_down(buttons, index) for index in mapping.buttons_for(action))

    left, right = held("pan_left"), held("pan_right")
    up, down = held("tilt_up"), held("tilt_down")
    if left != right:
        x = -1.0 if left else 1.0
    if up != down:
        y = -1.0 if up else 1.0
    effective_pan_limit = pan_limit
    effective_zoom_limit = zoom_limit
    if 0 <= mapping.speed_axis < len(axes):
        speed_control = _axis(axes, mapping.speed_axis, mapping.invert_speed)
        if speed_control > mapping.deadzone:
            fraction = (speed_control - mapping.deadzone) / (1.0 - mapping.deadzone)
            effective_pan_limit = round(pan_limit + fraction * (24 - pan_limit))
            effective_zoom_limit = round(zoom_limit + fraction * (7 - zoom_limit))
        elif speed_control < -mapping.deadzone:
            fraction = (-speed_control - mapping.deadzone) / (1.0 - mapping.deadzone)
            effective_pan_limit = round(pan_limit - fraction * (pan_limit - 1))
            effective_zoom_limit = round(zoom_limit * (1.0 - fraction))
    faster, slower = held("speed_faster"), held("speed_slower")
    if faster != slower:
        effective_pan_limit = 24 if faster else 1
        effective_zoom_limit = 7 if faster else min(1, zoom_limit)
    pan_dir = 2 if x > mapping.deadzone else (1 if x < -mapping.deadzone else 3)
    tilt_dir = 2 if y > mapping.deadzone else (1 if y < -mapping.deadzone else 3)
    pan_speed = _speed(x, mapping.deadzone, effective_pan_limit) if pan_dir != 3 else 1
    tilt_speed = _speed(y, mapping.deadzone, min(20, effective_pan_limit)) if tilt_dir != 3 else 1

    zoom_in = held("zoom_in")
    zoom_out = held("zoom_out")
    zoom_axis = _axis(axes, mapping.zoom_axis, mapping.invert_zoom)
    if zoom_in != zoom_out:
        zoom_dir = "in" if zoom_in else "out"
        zoom_speed = effective_zoom_limit
    elif not zoom_in and abs(zoom_axis) > mapping.deadzone:
        zoom_dir = "in" if zoom_axis > 0 else "out"
        zoom_speed = max(0, min(effective_zoom_limit, round(abs(zoom_axis) * effective_zoom_limit)))
    else:
        zoom_dir = "stop"
        zoom_speed = 0

    return Motion(pan_dir, tilt_dir, pan_speed, tilt_speed, zoom_dir, zoom_speed)


@dataclass
class _CameraDriveState:
    pan: tuple[int, int, int, int] | None = None
    zoom: tuple[str, int] | None = None
    focus: str | None = None
    pan_sent_at: float = 0.0
    zoom_sent_at: float = 0.0
    focus_sent_at: float = 0.0


class ViscaRouter:
    """Keep independent motion state for each camera across selections."""

    def __init__(
        self,
        client_factory: Callable[[Camera], ViscaOverIpClient] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._factory = client_factory or (
            lambda camera: ViscaOverIpClient(camera.host, camera.port, timeout=0.25)
        )
        self._clock = clock
        self._cameras: dict[str, Camera] = {}
        self._clients: dict[str, ViscaOverIpClient] = {}
        self._states: dict[str, _CameraDriveState] = {}
        self.selected_id: str | None = None

    def set_cameras(self, cameras: Sequence[Camera], stop_changed: bool = True) -> None:
        new = {camera.id: camera for camera in cameras}
        changed = {
            camera_id for camera_id, old in self._cameras.items()
            if camera_id not in new or (old.host, old.port) != (new[camera_id].host, new[camera_id].port)
        }
        errors = []
        for camera_id in changed:
            if stop_changed and camera_id in self._clients:
                try:
                    self.stop_camera(camera_id)
                except OSError as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]
        for camera_id in changed:
            self._clients.pop(camera_id, None)
            self._states.pop(camera_id, None)
        self._cameras = new
        if self.selected_id not in new:
            self.selected_id = None

    def select(self, camera_id: str | None) -> None:
        if camera_id is not None and camera_id not in self._cameras:
            raise ValueError("Camera is not in the camera list.")
        self.selected_id = camera_id

    def client(self) -> ViscaOverIpClient | None:
        if self.selected_id is None:
            return None
        return self._client_for(self.selected_id)

    def _client_for(self, camera_id: str) -> ViscaOverIpClient:
        if camera_id not in self._cameras:
            raise ValueError("Camera is not in the camera list.")
        if camera_id not in self._clients:
            self._clients[camera_id] = self._factory(self._cameras[camera_id])
        return self._clients[camera_id]

    def is_moving(self, camera_id: str) -> bool:
        state = self._states.get(camera_id)
        return bool(state and (
            (state.pan is not None and (state.pan[2] != 3 or state.pan[3] != 3))
            or (state.zoom is not None and state.zoom[0] != "stop")
            or state.focus is not None
        ))

    def refresh_motion(self) -> None:
        """Refresh latched drive commands, including cameras not selected now."""
        now = self._clock()
        errors = []
        for camera_id, state in self._states.items():
            if camera_id not in self._cameras or not self.is_moving(camera_id):
                continue
            client = self._client_for(camera_id)
            if state.pan and (state.pan[2] != 3 or state.pan[3] != 3):
                if now - state.pan_sent_at >= 0.3:
                    try:
                        client.pan_tilt(*state.pan)
                        state.pan_sent_at = now
                    except OSError as exc:
                        errors.append(exc)
            if state.zoom and state.zoom[0] != "stop":
                if now - state.zoom_sent_at >= 0.3:
                    try:
                        client.zoom(state.zoom[1], state.zoom[0])
                        state.zoom_sent_at = now
                    except OSError as exc:
                        errors.append(exc)
            if state.focus and now - state.focus_sent_at >= 0.3:
                try:
                    getattr(client, f"focus_{state.focus}")()
                    state.focus_sent_at = now
                except OSError as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def apply(self, motion: Motion) -> None:
        if self.selected_id is not None:
            self.apply_to(self.selected_id, motion)

    def apply_to(self, camera_id: str, motion: Motion) -> None:
        """Send movement to a camera without changing joystick selection."""
        client = self._client_for(camera_id)
        if client is None:
            return
        state = self._states.setdefault(camera_id, _CameraDriveState())
        now = self._clock()
        pan = (motion.pan_speed, motion.tilt_speed, motion.pan_dir, motion.tilt_dir)
        zoom = (motion.zoom_dir, motion.zoom_speed)
        pan_moving = motion.pan_dir != 3 or motion.tilt_dir != 3
        zoom_moving = motion.zoom_dir != "stop"
        if (pan_moving or state.pan is not None) and (
            pan != state.pan or (pan_moving and now - state.pan_sent_at >= 0.3)
        ):
            if pan_moving:
                client.pan_tilt(*pan)
            else:
                client.pan_tilt_stop()
            state.pan = pan
            state.pan_sent_at = now
        if (zoom_moving or state.zoom is not None) and (
            zoom != state.zoom or (zoom_moving and now - state.zoom_sent_at >= 0.3)
        ):
            if zoom_moving:
                client.zoom(motion.zoom_speed, motion.zoom_dir)
            else:
                client.zoom_stop()
            state.zoom = zoom
            state.zoom_sent_at = now

    def stop(self) -> None:
        """Stop the selected camera only."""
        if self.selected_id is None:
            return
        self.stop_camera(self.selected_id)

    def stop_camera(self, camera_id: str) -> None:
        client = self._client_for(camera_id)
        errors = []
        # VISCA over IP uses UDP; duplicate stop packets for every motion axis.
        for _ in range(2):
            for stop_command in (client.pan_tilt_stop, client.zoom_stop, client.focus_stop):
                try:
                    stop_command()
                except OSError as exc:
                    errors.append(exc)
        self._states[camera_id] = _CameraDriveState(
            pan=(1, 1, 3, 3), zoom=("stop", 0)
        )
        if errors:
            raise errors[0]

    def stop_all(self) -> None:
        errors = []
        for camera_id in self._cameras:
            try:
                self.stop_camera(camera_id)
            except OSError as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def focus(self, direction: str | None) -> None:
        """Keep a manual focus drive bound to the selected camera."""
        if self.selected_id is not None:
            self.focus_camera(self.selected_id, direction)

    def focus_camera(self, camera_id: str, direction: str | None) -> None:
        client = self._client_for(camera_id)
        if client is None:
            return
        state = self._states.setdefault(camera_id, _CameraDriveState())
        if direction not in (None, "near", "far"):
            raise ValueError("Focus direction must be near, far, or None.")
        if direction is None:
            if state.focus is not None:
                client.focus_stop()
                client.focus_stop()
                state.focus = None
            return
        now = self._clock()
        if direction != state.focus or now - state.focus_sent_at >= 0.3:
            getattr(client, f"focus_{direction}")()
            state.focus = direction
            state.focus_sent_at = now
