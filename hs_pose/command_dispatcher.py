"""One thread-safe route for desktop, joystick, and remote camera commands."""

from __future__ import annotations

import threading
import time
from typing import Callable, Sequence

from hs_pose.multi_visca import Camera, Motion, ViscaRouter


class ControlAuthorityError(PermissionError):
    """Software commands are disabled while the hardware keypad has control."""


class _SelectedClient:
    """Guard legacy lens actions without exposing the underlying VISCA client."""

    def __init__(self, dispatcher: CameraCommandDispatcher, camera_id: str) -> None:
        self._dispatcher = dispatcher
        self._camera_id = camera_id

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def invoke(*args, **kwargs):
            return self._dispatcher.command(self._camera_id, name, *args, **kwargs)

        return invoke


class CameraCommandDispatcher:
    """Arbitrate PTZ ownership and expire movement sent by remote clients.

    Camera selection is metadata and never stops another camera. Hardware
    handover sends a final stop to all cameras and then suppresses software
    commands until control is reclaimed.
    """

    def __init__(
        self, router: ViscaRouter | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._router = router or ViscaRouter()
        self._clock = clock
        self._lock = threading.RLock()
        self._cameras: dict[str, Camera] = {}
        self._owner: dict[str, str] = {}
        self._remote_deadlines: dict[str, float] = {}
        self._ai_deadlines: dict[str, float] = {}
        self._ai_tokens: dict[str, int] = {}
        self._next_ai_token = 0
        self._authority = "software"
        self._joystick_neutral_required = False
        self._control_epoch = 0
        self._control_target: str | None = None
        self._pan_limit = 8
        self._zoom_limit = 2

    @property
    def selected_id(self) -> str | None:
        with self._lock:
            return self._router.selected_id

    @property
    def authority(self) -> str:
        with self._lock:
            return self._authority

    @property
    def control_epoch(self) -> int:
        with self._lock:
            return self._control_epoch

    @property
    def control_target(self) -> str | None:
        with self._lock:
            return self._control_target

    def cameras(self) -> list[Camera]:
        with self._lock:
            return list(self._cameras.values())

    @property
    def speed_limits(self) -> tuple[int, int]:
        with self._lock:
            return self._pan_limit, self._zoom_limit

    def set_speed_limits(self, pan: int, zoom: int) -> None:
        with self._lock:
            self._pan_limit = max(1, min(24, int(pan)))
            self._zoom_limit = max(0, min(7, int(zoom)))

    def set_cameras(self, cameras: Sequence[Camera]) -> None:
        with self._lock:
            changed = {
                camera.id for camera in cameras
                if camera.id in self._cameras and
                (camera.host, camera.port) !=
                (self._cameras[camera.id].host, self._cameras[camera.id].port)
            }
            self._router.set_cameras(cameras, stop_changed=self._authority == "software")
            self._cameras = {camera.id: camera for camera in cameras}
            self._owner = {
                key: value for key, value in self._owner.items()
                if key in self._cameras and key not in changed
            }
            self._remote_deadlines = {
                key: value for key, value in self._remote_deadlines.items()
                if key in self._cameras and key not in changed
            }
            self._ai_deadlines = {
                key: value for key, value in self._ai_deadlines.items()
                if key in self._cameras and key not in changed
            }
            self._ai_tokens = {
                key: value for key, value in self._ai_tokens.items()
                if key in self._cameras and key not in changed
            }

    def select(self, camera_id: str | None, source: str = "desktop") -> None:
        with self._lock:
            self._router.select(camera_id)
            if source == "api":
                self._control_epoch += 1
                self._control_target = camera_id

    def client(self) -> _SelectedClient | None:
        with self._lock:
            camera_id = self._router.selected_id
            return _SelectedClient(self, camera_id) if camera_id else None

    def command(self, camera_id: str, name: str, *args, **kwargs):
        with self._lock:
            if camera_id not in self._cameras:
                raise ValueError("Camera is not in the camera list.")
            inquiry = name.startswith("inquiry_") or name == "read_status"
            allowed = {
                "home", "zoom_wide", "autofocus_on", "autofocus_off",
                "exposure_auto", "exposure_manual", "iris_open", "iris_close",
                "gain_up", "gain_down", "white_balance_mode", "white_balance_one_push",
                "preset_recall", "preset_save", "preset_clear",
            }
            if not inquiry and name not in allowed:
                raise AttributeError(name)
            if not inquiry and self._authority != "software":
                raise ControlAuthorityError("External hardware control is active.")
            return getattr(self._router._client_for(camera_id), name)(*args, **kwargs)

    def observe_joystick(self, motion: Motion) -> None:
        with self._lock:
            if self._authority == "software" and self._joystick_neutral_required and self._is_neutral(motion):
                self._joystick_neutral_required = False

    def apply(self, motion: Motion, source: str = "joystick") -> bool:
        with self._lock:
            camera_id = self._router.selected_id
            return self._apply_to(camera_id, motion, source) if camera_id else False

    def move_camera(self, camera_id: str, motion: Motion, duration_ms: int = 300) -> bool:
        if not 100 <= duration_ms <= 2000:
            raise ValueError("duration_ms must be between 100 and 2000.")
        with self._lock:
            sent = self._apply_to(camera_id, motion, "api")
            if sent:
                self._control_epoch += 1
                self._control_target = camera_id
                if not self._is_neutral(motion):
                    self._remote_deadlines[camera_id] = self._clock() + duration_ms / 1000.0
            return sent

    def _apply_to(self, camera_id: str, motion: Motion, source: str) -> bool:
        if camera_id not in self._cameras:
            raise ValueError("Camera is not in the camera list.")
        if self._authority != "software":
            return False
        if source == "joystick" and self._joystick_neutral_required:
            return False
        self._ai_tokens.pop(camera_id, None)
        self._ai_deadlines.pop(camera_id, None)
        self._router.focus_camera(camera_id, None)
        self._router.apply_to(camera_id, motion)
        self._remote_deadlines.pop(camera_id, None)
        if self._is_neutral(motion):
            if not self._router.is_moving(camera_id):
                self._owner.pop(camera_id, None)
        else:
            self._owner[camera_id] = source
        return True

    def focus(self, direction: str | None, source: str = "joystick") -> bool:
        with self._lock:
            camera_id = self._router.selected_id
            return self.focus_camera(camera_id, direction, source) if camera_id else False

    def focus_camera(self, camera_id: str, direction: str | None, source: str = "api") -> bool:
        with self._lock:
            if camera_id not in self._cameras:
                raise ValueError("Camera is not in the camera list.")
            if self._authority != "software":
                return False
            if direction is not None:
                self._ai_tokens.pop(camera_id, None)
                self._ai_deadlines.pop(camera_id, None)
            self._router.focus_camera(camera_id, direction)
            if direction is None:
                if not self._router.is_moving(camera_id):
                    self._owner.pop(camera_id, None)
                self._remote_deadlines.pop(camera_id, None)
            else:
                self._owner[camera_id] = source
                if source == "api":
                    self._remote_deadlines[camera_id] = self._clock() + 0.5
            if source == "api":
                self._control_epoch += 1
                self._control_target = camera_id
            return True

    def stop(self) -> bool:
        with self._lock:
            camera_id = self._router.selected_id
            return self.stop_camera(camera_id) if camera_id else False

    def stop_camera(self, camera_id: str, source: str = "desktop") -> bool:
        with self._lock:
            if camera_id not in self._cameras:
                raise ValueError("Camera is not in the camera list.")
            if self._authority != "software":
                return False
            self._router.stop_camera(camera_id)
            self._owner.pop(camera_id, None)
            self._remote_deadlines.pop(camera_id, None)
            self._ai_deadlines.pop(camera_id, None)
            self._ai_tokens.pop(camera_id, None)
            if source == "api":
                self._control_epoch += 1
                self._control_target = camera_id
            return True

    def stop_all(self, source: str = "desktop") -> bool:
        with self._lock:
            if self._authority != "software":
                return False
            self._router.stop_all()
            self._owner.clear()
            self._remote_deadlines.clear()
            self._ai_deadlines.clear()
            self._ai_tokens.clear()
            if source == "api":
                self._control_epoch += 1
                self._control_target = None
            return True

    def stop_source(self, source: str) -> None:
        with self._lock:
            if self._authority != "software":
                return
            errors = []
            for camera_id, owner in list(self._owner.items()):
                if owner == source:
                    try:
                        self.stop_camera(camera_id)
                    except OSError as exc:
                        errors.append(exc)
            if errors:
                raise errors[0]

    def handover(self) -> None:
        with self._lock:
            if self._authority == "external":
                return
            stop_error = None
            try:
                self._router.stop_all()
            except OSError as exc:
                stop_error = exc
            self._owner.clear()
            self._remote_deadlines.clear()
            self._ai_deadlines.clear()
            self._ai_tokens.clear()
            self._authority = "external"
            self._joystick_neutral_required = True
            self._control_epoch += 1
            self._control_target = None
            if stop_error is not None:
                raise stop_error

    def reclaim(self) -> None:
        with self._lock:
            if self._authority == "software":
                return
            self._authority = "software"
            self._joystick_neutral_required = True
            self._control_epoch += 1
            self._control_target = None

    def expire_remote_moves(self) -> None:
        with self._lock:
            now = self._clock()
            for camera_id, deadline in list(self._remote_deadlines.items()):
                if now >= deadline:
                    self._remote_deadlines.pop(camera_id, None)
                    if self._owner.get(camera_id) == "api" and self._authority == "software":
                        self.stop_camera(camera_id)
            for camera_id, deadline in list(self._ai_deadlines.items()):
                if now >= deadline:
                    self._ai_deadlines.pop(camera_id, None)
                    if self._owner.get(camera_id) == "ai" and self._authority == "software":
                        self._router.stop_camera(camera_id)
                        self._owner.pop(camera_id, None)

    def refresh_motion(self) -> None:
        with self._lock:
            self.expire_remote_moves()
            if self._authority == "software":
                self._router.refresh_motion()

    def is_moving(self, camera_id: str) -> bool:
        with self._lock:
            return self._router.is_moving(camera_id)

    def owner(self, camera_id: str) -> str | None:
        with self._lock:
            return self._owner.get(camera_id)

    def begin_ai(self, camera_id: str) -> int:
        with self._lock:
            if camera_id not in self._cameras:
                raise ValueError("Camera is not in the camera list.")
            if self._authority != "software":
                raise ControlAuthorityError("External hardware control is active.")
            self._router.stop_camera(camera_id)
            self._owner.pop(camera_id, None)
            self._remote_deadlines.pop(camera_id, None)
            self._ai_deadlines.pop(camera_id, None)
            self._next_ai_token += 1
            self._ai_tokens[camera_id] = self._next_ai_token
            return self._next_ai_token

    def ai_token_valid(self, camera_id: str, token: int) -> bool:
        with self._lock:
            return self._authority == "software" and self._ai_tokens.get(camera_id) == token

    def move_ai(self, camera_id: str, token: int, motion: Motion) -> bool:
        with self._lock:
            if not self.ai_token_valid(camera_id, token):
                return False
            self._router.apply_to(camera_id, motion)
            if self._is_neutral(motion):
                self._ai_deadlines.pop(camera_id, None)
                self._owner.pop(camera_id, None)
            else:
                self._owner[camera_id] = "ai"
                self._ai_deadlines[camera_id] = self._clock() + 0.7
            return True

    def end_ai(self, camera_id: str, token: int) -> None:
        with self._lock:
            if self._ai_tokens.get(camera_id) != token:
                return
            self._ai_tokens.pop(camera_id, None)
            self._ai_deadlines.pop(camera_id, None)
            if self._owner.get(camera_id) == "ai" and self._authority == "software":
                try:
                    self._router.stop_camera(camera_id)
                finally:
                    self._owner.pop(camera_id, None)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "authority": self._authority,
                "selected_camera_id": self._router.selected_id,
                "cameras": [
                    {
                        "id": camera.id, "name": camera.name,
                        "host": camera.host, "moving": self._router.is_moving(camera.id),
                        "motion_owner": self._owner.get(camera.id),
                    }
                    for camera in self._cameras.values()
                ],
            }

    @staticmethod
    def _is_neutral(motion: Motion) -> bool:
        return motion.pan_dir == 3 and motion.tilt_dir == 3 and motion.zoom_dir == "stop"
