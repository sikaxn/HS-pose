"""Optional local HTTP control API for the Windows camera desk."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import math
import threading
from urllib.parse import unquote, urlsplit

from hs_pose.command_dispatcher import CameraCommandDispatcher, ControlAuthorityError
from hs_pose.multi_visca import JoystickMapping, motion_from_joystick
from hs_pose.multi_camera_tracking import TrackingCoordinator
from hs_pose.companion_integration import CompanionMonitor


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _handler_for(
    dispatcher: CameraCommandDispatcher, token: str,
    tracking: TrackingCoordinator | None = None,
    companion: CompanionMonitor | None = None,
):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args) -> None:
            pass

        def _send(self, status: int, payload: dict | list) -> None:
            data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ApiError(400, "Invalid Content-Length.") from exc
            if length < 0 or length > 16384:
                raise ApiError(413, "Request body is too large.")
            try:
                payload = json.loads(self.rfile.read(length)) if length else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ApiError(400, "Request body must be JSON.") from exc
            if not isinstance(payload, dict):
                raise ApiError(400, "Request body must be a JSON object.")
            return payload

        def _number(self, payload: dict, key: str) -> float:
            value = payload.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ApiError(400, f"{key} must be a number from -1 to 1.")
            value = float(value)
            if not math.isfinite(value) or not -1 <= value <= 1:
                raise ApiError(400, f"{key} must be a number from -1 to 1.")
            return value

        def _request(self, method: str) -> None:
            try:
                if token:
                    supplied = self.headers.get("Authorization", "")
                    if not hmac.compare_digest(supplied, f"Bearer {token}"):
                        raise ApiError(401, "Bearer token required.")
                path = urlsplit(self.path).path
                parts = [unquote(part) for part in path.strip("/").split("/")]
                if parts[:2] != ["api", "v1"]:
                    raise ApiError(404, "Unknown endpoint.")
                route = parts[2:]
                body = self._body() if method in ("POST", "PUT") else {}
                result = self._route(method, route, body)
                self._send(200, result)
            except ApiError as exc:
                self._send(exc.status, {"error": str(exc)})
            except ControlAuthorityError as exc:
                self._send(409, {"error": str(exc)})
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
            except OSError as exc:
                self._send(503, {"error": f"Camera command failed: {exc}"})

        def _route(self, method: str, route: list[str], body: dict) -> dict | list:
            if method == "GET" and route == ["status"]:
                return {"api_version": "v1", **dispatcher.snapshot()}
            if method == "GET" and route == ["cameras"]:
                return dispatcher.snapshot()["cameras"]
            if method == "GET" and route == ["cameras", "selected"]:
                return {"camera_id": dispatcher.selected_id}
            if method == "GET" and route == ["control-authority"]:
                return {"authority": dispatcher.authority}
            if method == "GET" and route == ["tracking"]:
                return tracking.snapshot() if tracking is not None else {"enabled": False}
            if method == "GET" and route == ["production"]:
                return companion.snapshot() if companion is not None else {"enabled": False}
            if method == "PUT" and route == ["control-authority"]:
                authority = body.get("authority")
                if authority == "external":
                    dispatcher.handover()
                elif authority == "software":
                    dispatcher.reclaim()
                else:
                    raise ApiError(400, "authority must be software or external.")
                return {"authority": dispatcher.authority}
            if method == "POST" and route == ["cameras", "select"]:
                camera_id = body.get("camera_id")
                if not isinstance(camera_id, str) or not camera_id:
                    raise ApiError(400, "camera_id is required.")
                dispatcher.select(camera_id, source="api")
                return {"selected_camera_id": dispatcher.selected_id}
            if method == "POST" and route == ["cameras", "stop-all"]:
                if not dispatcher.stop_all(source="api"):
                    raise ControlAuthorityError("External hardware control is active.")
                return {"stopped": "all"}
            if len(route) >= 2 and route[0] == "cameras":
                camera_id = route[1]
                if camera_id not in {camera.id for camera in dispatcher.cameras()}:
                    raise ApiError(404, "Camera not found.")
                if method == "GET" and len(route) == 2:
                    return next(item for item in dispatcher.snapshot()["cameras"] if item["id"] == camera_id)
                if tracking is not None:
                    if method == "GET" and route[2:] == ["targets"]:
                        return tracking.snapshot(camera_id)["cameras"].get(camera_id, {})
                    if method == "POST" and route[2:] in (["targets", "next"], ["targets", "previous"]):
                        direction = 1 if route[-1] == "next" else -1
                        return {"camera_id": camera_id, "selected_target_id": tracking.cycle(camera_id, direction)}
                    if method == "POST" and route[2:] == ["tracking", "confirm"]:
                        return {"camera_id": camera_id, "target_id": tracking.confirm(camera_id)}
                    if method == "POST" and route[2:] == ["tracking", "release"]:
                        tracking.release(camera_id)
                        return {"camera_id": camera_id, "tracking": False}
                if method == "POST" and route[2:] == ["stop"]:
                    if not dispatcher.stop_camera(camera_id, source="api"):
                        raise ControlAuthorityError("External hardware control is active.")
                    return {"camera_id": camera_id, "stopped": True}
                if method == "POST" and route[2:] == ["move"]:
                    duration = body.get("duration_ms", 300)
                    if isinstance(duration, bool) or not isinstance(duration, int):
                        raise ApiError(400, "duration_ms must be an integer from 100 to 2000.")
                    axes = [self._number(body, key) for key in ("pan", "tilt", "zoom")]
                    pan_limit, zoom_limit = dispatcher.speed_limits
                    mapping = JoystickMapping(
                        pan_axis=0, tilt_axis=1, zoom_axis=2,
                        zoom_in_button=-1, zoom_out_button=-1, deadzone=0,
                    )
                    motion = motion_from_joystick(axes, [], mapping, pan_limit, zoom_limit)
                    if not dispatcher.move_camera(camera_id, motion, duration):
                        raise ControlAuthorityError("External hardware control is active.")
                    return {"camera_id": camera_id, "moving": dispatcher.is_moving(camera_id)}
                if method == "POST" and route[2:] == ["focus"]:
                    direction = body.get("direction")
                    if direction not in ("near", "far", "stop"):
                        raise ApiError(400, "direction must be near, far, or stop.")
                    if not dispatcher.focus_camera(camera_id, None if direction == "stop" else direction):
                        raise ControlAuthorityError("External hardware control is active.")
                    return {"camera_id": camera_id, "focus": direction}
                if method == "POST" and route[2:] == ["home"]:
                    if not dispatcher.stop_camera(camera_id, source="api"):
                        raise ControlAuthorityError("External hardware control is active.")
                    dispatcher.command(camera_id, "home")
                    return {"camera_id": camera_id, "home": True}
                if method == "POST" and route[2:] == ["autofocus"]:
                    enabled = body.get("enabled")
                    if not isinstance(enabled, bool):
                        raise ApiError(400, "enabled must be true or false.")
                    dispatcher.command(camera_id, "autofocus_on" if enabled else "autofocus_off")
                    return {"camera_id": camera_id, "autofocus": enabled}
            raise ApiError(404, "Unknown endpoint.")

        def do_GET(self) -> None:
            self._request("GET")

        def do_POST(self) -> None:
            self._request("POST")

        def do_PUT(self) -> None:
            self._request("PUT")

    return Handler


class HttpApiServer:
    def __init__(
        self, dispatcher: CameraCommandDispatcher,
        host: str = "127.0.0.1", port: int = 8765, token: str = "",
        *, tracking: TrackingCoordinator | None = None,
        companion: CompanionMonitor | None = None,
    ) -> None:
        if host != "127.0.0.1" and len(token) < 16:
            raise ValueError("A bearer token of at least 16 characters is required for LAN access.")
        if not 0 <= port <= 65535:
            raise ValueError("Invalid API port.")
        self.host = host
        self.token = token
        self._server = ThreadingHTTPServer(
            (host, port), _handler_for(dispatcher, token, tracking, companion)
        )
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, daemon=True, name="visca-http-api"
        )

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=2)
        self._server.server_close()
