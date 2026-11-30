"""Generic Bitfocus Companion variable polling and button routing."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import queue
import re
import threading
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen


VARIABLE_PATTERN = re.compile(r"^\$\(([^():]+):([^()]+)\)$")
ACTION_PATTERN = re.compile(r"^\d+/\d+/\d+$")
TALLY_GROUPS = ("program", "preview", "monitor")


def normalize_value(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip()


@dataclass
class CompanionConfig:
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8000"
    poll_interval_ms: int = 500
    operator_mode: str = "single"
    program_variable: str = ""
    preview_variable: str = ""
    monitor_variable: str = ""
    matches: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    individual_variables: dict[str, dict[str, str]] = field(default_factory=dict)
    individual_values: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    preview_actions: dict[str, str] = field(default_factory=dict)
    program_cut_actions: dict[str, str] = field(default_factory=dict)
    program_transition_actions: dict[str, str] = field(default_factory=dict)
    monitor_actions: dict[str, str] = field(default_factory=dict)
    controller_buttons: dict[int, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> CompanionConfig:
        if not isinstance(data, dict):
            return cls()
        base_url = str(data.get("base_url") or cls.base_url).rstrip("/")
        parsed = urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            base_url = cls.base_url
        try:
            interval = max(200, min(5000, int(data.get("poll_interval_ms", 500))))
        except (TypeError, ValueError):
            interval = 500
        mode = data.get("operator_mode", "single")
        if mode not in ("single", "split"):
            mode = "single"
        raw_matches = data.get("matches", {})
        matches = {}
        if isinstance(raw_matches, dict):
            for camera_id, groups in raw_matches.items():
                if not isinstance(groups, dict):
                    continue
                matches[str(camera_id)] = {
                    group: [str(value).strip() for value in values if str(value).strip()]
                    for group, values in groups.items()
                    if group in ("program", "preview", "monitor") and isinstance(values, list)
                }
        def actions(key: str) -> dict[str, str]:
            raw = data.get(key, {})
            if not isinstance(raw, dict):
                return {}
            return {
                str(camera_id): str(location)
                for camera_id, location in raw.items() if ACTION_PATTERN.fullmatch(str(location))
            }
        controller_buttons = {}
        raw_buttons = data.get("controller_buttons", {})
        if isinstance(raw_buttons, dict):
            for raw_index, raw_location in raw_buttons.items():
                try:
                    index = int(raw_index)
                except (TypeError, ValueError):
                    continue
                location = str(raw_location).strip()
                if 0 <= index < 128 and ACTION_PATTERN.fullmatch(location):
                    controller_buttons[index] = location
        raw_individual = data.get("individual_variables", {})
        individual = {}
        if isinstance(raw_individual, dict):
            for camera_id, groups in raw_individual.items():
                if isinstance(groups, dict):
                    individual[str(camera_id)] = {
                        group: str(reference).strip() for group, reference in groups.items()
                        if group in TALLY_GROUPS and str(reference).strip()
                    }
        raw_values = data.get("individual_values", {})
        individual_values = {}
        if isinstance(raw_values, dict):
            for camera_id, groups in raw_values.items():
                if isinstance(groups, dict):
                    individual_values[str(camera_id)] = {
                        group: [str(value).strip() for value in values if str(value).strip()]
                        for group, values in groups.items()
                        if group in TALLY_GROUPS and isinstance(values, list)
                    }
        # Accept profiles produced by the initial program-only flag implementation.
        legacy_variables = data.get("individual_program_variables", {})
        if isinstance(legacy_variables, dict):
            for camera_id, reference in legacy_variables.items():
                if str(reference).strip():
                    individual.setdefault(str(camera_id), {})["program"] = str(reference).strip()
        legacy_values = data.get("individual_program_values", {})
        if isinstance(legacy_values, dict):
            for camera_id, values in legacy_values.items():
                if isinstance(values, list):
                    individual_values.setdefault(str(camera_id), {})["program"] = [
                        str(value).strip() for value in values if str(value).strip()
                    ]
        return cls(
            enabled=bool(data.get("enabled", False)),
            base_url=base_url,
            poll_interval_ms=interval,
            operator_mode=mode,
            program_variable=str(data.get("program_variable") or "").strip(),
            preview_variable=str(data.get("preview_variable") or "").strip(),
            monitor_variable=str(data.get("monitor_variable") or "").strip(),
            matches=matches,
            individual_variables=individual,
            individual_values=individual_values,
            preview_actions=actions("preview_actions"),
            program_cut_actions=actions("program_cut_actions"),
            program_transition_actions=actions("program_transition_actions"),
            monitor_actions=actions("monitor_actions"),
            controller_buttons=controller_buttons,
        )


class CompanionClient:
    def __init__(self, base_url: str, timeout: float = 0.6) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def read_variable(self, reference: str) -> object:
        match = VARIABLE_PATTERN.fullmatch(reference.strip())
        if not match:
            raise ValueError("Use a Companion variable such as $(camera:program).")
        label, name = match.groups()
        if label == "custom":
            path = f"/api/custom-variable/{quote(name, safe='')}/value"
        else:
            path = f"/api/variable/{quote(label, safe='')}/{quote(name, safe='')}/value"
        with urlopen(Request(self.base_url + path), timeout=self.timeout) as response:
            text = response.read(16384).decode("utf-8").strip()
            content_type = response.headers.get("Content-Type", "")
        if "json" in content_type.lower():
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                pass
        return text

    def press(self, location: str) -> None:
        if not ACTION_PATTERN.fullmatch(location):
            raise ValueError("Companion action must be page/row/column.")
        request = Request(
            self.base_url + f"/api/location/{location}/press",
            data=b"", method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            response.read(1024)

    def ping(self) -> None:
        with urlopen(Request(self.base_url + "/api/connections"), timeout=self.timeout) as response:
            response.read(1024)


class CompanionMonitor:
    def __init__(
        self, config: CompanionConfig,
        client_factory=CompanionClient,
    ) -> None:
        self.config = config
        self._client = client_factory(config.base_url)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._actions: queue.Queue[str] = queue.Queue(maxsize=16)
        self._connected = False
        self._error = ""
        self._action_error = ""
        self._values: dict[str, object] = {
            "program": None, "preview": None, "monitor": None,
            "individual": {group: {} for group in TALLY_GROUPS},
        }
        self._matched: dict[str, set[str]] = {"program": set(), "preview": set(), "monitor": set()}

    def start(self) -> None:
        if not self.config.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True, name="companion-monitor")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                while True:
                    location = self._actions.get_nowait()
                    self._client.press(location)
                    with self._lock:
                        self._action_error = ""
            except queue.Empty:
                pass
            except (OSError, ValueError) as exc:
                with self._lock:
                    self._action_error = f"Action failed: {exc}"
            self.poll_once()
            self._stop_event.wait(self.config.poll_interval_ms / 1000.0)

    def poll_once(self) -> None:
        refs = {
            "program": self.config.program_variable,
            "preview": self.config.preview_variable,
            "monitor": self.config.monitor_variable,
        }
        if not any(refs.values()) and not any(self.config.individual_variables.values()):
            try:
                self._client.ping()
            except (OSError, ValueError) as exc:
                with self._lock:
                    self._connected = False
                    self._error = str(exc)
                    self._values = {
                        "program": None, "preview": None, "monitor": None,
                        "individual": {group: {} for group in TALLY_GROUPS},
                    }
                    self._matched = {group: set() for group in TALLY_GROUPS}
                return
            with self._lock:
                self._connected = True
                self._error = self._action_error
            return
        values: dict[str, object] = {}
        errors = []
        succeeded = 0
        for group, reference in refs.items():
            if self._stop_event.is_set():
                return
            try:
                values[group] = self._client.read_variable(reference) if reference else None
                succeeded += bool(reference)
            except (OSError, ValueError) as exc:
                values[group] = None
                errors.append(f"{group}: {exc}")
        individual = {group: {} for group in TALLY_GROUPS}
        for camera_id, groups in self.config.individual_variables.items():
            for group, reference in groups.items():
                if self._stop_event.is_set():
                    return
                if group not in TALLY_GROUPS or not reference:
                    continue
                try:
                    individual[group][camera_id] = self._client.read_variable(reference)
                    succeeded += 1
                except (OSError, ValueError) as exc:
                    individual[group][camera_id] = None
                    errors.append(f"{group} camera {camera_id}: {exc}")
        values["individual"] = individual
        matched = {"program": set(), "preview": set(), "monitor": set()}
        for camera_id, groups in self.config.matches.items():
            for group, aliases in groups.items():
                value = normalize_value(values.get(group))
                if value is not None and value in {normalize_value(alias) for alias in aliases}:
                    matched[group].add(camera_id)
        for group, readings in individual.items():
            for camera_id, value in readings.items():
                live_values = self.config.individual_values.get(camera_id, {}).get(
                    group, ["true", "1", "on"]
                )
                if normalize_value(value) in {normalize_value(alias) for alias in live_values}:
                    matched[group].add(camera_id)
        with self._lock:
            self._connected = succeeded > 0
            self._error = "; ".join([*errors, self._action_error] if self._action_error else errors)
            self._values = values
            self._matched = matched

    def route_selection(self, camera_id: str) -> None:
        locations = (
            self.config.preview_actions if self.config.operator_mode == "single"
            else self.config.monitor_actions
        )
        location = locations.get(camera_id)
        if not self.config.enabled or not location:
            return
        try:
            self._actions.put_nowait(location)
        except queue.Full:
            with self._lock:
                self._action_error = "Companion action queue is full."
                self._error = self._action_error

    def switch_camera(self, camera_id: str, mode: str) -> str:
        """Queue an explicitly mapped program switch for one camera."""
        if mode not in ("cut", "transition"):
            raise ValueError("Switch mode must be cut or transition.")
        locations = (
            self.config.program_cut_actions if mode == "cut"
            else self.config.program_transition_actions
        )
        return self._queue_required(camera_id, mode, locations)

    def preview_camera(self, camera_id: str) -> str:
        """Queue the camera's explicit Companion preview button."""
        return self._queue_required(camera_id, "preview", self.config.preview_actions)

    def press_button(self, location: str) -> str:
        """Queue a physical controller's mapped Companion button press."""
        if not self.config.enabled:
            raise ValueError("Enable Companion integration before using controller mappings.")
        if not ACTION_PATTERN.fullmatch(location):
            raise ValueError("Companion action must be page/row/column.")
        self._enqueue_action(location)
        return location

    def _queue_required(self, camera_id: str, action: str, locations: dict[str, str]) -> str:
        if not self.config.enabled:
            raise ValueError("Enable Companion integration before switching cameras.")
        location = locations.get(camera_id)
        if not location:
            raise ValueError(f"Set the Companion {action} button for this camera.")
        self._enqueue_action(location)
        return location

    def _enqueue_action(self, location: str) -> None:
        try:
            self._actions.put_nowait(location)
        except queue.Full as exc:
            with self._lock:
                self._action_error = "Companion action queue is full."
                self._error = self._action_error
            raise RuntimeError(self._action_error) from exc

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "enabled": self.config.enabled,
                "connected": self._connected,
                "error": self._error,
                "operator_mode": self.config.operator_mode,
                "values": dict(self._values),
                "matched": {group: sorted(ids) for group, ids in self._matched.items()},
            }
