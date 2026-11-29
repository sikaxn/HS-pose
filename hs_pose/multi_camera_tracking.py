"""Lazy, shared pose inference with independent target locks per camera."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Callable

from hs_pose.command_dispatcher import CameraCommandDispatcher
from hs_pose.constants import POSE_MODEL_PATH
from hs_pose.multi_visca import Motion


class PoseModel:
    """Load the existing pose weight only after the operator enables AI."""

    def __init__(self) -> None:
        if not POSE_MODEL_PATH.exists():
            raise FileNotFoundError(f"Pose model missing: {POSE_MODEL_PATH}")
        from ultralytics import YOLO  # This import and model load stay off the startup path.

        self.model = YOLO(str(POSE_MODEL_PATH))

    def detect(self, frame, _camera_id: str) -> list[tuple[float, float, float, float, float]]:
        result = self.model.predict(frame, imgsz=640, conf=0.35, classes=[0], verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        height, width = frame.shape[:2]
        coordinates = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        return [
            (
                max(0.0, min(1.0, float(box[0]) / width)),
                max(0.0, min(1.0, float(box[1]) / height)),
                max(0.0, min(1.0, float(box[2]) / width)),
                max(0.0, min(1.0, float(box[3]) / height)),
                float(score),
            )
            for box, score in zip(coordinates, scores)
        ]


@dataclass
class Candidate:
    id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    seen_at: float


@dataclass
class CameraTrackingState:
    candidates: dict[int, Candidate] = field(default_factory=dict)
    visible_ids: set[int] = field(default_factory=set)
    selected_candidate_id: int | None = None
    target_id: int | None = None
    anchor: tuple[float, float, float] | None = None
    ai_token: int | None = None
    status: str = "idle"
    last_frame_at: float = 0.0
    last_inferred_at: float = 0.0
    inference_fps: float = 0.0
    next_id: int = 1


class TrackingCoordinator:
    def __init__(
        self, dispatcher: CameraCommandDispatcher,
        model_factory: Callable[[], object] = PoseModel,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.dispatcher = dispatcher
        self._model_factory = model_factory
        self._clock = clock
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sources: dict[str, object] = {}
        self._states: dict[str, CameraTrackingState] = {}
        self._selected_id: str | None = None
        self._program_ids: set[str] = set()
        self._enabled = False
        self._model_status = "off"
        self._error = ""
        self._pan_limit = 8
        self._zoom_limit = 2

    def configure_cameras(self, camera_ids: list[str]) -> None:
        with self._lock:
            valid = set(camera_ids)
            for camera_id in list(self._states):
                if camera_id not in valid:
                    self._release_locked(camera_id)
                    self._states.pop(camera_id, None)
                    self._sources.pop(camera_id, None)
            for camera_id in camera_ids:
                self._states.setdefault(camera_id, CameraTrackingState())

    def set_source(self, camera_id: str, frame_buffer: object) -> None:
        with self._lock:
            self._sources[camera_id] = frame_buffer

    def remove_source(self, camera_id: str) -> None:
        with self._lock:
            self._sources.pop(camera_id, None)
            state = self._states.get(camera_id)
            if state:
                try:
                    self._release_locked(camera_id)
                finally:
                    state.candidates.clear()
                    state.visible_ids.clear()
                    state.selected_candidate_id = None
                    state.status = "preview unavailable"

    def reset_camera(self, camera_id: str) -> None:
        with self._lock:
            state = self._states.get(camera_id)
            if state is None:
                return
            try:
                self._release_locked(camera_id)
            finally:
                state.candidates.clear()
                state.visible_ids.clear()
                state.selected_candidate_id = None
                state.last_frame_at = 0.0
                state.last_inferred_at = 0.0

    def set_selected(self, camera_id: str | None) -> None:
        with self._lock:
            self._selected_id = camera_id

    def set_program(self, camera_ids: set[str]) -> None:
        with self._lock:
            self._program_ids = set(camera_ids)

    def set_speed_limits(self, pan: int, zoom: int) -> None:
        with self._lock:
            self._pan_limit = max(1, min(24, pan))
            self._zoom_limit = max(0, min(7, zoom))

    def start(self) -> None:
        with self._lock:
            if self._enabled:
                return
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Previous inference worker is still stopping.")
            self._enabled = True
            self._error = ""
            self._model_status = "loading"
            self._stop_event = threading.Event()
            self._thread = threading.Thread(target=self._run, daemon=True, name="pose-inference")
            self._thread.start()

    def stop(self) -> None:
        errors = []
        with self._lock:
            self._enabled = False
            self._stop_event.set()
            for camera_id in list(self._states):
                try:
                    self._release_locked(camera_id)
                except OSError as exc:
                    errors.append(exc)
            self._model_status = "off"
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        if errors:
            raise errors[0]

    def _run(self) -> None:
        stop_event = self._stop_event
        try:
            model = self._model_factory()
        except Exception as exc:
            with self._lock:
                self._enabled = False
                self._model_status = "error"
                self._error = str(exc)
            return
        with self._lock:
            if stop_event.is_set():
                return
            self._model_status = "ready"
        timestamps: dict[str, float] = {}
        while not stop_event.is_set():
            with self._lock:
                work = []
                now = self._clock()
                for camera_id, source in self._sources.items():
                    state = self._states.get(camera_id)
                    if state is None:
                        continue
                    if state.ai_token is not None and not self.dispatcher.ai_token_valid(camera_id, state.ai_token):
                        state.ai_token = None
                        state.target_id = None
                        state.anchor = None
                        state.status = "manual override"
                    if state.ai_token is None and camera_id != self._selected_id:
                        continue
                    interval = 1 / (15 if camera_id in self._program_ids else
                                    12 if camera_id == self._selected_id else 5)
                    if now - state.last_inferred_at >= interval:
                        work.append((camera_id, source))
                work.sort(key=lambda item: (
                    item[0] not in self._program_ids, item[0] != self._selected_id,
                ))
                pan_limit, zoom_limit = self._pan_limit, self._zoom_limit
            for camera_id, source in work:
                if stop_event.is_set():
                    break
                latest = source.get_latest(after_timestamp=timestamps.get(camera_id))
                if latest is None:
                    try:
                        self._check_stale(camera_id)
                    except OSError as exc:
                        with self._lock:
                            self._error = f"VISCA stop failed: {exc}"
                            self._model_status = "error"
                            self._enabled = False
                        stop_event.set()
                        break
                    continue
                frame, timestamp = latest
                timestamps[camera_id] = timestamp
                try:
                    detections = model.detect(frame, camera_id)
                except Exception as exc:
                    with self._lock:
                        self._error = str(exc)
                        self._model_status = "error"
                        self._enabled = False
                    stop_event.set()
                    break
                if stop_event.is_set():
                    break
                with self._lock:
                    if self._sources.get(camera_id) is not source:
                        continue
                try:
                    self.accept_detections(camera_id, detections, timestamp, pan_limit, zoom_limit)
                except OSError as exc:
                    with self._lock:
                        self._error = f"VISCA tracking command failed: {exc}"
                        self._model_status = "error"
                        self._enabled = False
                    stop_event.set()
                    break
            stop_event.wait(0.01)
        if self._model_status == "error":
            with self._lock:
                for camera_id in list(self._states):
                    try:
                        self._release_locked(camera_id)
                    except OSError as exc:
                        self._error += f"; camera {camera_id} stop failed: {exc}"

    def _check_stale(self, camera_id: str) -> None:
        with self._lock:
            state = self._states.get(camera_id)
            if state and state.ai_token is not None and self._clock() - state.last_frame_at > 0.7:
                self.dispatcher.move_ai(camera_id, state.ai_token, Motion())
                state.visible_ids.clear()
                state.status = "preview unavailable"

    def accept_detections(
        self, camera_id: str,
        detections: list[tuple[float, float, float, float, float]],
        timestamp: float | None = None,
        pan_limit: int | None = None,
        zoom_limit: int | None = None,
    ) -> None:
        """Apply one inference result; also usable with a synthetic detector in tests."""
        with self._lock:
            state = self._states.get(camera_id)
            if state is None:
                return
            now = self._clock()
            elapsed = now - state.last_inferred_at if state.last_inferred_at else 0
            state.inference_fps = 1 / elapsed if elapsed > 0 else 0
            state.last_inferred_at = now
            state.last_frame_at = now if timestamp is None else timestamp
            visible_ids = self._assign_candidates(state, detections, now)
            state.visible_ids = visible_ids
            token = state.ai_token
            if token is None:
                state.status = "select target" if state.visible_ids else "no people"
                return
            if not self.dispatcher.ai_token_valid(camera_id, token):
                state.ai_token = None
                state.target_id = None
                state.anchor = None
                state.status = "manual override"
                return
            target = state.candidates.get(state.target_id)
            if target is None or state.target_id not in visible_ids:
                self.dispatcher.move_ai(camera_id, token, Motion())
                state.status = "target lost"
                return
            motion = self._motion(
                target.bbox, state.anchor,
                pan_limit or self._pan_limit,
                self._zoom_limit if zoom_limit is None else zoom_limit,
                camera_id in self._program_ids,
            )
            self.dispatcher.move_ai(camera_id, token, motion)
            state.status = "tracking"

    @staticmethod
    def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

    def _assign_candidates(
        self, state: CameraTrackingState,
        detections: list[tuple[float, float, float, float, float]], now: float,
    ) -> set[int]:
        old = {
            key: candidate for key, candidate in state.candidates.items()
            if now - candidate.seen_at <= 2.0
        }
        remaining = set(old)
        updated: dict[int, Candidate] = {}
        for x1, y1, x2, y2, confidence in sorted(detections, key=lambda d: d[4], reverse=True):
            bbox = (x1, y1, x2, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            center = self._center(bbox)
            matches = [
                (sum((a - b) ** 2 for a, b in zip(center, self._center(old[key].bbox))), key)
                for key in remaining
            ]
            distance, match_id = min(matches) if matches else (1.0, None)
            if distance > 0.15 ** 2:
                match_id = None
            if match_id is None:
                match_id = state.next_id
                state.next_id += 1
            remaining.discard(match_id)
            updated[match_id] = Candidate(match_id, bbox, confidence, now)
        state.candidates = {**{key: old[key] for key in remaining}, **updated}
        return set(updated)

    @staticmethod
    def _motion(
        bbox: tuple[float, float, float, float],
        anchor: tuple[float, float, float],
        pan_limit: int, zoom_limit: int, live: bool,
    ) -> Motion:
        center_x, center_y = TrackingCoordinator._center(bbox)
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        error_x, error_y = center_x - anchor[0], center_y - anchor[1]
        limit = max(1, round(pan_limit * (0.6 if live else 1.0)))

        def axis(error: float) -> tuple[int, int]:
            if abs(error) <= 0.04:
                return 3, 1
            return (2 if error > 0 else 1), max(1, min(limit, round(abs(error) / 0.3 * limit)))

        pan_dir, pan_speed = axis(error_x)
        tilt_dir, tilt_speed = axis(error_y)
        tilt_speed = min(20, tilt_speed)
        area_deadzone = max(0.01, anchor[2] * 0.15)
        if zoom_limit > 0 and abs(area - anchor[2]) > area_deadzone:
            zoom_dir = "out" if area > anchor[2] else "in"
            zoom_speed = max(1, min(zoom_limit, round(abs(area - anchor[2]) / 0.15 * zoom_limit)))
        else:
            zoom_dir, zoom_speed = "stop", 0
        return Motion(pan_dir, tilt_dir, pan_speed, tilt_speed, zoom_dir, zoom_speed)

    def choose_at(self, camera_id: str, x: float, y: float) -> int | None:
        with self._lock:
            state = self._states.get(camera_id)
            if state is None:
                return None
            visible = [
                candidate for candidate in state.candidates.values()
                if candidate.id in state.visible_ids and self._clock() - candidate.seen_at < 1.5
            ]
            containing = [
                candidate for candidate in visible
                if candidate.bbox[0] <= x <= candidate.bbox[2]
                and candidate.bbox[1] <= y <= candidate.bbox[3]
            ]
            if not containing:
                return None
            candidate = min(
                containing,
                key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]),
            )
            state.selected_candidate_id = candidate.id
            return candidate.id

    def cycle(self, camera_id: str, direction: int) -> int | None:
        with self._lock:
            state = self._states.get(camera_id)
            if state is None:
                return None
            candidates = sorted(
                (item for item in state.candidates.values()
                 if item.id in state.visible_ids and self._clock() - item.seen_at < 1.5),
                key=lambda item: self._center(item.bbox)[0],
            )
            if not candidates:
                return None
            ids = [item.id for item in candidates]
            index = ids.index(state.selected_candidate_id) if state.selected_candidate_id in ids else -1
            state.selected_candidate_id = ids[(index + direction) % len(ids)]
            return state.selected_candidate_id

    def confirm(self, camera_id: str) -> int:
        with self._lock:
            state = self._states.get(camera_id)
            if not self._enabled or self._model_status != "ready" or state is None:
                raise ValueError("Enable AI tracking and wait for a live preview first.")
            candidate = state.candidates.get(state.selected_candidate_id)
            if (candidate is None or candidate.id not in state.visible_ids
                    or self._clock() - candidate.seen_at > 1.5):
                raise ValueError("Select a current person before tracking.")
            center_x, center_y = self._center(candidate.bbox)
            area = (candidate.bbox[2] - candidate.bbox[0]) * (candidate.bbox[3] - candidate.bbox[1])
            if state.ai_token is not None:
                self.dispatcher.end_ai(camera_id, state.ai_token)
            state.ai_token = self.dispatcher.begin_ai(camera_id)
            state.target_id = candidate.id
            state.anchor = (center_x, center_y, area)
            state.status = "tracking"
            return candidate.id

    def release(self, camera_id: str) -> None:
        with self._lock:
            self._release_locked(camera_id)

    def release_all(self) -> None:
        with self._lock:
            for camera_id in list(self._states):
                self._release_locked(camera_id)

    def _release_locked(self, camera_id: str) -> None:
        state = self._states.get(camera_id)
        if state is None:
            return
        try:
            if state.ai_token is not None:
                self.dispatcher.end_ai(camera_id, state.ai_token)
        finally:
            state.ai_token = None
            state.target_id = None
            state.anchor = None
            state.status = "idle"

    def snapshot(self, camera_id: str | None = None) -> dict:
        with self._lock:
            result = {
                "enabled": self._enabled,
                "model_status": self._model_status,
                "error": self._error,
                "cameras": {},
            }
            for key, state in self._states.items():
                if camera_id is not None and key != camera_id:
                    continue
                if state.ai_token is not None and not self.dispatcher.ai_token_valid(key, state.ai_token):
                    state.ai_token = None
                    state.target_id = None
                    state.anchor = None
                    state.status = "manual override"
                result["cameras"][key] = {
                    "status": state.status,
                    "target_id": state.target_id,
                    "selected_candidate_id": state.selected_candidate_id,
                    "inference_fps": round(state.inference_fps, 1),
                    "candidates": [
                        {"id": candidate.id, "bbox": candidate.bbox, "confidence": round(candidate.confidence, 3)}
                        for candidate in state.candidates.values()
                        if candidate.id in state.visible_ids and self._clock() - candidate.seen_at < 1.5
                    ],
                }
            return result
