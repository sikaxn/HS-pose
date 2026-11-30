"""Lazy, shared pose inference with independent target locks per camera."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Callable

from hs_pose.command_dispatcher import CameraCommandDispatcher
from hs_pose.constants import POSE_MODEL_PATH
from hs_pose.multi_visca import Motion


POSE_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
    (13, 15), (12, 14), (14, 16),
)


class PoseModel:
    """Load the existing pose weight only after the operator enables AI."""

    def __init__(self) -> None:
        if not POSE_MODEL_PATH.exists():
            raise FileNotFoundError(f"Pose model missing: {POSE_MODEL_PATH}")
        from ultralytics import YOLO  # This import and model load stay off the startup path.

        self.model = YOLO(str(POSE_MODEL_PATH))

    def detect(self, frame, _camera_id: str) -> list[tuple]:
        result = self.model.predict(frame, imgsz=640, conf=0.35, classes=[0], verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        height, width = frame.shape[:2]
        coordinates = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        keypoints = getattr(result, "keypoints", None)
        points = keypoints.xy.cpu().numpy() if keypoints is not None and keypoints.xy is not None else None
        confidence = (
            keypoints.conf.cpu().numpy()
            if keypoints is not None and keypoints.conf is not None else None
        )
        return [
            (
                max(0.0, min(1.0, float(box[0]) / width)),
                max(0.0, min(1.0, float(box[1]) / height)),
                max(0.0, min(1.0, float(box[2]) / width)),
                max(0.0, min(1.0, float(box[3]) / height)),
                float(score),
                tuple(
                    (float(point[0]) / width, float(point[1]) / height,
                     float(confidence[index][joint]) if confidence is not None else 1.0)
                    for joint, point in enumerate(points[index])
                ) if points is not None and index < len(points) else (),
            )
            for index, (box, score) in enumerate(zip(coordinates, scores))
        ]


@dataclass
class Candidate:
    id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    seen_at: float
    keypoints: tuple[tuple[float, float, float], ...] = ()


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
    manual_paused: bool = False
    resume_requested: bool = False
    face_embedding: object | None = None
    face_status: str = "off"
    last_face_attempt: float = 0.0
    face_revision: int = 0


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
        self._anchor_mode = "full_body"
        self._sensitivity = 50
        self._show_skeleton = False
        self._use_zoom = True
        self._use_face = False
        self._face_recognizer = None
        self._face_thread: threading.Thread | None = None
        self._face_generation = 0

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

    def set_options(
        self, *, use_face: bool, anchor_mode: str, sensitivity: int,
        show_skeleton: bool, use_zoom: bool,
    ) -> None:
        if anchor_mode not in ("head", "half_body", "full_body"):
            raise ValueError("Unknown tracking anchor mode")
        with self._lock:
            anchor_changed = anchor_mode != self._anchor_mode
            face_changed = bool(use_face) != self._use_face
            self._anchor_mode = anchor_mode
            self._sensitivity = max(1, min(100, int(sensitivity)))
            self._show_skeleton = bool(show_skeleton)
            self._use_zoom = bool(use_zoom)
            self._use_face = bool(use_face)
            for state in self._states.values():
                if anchor_changed and state.target_id in state.visible_ids:
                    target = state.candidates.get(state.target_id)
                    if target is not None:
                        state.anchor = self._anchor_measure(target.bbox, anchor_mode)
                if face_changed:
                    state.face_revision += 1
                    state.face_embedding = None
                    state.last_face_attempt = 0.0
                    state.face_status = "waiting" if self._use_face else "off"

    def reset_face(self, camera_id: str) -> None:
        with self._lock:
            state = self._states.get(camera_id)
            if state is not None:
                state.face_revision += 1
                state.face_embedding = None
                state.last_face_attempt = 0.0
                state.face_status = "waiting" if self._use_face else "off"

    def pause_for_manual(self, camera_id: str) -> bool:
        """Yield PTZ to the joystick without forgetting the selected person."""
        with self._lock:
            state = self._states.get(camera_id)
            if not self._enabled or state is None or state.target_id is None:
                return False
            if state.ai_token is not None:
                self.dispatcher.end_ai(camera_id, state.ai_token)
                state.ai_token = None
            state.manual_paused = True
            state.resume_requested = False
            state.status = "manual control"
            return True

    def resume_after_manual(self, camera_id: str) -> bool:
        """Reacquire the same person after the joystick rests at neutral."""
        with self._lock:
            state = self._states.get(camera_id)
            if state is None or not state.manual_paused:
                return False
            state.manual_paused = False
            state.resume_requested = True
            self._try_resume_locked(camera_id, state)
            return True

    def _try_resume_locked(self, camera_id: str, state: CameraTrackingState) -> bool:
        target = state.candidates.get(state.target_id)
        if (not self._enabled or self._model_status != "ready"
                or target is None or state.target_id not in state.visible_ids
                or self._clock() - target.seen_at > 0.5):
            state.status = "waiting for target"
            return False
        state.anchor = self._anchor_measure(target.bbox, self._anchor_mode)
        state.ai_token = self.dispatcher.begin_ai(camera_id)
        state.resume_requested = False
        state.status = "tracking"
        return True

    def start(self) -> None:
        with self._lock:
            if self._enabled:
                return
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Previous inference worker is still stopping.")
            self._enabled = True
            self._face_generation += 1
            self._error = ""
            self._model_status = "loading"
            self._stop_event = threading.Event()
            self._thread = threading.Thread(target=self._run, daemon=True, name="pose-inference")
            self._thread.start()

    def stop(self) -> None:
        errors = []
        with self._lock:
            self._enabled = False
            self._face_generation += 1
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
                        state.manual_paused = False
                        state.resume_requested = False
                        state.status = "manual override"
                    if (state.ai_token is None and not state.manual_paused
                            and not state.resume_requested and camera_id != self._selected_id):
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
                    self._process_face(camera_id, frame)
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
        detections: list[tuple],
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
                if state.manual_paused:
                    state.status = "manual control"
                elif state.resume_requested:
                    self._try_resume_locked(camera_id, state)
                else:
                    state.status = "select target" if state.visible_ids else "no people"
                return
            if not self.dispatcher.ai_token_valid(camera_id, token):
                state.ai_token = None
                state.target_id = None
                state.anchor = None
                state.manual_paused = False
                state.resume_requested = False
                state.status = "manual override"
                return
            target = state.candidates.get(state.target_id)
            if target is None or state.target_id not in visible_ids:
                self.dispatcher.move_ai(camera_id, token, Motion())
                state.status = "target lost"
                return
            motion = self._motion(
                target.bbox, state.anchor, self._anchor_mode, self._sensitivity,
                pan_limit or self._pan_limit,
                (self._zoom_limit if zoom_limit is None else zoom_limit) if self._use_zoom else 0,
                camera_id in self._program_ids,
            )
            self.dispatcher.move_ai(camera_id, token, motion)
            state.status = "tracking"

    def _process_face(self, camera_id: str, frame) -> None:
        """Schedule optional identity work without blocking pose inference."""
        with self._lock:
            if self._face_thread is not None and self._face_thread.is_alive():
                return
            state = self._states.get(camera_id)
            if not self._enabled or not self._use_face or state is None or state.target_id is None:
                return
            if state.face_status.startswith("unavailable"):
                return
            now = self._clock()
            target_id = state.target_id
            target = state.candidates.get(target_id)
            target_visible = target_id in state.visible_ids and target is not None
            if state.face_embedding is None:
                if not target_visible or now - state.last_face_attempt < 1.0:
                    return
                action = "learn"
                bbox = target.bbox
                embedding = None
                poses = []
            else:
                if target_visible or not state.visible_ids or now - state.last_face_attempt < 0.8:
                    return
                action = "match"
                bbox = None
                embedding = state.face_embedding
                poses = [
                    (candidate.id, candidate.bbox)
                    for candidate in state.candidates.values()
                    if candidate.id in state.visible_ids
                ]
            state.last_face_attempt = now
            generation = self._face_generation
            revision = state.face_revision
            self._face_thread = threading.Thread(
                target=self._run_face_task,
                args=(camera_id, frame, action, bbox, embedding, poses, target_id, generation, revision),
                name="face-identity", daemon=True,
            )
            self._face_thread.start()

    def _run_face_task(
        self, camera_id: str, frame, action: str, bbox, embedding,
        poses: list, target_id: int, generation: int, revision: int,
    ) -> None:
        if self._face_recognizer is None:
            try:
                from hs_pose.face_recognizer import InsightFaceRecognizer

                self._face_recognizer = InsightFaceRecognizer()
            except Exception as exc:
                with self._lock:
                    state = self._states.get(camera_id)
                    if (state is not None and generation == self._face_generation
                            and revision == state.face_revision):
                        state.face_status = f"unavailable: {exc}"
                return
        recognizer = self._face_recognizer
        height, width = frame.shape[:2]
        error = None
        learned = None
        match_id = None
        try:
            if action == "learn":
                pixel_box = [bbox[0] * width, bbox[1] * height,
                             bbox[2] * width, bbox[3] * height]
                learned, _crop = recognizer.learn_from_pose_bbox(frame, pixel_box)
            else:
                pose_data = [
                    {"track_id": candidate_id,
                     "bbox": [box[0] * width, box[1] * height,
                              box[2] * width, box[3] * height]}
                    for candidate_id, box in poses
                ]
                match = recognizer.find_pose_for_identity(frame, pose_data, embedding)
                if match is not None:
                    match_id = int(match["track_id"])
            error = recognizer.load_error
        except Exception as exc:
            error = str(exc)

        with self._lock:
            state = self._states.get(camera_id)
            if (state is None or not self._enabled or not self._use_face
                    or state.target_id != target_id or generation != self._face_generation
                    or state.face_revision != revision):
                return
            state.last_face_attempt = self._clock()
            if error:
                state.face_status = f"unavailable: {error}"
                return
            if action == "learn":
                if learned is not None:
                    state.face_embedding = learned
                    state.face_status = "learned"
                else:
                    state.face_status = "waiting"
            elif match_id is not None and match_id in state.visible_ids:
                state.target_id = match_id
                state.selected_candidate_id = match_id
                state.face_status = "reacquired"
                if state.resume_requested:
                    self._try_resume_locked(camera_id, state)
                elif not state.manual_paused:
                    state.status = "face reacquired"

    @staticmethod
    def _center(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
        return (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

    def _assign_candidates(
        self, state: CameraTrackingState,
        detections: list[tuple], now: float,
    ) -> set[int]:
        old = {
            key: candidate for key, candidate in state.candidates.items()
            if now - candidate.seen_at <= 2.0
        }
        remaining = set(old)
        updated: dict[int, Candidate] = {}
        for detection in sorted(detections, key=lambda d: d[4], reverse=True):
            x1, y1, x2, y2, confidence = detection[:5]
            keypoints = tuple(detection[5]) if len(detection) > 5 else ()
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
            updated[match_id] = Candidate(match_id, bbox, confidence, now, keypoints)
        state.candidates = {**{key: old[key] for key in remaining}, **updated}
        return set(updated)

    @staticmethod
    def _anchor_measure(
        bbox: tuple[float, float, float, float], mode: str,
    ) -> tuple[float, float, float]:
        x1, y1, x2, y2 = bbox
        width, height = x2 - x1, y2 - y1
        if mode == "head":
            x1 += 0.2 * width
            x2 -= 0.2 * width
            y2 = y1 + 0.35 * height
        elif mode == "half_body":
            x1 += 0.1 * width
            x2 -= 0.1 * width
            y2 = y1 + 0.6 * height
        return (x1 + x2) / 2, (y1 + y2) / 2, max(0.0, (x2 - x1) * (y2 - y1))

    @staticmethod
    def _motion(
        bbox: tuple[float, float, float, float],
        anchor: tuple[float, float, float],
        anchor_mode: str, sensitivity: int,
        pan_limit: int, zoom_limit: int, live: bool,
    ) -> Motion:
        center_x, center_y, area = TrackingCoordinator._anchor_measure(bbox, anchor_mode)
        error_x, error_y = center_x - anchor[0], center_y - anchor[1]
        limit = max(1, round(pan_limit * (0.6 if live else 1.0)))
        sensitivity_01 = max(0.01, min(1.0, sensitivity / 100))
        deadband = max(0.01, 0.08 - 0.08 * sensitivity_01)

        def axis(error: float) -> tuple[int, int]:
            if abs(error) <= deadband:
                return 3, 1
            normalized = min(1.0, (abs(error) - deadband) / max(0.001, 0.5 - deadband))
            scaled = normalized ** (0.85 - 0.45 * sensitivity_01)
            speed = max(1, min(limit, round(1 + scaled * (limit - 1))))
            return (2 if error > 0 else 1), speed

        pan_dir, pan_speed = axis(error_x)
        tilt_dir, tilt_speed = axis(error_y)
        tilt_speed = min(20, tilt_speed)
        area_deadzone = max(0.01, anchor[2] * (0.25 - 0.15 * sensitivity_01))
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
            if state.ai_token is not None:
                self.dispatcher.end_ai(camera_id, state.ai_token)
            state.ai_token = self.dispatcher.begin_ai(camera_id)
            state.target_id = candidate.id
            state.anchor = self._anchor_measure(candidate.bbox, self._anchor_mode)
            state.manual_paused = False
            state.resume_requested = False
            state.face_revision += 1
            state.face_embedding = None
            state.last_face_attempt = 0.0
            state.face_status = "waiting" if self._use_face else "off"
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
            state.selected_candidate_id = None
            state.anchor = None
            state.manual_paused = False
            state.resume_requested = False
            state.face_revision += 1
            state.face_embedding = None
            state.last_face_attempt = 0.0
            state.face_status = "waiting" if self._use_face else "off"
            state.status = "idle"

    def snapshot(self, camera_id: str | None = None) -> dict:
        with self._lock:
            result = {
                "enabled": self._enabled,
                "model_status": self._model_status,
                "error": self._error,
                "options": {
                    "use_face": self._use_face,
                    "anchor_mode": self._anchor_mode,
                    "sensitivity": self._sensitivity,
                    "show_skeleton": self._show_skeleton,
                    "use_zoom": self._use_zoom,
                },
                "cameras": {},
            }
            for key, state in self._states.items():
                if camera_id is not None and key != camera_id:
                    continue
                if state.ai_token is not None and not self.dispatcher.ai_token_valid(key, state.ai_token):
                    state.ai_token = None
                    state.target_id = None
                    state.anchor = None
                    state.manual_paused = False
                    state.resume_requested = False
                    state.status = "manual override"
                result["cameras"][key] = {
                    "status": state.status,
                    "target_id": state.target_id,
                    "manual_paused": state.manual_paused,
                    "resume_requested": state.resume_requested,
                    "face_status": state.face_status,
                    "face_learned": state.face_embedding is not None,
                    "show_skeleton": self._show_skeleton,
                    "selected_candidate_id": state.selected_candidate_id,
                    "inference_fps": round(state.inference_fps, 1),
                    "candidates": [
                        {
                            "id": candidate.id, "bbox": candidate.bbox,
                            "confidence": round(candidate.confidence, 3),
                            "keypoints": candidate.keypoints if self._show_skeleton else (),
                        }
                        for candidate in state.candidates.values()
                        if candidate.id in state.visible_ids and self._clock() - candidate.seen_at < 1.5
                    ],
                }
            return result
