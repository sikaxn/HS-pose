"""Small rotating diagnostic log for live camera previews."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
from uuid import uuid4


class PreviewDiagnostics:
    def __init__(self, profile_path: Path) -> None:
        self.path = profile_path.parent / "preview_diagnostics.log"
        self.image_dir = profile_path.parent / "preview_diagnostics"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger(f"hs_pose.preview.{uuid4().hex}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self._handler = RotatingFileHandler(
            self.path, maxBytes=5_000_000, backupCount=2, encoding="utf-8"
        )
        self._handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(self._handler)

    def record(self, event: str, **details) -> None:
        payload = {
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "event": event,
            **details,
        }
        self._logger.info(json.dumps(payload, separators=(",", ":"), default=str))

    def save_image(self, mark: str, camera_id: str, label: str, image) -> Path | None:
        self.image_dir.mkdir(parents=True, exist_ok=True)
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", camera_id)[:32]
        path = self.image_dir / f"{mark}_{safe_id}_{label}.jpg"
        if not image.save(str(path), "JPEG", 90):
            return None
        return path

    def close(self) -> None:
        self._logger.removeHandler(self._handler)
        self._handler.close()
