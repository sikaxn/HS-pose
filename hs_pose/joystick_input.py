"""Optional pygame joystick input, isolated from the PyQt interface."""

from __future__ import annotations

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class JoystickDevice:
    index: int
    name: str
    guid: str
    axes: int
    buttons: int


class JoystickInput:
    def __init__(self) -> None:
        self._pygame = None
        self._devices: dict[int, object] = {}
        self.error = ""

    def refresh(self) -> list[JoystickDevice]:
        if self._pygame is None:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            try:
                import pygame
            except ImportError:
                self.error = "Joystick support needs pygame (pip install -r requirements-visca.txt)."
                return []
            self._pygame = pygame
            try:
                pygame.display.init()
                pygame.joystick.init()
            except pygame.error as exc:
                self.error = f"Joystick initialization failed: {exc}"
                return []

        try:
            self._pygame.event.pump()
            devices = []
            self._devices = {}
            for index in range(self._pygame.joystick.get_count()):
                joystick = self._pygame.joystick.Joystick(index)
                joystick.init()
                self._devices[index] = joystick
                devices.append(
                    JoystickDevice(
                        index=index,
                        name=joystick.get_name(),
                        guid=joystick.get_guid(),
                        axes=joystick.get_numaxes(),
                        buttons=joystick.get_numbuttons(),
                    )
                )
            self.error = ""
            return devices
        except self._pygame.error as exc:
            self.error = f"Joystick scan failed: {exc}"
            self._devices = {}
            return []

    def poll(self, index: int) -> tuple[list[float], list[bool]] | None:
        if self._pygame is None or index not in self._devices:
            return None
        try:
            self._pygame.event.pump()
            joystick = self._devices[index]
            if not joystick.get_init() or (
                hasattr(joystick, "get_attached") and not joystick.get_attached()
            ):
                return None
            return (
                [joystick.get_axis(axis) for axis in range(joystick.get_numaxes())],
                [bool(joystick.get_button(button)) for button in range(joystick.get_numbuttons())],
            )
        except self._pygame.error:
            return None
