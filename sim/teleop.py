"""Thread-safe keyboard teleop controller for Open Duck Mini v2 head joints."""

import threading

from sim.hal import HEAD_JOINTS

KEY_UP = 265
KEY_DOWN = 264
KEY_LEFT = 263
KEY_RIGHT = 262
KEY_CENTER = ord(",")
KEY_TOGGLE = ord(".")
KEY_LEGEND = "Keys: Up/Down pitch | Left/Right yaw | 6/7 neck | 8/9 roll | , center | . auto/manual"

_KEY_DELTAS: dict[int, tuple[str, float]] = {
    KEY_UP: ("head_pitch", 0.08),
    KEY_DOWN: ("head_pitch", -0.08),
    KEY_LEFT: ("head_yaw", 0.10),
    KEY_RIGHT: ("head_yaw", -0.10),
    ord("7"): ("neck_pitch", 0.08),
    ord("6"): ("neck_pitch", -0.08),
    ord("9"): ("head_roll", 0.08),
    ord("8"): ("head_roll", -0.08),
}


class HeadTeleop:
    """Thread-safe head target state driven by viewer key callbacks."""

    def __init__(self, limits: dict[str, tuple[float, float]]) -> None:
        self.limits = dict(limits)
        self._lock = threading.Lock()
        self.manual = False
        self.targets: dict[str, float] = dict.fromkeys(HEAD_JOINTS, 0.0)

    def on_key(self, keycode: int) -> None:
        """Handle a GLFW keycode event from the passive MuJoCo viewer."""
        with self._lock:
            if keycode == KEY_TOGGLE:
                self.manual = not self.manual
            elif keycode == KEY_CENTER:
                self.targets = dict.fromkeys(HEAD_JOINTS, 0.0)
                self.manual = True
            elif (action := _KEY_DELTAS.get(keycode)) is not None:
                joint, delta = action
                lo, hi = self.limits[joint]
                self.targets[joint] = max(lo, min(hi, self.targets[joint] + delta))
                self.manual = True

    def head_override(self) -> dict[str, float] | None:
        """Return manual head targets when active, or None for automatic motion."""
        with self._lock:
            return dict(self.targets) if self.manual else None
