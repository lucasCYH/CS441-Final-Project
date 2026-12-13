"""Controller and course geometry. Coordinates in map pixels, time in seconds."""

from dataclasses import dataclass
from math import ceil, cos, hypot, isfinite, radians, sin

from rewards import ROUTE, Rewards

LABELS = (
    "STOP",
    "FORWARD",
    "BACKWARD",
    "LEFT",
    "RIGHT",
    "SPEED UP",
    "SLOW DOWN",
    "OTHER",
)
THRESHOLDS = {"mlp": 0.83}
ACCEPT, WAIT, BLOCK = "COMMAND ACCEPTED", "WAITING FOR CONFIRMATION", "COMMAND BLOCKED"
STALE = 0.45
W, H = 1880, 1280
BORDER, RADIUS = 16, 31
START, GOAL = ROUTE[0], ROUTE[-1]
GOAL_RADIUS = 58
SPEEDS = (60, 100, 150, 200)
TURN_RATE = 90
WALLS = (
    (16, 975, 407, 44),
    (405, 320, 44, 670),
    (690, 320, 44, 944),
    (734, 320, 42, 44),
    (1025, 16, 44, 340),
    (1069, 312, 275, 44),
    (1344, 312, 44, 355),
    (846, 618, 245, 44),
    (1047, 662, 44, 370),
    (1091, 951, 586, 44),
    (1530, 520, 334, 44),
)
CRATES = tuple(
    (x + i * 54, y + j * 54, 50, 50)
    for x, y, n, m in [
        (207, 868, 3, 2),
        (89, 650, 2, 2),
        (280, 440, 2, 3),
        (355, 169, 2, 2),
        (665, 42, 2, 1),
        (764, 413, 1, 2),
        (855, 774, 2, 2),
        (1100, 850, 1, 2),
        (1200, 205, 2, 2),
        (1430, 595, 2, 2),
        (1570, 888, 2, 1),
        (1740, 574, 2, 2),
        (530, 36, 1, 1),
        (1410, 1080, 3, 2),
    ]
    for i in range(n)
    for j in range(m)
)
BARRIERS = (
    (302, 1029, 94, 24),
    (592, 1210, 80, 24),
    (445, 680, 24, 104),
    (648, 536, 24, 100),
    (432, 236, 24, 90),
    (807, 65, 95, 24),
    (973, 342, 24, 84),
    (1044, 568, 90, 24),
    (1298, 650, 24, 96),
    (1490, 879, 90, 24),
    (1660, 693, 95, 24),
    (1818, 756, 24, 98),
    (268, 751, 86, 24),
)
DRUMS = tuple(
    (x, y, 19)
    for x, y in [
        (158, 1040),
        (202, 1040),
        (658, 1000),
        (651, 963),
        (462, 407),
        (652, 285),
        (799, 265),
        (1002, 110),
        (810, 570),
        (1150, 390),
        (1330, 430),
        (1127, 718),
        (1380, 890),
        (1600, 720),
        (285, 820),
        (1520, 410),
        (1470, 410),
    ]
)


def collision(x, y):
    if not (
        BORDER + RADIUS <= x <= W - BORDER - RADIUS
        and BORDER + RADIUS <= y <= H - BORDER - RADIUS
    ):
        return "Boundary"
    for group, name in ((WALLS, "Wall"), (CRATES, "Crate"), (BARRIERS, "Barricade")):
        for a, b, w, h in group:
            dx = max(a - x, 0, x - a - w)
            dy = max(b - y, 0, y - b - h)
            if dx * dx + dy * dy < RADIUS**2:
                return name
    for a, b, r in DRUMS:
        if hypot(x - a, y - b) < RADIUS + r:
            return "Drum"
    return ""


@dataclass(frozen=True)
class Observation:
    label: int = -1
    confidence: float = 0.0
    hand: bool = False
    error: str = ""


class Controller:
    def __init__(self, threshold):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.x, self.y = START
        self.heading = 0.0
        self.turn_left = 0.0
        self.level = 1
        self.trail = [START]
        self.rewards = Rewards()
        self.done = False
        self.interrupt("Waiting for input")

    def interrupt(self, reason):
        self.obs = Observation(error=reason)
        self.last_time = None
        self.reject(reason)

    def reject(self, reason):
        self.candidate = -1
        self.count = 0
        self.state, self.reason = BLOCK, reason
        self.command, self.speed = "STOP", 0

    def expire(self, now):
        if self.last_time is not None and now - self.last_time > STALE:
            self.interrupt("Input timed out")

    def observe(self, obs, timestamp):
        # Called only once per new capture. UI refreshes never count as evidence.
        if self.last_time is not None and timestamp <= self.last_time:
            return
        self.expire(timestamp)
        self.last_time = timestamp
        self.obs = obs
        i = obs.label
        if self.done:
            return self.reject("Goal reached · reset to drive")
        if obs.error:
            return self.reject(obs.error)
        if not obs.hand:
            return self.reject("No hand detected")
        if i not in range(7):
            return self.reject("Invalid gesture · no command")
        if not isfinite(obs.confidence) or not 0 <= obs.confidence <= 1:
            return self.reject("Invalid model output")
        if obs.confidence < self.threshold:
            return self.reject("Confidence below threshold")
        if i != self.candidate:
            self.count = 0
            self.candidate = i
        self.count = min(self.count + 1, 1 if i == 0 else 4)
        if i != 0 and self.count < 3:
            self.state, self.reason = WAIT, "Hold the same gesture"
            self.command, self.speed = "STOP", 0
            return
        first = self.count == 3
        self.state = ACCEPT
        self.command = LABELS[i]
        self.speed = 0
        self.reason = "Three matching frames"
        if i == 0:
            self.reason = "Priority stop · no waiting"
        elif i in (1, 2):
            self.speed = SPEEDS[self.level] * (1 if i == 1 else -1)
        elif i in (3, 4):
            if first:
                self.turn_left = 90.0
            if self.turn_left <= 0:
                self.command = "STOP"
                self.reason = "Turn complete · change gesture"
        elif i in (5, 6):
            if first:
                self.level = max(
                    0, min(len(SPEEDS) - 1, self.level + (1 if i == 5 else -1))
                )
            self.reason = f"Cruise speed set to {SPEEDS[self.level]} px/s"

    @property
    def progress(self):
        return min(self.count, 3)

    def tick(self, dt):
        self.rewards.update(dt)
        if self.done or self.state != ACCEPT or dt <= 0:
            return
        if self.command in ("LEFT", "RIGHT"):
            angle = min(TURN_RATE * dt, self.turn_left)
            self.heading = (
                self.heading + angle * (-1 if self.command == "LEFT" else 1)
            ) % 360
            self.turn_left -= angle
            if self.turn_left <= 0:
                self.command = "STOP"
                self.reason = "Turn complete · change gesture"
            return
        if not self.speed:
            return
        distance = dt * self.speed
        steps = max(1, ceil(abs(distance) / 2))
        dx = cos(radians(self.heading)) * distance / steps
        dy = sin(radians(self.heading)) * distance / steps
        for _ in range(steps):
            x, y = self.x + dx, self.y + dy
            hit = collision(x, y)
            if hit:
                self.command, self.speed = "STOP", 0
                self.state, self.reason = (
                    BLOCK,
                    hit + " ahead · turn or reverse"
                    if distance > 0
                    else hit + " behind · drive forward",
                )
                break
            self.x, self.y = x, y
            self.rewards.check(x, y)
            if hypot(x - self.trail[-1][0], y - self.trail[-1][1]) >= 4:
                self.trail.append((x, y))
            if hypot(x - GOAL[0], y - GOAL[1]) <= GOAL_RADIUS:
                self.done = True
                self.rewards.bonus = 500
                self.trail.append((x, y))
                self.reject("Goal reached · reset to drive")
                break
