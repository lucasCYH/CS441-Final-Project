"""Pygame view. The renderer never changes the controller or runs inference."""

import pygame as pg

from course import CYAN, GREEN, INK, WHITE, Course, box, circle, font, line, text
from navigation import ACCEPT, BLOCK, LABELS, SPEEDS, START, WAIT

SIZE = 1440, 900
PANEL, EDGE, MUTED = "#101d2d", "#26394e", "#9db1c8"
AMBER, RED = "#ffc65b", "#ff7785"
RESET_BUTTON, EXIT_BUTTON = pg.Rect(1107, 821, 138, 43), pg.Rect(1254, 821, 130, 43)
PALM = (0, 1, 5, 9, 13, 17, 0)
FINGERS = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)
COLORS = ("#ff9565", "#ffe05c", "#59f7a8", "#5adfff", "#c79aff")


def panel(s, rect):
    box(s, rect, PANEL, 18)
    box(s, rect, EDGE, 18, 1)


def icon(s, kind, x, y, color=CYAN):
    def path(pts, closed=False):
        pg.draw.lines(s, color, closed, [(x + a, y + b) for a, b in pts], 2)

    if kind == "map":
        path(
            [
                (-10, -7),
                (-3, -10),
                (4, -7),
                (11, -10),
                (11, 7),
                (4, 10),
                (-3, 7),
                (-10, 10),
            ],
            True,
        )
        path([(-3, -10), (-3, 7)])
        path([(4, -7), (4, 10)])
    elif kind == "camera":
        box(s, (x - 11, y - 7, 22, 16), color, 4, 2)
        box(s, (x - 5, y - 10, 10, 4), color, 2)
        circle(s, color, (x, y + 1), 5, 2)
    elif kind == "chip":
        box(s, (x - 8, y - 8, 17, 17), color, 4, 2)
        box(s, (x - 3, y - 3, 7, 7), color, 2)
        for a in (-5, 0, 5):
            for sign in (-1, 1):
                path([(a, 8 * sign), (a, 11 * sign)])
                path([(8 * sign, a), (11 * sign, a)])
    elif kind == "check":
        path([(-5, 0), (-1, 4), (6, -4)])
    elif kind == "wait":
        path([(0, -6), (0, 0), (5, 3)])
    elif kind == "cross":
        path([(-4, -4), (4, 4)])
        path([(-4, 4), (4, -4)])


def camera_image(frame, mirror, sample=False):
    import cv2

    rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if mirror:
        rgb = cv2.flip(rgb, 1)
    view = pg.Surface((422, 270))
    view.fill("#07111d")
    # Crop empty margins only when all landmarks fit. Inference sees the whole frame.
    pts = [((1 - x if mirror else x) * w, y * h) for x, y in frame.points]
    scale = min(422 / w, 270 / h)
    cx, cy = w / 2, h / 2
    if pts and sample:
        xs, ys = zip(*pts)
        dx = max(1, max(xs) - min(xs))
        dy = max(1, max(ys) - min(ys))
        scale = min(max(422 / w, 270 / h) * 1.85, 377 / dx, 190 / dy)
        cx = (min(xs) + max(xs)) / 2
        cy = (min(ys) + max(ys)) / 2 + 15 / scale
    width, height = round(w * scale), round(h * scale)

    def offset(length, size, center):
        return (
            (length - size) // 2
            if size <= length
            else max(length - size, min(0, round(length / 2 - center * scale)))
        )

    x0, y0 = offset(422, width, cx), offset(270, height, cy)
    # Resize just the visible crop, even for high-resolution webcams.
    import numpy as np

    transform = np.array([[scale, 0, x0], [0, scale, y0]], dtype=float)
    crop = cv2.warpAffine(rgb, transform, (422, 270), borderValue=(7, 17, 29))
    view.blit(pg.image.frombuffer(crop.tobytes(), (422, 270), "RGB"), (0, 0))
    if pts:
        xy = [(round(x * scale + x0), round(y * scale + y0)) for x, y in pts]
        for path, c in zip((PALM,) + FINGERS, (WHITE,) + COLORS):
            chain = [xy[i] for i in path]
            pg.draw.lines(view, "#102130", False, chain, 6)
            pg.draw.lines(view, c, False, chain, 3)
        for i, p in enumerate(xy):
            circle(view, "#071727", p, 5)
            circle(view, COLORS[(i - 1) // 4] if i else WHITE, p, 4)
            circle(view, WHITE, p, 2)
        obs = frame.obs
        label = f"{LABELS[obs.label]}  |  {obs.confidence:.2%}"
        tw = font(15).size(label)[0] + 22
        x = min(410 - tw, max(12, round(sum(p[0] for p in xy) / 21 - tw / 2)))
        top, bottom = min(p[1] for p in xy), max(p[1] for p in xy)
        y = top - 42 if top >= 49 else min(bottom + 10, 230)
        if top < 49 and bottom > 219:
            # A large hand may touch both edges. Pick the least obstructed corner.
            corners = [(12, 10), (410 - tw, 10), (12, 228), (410 - tw, 228)]
            x, y = min(
                corners,
                key=lambda r: sum(
                    r[0] - 5 <= u <= r[0] + tw + 5 and r[1] - 5 <= v <= r[1] + 37
                    for u, v in xy
                ),
            )
        box(view, (x, y, tw, 32), "#081726", 8)
        box(view, (x, y, tw, 32), CYAN, 8, 1)
        text(view, label, (x + 11, y + 16), 15)
    return view


class Dashboard:
    def __init__(self):
        self.surface = pg.Surface(SIZE)
        self.course = Course()
        self.prev = self.image = None

    def draw(self, c, frame, name, mode, fps, t, mirror=True, notice=""):
        s = self.surface
        s.fill("#080f1b")
        # Project header
        box(s, (29, 22, 46, 46), "#10364a", 13)
        for a, b in (((42, 55), (50, 36)), ((50, 36), (63, 50)), ((42, 55), (63, 50))):
            line(s, CYAN, a, b, 2)
        for p in ((42, 55), (50, 36), (63, 50)):
            circle(s, INK, p, 6)
            circle(s, CYAN, p, 5, 2)
        text(s, "Real-Time Hand Gesture Recognition for Robot Control", (91, 45), 26)
        text(s, "SCORE", (868, 45), 15, MUTED)
        text(s, f"{c.rewards.score:,} / 1,500", (1070, 45), 21, AMBER, True, "midright")
        active = frame is not None and frame.image is not None
        color = (CYAN if mode == "samples" else GREEN) if active else AMBER
        status = (
            ("SAMPLE INPUT" if mode == "samples" else "CAMERA LIVE")
            if active
            else "NO SIGNAL"
        )
        circle(s, color, (1121, 45), 5)
        text(s, status, (1137, 45), 14, color)
        line(s, EDGE, (1281, 32), (1281, 59))
        text(s, f"{fps:02.0f} input fps", (1409, 45), 15, MUTED, False, "midright")
        panel(s, (28, 96, 906, 690))
        icon(s, "map", 59, 126)
        text(s, "Navigation map", (82, 126), 19)
        line(s, CYAN, (602, 126), (625, 126), 3)
        circle(s, WHITE, (614, 126), 3)
        text(s, "Trail", (635, 126), 14, MUTED, False)
        box(s, (700, 119, 15, 14), "#617c97", 3)
        text(s, "Wall", (725, 126), 14, MUTED, False)
        box(s, (791, 119, 15, 14), "#e8a35a", 3)
        text(s, "Obstacle", (816, 126), 14, MUTED, False)
        self.course.draw(s, c, t)

        panel(s, (954, 96, 458, 346))
        icon(s, "camera", 985, 126)
        text(s, "Hand tracking", (1007, 126), 19)
        hand = c.obs.hand
        circle(s, GREEN if hand else MUTED, (1257, 126), 4)
        text(
            s,
            "Hand detected" if hand else "No hand",
            (1269, 126),
            14,
            GREEN if hand else MUTED,
        )
        if active:
            if self.prev is not frame:
                self.image = camera_image(frame, mirror, mode == "samples")
                self.prev = frame
            s.blit(self.image, (972, 154))
        else:
            box(s, (972, 154, 422, 270), "#091421", 10)
            icon(s, "camera", 1183, 263, MUTED)
            text(s, c.reason, (1183, 304), 17, MUTED, False, "center")
        for x, i in ((982, 1), (1383, -1)):
            for y, j in ((164, 1), (413, -1)):
                line(s, CYAN, (x, y), (x + 15 * i, y), 2)
                line(s, CYAN, (x, y), (x, y + 15 * j), 2)

        panel(s, (954, 458, 458, 328))
        icon(s, "chip", 985, 493)
        text(s, "Model & safety", (1007, 493), 19)
        box(s, (1240, 476, 152, 35), "#10394d", 9)
        text(s, "MLP   /   21 points", (1316, 493), 15, CYAN, True, "center")
        line(s, EDGE, (975, 526), (1391, 526))
        text(s, "Prediction", (975, 551), 16, MUTED, False)
        text(
            s,
            LABELS[c.obs.label] if c.obs.hand else "—",
            (1391, 551),
            19,
            WHITE,
            True,
            "midright",
        )
        text(s, "Confidence", (975, 586), 16, MUTED, False)
        text(
            s,
            f"{c.obs.confidence:.2%}" if c.obs.hand else "—",
            (1391, 586),
            17,
            CYAN,
            True,
            "midright",
        )
        box(s, (975, 606, 416, 10), "#293b51", 5)
        width = int(416 * c.obs.confidence) if c.obs.hand else 0
        if width:
            box(
                s,
                (975, 606, width, 10),
                CYAN if c.obs.confidence >= c.threshold else RED,
                5,
            )
        x = 975 + round(c.threshold * 416)
        line(s, AMBER, (x, 601), (x, 621), 3)
        pg.draw.polygon(s, AMBER, [(x - 4, 598), (x + 4, 598), (x, 603)])
        text(
            s,
            f"Threshold {c.threshold:.0%}",
            (min(1334, max(1035, x)), 635),
            14,
            AMBER,
            False,
            "center",
        )
        text(s, "Frame confirmation", (975, 670), 16, MUTED, False)
        immediate = c.candidate == 0
        if immediate:
            text(s, "STOP priority", (1390, 670), 15, GREEN, True, "midright")
        else:
            for j in range(3):
                box(
                    s,
                    (1207 + 43 * j, 665, 37, 10),
                    (GREEN if c.progress == 3 else AMBER)
                    if j < c.progress
                    else "#2c4158",
                    5,
                )
            text(s, f"{c.progress}/3", (1391, 670), 16, WHITE, True, "midright")
        color, bg, kind = {
            ACCEPT: (GREEN, "#0f342f", "check"),
            WAIT: (AMBER, "#382e20", "wait"),
            BLOCK: (RED, "#3b202c", "cross"),
        }[c.state]
        if c.done:
            color, bg, kind = GREEN, "#0f342f", "check"
        box(s, (973, 700, 420, 68), bg, 11)
        circle(s, color, (1001, 734), 12, 2)
        icon(s, kind, 1001, 734, color)
        text(s, "MISSION COMPLETED" if c.done else c.state, (1026, 722), 16, color)
        text(
            s,
            "Drive locked · R to reset" if c.done else c.reason,
            (1026, 746),
            15,
            WHITE,
            False,
        )

        panel(s, (28, 806, 1384, 74))
        for x in (355, 681, 1070):
            line(s, EDGE, (x, 820), (x, 865))
        for x, label, value, col in (
            (53, "SPEED", f"{abs(c.speed)} px/s", WHITE),
            (
                388,
                "EXECUTED COMMAND",
                c.command,
                CYAN if c.command != "STOP" else WHITE,
            ),
            (
                715,
                "MISSION",
                "COMPLETED"
                if c.done
                else "READY"
                if (c.x, c.y) == START
                else "IN PROGRESS",
                GREEN if c.done else WHITE,
            ),
        ):
            text(s, label, (x, 829), 13, MUTED)
            text(s, value, (x, 853), 20, col)
        text(s, f"Cruise {SPEEDS[c.level]} px/s", (191, 852), 14, MUTED, False)
        col = ("#62afff", GREEN, AMBER, "#ff8447")[c.level]
        for j in range(4):
            box(s, (189 + 34 * j, 825, 29, 9), col if j <= c.level else EDGE, 4)
        text(s, "COINS", (933, 829), 13, MUTED)
        text(s, f"{c.rewards.count} / 10", (933, 853), 20, AMBER)
        for key, word, r in (
            ("R", "Reset", RESET_BUTTON),
            ("Esc", "Exit", EXIT_BUTTON),
        ):
            box(s, r, "#182a3d", 9)
            box(s, r, EDGE, 9, 1)
            box(s, (r.x + 10, r.y + 7, 43, 29), "#2a4057", 6)
            text(s, key, (r.x + 31, r.centery), 14, WHITE, True, "center")
            text(s, word, (r.x + 64, r.centery), 16, WHITE, False)
        if notice:
            box(s, (193, 167, 562, 44), "#091724", 9)
            text(s, notice, (474, 189), 16, AMBER, anchor="center")
        return s
