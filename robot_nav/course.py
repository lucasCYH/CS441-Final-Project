"""Draw the warehouse once and cache it. All assets are generated locally."""

import math
import random
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import pygame as pg

from navigation import (
    BARRIERS,
    BORDER,
    CRATES,
    DRUMS,
    GOAL,
    GOAL_RADIUS,
    START,
    WALLS,
    H,
    W,
)
from rewards import ROUTE

CYAN = "#42d9fc"
GREEN = "#55efb2"
WHITE = "#eef6ff"
INK = "#0a1420"


@lru_cache(None)
def font(size, bold=True):
    file = "Inter_700Bold.ttf" if bold else "Inter_400Regular.ttf"
    return pg.font.Font(str(Path(__file__).parent / "fonts" / file), size)


def text(s, value, xy, size=16, color=WHITE, bold=True, anchor="midleft"):
    img = font(size, bold).render(str(value), True, color)
    s.blit(img, img.get_rect(**{anchor: xy}))


def box(s, rect, c, r=0, width=0):
    pg.draw.rect(s, c, rect, width, border_radius=r)


def line(s, c, a, b, w=1):
    pg.draw.line(s, c, a, b, w)


def circle(s, c, p, r, width=0):
    pg.draw.circle(s, c, p, r, width)


def wall(s, rect, outer=False):
    x, y, w, h = rect
    horiz = w > h
    length = max(w, h)
    count = max(1, round(length / (52 if outer else 67)))
    box(s, (x - 2, y + 3, w + 4, h + 5), "#0b1420", 4)
    box(s, rect, "#25354a", 3)
    for i in range(count):
        a = round(length * i / count)
        b = round(length * (i + 1) / count)
        X, Y, A, B = (x + a, y, b - a, h) if horiz else (x, y + a, w, b - a)
        box(s, (X + 1, Y + 1, A - 2, B - 2), "#475e76" if outer else "#617c97", 3)
        box(s, (X + 2, Y + 2, A - 4, B - 6), "#34485e" if outer else "#49627e", 2)
        line(s, "#658097" if outer else "#99b0c5", (X + 4, Y + 1), (X + A - 5, Y + 1))
        if outer:
            if i % 3 == 1:
                box(
                    s,
                    (X + A // 2 - 7, Y + B // 2 - 2, 14, 3)
                    if horiz
                    else (X + A // 2 - 2, Y + B // 2 - 7, 3, 14),
                    "#86b8d1",
                    1,
                )
        else:
            for u in (6, A - 7):
                for v in (6, B - 9):
                    circle(s, "#293e59", (X + u, Y + v), 2)
                    circle(s, "#829bb1", (X + u, Y + v), 1)
            for j in (-4, 0, 4):
                line(
                    s,
                    "#304861",
                    (X + A // 2 + j - 2, Y + B // 2 + 3),
                    (X + A // 2 + j + 2, Y + B // 2 - 5),
                    2,
                )


def crate(s, rect):
    x, y, w, h = rect
    box(s, (x - 2, y + 3, w + 4, h + 3), "#0b1622", 5)
    box(s, rect, "#77482c", 4)
    box(s, (x + 1, y + 1, w - 2, h - 5), "#edb267", 3)
    box(s, (x + 5, y + 5, w - 10, h - 13), "#835332", 2)
    box(s, (x + 6, y + 7, w - 12, h - 16), "#ae703d", 2)
    for a, b in ((7, h - 11), (h - 11, 7)):
        line(s, "#86522c", (x + 7, y + a + 2), (x + w - 8, y + b + 2), 5)
        line(s, "#dfa05a", (x + 7, y + a), (x + w - 8, y + b), 4)
    for u in (4, w - 5):
        for v in (4, h - 8):
            circle(s, "#6d452b", (x + u, y + v), 2)
    line(s, "#ffce85", (x + 3, y + 1), (x + w - 4, y + 1))


def barrier(s, rect):
    x, y, w, h = rect
    n = max(w, h)
    bar = pg.Surface((n, 24), pg.SRCALPHA)
    for a in (4, n - 15):
        box(bar, (a, 0, 11, 24), "#506179", 3)
        box(bar, (a + 2, 1, 7, 20), "#29364b", 2)
    box(bar, (0, 4, n, 17), "#9d4824", 3)
    box(bar, (0, 4, n, 14), "#ff8447", 2)
    for a in range(2, n - 13, 18):
        pg.draw.polygon(bar, "#fff2d9", [(a, 17), (a + 7, 17), (a + 14, 4), (a + 7, 4)])
    line(bar, "#ffd1a1", (2, 4), (n - 3, 4))
    box(s, (x - 1, y + 5, w + 2, h - 2), "#0d1723", 5)
    s.blit(bar if w > h else pg.transform.rotate(bar, 90), (x, y))


def floor():
    s = pg.Surface((W, H))
    s.fill("#162335")
    rng = random.Random(8)
    for x in range(0, W, 36):
        for y in range(0, H, 36):
            circle(s, "#2c4055", (x, y), 1)
    # Lane paint is visual guidance. Every open area is drivable.
    lanes = ROUTE
    for width, color in ((146, "#0e1929"), (140, "#364b61"), (136, "#202f43")):
        pg.draw.lines(s, color, False, lanes, width)
        for p in lanes:
            circle(s, color, p, width // 2)
    for _ in range(26000):
        x, y = rng.randrange(W), rng.randrange(H)
        if s.get_at((x, y))[:3] == (32, 47, 67):
            s.set_at((x, y), "#293b50")
    for a, b in pairwise(lanes):
        delta = pg.Vector2(b) - a
        d = delta.normalize()
        for i in range(38, int(delta.length()) - 40, 32):
            line(s, "#50657c", a + d * i, a + d * (i + 14), 3)
    arrows = []
    for a, b in pairwise(lanes):
        delta = pg.Vector2(b) - a
        for dist in range(100, int(delta.length()) - 45, 150):
            x, y = a + delta.normalize() * dist
            arrows.append((x, y, delta.as_polar()[1]))
    for x, y, d in arrows:
        unit = pg.Vector2(1, 0).rotate(d)
        cross = unit.rotate(90)
        for offset in (-5, 5):
            p = pg.Vector2(x, y) + unit * offset
            pg.draw.lines(
                s,
                "#819bb3",
                False,
                [p - unit * 5 + cross * 8, p + unit * 2, p - unit * 5 - cross * 8],
                3,
            )
    # Loading bay stripes.
    for x, y in (
        (280, 1070),
        (315, 350),
        (775, 725),
        (1170, 990),
        (1410, 740),
        (1580, 630),
    ):
        for j in range(6):
            u = x + j * 9
            line(s, "#405269", (u, y), (u + 6, y - 10), 3)
    for rect in WALLS:
        wall(s, rect)
    for rect in CRATES:
        crate(s, rect)
    for rect in BARRIERS:
        barrier(s, rect)
    for x, y, r in DRUMS:
        for c, dy, dr in (
            ("#0b1622", 4, -1),
            ("#8c412b", 2, 0),
            ("#f5854d", 0, 0),
            ("#ffe1b9", 0, 3),
            ("#df6434", 0, 6),
            ("#fc955c", 0, 9),
        ):
            circle(s, c, (x, y + dy), r - dr)
        circle(s, "#8d4630", (x + 3, y - 4), 3)
    for rect in (
        (0, 0, W, BORDER),
        (0, H - BORDER, W, BORDER),
        (0, BORDER, BORDER, H - 2 * BORDER),
        (W - BORDER, BORDER, BORDER, H - 2 * BORDER),
    ):
        wall(s, rect, True)
    x, y = START
    box(s, (x - 44, y - 44, 88, 88), "#15455a", 16)
    box(s, (x - 44, y - 44, 88, 88), CYAN, 16, 2)
    for i in (-1, 1):
        line(s, CYAN, (x - 24, y + 32 * i), (x + 24, y + 32 * i), 2)
    text(s, "START", (x, y + 56), 14, CYAN, anchor="center")
    x, y = GOAL
    circle(s, "#123f3c", GOAL, GOAL_RADIUS)
    circle(s, GREEN, GOAL, GOAL_RADIUS, 2)
    circle(s, "#28735f", GOAL, GOAL_RADIUS - 7, 1)
    line(s, GREEN, (x - 12, y - 20), (x - 12, y + 19), 3)
    line(s, GREEN, (x - 18, y + 19), (x - 6, y + 19), 3)
    for i in range(4):
        for j in range(3):
            box(
                s,
                (x - 10 + i * 7, y - 19 + j * 7, 7, 7),
                GREEN if (i + j) % 2 == 0 else "#0c2829",
            )
    text(s, "GOAL", (x, y + 74), 14, GREEN, anchor="center")
    return s


def rover():
    s = pg.Surface((66, 66), pg.SRCALPHA)
    for y in (15, 51):
        for x in (20, 46):
            box(s, (x - 8, y - 5, 16, 10), "#050c16", 3)
            for i in range(-5, 7, 4):
                line(s, "#526581", (x + i, y - 3), (x + i, y + 3), 2)
    box(s, (12, 16, 42, 34), "#081a29", 10)
    box(s, (13, 17, 40, 32), "#20bde5", 9)
    box(s, (16, 19, 35, 28), "#9eedff", 7)
    box(s, (18, 21, 30, 24), "#148bbb", 7)
    box(s, (21, 23, 22, 20), "#0c304b", 5)
    pg.draw.polygon(s, "#e1fcff", [(27, 26), (39, 33), (27, 40), (30, 33)])
    for y in (22, 40):
        box(s, (49, y, 5, 5), "#f4ffff", 2)
        box(s, (12, y, 4, 5), "#ff745c", 2)
    return s


class Course:
    def __init__(self):
        self.base = floor()
        self.car = rover()
        self.beam = pg.Surface((158, 158), pg.SRCALPHA)
        for length in range(72, 19, -2):
            width = int(length * 0.4)
            pg.draw.polygon(
                self.beam,
                (68, 223, 255, int((74 - length) * 1.5)),
                [
                    (96, 69),
                    (79 + length, 79 - width),
                    (79 + length, 79 + width),
                    (96, 89),
                ],
            )

    def draw(self, canvas, ctrl, t):
        s = canvas.subsurface((46, 156, 870, 612))
        origin = pg.Vector2(
            max(0, min(W - 870, round(ctrl.x - 435))),
            max(0, min(H - 612, round(ctrl.y - 306))),
        )
        s.blit(self.base, (0, 0), (*origin, 870, 612))
        p = pg.Vector2(ctrl.x, ctrl.y) - origin
        if len(ctrl.trail) > 1:
            pts = [q - origin for q in ctrl.trail] + [p]
            pg.draw.lines(s, "#0c485f", False, pts, 8)
            pg.draw.lines(s, CYAN, False, pts, 3)
            for q in pts[::7]:
                circle(s, "#adf4ff", q, 3)
        circle(s, "#39866e", GOAL - origin, 65 + round(3 * math.sin(3 * t)), 1)
        for i, q in enumerate(ROUTE[1:-1], 1):
            pos = q - origin
            circle(s, "#6684a0", pos, 37, 2)
            text(s, f"TURN 0{i}", pos + (0, 54), 13, WHITE, anchor="center")
        for q in ctrl.rewards.remaining:
            pos = q - origin
            if -35 < pos.x < 905 and -35 < pos.y < 647:
                coin(s, pos, t)
        if not ctrl.done:
            beam = pg.transform.rotozoom(self.beam, -ctrl.heading, 1)
            s.blit(beam, beam.get_rect(center=p))
        circle(s, "#0c2639", p, 25)
        circle(s, CYAN, p, 25, 2)
        img = pg.transform.rotozoom(self.car, -ctrl.heading, 1)
        s.blit(img, img.get_rect(center=p))
        for q, age in ctrl.rewards.bursts:
            pos = q - origin
            for i in range(14):
                point = pos + pg.Vector2(18 + age * (68 + i % 3 * 23), 0).rotate(
                    i * 360 / 14
                )
                circle(s, GOLD, point, max(1, round(4 - 5 * age)))
            text(s, "+100", p + (60, -35 - 65 * age), 24, GOLD, anchor="center")
        minimap(s, ctrl, origin)
        if ctrl.done:
            finish(s, ctrl.rewards, t)


GOLD = "#ffd15c"


def coin(s, p, t):
    tile = pg.Surface((76, 76), pg.SRCALPHA)
    for radius in range(36, 18, -1):
        circle(tile, (255, 173, 23, round(85 * (36 - radius) / 18)), (38, 38), radius)
    w = round(10 + 9 * abs(math.cos(t * 2 + p.y * 0.001)))
    for inset, c in [(0, "#a56512"), (2, "#ffe991"), (5, "#e79919"), (7, "#ffbb30")]:
        pg.draw.ellipse(
            tile, c, (38 - w + inset, 18 + inset, 2 * (w - inset), 40 - 2 * inset)
        )
    pg.draw.polygon(
        tile, "#fff9cd", [(38, 27), (38 + w * 0.39, 38), (38, 49), (38 - w * 0.39, 38)]
    )
    s.blit(tile, (p.x - 38, p.y - 38))


def minimap(s, c, origin):
    def point(q):
        return (26 + round(q[0] * 0.094), 26 + round(q[1] * 0.094))

    box(s, (13, 13, 203, 147), "#091523", 12)
    box(s, (13, 13, 203, 147), "#486481", 12, 1)
    pg.draw.lines(s, "#465e77", False, list(map(point, ROUTE)), 9)
    box(s, (*point(origin), 82, 58), "#85a0ba", 4, 1)
    if len(c.trail) > 1:
        pg.draw.lines(s, CYAN, False, list(map(point, c.trail)), 2)
    for q in c.rewards.remaining:
        circle(s, GOLD, point(q), 3)
    circle(s, GREEN, point(GOAL), 6)
    circle(s, WHITE, point((c.x, c.y)), 6)
    circle(s, "#008fb5", point((c.x, c.y)), 4)


def finish(s, r, t):
    shade = pg.Surface((870, 612), pg.SRCALPHA)
    shade.fill((4, 12, 22, 166))
    s.blit(shade, (0, 0))
    for i in range(95):
        x = (i * 167 + int(13 * math.sin(i + t * 4))) % 870
        y = (i * 227 + int(t * (65 + i % 6 * 12))) % 612
        line(s, (GREEN, CYAN, GOLD)[i % 3], (x, y), (x + 4, y + 7), 3)
    box(s, (192, 117, 486, 378), "#102333", 22)
    box(s, (192, 117, 486, 378), GREEN, 22, 2)
    text(s, "MISSION COMPLETED", (435, 169), 30, GREEN, anchor="center")
    for j, (label, value) in enumerate(
        [
            ("Coins collected", f"{r.count} / 10"),
            ("Coin score", str(r.count * 100)),
            ("Finish bonus", "+500"),
        ]
    ):
        text(s, label, (245, 231 + j * 39), 18, WHITE, False)
        text(s, value, (625, 231 + j * 39), 19, GOLD, True, "midright")
    line(s, "#38526a", (245, 342), (625, 342))
    text(s, "Final score", (245, 383), 21)
    text(s, f"{r.score:,} / 1,500", (625, 383), 28, GOLD, True, "midright")
    text(s, "Press R to drive again", (435, 451), 17, CYAN, anchor="center")
