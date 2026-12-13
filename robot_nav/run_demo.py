"""Start with python robot_nav_v2/run_demo.py from the project root."""

import argparse
import os
from queue import Empty
from time import monotonic

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame as pg

from dashboard import EXIT_BUTTON, RESET_BUTTON, SIZE, Dashboard
from navigation import STALE, THRESHOLDS, Controller
from vision import Source

KEYS = {
    pg.K_w: 1,
    pg.K_s: 2,
    pg.K_a: 3,
    pg.K_d: 4,
    pg.K_e: 5,
    pg.K_q: 6,
    pg.K_SPACE: 0,
    pg.K_x: 7,
}
HELP = "W / S  Drive     A / D  Turn     Q / E  Speed     Space  Stop"


def arguments():
    parser = argparse.ArgumentParser(description="CS441 gesture navigation")
    parser.add_argument("--model", choices=("mlp",), default="mlp")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--samples",
        action="store_true",
        help="Hold WASD, Q/E or Space to classify project photos",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Use the camera's original orientation in the preview",
    )
    for n, threshold in THRESHOLDS.items():
        parser.add_argument("--" + n + "-threshold", type=float, default=threshold)
    args = parser.parse_args()
    if not 0 <= args.mlp_threshold <= 1:
        parser.error("Thresholds must be in [0, 1]")
    return args


def show(window, image):
    if window.get_size() == SIZE:
        window.blit(image, (0, 0))
        return window.get_rect()
    r = image.get_rect().fit(window.get_rect())
    window.fill("#060c16")
    if r.w and r.h:
        window.blit(pg.transform.smoothscale(image, r.size), r)
    return r


def main():
    args = arguments()
    thresholds = {"mlp": args.mlp_threshold}
    mode = "samples" if args.samples else "camera"
    name = args.model
    pg.display.init()
    pg.font.init()
    dw, dh = pg.display.get_desktop_sizes()[0]
    scale = min(1, (dw - 40) / SIZE[0], (dh - 90) / SIZE[1])
    window = pg.display.set_mode(
        tuple(round(x * max(0.4, scale)) for x in SIZE), pg.RESIZABLE
    )
    pg.display.set_caption(
        "CS441  |  Gesture navigation" + ("  |  " + HELP if args.samples else "")
    )
    dash = Dashboard()
    clock = pg.time.Clock()
    ctrl = Controller(thresholds[name])
    source = Source(mode, args.camera, name)
    source.start()
    frame = None
    notice, until = (HELP, monotonic() + 5) if args.samples else ("", 0)
    viewport = pg.Rect((0, 0), SIZE).fit(window.get_rect())
    rate, prev, held = 0, None, None
    running, focused = True, True
    ctrl.interrupt("Starting vision pipeline")
    try:
        while running:
            dt = min(clock.tick(60) / 1000, 0.06)
            now = monotonic()
            for e in pg.event.get():
                key = e.key if e.type == pg.KEYDOWN else None
                if (
                    e.type == pg.MOUSEBUTTONDOWN
                    and e.button == 1
                    and viewport.collidepoint(e.pos)
                ):
                    pos = (
                        (e.pos[0] - viewport.x) * SIZE[0] / viewport.w,
                        (e.pos[1] - viewport.y) * SIZE[1] / viewport.h,
                    )
                    for r, k in (
                        (RESET_BUTTON, pg.K_r),
                        (EXIT_BUTTON, pg.K_ESCAPE),
                    ):
                        if r.collidepoint(pos):
                            key = k
                if e.type == pg.QUIT or key == pg.K_ESCAPE:
                    running = False
                if e.type in (pg.WINDOWFOCUSLOST, pg.WINDOWFOCUSGAINED):
                    focused = e.type == pg.WINDOWFOCUSGAINED
                    source.select(name)
                    ctrl.interrupt("Waiting for input" if focused else "Window paused")
                    frame, held, rate, prev = None, None, 0, None
                if key == pg.K_r:
                    ctrl.reset()
                    source.select(name)
                    until = 0
                    frame, held, rate, prev = None, None, 0, None
                if args.samples and focused:
                    if key in KEYS and key != held:
                        held = key
                        source.select(name, KEYS[key])
                        ctrl.interrupt("Loading sample")
                        frame = None
                    elif e.type == pg.KEYUP and e.key == held:
                        held = None
                        source.select(name)
                        ctrl.interrupt("Sample released")
                        frame = None
            while True:
                try:
                    request, ts, item = source.queue.get_nowait()
                except Empty:
                    break
                if request != source.request or not focused:
                    continue
                if item.obs.error:
                    ctrl.interrupt(item.obs.error)
                    frame, rate, prev = None, 0, None
                    continue
                if monotonic() - ts > STALE:
                    ctrl.interrupt("Input timed out")
                    frame, rate, prev = None, 0, None
                    continue
                if prev is not None and ts > prev:
                    rate = 0.8 * rate + 0.2 / (ts - prev) if rate else 1 / (ts - prev)
                prev, frame = ts, item
                ctrl.observe(frame.obs, ts)
            ctrl.expire(monotonic())
            if ctrl.last_time is None:
                frame, rate, prev = None, 0, None
            ctrl.tick(dt)
            image = dash.draw(
                ctrl,
                frame,
                name,
                mode,
                rate,
                now,
                not args.no_mirror,
                notice if now < until else "",
            )
            viewport = show(window, image)
            pg.display.flip()
    finally:
        source.quit.set()
        source.join(2)
        pg.quit()


if __name__ == "__main__":
    main()
