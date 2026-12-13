"""Run with python robot_nav_v2/test_demo.py. No webcam required."""

import math
import unittest

import numpy as np

from navigation import (
    ACCEPT,
    BLOCK,
    GOAL,
    GOAL_RADIUS,
    STALE,
    START,
    THRESHOLDS,
    WAIT,
    Controller,
    Observation,
    collision,
)
from vision import infer, load_model, samples


class TestNavigation(unittest.TestCase):
    def setUp(self):
        self.c = Controller(0.83)
        self.t = 0

    def feed(self, i, n=3, p=0.95):
        for _ in range(n):
            self.t += 0.04
            self.c.observe(Observation(i, p, True), self.t)

    def test_confirmation(self):
        self.feed(1, 2)
        self.assertEqual((self.c.state, self.c.progress, self.c.speed), (WAIT, 2, 0))
        for _ in range(50):
            self.c.observe(Observation(1, 0.99, True), self.t)
            self.c.tick(0.005)
        self.assertEqual(self.c.progress, 2)
        self.feed(4, 1)
        self.assertEqual((self.c.progress, self.c.command), (1, "STOP"))
        self.feed(4, 2)
        self.assertEqual(self.c.command, "RIGHT")

    def test_stop_and_rejections(self):
        for obs in (
            Observation(),
            Observation(7, 0.98, True),
            Observation(1, 0.82, True),
            Observation(0, 0.70, True),
            Observation(1, float("nan"), True),
        ):
            self.feed(1, p=0.83)
            self.assertEqual(self.c.speed, 100)
            self.t += 0.05
            self.c.observe(obs, self.t)
            self.assertEqual(
                (self.c.state, self.c.speed, self.c.progress), (BLOCK, 0, 0)
            )
        self.feed(1)
        self.feed(0, 1)
        self.assertEqual(
            (self.c.state, self.c.command, self.c.speed), (ACCEPT, "STOP", 0)
        )

    def test_timeout_switch_and_reset(self):
        self.feed(1)
        self.c.tick(0.2)
        self.c.expire(self.t + STALE + 0.01)
        self.assertEqual((self.c.speed, self.c.progress), (0, 0))
        self.feed(1, 2)
        self.c.interrupt("Switch model")
        self.feed(1, 1)
        self.assertEqual(self.c.progress, 1)
        self.feed(3)
        self.c.tick(0.2)
        self.c.reset()
        self.assertEqual((self.c.x, self.c.y), START)
        self.assertEqual(
            (self.c.heading, self.c.speed, self.c.trail, self.c.done),
            (0, 0, [START], False),
        )

    def test_speed_once(self):
        self.feed(5, 40)
        self.assertEqual(self.c.level, 2)
        self.feed(6, 40)
        self.assertEqual(self.c.level, 1)
        self.feed(2)
        self.assertEqual(self.c.speed, -100)

    def test_course(self):
        for x, y, kind in [
            (18, 110, "Boundary"),
            (210, 980, "Wall"),
            (220, 880, "Crate"),
            (658, 1000, "Drum"),
            (625, 1220, "Barricade"),
        ]:
            self.assertEqual(collision(x, y), kind)
        self.feed(1)
        self.c.tick(10)
        self.assertTrue(657 <= self.c.x <= 659)
        self.assertEqual(self.c.state, BLOCK)
        self.assertFalse(collision(self.c.x, self.c.y))
        self.feed(2)
        self.c.tick(0.5)
        self.assertLess(self.c.x, 612)
        self.feed(3)
        self.c.tick(2)
        self.assertEqual(self.c.heading, 270)

    def test_mission(self):
        for i, dt in (
            (1, 4.5),
            (3, 1.1),
            (1, 9.6),
            (4, 1.1),
            (1, 3.4),
            (4, 1.1),
            (1, 3.1),
            (3, 1.1),
            (1, 3.2),
            (4, 1.1),
            (1, 3.1),
            (3, 1.1),
            (1, 5.1),
        ):
            self.feed(i)
            self.c.tick(dt)
            self.assertFalse(collision(self.c.x, self.c.y))
        self.assertTrue(self.c.done)
        self.assertEqual(self.c.rewards.score, 1500)
        end = (self.c.x, self.c.y)
        self.assertLessEqual(math.dist(end, GOAL), GOAL_RADIUS)
        self.feed(2)
        self.c.tick(1)
        self.assertEqual(end, (self.c.x, self.c.y))
        self.c.reset()
        self.assertFalse(self.c.done)
        self.assertEqual(self.c.level, 1)

        self.assertEqual(self.c.rewards.score, 0)
        self.assertEqual(len(self.c.rewards.remaining), 10)

    def test_partial_score(self):
        self.feed(1)
        self.c.tick(2.3)
        self.feed(2)
        self.c.tick(1)
        self.assertEqual(self.c.rewards.score, 100)
        self.c.x, self.c.y = GOAL[0] - 90, GOAL[1]
        self.feed(1)
        self.c.tick(1)
        self.c.tick(2)
        self.assertEqual(self.c.rewards.score, 600)


class TestModels(unittest.TestCase):
    def test_real_mlp(self):
        from data_pipeline.extract_landmarks import HandLandmarkExtractor

        model = load_model("mlp")
        with HandLandmarkExtractor() as detector:
            imgs = samples()
            for i, bgr in enumerate(imgs[:7]):
                f = infer(detector, model, "mlp", bgr)
                self.assertEqual(len(f.points), 21)
                self.assertEqual(f.obs.label, i)
                self.assertGreaterEqual(f.obs.confidence, THRESHOLDS["mlp"])
            empty = infer(detector, model, "mlp", np.zeros_like(imgs[0]))
            self.assertFalse(empty.obs.hand)
            self.assertEqual(empty.points, ())


if __name__ == "__main__":
    unittest.main(verbosity=2)
