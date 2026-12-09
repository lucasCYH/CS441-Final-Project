
import sys
import json
from pathlib import Path

import cv2
import numpy as np
import pygame

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))

from data_pipeline.extract_landmarks import HandLandmarkExtractor
from models_landmark.inference import LandmarkPredictor

from safety_controller import safety_check
from robot_controller import RobotController
from robot_simulator import RobotSimulator


THRESHOLD = 0.37
CONFIRM_FRAMES = 3


def main():
    with open(root / "config/labels.json") as f:
        labels = json.load(f)

    names = {
        int(i): item["name"].upper()
        for i, item in labels.items()
    }

    model = LandmarkPredictor.load(
        root / "models_landmark",
        model="mlp"
    )

    extractor = HandLandmarkExtractor(
        static_image_mode=False
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera.release()
        extractor.close()
        print("Cannot open camera.")
        return

    pygame.init()

    screen = pygame.display.set_mode((1280, 600))
    pygame.display.set_caption("Hand Gesture Robot Control")

    robot_screen = screen.subsurface((0, 0, 800, 600))

    robot = RobotController()
    simulator = RobotSimulator(800, 600)

    font = pygame.font.SysFont("Arial", 21)
    clock = pygame.time.Clock()

    last_prediction = None
    frame_count = 0
    running = True

    try:
        while running:
            dt = min(clock.tick(30) / 1000, 0.1)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False

            if not running:
                break

            ret, frame = camera.read()

            if not ret:
                robot.update(None)
                break

            raw_vec, norm_vec, hand = extractor.extract(frame)

            probs = model.predict_proba(
                norm_vec,
                hand_detected=hand
            )

            prediction = int(np.argmax(probs))
            confidence = float(np.max(probs))

            candidate = safety_check(
                probs, hand, THRESHOLD
            )

            if candidate is None:
                last_prediction = None
                frame_count = 0
                command = None

            elif candidate == 0:
                last_prediction = 0
                frame_count = 0
                command = 0

            else:
                if candidate == last_prediction:
                    frame_count += 1
                else:
                    last_prediction = candidate
                    frame_count = 1

                if frame_count >= CONFIRM_FRAMES:
                    command = candidate
                else:
                    command = None

            v, w = robot.update(command)

            simulator.update(v, w, dt)
            simulator.draw(
                robot_screen, command, robot.speed
            )

            pygame.draw.rect(
                robot_screen,
                (245, 245, 245),
                (0, 40, 800, 35)
            )

            robot_screen.blit(
                font.render(
                    "Live gesture control | ESC to exit",
                    True, (80, 80, 80)
                ),
                (20, 45)
            )

            pygame.draw.rect(
                screen,
                (30, 30, 30),
                (800, 0, 480, 600)
            )

            preview = cv2.flip(frame, 1)
            preview = cv2.resize(preview, (440, 330))
            preview = cv2.cvtColor(
                preview, cv2.COLOR_BGR2RGB
            )

            surface = pygame.surfarray.make_surface(
                np.swapaxes(preview, 0, 1)
            )

            screen.blit(surface, (820, 20))

            if command is not None:
                status = "EXECUTED"
                color = (80, 220, 120)

            elif candidate is not None:
                status = "WAITING FOR CONFIRMATION"
                color = (240, 200, 80)

            else:
                status = "BLOCKED / NO COMMAND"
                color = (240, 100, 100)

            lines = [
                f"Model: MLP",
                f"Gesture: {names[prediction]}",
                f"Confidence: {confidence:.2%}",
                f"Threshold: {THRESHOLD:.2%}",
                f"Hand detected: {hand}",
                f"Safety: {status}"
            ]

            for i, line in enumerate(lines):
                text_color = (
                    color if i == 5 else (255, 255, 255)
                )

                text = font.render(
                    line, True, text_color
                )

                screen.blit(
                    text, (820, 370 + i * 34)
                )

            pygame.display.flip()

    finally:
        robot.update(None)
        camera.release()
        extractor.close()
        pygame.quit()


if __name__ == "__main__":
    main()