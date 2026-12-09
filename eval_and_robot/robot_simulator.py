
import math
import pygame

from robot_controller import RobotController


class RobotSimulator:

    def __init__(self, width=800, height=600):
        self.width = width
        self.height = height
        self.x = width / 2
        self.y = height / 2
        self.angle = 0
        self.font = pygame.font.SysFont("Arial", 20)

    def update(self, v, w, dt):
        self.angle += w * dt

        self.x += v * 60 * math.cos(self.angle) * dt
        self.y -= v * 60 * math.sin(self.angle) * dt

        self.x = max(35, min(self.width - 35, self.x))
        self.y = max(80, min(self.height - 35, self.y))

    
    def draw(self, screen, command, speed):
        screen.fill((245, 245, 245))

        for x in range(0, self.width, 40):
            pygame.draw.line(
                screen, (220, 220, 220),
                (x, 0), (x, self.height)
            )

        for y in range(0, self.height, 40):
            pygame.draw.line(
                screen, (220, 220, 220),
                (0, y), (self.width, y)
            )

        def draw_part(points, color):
            rotated = []

            for x, y in points:
                new_x = x * math.cos(self.angle) - y * math.sin(self.angle)
                new_y = x * math.sin(self.angle) + y * math.cos(self.angle)

                rotated.append(
                    (self.x + new_x, self.y - new_y)
                )

            pygame.draw.polygon(screen, color, rotated)

        def draw_rect(x, y, width, height, color):
            points = [
                (x, y),
                (x + width, y),
                (x + width, y + height),
                (x, y + height)
            ]

            draw_part(points, color)

        # Wheels
        for x in [-29, 16]:
            for y in [-19, 12]:
                draw_rect(x, y, 14, 7, (30, 30, 35))

        # Car body
        body = [
            (-36, -10),
            (-30, -15),
            (26, -15),
            (35, -10),
            (38, -5),
            (38, 5),
            (35, 10),
            (26, 15),
            (-30, 15),
            (-36, 10)
        ]

        draw_part(body, (35, 105, 210))

        # Front hood
        draw_rect(19, -12, 13, 24, (55, 130, 230))

        # Cabin
        cabin = [
            (-20, -11),
            (15, -11),
            (21, -7),
            (21, 7),
            (15, 11),
            (-20, 11),
            (-25, 7),
            (-25, -7)
        ]

        draw_part(cabin, (25, 45, 65))

        # Front windshield
        draw_part(
            [(9, -10), (15, -10), (20, -6),
             (20, 6), (15, 10), (9, 10)],
            (165, 210, 235)
        )

        # Rear windshield
        draw_rect(-23, -7, 7, 14, (120, 165, 195))

        # Roof
        draw_rect(-13, -10, 19, 20, (65, 140, 235))

        # Headlights
        draw_rect(32, -11, 4, 6, (255, 245, 170))
        draw_rect(32, 5, 4, 6, (255, 245, 170))

        # Rear lights
        draw_rect(-35, -11, 4, 6, (235, 55, 55))
        draw_rect(-35, 5, 4, 6, (235, 55, 55))

        names = {
            0: "STOP",
            1: "FORWARD",
            2: "BACKWARD",
            3: "LEFT",
            4: "RIGHT",
            5: "SPEED UP",
            6: "SLOW DOWN",
            7: "NO COMMAND",
            None: "NO COMMAND"
        }

        text = self.font.render(
            f"Command: {names.get(command, 'UNKNOWN')} | Speed: {speed:.1f}",
            True, (0, 0, 0)
        )

        screen.blit(text, (20, 15))

        instructions = self.font.render(
            "Arrow Keys: Move | Q/E: Speed | Space: Stop",
            True, (80, 80, 80)
        )

        screen.blit(instructions, (20, 45))



def main():
    pygame.init()

    screen = pygame.display.set_mode((800, 600))
    pygame.display.set_caption("Gesture Controlled Robot")

    clock = pygame.time.Clock()

    robot = RobotController()
    simulator = RobotSimulator()

    running = True

    while running:
        dt = clock.tick(60) / 1000

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        keys = pygame.key.get_pressed()

        command = None

        if keys[pygame.K_SPACE]:
            command = 0
        elif keys[pygame.K_q]:
            command = 5
        elif keys[pygame.K_e]:
            command = 6
        elif keys[pygame.K_UP]:
            command = 1
        elif keys[pygame.K_DOWN]:
            command = 2
        elif keys[pygame.K_LEFT]:
            command = 3
        elif keys[pygame.K_RIGHT]:
            command = 4

        v, w = robot.update(command)

        simulator.update(v, w, dt)
        simulator.draw(screen, command, robot.speed)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
