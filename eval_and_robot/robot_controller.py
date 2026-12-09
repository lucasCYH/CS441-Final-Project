
class RobotController:

    def __init__(self):
        self.speed = 2.0
        self.min_speed = 0.5
        self.max_speed = 5.0
        self.speed_step = 0.5
        self.turn_speed = 3.0

        self.v = 0.0
        self.w = 0.0
        self.motion = 0
        self.last_command = None

    def update(self, command):

        if command is None or command == 7:
            self.motion = 0

        elif command in [0, 1, 2, 3, 4]:
            self.motion = command

        elif command == 5:
            if self.last_command != 5:
                self.speed = min(
                    self.speed + self.speed_step,
                    self.max_speed
                )

        elif command == 6:
            if self.last_command != 6:
                self.speed = max(
                    self.speed - self.speed_step,
                    self.min_speed
                )

        self.v = 0.0
        self.w = 0.0

        if self.motion == 1:
            self.v = self.speed

        elif self.motion == 2:
            self.v = -self.speed

        elif self.motion == 3:
            self.w = self.turn_speed

        elif self.motion == 4:
            self.w = -self.turn_speed

        self.last_command = command

        return self.v, self.w


if __name__ == "__main__":

    robot = RobotController()

    commands = [1, 5, 5, 3, 4, 2, 6, 0, None]

    for command in commands:
        v, w = robot.update(command)

        print(
            f"Command: {command}, "
            f"v: {v}, w: {w}, "
            f"Speed: {robot.speed}"
        )
