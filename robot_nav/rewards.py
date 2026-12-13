from math import hypot

ROUTE = (
    (110, 1140),
    (560, 1140),
    (560, 180),
    (900, 180),
    (900, 490),
    (1220, 490),
    (1220, 800),
    (1730, 800),
)
COINS = (*ROUTE[1:-1], (330, 1140), (560, 845), (560, 485), (1480, 800))


class Rewards:
    def __init__(self):
        self.remaining = set(COINS)
        self.bursts = []
        self.bonus = 0

    @property
    def count(self):
        return len(COINS) - len(self.remaining)

    @property
    def score(self):
        return self.count * 100 + self.bonus

    def check(self, x, y):
        for p in tuple(self.remaining):
            if hypot(p[0] - x, p[1] - y) <= 52:
                self.remaining.remove(p)
                self.bursts.append((p, 0))

    def update(self, dt):
        self.bursts = [(p, t + dt) for p, t in self.bursts if t + dt < 0.84]
