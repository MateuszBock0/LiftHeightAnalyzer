from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Candidate:
    y: int
    h: float
    score: float
    optical: bool

@dataclass
class Tracker:
    last: float | None = None
    misses: int = 0
    streak: int = 0
    armed: bool = False
    pending: float | None = None
    count: int = 0

    def step(self, candidates):
        lower = max(0, self.last - .75) if self.last is not None else 0
        upper = self.last + .75 if self.last is not None else math.inf
        recovery = self.misses >= 10 and self.last is not None
        if recovery:
            lower = self.last
            upper = math.inf
        eligible = [c for c in candidates if math.isfinite(c.h) and math.isfinite(c.score) and lower <= c.h <= upper and (not recovery or c.optical)]
        c = max(eligible, key=lambda c: c.score, default=None)
        if c is None:
            self.misses += 1
            self.pending = None
            self.count = 0
            self.streak = 0
            return None, 'RECOVERY' if recovery else 'HOLD', lower
        if recovery:
            self.count = self.count + 1 if self.pending is not None and abs(c.h - self.pending) <= .25 else 1
            self.pending = c.h
            if self.count < 3:
                self.misses += 1
                return None, 'CONFIRMATION', lower
        self.last = c.h
        self.misses = 0
        self.pending = None
        self.count = 0
        self.streak = self.streak + 1 if c.optical else 0
        self.armed = self.armed or self.streak >= 5
        return c, 'TRACKING', lower
