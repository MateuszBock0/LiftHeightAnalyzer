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
    confirm_jumps: bool = False
    jump_pending: float | None = None
    jump_count: int = 0

    def step(self, candidates):
        lower = max(0, self.last - .75) if self.last is not None else 0
        upper = math.inf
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
            self.jump_pending = None
            self.jump_count = 0
            return None, 'RECOVERY' if recovery else 'HOLD', lower
        if recovery:
            self.count = self.count + 1 if self.pending is not None and abs(c.h - self.pending) <= .25 else 1
            self.pending = c.h
            if self.count < 3:
                self.misses += 1
                return None, 'CONFIRMATION', lower
        # No upper search boundary. An abrupt advance still requires
        # repeated image evidence before it can move the lower boundary.
        # This prevents a single bright/dark artefact from locking tracking.
        if self.confirm_jumps and not recovery and self.last is not None and c.h-self.last>1.5:
            self.jump_count = self.jump_count+1 if self.jump_pending is not None and abs(c.h-self.jump_pending)<=.75 else 1
            self.jump_pending = c.h
            if self.jump_count<3:
                nearby=[v for v in eligible if v.h-self.last<=1.5]
                c=max(nearby,key=lambda v:v.score,default=None)
                if c is None:
                    self.misses+=1
                    return None,'CONFIRMATION',lower
            else:
                self.jump_count=0; self.jump_pending=None
        else:
            self.jump_count=0; self.jump_pending=None
        self.last = c.h
        self.misses = 0
        self.pending = None
        self.count = 0
        self.streak = self.streak + 1 if c.optical else 0
        self.armed = self.armed or self.streak >= 5
        return c, 'TRACKING', lower

