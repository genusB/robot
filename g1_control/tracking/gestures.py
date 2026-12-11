"""Two-hand gestures in the tracker's hand values, for starting and ending camera control (console side).

The end gesture is a peace sign (✌: index and middle finger straight, ring and little finger bent) with
BOTH hands at once, held for END_SECONDS. It was chosen because a hand that grasps, pinches, points or
opens never looks like it, and needing both hands makes it hard to make by accident. While it is being
held, control freezes (nothing new is sent), so the robot does not copy the gesture; if you drop it
before END_SECONDS, control resumes.

Values are the tracker's calibrated hand values (0 = closed, 1000 = open), DOF order: little, ring,
middle, index, thumb bend, thumb rotation. The thumb does not matter.
"""
import time

END_SECONDS = 1.0
GRACE_SECONDS = 0.25        # a tracking dropout shorter than this does not restart the hold
MAX_AGE = 0.3               # older hand data is ignored
MIN_CONFIDENCE = 0.5
STRAIGHT, BENT = 650, 400   # value thresholds for an extended and a folded finger
COUNTDOWN_SECONDS = 3.0     # Start control: 3, 2, 1, then control begins


def peace_sign(values):
    little, ring, middle, index = values[:4]
    return index >= STRAIGHT and middle >= STRAIGHT and ring <= BENT and little <= BENT


def both_hands_peace(status, now=None):
    """True if the tracker status shows both hands, fresh and confident, each making a peace sign."""
    now = time.time() if now is None else now
    hands = (status or {}).get("hands") or {}
    for side in ("left", "right"):
        hand = hands.get(side) or {}
        values = hand.get("values")
        if (not hand.get("detected") or not values or hand.get("confidence", 0) < MIN_CONFIDENCE
                or now - float(hand.get("time", 0)) > MAX_AGE or not peace_sign(values)):
            return False
    return True


class EndGesture:
    """Tracks how long the end gesture has been held; feed it every tracker status."""

    def __init__(self, clock=time.monotonic, seconds=END_SECONDS):
        self.clock, self.seconds = clock, seconds
        self.since = self.last_seen = None

    def update(self, status, now=None):
        t = self.clock()
        if both_hands_peace(status, now):
            if self.since is None:
                self.since = t
            self.last_seen = t
        elif self.since is not None and t - self.last_seen > GRACE_SECONDS:
            self.since = self.last_seen = None
        return self

    @property
    def holding(self):
        return self.since is not None

    @property
    def held(self):
        return 0.0 if self.since is None else self.clock() - self.since

    @property
    def done(self):
        return self.holding and self.held >= self.seconds
