"""Causal landing confirmation from observed body and ankle trajectories."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


MAX_GAP = .30
Box = tuple[int, int, int, int]
Side = str
Point = tuple[float, float]


@dataclass(frozen=True)
class Observation:
    track: int
    box: Box
    body: Point
    height: float
    ankles: dict[Side, Point]
    on_ground: frozenset[Side] = frozenset()
    above_ground: frozenset[Side] = frozenset()
    seated: frozenset[Side] = frozenset()
    soles: dict[Side, Point] = field(default_factory=dict)


@dataclass(frozen=True)
class LandingEvent:
    track: int
    first_seen: float
    contact: float
    confirmed: float
    point: Point | None


@dataclass(frozen=True)
class View:
    count: int = 0
    state: str = 'searching'
    box: Box | None = None
    event: LandingEvent | None = None


@dataclass
class Track:
    first_seen: float
    samples: deque = field(default_factory=deque)
    # For each side: last timestamp with approach evidence, approach rank.
    airborne: dict = field(default_factory=dict)
    contact: dict = field(default_factory=dict)
    confirmed: bool = False


@dataclass
class Contact:
    start: float
    anchor: Point
    pre_speed: float
    body_speed: float
    body_x: float
    points: list = field(default_factory=list)
    image_point: Point | None = None


def motion(samples, height):
    """Fit local velocity and signed acceleration in body heights per second."""
    t = np.array([sec for sec, _ in samples])
    t -= t[-1]
    y = np.array([p[1] for _, p in samples]) / height
    # Center position as well as time to keep the regression well conditioned.
    y -= y[-1]
    _, velocity, acceleration = np.linalg.lstsq(
        np.column_stack((np.ones(len(t)), t, .5*t*t)), y, rcond=None)[0]
    average = (y[-1] - y[0]) / -t[0]
    return float(average), float(velocity), float(acceleration)


def approach(rows, side):
    if len(rows) < 4 or rows[-1][0]-rows[0][0] < .26:
        return None
    current = rows[-1][1]
    height = float(np.median([item.height for _, item in rows]))
    points = [(t, item.ankles[side]) for t, item in rows if side in item.ankles]
    if len(points) < 4 or points[-1][0]-points[0][0] < .26 or points[-1][0] != rows[-1][0]:
        return None
    body_avg, _, acceleration = motion([(t, item.body) for t, item in rows], height)
    ankle_avg = (points[-1][1][1]-points[0][1][1]) / (height*(points[-1][0]-points[0][0]))
    dx = abs(current.body[0]-rows[0][1].body[0])/height
    above = sum(side in item.above_ground for _, item in rows)
    seated = sum(side in item.seated for _, item in rows)
    descending = body_avg >= .34 and ankle_avg >= .32 and above >= 2
    # Low side approaches can project onto the grass while still in the harness.
    span = rows[-1][0]-rows[0][0]
    low_side = (seated >= 3 and dx/span >= 1.25 and body_avg >= .10
                and ankle_avg >= -.18 and any(side in o.seated for _, o in rows[-3:]))
    # A foot can project onto distant grass before landing. For this view,
    # require both ankles to descend with the torso over several observations.
    other = 'right' if side == 'left' else 'left'
    paired = [o for _, o in rows if side in o.ankles and other in o.ankles]
    coupled = False
    if body_avg >= .63 and ankle_avg >= .58 and dx/span >= .55 and len(paired) >= 4:
        ankle_falls = np.array([paired[-1].ankles[s][1]-paired[0].ankles[s][1]
                                for s in (side, other)]) / height
        together = sum(abs(o.ankles[side][0]-o.ankles[other][0]) <= .22*height for o in paired)
        body_steps = np.diff([o.body[1] for _, o in rows])
        coupled = (min(ankle_falls) >= .24 and np.ptp(ankle_falls) <= .12
                   and together >= .75*len(paired)
                   and np.mean(body_steps >= -.025*height) >= .8
                   and sum(side in o.on_ground for _, o in rows) >= 2)
    if descending or low_side or coupled:
        return min(body_avg, 2.) + .15*min(abs(acceleration), 3.) + .25*min(above, 4)


def contact_is_slowing(contact, height):
    if len(contact.points) < 2:
        return False
    t1, p1 = contact.points[-1]
    t0, p0 = contact.points[max(0, len(contact.points)-3)]
    return abs(p1[1]-p0[1]) <= max(.35, .7*contact.pre_speed)*height*(t1-t0)


class LandingTracker:
    def __init__(self):
        self.count = 0
        self.reset()

    def reset(self):
        self.tracks = {}
        self.active = None
        self.last_confirmed = None
        self.last_time = None

    def update(self, now, observations):
        if self.last_time is not None and not 0 < now-self.last_time <= MAX_GAP:
            self.reset()
        self.last_time = now
        self.tracks = {key: track for key, track in self.tracks.items()
                       if now-track.samples[-1][0] <= MAX_GAP}
        visible = {obs.track: obs for obs in observations}
        ranked = {}
        for obs in observations:
            track = self.tracks.setdefault(obs.track, Track(now))
            track.samples.append((now, obs))
            while now-track.samples[0][0] > .58:
                track.samples.popleft()
            if track.confirmed:
                continue
            for side in obs.ankles:
                rank = approach(list(track.samples), side)
                # Preserve the last genuine airborne window until touchdown.
                if rank is not None:
                    track.airborne[side] = (now, rank)
            track.airborne = {side: evidence for side, evidence in track.airborne.items()
                              if now-evidence[0] <= 1.0}
            if track.airborne or track.contact:
                ranked[obs.track] = max((rank for _, rank in track.airborne.values()), default=0.)

        if self.active not in self.tracks:
            self.active = None
        if self.active in visible and self.active not in ranked:
            self.active = None
        if self.active is None and ranked:
            self.active = max(ranked, key=ranked.get)

        if self.active in visible:
            obs = visible[self.active]
            track = self.tracks[self.active]
            contact = self._touchdown(now, obs, track)
            if contact is not None:
                track.confirmed = True
                self.count += 1
                self.last_confirmed = (self.active, now + 1.5)
                self.active = None
                event = LandingEvent(obs.track, track.first_seen, contact.start, now, contact.image_point)
                return View(self.count, 'confirmed', obs.box, event)
            pending = any(contact_is_slowing(c, obs.height)
                          for side, contacts in track.contact.items() if side not in obs.seated
                          for c in contacts)
            return View(self.count, 'pending' if pending else 'approach', obs.box)

        if self.last_confirmed is not None:
            key, until = self.last_confirmed
            if now <= until:
                obs = visible.get(key)
                return View(self.count, 'confirmed', obs.box if obs else None)
            self.last_confirmed = None
        return View(self.count)

    @staticmethod
    def _touchdown(now, obs, track):
        contacts_by_side = {}
        confirmed = []
        for side in sorted(obs.on_ground & obs.ankles.keys()):
            foot = obs.ankles[side]
            contacts = []
            for contact in track.contact.get(side, ()):
                if (now-contact.points[-1][0] > .24 or now-contact.start > .45
                        or abs(foot[1]-contact.anchor[1]) > .18*obs.height):
                    continue
                contact.points.append((now, foot))
                if support_confirmed(now, obs, side, contact):
                    confirmed.append(contact)
                contacts.append(contact)

            if side in track.airborne:
                seed = contact_seed(now, obs, side, track.samples)
                if seed is not None:
                    contacts.append(seed)
            if contacts:
                contacts_by_side[side] = contacts
        track.contact = contacts_by_side
        return min(confirmed, key=lambda contact: contact.start, default=None)


def contact_seed(now, obs, side, rows):
    before = [(sec, sample) for sec, sample in rows
              if .001 < now-sec <= .48 and side in sample.ankles]
    if len(before) < 3 or now-before[-1][0] > .24:
        return None
    # Require actual descent of this ankle before considering support.
    stamp, first = before[0]
    span = now-stamp
    foot = obs.ankles[side]
    fall = (foot[1]-first.ankles[side][1])/obs.height
    if span >= .20 and fall >= .13:
        horizontal = abs(obs.body[0]-first.body[0])/(obs.height*span)
        return Contact(now, foot, fall/span, horizontal, obs.body[0], [(now, foot)], obs.soles.get(side))


def support_confirmed(now, obs, side, contact):
    span = now-contact.start
    if span < .27 or len(contact.points) < 4:
        return False
    positions = np.array([p for _, p in contact.points])
    if np.max(np.linalg.norm(positions-contact.anchor, axis=1)) <= .17*obs.height:
        return True
    if side in obs.seated:
        return False
    avg, velocity, acceleration = motion(contact.points, obs.height)
    horizontal = abs(obs.body[0]-contact.body_x)/(obs.height*span)
    return (contact.pre_speed-abs(avg) >= .28 and abs(avg) <= .42
            and (acceleration <= -.5 or abs(velocity) <= .30)
            and np.ptp(positions[:, 1]) <= .18*obs.height
            and horizontal <= max(.35, .90*contact.body_speed))
