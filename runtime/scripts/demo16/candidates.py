"""A low-cost landing shortlist and conservative single-landing scheduling."""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from demo15.athlete import approach_frames
from demo15.evidence import MAX_SHOE_FRAME_GAP, stabilized


@dataclass(frozen=True)
class Candidate:
    key: int
    times: tuple[float, ...]
    seated: bool
    strong: bool
    motion: tuple[bool, bool, float] | None = None
    has_uncertain_motion: bool = True

    @property
    def weak(self):
        return (not self.seated and not self.strong and not self.has_uncertain_motion
                and self.motion is not None and not self.motion[1])

    @property
    def priority(self):
        slowdown, falling, speed = self.motion or (False, False, 0.)
        return (-self.strong, -slowdown, -falling, -self.seated, -speed, self.times[0], self.key)


def shortlist(streams, timestamps, start, end, config, strong_ids):
    candidates = {}
    for key, sequence in streams.items():
        observed = [t for t, item in zip(timestamps, sequence, strict=True) if item is not None]
        possible = {}
        support = max(config.support_seconds, .10) + 1e-6
        for index, seated in approach_frames(sequence, timestamps, start, end):
            time = timestamps[index]
            # Person samples are an upper bound on shoe samples. Keep any
            # frame for which some same-foot sequence could meet the rules.
            left = bisect_left(observed, time - .30 - 1e-9)
            current = bisect_left(observed, time)
            right = bisect_right(observed, time + support + 1e-9)
            if current - left < 2 or right - current < 3 or observed[right - 1] - time < .065 - 1e-9:
                continue
            possible[index] = seated
        if possible:
            candidates[key] = Candidate(key, tuple(timestamps[i] for i in possible),
                                        any(possible.values()), key in strong_ids)
    return candidates


def motion_signal(sequence, rows, center, timestamps):
    """Fit image-plane motion using original timestamps and one camera segment."""
    lo = bisect_left(timestamps, center - .25)
    hi = bisect_right(timestamps, center + .25)
    samples = []
    segment = rows[bisect_left(timestamps, center)]['camera_segment']
    for i in range(lo, hi):
        if not rows[i]['camera_stable'] or rows[i]['camera_segment'] != segment:
            return None
        item = sequence[i]
        if item is None:
            continue
        x1, y1, x2, y2 = item['bbox']
        samples.append((i, timestamps[i], y2-y1, (x1+x2)/2, (y1+y2)/2, y2))
    if (len(samples) < 5 or samples[-1][1] - samples[0][1] < .25
            or sum(sample[1] < center for sample in samples) < 2
            or sum(sample[1] > center for sample in samples) < 2
            or any(b[0] - a[0] > MAX_SHOE_FRAME_GAP for a, b in zip(samples, samples[1:]))):
        return None
    times = np.array([sample[1] - center for sample in samples])
    height = max(1., float(np.median([sample[2] for sample in samples])))
    positions = np.array([[stabilized((x, y), rows[i])[1], stabilized((x, bottom), rows[i])[1]]
                          for i, _, _, x, y, bottom in samples])
    if not np.isfinite(positions).all():
        return None
    positions = (positions-positions[0])/height
    # A three-sample median suppresses single-frame bounding box jumps.
    smooth = positions.copy()
    for i in range(1, len(positions)-1):
        smooth[i] = np.median(positions[i-1:i+2], axis=0)
    factors = np.column_stack((np.ones(len(times)), times, times**2))
    _, velocity, half_acceleration = np.linalg.lstsq(factors, smooth, rcond=None)[0]
    pre = velocity + 2 * half_acceleration * times[0]
    post = velocity + 2 * half_acceleration * times[-1]
    falling = bool(np.all(pre > 0) and np.all(smooth[-1] > smooth[0]))
    slowing = bool(falling and np.all(post < pre))
    return slowing, falling, max(0., float(np.mean(pre)))


def rank_candidates(candidates, streams, rows, timestamps):
    ranked = []
    for c in candidates.values():
        signals = [motion_signal(streams[c.key], rows, time, timestamps) for time in c.times]
        known = [signal for signal in signals if signal is not None]
        ranked.append(Candidate(c.key, c.times, c.seated, c.strong, max(known, default=None),
                                len(known) != len(signals)))
    return sorted(ranked, key=lambda c: c.priority)


def verified_interval(rows, result):
    event = result['event']
    if not event.get('motion_diagnostics', {}).get('counter_evidence_complete'):
        return None
    evidence = next((item['evidence_frames'] for item in result.get('candidate_diagnostics', ())
                     if item['state'] == 'support_confirmed' and item['frame_id'] == event['frame_id']
                     and item['foot_track_id'] == event['foot_track_id']), ())
    pre = [index for index in evidence if index < event['frame_id']]
    if not pre:
        return None
    start, end = min(pre), event['confirmation_frame']
    if end <= event['frame_id'] or any(not row['camera_stable'] or
            row['camera_segment'] != event['camera_segment'] for row in rows[start:end+1]):
        return None
    return rows[start]['timestamp'], rows[end]['timestamp']


def review_in_order(ranked, review, counters):
    """Defer only a weak candidate contained in one already verified landing."""
    confirmed, deferred = {}, []
    intervals = []
    contacts = []
    allow_skip = True

    def review_one(candidate):
        if reviewed := review(candidate.key):
            rows, result = reviewed
            confirmed[candidate.key] = reviewed
            return result['event']['timestamp'], verified_interval(rows, result)
        return None

    for index, candidate in enumerate(ranked):
        if allow_skip and candidate.weak and any(
                start <= candidate.times[0] and candidate.times[-1] <= end for start, end in intervals):
            deferred.append(candidate)
            continue
        if index:
            counters['rechecked'] += 1
        reviewed = review_one(candidate)
        if reviewed is None:
            continue
        contact, interval = reviewed
        overlap = any(start <= contact <= end for start, end in intervals)
        if interval is not None:
            lo, hi = interval
            overlap |= any(lo <= end and start <= hi for start, end in intervals)
            overlap |= any(lo <= earlier <= hi for earlier in contacts)
            intervals.append(interval)
        contacts.append(contact)
        if overlap:
            allow_skip = False
            for blocked in deferred:
                counters['rechecked'] += 1
                review_one(blocked)
            deferred.clear()
    counters['skipped'] += len(deferred)
    return confirmed
