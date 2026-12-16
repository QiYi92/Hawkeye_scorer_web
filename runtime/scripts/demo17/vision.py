"""Per-frame pose association, background registration and landing evidence."""
import os
from pathlib import Path

import cv2
import numpy as np

from demo14.tracker import paper_region
from demo15.athlete import CandidateAssociator
from demo15.evidence import CameraRegistration
from demo15.extraction import ground_mask

from .landing import MAX_GAP, LandingTracker, Observation


def load_pose_analyzer(root, device, fps, cache_name, *, rknn_model=None):
    import torch
    from src.landing_detection.pose import PoseDetector, PoseDetectorConfig

    os.environ.setdefault('YOLO_CONFIG_DIR', str(root/'.cache'/cache_name/'ultralytics'))
    (Path(os.environ['YOLO_CONFIG_DIR'])/'Ultralytics').mkdir(parents=True, exist_ok=True)
    if device == 'auto':
        device = ('0' if torch.cuda.is_available() else
                  'mps' if torch.backends.mps.is_available() else 'cpu')
    detector = PoseDetector(PoseDetectorConfig(
        model_name=str(rknn_model if device == 'rknn' else root/'yolo11n-pose.pt'), confidence_threshold=.20,
        keypoint_confidence_threshold=.35, image_size=640, device=device,
    ))
    try:
        detector.detect_all(np.zeros((720, 1280, 3), np.uint8))
    except BaseException:
        detector.close()
        raise
    return Analyzer(detector, fps)


class GroundReference:
    def __init__(self):
        self.mask = self.transform = None
        self.observed = self.checked = float('-inf')

    def update(self, frame, transform, now):
        if now-self.checked >= .30:
            self.checked = now
            h, w = frame.shape[:2]
            size = (min(w, 480), round(h*min(w, 480)/w))
            preview = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            paper = paper_region(preview)
            if paper is not None:
                ground = ground_mask(preview, paper)
                self.mask = cv2.morphologyEx(ground.astype(np.uint8), cv2.MORPH_CLOSE,
                                            np.ones((7, 7), np.uint8))
                self.transform = np.diag([size[0]/w, size[1]/h, 1.]) @ transform
                self.observed = now
        if now-self.observed > .9:
            self.mask = None

    def assess(self, foot, height):
        if self.mask is None:
            return False, False
        x, y = np.rint((self.transform @ np.array([*foot, 1.]))[:2]).astype(int)
        height *= np.linalg.norm(self.transform[1, :2])
        # The sole is generally a few pixels below the detected ankle.
        y += max(1, round(.07*height))
        h, w = self.mask.shape
        if not (0 <= y < h and 0 <= x < w):
            return False, False
        # Sample near the projected sole to tolerate person-shaped holes.
        radius = max(2, min(6, round(.09*height)))
        strip = self.mask[:, max(0, x-radius):x+radius+1]
        support = bool(np.mean(strip[max(0, y-1):y+3]) >= .32)
        # Count airborne evidence only above visible ground in the same
        # column. A hole in the grass or a point outside the frame is unknown.
        below = strip[y+max(3, round(.14*height)):]
        above = bool(not support and not strip[:y+1].any() and
                     below.size and np.any(below.mean(axis=1) >= .60))
        return support, above


def torso(pose):
    coordinates = pose.keypoints[[5, 6, 11, 12]]
    if pose.keypoint_confidences is None:
        good = (coordinates > 0).all(axis=1)
    else:
        good = (coordinates > 0).all(axis=1) & (pose.keypoint_confidences[[5, 6, 11, 12]] >= .35)
    # Use consistent landmark geometry across frames, including profile views.
    if good[2:].any():
        return coordinates[2:][good[2:]].mean(axis=0)
    x1, y1, x2, y2 = pose.bbox
    return (x1+x2)/2, y1+.55*(y2-y1)


def seated_sides(pose, height):
    """Supported thigh in front with the foot extended away from the hip."""
    seated = set()
    points = pose.keypoints
    for side, hip, knee, ankle in (('left', 11, 13, 15), ('right', 12, 14, 16)):
        conf = pose.keypoint_confidences
        indices = [hip, knee, ankle]
        if (points[indices] <= 0).any() or (conf is not None and (conf[indices] < .35).any()):
            continue
        kx, ky = points[knee]-points[hip]
        ax, _ = points[ankle]-points[hip]
        if abs(kx) >= .13*height and ky <= .14*height and abs(ax) >= .23*height and kx*ax > 0:
            seated.add(side)
    return frozenset(seated)


class Analyzer:
    def __init__(self, detector, fps):
        self.detector = detector
        self.fps = fps
        self.landing = LandingTracker()
        self.generation = None
        self.last_time = None
        self.shape = None
        self.track_epoch = 0
        self.reset_motion()

    def reset_motion(self):
        self.registration = CameraRegistration()
        self.ground = GroundReference()
        self.reset_tracks()

    def reset_tracks(self):
        self.track_epoch += 1
        self.observations = ()
        self.associator = CandidateAssociator(self.fps)
        self.landing.reset()
        self.index = 0

    def analyze(self, frame, timestamp, generation):
        if (generation != self.generation or frame.shape != self.shape
                or self.last_time is None or not 0 < timestamp-self.last_time <= MAX_GAP):
            self.reset_motion()
        self.generation = generation
        self.last_time = timestamp
        self.shape = frame.shape

        h, w = frame.shape[:2]
        excluded = np.zeros((h, w), np.uint8)
        candidates = []
        for pose in self.detector.detect_all(frame):
            x1, y1, x2, y2 = pose.bbox
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2-x1 < 8 or y2-y1 < max(18, .03*h):
                continue
            excluded[y1:y2, x1:x2] = 1
            roi = frame[y1:y2, x1:x2]
            hsv = cv2.cvtColor(cv2.resize(roi, (32, 48)), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            candidates.append(dict(bbox=(x1, y1, x2, y2), track_id=-1, pose=pose,
                                   appearance=cv2.normalize(hist, None, alpha=1., norm_type=cv2.NORM_L1)))
        camera = self.registration.update(frame, excluded)
        if not camera['camera_stable']:
            self.ground = GroundReference()
            self.reset_tracks()
            return self.landing.update(timestamp, [])

        transform = np.asarray(camera['camera_transform'])
        inverse = np.linalg.inv(transform)
        self.ground.update(frame, transform, timestamp)
        self.index += 1
        self.associator.update(candidates, self.index, (w, h))
        observations = []
        for candidate in candidates:
            pose = candidate['pose']
            box = candidate['bbox']
            size = box[3]-box[1]
            height = float(size*np.linalg.norm(inverse[1, :2]))
            ankle_points = {}
            soles = {}
            on, above = set(), set()
            for side, foot in (('left', pose.foot_points.left), ('right', pose.foot_points.right)):
                if foot is None or not (1 < foot[0] < w-2 and 1 < foot[1] < h-2):
                    continue
                point = tuple((inverse @ np.array([*foot, 1.]))[:2])
                ankle_points[side] = point
                soles[side] = (int(foot[0]), min(h-1, int(foot[1]) + max(1, round(.07*size))))
                support, airborne = self.ground.assess(point, height)
                if support:
                    on.add(side)
                if airborne:
                    above.add(side)
            body = tuple((inverse @ np.array([*torso(pose), 1.]))[:2])
            observations.append(Observation(candidate['candidate_id'], box, body, height,
                                            ankle_points, frozenset(on), frozenset(above),
                                            seated_sides(pose, size), soles))
        self.observations = tuple(observations)
        return self.landing.update(timestamp, observations)
