"""Track-assisted motorcycle detection and classification for a single video."""
from collections import Counter, deque

PERSON, CAR, BIKE, BUS, TRUCK = 0, 2, 3, 5, 7
VOTE_FRAMES = 10


def majority(history, frame_no, class_id):
    """One observation per frame, with the most recent label winning ties."""
    while history and history[0][0] <= frame_no - VOTE_FRAMES:
        history.popleft()
    history.append((frame_no, class_id))
    return Counter(label for _, label in reversed(history)).most_common(1)[0][0]


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return width * height / max(1, min(area_a, area_b))


def riding(person, bike):
    px, py, pr, pb = person[:4]
    bx, by, br, bb = bike[:4]
    h, w = pb - py, pr - px
    return (abs(px + pr - bx - br) <= w
            and py + 0.42 * h <= (by + bb) / 2 <= pb + 0.55 * h
            and bb >= pb - 0.15 * h
            and 0.38 * w <= br - bx <= 3 * w
            and overlap(person, bike) >= 0.18)


class RiderSupport:
    """Fuse rider and two-wheeler proposals before the regular BoT-SORT update."""

    def __init__(self):
        self.recent = deque(maxlen=5)

    def filter_boxes(self, detections):
        # Keep the original vehicle threshold. Weak bikes need independent rider evidence.
        vehicles = [d for d in detections if d[5] in (CAR, BUS, TRUCK) and d[4] >= 0.10]
        riders = [d for d in detections if d[5] == PERSON and d[4] >= 0.25]
        bikes = sorted((d for d in detections if d[5] == BIKE), key=lambda d: -d[4])
        accepted, observations = [], []
        for bike in bikes:
            if any(overlap(bike, other) > 0.65 for other in accepted):
                continue
            matches = [p for p in riders if riding(p, bike)]
            if matches and not any(v[4] >= 0.25 and overlap(bike, v) > 0.70 for v in vehicles):
                p = max(matches, key=lambda x: x[4])
                # The union represents the rider and bike as a single road user.
                box = [min(p[0], bike[0]), min(p[1], bike[1]),
                       max(p[2], bike[2]), max(p[3], bike[3])]
                observations.append((*box, bike[4]))
                scores = [max((old[4] for old in group if overlap(old, box) >= 0.45), default=0)
                          for group in self.recent]
                if sum(s > 0 for s in scores) >= 2 and max(scores + [bike[4]]) >= 0.10:
                    # This score is for association only, not motorcycle class confidence.
                    accepted.append(box + [max(p[4], bike[4]), BIKE])
                    continue
            if bike[4] >= 0.10:
                accepted.append(bike)
        self.recent.append(observations)
        return vehicles + accepted

    def __call__(self, predictor):
        for result in predictor.results:
            raw = result.boxes.data
            filtered = self.filter_boxes(raw.tolist())
            result.update(boxes=raw.new_tensor(filtered).reshape(-1, 6))


def track_frame(model, frame):
    return model.track(frame, persist=True, tracker="botsort.yaml",
                       classes=[PERSON, CAR, BIKE, BUS, TRUCK],
                       imgsz=960, conf=0.025, verbose=False)[0]
