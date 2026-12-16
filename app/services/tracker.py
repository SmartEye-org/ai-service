"""
PersonTracker — IoU-based multi-person tracker with stable cross-frame track IDs
and sliding-window action smoothing.
"""
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple


@dataclass
class Track:
    """A tracked person with smoothed behavior state."""

    track_id: str
    bbox: List[int]  # [x1, y1, x2, y2]
    confidence: float
    action: str = "unknown"
    behavior_confidence: float = 0.0
    age: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    camera_id: str = ""
    action_history: List[str] = field(default_factory=list)
    last_confirmed_action: str = "unknown"

    def update(
        self,
        bbox: List[int],
        confidence: float,
        action: str,
        behavior_confidence: float = 0.0,
    ) -> None:
        """Update track state and apply 5-frame majority smoothing on action."""
        self.bbox = bbox
        self.confidence = confidence
        self.behavior_confidence = behavior_confidence
        self.age = 0

        self.action_history.append(action)
        if len(self.action_history) > 5:
            self.action_history.pop(0)

        most_common_action, count = Counter(self.action_history).most_common(1)[0]
        if count >= 2:
            self.last_confirmed_action = most_common_action
        elif (
            len(self.action_history) == 1
            and action not in ("lying", "running", "unknown")
        ):
            # Allow immediate non-violation actions on frame 1 (e.g. single-image uploads)
            # while still requiring >=2 frames before confirming violation actions.
            self.last_confirmed_action = action

        self.action = self.last_confirmed_action

    @property
    def center(self) -> Tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2,
        )

    @property
    def area(self) -> float:
        return max(0.0, float(self.bbox[2] - self.bbox[0])) * max(
            0.0, float(self.bbox[3] - self.bbox[1])
        )


def compute_iou(box1: List[int], box2: List[int]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] bounding boxes."""
    w1 = max(0, box1[2] - box1[0])
    h1 = max(0, box1[3] - box1[1])
    w2 = max(0, box2[2] - box2[0])
    h2 = max(0, box2[3] - box2[1])
    if w1 == 0 or h1 == 0 or w2 == 0 or h2 == 0:
        return 0.0

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    union = w1 * h1 + w2 * h2 - intersection
    return float(intersection / (union + 1e-6))


class PersonTracker:
    """Greedy IoU multi-person tracker assigning stable cross-frame track IDs."""

    def __init__(
        self,
        camera_id: str = "unknown",
        iou_threshold: float = 0.3,
        max_age: int = 15,
        id_prefix: str = "track",
    ) -> None:
        self.camera_id = camera_id
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.id_prefix = id_prefix

        self._tracks: Dict[str, Track] = {}
        self._next_id: int = 1
        self._frame_count: int = 0

    def _new_track_id(self) -> str:
        tid = f"{self.id_prefix}-{self.camera_id}-{self._next_id:04d}"
        self._next_id += 1
        return tid

    def update(self, detections: List[Dict]) -> List[Track]:
        """Match detections to active tracks or initialize new tracks."""
        self._frame_count += 1

        for track in self._tracks.values():
            track.age += 1

        if not detections:
            self._cleanup()
            return []

        matched_track_indices = set()
        matched_det_indices = set()

        track_ids = list(self._tracks.keys())
        det_bboxes = [d["bbox"] for d in detections]
        track_bboxes = [self._tracks[tid].bbox for tid in track_ids]

        if track_ids and det_bboxes:
            scored_pairs: List[Tuple[float, int, int]] = []
            for i, tbbox in enumerate(track_bboxes):
                for j, dbbox in enumerate(det_bboxes):
                    score = compute_iou(tbbox, dbbox)
                    if score >= self.iou_threshold:
                        scored_pairs.append((score, i, j))

            scored_pairs.sort(key=lambda item: item[0], reverse=True)
            for _score, i, j in scored_pairs:
                if i in matched_track_indices or j in matched_det_indices:
                    continue

                tid = track_ids[i]
                det = detections[j]
                self._tracks[tid].update(
                    bbox=det["bbox"],
                    confidence=det.get("confidence", 1.0),
                    action=det.get("action", "unknown"),
                    behavior_confidence=det.get("behavior_confidence", 0.0),
                )
                matched_track_indices.add(i)
                matched_det_indices.add(j)

        for j, det in enumerate(detections):
            if j not in matched_det_indices:
                new_id = self._new_track_id()
                track = Track(
                    track_id=new_id,
                    bbox=det["bbox"],
                    confidence=det.get("confidence", 1.0),
                    behavior_confidence=det.get("behavior_confidence", 0.0),
                    camera_id=self.camera_id,
                )
                # Feed initial action into smoothing window consistently
                track.update(
                    bbox=det["bbox"],
                    confidence=det.get("confidence", 1.0),
                    action=det.get("action", "unknown"),
                    behavior_confidence=det.get("behavior_confidence", 0.0),
                )
                self._tracks[new_id] = track

        self._cleanup()
        return [t for t in self._tracks.values() if t.age == 0]

    def _cleanup(self) -> None:
        stale = [tid for tid, t in self._tracks.items() if t.age > self.max_age]
        for tid in stale:
            del self._tracks[tid]

    def get_all_tracks(self) -> List[Track]:
        return list(self._tracks.values())

    def get_track(self, track_id: str) -> Optional[Track]:
        return self._tracks.get(track_id)
