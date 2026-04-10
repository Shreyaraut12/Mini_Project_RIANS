"""
tracker.py — HazardTracker: motion estimation per track_id using box area change rate.

Motion thresholds (rate = (current_area - prev_area) / prev_area):
    fast_approaching  rate > 0.15  → M = 1.8
    approaching       rate > 0.05  → M = 1.4
    stationary        |rate| ≤ 0.05 → M = 1.0
    retreating        rate < -0.05 → M = 0.7
"""

import time


class HazardTracker:
    """
    Tracks bounding box area per track_id to estimate object motion.
    Cleans up stale entries after a configurable timeout.
    """

    def __init__(self, timeout: float = 2.0):
        """
        Args:
            timeout: Seconds before a track_id is forgotten if not seen.
        """
        self.previous_areas: dict[int, float] = {}
        self.last_seen: dict[int, float] = {}
        self.timeout = timeout

    def _cleanup_stale(self, current_time: float) -> None:
        """Remove track_ids not seen within the timeout window."""
        stale = [
            tid for tid, t in self.last_seen.items()
            if current_time - t > self.timeout
        ]
        for tid in stale:
            self.previous_areas.pop(tid, None)
            self.last_seen.pop(tid, None)

    def get_motion(self, track_id: int,
                   current_area: float) -> tuple[str, float]:
        """
        Estimate motion state and return multiplier M for the risk formula.

        Args:
            track_id: Unique object ID from ByteTrack.
            current_area: Bounding box pixel area this frame.

        Returns:
            (motion_label, M) — label is one of:
                'fast approaching', 'approaching', 'stationary', 'retreating'
            M is the corresponding risk multiplier.
        """
        current_time = time.time()
        self._cleanup_stale(current_time)

        motion_label = "stationary"
        M = 1.0

        if track_id in self.previous_areas:
            prev_area = self.previous_areas[track_id]
            if prev_area > 0:
                rate = (current_area - prev_area) / prev_area

                if rate > 0.15:
                    motion_label = "fast approaching"
                    M = 1.8
                elif rate > 0.05:
                    motion_label = "approaching"
                    M = 1.4
                elif rate < -0.05:
                    motion_label = "retreating"
                    M = 0.7
                # else stationary, M stays 1.0

        self.previous_areas[track_id] = current_area
        self.last_seen[track_id] = current_time

        return motion_label, M


# Backward-compatible alias — main.py imports ObjectTracker
ObjectTracker = HazardTracker
