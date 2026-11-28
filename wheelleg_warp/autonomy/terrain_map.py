"""Short-lived local elevation observations from visible, pose-registered LiDAR returns.

The caller supplies poses from an estimator (or explicitly labelled oracle fixtures).
No simulator state or terrain labels are accessed here. Missing returns stay unknown.
"""
from collections import deque

import numpy as np

RESOLUTION = .05
X_MIN, X_MAX = -1.5, 3.
Y_MIN, Y_MAX = -1.5, 1.5
MAX_AGE = .3
SHAPE = (90, 60)


def checked_pose(value):
    pose = np.asarray(value, dtype=np.float64)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-9)
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-6)):
        raise ValueError('Finite proper rigid pose required')
    return pose


class LocalHeightMap:
    """5cm cells, x-forward/y-left/gravity-up; heights relative to current body origin."""
    def __init__(self):
        self.frames = deque()
        self.last_scan = -np.inf
        self.last_observation = -np.inf

    def add_scan(self, packet, sensor_pose):
        stamp = float(np.asarray(packet['time_s']).item())
        points = np.asarray(packet['points_sensor_m'])
        valid = np.asarray(packet['valid'])
        if (not np.isfinite(stamp) or valid.dtype != np.bool_
                or points.shape != valid.shape + (3,) or not np.isfinite(points[valid]).all()):
            raise ValueError('Finite timestamp and valid XYZ returns required')
        pose = checked_pose(sensor_pose)
        if stamp <= self.last_scan:
            return False
        world_points = points[valid].astype(np.float64) @ pose[:3, :3].T + pose[:3, 3]
        self.frames.append((stamp, world_points))
        self.last_scan = stamp
        while self.frames and self.frames[0][0] < stamp - MAX_AGE - 1e-9:
            self.frames.popleft()
        return True

    def observe(self, body_pose, time_s):
        pose = checked_pose(body_pose)
        now = float(time_s)
        if (not np.isfinite(now) or now < self.last_observation
                or self.last_scan > now + 1e-9):
            raise ValueError('Observation time must be monotonic and not precede scan time')
        heading = pose[:2, 0]
        if np.linalg.norm(heading) < 1e-6:
            raise ValueError('Body heading is undefined when its forward axis is vertical')
        self.last_observation = now
        while self.frames and self.frames[0][0] < now - MAX_AGE - 1e-9:
            self.frames.popleft()
        yaw = np.arctan2(heading[1], heading[0])
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        heights = np.zeros(SHAPE, np.float32)
        observed = np.full(SHAPE, -np.inf)
        for stamp, points in self.frames:
            local = (points - pose[:3, 3]) @ rotation
            inside = ((local[:, 0] >= X_MIN) & (local[:, 0] < X_MAX)
                      & (local[:, 1] >= Y_MIN) & (local[:, 1] < Y_MAX))
            local = local[inside]
            indices = np.floor((local[:, :2] - [X_MIN, Y_MIN]) / RESOLUTION).astype(int)
            indices = np.minimum(indices, np.array(SHAPE) - 1)
            frame = np.full(SHAPE, -np.inf)
            np.maximum.at(frame, (indices[:, 0], indices[:, 1]), local[:, 2])
            seen = np.isfinite(frame)
            # New observed ground replaces an older obstacle; missing cells do not.
            heights[seen] = frame[seen]
            observed[seen] = stamp
        valid = np.isfinite(observed)
        age = np.full(SHAPE, MAX_AGE, np.float32)
        age[valid] = np.clip(now - observed[valid], 0, MAX_AGE)
        return dict(height_m=heights, valid=valid, age_s=age, time_s=np.array(now))
