"""Entry geometry from an ordered, mapped route and the public pose estimate."""
import numpy as np


KINDS = ('slope', 'underpass', 'wave', 'platform', 'threshold', 'fly_ramp')
FEATURES = ('valid', 'forward_in_heading', 'left_in_heading', 'remaining_path_m', *KINDS)


class MappedTerrainEntries:
    def __init__(self, goals, section_starts, section_kinds):
        self.goals = np.asarray(goals, dtype=float)
        stations = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.goals, axis=0), axis=1))]
        self.upcoming = [None] * len(goals)
        self.section_kinds = section_kinds
        previous = 0
        for section, entry in sorted(section_starts.items(), key=lambda item: item[1]):
            delta = self.goals[entry+1] - self.goals[entry]
            direction = delta / np.linalg.norm(delta)
            for waypoint in range(previous, entry+1):
                self.upcoming[waypoint] = (section, entry, direction, stations[entry]-stations[waypoint])
            previous = entry+1

    def observe(self, waypoint, estimate):
        """Remaining travel goes via the current target and every intervening corner."""
        upcoming = self.upcoming[waypoint]
        features = np.zeros(len(FEATURES), np.float32)
        if upcoming is not None:
            section, _, direction, after_target = upcoming
            pose = estimate['pose_world']
            forward = pose[:2, 0] / np.linalg.norm(pose[:2, 0])
            remaining = np.linalg.norm(self.goals[waypoint]-pose[:2, 3]) + after_target
            features[4 + KINDS.index(self.section_kinds[section])] = 1.
            features[:4] = (1., direction @ forward,
                           forward[0]*direction[1]-forward[1]*direction[0], remaining)
        estimate['mapped_terrain_entry'] = features
        return features
