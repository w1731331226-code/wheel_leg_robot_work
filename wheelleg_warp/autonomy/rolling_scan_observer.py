"""Use live LiDAR-to-CAD plane residuals to constrain inertial drift on rolling terrain."""
import numpy as np

from wheelleg_warp.autonomy.known_field_observer import KnownFieldObserver


class RollingScanObserver(KnownFieldObserver):
    def __init__(self, model, global_map, *, rolling_height=True):
        super().__init__(model, global_map)
        self.rolling_height = rolling_height
        self.supported_threshold_runup = False
        self.ground_registration = False
        self.last_planar_match = -np.inf
        self.match_time = -np.inf
        self.last_match = None

    def temporal_reference(self, stamp, points):
        # At 200 Hz individual sectors cover only 18 degrees. Constrain only the
        # translation components observable from this sector's measured surfaces.
        if not (self.ground_registration or self.rolling_height):
            return super().temporal_reference(stamp, points)
        dt = stamp-self.match_time
        if len(points)>=12 and (dt>=.0099 or self.supported_threshold_runup):
            self.match_time = stamp
            directions = (points[::max(1,len(points)//48)] @ self.mount_rotation.T) @ self.rotation.as_matrix().T
            origin = self.position+self.rotation.apply(self.mount)
            normals, residuals = [], []
            for ray in directions:
                hit = self.global_map.raycast(origin, ray)
                if not hit['valid']:
                    continue
                n = hit['normal_world']
                distance = np.linalg.norm(ray)
                if abs(n@ray) < .4*distance or abs(hit['distance_m']-distance)>.08:
                    continue
                normals.append(n)
                residuals.append(n@(hit['point_world_m']-origin-ray))
            if len(normals)>=8:
                matrix = np.asarray(normals)
                residuals = np.asarray(residuals)
                correction = np.linalg.lstsq(matrix, residuals, rcond=.12)[0]
                keep = abs(matrix@correction-residuals)<.008
                if keep.sum()>=8:
                    planes = matrix[keep]
                    correction = np.linalg.lstsq(planes,residuals[keep],rcond=.12)[0]
                    if np.linalg.norm(correction) < .05:
                        if self.ground_registration:
                            self.last_planar_match = stamp
                        height = self.position[2] + correction[2]
                        self.position += .6*correction
                        # Position innovations over time constrain drift velocity. A
                        # single accepted sector never directly sets a measured velocity.
                        if self.last_match is not None and stamp-self.last_match<.1:
                            if self.ground_registration:
                                self.velocity[2] += 8.*correction[2]
                            else:
                                self.velocity += 8.*correction
                        self.last_match = stamp
                        # A wall sector can locate the robot horizontally only.
                        # Publish a fresh height only when the observed plane normals
                        # constrain world Z and agree on the measured translation.
                        _, singular, axes = np.linalg.svd(planes, full_matrices=False)
                        vertical_coverage = np.sum(axes[singular >= .12*singular[0], 2]**2)
                        residual = float(np.sqrt(np.mean((planes@correction-residuals[keep])**2)))
                        if vertical_coverage >= .99 and residual <= .002:
                            return dict(accepted=True, reason='current_scan_to_CAD_height',
                                        inliers=int(keep.sum()), height_m=float(height), residual_m=residual,
                                        innovation_m=float(height-self.position[2]), current_returns_used=True,
                                        reference_source='current_ranges_matched_to_official_CAD',
                                        prior_is_sensor_measurement=False)
        result = super().temporal_reference(stamp, points)
        # An ambiguous parallel CAD layer cannot move both supported wheels up a step in one scan.
        if self.supported_threshold_runup and result['accepted'] and abs(result['innovation_m']) > .008:
            result.update(accepted=False, reason='threshold_height_conflicts_with_supported_prediction')
        return result
