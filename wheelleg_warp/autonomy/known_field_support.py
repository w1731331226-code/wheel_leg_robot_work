"""Existing per-wheel support interface anchored to the registered static CAD.

Live scans continue updating both maps; unmapped support uses the live fit.
CAD supplies geometric planes, never contacts, readiness or fresh returns.
"""
import numpy as np

from wheelleg_warp.autonomy.local_support import LocalSupportMap
from wheelleg_warp.autonomy.tyre_design import RADIUS as TYRE_RADIUS


class KnownFieldSupport(LocalSupportMap):
    def __init__(self, global_map):
        super().__init__()
        self.global_map = global_map

    def add_scan(self, packet, sensor_pose):
        accepted = super().add_scan(packet, sensor_pose)
        if accepted:
            self.global_map.add_scan(packet, sensor_pose)
        return accepted

    def _wheel_surface(self, point):
        return self.global_map.support_at(point)

    def query(self, wheel_bottom_world, time_s, *, tread=None):
        points = np.asarray(wheel_bottom_world, float)
        # Complete CAD tread support replaces every live-fit control field below.
        fit_live = tread is None or not np.isfinite(tread[0]).all()
        result = super().query(points, time_s, fit=fit_live)
        if fit_live:
            result['live_valid'] = result['valid'].copy()
            result['live_height_m'] = result['height_m'].copy()
        result['static_prior'] = np.zeros(2, bool)
        result['source'] = ['live_lidar' if valid else 'unknown' for valid in result['valid']]
        if tread is not None:
            gaps, facets = tread
            result['tread_gap_m'] = gaps
            for side, face in zip(np.flatnonzero(np.isfinite(gaps)), facets):
                normal = np.cross(face[1]-face[0], face[2]-face[0])
                normal /= np.copysign(np.linalg.norm(normal), normal[2])
                plane = np.r_[-normal[:2], normal @ face[0]] / normal[2]
                result['plane'][side], result['normal'][side] = plane, normal
                result['height_m'][side] = plane[:2] @ points[side,:2] + plane[2]
                result['valid'][side] = result['static_prior'][side] = True
                result['direct_return'][side] = False
                result['age_s'][side] = np.inf
                result['source'][side] = 'official_CAD_finite_tread'
            return result
        for side in range(2):
            hit = self._wheel_surface(points[side])
            if not hit['valid'] or abs(hit['normal_world'][2]) < .1:
                continue
            normal = hit['normal_world'].copy()
            if normal[2] < 0:
                normal *= -1
            point = hit['point_world_m']
            plane = np.r_[-normal[:2] / normal[2], normal @ point / normal[2]]
            result['valid'][side] = True
            result['height_m'][side] = point[2]
            result['plane'][side], result['normal'][side] = plane, normal
            result['static_prior'][side] = True
            result['source'][side] = 'official_CAD_prior'
            result['age_s'][side] = np.inf
            result['direct_return'][side] = False
        result['domain'] = 'Registered static CAD support, live fit outside mapped support; not contact measurement'
        return result


class UndulatingWheelSupport(KnownFieldSupport):
    """Find the tread contact candidate on the original rounded road bumps."""

    def __init__(self, global_map, observer):
        super().__init__(global_map)
        self.observer = observer
        self.offsets = np.linspace(-.9*TYRE_RADIUS, .9*TYRE_RADIUS, 13)
        self.arc = np.sqrt(TYRE_RADIUS**2-self.offsets**2)

    def _wheel_surface(self, point):
        hit = super()._wheel_surface(point)
        if hit.get('part_id') not in (153, 181):
            return hit
        forward = self.observer.rotation.as_matrix()[:2,0].copy()
        forward /= np.linalg.norm(forward)
        lateral = np.array([-forward[1],forward[0]])
        best, highest = hit, -np.inf
        for offset, arc in zip(self.offsets,self.arc):
            xy = point[:2]+offset*forward
            candidate = self.global_map.raycast([*xy,point[2]+.15], [0.,0.,-1.])
            if candidate['part_id'] not in (153,181):
                continue
            height = candidate['point_world_m'][2]+arc
            if height > highest:
                # At a ridge the supporting normal is set by the wheel arc,
                # even when neither neighbouring CAD face has that normal.
                n = candidate['normal_world']
                if abs(n[2]) < .1:
                    continue
                highest = height
                horizontal = -(offset/arc)*forward + (n[:2]@lateral/n[2])*lateral
                normal = np.r_[horizontal, 1.]
                best = dict(candidate, normal_world=normal/np.linalg.norm(normal))
        return best
