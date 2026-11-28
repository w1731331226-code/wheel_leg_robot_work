"""Official static terrain prior and real registered LiDAR updates in one global map.

CAD data is explicitly labelled as prior knowledge; it never receives fabricated
sensor timestamps. Motion preparation and body-state checks belong to the executor.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from wheelleg_warp.autonomy.terrain_map import LocalHeightMap, MAX_AGE


@lru_cache(maxsize=1)
def _static_prior(path, translation):
    with np.load(path, allow_pickle=False) as data:
        origin = data['origin_m']
        resolution = float(data['resolution_m'])
        shape = tuple(map(int, data['shape']))
        offsets, heights, normals = data['offsets'], data['z_m'], data['normal_world']
        part_ids, solid_parts = data['part_id'], data['part_is_solid']
    if (origin.shape != (2,) or resolution <= 0 or offsets.shape != (int(np.prod(shape))+1,)
            or offsets[0] != 0 or offsets[-1] != len(heights) or np.any(np.diff(offsets) < 0)
            or normals.shape != (len(heights),3) or part_ids.shape != heights.shape
            or not np.isfinite(heights).all() or not np.isfinite(normals).all()):
        raise ValueError('Invalid layered terrain prior')
    origin += translation[:2]
    heights += translation[2]
    for layer in (origin, offsets, heights, normals, part_ids, solid_parts):
        layer.setflags(write=False)
    return origin, resolution, shape, offsets, heights, normals, part_ids, solid_parts


@lru_cache(maxsize=1)
def _static_ray_scene(root):
    import mujoco
    path = root/'pruned_map_preview/scene.mjb'
    if not path.exists():
        path = root/'mujoco_full_map_preview/scene.mjb'
    model = mujoco.MjModel.from_binary_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = np.array([int(model.geom(i).name.removeprefix('cad_')) for i in range(model.ngeom)], np.int32)
    return (model, data), ids


class KnownFieldLidarMap:
    observation_action_required = False

    def __init__(self, prior_path, *, world_translation_m=(0., 0., 0.)):
        self.world_translation = np.asarray(world_translation_m, float)
        if self.world_translation.shape != (3,) or not np.isfinite(self.world_translation).all():
            raise ValueError('Finite CAD-to-world translation required')
        (self.origin, self.resolution, self.shape, self.offsets, self.heights, self.normals,
         self.part_ids, self.solid_parts) = _static_prior(Path(prior_path).resolve(), tuple(self.world_translation))
        self.local = LocalHeightMap()
        self.lidar_height = np.full(self.shape, np.nan, np.float32)
        self.lidar_stamp = np.full(self.shape, -np.inf)
        self.prior_path = str(Path(prior_path).resolve())
        self._geometry = None
        self._geometry_part_ids = None

    @classmethod
    def official(cls, *, world_translation_m=(0., 0., 0.)):
        return cls(Path(__file__).resolve().parents[1] /
                   'research/robomaster_2026_official/terrain_prior.npz',
                   world_translation_m=world_translation_m)

    def add_scan(self, packet, sensor_pose):
        if not self.local.add_scan(packet, sensor_pose):
            return False
        stamp, points = self.local.frames[-1]
        indices = np.floor((points[:, :2] - self.origin) / self.resolution).astype(int)
        keep = ((indices >= 0) & (indices < self.shape)).all(axis=1)
        indices, points = indices[keep], points[keep]
        frame = np.full(self.shape, -np.inf, np.float32)
        np.maximum.at(frame, (indices[:, 0], indices[:, 1]), points[:, 2])
        seen = np.isfinite(frame)
        self.lidar_height[seen] = frame[seen]
        self.lidar_stamp[seen] = stamp
        return True

    def observe(self, body_pose, time_s):
        """Unmodified local sensor observation for existing estimator interfaces."""
        return self.local.observe(body_pose, time_s)

    def raycast(self, origin_world, direction_world):
        """Query the preloaded static CAD, including vertical walls and thin edges."""
        import mujoco
        origin = np.asarray(origin_world, float)
        direction = np.asarray(direction_world, float)
        if (origin.shape != (3,) or direction.shape != (3,) or
                not np.isfinite(origin).all() or not np.isfinite(direction).all() or
                np.linalg.norm(direction) < 1e-12):
            raise ValueError('Finite ray origin and nonzero direction required')
        direction = direction / np.linalg.norm(direction)
        if self._geometry is None:
            self._geometry, self._geometry_part_ids = _static_ray_scene(Path(self.prior_path).parent)
        model, data = self._geometry
        geom = np.array([-1], np.int32)
        normal = np.zeros(3)
        distance = mujoco.mj_ray(model, data, origin - self.world_translation,
                                 direction, None, True, -1, geom, normal)
        return dict(source='official_CAD_prior', valid=distance >= 0,
                    distance_m=float(distance), part_id=int(self._geometry_part_ids[geom[0]]) if distance >= 0 else -1,
                    normal_world=normal,
                    point_world_m=origin + distance * direction if distance >= 0 else None)

    def support_at(self, wheel_bottom_world):
        """Exact support query that rejects points inside a mapped solid."""
        origin = np.asarray(wheel_bottom_world, float).copy()
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError('Finite nominal wheel-bottom position required')
        origin[2] += .01
        upward = self.raycast(origin, [0., 0., 1.])
        if (upward['valid'] and self.solid_parts[upward['part_id']]
                and upward['normal_world'][2] > .1):
            return dict(valid=False, source='official_CAD_prior', reason='query_inside_static_solid')
        result = self.raycast(origin, [0., 0., -1.])
        if result['valid'] and abs(result['normal_world'][2]) < .1:
            return dict(valid=False, source='official_CAD_prior', reason='no_supporting_surface')
        return result

    def query(self, xy_world, time_s):
        xy = np.asarray(xy_world, float)
        now = float(time_s)
        if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(now):
            raise ValueError('Finite world XY and query time required')
        if self.local.last_scan > now + 1e-9:
            raise ValueError('Query cannot precede latest LiDAR scan')
        ij = np.floor((xy - self.origin) / self.resolution).astype(int)
        inside = bool(((ij >= 0) & (ij < self.shape)).all())
        if inside:
            k = np.ravel_multi_index(tuple(ij), self.shape)
            start, end = self.offsets[k:k + 2]
            age = now - self.lidar_stamp[tuple(ij)]
            live = bool(age <= MAX_AGE)
        else:
            start = end = 0
            age, live = np.inf, False
        return dict(source='official_CAD_prior', world_xy_m=xy.copy(),
                    known=bool(inside and end > start),
                    surface_heights_m=self.heights[start:end].copy(),
                    surface_normals_world=self.normals[start:end].copy(),
                    surface_part_ids=self.part_ids[start:end].copy(),
                    surface_is_solid=self.solid_parts[self.part_ids[start:end]].copy(),
                    lidar_fresh=live, lidar_age_s=float(age),
                    lidar_height_m=float(self.lidar_height[tuple(ij)]) if live else None,
                    observation_action_required=False)

    def reference_floor_heights(self, points, rays, time_s):
        """Associate all current returns with their nearest upward CAD layer."""
        heights = np.full(len(points), np.nan)
        if not len(points):
            return heights
        if self.local.last_scan > time_s + 1e-9:
            raise ValueError('Query cannot precede latest LiDAR scan')
        ij = np.floor((points[:, :2]-self.origin)/self.resolution).astype(int)
        rows = np.flatnonzero(((ij >= 0) & (ij < self.shape)).all(axis=1))
        cells = np.ravel_multi_index(ij[rows].T, self.shape)
        start, stop = self.offsets[cells], self.offsets[cells+1]
        counts = stop-start
        if not counts.any():
            return heights
        layer = np.arange(counts.max())
        indices = np.where(layer < counts[:, None], start[:, None]+layer, 0)
        normals = self.normals[indices]
        eligible = (layer < counts[:, None]) & (normals[:, :, 2] > .1)
        delta = points[rows, :2] - (self.origin+(ij[rows]+.5)*self.resolution)
        dz = (normals[:, :, :2] @ delta[:, :, None])[:, :, 0]
        corrected = self.heights[indices] - dz / np.where(eligible, normals[:, :, 2], 1.)
        error = np.where(eligible, abs(corrected-points[rows, 2, None]), np.inf)
        best = np.argmin(error, axis=1)
        chosen = np.arange(len(rows)), best
        normal = normals[chosen]
        lengths = np.linalg.norm(rays[rows], axis=1)
        # Reject steep and grazing surfaces only after selecting the closest layer.
        use = ((error[chosen] <= .05) & (normal[:, 2] >= np.cos(np.deg2rad(5.))) &
               (-(normal[:, None, :] @ rays[rows, :, None])[:, 0, 0] >= .4*lengths))
        heights[rows[use]] = corrected[chosen][use]
        return heights

    def terrain_at(self, xy_world, support_reference_z_m, time_s):
        """Select the support layer nearest the caller's current support reference.

        Keep all layers in the result for obstacle/platform/flight planning. The
        selection is geometric information, not a readiness or traction claim.
        """
        if not np.isfinite(support_reference_z_m):
            raise ValueError('Finite support reference required')
        result = self.query(xy_world, time_s)
        z, normals = result['surface_heights_m'].copy(), result['surface_normals_world']
        nz = normals[:, 2]
        cell = np.floor((np.asarray(xy_world)-self.origin)/self.resolution)
        centre = self.origin+(cell+.5)*self.resolution
        usable = abs(nz) > .1
        z[usable] -= normals[usable, :2] @ (np.asarray(xy_world)-centre) / nz[usable]
        candidates = np.flatnonzero((nz > .1) | (~result['surface_is_solid'] & (abs(nz) > .1)))
        if not len(candidates):
            return dict(result, support_height_m=None, clearance_m=None, slope_deg=None)
        hit = None
        for selected in candidates[np.argsort(abs(z[candidates] - support_reference_z_m))]:
            candidate = self.support_at([*xy_world, float(z[selected])])
            if candidate['valid']:
                hit = candidate
                break
        if hit is None:
            return dict(result, support_height_m=None, clearance_m=None, slope_deg=None)
        support = float(hit['point_world_m'][2])
        ceiling = self.raycast([*xy_world, support + .001], [0., 0., 1.])
        clearance = float(ceiling['point_world_m'][2] - support) if ceiling['valid'] else np.inf
        slope = float(np.rad2deg(np.arccos(np.clip(abs(hit['normal_world'][2]), 0, 1))))
        return dict(result, support_height_m=support, clearance_m=clearance, slope_deg=slope,
                    support_reference_difference_m=support - support_reference_z_m)
