"""Existing IMU/encoder observer with live range innovations referenced to the CAD map."""
import mujoco
import numpy as np

from wheelleg_warp.autonomy.lidar_inertial_height import LidarInertialHeight
from wheelleg_warp.autonomy.ground_navigation_observer import GroundNavigationObserver
from wheelleg_warp.autonomy.model_wheel_height import ModelWheelHeight


class KnownFieldObserver(GroundNavigationObserver):
    def __init__(self, nominal_model, global_map):
        super().__init__(nominal_model)
        self.global_map = global_map
        self.reference_selection = None
        self.support_normals = np.tile([0., 0., 1.], (2, 1))
        self.support_normals_valid = np.zeros(2, bool)
        self.normal_key = None
        self.normal_velocity = np.zeros((2, 3))

    def wheel_state(self, values, position, velocity):
        # The mapped model has the complete rounded tyre. During large bank
        # angles keep its actual edge lever instead of projecting onto the axle
        # midline, which is only defined for near-level rolling.
        tilted = abs(self.rotation.as_matrix()[2,1]) > np.sin(np.deg2rad(5.))
        if tilted:
            centres, speeds, heights, rolling, extents = ModelWheelHeight.wheel_state(self, values, position, velocity)
        else:
            centres, speeds, heights, rolling, extents = super().wheel_state(values, position, velocity)
        key = (self.cache_key, self.support_normals_valid.tobytes(), self.support_normals.tobytes())
        if key != self.normal_key:
            data = self.geometry.data
            correction = np.zeros((2, 3))
            for side in np.flatnonzero(self.support_normals_valid):
                geom = self.wheels[side]
                mesh = self.model.geom_dataid[geom]
                start, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
                vertices = self.model.mesh_vert[start:start+count] @ data.geom_xmat[geom].reshape(3, 3).T
                projection = vertices @ self.support_normals[side]
                point = vertices[projection <= projection.min()+1e-7].mean(0)
                axis = data.xaxis[self.model.joint('wheel'+str(side+1)).id]
                if not tilted:
                    point -= axis * (axis @ point)
                jacobian = np.zeros((3, self.model.nv))
                mujoco.mj_jacGeom(self.model, data, None, jacobian, geom)
                omega = jacobian @ data.qvel
                # Same tread-midline hypothesis, with the actual mapped support normal.
                correction[side] = -(speeds[side]-velocity)-np.cross(omega, point)-rolling[side]
            self.normal_velocity = correction
            self.normal_key = key
        return centres, speeds, heights, rolling+self.normal_velocity, extents

    def temporal_reference(self, stamp, points):
        rotation = self.rotation.as_matrix()
        world = (points @ self.mount_rotation.T + self.mount) @ rotation.T + self.position
        rays = world - (self.position + rotation @ self.mount)
        heights = self.global_map.reference_floor_heights(world, rays, stamp)
        valid = np.isfinite(heights)
        self.reference_selection = dict(source='official_CAD_prior', current_return_count=len(points),
                                        associated_current_returns=int(valid.sum()), height_surface_max_slope_deg=5.)
        # Only actual current returns provide a new range innovation. The map
        # removes terrain elevation before the existing horizontal-reference fit.
        aligned = points[valid] - heights[valid, None] * (rotation[2] @ self.mount_rotation)
        result = LidarInertialHeight.temporal_reference(self, stamp, aligned)
        result.update(reference_source='current_lidar_returns_on_official_CAD_prior',
                      associated_current_points=int(valid.sum()), current_returns_used=bool(valid.any()),
                      no_return_used=not bool(valid.any()), prior_is_sensor_measurement=False)
        return result
