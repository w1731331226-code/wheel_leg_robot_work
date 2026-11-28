"""Normal-direction pose alignment to one already observed static box front.

This is a single-landmark correction, not data association or general SLAM.
The caller applies the returned translation to its public position estimate.
"""
import numpy as np
from wheelleg_warp.autonomy.obstacle_geometry import LidarObstacleGeometry


class FrontLandmarkAlignment:
    def __init__(self,*,mount_position=(.22,0.,.12)):
        self.sensor=LidarObstacleGeometry(mount_position=mount_position)
        self.anchor_front=None;self.anchor_normal=None;self.anchor_time=None
        self.next_time=0.;self.last_time=-np.inf

    def set_anchor(self,geometry):
        mapped=geometry.get('status')=='known_map_front' and geometry.get('source')=='official_CAD_prior'
        if geometry['status']!='measured_front' and not mapped:raise ValueError('An observed or explicit mapped static front is required')
        point=np.asarray(geometry['front_position_world_m'],dtype=float)
        normal=np.asarray(geometry['approach_direction_world'],dtype=float)
        if point.shape!=(3,) or normal.shape!=(3,) or not np.isfinite(point).all() or not np.isfinite(normal).all() or np.linalg.norm(normal[:2])==0:
            raise ValueError('Finite observed front point and horizontal approach direction required')
        self.anchor_front=point.copy();self.anchor_normal=normal[:2]/np.linalg.norm(normal[:2])
        self.anchor_time=float(geometry['time_s']);self.next_time=self.anchor_time
        self.anchor_source='official_CAD_prior' if mapped else 'live_lidar'

    def update(self,packet,estimate):
        now=float(estimate['time_s'])
        if not np.isfinite(now) or now<self.last_time:raise ValueError('Monotonic public estimate time required')
        self.last_time=now
        pose=estimate['pose_world']
        if packet is not None:
            sensor_pose=pose.copy();sensor_pose[:3,3]+=pose[:3,:3]@self.sensor.mount
            self.sensor.add_scan(packet,sensor_pose)
        result=dict(applied=False,shift_xy_m=[0.,0.],time_s=now,reason='no_anchor',geometry=None,
            domain='Same static box front;translation only along its anchored horizontal normal')
        if self.anchor_front is None:return result
        if now+1e-9<self.next_time:result['reason']='between_measurements';return result
        self.next_time=now+.1
        geometry=self.sensor.measure_geometry(pose,now);result['geometry']=geometry
        if geometry['status']!='measured_front':result['reason']=geometry['reason'];return result
        current=np.asarray(geometry['front_position_world_m'])
        innovation=float((self.anchor_front[:2]-current[:2])@self.anchor_normal)
        shift=innovation*self.anchor_normal
        # Recent points share the corrected pose frame; otherwise the same old
        # innovation would be presented again after the caller applies it.
        for _,points in self.sensor.frames:points[:,:2]+=shift
        for origin in self.sensor.ray_origins.values():origin[:2]+=shift
        result.update(applied=bool(np.any(shift!=0.)),reason='static_front_normal_alignment',shift_xy_m=shift.tolist(),
            normal_innovation_m=innovation,anchor_time_s=self.anchor_time,anchor_front_world_m=self.anchor_front.tolist(),
            observed_front_world_m=current.tolist(),aligned_front_world_m=(current+np.r_[shift,0.]).tolist(),
            anchor_normal_xy=self.anchor_normal.tolist(),current_approach_direction_world=geometry['approach_direction_world'],
            recent_points_and_ray_origins_shifted=True,velocity_unchanged=True)
        return result
