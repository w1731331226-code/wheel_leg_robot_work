"""Known-horizontal-reference-plane LiDAR/IMU height prototype.

Only time-stamped public packets and a calibrated rigid extrinsic are inputs.
The declared reference plane is not inferred from missing returns. This is not
general terrain-relative localization or an unknown landing-plane detector.
"""
from collections import deque
import numpy as np

from wheelleg_warp.autonomy import inertial_bridge


class LidarInertialHeight(inertial_bridge.InertialBridge):
    def __init__(self, *, mount_position=(.22,0.,.12), mount_rotation=None,reference_plane_z=0.,range_velocity_update=True,temporal_normal=False):
        super().__init__()
        self.mount=np.asarray(mount_position,dtype=float).copy()
        self.mount_rotation=np.eye(3) if mount_rotation is None else np.asarray(mount_rotation,dtype=float).copy()
        if (self.mount.shape!=(3,) or self.mount_rotation.shape!=(3,3) or not np.isfinite(self.mount).all()
            or not np.isfinite(self.mount_rotation).all() or not np.allclose(self.mount_rotation.T@self.mount_rotation,np.eye(3),atol=1e-8)
            or not np.isclose(np.linalg.det(self.mount_rotation),1.) or not np.isfinite(reference_plane_z)):
            raise ValueError('Finite calibrated rigid LiDAR extrinsic and declared reference height required')
        self.reference_z=float(reference_plane_z)
        self.range_velocity_update=bool(range_velocity_update)
        self.temporal_normal=bool(temporal_normal);self.normal_frames=deque()
        self.covariance=np.diag([.005**2,.05**2])
        self.last_scan=-np.inf;self.last_accepted=-np.inf
        self.height_noise=.0002;self.acceleration_noise=.3
        self.lidar_diagnostic=dict(accepted=False,reason='no_scan',inliers=0,height_m=None,residual_m=None,innovation_m=None)

    def plane_measurement(self,packet):
        stamp=float(np.asarray(packet['time_s']).item())
        points=np.asarray(packet['points_sensor_m'],dtype=float);valid=np.asarray(packet['valid'])
        ranges=np.asarray(packet['ranges_m'],dtype=float)
        if (not np.isfinite(stamp) or valid.dtype!=np.bool_ or points.shape!=valid.shape+(3,) or ranges.shape!=valid.shape
            or not np.isfinite(points[valid]).all() or not np.isfinite(ranges[valid]).all()
            or np.any(ranges[valid]<.1) or np.any(ranges[valid]>5.)
            or not np.allclose(np.linalg.norm(points[valid],axis=-1),ranges[valid],atol=2e-5,rtol=1e-6)):
            raise ValueError('Finite valid Euclidean LiDAR returns required')
        if abs(stamp-self.previous_time)>1e-8:
            return dict(accepted=False,reason='unsynchronized_scan',inliers=0,height_m=None,residual_m=None,innovation_m=None)
        if stamp<=self.last_scan+1e-9:
            return dict(accepted=False,reason='duplicate_scan',inliers=0,height_m=None,residual_m=None,innovation_m=None)
        self.last_scan=stamp
        if self.temporal_normal:return self.temporal_reference(stamp,points[valid])
        result=dict(accepted=False,reason='insufficient_reference_returns',inliers=0,height_m=None,residual_m=None,innovation_m=None)
        if valid.sum()<128:return result
        body=points[valid]@self.mount_rotation.T+self.mount
        candidate_height=self.reference_z-body@self.rotation.as_matrix()[2]
        selected=abs(candidate_height-self.position[2])<=.05
        if selected.sum()<128:return result
        body=body[selected];candidate_height=candidate_height[selected]
        bins=np.floor(candidate_height/.004).astype(np.int64)
        keys,counts=np.unique(bins,return_counts=True);mode=keys[np.argmax(counts)]
        centre=float(np.median(candidate_height[bins==mode]))
        body=body[abs(candidate_height-centre)<=.002]
        if len(body)<128:return result
        mean=body.mean(axis=0);_,_,vectors=np.linalg.svd(body-mean,full_matrices=False)
        normal=vectors[-1]
        if normal@self.rotation.as_matrix()[2]<0:normal=-normal
        offset=-float(normal@mean)
        residual=abs(body@normal+offset);inlier=residual<=.002
        if inlier.sum()<128:return result
        body=body[inlier];mean=body.mean(axis=0);_,_,vectors=np.linalg.svd(body-mean,full_matrices=False)
        normal=vectors[-1]
        if normal@self.rotation.as_matrix()[2]<0:normal=-normal
        angle=float(np.arccos(np.clip(normal@self.rotation.as_matrix()[2],-1.,1.)))
        offset=-float(normal@mean)
        result.update(inliers=len(body),height_m=offset+self.reference_z,
            residual_m=float(np.sqrt(np.mean((body@normal+offset)**2))),
            innovation_m=offset+self.reference_z-float(self.position[2]))
        if angle>np.deg2rad(5.):result['reason']='nonhorizontal_plane';return result
        projected=body@self.rotation.as_matrix().T
        if np.min(np.ptp(projected[:,:2],axis=0))<.3:
            result['reason']='insufficient_plane_extent';return result
        if result['residual_m']>.001:result['reason']='plane_residual';return result
        if abs(result['innovation_m'])>.05:result['reason']='reference_innovation';return result
        result.update(accepted=True,reason='known_reference_plane')
        return result

    def temporal_reference(self,stamp,points):
        """Accumulate only centred plane orientation, not old height innovations.

        Centre each sector before gravity-frame rotation, eliminating translation;
        this compensates sector attitude changes using current/past IMU estimates.
        A new height uses exclusively current returns and a128-point normal fit.
        """
        result=dict(accepted=False,reason='insufficient_reference_returns',inliers=0,height_m=None,residual_m=None,innovation_m=None)
        while self.normal_frames and self.normal_frames[0][0]<stamp-.020-1e-9:self.normal_frames.popleft()
        if len(points)<16:return result
        body=points@self.mount_rotation.T+self.mount;rotation=self.rotation.as_matrix()
        heights=self.reference_z-body@rotation[2]
        selected=abs(heights-self.position[2])<=.05
        if selected.sum()<16:return result
        body=body[selected];heights=heights[selected]
        bins=np.floor(heights/.004).astype(np.int64);keys,counts=np.unique(bins,return_counts=True)
        centre=np.median(heights[bins==keys[np.argmax(counts)]])
        body=body[abs(heights-centre)<=.002]
        if len(body)<16:return result
        centred=(body-body.mean(axis=0))@rotation.T
        self.normal_frames.append((stamp,centred))
        cloud=np.concatenate([x for _,x in self.normal_frames])
        if len(cloud)<128:result['reason']='accumulating_plane_normal';return result
        _,_,vectors=np.linalg.svd(cloud,full_matrices=False);normal=vectors[-1]
        if normal[2]<0:normal=-normal
        result['inliers']=len(cloud)
        if normal[2]<np.cos(np.deg2rad(5.)):result['reason']='nonhorizontal_plane';return result
        if np.min(np.ptp(cloud[:,:2],axis=0))<.3:result['reason']='insufficient_plane_extent';return result
        offset=-float(np.median((body@rotation.T)@normal))
        residual=float(np.sqrt(np.mean((centred@normal)**2)))
        result.update(height_m=offset+self.reference_z,residual_m=residual,innovation_m=offset+self.reference_z-float(self.position[2]))
        if residual>.001:result['reason']='plane_residual';return result
        if abs(result['innovation_m'])>.05:result['reason']='reference_innovation';return result
        result.update(accepted=True,reason='current_range_temporal_normal')
        return result

    def update(self,packet,lidar_packet=None):
        previous=self.previous_time
        estimate=super().update(packet)
        dt=0. if previous is None else self.previous_time-previous
        transition=np.array([[1.,dt],[0.,1.]])
        process=self.acceleration_noise**2*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]])
        self.covariance=transition@self.covariance@transition.T+process
        diagnostic=dict(accepted=False,reason='no_scan',inliers=0,height_m=None,residual_m=None,innovation_m=None)
        if lidar_packet is not None:
            diagnostic=self.plane_measurement(lidar_packet)
            if diagnostic['accepted']:
                gain=self.covariance[:,0]/(self.covariance[0,0]+self.height_noise**2)
                # Contact impulses violate the smooth white-acceleration cross-covariance model.
                # In the explicit height-only variant range supplies no instantaneous velocity.
                if not self.range_velocity_update:gain[1]=0.
                correction=gain*diagnostic['innovation_m']
                self.position[2]+=correction[0];self.velocity[2]+=correction[1]
                # Joseph form retains positive covariance despite high-gain ideal measurements.
                remain=np.eye(2)-np.outer(gain,[1.,0.])
                self.covariance=remain@self.covariance@remain.T+np.outer(gain,gain)*self.height_noise**2
                self.last_accepted=self.previous_time
        self.lidar_diagnostic=diagnostic
        centres,speeds,_,_,extent=self.wheel_state(estimate,self.position,self.velocity)
        estimate.update(position_world=self.position.copy(),velocity_world=self.velocity.copy(),
            wheel_clearance=centres[:,2]-extent,wheel_center_vz=speeds[:,2],
            lidar_height_accepted=diagnostic['accepted'],lidar_reason=diagnostic['reason'],
            lidar_age_s=float(self.previous_time-self.last_accepted),height_velocity_covariance=self.covariance.copy(),
            domain='Known horizontal reference at calibrated elevation; instantaneous ideal10Hz LiDAR+IMU/encoders; not arbitrary landing terrain')
        estimate['pose_world'][:3,3]=self.position
        return estimate
