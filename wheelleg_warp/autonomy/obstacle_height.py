"""Visible threshold height above a locally observed takeoff plane.

Static, near-horizontal takeoff domain. Unseen top surfaces remain unknown;
registered points and poses come from the public LiDAR/IMU/encoder pipeline.
"""
import numpy as np
from wheelleg_warp.autonomy import terrain_map as tm


class LidarObstacleHeight(tm.LocalHeightMap):
    def __init__(self,*,mount_position=(.22,0.,.12)):
        super().__init__();self.mount=np.asarray(mount_position,dtype=float)
        if self.mount.shape!=(3,) or not np.isfinite(self.mount).all():raise ValueError('Calibrated LiDAR mount required')

    def measure(self,body_pose,time_s):
        pose=tm.checked_pose(body_pose);now=float(time_s)
        if not np.isfinite(now) or now<self.last_observation or self.last_scan>now+1e-9:
            raise ValueError('Monotonic observation time after acquired scans required')
        self.last_observation=now
        while self.frames and self.frames[0][0]<now-tm.MAX_AGE-1e-9:self.frames.popleft()
        result=dict(status='unknown',reason='no_fresh_returns',time_s=now,height_m=None,front_position_world_m=None,
            support_points=0,top_points=0,measurement_age_s=None)
        if not self.frames:return result
        yaw=np.arctan2(pose[1,0],pose[0,0]);c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        points=(np.concatenate([p for _,p in self.frames])-pose[:3,3])@rotation
        support=points[(points[:,0]>=-.5)&(points[:,0]<=.6)&(abs(points[:,1])<=.6)]
        result['reason']='insufficient_takeoff_plane'
        if len(support)<64:return result
        bins=np.floor(support[:,2]/.004).astype(int);keys,counts=np.unique(bins,return_counts=True)
        centre=np.median(support[bins==keys[np.argmax(counts)],2])
        support=support[abs(support[:,2]-centre)<=.003]
        if len(support)<64 or np.min(np.ptp(support[:,:2],axis=0))<.2:return result
        plane=np.linalg.lstsq(np.c_[support[:,:2],np.ones(len(support))],support[:,2],rcond=None)[0]
        residual=support[:,2]-np.c_[support[:,:2],np.ones(len(support))]@plane
        result.update(support_points=len(support),support_plane_local=plane.tolist(),support_residual_m=float(np.sqrt(np.mean(residual**2))))
        if np.linalg.norm(plane[:2])>np.tan(np.deg2rad(5.)) or result['support_residual_m']>.002:return result
        front=points[(points[:,0]>=.3)&(points[:,0]<=2.5)&(abs(points[:,1])<=.4)]
        height=front[:,2]-np.c_[front[:,:2],np.ones(len(front))]@plane
        raised=front[height>.015];height=height[height>.015]
        result['reason']='no_observed_raised_surface'
        if len(raised)<8:return result
        # A distant wall must not supply the top of the nearest threshold.
        first=float(np.min(raised[:,0]));near=raised[:,0]<=first+.2
        raised=raised[near];height=height[near]
        top_level=float(np.quantile(height,.95));top=raised[abs(height-top_level)<=.003]
        result['reason']='top_surface_unobserved'
        if len(top)<8 or np.ptp(top[:,0])<.015 or np.ptp(top[:,1])<.10:return result
        top_height=top[:,2]-np.c_[top[:,:2],np.ones(len(top))]@plane
        if np.median(top[:,2])>=(pose[:3,:3]@self.mount)[2]-.005:
            result['reason']='top_not_seen_from_above';return result
        result.update(status='measured',reason='visible_top_above_observed_takeoff_plane',height_m=float(np.median(top_height)),
            top_points=len(top),front_position_world_m=(np.array([first,0.,0.])@rotation.T+pose[:3,3]).tolist(),
            oldest_point_age_s=now-self.frames[0][0],measurement_age_s=now-self.frames[-1][0])
        return result
