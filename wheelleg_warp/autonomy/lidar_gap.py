"""Observe a transverse unsupported strip from valid below-plane returns and level banks.

No-return pixels supply no evidence. The domain is one straight slot with
near-horizontal level banks; void depth and arbitrary terrain are not inferred.
"""
import numpy as np
from wheelleg_warp.autonomy.takeoff_plane_geometry import TakeoffSideHeight
from wheelleg_warp.autonomy.obstacle_geometry import front_plane


class LidarGapGeometry(TakeoffSideHeight):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);self.ray_origins={}

    def add_scan(self,packet,sensor_pose):
        accepted=super().add_scan(packet,sensor_pose)
        if accepted:
            self.ray_origins[self.last_scan]=np.asarray(sensor_pose)[:3,3].copy()
            self.ray_origins={t:p for t,p in self.ray_origins.items() if t>=self.frames[0][0]}
        return accepted

    def measure_geometry(self,body_pose,time_s):
        reference=super().measure(body_pose,time_s)
        result=dict(status='unknown',kind='unsupported_strip',reason='takeoff_plane_unavailable',time_s=float(time_s),
            no_return_used_as_gap_evidence=False,void_depth_observed=False)
        if reference['reason']!='no_observed_raised_surface':return result
        pose=np.asarray(body_pose);yaw=np.arctan2(pose[1,0],pose[0,0]);c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        points=(np.concatenate([p for _,p in self.frames])-pose[:3,3])@rotation
        origins=(np.concatenate([np.tile(self.ray_origins[t],(len(p),1)) for t,p in self.frames])-pose[:3,3])@rotation
        plane=np.asarray(reference['support_plane_local']);levels=points[:,2]-np.c_[points[:,:2],np.ones(len(points))]@plane
        corridor=(points[:,0]>=.3)&(points[:,0]<=2.5)&(abs(points[:,1])<=.4)
        below=corridor&(levels<-.008)
        result['reason']='no_valid_below_plane_face'
        fitted=front_plane(points[below])
        if fitted is None:return result
        normal,offset,face,residual=fitted;tangent=np.array([-normal[1],normal[0]]);front_xy=np.array([offset/normal[0],0.]);centre_t=float(front_xy@tangent)
        far=np.r_[front_xy,float(np.r_[front_xy,1.]@plane)]@rotation.T+pose[:3,3]
        along=points[:,:2]@normal-offset;lateral=points[:,:2]@tangent-centre_t
        origin_level=origins[:,2]-np.c_[origins[:,:2],np.ones(len(origins))]@plane
        returned=below&(abs(along)<=.003)&(origin_level>.02)
        alpha=origin_level[returned]/(origin_level[returned]-levels[returned])
        crossing=origins[returned]+alpha[:,None]*(points[returned]-origins[returned])
        free_s=crossing[:,:2]@normal-offset;free_y=crossing[:,:2]@tangent-centre_t
        keep=(free_s<-.004)&(abs(free_y)<=.20);free_s=free_s[keep];free_y=free_y[keep]
        result['reason']='insufficient_returned_ray_crossings'
        if len(free_s)<8 or np.ptp(free_y)<.25:return result
        near=(abs(levels)<=.003)&corridor&(abs(lateral)<=.20)&(along<float(free_s.min())-.003)
        far_top=(abs(levels)<=.003)&corridor&(abs(lateral)<=.20)&(along>.005)
        result['reason']='both_bank_surfaces_not_observed'
        if near.sum()<16 or far_top.sum()<16:return result
        near_interval=[float(along[near].max())-.003,float(free_s.min())+.003]
        if near_interval[0]>=near_interval[1] or near_interval[1]>=-.003:return result
        result.update(status='measured_front',reason='valid_return_ray_crosses_support_plane_before_far_bank_face',
            front_position_world_m=far.tolist(),front_outward_normal_world=(np.r_[-normal,0.]@rotation.T).tolist(),
            approach_direction_world=(np.r_[normal,0.]@rotation.T).tolist(),front_lateral_span_m=[float((face[:,:2]@tangent-centre_t).min()),float((face[:,:2]@tangent-centre_t).max())],
            near_edge_interval_from_far_face_m=near_interval,far_edge_interval_from_far_face_m=[-.003,.003],
            conservative_unsupported_width_m=.003-near_interval[0],returned_ray_crossings=len(free_s),
            crossing_lateral_span_m=[float(free_y.min()),float(free_y.max())],observed_near_points=int(near.sum()),observed_far_points=int(far_top.sum()),
            far_face_points=len(face),far_face_residual_m=residual,takeoff_plane=reference,
            domain='Single transverse slot;level banks andvalid below-plane face returns. Missingreturns stayunknown;not a general pit-depth detector.')
        return result
