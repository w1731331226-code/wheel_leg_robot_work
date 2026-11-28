"""Visible box-front geometry and explicitly partial rear/landing observations.

The declared domain is a static, laterally covering box on a near-horizontal
takeoff plane. A visible top point and a farther floor return bracket the rear;
they do not reveal its exact position or fill missing landing support.
"""
import numpy as np
from wheelleg_warp.autonomy.obstacle_height import LidarObstacleHeight


class LidarObstacleGeometry(LidarObstacleHeight):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);self.ray_origins={}

    def add_scan(self,packet,sensor_pose):
        accepted=super().add_scan(packet,sensor_pose)
        if accepted:
            self.ray_origins[self.last_scan]=np.asarray(sensor_pose)[:3,3].copy()
            self.ray_origins={t:p for t,p in self.ray_origins.items() if t>=self.frames[0][0]}
        return accepted

    def measure_geometry(self,body_pose,time_s):
        height=super().measure(body_pose,time_s)
        result=dict(status='unknown',reason=height['reason'],height=height,time_s=float(time_s),
            front_position_world_m=None,front_outward_normal_world=None,thickness_interval_m=None,
            rear_edge_observed=False,landing_support=dict(status='unknown',reason='obstacle_geometry_unknown',observed_cells=0,
                complete_rectangle_observed=False,continuous_support_proven=False))
        if height['status']!='measured':return result
        pose=np.asarray(body_pose);yaw=np.arctan2(pose[1,0],pose[0,0]);c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
        points=(np.concatenate([p for _,p in self.frames])-pose[:3,3])@rotation
        origins=(np.concatenate([np.tile(self.ray_origins[t],(len(p),1)) for t,p in self.frames])-pose[:3,3])@rotation
        plane=np.asarray(height['support_plane_local'])
        levels=points[:,2]-np.c_[points[:,:2],np.ones(len(points))]@plane
        corridor=(points[:,0]>=.3)&(points[:,0]<=2.5)&(abs(points[:,1])<=.4)
        face=points[corridor&(levels>.008)&(levels<height['height_m']-.004)]
        fitted=front_plane(face)
        if fitted is None:result['reason']='insufficient_vertical_front';return result
        normal,offset,face,residual=fitted;tangent=np.array([-normal[1],normal[0]])
        front_xy=np.array([offset/normal[0],0.]);centre_t=float(front_xy@tangent)
        front_z=float(np.r_[front_xy,1.]@plane)
        front_world=np.r_[front_xy,front_z]@rotation.T+pose[:3,3]
        depth=points[:,:2]@normal-offset;lateral=points[:,:2]@tangent-centre_t
        lateral_face=face[:,:2]@tangent-centre_t
        covering=bool(lateral_face.min()<=-.20 and lateral_face.max()>=.20)
        upper=rear_ray_bound(points,origins,levels,plane,height['height_m'],normal,tangent,offset,centre_t) if covering else None
        top=corridor&(abs(levels-height['height_m'])<=.003)&(abs(lateral)<=.20)&(depth>=-.003)
        if upper is not None:top&=depth<=upper
        lower=max(0.,float(np.max(depth[top]))-.003) if top.any() else 0.
        result.update(status='measured_front',reason='front_and_partial_rear_observation',
            front_position_world_m=front_world.tolist(),front_outward_normal_world=(np.r_[-normal,0.]@rotation.T).tolist(),
            approach_direction_world=(np.r_[normal,0.]@rotation.T).tolist(),heading_error_rad=float(np.arctan2(normal[1],normal[0])),
            front_plane_residual_m=residual,front_points=len(face),front_lateral_span_m=[float(lateral_face.min()),float(lateral_face.max())],
            front_covers_400mm_corridor=covering,thickness_interval_m=[lower,upper],
            rear_reason='visible_top_and_returned_ray_crossing_bracket' if upper is not None else 'rear_unseen_no_covering_far_floor',
            bound_domain='single laterally covering box;3mm development fit allowance,not sensor-error guarantee',
            reference_frame='World points registered by public pose;approach_direction points into obstacle,outward_normal towardtakeoff side;front point at support-plane intersection ofbody centreline')
        result['landing_support']=landing_grid(points,levels,normal,tangent,offset,centre_t,upper,pose,rotation)
        return result


def front_plane(points):
    if len(points)<12:return None
    first=float(np.min(points[:,0]));face=points[points[:,0]<=first+.35]
    for _ in range(3):
        fit=np.linalg.lstsq(np.c_[face[:,1],np.ones(len(face))],face[:,0],rcond=None)[0]
        errors=face[:,0]-np.c_[face[:,1],np.ones(len(face))]@fit
        tolerance=max(.003,3*float(np.median(abs(errors-np.median(errors)))))
        keep=abs(errors)<=tolerance
        if keep.all():break
        face=face[keep]
        if len(face)<12:return None
    normal=np.array([1.,-fit[0]]);normal/=np.linalg.norm(normal);offset=float(fit[1]*normal[0])
    residual=float(np.sqrt(np.mean((face[:,:2]@normal-offset)**2)))
    if residual>.003 or np.ptp(face[:,1])<.25:return None
    return normal,offset,face,residual


def rear_ray_bound(points,origins,levels,plane,top_height,normal,tangent,offset,centre_t):
    origin_height=origins[:,2]-np.c_[origins[:,:2],np.ones(len(origins))]@plane
    keep=(abs(levels)<=.003)&(origin_height>top_height+.005)
    if not keep.any():return None
    # Returned floor rays reveal free segments; their top-plane crossing, not
    # their much farther floor endpoint, bounds a solid box's unseen rear.
    alpha=(origin_height[keep]-top_height)/(origin_height[keep]-levels[keep])
    crossing=origins[keep]+alpha[:,None]*(points[keep]-origins[keep])
    depth=crossing[:,:2]@normal-offset;lateral=crossing[:,:2]@tangent-centre_t
    allowed=(depth>.005)&(abs(lateral)<=.20)
    return float(np.min(depth[allowed]))+.003 if allowed.any() else None


def landing_grid(points,levels,normal,tangent,offset,centre_t,rear_upper,pose,rotation):
    result=dict(status='unknown',reason='rear_bound_unknown',observed_cells=0,complete_rectangle_observed=False,continuous_support_proven=False)
    if rear_upper is None:return result
    start=rear_upper+.05;resolution=.05;shape=(12,8)
    depth=points[:,:2]@normal-offset;lateral=points[:,:2]@tangent-centre_t
    ix=np.floor((depth-start)/resolution).astype(int);iy=np.floor((lateral+.20)/resolution).astype(int)
    keep=(abs(levels)<=.003)&(ix>=0)&(ix<shape[0])&(iy>=0)&(iy<shape[1])
    observed=np.zeros(shape,dtype=bool);observed[ix[keep],iy[keep]]=True
    origin_xy=normal*(offset+start)+tangent*(centre_t-.20)
    origin_world=np.r_[origin_xy,0.]@rotation.T+pose[:3,3]
    result.update(status='observed_samples' if observed.any() else 'unknown',reason='visible_floor_samples_missing_cells_unknown',
        observed_cells=int(observed.sum()),complete_rectangle_observed=bool(observed.all()),observed_mask=observed.tolist(),
        grid_resolution_m=resolution,grid_shape=list(shape),normal_start_from_front_m=start,
        lateral_interval_m=[-.20,.20],origin_world_xy_m=origin_world[:2].tolist(),
        forward_world=(np.r_[normal,0.]@rotation.T).tolist(),left_world=(np.r_[tangent,0.]@rotation.T).tolist(),
        continuous_support_proven=False)
    return result
