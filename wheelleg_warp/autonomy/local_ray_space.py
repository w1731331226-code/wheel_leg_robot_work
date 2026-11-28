"""Short-lived body-heading voxel evidence from valid first-return rays only.

FREE means a ray traversed a voxel,not that its entire volume is proven empty.
No-return/self-filtered rays remain unknown;this is not a traversability certificate.
"""
from collections import deque
import numpy as np
from wheelleg_warp.autonomy import terrain_map as terrain
from wheelleg_warp.autonomy.high_level_observation import heading_rotation

CONTRACT='public_local_ray_space_v0.1'
RESOLUTION=.05
LOWER=np.array([terrain.X_MIN,terrain.Y_MIN,-.6])
UPPER=np.array([terrain.X_MAX,terrain.Y_MAX,.6])
XYZ_SHAPE=(90,60,24)
OUTPUT_SHAPE=(24,90,60)  # z,x,y;gravity-up/forward/left,relative to current estimated body origin.
MAX_AGE=terrain.MAX_AGE
UNKNOWN,FREE,OCCUPIED=-1,0,1


def _coordinates(points):
    value=(points-LOWER)/RESOLUTION
    integer=np.rint(value)
    return np.where(abs(value-integer)<1e-10,integer,value)


def _accumulate_rays(origin,ends,times,free_stamp,hit_stamp):
    """Batched exact grid traversal,simultaneous corner crossings;no cells behind hits."""
    if not len(ends):return
    inside=((ends>=LOWER)&(ends<UPPER)).all(axis=1)
    endpoint_cells=np.minimum(np.floor(_coordinates(ends[inside])).astype(int),np.array(XYZ_SHAPE)-1)
    occupied=np.ravel_multi_index(endpoint_cells.T,XYZ_SHAPE) if inside.any() else np.empty(0,np.int64)
    np.maximum.at(hit_stamp.ravel(),occupied,times[inside])
    direction=ends-origin
    parallel=direction==0.
    a=np.full_like(direction,-np.inf);b=np.full_like(direction,np.inf)
    np.divide(LOWER-origin,direction,out=a,where=~parallel)
    np.divide(UPPER-origin,direction,out=b,where=~parallel)
    low=np.minimum(a,b);high=np.maximum(a,b)
    entry=np.maximum(0.,low.max(axis=1));exit=np.minimum(1.,high.min(axis=1))
    valid=(entry<exit-1e-12)&~(parallel&((origin<LOWER)|(origin>=UPPER))).any(axis=1)
    direction=direction[valid];origin=origin[valid];times=times[valid];entry=entry[valid];exit=exit[valid]
    if not len(direction):return
    step=np.sign(direction).astype(np.int64)
    start=_coordinates(origin+entry[:,None]*direction)
    cell=np.floor(start).astype(np.int64)
    cell-=((step<0)&(start==np.rint(start))).astype(np.int64)
    boundary=LOWER+(cell+(step>0))*RESOLUTION
    next_t=np.full_like(direction,np.inf);delta=np.full_like(direction,np.inf)
    np.divide(boundary-origin,direction,out=next_t,where=direction!=0.)
    np.divide(RESOLUTION,abs(direction),out=delta,where=direction!=0.)
    active=((cell>=0)&(cell<np.array(XYZ_SHAPE))).all(axis=1)
    for _ in range(sum(XYZ_SHAPE)+3):
        ids=np.flatnonzero(active)
        if not len(ids):break
        np.maximum.at(free_stamp.ravel(),np.ravel_multi_index(cell[ids].T,XYZ_SHAPE),times[ids])
        earliest=next_t[ids].min(axis=1)
        moving=earliest<exit[ids]-1e-12
        active[ids[~moving]]=False;ids=ids[moving];earliest=earliest[moving]
        if not len(ids):continue
        axes=next_t[ids]<=earliest[:,None]+1e-12
        cell[ids]+=step[ids]*axes
        next_t[ids]+=np.where(axes,delta[ids],0.)
        active[ids]&=((cell[ids]>=0)&(cell[ids]<np.array(XYZ_SHAPE))).all(axis=1)
    else:
        if active.any():raise RuntimeError('Ray traversal exceeded its finite grid crossing bound')


class LocalRaySpace:
    def __init__(self, *, device=None):
        self.frames=deque();self.last_scan=self.last_observation=-np.inf
        self.accumulate = _accumulate_rays
        if device is not None:
            from wheelleg_warp.autonomy.warp_ray_space import RayAccumulator
            self.accumulate = RayAccumulator(device, LOWER, UPPER, RESOLUTION, XYZ_SHAPE)

    def add_scan(self,packet,sensor_pose):
        stamp=float(np.asarray(packet['time_s']).item());points=np.asarray(packet['points_sensor_m']);valid=np.asarray(packet['valid'])
        if not np.isfinite(stamp) or valid.dtype!=np.bool_ or points.shape!=valid.shape+(3,) or not np.isfinite(points[valid]).all():
            raise ValueError('Finite timestamp and whitelisted valid first-return points required')
        local=points[valid].astype(np.float64);distance=np.linalg.norm(local,axis=1)
        if ((distance<.1-1e-6)|(distance>5.+1e-6)).any():raise ValueError('Returns outside declared LiDAR near/far range')
        if 'ranges_m' in packet:
            ranges=np.asarray(packet['ranges_m'])
            if ranges.shape!=valid.shape or not np.isfinite(ranges[valid]).all() or not np.allclose(ranges[valid],distance,rtol=0,atol=1e-5):
                raise ValueError('Point/range channels disagree')
        pose=terrain.checked_pose(sensor_pose)
        if stamp<=self.last_scan:return False
        origin=pose[:3,3].copy();world=local@pose[:3,:3].T+origin
        self.frames.append((stamp,origin,world));self.last_scan=stamp
        while self.frames and self.frames[0][0]<stamp-MAX_AGE-1e-9:self.frames.popleft()
        return True

    def observe(self,body_pose,time_s):
        pose=terrain.checked_pose(body_pose);now=float(time_s)
        if not np.isfinite(now) or now<self.last_observation or self.last_scan>now+1e-9:
            raise ValueError('Monotonic observation clock,not before acquired scans,required')
        rotation=heading_rotation(pose);self.last_observation=now
        while self.frames and self.frames[0][0]<now-MAX_AGE-1e-9:self.frames.popleft()
        state=np.full(XYZ_SHAPE,UNKNOWN,dtype=np.int8)
        free_stamp=np.full(XYZ_SHAPE,-np.inf);hit_stamp=np.full(XYZ_SHAPE,-np.inf)
        present=[(stamp,origin,endpoints) for stamp,origin,endpoints in self.frames if len(endpoints)]
        if present:
            origins=np.concatenate([np.broadcast_to(origin,endpoints.shape) for _,origin,endpoints in present])
            endpoints=np.concatenate([endpoints for _,_,endpoints in present])
            times=np.concatenate([np.full(len(endpoints),stamp) for stamp,_,endpoints in present])
            self.accumulate((origins-pose[:3,3])@rotation,(endpoints-pose[:3,3])@rotation,times,free_stamp,hit_stamp)
        # A later thin ray cannot prove an entire previously hit voxel empty.
        # Keep fresh hits until their own TTL;new free evidence does not refresh a hit's age.
        occupied=np.isfinite(hit_stamp);free=np.isfinite(free_stamp)&~occupied
        state[occupied]=OCCUPIED;state[free]=FREE
        stamp_grid=np.where(occupied,hit_stamp,free_stamp)
        known=state!=UNKNOWN;age=np.full(XYZ_SHAPE,MAX_AGE,dtype=np.float32)
        age[known]=np.clip(now-stamp_grid[known],0.,MAX_AGE)
        return dict(contract=np.array(CONTRACT),time_s=np.array(now),state=state.transpose(2,0,1).copy(),age_s=age.transpose(2,0,1).copy())


def observed_vertical_interval(observation,seed_height_m=0.):
    """Conservative occupied-voxel surfaces around a selected height,not semantic ground or guaranteed clearance."""
    state=np.asarray(observation['state']);age=np.asarray(observation['age_s'])
    if (str(observation['contract'])!=CONTRACT or state.shape!=OUTPUT_SHAPE or age.shape!=OUTPUT_SHAPE
        or not np.isin(state,[UNKNOWN,FREE,OCCUPIED]).all() or not np.isfinite(age).all() or (age<0).any() or (age>MAX_AGE+1e-6).any()
        or not np.isfinite(seed_height_m) or not LOWER[2]<=seed_height_m<UPPER[2]):
        raise ValueError('Declared finite voxel observation and seed height required')
    seed=min(OUTPUT_SHAPE[0]-1,int(np.floor(_coordinates(np.array([0.,0.,seed_height_m]))[2])))
    levels=np.arange(OUTPUT_SHAPE[0])[:,None,None]
    hit=state==OCCUPIED
    below=np.max(np.where(hit&(levels<seed),levels,-1),axis=0)
    above=np.min(np.where(hit&(levels>=seed),levels,OUTPUT_SHAPE[0]),axis=0)
    lower_seen=below>=0;upper_seen=above<OUTPUT_SHAPE[0];both=lower_seen&upper_seen
    lower=np.where(lower_seen,LOWER[2]+(below+1)*RESOLUTION,0.).astype(np.float32)
    upper=np.where(upper_seen,LOWER[2]+above*RESOLUTION,0.).astype(np.float32)
    between=(levels>below)&(levels<above)
    ray_free=both&~((between&(state!=FREE)).any(axis=0))&(state[seed]!=OCCUPIED)
    bound=np.where(both,np.maximum(0.,upper-lower),0.).astype(np.float32)
    relevant=(levels==below)|(levels==above)|between
    maximum_age=np.where(both,np.max(np.where(relevant,age,0.),axis=0),MAX_AGE).astype(np.float32)
    return dict(lower_surface_upper_m=lower,upper_surface_lower_m=upper,lower_observed=lower_seen,upper_observed=upper_seen,
        surfaces_observed=both,clearance_lower_bound_m=bound,between_has_free_ray_evidence=ray_free,
        occupied_at_seed=state[seed]==OCCUPIED,maximum_evidence_age_s=maximum_age,
        time_s=observation['time_s'].copy(),is_traversability_certificate=False)
