"""Causal two-waypoint/history inputs;no simulator labels or motor actions.

Waypoint routes are supplied task/map products,never hidden terrain truth. This
prototype describes current callable controls,not a complete skill capability set.
"""
from collections import deque
import numpy as np
from wheelleg_warp.autonomy import terrain_map as tm
from wheelleg_warp.autonomy.classic_skill_tree import Roll,AdjustLegs,Step,Jump

CONTRACT='public_multiskill_observation_v0.1'
SKILLS=('Roll','AdjustLegs','Step','Jump')
PHASES=('DRIVE','SQUAT','JUMP','FLY','LAND','WAIT','UNLOAD','SWING','RECOVER','FAILED')
HISTORY=3
CALLABLE=np.array([True,True,False,True])
PROPRIO_FIELDS=tuple([f'gravity_body_{x}' for x in 'xyz']+[f'gyro_{x}' for x in 'xyz']+
    [f'velocity_heading_{x}' for x in 'xyz']+['estimated_reference_height_m']+
    [f'joint_position_{i}' for i in range(4)]+[f'joint_velocity_{i}' for i in range(4)]+
    [f'wheel_{fn}_{i}' for fn in ('sin','cos') for i in range(2)]+[f'wheel_speed_{i}' for i in range(2)]+[f'public_contact_proxy_{i}' for i in range(2)])
EXECUTION_FIELDS=tuple([f'current_skill_{x}' for x in SKILLS]+[f'current_phase_{x}' for x in PHASES]+
    ['software_velocity_reference','software_yaw_reference','software_leg_reference']+
    ['requested_roll_speed','requested_roll_yaw','requested_leg_length','jump_stationary','jump_forward','step_L','step_R',
     'detour_route_flag','committed','public_double_support_proxy','executor_fault','command_age_s','phase_age_s']+
    [f'library_callable_{x}' for x in SKILLS]+[f'new_request_allowed_{x}' for x in SKILLS]+['cancel_allowed'])
FEATURE_KEYS=('map_height_history_m','map_valid_history','map_age_history_s','history_valid','history_dt_s',
              'proprio_history','execution_history','waypoints_relative_m','waypoint_valid')


def heading_rotation(pose):
    if np.linalg.norm(pose[:2,0])<1e-6:raise ValueError('Heading undefined for vertical forward axis')
    yaw=np.arctan2(pose[1,0],pose[0,0]);c,s=np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


class WaypointPair:
    def __init__(self,route):
        self.route=np.asarray(route,dtype=float).copy()
        if (self.route.ndim!=2 or self.route.shape[1]!=2 or len(self.route)<2 or not np.isfinite(self.route).all()
            or (np.linalg.norm(np.diff(self.route,axis=0),axis=1)<1e-9).any()):
            raise ValueError('At least two finite ordered planar task waypoints required')
        self.index=0

    def observe(self,pose):
        while self.index<len(self.route)-1 and np.linalg.norm(self.route[self.index]-pose[:2,3])<=.10:
            self.index+=1
        valid=np.array([True,self.index+1<len(self.route)])
        points=np.zeros((2,2),dtype=np.float32);rotation=heading_rotation(pose)[:2,:2]
        for j in np.flatnonzero(valid):points[j]=(self.route[self.index+j]-pose[:2,3])@rotation
        return points,valid


def execution_features(tree,references,contact,now):
    references=np.asarray(references,dtype=float);contact=np.asarray(contact)
    if references.shape!=(3,) or not np.isfinite(references).all() or contact.shape!=(2,) or contact.dtype!=np.bool_:
        raise ValueError('Finite known software references and two public contact proxies required')
    if tree.last_time is None or abs(tree.last_time-now)>1e-8 or min(now-tree.command_since,now-tree.phase_since)<-1e-8:
        raise ValueError('Execution metadata must share the current causal clock')
    kind=type(tree.command).__name__
    if kind not in SKILLS or tree.phase not in PHASES:raise ValueError('Unknown named skill/phase')
    request=np.zeros(7);detour=False
    if isinstance(tree.command,Roll):request[:2]=[tree.command.speed_m_s,tree.command.yaw_rate_rad_s];detour=tree.command.route=='detour'
    elif isinstance(tree.command,AdjustLegs):request[2]=tree.command.length_m
    elif isinstance(tree.command,Jump):request[3+('stationary_nominal','forward_nominal').index(tree.command.profile)]=1.
    elif isinstance(tree.command,Step):request[5+('L','R').index(tree.command.side)]=1.
    free=not tree.failure and not tree.committed and tree.phase=='DRIVE'
    callable_mask=np.array([name in getattr(tree,'available_skills',('Roll','AdjustLegs','Jump')) for name in SKILLS])
    allowed=callable_mask.copy() if free and not isinstance(tree.command,Jump) else np.zeros(4,dtype=bool)
    allowed[3]&=tree.supported
    cancel=bool(free and isinstance(tree.command,Jump))
    output=np.r_[np.eye(4)[SKILLS.index(kind)],np.eye(len(PHASES))[PHASES.index(tree.phase)],references,request,
        detour,tree.committed,tree.supported,bool(tree.failure),max(0.,now-tree.command_since),max(0.,now-tree.phase_since),callable_mask,allowed,cancel].astype(np.float32)
    if len(output)!=len(EXECUTION_FIELDS) or not np.isfinite(output).all():raise ValueError('Finite execution feature contract required')
    return output,contact.astype(float)


def reproject(frame,pose,now):
    valid=frame['valid'];age=frame['age']+(now-frame['time'])
    keep=valid&(age<=tm.MAX_AGE+1e-6)
    i,j=np.nonzero(keep)
    height=np.zeros(tm.SHAPE,np.float32);mask=np.zeros(tm.SHAPE,bool);ages=np.full(tm.SHAPE,tm.MAX_AGE,np.float32)
    if not len(i):return height,mask,ages
    points=np.c_[tm.X_MIN+(i+.5)*tm.RESOLUTION,tm.Y_MIN+(j+.5)*tm.RESOLUTION,frame['height'][i,j]]
    world=points@heading_rotation(frame['pose']).T+frame['pose'][:3,3]
    local=(world-pose[:3,3])@heading_rotation(pose)
    inside=(local[:,0]>=tm.X_MIN)&(local[:,0]<tm.X_MAX)&(local[:,1]>=tm.Y_MIN)&(local[:,1]<tm.Y_MAX)
    local=local[inside];point_age=age[i,j][inside]
    if not len(local):return height,mask,ages
    cell=np.floor((local[:,:2]-[tm.X_MIN,tm.Y_MIN])/tm.RESOLUTION).astype(int)
    cell=np.minimum(cell,np.array(tm.SHAPE)-1);flat=cell[:,0]*tm.SHAPE[1]+cell[:,1]
    # Keep the freshest source cell,then highest surface on equal timestamps.
    order=np.lexsort((local[:,2],-point_age,flat));sorted_flat=flat[order]
    chosen=order[np.r_[sorted_flat[1:]!=sorted_flat[:-1],True]];target=flat[chosen]
    height.flat[target]=local[chosen,2];mask.flat[target]=True;ages.flat[target]=np.minimum(point_age[chosen],tm.MAX_AGE)
    return height,mask,ages


class HighLevelObservation:
    def __init__(self,route):
        self.waypoints=WaypointPair(route);self.frames=deque(maxlen=HISTORY);self.last_time=-np.inf

    def update(self,observation,estimate,tree,software_references,public_contact):
        now=float(observation['time_s']);pose=tm.checked_pose(estimate['pose_world']).copy();heading=heading_rotation(pose)
        if not np.isfinite(now) or now<=self.last_time or abs(float(estimate['time_s'])-now)>1e-8:
            raise ValueError('New synchronized monotonic high-level observation required')
        shapes=dict(position_world=(3,),velocity_world=(3,),gyro=(3,),joint_position=(2,2),joint_velocity=(2,2),wheel_angle=(2,),wheel_speed=(2,))
        public={k:np.asarray(estimate[k],dtype=float) for k in shapes}
        if any(public[k].shape!=shape or not np.isfinite(public[k]).all() for k,shape in shapes.items()) or not np.allclose(public['position_world'],pose[:3,3],atol=1e-8,rtol=0):
            raise ValueError('Finite whitelisted estimated body state consistent with pose required')
        h=np.asarray(observation['height_m']);valid=np.asarray(observation['valid']);age=np.asarray(observation['age_s'])
        if (h.shape!=tm.SHAPE or valid.shape!=tm.SHAPE or valid.dtype!=np.bool_ or age.shape!=tm.SHAPE
            or not np.isfinite(h[valid]).all() or not np.isfinite(age[valid]).all() or (age[valid]<0).any()):
            raise ValueError('Finite valid elevation/mask/nonfuture age cells required')
        execution,contact=execution_features(tree,software_references,public_contact,now)
        proprio=np.r_[-pose[2,:3],public['gyro'],public['velocity_world']@heading,public['position_world'][2],
            public['joint_position'].ravel(),public['joint_velocity'].ravel(),np.sin(public['wheel_angle']),np.cos(public['wheel_angle']),public['wheel_speed'],contact].astype(np.float32)
        if len(proprio)!=len(PROPRIO_FIELDS):raise ValueError('Proprioception contract mismatch')
        valid=valid&(age<=tm.MAX_AGE+1e-6)
        current=dict(time=now,pose=pose,height=np.where(valid,h,0.).astype(np.float32),valid=valid.copy(),
            age=np.where(valid,np.minimum(age,tm.MAX_AGE),tm.MAX_AGE).astype(np.float32),proprio=proprio,execution=execution)
        while self.frames and self.frames[0]['time']<now-tm.MAX_AGE-1e-9:self.frames.popleft()
        self.frames.append(current);self.last_time=now
        maps=np.zeros((HISTORY,*tm.SHAPE),np.float32);masks=np.zeros_like(maps,dtype=bool);ages=np.full_like(maps,tm.MAX_AGE)
        pro=np.zeros((HISTORY,len(PROPRIO_FIELDS)),np.float32);exe=np.zeros((HISTORY,len(EXECUTION_FIELDS)),np.float32)
        history_valid=np.zeros(HISTORY,bool);dt=np.full(HISTORY,tm.MAX_AGE,np.float32)
        for index,frame in enumerate(reversed(self.frames)):
            history_valid[index]=True;dt[index]=now-frame['time'];pro[index]=frame['proprio'];exe[index]=frame['execution']
            if index==0:maps[index]=frame['height'];masks[index]=frame['valid'];ages[index]=frame['age']
            else:maps[index],masks[index],ages[index]=reproject(frame,pose,now)
        points,point_valid=self.waypoints.observe(pose)
        return dict(contract=np.array(CONTRACT),time_s=np.array(now),map_height_history_m=maps,map_valid_history=masks,map_age_history_s=ages,
            history_valid=history_valid,history_dt_s=dt,proprio_history=pro,execution_history=exe,waypoints_relative_m=points,waypoint_valid=point_valid)
