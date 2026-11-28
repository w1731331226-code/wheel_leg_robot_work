"""Shared-input development rules/planning and named parameter requests.

Known-horizontal-plane/current ellipsoid tree only. Sparse support evidence and
optimistic paths are not a traversability/safety guarantee or a tuned main baseline.
"""
import numpy as np
from wheelleg_warp.autonomy import high_level_observation as high,terrain_map as tm,terrain_navigation as nav
from wheelleg_warp.autonomy.classic_skill_tree import Roll,AdjustLegs,Jump,Step,Cancel

REQUEST_KEYS={'Roll':{'speed_m_s','yaw_rate_rad_s','route'},'AdjustLegs':{'length_m'},'Jump':{'profile'},'Step':{'side'},'Cancel':set()}
REQUEST_TYPES={'Roll':Roll,'AdjustLegs':AdjustLegs,'Jump':Jump,'Step':Step,'Cancel':Cancel}
GRID=np.indices(tm.SHAPE)
X=tm.X_MIN+(GRID[0]+.5)*tm.RESOLUTION
Y=tm.Y_MIN+(GRID[1]+.5)*tm.RESOLUTION


def public_view(features):
    if str(features['contract'])!=high.CONTRACT:raise ValueError('Observation contract mismatch')
    shapes={'map_height_history_m':(3,*tm.SHAPE),'map_valid_history':(3,*tm.SHAPE),'map_age_history_s':(3,*tm.SHAPE),
        'history_valid':(3,),'history_dt_s':(3,),'proprio_history':(3,len(high.PROPRIO_FIELDS)),
        'execution_history':(3,len(high.EXECUTION_FIELDS)),'waypoints_relative_m':(2,2),'waypoint_valid':(2,)}
    arrays={k:np.asarray(features[k]) for k in high.FEATURE_KEYS}
    if any(arrays[k].shape!=shape or not np.isfinite(arrays[k]).all() for k,shape in shapes.items()):raise ValueError('Finite shared feature shapes required')
    if any(arrays[k].dtype!=np.bool_ for k in ('map_valid_history','history_valid','waypoint_valid')):raise ValueError('Boolean masks required')
    present=arrays['history_valid'];offset=arrays['history_dt_s']
    if (abs(float(offset[0]))>1e-8 or (offset[present]<0).any() or (np.diff(offset[present])<=0).any()
        or arrays['map_valid_history'][~present].any()
        or (arrays['proprio_history'][~present]!=0).any() or (arrays['execution_history'][~present]!=0).any()):
        raise ValueError('Causal history offsets and empty padding required')
    if (arrays['map_valid_history']&(arrays['map_age_history_s']<offset[:,None,None]-1e-6)).any():
        raise ValueError('Past maps cannot contain younger/future observations')
    now=float(features['time_s']);execution=arrays['execution_history'][0]
    if not np.isfinite(now) or not arrays['history_valid'][0] or not arrays['waypoint_valid'][0]:raise ValueError('Current frame/waypoint and finite clock required')
    if not np.isin(execution[:14],[0.,1.]).all() or execution[:4].sum()!=1 or execution[4:14].sum()!=1:raise ValueError('One named skill and phase required')
    permission=execution[[high.EXECUTION_FIELDS.index('new_request_allowed_'+s) for s in high.SKILLS]]
    if not np.isin(permission,[0.,1.]).all():raise ValueError('Binary request permissions required')
    best_age=np.full(tm.SHAPE,np.inf);height=np.zeros(tm.SHAPE)
    for j in range(3):
        if not arrays['history_valid'][j]:continue
        valid=arrays['map_valid_history'][j];age=arrays['map_age_history_s'][j];h=arrays['map_height_history_m'][j]
        if (age[valid]<0).any():raise ValueError('No future map age')
        fresh=valid&(age<=.20+1e-6)
        use=fresh&((age<best_age)|((age==best_age)&(h>height)))
        height[use]=h[use];best_age[use]=age[use]
    known=np.isfinite(best_age)
    z=float(arrays['proprio_history'][0,high.PROPRIO_FIELDS.index('estimated_reference_height_m')])
    absolute=height+z
    floor=known&(abs(absolute)<=.015)
    blocked=known&(abs(absolute)>.020)
    return dict(arrays=arrays,time_s=now,execution=execution,allowed=permission.astype(bool),floor=floor,blocked=blocked,
        elevated=known&(absolute>=.020),absolute_height=absolute,known=known)


def decode_request(value):
    if value is None:return None
    if not isinstance(value,dict) or set(value)!={'skill','parameters'} or not isinstance(value['skill'],str) or value['skill'] not in REQUEST_TYPES:
        raise ValueError('Named skill/parameters required;motor vectors and extra fields are forbidden')
    kind=value['skill'];parameters=value['parameters']
    if not isinstance(parameters,dict) or set(parameters)!=REQUEST_KEYS[kind]:raise ValueError('Exact mode-specific parameters required')
    parameters=parameters.copy()
    numeric=('speed_m_s','yaw_rate_rad_s') if kind=='Roll' else (('length_m',) if kind=='AdjustLegs' else ())
    for key in numeric:
        value=parameters[key]
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.integer,np.floating)):
            raise ValueError('Real numeric mode parameters required')
        parameters[key]=float(value)
    try:return REQUEST_TYPES[kind](**parameters)
    except (TypeError,ValueError) as error:raise ValueError('Invalid named request') from error


def same_request(a,b):
    if type(a) is not type(b):return False
    x,y=vars(a),vars(b)
    return all((abs(float(x[k])-float(y[k]))<=1e-7 if isinstance(x[k],(float,int,np.floating)) else x[k]==y[k]) for k in x)


def submit_request(value,features,tree,now):
    view=public_view(features)
    if not np.isfinite(now) or abs(view['time_s']-now)>1e-8 or tree.last_time is None or abs(tree.last_time-now)>1e-8:
        raise ValueError('Stale observation/request clock')
    command=decode_request(value)
    if command is None:return dict(accepted=False,continued=True,reason='continue_current')
    # Validate syntax/ranges through the same authoritative gate before any no-op shortcut.
    from copy import deepcopy
    probe=deepcopy(tree)
    try:probe.request(command,now)
    except (TypeError,ValueError) as error:raise ValueError('Request outside existing named envelope') from error
    if same_request(command,tree.command):return dict(accepted=False,continued=True,reason='unchanged')
    kind=type(command).__name__
    if now<.5 and not isinstance(command,Cancel) and command!=Roll():return dict(accepted=False,continued=False,reason='common_boot_hold')
    field='cancel_allowed' if kind=='Cancel' else 'new_request_allowed_'+kind
    if not view['execution'][high.EXECUTION_FIELDS.index(field)]:return dict(accepted=False,continued=False,reason='observation_permission')
    event=tree.request(command,now)
    return dict(**event,continued=False)


def request(command):
    return None if command is None else dict(skill=type(command).__name__,parameters=vars(command).copy())


def preliminary(view):
    if view['execution'][high.EXECUTION_FIELDS.index('executor_fault')]:return None,'executor_fault'
    if not view['allowed'][0]:return None,'committed_or_approach_hold'
    if view['time_s']<.5:return request(Roll()),'boot_hold'
    target=view['arrays']['waypoints_relative_m'][0]
    if not view['arrays']['waypoint_valid'][1] and np.linalg.norm(target)<=.035:return request(Roll()),'final_waypoint_hold_not_task_success'
    return False,None


def nominal_jump(view):
    corridor=(abs(Y)<=.25)&(X>.15)&(X<2.2)
    obstacle=view['elevated']&corridor
    if not obstacle.any():return False,False
    near=float(X[obstacle].min());peak=float(view['absolute_height'][obstacle].max())
    floor=view['floor'];counts=[int((floor&(X>=1.55)&(X<=1.90)&(abs(Y-sign*.15)<=.10)).sum()) for sign in (-1,1)]
    velocity=view['arrays']['proprio_history'][0,6:9]
    eligible=bool(view['allowed'][3] and abs(view['arrays']['waypoints_relative_m'][0,1])<=.10
        and 1.42<=near<=1.50 and .020<=peak<=.040 and min(counts)>=2 and np.linalg.norm(velocity)<=.05)
    return True,eligible


def tracking(view,target,route):
    support=int((view['floor']&(X>=.25)&(X<=.65)&(abs(Y)<=.25)).sum())
    if support<4:return request(Roll()),'insufficient_sparse_support_evidence'
    delta=np.asarray(target,float);angle=float(np.arctan2(delta[1],delta[0]));turn=float(np.clip(2*angle,-.3,.3))
    speed=min(.20,.8*np.linalg.norm(view['arrays']['waypoints_relative_m'][0]))*max(0.,np.cos(angle))**2
    if view['arrays']['waypoint_valid'][1]:
        segment=view['arrays']['waypoints_relative_m'][1]-view['arrays']['waypoints_relative_m'][0]
        bend=np.dot(delta,segment)/max(np.linalg.norm(delta)*np.linalg.norm(segment),1e-9)
        speed*=.5+.5*max(0.,float(bend))
    if abs(angle)>np.deg2rad(15):speed=0.
    body,axle=nav.control_prediction(np.zeros(2),0.,speed,turn)
    inflated=nav.clearance(~view['blocked'])>=nav.ROBOT_RADIUS+nav.GRID_MARGIN
    indices=np.floor((np.vstack([body,axle])-[tm.X_MIN,tm.Y_MIN])/tm.RESOLUTION).astype(int)
    if ((indices<0).any() or (indices>=np.array(tm.SHAPE)).any() or not inflated[indices[:,0],indices[:,1]].all()):
        return request(Roll()),'observed_collision_prediction_hold'
    return request(Roll(float(speed),turn,route)),'sparse_support_tracking_not_safety_certificate'


def threshold_decision(features):
    view=public_view(features);command,status=preliminary(view)
    if status:return command,dict(status=status)
    obstacle,jump=nominal_jump(view)
    if jump:return request(Jump('forward_nominal')),dict(status='nominal_bar_jump_prior')
    if obstacle:return request(Roll()),dict(status='obstacle_outside_nominal_rule')
    command,status=tracking(view,view['arrays']['waypoints_relative_m'][0],'direct')
    return command,dict(status=status,known_cells=int(view['known'].sum()))


def planning_decision(features):
    view=public_view(features);command,status=preliminary(view)
    if status:return command,dict(status=status,path=[])
    target=view['arrays']['waypoints_relative_m'][0];horizon=target*min(1.,1./max(np.linalg.norm(target),1e-9))
    start=tuple(np.floor((np.zeros(2)-[tm.X_MIN,tm.Y_MIN])/tm.RESOLUTION).astype(int))
    goal=tuple(np.floor((horizon-[tm.X_MIN,tm.Y_MIN])/tm.RESOLUTION).astype(int))
    inflated=nav.clearance(~view['blocked'])>=nav.ROBOT_RADIUS+nav.GRID_MARGIN
    cost=np.where(view['floor'],1.,5.);cost[~inflated]=np.inf
    path=nav.astar(cost,start,goal)
    obstacle,jump=nominal_jump(view)
    fully_observed=path is not None and view['floor'][path[:,0],path[:,1]].all()
    if jump and not fully_observed:return request(Jump('forward_nominal')),dict(status='nominal_jump_over_unresolved_route',path=[])
    if path is None:return request(Roll()),dict(status='no_geometric_route',path=[])
    points=np.array([tm.X_MIN,tm.Y_MIN])+(path+.5)*tm.RESOLUTION
    line=np.linspace(np.zeros(2),horizon,50);ij=np.floor((line-[tm.X_MIN,tm.Y_MIN])/tm.RESOLUTION).astype(int)
    direct=inflated[ij[:,0],ij[:,1]].all()
    carrot=horizon if direct else points[min(len(points)-1,6)]
    command,status=tracking(view,carrot,'direct' if direct else 'detour')
    return command,dict(status=status,path=points.tolist(),optimistic_unknown_cells=int((~view['floor'][path[:,0],path[:,1]]).sum()),
        route_fully_observed=bool(fully_observed),gap_or_arbitrary_terrain_capability_claim=False)
