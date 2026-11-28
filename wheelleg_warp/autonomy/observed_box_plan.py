"""Finite nominal whole-body placement against a publicly observed box interval.

The input primitive is exported from public estimated pose/active encoders.
It forecasts existing classic skill geometry; it does not command motor actions.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np,mujoco
from scipy.spatial.transform import Rotation
from wheelleg_warp.autonomy import tyre_design


class ObservedBoxPlanner:
    def __init__(self,flight_model_path):
        path=Path(flight_model_path);self.metadata=json.loads(path.with_suffix('.json').read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=self.metadata['primitive_npz_sha256']:raise ValueError('Bound public flight template required')
        with np.load(path) as z:
            self.qpos=z['nominal_qpos'].copy();self.centres=z['geom_centres'].copy();self.radii=z['geom_rbound'].copy();self.landing=z['landing_bottom_local_m'].copy()
        self.spec=tyre_design.build_spec('flat');self.spec.worldbody.add_geom(name='observed_planning_box',type=mujoco.mjtGeom.mjGEOM_BOX,pos=[0.,0.,.05],size=[.05,.4,.05])
        self.categories=np.array([1 if name.startswith('wheel_collide_') else 0 for name in self.metadata['nominal_geom_names']])

    def plan(self,geometry,*,sample_name=None,fit_margin_m=.002,search_halfwidth_m=.06,spacing_m=.002,wheel_contact_allowance_m=0.):
        if sample_name is not None and sample_name!=self.metadata['sample_name']:raise ValueError('Requested sample must match the explicitly loaded flight template')
        started=time.perf_counter();checked=checked_geometry(geometry,fit_margin_m,search_halfwidth_m,spacing_m,wheel_contact_allowance_m)
        if isinstance(checked,str):return dict(feasible=False,status=checked,candidates=[],wall_time_s=time.perf_counter()-started)
        front,forward,depth,height,lateral=checked;left=np.array([-forward[1],forward[0]]);yaw=float(np.arctan2(forward[1],forward[0]));rotation=Rotation.from_euler('z',yaw)
        box=self.spec.geom('observed_planning_box');box.size=[depth/2,(lateral[1]-lateral[0])/2,height/2]
        box.pos=np.r_[front[:2]+depth/2*forward+np.mean(lateral)*left,front[2]+height/2];box.quat=rotation.as_quat()[[3,0,1,2]]
        # Fresh compilation regenerates world-geom sameframe and bounding data.
        self.model=self.spec.compile();self.data=mujoco.MjData(self.model);self.box=self.model.geom('observed_planning_box').id
        self.robot=np.array([self.model.geom(name).id for name in self.metadata['nominal_geom_names']])
        preferred=self.metadata['preferred_front_to_commit_m'];count=int(np.floor(search_halfwidth_m/spacing_m))
        offsets=preferred+np.arange(-count,count+1)*spacing_m;results=[]
        for offset in offsets:
            shift=float(offset+self.metadata['trigger_overshoot_m']);local_centres=self.centres.copy();local_centres[:,:,0]+=shift
            lateral_bounds=[float(np.min(local_centres[:,:,1]-self.radii)),float(np.max(local_centres[:,:,1]+self.radii))]
            if lateral_bounds[0]<lateral[0] or lateral_bounds[1]>lateral[1]:
                results.append(dict(commit_offset_m=float(offset),minimum_sampled_clearance_m=None,status='outside_observed_front_corridor'));continue
            target=self.landing.copy();target[:,0]+=shift
            if np.any(target[:,0]<depth+.06):
                results.append(dict(commit_offset_m=float(offset),minimum_sampled_clearance_m=None,status='nominal_landing_not_beyond_box'));continue
            relative=abs(local_centres-[depth/2,np.mean(lateral),height/2])-[depth/2,(lateral[1]-lateral[0])/2,height/2]
            bound=np.linalg.norm(np.maximum(relative,0.),axis=2)+np.minimum(relative.max(2),0.)-self.radii
            minima=np.full(2,.10);bindings=[None,None];calls=0
            for row in np.flatnonzero((bound<minima[self.categories]).any(1)):
                pending=np.flatnonzero(bound[row]<minima[self.categories])
                if not len(pending):continue
                q=place_qpos(self.qpos[row],rotation,np.r_[front[:2]+shift*forward,front[2]])
                self.data.qpos[:]=q;mujoco.mj_kinematics(self.model,self.data)
                for index in pending:
                    category=self.categories[index]
                    if bound[row,index]>=minima[category]:continue
                    distance=float(mujoco.mj_geomDistance(self.model,self.data,int(self.robot[index]),self.box,1.,None));calls+=1
                    if distance<minima[category]:minima[category]=distance;bindings[category]=dict(template_row=int(row),geom=self.metadata['nominal_geom_names'][index])
            minimum=float(minima.min());binding=bindings[int(np.argmin(minima))];slack=float(min(minima[0],minima[1]+wheel_contact_allowance_m))
            status=('assisted_wheel_contact_candidate' if minima[1]<0 else 'sampled_geometry_feasible') if slack>=0 else 'sampled_collision'
            target[:,:2]=target[:,:2]@np.array([forward,left])+front[:2];target[:,2]+=front[2]
            commit_xy=front[:2]+float(offset)*forward
            results.append(dict(commit_offset_m=float(offset),commit_x_m=float(commit_xy[0]),commit_world_xy_m=commit_xy.tolist(),minimum_sampled_clearance_m=minimum,
                minimum_nonwheel_clearance_m=float(minima[0]),minimum_wheel_clearance_m=float(minima[1]),selection_slack_m=slack,
                trigger_anchor_world_m=np.r_[front[:2]+shift*forward,front[2]].tolist(),
                nominal_landing_bottom_world_m=target.tolist(),binding=binding,geometry_distance_calls=calls,status=status))
        evaluated=[item for item in results if item['minimum_sampled_clearance_m'] is not None]
        best=max(evaluated,key=lambda item:item['selection_slack_m']) if evaluated else None
        feasible=bool(best is not None and best['selection_slack_m']>=0.)
        return dict(feasible=feasible,status=best['status'] if feasible else 'no_sampled_window',sample_name=self.metadata['sample_name'],best=best,candidates=results,
            observed_box=dict(front_world_m=front.tolist(),forward_world_xy=forward.tolist(),height_with_fit_margin_m=height,depth_upper_m=depth,lateral_interval_m=lateral.tolist()),
            fit_margin_m=fit_margin_m,wheel_contact_allowance_m=wheel_contact_allowance_m,spacing_m=spacing_m,template_maximum_dt_s=self.metadata['maximum_sample_dt_s'],wall_time_s=time.perf_counter()-started,
            wheel_contact_is_not_collision_free=True,minimum_distance_cap_m=.10,
            motion_template_is_nominal=True,robust_or_continuous_collision_guarantee=False,actual_motion_executed=False,landing_support_permission=False)


def place_qpos(template_qpos,rotation,offset_world):
    q=template_qpos.copy();q[:3]=rotation.apply(q[:3])+offset_world
    q[3:7]=(rotation*Rotation.from_quat(q[3:7][[1,2,3,0]])).as_quat()[[3,0,1,2]]
    return q


def checked_geometry(geometry,margin,halfwidth,spacing,wheel_allowance):
    mapped=geometry.get('status')=='known_map_front' and geometry.get('source')=='official_CAD_prior'
    if geometry.get('status')!='measured_front' and not mapped:return 'unknown_front_geometry'
    interval=geometry['thickness_interval_m']
    if interval is None or interval[1] is None:return 'unknown_rear_bound'
    front=np.asarray(geometry['front_position_world_m'],dtype=float);forward=np.asarray(geometry['approach_direction_world'],dtype=float)[:2]
    lateral=np.asarray(geometry['front_lateral_span_m'],dtype=float);height=float(geometry['height']['height_m'])+float(margin);depth=float(interval[1])
    if (front.shape!=(3,) or forward.shape!=(2,) or lateral.shape!=(2,) or not np.isfinite(np.r_[front,forward,lateral,height,depth,margin,halfwidth,spacing,wheel_allowance]).all()
        or not np.isclose(np.linalg.norm(forward),1.,atol=1e-6) or height<=0 or depth<=0 or margin<0 or halfwidth<0 or spacing<=0 or wheel_allowance<0 or lateral[0]>=lateral[1]):
        raise ValueError('Finite observed box geometry and nonnegative fit/search values required')
    if float(interval[0])>depth:return 'inconsistent_rear_interval'
    return front,forward,depth,height,lateral
