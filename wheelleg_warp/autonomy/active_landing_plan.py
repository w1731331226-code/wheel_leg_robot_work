"""Select a measured classic jump using observed box bounds and landing support."""
from dataclasses import asdict,replace
import numpy as np
from wheelleg_warp.autonomy.jump_height_mode import HeightRequest,HeightSelection


def choose_observed_jump(executor,geometry,calibration,planners,time_s,*,prefer_more_observation=True):
    mapped=geometry.get('status')=='known_map_front' and geometry.get('source')=='official_CAD_prior'
    if geometry['status']!='measured_front' and not mapped:return dict(accepted=False,reason='front_unobserved',attempts=[])
    prefer_more_observation=prefer_more_observation and not mapped
    minimum=calibration.select(HeightRequest(),obstacle_height_m=geometry['height']['height_m'])
    target=minimum.requested_clearance_m;attempts=[]
    allowance=.003 if geometry['height']['height_m']<=.081 else 0.
    for sample in calibration.samples:
        if sample.measured_clearance_m<target or sample.name not in planners:continue
        plan=planners[sample.name].plan(geometry,sample_name=sample.name,wheel_contact_allowance_m=allowance)
        attempt=dict(sample_name=sample.name,geometry_plan=plan);attempts.append(attempt)
        if not plan['feasible']:continue
        points=np.asarray(plan['best']['nominal_landing_bottom_world_m'],dtype=float)
        frame,coverage=footprint_support(executor.support_map,points,geometry['approach_direction_world'],time_s)
        attempt['landing_coverage']=coverage
        if not coverage['complete']:
            if prefer_more_observation:return dict(accepted=False,reason='landing_needs_more_observation',time_s=float(time_s),geometry=geometry,requested_clearance_m=target,attempts=attempts)
            continue
        selection=HeightSelection('obstacle_clearance',target,sample.measured_clearance_m,sample.com_vz_limit_m_s,sample.name,sample.momentum_roll_rate_rad_s)
        parameters=replace(executor.parameters,commit_x_m=plan['best']['commit_x_m'],com_vz_limit_m_s=sample.com_vz_limit_m_s,
            force_scale=calibration.force_scale,approach_speed_m_s=calibration.approach_speed_m_s,preparation_distance_m=calibration.preparation_distance_m,
            momentum_roll_rate_rad_s=sample.momentum_roll_rate_rad_s)
        executor.configure(parameters);executor.set_landing_support(frame)
        return dict(accepted=True,reason='known_map_box_and_landing_region' if mapped else 'observed_box_and_landing_region',time_s=float(time_s),geometry=geometry,selection=asdict(selection),
            minimum_height_sample=minimum.sample_name,parameters=asdict(parameters),chosen_plan=plan,landing_coverage=coverage,
            landing_points_world_m=points.tolist(),landing_support={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in frame.items()},attempts=attempts,
            source='official_CAD_prior' if mapped else 'Public observed geometry/landing cells plus calibrated nominal motion;not actual terrain labels',
            wheel_contact_allowance_m=allowance,contact_allowance_is_prediction_not_force_guarantee=True,robust_or_general_landing_guarantee=False)
    return dict(accepted=False,reason='no_known_map_feasible_jump' if mapped else 'no_observed_feasible_jump',time_s=float(time_s),geometry=geometry,requested_clearance_m=target,attempts=attempts)


def footprint_support(support_map,points,forward_world,time_s):
    forward=np.asarray(forward_world)[:2];left=np.array([-forward[1],forward[0]])
    centre=support_map.query(points,time_s);all_valid=bool(centre['valid'].all());samples=[];maximum_age=None;uses_prior=False
    for dx,dy in ((0.,0.),(.02,0.),(-.02,0.),(0.,.04),(0.,-.04)):
        query=points.copy();query[:,:2]+=dx*forward+dy*left;frame=support_map.query(query,time_s)
        valid=frame['valid'].copy()
        if valid.all() and centre['valid'].all():
            projected=np.einsum('ij,ij->i',np.c_[query[:,:2],np.ones(2)],centre['plane'])
            valid&=abs(frame['height_m']-projected)<=.01
        all_valid&=bool(valid.all());samples.append(dict(offset_forward_left_m=[dx,dy],valid=valid.tolist()))
        prior=np.asarray(frame.get('static_prior',np.zeros(2,bool)));uses_prior|=bool((valid&prior).any())
        measured=valid&~prior
        if measured.any():
            age=float(np.max(frame['age_s'][measured]));maximum_age=age if maximum_age is None else max(maximum_age,age)
    coverage=dict(complete=all_valid,centre_valid=centre['valid'].tolist(),samples=samples,fore_aft_margin_m=.02,lateral_margin_m=.04,
        maximum_observation_age_s=maximum_age,query_time_s=float(time_s),support_is_observed_or_bounded_planar_interpolation=not uses_prior,
        unknown_cells_filled=False,continuous_or_safe_support_guarantee=False)
    if uses_prior:coverage['support_includes_preloaded_static_map']=True
    return centre,coverage
