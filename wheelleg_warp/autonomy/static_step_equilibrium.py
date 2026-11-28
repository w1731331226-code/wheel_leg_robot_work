"""Finite nominal single-wheel static equilibria; analysis, not a step controller.

No dynamic integration, no policy learning, no change to current qualification
limits. A point-contact equilibrium does not prove stability or reachability.
"""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import mujoco
import numpy as np
from scipy.optimize import least_squares, linprog

from wheelleg_warp.autonomy import world, tyre_design, wheel_geometry
import wheelleg_sim as sim

ROOT=Path(__file__).resolve().parents[2]


def lowest_point(model, data, geom):
    rotation=data.geom_xmat[geom].reshape(3,3);centre=data.geom_xpos[geom]
    if model.geom_type[geom]==mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        size=model.geom_size[geom]
        return centre-rotation@(size**2*rotation[2]/np.linalg.norm(size*rotation[2]))
    if model.geom_type[geom]==mujoco.mjtGeom.mjGEOM_MESH:
        mesh=model.geom_dataid[geom];start=model.mesh_vertadr[mesh];count=model.mesh_vertnum[mesh]
        vertices=model.mesh_vert[start:start+count]
        return centre+rotation@vertices[np.argmin(vertices@rotation[2])]
    raise ValueError('Only existing ellipsoid and rounded mesh wheel candidates')


def place_leg(model, data, side, x, length):
    if not np.isfinite([x,length]).all() or abs(x)>=length:
        raise ValueError('Finite radial leg coordinates required')
    z=-np.sqrt(length**2-x*x)
    a,b=sim.ik(-z,x);fk=sim.fk_joints(a,b)
    first=sim.L1*np.array([np.cos(sim.PHI1_STAND-a),np.sin(sim.PHI1_STAND-a)])
    second=np.array([sim.L5,0.])+sim.L4*np.array([np.cos(sim.PHI4_STAND-b),np.sin(sim.PHI4_STAND-b)])
    point=np.array([sim.L5/2+x,z]);av=model.body_pos[model.body('wheel'+side).id][[0,2]]
    cv=model.site_pos[model.site('couplerB_'+side+'_end').id][[0,2]]
    pa=np.arctan2(av[1],av[0])-np.arctan2(*(point-first)[::-1])-a
    pc=np.arctan2(cv[1],cv[0])-np.arctan2(*(point-second)[::-1])-b
    for name,value in [('alpha'+side,a),('beta'+side,b),('passA_'+side,pa),('passC_'+side,pc)]:
        data.qpos[model.jnt_qposadr[model.joint(name).id]]=value
    if np.linalg.norm(np.array([fk['xC']-sim.L5/2,fk['zC']])-[x,z])>1e-9:
        raise ValueError('Nominal standing branch mismatch')


def set_pose(model, data, support, shared_x, roll, separation, length=.30):
    mujoco.mj_resetDataKeyframe(model,data,model.keyframe('stand').id)
    data.qpos[:3]=[0.,0.,.5]
    data.qpos[3:7]=[np.cos(roll/2),np.sin(roll/2),0.,0.]
    for side in ('L','R'):
        place_leg(model,data,side,shared_x+(separation if side!=support else 0.),length)
    mujoco.mj_forward(model,data)
    geom=model.geom('wheel_collide_'+support).id
    data.qpos[2]-=lowest_point(model,data,geom)[2]
    mujoco.mj_forward(model,data)
    point=lowest_point(model,data,geom)
    com=data.subtree_com[model.body('chassis').id].copy()
    return point,com


def loop_jacobian(model,data):
    rows=[]
    for side in ('L','R'):
        a=np.zeros((3,model.nv));b=np.zeros_like(a)
        mujoco.mj_jacSite(model,data,a,None,model.site('couplerB_'+side+'_end').id)
        mujoco.mj_jacSite(model,data,b,None,model.site('wheel_axle_'+side).id)
        rows.extend(a-b)
    return np.asarray(rows)


def static_torque(model,data,support,point):
    jac=np.zeros((3,model.nv));geom=model.geom('wheel_collide_'+support).id
    mujoco.mj_jac(model,data,jac,None,point,int(model.geom_bodyid[geom]))
    force=np.array([0.,0.,model.body_mass.sum()*9.81])
    assert np.allclose(model.opt.gravity,[0.,0.,-9.81]) and np.all(model.actuator_trntype==0)
    actuation=np.zeros((model.nv,model.nu))
    for i,joint in enumerate(model.actuator_trnid[:,0]):
        actuation[model.jnt_dofadr[joint],i]=model.actuator_gear[i,0]
    loop=loop_jacobian(model,data)
    # Minimize the maximum fraction of the nominal continuous ratings, while
    # retaining the original peak limits. Loop reactions are internal forces.
    matrix=np.c_[actuation,loop.T,np.zeros(model.nv)]
    rhs=data.qfrc_bias-jac.T@force
    rated=np.array([world.hw.HIP_RATED_TORQUE]*4+[world.hw.MOTOR_RATED_TORQUE]*2)
    peak=np.array([world.hw.HIP_PEAK_TORQUE]*4+[world.hw.MOTOR_PEAK_TORQUE]*2)
    ub=np.zeros((2*model.nu,matrix.shape[1]))
    ub[:model.nu,:model.nu]=np.eye(model.nu);ub[model.nu:,:model.nu]=-np.eye(model.nu)
    ub[:,-1]=-np.r_[rated,rated]
    objective=np.zeros(matrix.shape[1]);objective[-1]=1.
    fit=linprog(objective,A_eq=matrix,b_eq=rhs,A_ub=ub,b_ub=np.zeros(2*model.nu),
                bounds=list(zip(-peak,peak))+[(None,None)]*len(loop)+[(0,None)],method='highs')
    if not fit.success:
        return dict(solved=False,message=fit.message),None
    error=matrix@fit.x-rhs
    return dict(solved=True,torque_Nm=fit.x[:model.nu].tolist(),maximum_rated_fraction=float(fit.x[-1]),
                equation_max_abs=float(abs(error).max()),loop_reaction=fit.x[model.nu:-1].tolist(),
                support_force_world_N=force.tolist(),nominal_continuous_ratings_satisfied=bool(fit.x[-1]<=1.+1e-8)),fit.x


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    protocol=dict(scope='Fixed12postures on existing platforms;static point-contact analysis only,not a trajectory or full workspace/impossibility proof',
        platform=['original_ellipsoid','rounded_candidate'],support=['L','R'],separation_m=[0.,.08,.16],
        leg_radial_length_m=.30,shared_x_bounds_m=[-.12,.12],roll_search_deg=[-45.,45.],pitch_yaw_deg=0.,
        numerical_solver='2variables,COMxy over true lowest tyre point;fixed seedx=-.075,rollsigned35deg,max80function evaluations',
        analysis_roll_range_is_not_admission=True,current_dynamic_roll_screen_deg=20.,
        physical_steps=0,learning_updates=0,model_modified=False,
        static_model='qvel0;point contact force[0,0,Mg];motor torques+closed-loop reactions balance full nominal gravity;original peakbounds,minmax continuous rating fraction',
        gate='Numerical equilibrium1e-6m,closedchain1e-8m,jointmargin>=0,nonwheel clearance>=0,swing>20mm,static torque residual<=1e-6,roll<=20deg;necessary screen only',
        no_after_result_parameter_or_limit_changes=True)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    sources=[Path(__file__),Path(world.__file__),Path(tyre_design.__file__),Path(wheel_geometry.__file__),
             Path(world.hw.__file__),Path(sim.__file__),world.XML]
    frozen={}
    for source in sources:
        relative=str(source.relative_to(ROOT));target=output/'source_snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes());frozen[relative]=hashlib.sha256(source.read_bytes()).hexdigest()
    rows=[];states=[]
    with patch.object(mujoco,'mj_step',side_effect=AssertionError('Static study must not integrate physics')):
        for platform in protocol['platform']:
            model=(world.build_spec() if platform=='original_ellipsoid' else tyre_design.build_spec()).compile()
            data=mujoco.MjData(model)
            for support in protocol['support']:
                sign=1. if support=='L' else -1.
                for separation in protocol['separation_m']:
                    def error(x):
                        point,com=set_pose(model,data,support,x[0],sign*x[1],separation)
                        return com[:2]-point[:2]
                    fit=least_squares(error,[-.075,np.deg2rad(35.)],bounds=([-.12,0.],[.12,np.deg2rad(45.)]),
                                      max_nfev=80,ftol=1e-12,xtol=1e-12,gtol=1e-12)
                    point,com=set_pose(model,data,support,fit.x[0],sign*fit.x[1],separation)
                    geom=model.geom('wheel_collide_'+support).id;other=model.geom('wheel_collide_'+('R' if support=='L' else 'L')).id
                    limited=np.flatnonzero(model.jnt_limited);q=data.qpos[model.jnt_qposadr[limited]]
                    margin=float(np.min(np.minimum(q-model.jnt_range[limited,0],model.jnt_range[limited,1]-q)))
                    clearance={name:float(mujoco.mj_geomDistance(model,data,model.geom(name).id,model.geom('floor').id,1.,None))
                               for name in world.ROBOT_GEOMS if not name.startswith('wheel_collide')}
                    loop=max(float(np.linalg.norm(data.site_xpos[model.site('couplerB_'+s+'_end').id]-data.site_xpos[model.site('wheel_axle_'+s).id])) for s in ('L','R'))
                    statics,solution=static_torque(model,data,support,point)
                    error_m=float(np.linalg.norm(com[:2]-point[:2]));swing_clear=wheel_geometry.lower_height(model,data,other)
                    roll=float(np.rad2deg(sign*fit.x[1]));geometric=bool(error_m<=1e-6 and margin>=0 and min(clearance.values())>=-1e-9 and loop<=1e-8 and swing_clear>.02)
                    row=dict(platform=platform,support=support,separation_m=separation,roll_deg=roll,shared_leg_x_m=float(fit.x[0]),
                        com_point_xy_error_m=error_m,solver_evaluations=int(fit.nfev),solver_success=bool(fit.success),
                        minimum_joint_margin_rad=margin,loop_error_m=loop,nonwheel_clearance_m=clearance,
                        swing_clearance_m=float(swing_clear),support_point_world_m=point.tolist(),com_world_m=com.tolist(),
                        statics=statics,geometric_screen=geometric,
                        passes_current_necessary_screen=bool(geometric and abs(roll)<=20. and statics['solved'] and statics['equation_max_abs']<=1e-6))
                    rows.append(row);states.append(data.qpos.copy())
                    print(json.dumps(dict(platform=platform,support=support,separation=separation,roll_deg=roll,
                        minimum_nonwheel_m=min(clearance.values()),joint_margin=margin,static_solution=statics['solved'],current_screen=row['passes_current_necessary_screen'])),flush=True)
    np.savez_compressed(output/'poses.npz',qpos=np.asarray(states))
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in frozen.items())
    (output/'receipt.json').write_text(json.dumps(dict(status='completed',rows=rows,source_sha256=frozen,physical_steps=0,learning_updates=0,
        qualified_necessary_poses=sum(r['passes_current_necessary_screen'] for r in rows),
        no_step_or_stability_or_global_impossibility_claim=True),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
