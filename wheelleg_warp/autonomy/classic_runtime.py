"""Shared classical initialization assets and actual-physics recorder, independent of old experiment runners."""
from pathlib import Path
import numpy as np
import mujoco
import wheelleg_sim as sim
from wheelleg_warp.autonomy import tyre_design, world, wheel_geometry, skill_initialization
from wheelleg_warp.autonomy.static_step_equilibrium import place_leg
from wheelleg_warp.autonomy.artifacts import read, write

ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT / 'wheelleg_warp/calibration'
DESIGN = CALIBRATION / 'classic_ground_design.npz'
GEOMS = world.ROBOT_GEOMS

def environment_contact_id(contact, side):
    geom = int((contact.geom1, contact.geom2)[side])
    return geom if geom >= 0 else -1-int(contact.flex[side])


def environment_contact_name(model, identifier):
    return (model.geom(identifier).name if identifier >= 0 else
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, -identifier-1))


def record(model,data,state,executor,meta,warm):
    wheel_force=np.zeros((2,3));normal_by_geom=np.zeros(len(meta.robot));slip=np.zeros(2);obstacle_contacts=np.zeros(2,bool);env_contacts=[]
    jacobians=[]
    for g in meta.wheels:
        jp=np.zeros((3,model.nv));jr=np.zeros_like(jp);mujoco.mj_jacGeom(model,data,jp,jr,g);jacobians.append((jp,jr))
    normal_wheels=np.zeros(2)
    for ci,c in enumerate(data.contact):
        one,two=int(c.geom1),int(c.geom2)
        if one in meta.robot and two not in meta.robot:g=one;other_side=1
        elif two in meta.robot and one not in meta.robot:g=two;other_side=0
        else:continue
        other=environment_contact_id(c,other_side)
        force=np.zeros(6);mujoco.mj_contactForce(model,data,ci,force);normal=max(0.,float(force[0]));normal_by_geom[np.flatnonzero(meta.robot==g)[0]]+=normal
        env_contacts.append((g,other,float(c.dist),normal))
        if g in meta.wheels:
            side=int(np.flatnonzero(meta.wheels==g)[0]);wheel_force[side]+=(1 if c.geom2==g else -1)*(c.frame.reshape(3,3).T@force[:3]);normal_wheels[side]+=normal
            jp,jr=jacobians[side];velocity=jp@data.qvel+np.cross(jr@data.qvel,c.pos-data.geom_xpos[g]);slip[side]+=normal*np.linalg.norm(c.frame.reshape(3,3)[1:]@velocity)
            obstacle_contacts[side]|=other==meta.threshold and normal>1.
    slip=np.divide(slip,normal_wheels,out=np.zeros(2),where=normal_wheels>1e-9)
    q=data.qpos[model.jnt_qposadr[meta.limited]];e=executor.estimate;nonwheel=~np.isin(meta.robot,meta.wheels)
    rates=data.qvel[meta.motors];allowed=np.array([world.hw.torque_limit(float('inf'),rates[j],j<4,state.motor_peak_t[model.actuator(j).name],model.opt.timestep)[0] for j in range(6)])
    row=dict(time=float(data.time),qpos=data.qpos.copy(),qvel=data.qvel.copy(),ctrl=data.ctrl.copy(),forward_warmstart=warm,motor_speed=rates.copy(),joint_torque=data.qfrc_actuator[meta.motors].copy(),
        motor_peak_clock_s=np.array([state.motor_peak_t[model.actuator(j).name] for j in range(6)]),torque_excess=float(np.max(abs(data.ctrl)-allowed)),attitude=np.array(sim.euler(data)),
        leg_lengths=np.array([sim.fk_joints(*data.qpos[state.lqr6.qadr[i]])['leg_len'] for i in (0,1)]),joint_margin=float(np.minimum(q-model.jnt_range[meta.limited,0],model.jnt_range[meta.limited,1]-q).min()),
        closure_error=max(float(np.linalg.norm(data.site_xpos[model.site('couplerB_'+s+'_end').id]-data.site_xpos[model.site('wheel_axle_'+s).id])) for s in ('L','R')),
        wheel_force_world=wheel_force,wheel_normal_magnitude=normal_wheels,normal_force_by_robot_geom=normal_by_geom,nonwheel_normal_force=float(normal_by_geom[nonwheel].sum()),
        environment_normal_force=float(normal_by_geom.sum()),wheel_tangential_slip_speed=slip,wheel_obstacle_contact=obstacle_contacts,wheel_center=data.geom_xpos[meta.wheels].copy(),
        robot_rear_bound_x=float(np.min(data.geom_xpos[meta.robot,0]-model.geom_rbound[meta.robot])),cmd_vel=state.cmd_vel,phase=state.jp,
        classical_callback_extra_torque=executor.executed.copy(),public_contact=executor.contact_estimate['contact'].copy(),public_recovered=executor.contact_estimate['support_recovery_candidate'],
        estimated_position=e['position_world'].copy(),estimated_velocity=e['velocity_world'].copy(),estimated_quaternion=e['quaternion_wxyz'].copy(),
        **{k:executor.packet[k].copy() for k in ('gyro','accel','joint_position','joint_velocity','wheel_angle','wheel_speed')})
    return row,env_contacts
