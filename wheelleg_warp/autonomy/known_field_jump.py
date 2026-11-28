"""Classic wheel-leg takeoff from the measured posture on the official field."""
from dataclasses import replace
import math
import mujoco
import numpy as np
import wheelleg_sim as sim
from state_estimation import leg_kinematics

from wheelleg_warp.autonomy.drive_steering import moving_turn_request, slew_command, TURN_ACCEL_RAD_S2
from wheelleg_warp.autonomy.confirmed_hop import ConfirmedGroundHop
from wheelleg_warp.autonomy.ground_skill_bridge import GroundSkillBridge, rolling_request
from wheelleg_warp.autonomy.known_field_lidar_map import KnownFieldLidarMap
from wheelleg_warp.autonomy.known_field_observer import KnownFieldObserver
from wheelleg_warp.autonomy.lidar_sector_stream import SECTOR_SECONDS, SECTORS_PER_TURN
from wheelleg_warp.autonomy.known_field_support import KnownFieldSupport
from wheelleg_warp.autonomy.skill_frame import SkillFrame
from wheelleg_warp.autonomy.spatial_hop import ProfiledFeedback
from wheelleg_warp.autonomy.terrain_support_feedback import wheel_feedback
from wheelleg_warp.autonomy.top_landing_plan import top_footprint_support
from wheelleg_warp.autonomy.tyre_design import RADIUS


JUMP_RELEASE_YAW = math.radians(5.5)
# Lower end of the four recorded official-ramp departure COM speeds, v6/v7/v8/v10.
FLY_RAMP_VERTICAL_ESTIMATE = 2.43
# Last 17-degree run tracked 1.058 m/s at the crest for a 1.15 m/s command.
FLY_RAMP_RUNUP_COMMAND_M_S = 1.27
TASK_CRUISE_M_S = .6
FORWARD_ACCEL_M_S2 = 1.5


def wrapped_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def apply_push_yaw(ctrl, low, high, wheel_ids, hip_ids, joints, yaw_error, yaw_rate):
    error = yaw_rate + 4.*yaw_error
    wheels = ctrl[wheel_ids]
    # Reserve the common wheel torque for pitch. The CAD model places L at negative body Y.
    trim = np.clip(-2.4*error, max(low[wheel_ids[0]]-wheels[0], wheels[1]-high[wheel_ids[1]]),
                   min(high[wheel_ids[0]]-wheels[0], wheels[1]-low[wheel_ids[1]]))
    ctrl[wheel_ids] += [trim, -trim]
    # Opposite fore-aft foot forces counter the ground yaw impulse during extension.
    force = float(np.clip(100.*error, -75., 75.))
    for ids, q, fx in zip(hip_ids, joints, (force, -force)):
        tangent = sim.vmc(*q, 0., 0., True, fx)
        ctrl[ids] = np.clip(ctrl[ids]+tangent, low[ids], high[ids])


def rolling_approach_heading(frame, axle_xy, *, lateral_allowance=0., straighten_distance_m=.60):
    forward = frame.forward_xy
    offset = axle_xy - frame.origin_xy
    lateral = offset @ np.array([-forward[1], forward[0]])
    lateral -= np.clip(lateral, -lateral_allowance, lateral_allowance)
    remaining = -offset @ forward
    correction = np.clip(math.atan2(-lateral, max(.35, remaining)), -math.radians(15), math.radians(15))
    # Straighten before the existing takeoff yaw window while continuing the runup.
    return math.atan2(forward[1], forward[0]) + correction * np.clip((remaining-RADIUS)/straighten_distance_m, 0., 1.)


def landing_roll_speed(terminal_xy, frame, estimate):
    if terminal_xy is None:
        return TASK_CRUISE_M_S
    remaining = (terminal_xy-estimate['position_world'][:2]) @ frame.forward_xy
    speed = max(0., frame.speed(estimate['velocity_world']))
    # Begin braking on the approach to the actual endpoint, using measured speed.
    return float(np.clip(.8*(remaining-speed**2/(2*1.5)), 0., TASK_CRUISE_M_S))


def speed_adjusted_landing_wheels(plan, speed):
    points=np.asarray(plan['landing_wheels_world_m']).copy()
    forward=np.asarray(plan['geometry']['approach_direction_world'])[:2]
    points[:,:2]+=(speed-plan['approach_speed_m_s'])*plan['ballistic_flight_s']*forward
    return points


def takeoff_lengths(measured):
    return np.minimum(measured, sim.L_SQUAT)


def rolling_takeoff_targets(joint_position, minimum_length):
    measured = np.array([sim.fk_joints(*q)['leg_len'] for q in joint_position])
    targets = np.maximum(takeoff_lengths(measured), minimum_length)
    return measured, np.minimum(targets, targets.min()+.05)


def predict_bank_contact(centres, velocity_xy, vertical_speed, bank_point, bank_normal):
    """Descending wheel-bottom intersections with the far road's local plane."""
    bottoms = centres.copy()
    bottoms[:, 2] -= RADIUS
    height = ((bottoms-bank_point) @ bank_normal) / bank_normal[2]
    rise = vertical_speed + (velocity_xy @ bank_normal[:2])/bank_normal[2]
    discriminant = rise**2 + 2*9.81*height
    if np.any(discriminant < 0.):
        return None
    times = (rise+np.sqrt(discriminant))/9.81
    if np.any(times <= 0.):
        return None
    points = bottoms.copy()
    points[:, :2] += times[:, None]*velocity_xy
    points[:, 2] = bank_point[2] - (points[:, :2]-bank_point[:2]) @ bank_normal[:2]/bank_normal[2]
    return points


class KnownFieldJump(ConfirmedGroundHop):
    def measurements(self,model,data,ground):
        measurement=super().measurements(model,data,ground)
        if self.mode=='JUMP' and self.active_plan is not None and self.active_plan['geometry'].get('threshold'):
            # The higher wheel must close its extra gap during the last 80 mm.
            # Ease back to nominal approach speed at contact. LAND uses only the airborne leg.
            gap=np.maximum(measurement['clear'],0.)
            extra=np.minimum((gap-gap.min())/.08,.4)*np.minimum(gap/.04,1.)
            measurement['approach_speeds']=np.minimum(1.5,self.approach_speed*(1.+extra))
        return measurement

    def apply(self, model, data, state, low, high, *, base_infeasible=False):
        super().apply(model, data, state, low, high, base_infeasible=base_infeasible)
        if self.rolling_drop and self.mode=='GROUND' and state.jp=='DRIVE':
            air = ~self.contact_estimate['contact']
            if air.any():
                self.landing_control.apply_wheels(self, model, data, state.lqr6, data.ctrl.copy(),
                    air, (~air).astype(float), forward=self.estimate['pose_world'][:2,0])
                data.ctrl[:] = np.clip(data.ctrl,low,high)
                self.executed = data.ctrl-self.base
        if self.mapped_stage == 'EXECUTE' and state.jp == 'JUMP' and self.contact_estimate['contact'].any():
            direction = self.skill_frame.forward_xy
            roll, pitch, yaw = sim.euler(data)
            gyro = self.estimate['gyro']
            yaw_rate = (math.sin(roll)*gyro[1]+math.cos(roll)*gyro[2])/math.cos(pitch)
            error = wrapped_angle(yaw-math.atan2(direction[1], direction[0]))
            apply_push_yaw(data.ctrl, low, high, state.lqr6.wheel_actuators, state.lqr6.hip_actuators,
                           self.estimate['joint_position'], error, yaw_rate)
            self.executed = data.ctrl-self.base

    def __init__(self, model, nominal, parameters, *, known_horizontal_reference_m, global_map=None, landing_domain='ground'):
        super().__init__(model, nominal, parameters, known_horizontal_reference_m=known_horizontal_reference_m)
        self.global_map = global_map if global_map is not None else KnownFieldLidarMap.official()
        self.support_map = KnownFieldSupport(self.global_map)
        self.observer = KnownFieldObserver(nominal, self.global_map)
        self.observer.reference_surfaces = self.support_map
        self._ground = GroundSkillBridge(development_postures=True)
        self.landing_domain = landing_domain
        self.rolling_drop = False
        self.shelf_brake_time = None
        self.mapped_stage = 'IDLE'
        self.finite_tread = None
        self.active_plan = None
        self.landing_terminal_xy = None
        self.mapped_events = []
        self.landing_revalidation_events = []
        self.applied_speed = self.applied_turn = 0.
        self.immediate_navigation_stop = False

    def plan_landing(self, geometry, takeoff, landing, domain, stamp, *, fixed_height=None, cruise_scale=1.):
        """Choose launch speed from the CAD displacement and a ballistic COM approximation."""
        forward = np.asarray(geometry['approach_direction_world'])[:2]
        left = np.array([-forward[1],forward[0]])
        dz = landing[2]-takeoff[2]
        # Give the wheel path clearance at the leading face. Ground-truth future
        # positions and prerecorded flight trajectories are not planner inputs.
        clearance = max(geometry.get('height', {}).get('height_m', 0.), dz, 0.)
        travel = (landing[:2]-takeoff[:2]) @ forward
        if travel <= 0.:
            return dict(accepted=False, reason='landing_not_ahead')
        cruise = 1.15 if domain=='gap' else 1.
        if 'threshold_stop_xy_m' in geometry:
            room=max(0.,float((np.asarray(geometry['threshold_stop_xy_m'])-landing[:2])@forward))
            # Use the lower end of the existing 1.0 +/- 0.10 m/s runup band
            # on short landing decks. Recompute the flight for the same CAD footprint.
            cruise=float(np.clip(.4*math.sqrt(room/.105),.90,cruise))
        travel_s = travel/(cruise*cruise_scale)
        vz = max(math.sqrt(2*9.81*(clearance+.08)), dz/travel_s + .5*9.81*travel_s)
        if fixed_height is not None:
            vz = fixed_height.com_vz_limit_m_s
        flight_s = (vz+math.sqrt(vz*vz-2*9.81*dz))/9.81
        speed = float(travel/flight_s)
        points = []
        for side in (-1.,1.):
            xy = landing[:2]+side*.5*sim.hw.TRACK_WIDTH*left
            hit = self.global_map.raycast([*xy, self.global_map.world_translation[2]], [0.,0.,-1.])
            if not hit['valid'] or hit['part_id'] not in geometry.get('landing_part_ids', (geometry['landing_part_id'],)):
                return dict(accepted=False, reason='landing_surface_not_found')
            points.append(hit['point_world_m'])
        frame, coverage = top_footprint_support(self.support_map,np.array(points),np.r_[forward,0.],stamp)
        if not coverage['complete']:
            return dict(accepted=False, reason='incomplete_landing_footprint')
        self.skill_frame = SkillFrame(takeoff[:2],forward)
        self.landing_domain = domain
        parameters = replace(self.parameters,commit_x_m=0.,com_vz_limit_m_s=vz,approach_speed_m_s=speed)
        if fixed_height is not None:
            parameters = replace(parameters,momentum_roll_rate_rad_s=fixed_height.momentum_roll_rate_rad_s)
        self.configure(parameters)
        self.set_landing_support(frame)
        return dict(accepted=True, source='official_CAD_prior', geometry=geometry,
                    approach_speed_m_s=speed, takeoff_vertical_velocity_m_s=float(vz),
                    takeoff_axle_world_m=takeoff.tolist(), landing_wheels_world_m=np.asarray(points).tolist(),
                    landing_coverage=coverage, ballistic_flight_s=flight_s)

    def start_mapped_plan(self, state, plan, stamp):
        self._request_clock(stamp)
        if self.mode != 'GROUND' or self.mapped_stage not in ('IDLE','DONE') or not plan['accepted']:
            raise ValueError('A supported ground approach and accepted landing plan are required')
        self.active_plan = plan
        self.shelf_brake_time = None
        self.entry_pitch_momentum = None
        if self.landing_domain == 'gap':
            wheel_dofs = [self.observer.model.jnt_dofadr[self.observer.model.joint(name).id] for name in ('wheel1', 'wheel2')]
            state.ramp_wheel_damping = self.observer.model.dof_damping[wheel_dofs].copy()
            self.bank_point = np.mean(plan['landing_wheels_world_m'], axis=0)
            self.bank_normal = self.landing_target['normal'].mean(axis=0)
        self.started = stamp
        self.entry_speed = max(0.,self.skill_frame.speed(self.estimate['velocity_world']))
        self.land_time = None
        self.seen_phases = set()
        self.triggered = False
        self.crouch_yaw = None
        self.landing_region_valid = False
        self.mapped_stage = 'APPROACH'
        self.next_landing_check = stamp
        measured, targets = rolling_takeoff_targets(self.estimate['joint_position'], state.ground_posture.minimum_length_m)
        event = self.bridge.request(rolling_request(speed=min(self.entry_speed,self.bridge.forward_limit_m_s),
                                                     left=targets[0],right=targets[1]),stamp)
        if not (event['accepted'] or event['continued']):
            self.mapped_stage = 'IDLE'
            return event
        self.mapped_events.append(dict(event='approach_from_measured_posture',time_s=stamp,
                                       measured_lengths_m=measured.tolist(),target_lengths_m=targets.tolist()))
        if measured.max()>sim.L_SQUAT+1e-12:
            rot=self.estimate['pose_world']
            self.crouch_yaw=math.atan2(rot[1,0],rot[0,0])
        return event

    def allows_propagated_height(self, estimate):
        # One revolution plus one sector for the first usable returns on the next pass.
        limit = (SECTORS_PER_TURN + 1) * SECTOR_SECONDS
        return (self.mapped_stage == 'EXECUTE'
                and 0. <= estimate['lidar_age_s'] <= limit + 1e-9)

    def evaluate(self, model, estimate, state):
        stamp = float(estimate['time_s'])
        if self.scan_packet is not None:
            pose = estimate['pose_world'].copy()
            pose[:3,3] += pose[:3,:3] @ self.observer.mount
            self.support_map.add_scan(self.scan_packet,pose)
        centres, velocities, _, _, extents = self.observer.wheel_state(estimate,estimate['position_world'],estimate['velocity_world'])
        self.estimated_axles = centres, velocities
        bottom = centres.copy()
        bottom[:,2] -= extents
        tread = None
        if self.finite_tread is not None and self.observer.ground_registration:
            rotations = self.observer.geometry.data.geom_xmat[self.observer.wheels].reshape(2,3,3)
            tread = self.finite_tread.query(centres, rotations)
        self.observed_support = self.support_map.query(bottom,stamp,tread=tread)
        current = self._contact_reference(self.observed_support)
        if tread is not None:
            current['valid'] = self.observed_support['valid'].copy()
        self.contact_reference = wheel_feedback(self.observer,estimate,current)
        if tread is not None:
            valid = np.isfinite(tread[0])
            self.contact_reference['wheel_clearance'][valid] = tread[0][valid]
        feedback = (wheel_feedback(self.observer,estimate,self.landing_target) if self.mode=='JUMP'
                    else dict(self.contact_reference))
        feedback['contact_support_estimate'] = self.contact_reference
        self.landing_reference = feedback
        ground_tick = self.mode=='GROUND'
        if ground_tick:
            self._ground.before_control(state,stamp)
        output = ProfiledFeedback.evaluate(self,model,feedback,state)
        if not ground_tick and self.mode=='GROUND':
            self._ground.before_control(state,stamp)
            state.cmd_vel, state.cmd_turn = self.applied_speed, self.applied_turn
        if ground_tick or self.mode=='GROUND':
            self._ground.after_control(state,estimate,self.contact_estimate)
        self.observer.set_support_reference(estimate['wheel_clearance']-self.contact_reference['wheel_clearance'],
                                            self.observed_support['valid'],stamp)
        self.observer.support_normals = self.observed_support['normal'].copy()
        self.observer.support_normals_valid = self.observed_support['valid'].copy()
        self.last_stamp = stamp
        self.last_executed_control = output.copy()
        return output

    def _run_classic(self, model, feedback, state, residual=None):
        stamp = self.estimate['time_s']
        active = self.mapped_stage in ('APPROACH','EXECUTE')
        state.fly_ramp_drive_torque = 0.
        state.mapped_ramp_runup = active
        state.freeze_mapped_heading = active and state.jp=='DRIVE'
        if self.mapped_stage=='APPROACH':
            self._approach(model,feedback,state,stamp)
        elif self.mapped_stage=='EXECUTE':
            state.cmd_vel = (self.parameters.approach_speed_m_s if self.land_time is None else
                             landing_roll_speed(self.landing_terminal_xy, self.skill_frame, self.estimate))
            state.cmd_turn = 0.
        shelf_braking=False
        if self.mapped_stage=='EXECUTE' and self.land_time is not None:
            geometry=self.active_plan['geometry']
            threshold_stop=geometry.get('threshold_stop_xy_m')
            brake_target=self.active_plan.get('turn_xy',self.landing_terminal_xy) if threshold_stop is None else threshold_stop
        else:
            brake_target=None
        if brake_target is not None:
            normal=self.skill_frame.forward_xy
            centres,velocities=self.estimated_axles
            speed=max(0.,float(velocities[:,:2].mean(axis=0)@normal))
            remaining=float((np.asarray(brake_target)-centres[:,:2].mean(axis=0))@normal)
            age=stamp-self.land_time
            roll,pitch,_=sim.euler(feedback)
            # LAND absorbs wheel momentum for 120 ms and owns steering until T_LAND.
            stopping_distance=.105*(speed/.4)**2+speed*max(0.,sim.T_LAND-age)
            bend_brake=(age>=.12 and max(abs(roll),abs(pitch))<math.radians(5.)
                        and np.linalg.norm(self.estimate['gyro'][:2])<.5 and remaining<=stopping_distance)
            if (self.shelf_brake_time is None and self.contact_estimate['contact'].all()
                    and (threshold_stop is not None or bend_brake)):
                self.shelf_brake_time=stamp
                event=('threshold_landing_brake' if threshold_stop is not None else
                       'shelf_landing_brake' if 'turn_xy' in self.active_plan else 'terminal_landing_brake')
                self.mapped_events.append(dict(event=event,time_s=stamp,
                    remaining_to_bend_m=remaining,normal_speed_m_s=speed))
            shelf_braking=self.shelf_brake_time is not None
            if shelf_braking:
                state.cmd_vel=state.cmd_turn=0.
        # One reference across policy samples, waypoints and jump handoffs. A real stop
        # request must still reach the forward-leg braking controller immediately.
        if shelf_braking or (not active and self.immediate_navigation_stop and state.cmd_vel == state.cmd_turn == 0.):
            self.applied_speed = self.applied_turn = 0.
        else:
            dt = model.opt.timestep
            self.applied_speed = slew_command(self.applied_speed, state.cmd_vel, FORWARD_ACCEL_M_S2, dt)
            self.applied_turn = slew_command(self.applied_turn, state.cmd_turn, TURN_ACCEL_RAD_S2, dt)
        state.cmd_vel, state.cmd_turn = self.applied_speed, self.applied_turn
        state.fly_ramp_pitch_control = (self.mapped_stage == 'EXECUTE' and self.landing_domain == 'gap'
                                        and state.jp in ('JUMP', 'FLY'))
        if state.fly_ramp_pitch_control:
            # Encoder-derived radial rates and current tread rolling error, in the same public frame as the landing plane.
            estimate = self.estimate
            state.ramp_extension_rates = [leg_kinematics(q, dq)[3][:, 0] @ dq
                for q, dq in zip(estimate['joint_position'], estimate['joint_velocity'])]
            centres, _, _, rolling, _ = self.observer.wheel_state(
                estimate, estimate['position_world'], estimate['velocity_world'])
            forward = self.skill_frame.forward_xy
            if state.jp == 'JUMP':
                # This workspace holds the nominal robot pose/rates reconstructed from encoders and IMU.
                nominal = self.observer.geometry.model
                reconstructed = self.observer.geometry.data
                chassis = nominal.body('chassis').id
                matrix = np.empty((3, nominal.nv))
                mujoco.mj_angmomMat(nominal, reconstructed, matrix, chassis)
                lateral = np.array([-forward[1], forward[0], 0.])
                momentum = float(lateral @ matrix @ reconstructed.qvel)
                if self.entry_pitch_momentum is None:
                    self.entry_pitch_momentum = momentum
                state.ramp_pitch_momentum = momentum
                state.ramp_tangent_trim_N = 0.
                supported = self.contact_estimate['contact']
                if supported.any():
                    patch_z = centres[supported, 2].mean() - RADIUS/math.hypot(1., state.mapped_forward_grade)
                    height = feedback.subtree_com[chassis, 2] - patch_z
                    if height > RADIUS:
                        # Counter the accumulated angular impulse over the final loaded milliseconds.
                        state.ramp_tangent_trim_N = (self.entry_pitch_momentum-momentum)/(.008*2.*height)
            state.ramp_matching_rates = estimate['wheel_speed'] + (estimate['velocity_world'][:2]-rolling[:, :2]) @ forward / RADIUS
            clearance = np.maximum(0., self.landing_reference['wheel_clearance'])
            vz = self.landing_reference['wheel_center_vz']
            arrival = (vz + np.sqrt(vz*vz + 2*9.81*clearance)) / 9.81
            roll, pitch, _ = sim.euler(feedback)
            pitch_rate = math.cos(roll)*estimate['gyro'][1] - math.sin(roll)*estimate['gyro'][2]
            state.ramp_contact_eta_s = float(arrival.min())
            state.ramp_predicted_pitch = pitch + state.ramp_contact_eta_s*pitch_rate
            state.ramp_landing_blend = (sim.ramp_landing_weight(state.ramp_contact_eta_s, pitch, pitch_rate)
                                        if vz.min() < 0. else 0.)
        if (not active and state.jp=='DRIVE' and getattr(state,'mapped_ground_compensation',False)
                and self.contact_estimate['contact'].all() and self.observed_support['valid'].all()):
            forward = self.estimate['pose_world'][:2,0]
            normals = self.observed_support['normal']
            grade = float(np.median(-(normals[:,:2]@forward)/normals[:,2]))
            weight = self.support_residual.mass*abs(model.opt.gravity[2])
            state.fly_ramp_drive_torque = .5*weight*RADIUS*grade/math.hypot(1.,grade)
        before = state.jp
        super()._run_classic(model,feedback,state,residual)
        if self.mapped_stage=='EXECUTE':
            self.seen_phases.add(state.jp)
            if before!=state.jp:
                self.events.append(dict(time_s=stamp,event='jump_phase',phase=state.jp))
            if state.jp=='LAND' and self.land_time is None:
                self.land_time = stamp
            if (state.jp=='DRIVE' and self.land_time is not None and self.contact_estimate['contact'].all()
                    and (not shelf_braking or (np.linalg.norm(velocities[:,:2].mean(axis=0))<=.08 and
                                               np.linalg.norm(self.estimate['velocity_world'][:2])<=.08))):
                state.jp_takeoff_z = 0.
                state.ground_posture = self._parked
                state.L_cur = float(self._parked.lengths_m.mean())
                self.mode, self.mapped_stage = 'GROUND','DONE'
                self.mapped_events.append(dict(time_s=stamp,event='ground_reference_restored'))
        if active and self.mapped_stage!='DONE' and stamp-self.started>self.parameters.timeout_s:
            self.failure='jump_execution_timeout'

    def _approach(self, model, feedback, state, stamp):
        roll,pitch,yaw = sim.euler(feedback)
        direction = self.skill_frame.forward_xy
        heading = math.atan2(direction[1],direction[0])
        yaw_error = wrapped_angle(heading-yaw)
        centres = self.observer.wheel_state(self.estimate,self.estimate['position_world'],self.estimate['velocity_world'])[0]
        allowance = 0.
        threshold = self.active_plan['geometry'].get('threshold', False)
        if threshold or self.landing_domain == 'top':
            # The landing footprint is rechecked on both tracks at the actual lateral offset.
            lo, hi = self.active_plan['geometry']['front_lateral_span_m']
            allowance = max(0., min(-lo,hi) - .5*sim.hw.TRACK_WIDTH
                            - self.active_plan['landing_coverage']['lateral_margin_m'])
        axle_xy=centres.mean(axis=0)[:2]
        distance=self.active_plan.get('straighten_distance_m',.60)
        straightening = (threshold or 'straighten_rate_rad_s' in self.active_plan) and -self.skill_frame.progress(axle_xy)<=distance+RADIUS
        state.yaw_target = heading if straightening else rolling_approach_heading(
            self.skill_frame, axle_xy, lateral_allowance=allowance, straighten_distance_m=distance)
        turn_limit = self.bridge.yaw_limit_rad_s
        error=wrapped_angle(state.yaw_target-yaw)
        turn=2.*error
        if straightening and 'straighten_rate_rad_s' in self.active_plan:
            # Account for IMU rotation already under way as the vehicle straightens.
            turn=self.active_plan['straighten_rate_rad_s']*(error-.20*self.estimate['gyro'][2])/math.radians(10.)
        runup_speed = FLY_RAMP_RUNUP_COMMAND_M_S if self.landing_domain == 'gap' else self.parameters.approach_speed_m_s
        if self.landing_domain=='gap':
            runup_speed*=self.active_plan.get('jump_pace_scale',1.)
        state.cmd_vel = min(runup_speed, self.entry_speed+self.active_plan.get('runup_accel_m_s2',1.5)*(stamp-self.started))
        state.cmd_turn = moving_turn_request(float(np.clip(turn,-turn_limit,turn_limit)),error,state.cmd_vel,turn_limit)
        state.leg_coordination_enabled = True
        state.mapped_forward_grade = 0.
        if self.observed_support['valid'].any():
            normals = self.observed_support['normal'][self.observed_support['valid']]
            state.mapped_forward_grade = float(np.median(-(normals[:,:2]@direction)/normals[:,2]))
        if self.landing_domain == 'gap' and self.contact_estimate['contact'].all():
            grade = max(0., state.mapped_forward_grade)
            weight = self.support_residual.mass * abs(model.opt.gravity[2])
            state.fly_ramp_drive_torque = .5 * weight * RADIUS * grade/math.hypot(1., grade)
        progress = max(self.skill_frame.progress(x) for x in centres)
        if progress < -RADIUS:
            return
        # The wheel radius provides a finite launch window at the lip.
        if progress > 0.:
            self.failure = 'missed_mapped_takeoff_window'
            return
        lengths = np.array([sim.fk_joints(*q)['leg_len'] for q in self.estimate['joint_position']])
        if not self.release_posture_ready(lengths, state.ground_posture.lengths_m,yaw_error,yaw):
            return
        if (abs(roll)>sim.SQUAT_ABORT_ROLL or abs(pitch)>math.radians(4.5) or not self.contact_estimate['contact'].all()
                or (not threshold and abs(self.estimate['gyro'][2])>.35)):
            return
        speed = self.skill_frame.speed(self.estimate['velocity_world'])
        if self.landing_domain == 'gap':
            if stamp < self.next_landing_check:
                return
            predicted = predict_bank_contact(centres, self.estimate['velocity_world'][:2],
                min(self.parameters.com_vz_limit_m_s, FLY_RAMP_VERTICAL_ESTIMATE), self.bank_point, self.bank_normal)
            geometry = self.active_plan['geometry']
            on_bank = predicted is not None and speed > 0.
            margin = self.active_plan['landing_coverage']['fore_aft_margin_m']
            if on_bank:
                for point in predicted:
                    for shift in (-margin, 0., margin):
                        xy = point[:2]+shift*direction
                        hit = self.global_map.raycast([*xy, self.global_map.world_translation[2]], [0., 0., -1.])
                        if hit['part_id'] != geometry['landing_part_id']:
                            on_bank = False
                            break
                    if not on_bank:
                        break
            if on_bank:
                frame, coverage = top_footprint_support(self.support_map, predicted, np.r_[direction,0.], stamp)
                on_bank = coverage['complete']
            self.landing_revalidation_events.append(dict(time_s=stamp, accepted=bool(on_bank),
                speed_m_s=float(speed), predicted_wheel_contacts_world_m=None if predicted is None else predicted.tolist(),
                predicted_vertical_speed_m_s=min(self.parameters.com_vz_limit_m_s, FLY_RAMP_VERTICAL_ESTIMATE)))
            self.next_landing_check = stamp+.001
            if not on_bank:
                return
            self.set_landing_support(frame)
        else:
            if stamp >= self.next_landing_check:
                points = (speed_adjusted_landing_wheels(self.active_plan,speed) if threshold else
                          np.asarray(self.active_plan['landing_wheels_world_m']).copy())
                lateral = np.array([-direction[1],direction[0]])
                offset = (centres.mean(axis=0)[:2]-np.asarray(self.active_plan['takeoff_axle_world_m'])[:2])@lateral
                points[:,:2] += offset*lateral
                frame, coverage = top_footprint_support(self.support_map,points,np.r_[direction,0.],stamp)
                self.landing_region_valid = coverage['complete']
                self.landing_revalidation_events.append(dict(time_s=stamp,accepted=self.landing_region_valid))
                if self.landing_region_valid:
                    self.set_landing_support(frame)
                self.next_landing_check = stamp+.01
            if not self.landing_region_valid or (speed<.6 if threshold else abs(speed-self.parameters.approach_speed_m_s)>.10):
                return
        self._begin_direct_takeoff(state,stamp,model.opt.timestep,speed,lengths,yaw_error)

    def start_shelf_hop(self,state,stamp,dt,shelf,normal,velocity):
        """Release a small classic hop from the running posture onto the observed lower deck."""
        centres=self.estimated_axles[0]
        vz=math.sqrt(2.*9.81*.025)
        flight_time=(vz+math.sqrt(vz*vz+2.*9.81*shelf['drop_m']))/9.81
        points=[]
        for xy in centres[:,:2]+flight_time*velocity:
            hit=self.global_map.raycast([*xy,self.global_map.world_translation[2]],[0.,0.,-1.])
            if not hit['valid'] or hit['part_id']!=6:
                return False
            points.append(hit['point_world_m'])
        frame,coverage=top_footprint_support(self.support_map,np.asarray(points),np.r_[normal,0.],stamp)
        if not coverage['complete']:
            return False
        self._request_clock(stamp)
        speed=float(velocity@normal)
        self.skill_frame=SkillFrame(centres[:,:2].mean(axis=0),normal)
        self.configure(replace(self.parameters,com_vz_limit_m_s=vz,approach_speed_m_s=speed,momentum_roll_rate_rad_s=None))
        self.set_landing_support(frame)
        self.landing_domain='ground'
        self.active_plan=dict(geometry=dict(shelf_hop=True),landing_wheels_world_m=np.asarray(points).tolist())
        self.active_plan['turn_xy']=shelf['path'][4]
        self.shelf_brake_time=None
        self.started,self.land_time,self.landing_terminal_xy=stamp,None,None
        lengths=np.array([sim.fk_joints(*q)['leg_len'] for q in self.estimate['joint_position']])
        head=self.estimate['pose_world'][:2,0]
        yaw_error=math.atan2(head[0]*normal[1]-head[1]*normal[0],head@normal)
        self._begin_direct_takeoff(state,stamp,dt,speed,lengths,yaw_error)
        self.mapped_events.append(dict(event='shelf_assisted_takeoff',time_s=stamp,normal_speed_m_s=speed,
            target_vertical_speed_m_s=vz,landing_wheels_world_m=self.active_plan['landing_wheels_world_m']))
        return True

    def _begin_direct_takeoff(self,state,stamp,dt,speed,lengths,yaw_error):
        self._parked = state.ground_posture
        state.ground_posture = None
        state.jp = 'JUMP'
        state.jp_t0 = state.boot_t + dt
        state.jp_L_keep = float(self._parked.lengths_m.mean())
        state.jp_cmd_keep = speed
        state.jp_v_keep = speed
        state.jp_was_air = state.stop_standby = False
        state.jp_pending = state.jp_preparing = False
        self._ground._deadline = None
        state.vel_int = state.pos_int = 0.
        self.mode = 'JUMP'
        self.profile = 'forward_nominal'  # Existing VMC vertical-momentum cutoff.
        self.triggered = True
        self.mapped_stage = 'EXECUTE'
        self.seen_phases = {'JUMP'}
        self.events.append(dict(time_s=stamp,event='direct_takeoff',measured_lengths_m=lengths.tolist(),
                                approach_yaw_error_rad=yaw_error,measured_speed_m_s=speed))

    def release_posture_ready(self, measured, reference, heading_error, yaw):
        heading_limit = JUMP_RELEASE_YAW
        drift_limit = JUMP_RELEASE_YAW
        if abs(heading_error)>heading_limit+1e-12:
            return False
        if self.crouch_yaw is None:
            return max(measured)<=sim.L_SQUAT+1e-12
        return (max(reference)<=sim.L_SQUAT+1e-8 and max(measured)<=sim.L_SQUAT+.001
                and abs(wrapped_angle(yaw-self.crouch_yaw))<=drift_limit+1e-12)
