"""Actual official-field navigation with the existing six-motor VMC/LQR and sensor observer."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import fcntl
import hashlib
import json
import shutil
import signal
import sys
import time
import traceback
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from wheelleg_warp.autonomy import ground_skill_bridge as ground
from wheelleg_warp.autonomy.known_field_jump import KnownFieldJump, JUMP_RELEASE_YAW, TASK_CRUISE_M_S, rolling_takeoff_targets
from wheelleg_warp.autonomy.jump_height_mode import HeightCalibration, HeightRequest, HeightSample
from wheelleg_warp.autonomy.terrain_entry import FEATURES as terrain_entry_fields, MappedTerrainEntries
from wheelleg_warp.autonomy.finite_tread_support import FiniteTreadSupport
from wheelleg_warp.autonomy.precontact_jump import LandingAxisOutOfRange
from wheelleg_warp.autonomy.sensor_jump_control import RangeSupportTimeout
from wheelleg_warp.autonomy.rolling_scan_observer import RollingScanObserver
from wheelleg_warp.autonomy.known_field_lidar_map import KnownFieldLidarMap
from wheelleg_warp.autonomy.spatial_hop import HopParameters
from wheelleg_warp.autonomy import classic_runtime as base
from wheelleg_warp.autonomy.leg_coordination import CoordinatedGround
from wheelleg_warp.autonomy.drive_steering import ProjectedSteering, MOVING_TURN_MIN_RAD_S, moving_turn_request
from .build_collision_world import ROOT, load_robot_world
from .ground_connector import clear_segment, connector_grid, flat_cruise_grid, ground_connector, passed_connector_corner
from .goal_planner import GOAL_NAV, SHELF, plan_to_goal
from . import underpass
from .shelf_connector import ConnectorTracker, MIN_DESCENT_SPEED_M_S, shelf_corridor, shelf_crossing_metrics
from .forward_braking import measure_braking, wave_exit_brake
from .platform_jump import plan_platform, platform_geometry
from .threshold_jump import plan_threshold, threshold_geometry
from .fly_ramp_geometry import fly_ramp_geometry, plan_fly_ramp
from wheelleg_warp.autonomy.ground_posture import TerrainFollowingReference
from wheelleg_warp.results.multiskill_execution.round219_moving_observation_20261102.posture import SmoothPostureBridge


THRESHOLD = 'highland_low_threshold_navigation'
UNDULATING = 'undulating_road_navigation'
GROUND_TASKS = ('fortress_navigation', 'highland23_navigation', 'central_highland_navigation',
                UNDULATING, THRESHOLD)
GROUND_SEQUENCE = 'fortress_to_highland23_navigation'
FLY_RAMP = 'official_fly_ramp_navigation'
PLATFORM = 'raised_road_platform_navigation'
MANUAL = 'manual_flat_jump'
FLY_UNDERPASS = 'fly_ramp_to_underpass_navigation'
UNDERPASS = 'road_underpass_navigation'
UNDERPASS_SEQUENCE = 'central_highland_to_underpass_navigation'
THRESHOLD_SEQUENCE = 'central_highland_to_threshold_navigation'
PLATFORM_SEQUENCE = 'platform_to_highland_to_underpass_navigation'
WAVE_SEQUENCE = 'fortress_to_highland_to_undulating_navigation'
TWO_JUMP_SEQUENCE = 'platform_to_highland_to_threshold_navigation'
FULL_FIELD = 'official_full_field_navigation'
SEQUENCES = {
    GROUND_SEQUENCE: ('fortress_navigation', 'highland23_navigation'),
    UNDERPASS_SEQUENCE: ('central_highland_navigation', UNDERPASS),
    FLY_UNDERPASS: (FLY_RAMP, UNDERPASS),
    THRESHOLD_SEQUENCE: ('central_highland_navigation', THRESHOLD),
    PLATFORM_SEQUENCE: (PLATFORM, 'central_highland_navigation', UNDERPASS),
    WAVE_SEQUENCE: ('fortress_navigation', 'highland23_navigation', UNDULATING),
    TWO_JUMP_SEQUENCE: (PLATFORM, 'central_highland_navigation', THRESHOLD),
    FULL_FIELD: (FLY_RAMP, UNDERPASS, UNDULATING, 'fortress_navigation', 'highland23_navigation',
                 PLATFORM, 'central_highland_navigation', THRESHOLD),
}
SECTION_KINDS = {'fortress_navigation': 'slope', 'highland23_navigation': 'slope',
                 'central_highland_navigation': 'slope', UNDERPASS: 'underpass', UNDULATING: 'wave',
                 THRESHOLD: 'threshold', FLY_RAMP: 'fly_ramp', PLATFORM: 'platform'}
MAX_NONWHEEL_PENETRATION_M = .001
JOINT_SOFTWARE_TOLERANCE_DEG = 2.
GROUND_TURN_RATE = 1.2
FLAT_CRUISE_M_S = 1.35
GOAL_CAPTURE_M = .115
GOAL_SETTLE_RADIUS_M = .12
WAVE_SECTION_TIMEOUT_S = 25.


@dataclass
class WaveSectionClock:
    started_s: float | None = None
    finished_s: float | None = None

    def expired(self, stamp, *, entered, finished):
        if self.started_s is None and entered:
            self.started_s = stamp
        if self.started_s is None or self.finished_s is not None:
            return False
        if stamp - self.started_s > WAVE_SECTION_TIMEOUT_S + 1e-9:
            return True
        if finished:
            self.finished_s = stamp
        return False


def place_navigation_start(model, data, wheels, terrain, task, translation):
    points = np.asarray(task['waypoints_cad_xy_m']) + np.asarray(translation)[:2]
    xy = points[0]
    direction = points[1]-points[0]
    yaw = float(np.arctan2(direction[1], direction[0]))
    yaw += np.deg2rad(task.get('start_yaw_offset_deg', 0.))
    if 'start_surface_part_id' in task:
        hit = terrain.raycast([*xy, translation[2]], [0., 0., -1.])
        if hit['part_id'] != task['start_surface_part_id']:
            raise ValueError('Exposed start surface differs from the declared CAD part')
        height = float(hit['point_world_m'][2])
    else:
        column = terrain.query(xy, 0.)
        floor = (column['surface_part_ids'] == 6) & (column['surface_normals_world'][:, 2] > .1)
        support = terrain.terrain_at(xy, float(column['surface_heights_m'][floor].max()), 0.)
        height = support['support_height_m']
    if height is None:
        raise ValueError('No exposed CAD support at the declared task start')
    data.qpos[:2] = xy
    data.qpos[3:7] = Rotation.from_euler('z', yaw).as_quat()[[3, 0, 1, 2]]
    mujoco.mj_forward(model, data)
    clearances = []
    for geom in wheels:
        centre = data.geom_xpos[geom]
        hit = terrain.support_at([*centre[:2], height])
        if not hit['valid']:
            raise ValueError('Declared start has no support beneath both wheels')
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        rotation = data.geom_xmat[geom].reshape(3, 3)
        normal = hit['normal_world'].copy()
        if normal[2] < 0:
            normal *= -1
        extent = np.min(model.mesh_vert[start:start+count] @ (rotation.T @ normal))
        clearances.append((normal @ (centre-hit['point_world_m'])+extent)/normal[2])
    data.qpos[2] -= min(clearances)
    mujoco.mj_forward(model, data)
    return dict(position_world_m=data.qpos[:3].tolist(), yaw_rad=yaw,
                support_height_m=float(height), source='declared CAD start and fixed nominal robot geometry',
                runtime_pose_reset=False)


def initialize(task=None):
    low_route = bool(task and (task['id']==UNDERPASS or UNDERPASS in task.get('sections', ())))
    low_sensor = bool(task and task.get('sensor_package', 'low_front' if low_route else 'original') == 'low_front')
    model, data, configuration = load_robot_world(low_sensor=low_sensor,
        wave_friction=task.get('wave_friction', .8) if task else .8)
    registration = json.loads((ROOT / 'world_registration.json').read_text())
    terrain = KnownFieldLidarMap.official(world_translation_m=registration['cad_to_simulation_translation_m'])
    spec = base.tyre_design.build_spec('flat')
    if low_sensor:
        underpass.fit_sensor(spec)
        model.site_pos[model.site('front_lidar').id] = spec.site('front_lidar').pos
    nominal = spec.compile()
    for side in ('L', 'R'):
        base.place_leg(model, data, side, 0., .15)
    mujoco.mj_forward(model, data)
    wheels = np.array([model.geom('wheel_collide_' + s).id for s in ('L', 'R')])
    data.qpos[2] -= min(base.wheel_geometry.lower_height(model, data, g) for g in wheels)
    mujoco.mj_forward(model, data)
    initial_pose = None
    if task is not None and task.get('start_task', task['id']) != 'fortress_navigation':
        initial_pose = place_navigation_start(model, data, wheels, terrain, task,
                                             registration['cad_to_simulation_translation_m'])
        registration['declared_initial_pose'] = initial_pose
    robot_names = (*base.GEOMS, underpass.HOUSING) if low_sensor else base.GEOMS
    robot_geoms = {model.geom(name).id for name in robot_names}
    for contact in data.contact:
        for owned, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
            if (owned in robot_geoms and owned not in wheels and other not in robot_geoms
                    and contact.dist < -MAX_NONWHEEL_PENETRATION_M):
                raise ValueError(f'Initial body overlap: {model.geom(owned).name} / '
                                 f'{base.environment_contact_name(model, base.environment_contact_id(contact, 1 if owned==contact.geom1 else 0))}, '
                                 f'depth={-contact.dist:.6f}m')
    design_file = base.CALIBRATION/'official_crouch_design.npz'
    design = base.skill_initialization.load_design(design_file)
    state = base.sim.make_state(model, hardware=True, six_state=True, design=design)
    state.L_cur = state.L_prev = .15
    state.ground_posture = None
    gains = base.read(base.CALIBRATION / 'leg_coordination.json')
    state.lqr6 = CoordinatedGround(model, design, stiffness=gains['stiffness_Nm_rad'],
                                   damping=gains['damping_Nm_s_rad'])
    ProjectedSteering(state)
    domain = 'ground'
    if task and task.get('start_task', task['id']) == FLY_RAMP:
        domain = 'gap'
    elif task and task.get('start_task', task['id']) == PLATFORM:
        domain = 'top'
    executor = KnownFieldJump(model, nominal, HopParameters(.44, 1.8),
                              known_horizontal_reference_m=0. if initial_pose is None else initial_pose['support_height_m'],
                              global_map=terrain,
                              landing_domain=domain)
    if low_sensor:
        mount = model.site_pos[model.site('front_lidar').id].copy()
        executor.observer.mount = mount.copy()
        executor.terrain_geometry.mount = mount.copy()
        registration['lidar_packaging_candidate'] = dict(aperture_chassis_m=mount.tolist(),
            housing_centre_chassis_m=list(underpass.HOUSING_CENTRE),
            housing_half_size_m=list(underpass.HALF_SIZE), mass_in_chassis_budget=True,
            measured_hardware_dimensions=False, design_sha256=hashlib.sha256(design_file.read_bytes()).hexdigest())
    if task is not None and (domain in ('gap','top') or task['id'] in (THRESHOLD, THRESHOLD_SEQUENCE, MANUAL)
                             or task['id']==GOAL_NAV):
        executor._ground = SmoothPostureBridge(development_postures=True)
    if low_route:
        executor.bridge._reference = underpass.CrouchReference()
    elif task and task['id']==GOAL_NAV:
        executor.bridge._reference = underpass.MappedGroundReference()
    if task is not None:
        executor.bridge.yaw_limit_rad_s = GROUND_TURN_RATE
        executor.bridge.forward_limit_m_s = .75
    wave_route = bool(task and (task['id']==UNDULATING or UNDULATING in task.get('sections', ())))
    if task is not None:
        rolling_height = wave_route or domain=='top' or task['id'] in (THRESHOLD, THRESHOLD_SEQUENCE, MANUAL,GOAL_NAV)
        observer = RollingScanObserver(nominal, terrain, rolling_height=rolling_height)
        observer.mount = executor.observer.mount.copy()
        observer.reference_surfaces = executor.support_map
        executor.observer = observer
    if wave_route:
        from wheelleg_warp.autonomy.known_field_support import UndulatingWheelSupport
        executor.support_map = UndulatingWheelSupport(terrain, executor.observer)
        executor.observer.reference_surfaces = executor.support_map
        executor.bridge._reference = underpass.FieldPostureReference() if low_route or task['id']==GOAL_NAV else TerrainFollowingReference()
        executor.bridge.forward_limit_m_s = .90
    if initial_pose is not None:
        executor.observer.position = np.asarray(initial_pose['position_world_m'])
        executor.observer.rotation = Rotation.from_euler('z', initial_pose['yaw_rad'])
        state.xy_stop = executor.observer.position[:2].copy()
        state.yaw_target = initial_pose['yaw_rad']
    if task and task.get('cuda_lidar'):
        from .cuda_lidar import CudaFieldSectors
        executor.stream = CudaFieldSectors(nominal, terrain.world_translation, pattern=executor.stream.pattern)
    state.lqr6.frame_owner = executor
    state.leg_coordination_enabled = False
    state.windowed_forward_runup = False
    meta = SimpleNamespace(wheels=wheels, robot=np.array([model.geom(n).id for n in robot_names]),
        limited=np.flatnonzero(model.jnt_limited), motors=model.jnt_dofadr[model.actuator_trnid[:, 0]],
        threshold=None, height=0.)
    assert model.nu == 6 and model.opt.timestep == .0005
    return model, data, state, executor, meta, registration, configuration


def valley_distance(samples, stations, direction, radius):
    """Intersection of the falling and rising CAD faces offset to axle height."""
    heights = np.array([hit['point_world_m'][2] for hit in samples])
    bottom = int(heights.argmin())
    if bottom == 0 or bottom == len(samples)-1:
        return np.nan
    pair = np.array([bottom-1, bottom+1])
    normals = np.array([samples[i]['normal_world'] for i in pair])
    if np.any(np.abs(normals[:, 2]) < .1):
        return np.nan
    grades = -(normals[:, :2] @ direction) / normals[:, 2]
    if not grades[0] < 0 < grades[1]:
        return np.nan
    intercepts = heights[pair] - grades*stations[pair] + radius*np.hypot(1., grades)
    return (intercepts[0]-intercepts[1])/(grades[1]-grades[0])


def uphill_preview_floor(previous, axle_xy, axle_speeds, raw_xy, direction, support):
    """Preserve each advancing uphill tyre's last preview station along the route."""
    if previous is None:
        return np.zeros(2)
    last_axles, last_preview = previous
    normals = support['normal']
    rising = support['static_prior'] & (-(normals[:, :2] @ direction) > .1*normals[:, 2])
    advancing = ((axle_xy-last_axles) @ direction > 0.) & (axle_speeds[:, :2] @ direction > 0.)
    retreat = (last_preview-raw_xy) @ direction
    return np.where(rising & advancing, np.maximum(retreat, 0.), 0.)


def mapped_roughness_posture(executor, state, goal, stamp, base_leg_m=.235, *, preview_floor=True, on_bumps=False):
    position = executor.estimate['position_world'][:2]
    direction = goal-position
    if np.linalg.norm(direction) < .04:
        return .15, dict(source='official_CAD_prior', reason='route_endpoint_restore')
    direction /= np.linalg.norm(direction)
    valid = executor.observed_support['valid']
    reference = float(np.mean(executor.observed_support['height_m'][valid])) if valid.any() else executor.reference_z
    current = state.ground_posture.target_lengths_m
    preview = {}
    if not on_bumps:
        # The long profile identifies the approach. Once on CAD153, use the local tyre/valley profiles.
        distances = np.linspace(0., 1.2, 13)
        profile = [executor.global_map.terrain_at(position+s*direction, reference, stamp)['support_height_m']
                   for s in distances]
        if any(height is None for height in profile):
            return current, dict(source='official_CAD_prior', reason='incomplete_support_profile')
        heights = np.asarray(profile)
        detrended = heights-np.polyval(np.polyfit(distances, heights, 1), distances)
        roughness = float(np.ptp(detrended))
        if roughness < (.025 if current.max() > .15 else .04):
            return .15, dict(source='official_CAD_prior', detrended_height_range_m=roughness)
        preview = dict(lookahead_m=1.2, profile_height_m=profile, detrended_height_range_m=roughness)
    centres, axle_speeds, *_ = executor.observer.wheel_state(
        executor.estimate, executor.estimate['position_world'], executor.estimate['velocity_world'])
    # Project each rigid wheel's lower arc on the tread ahead of its estimated axle.
    radius = base.tyre_design.RADIUS
    offsets = np.linspace(-radius, radius, 7)
    arc = np.sqrt(np.maximum(0., radius**2-offsets**2))-radius
    body_speed = np.clip(executor.estimate['velocity_world'][:2]@direction, 0., .90)
    # After a valley impact an axle can stall or roll back while the body continues forward.
    preview_offsets = .06*np.clip(axle_speeds[:,:2]@direction, -.90, body_speed)
    # A wheel tracking a crest needs a normal acceleration v²/R. Leave half of
    # gravity available for support, and slow before entering each curved section.
    cursor = centres.mean(axis=0)[:2]
    stations = np.linspace(0., .24, 13)
    ahead = [executor.global_map.raycast([*(cursor+d*direction), reference+.16], [0.,0.,-1.])
             for d in stations]
    cruise = .4
    if all(hit['valid'] for hit in ahead):
        elevation = np.array([hit['point_world_m'][2] for hit in ahead])
        spacing = stations[1]
        gradient = (elevation[2:]-elevation[:-2])/(2*spacing)
        curvature = -np.diff(elevation,2)/(spacing**2*(1+gradient**2)**1.5)
        peak = max(0., float(curvature.max()))
        cruise = min(.9, float(np.sqrt(.5*9.81*(radius+1/peak)))) if peak>0 else .9
        # A full wave contains a steep descent into the next rising face. Keep
        # the required leg velocity v*dz/ds within the running posture controller's range.
        steepest = np.max(np.abs(np.diff(elevation)))/spacing
        if steepest > 0.:
            cruise = min(cruise, TerrainFollowingReference.maximum_radial_rate_m_s/steepest)
    lengths = []
    wheel_heights = []
    valley_offsets = np.linspace(-.12, .12, 13)
    distances_to_valley = []
    valley_elevations = []
    raw_xy = centres[:, :2] + preview_offsets[:, None]*direction
    previous = getattr(state, 'wave_posture_preview', None) if preview_floor and getattr(state, 'rolling_uneven_surface', False) else None
    floor = uphill_preview_floor(previous, centres[:, :2], axle_speeds, raw_xy, direction, executor.observed_support)
    posture_xy = raw_xy + floor[:, None]*direction

    def valley_profile(xy):
        return [executor.global_map.raycast([*(xy+d*direction), reference+.16], [0., 0., -1.])
                for d in valley_offsets]

    for side, xy in enumerate(posture_xy):
        samples = [executor.global_map.raycast([*(xy+d*direction), reference+.16], [0., 0., -1.])
                   for d in offsets]
        if not all(hit['valid'] for hit in samples):
            return current, dict(source='official_CAD_prior', reason='incomplete_wheel_profile')
        support = max(hit['point_world_m'][2]+correction for hit, correction in zip(samples, arc))
        # One full crest-to-crest interval keeps the valley datum on this wheel track.
        valley_samples = valley_profile(xy)
        if not all(hit['valid'] for hit in valley_samples):
            return current, dict(source='official_CAD_prior', reason='incomplete_valley_profile')
        # Arrival prediction still uses the velocity-based preview.
        arrival_samples = valley_profile(raw_xy[side]) if floor[side] > 0. else valley_samples
        if not all(hit['valid'] for hit in arrival_samples):
            return current, dict(source='official_CAD_prior', reason='incomplete_valley_profile')
        distances_to_valley.append(valley_distance(arrival_samples, valley_offsets+preview_offsets[side], direction, radius))
        valley = min(hit['point_world_m'][2] for hit in valley_samples)
        valley_elevations.append(valley)
        lengths.append(float(np.clip(base_leg_m-(support-valley), .15, base_leg_m)))
        wheel_heights.append(float(support))
    distances_to_valley = np.array(distances_to_valley)
    speed = axle_speeds[:, :2] @ direction
    eta = np.divide(distances_to_valley, speed, out=np.full(2, np.nan), where=speed>0)
    # Only arm on approach; preserve arrival order after impact slows the first axle.
    if np.all(eta > 0) and max(eta) <= .06 and eta[0] != eta[1] and eta.argmin() == distances_to_valley.argmin():
        lead = int(eta.argmin())
        point = centres[lead, :2]+distances_to_valley[lead]*direction
        state.wave_valley = (lead, stamp+eta[lead], point, direction.copy())
    state.wave_posture_preview = (centres[:, :2].copy(), posture_xy)
    state.wave_hip_datum = np.array(valley_elevations) + base_leg_m + radius
    state.wave_route_direction = direction.copy()
    mean = np.mean(lengths)
    lengths = np.clip(lengths, mean-.025, mean+.025)
    return lengths, dict(source='official_CAD_prior', **preview, wheel_preview_height_m=wheel_heights,
                         uphill_preview_floor_m=floor.tolist(), valley_arrival_eta_s=[float(x) if np.isfinite(x) else None for x in eta],
                         target_leg_lengths_m=lengths.tolist(), rolling_speed_m_s=cruise, dedicated_observation_action=False)


def rule_entry_guidance(upcoming, preview, goal, position):
    """Rule baseline only. Keep the turn inside the waypoint capture radius."""
    if upcoming is None or preview[3] >= 1.2:
        return None, None
    section, _, direction, after_target = upcoming
    # At a bend still follow the connector until its last waypoint(s).
    if after_target > .10:
        return section, None
    incoming = goal-position
    distance = np.linalg.norm(incoming)
    if distance < 1e-8 or incoming @ direction < -.5*distance:
        return section, None
    # Aim slightly into the outgoing segment. Its lateral offset is at most 8 cm.
    extension = min(.08, .5*distance) * max(0., 1.-preview[3]/1.2)
    return section, direction*extension


def uphill_cruise(cruise, previous, support, direction, limit):
    normals = support['normal']
    if support['valid'].all() and np.all(-(normals[:,:2] @ direction) > .03*normals[:,2]):
        return max(cruise, min(limit, max(TASK_CRUISE_M_S, previous)))
    return cruise


def mapped_ground_lengths(support, reference, base_length=.15):
    """Keep the platform level using mapped support, retaining normal roll-feedback travel."""
    if not support['valid'].all():
        return reference.target_lengths_m
    heights=support['height_m']
    offset=heights.mean()-heights
    span=float(np.ptp(offset))
    if span>reference.maximum_difference_m:
        offset*=reference.maximum_difference_m/span
    # The normal 150 mm short leg leaves the existing 35 mm roll-feedback reserve.
    minimum=max(base_length,reference.minimum_length_m)
    mean=max(base_length,minimum-float(offset.min()))
    mean=min(mean,.30-float(offset.max()))
    return np.clip(mean+offset,reference.minimum_length_m,.30)


def rolling_segment_aim(grid, position, previous, goal):
    """Correct lateral drift toward the checked segment, keeping corner braking separate."""
    segment=goal-previous
    length=float(np.linalg.norm(segment))
    if length<.8 or np.linalg.norm(goal-position)<=.8:
        return None
    axis=segment/length
    station=float((position-previous)@axis)
    target=previous+min(length,max(0.,station)+.8)*axis
    if (target-position)@axis<=0.:
        return None
    return target if clear_segment(grid,position,target) else None


def rolling_corner_lookahead(grid, position, corner, following, *, lead_m=.08):
    outgoing = following-corner
    length = np.linalg.norm(outgoing)
    distance = np.linalg.norm(corner-position)
    if distance >= .75 or length == 0. or distance == 0.:
        return None
    direction = outgoing / length
    if (corner-position) @ direction < -.5*distance:
        return None
    # Begin the turn early only when the complete shortcut clears the CAD footprint.
    offset = min(lead_m, length, .75-distance)*direction
    return offset if clear_segment(grid, position, corner+offset) else None


def wave_entry_guidance(position, entry, axis):
    # Lead into the lane so lateral correction and posture preparation can overlap.
    along = (position-entry) @ axis
    return (max(0., along)+.30)*axis


def wave_heading_ready(waypoint, entry_index, end, position, entry, axis, heading):
    lateral = abs((position-entry) @ np.array([-axis[1],axis[0]]))
    return entry_index < waypoint < end and lateral <= .03 and heading @ axis >= np.cos(np.deg2rad(5.))


def resume_landing_route(goals, waypoint, end, position, plan):
    """Retire crossed approach points only after the jump hands back ground control."""
    geometry = plan['geometry']
    axis = np.asarray(geometry['approach_direction_world'][:2])
    offset = position - geometry['front_position_world_m'][:2]
    lateral = offset @ np.array([-axis[1], axis[0]])
    if 'front_lateral_span_m' in geometry:
        lo, hi = geometry['front_lateral_span_m']
        if not lo <= lateral <= hi:
            return waypoint
    # Sampled wheel tracks are not road boundaries after a completed landing.
    landing = np.mean(plan['landing_wheels_world_m'], axis=0)[:2]
    if (position-landing) @ axis < 0.:
        return waypoint
    while waypoint < end and (position-goals[waypoint]) @ axis >= 0.:
        waypoint += 1
    return waypoint


def advance_waypoints(goals, waypoint, position, auxiliary, grid, corner_passes, stamp, *, rolling_capture_m=.30):
    """Consume consecutive captured points before choosing a motion command."""
    while waypoint < len(goals)-1:
        distance = np.linalg.norm(position-goals[waypoint])
        if (waypoint == len(goals)-2 and grid is not None
                and np.linalg.norm(goals[-1]-goals[waypoint]) < GOAL_SETTLE_RADIUS_M
                and np.linalg.norm(position-goals[-1]) < GOAL_CAPTURE_M
                and clear_segment(grid, position, goals[-1])):
            corner_passes.append(dict(waypoint=waypoint, time_s=stamp, distance_m=float(distance),
                                      estimated_xy_m=position.tolist()))
            waypoint += 1
            continue
        if distance >= .10:
            rolling_reached = (distance < rolling_capture_m and grid is not None
                               and clear_segment(grid, position, goals[waypoint+1]))
            joined_entry = (waypoint > 0 and auxiliary[waypoint-1] and not auxiliary[waypoint]
                            and np.linalg.norm(goals[waypoint]-goals[waypoint-1]) < .10
                            and distance < .12 and clear_segment(grid, position, goals[waypoint+1]))
            if not (rolling_reached or joined_entry) and not (auxiliary[waypoint] and passed_connector_corner(
                    grid, position, goals[waypoint-1], goals[waypoint], goals[waypoint+1])):
                break
            corner_passes.append(dict(waypoint=waypoint, time_s=stamp, distance_m=float(distance),
                                      estimated_xy_m=position.tolist()))
        waypoint += 1
    return waypoint


def capture_terminal_goal(distance, captured, *, terminal_ground):
    """Use the wider physical goal region only after capturing the real endpoint."""
    return terminal_ground and distance < (GOAL_SETTLE_RADIUS_M if captured else GOAL_CAPTURE_M)


def wave_surface_ids(model, parts=(153, 181)):
    found = set()
    for part in parts:
        flex = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_FLEX,f'field_cad_{part:05d}_fixed_surface')
        geom = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'field_cad_{part:05d}_gpu_heightfield')
        if flex >= 0:
            found.add(-1-flex)
        if geom >= 0:
            found.add(geom)
    return found


def tunnel_crouch_available(tunnel_state, approaching, section_ahead, current_section):
    return bool(tunnel_state and not tunnel_state['cleared'] and tunnel_state['front_remaining_m'] <= 1.2
                and (tunnel_state['available'] or (approaching and UNDERPASS in (section_ahead,current_section))))


def navigate(executor, state, goal, started, stamp, following_goal=None, leg_length=.15, cruise_m_s=TASK_CRUISE_M_S,
             entry_lookahead=None, *, turn_grid=None, wave_surface=False, sampler=None, terminal_stop=False,
             connector_cap=None, connector_floor=0., path_aim=None):
    estimate = executor.estimate
    if not started and executor.contact_estimate['contact'].all():
        started = True
    state.leg_coordination_enabled = started
    position = estimate['position_world'][:2]
    delta = goal - position
    distance = float(np.linalg.norm(delta))
    yaw = float(np.arctan2(estimate['pose_world'][1, 0], estimate['pose_world'][0, 0]))
    aim = delta if entry_lookahead is None else delta + entry_lookahead
    if entry_lookahead is None and path_aim is not None:
        aim = path_aim-position
    at_intermediate = following_goal is not None and distance <= .04 and connector_cap is None
    if at_intermediate:
        aim = following_goal-position
    bearing = np.arctan2(aim[1], aim[0]) - yaw
    angle = float(np.arctan2(np.sin(bearing), np.cos(bearing)))
    through_waypoint = False
    remaining = distance
    if at_intermediate:
        through_waypoint = True
        remaining = float(np.linalg.norm(aim))
    elif following_goal is not None and distance > 0.:
        segment = following_goal-goal
        length = float(np.linalg.norm(segment))
        through_waypoint = bool(length > 0. and delta@segment/(distance*length) > np.cos(np.deg2rad(15.)))
        if through_waypoint:
            remaining += length
    if entry_lookahead is not None and following_goal is not None:
        through_waypoint = True
        remaining = max(remaining, distance + np.linalg.norm(entry_lookahead))
    if not wave_surface and cruise_m_s >= TASK_CRUISE_M_S:
        # Brake for the next turn or stop according to distance rather than crawling
        # through the last 1.5 m of every open straight.
        approach_speed = min(cruise_m_s, np.sqrt(.12**2 + 2.*1.5*max(0., remaining-.15)), 2.*remaining)
    else:
        approach_speed = min(cruise_m_s, .8 * remaining)
    tight_bend=False
    if following_goal is not None and not through_waypoint and distance > 0. and length > 0.:
        # Brake toward the rolling speed of the outgoing bend at capture, not toward a stop.
        bend_cos = float(np.clip(delta @ segment / (distance * length), -1., 1.))
        tight_bend=bend_cos<.35
        bend_rate = min(2.*np.arccos(bend_cos), executor.bridge.yaw_limit_rad_s)
        exit_speed = min(cruise_m_s, .06*bend_rate/max(1.-bend_cos, 1e-9))
        brake_decel=.55 if tight_bend else 1.5
        approach_speed = min(cruise_m_s, np.sqrt(exit_speed**2 + 2.*brake_decel*max(0., distance-.10)))
    speed = approach_speed * max(0., np.cos(angle)) ** 2
    yaw_limit = executor.bridge.yaw_limit_rad_s
    turn = float(np.clip(2 * angle, -yaw_limit, yaw_limit))
    # Limit lateral travel during alignment; shallow turns can continue rolling.
    if abs(angle) >= np.pi/2:
        speed = 0.
    elif abs(angle) > np.deg2rad(15.):
        arc_limit = .06 * abs(turn) / (1.-np.cos(angle))
        speed = min(speed, arc_limit)
        if turn_grid is not None and following_goal is not None:
            candidate = min(approach_speed*np.cos(angle), .15*abs(turn)/(1.-np.cos(angle)))
            if candidate > speed:
                # The larger rolling arc must clear the same footprint-expanded CAD grid.
                radius = candidate/turn
                headings = yaw + np.linspace(0., angle, 1+int(np.ceil(abs(radius*angle)/turn_grid[1])))
                points = position + radius*np.column_stack((np.sin(headings)-np.sin(yaw), np.cos(yaw)-np.cos(headings)))
                if all(clear_segment(turn_grid, a, b) for a,b in zip(points, points[1:])):
                    speed = candidate
    if following_goal is None and distance < .15:
        forward = np.cos(yaw) * delta[0] + np.sin(yaw) * delta[1]
        lateral = -np.sin(yaw) * delta[0] + np.cos(yaw) * delta[1]
        if forward > 0. and abs(angle) <= np.deg2rad(15.) and not wave_surface:
            speed = min(cruise_m_s, .24)
        else:
            speed = min(speed, float(np.clip(.8 * forward, 0., .08)))
        if forward > 0. and abs(angle) <= np.deg2rad(15.):
            turn = float(np.clip(-.8 * lateral / .075, -yaw_limit, yaw_limit))
    if following_goal is None and distance < .25 and abs(angle) > np.deg2rad(30.):
        # The measured chassis origin is about 75 mm behind the axle. A pivot
        # can place it on the goal even when steering towards the goal orbits it.
        axle_offset = .075
        from_goal = axle_offset*np.array([np.cos(yaw), np.sin(yaw)]) - delta
        if abs(np.linalg.norm(from_goal)-axle_offset) < .04:
            pivot_error = np.arctan2(from_goal[1], from_goal[0]) - yaw
            turn = float(np.clip(2*np.arctan2(np.sin(pivot_error), np.cos(pivot_error)), -yaw_limit, yaw_limit))
        speed = 0.
    arrived = following_goal is None and (distance < GOAL_CAPTURE_M or terminal_stop)
    if connector_cap is not None and not arrived:
        speed=max(connector_floor,min(connector_cap,cruise_m_s)*max(0.,np.cos(angle))**2)
    if sampler is not None:
        cruise_floor = (not wave_surface and approach_speed >= TASK_CRUISE_M_S-1e-9
                        and abs(angle) <= np.deg2rad(5.)
                        and (following_goal is not None or distance >= .8))
        cap = float(executor.bridge.forward_limit_m_s)
        if getattr(sampler,'tracker_owned',False):
            if connector_cap is not None:
                cap = min(cap,connector_cap)
            if abs(angle)>np.deg2rad(15.) or following_goal is None or (not through_waypoint and (distance<.35 or tight_bend)):
                cap = min(cap,speed)
            if arrived or not started:
                cap = 0.
            floor = min(cap, 1.05 if cruise_m_s >= 1.05 else TASK_CRUISE_M_S) if cruise_floor else 0.
            if not wave_surface and (following_goal is not None or distance >= .8):
                # The tracker already slowed for geometry; do not sample a second near-zero pace.
                floor = max(floor, min(cap, .90*speed))
            speed,turn = sampler.motion(speed,turn,cap,float(yaw_limit),
                speed_floor=min(cap,max(floor,connector_floor)))
        elif getattr(sampler,'policy_led',False):
            speed,turn = sampler.motion(speed,turn,cap,float(yaw_limit),
                speed_floor=TASK_CRUISE_M_S if cruise_floor and cap>TASK_CRUISE_M_S else 0.)
        else:
            speed,turn = sampler.motion(speed,turn,cap,float(yaw_limit))
        if cruise_floor and not getattr(sampler,'tracker_owned',False):
            speed = max(TASK_CRUISE_M_S, speed)
    turn = moving_turn_request(turn, angle, speed, yaw_limit)
    if not started or arrived:
        speed = turn = 0.
    supported = executor.contact_estimate['contact'].all()
    if supported:
        state.navigation_support_loss_since = None
    elif getattr(state, 'navigation_support_loss_since', None) is None:
        state.navigation_support_loss_since = stamp
    loss_age = 0. if supported else stamp-state.navigation_support_loss_since
    hold_seconds = .15 if not getattr(executor,'rolling_drop',False) else .15+np.sqrt(2.*.20/9.81)
    held = bool(started and not arrived and not supported and loss_age < hold_seconds)
    if not supported:
        leg_length = state.ground_posture.target_lengths_m
        if not held:
            speed = turn = 0.
    executor.immediate_navigation_stop = not started or arrived or (not supported and not held)
    left, right = np.broadcast_to(leg_length, (2,))
    if arrived:
        left, right = state.ground_posture.target_lengths_m
    elif speed == 0.:
        left, right = np.minimum([left, right], state.ground_posture.target_lengths_m)
    if held:
        # Keep the accepted reference; the unchanged low-level loop still sees contact loss.
        # Republishing zero here repeatedly triggered the forward-leg braking controller.
        speed, turn = float(state.cmd_vel), float(state.cmd_turn)
        if speed < 0.:
            held = False
            speed = turn = 0.
    if not held:
        event = executor.bridge.request(ground.rolling_request(speed=float(speed), yaw=turn,
                                                               left=left, right=right), stamp)
        if not (event.get('accepted') or event.get('continued')):
            raise RuntimeError('Ground navigation request rejected: ' + str(event))
    if sampler is not None:
        sampler.rows[-1].update(accepted=bool(not held and event.get('accepted')),
                                continued=bool(not held and event.get('continued')), held=held,
                                admitted_speed_m_s=float(speed), admitted_yaw_rad_s=float(turn),
                                support_override=not bool(supported), endpoint_stop=arrived,
                                admitted_leg_lengths_m=[float(left), float(right)])
    return started, dict(time_s=stamp, goal_xy_m=goal.tolist(), distance_m=distance,
                         speed_m_s=float(speed), turn_rad_s=turn, started=started,
                         estimated_xy_m=position.tolist(), heading_error_rad=angle,
                         public_contact=executor.contact_estimate['contact'].tolist(),
                         accepted_reference_held_for_support=held, support_loss_duration_s=float(loss_age),
                         continuous_waypoint=through_waypoint,
                         target_leg_length_m=float((left+right)/2), target_leg_lengths_m=[float(left), float(right)],
                         dedicated_observation_action=False)


def reached_route(positions, timestamps, goals):
    """Check required waypoints in causal order against the recorded physical trace."""
    first = 0
    visits = []
    for goal in goals:
        offsets = np.linalg.norm(positions[first:]-goal, axis=1)
        inside = np.flatnonzero(offsets < .12)
        if not len(inside):
            break
        first += int(inside[0])
        visits.append(dict(time_s=float(timestamps[first]), error_m=float(offsets[inside[0]])))
        first += 1
    return visits


def assess_fly_ramp_crossing(a, duration, ramp, fly_motion):
    forward = np.asarray(ramp['approach_direction_world'])[:2]
    crest = np.asarray(ramp['tracks'][1]['crest_world_m'])[:2]
    bank = np.asarray(ramp['tracks'][1]['bank_world_m'])[:2]
    progress = (a['wheel_center'][:, :, :2]-crest) @ forward
    span = (bank-crest) @ forward
    loaded = (a['wheel_normal_magnitude']>1.).any(axis=1) | (a['nonwheel_normal_force']>1.)
    landed = fly_motion & (progress.min(axis=1)>span) & (a['wheel_normal_magnitude']>1.).all(axis=1)
    end = int(np.argmax(landed))+1 if landed.any() else len(progress)
    margin = base.tyre_design.RADIUS
    in_span = fly_motion[:end] & (progress[:end].min(axis=1)>margin) & (progress[:end].max(axis=1)<span-margin)
    crossing_load = loaded[:end][in_span]
    return dict(fly_ramp_verified=bool(progress[0].max()<0 and landed.any() and in_span.any() and not crossing_load.any()),
                fly_ramp_central_span_time_s=float(duration[:end][in_span].sum()),
                fly_ramp_loaded_central_time_s=float(duration[:end][in_span & loaded[:end]].sum()),
                fly_ramp_phases=sorted(set(a['phase'][:end][fly_motion[:end]])))


def scored_nonwheel_peak(contacts, wheels, diagnostic_rows):
    return max(0., -min((depth for event in contacts if not diagnostic_rows[event['row']]
                         for robot, _, depth, _ in event['contacts'] if robot not in wheels), default=0.))


def assess_joint_excursions(margins, duration, endpoint_margin):
    """Measure excursions on the physics clock and check recovery at the endpoint."""
    tolerance = np.deg2rad(JOINT_SOFTWARE_TOLERANCE_DEG)
    above = margins < -tolerance
    edges = np.flatnonzero(np.diff(np.r_[False, above, False]))
    elapsed = np.r_[0., np.cumsum(duration)]
    bouts = elapsed[edges[1::2]] - elapsed[edges[::2]]
    longest = float(bouts.max(initial=0.))
    finite = bool(np.isfinite(margins).all() and np.isfinite(endpoint_margin))
    extra = max(0., -np.rad2deg(min(margins.min(), endpoint_margin))-JOINT_SOFTWARE_TOLERANCE_DEG) if finite else None
    recovered = bool(endpoint_margin >= -tolerance)
    passed = finite and recovered
    return dict(within_task_tolerance=bool(passed), recovered_at_endpoint=recovered, peak_extra_deg=extra,
                episodes=len(bouts), longest_s=longest, total_s=float(duration[above].sum()))


def assess_linkage_closure(errors, phases, duration):
    # Report the numerical residual throughout impact. Judge recovery over
    # the same settled interval as the goal and reject gross linkage separation.
    nominal = .0001
    above = errors > nominal
    tail = np.cumsum(duration[::-1])[::-1] <= .2 + 1e-9
    within = bool(np.all(np.isfinite(errors)) and errors.max() <= .001
                  and tail.any() and np.max(errors[tail]) <= nominal)
    return dict(closure_within_task_tolerance=within, closure_above_nominal_s=float(duration[above].sum()),
                terminal_closure_m=float(errors[-1]), nominal_closure_m=nominal,
                peak_closure_by_phase_m={str(p):float(errors[phases==p].max()) for p in np.unique(phases)},
                maximum_linkage_separation_m=.001)


def settled_at_goal(a, endpoint_xy, endpoint_velocity, goal):
    # Use recorded motion and wheel loads, including the final integration step.
    tail = a['time'] >= a['time'][-1]-.2
    task_radius = GOAL_SETTLE_RADIUS_M + .005
    return bool(a['time'][-1]-a['time'][0] >= .2 and
                np.linalg.norm(endpoint_xy-goal) < task_radius and
                np.all(np.linalg.norm(a['qpos'][tail,:2]-goal, axis=1) < task_radius) and
                np.max(np.linalg.norm(a['qvel'][tail,:3], axis=1)) <= .05 and
                np.linalg.norm(endpoint_velocity[:3]) <= .05 and
                (a['wheel_normal_magnitude'][tail] > 1.).all(axis=1).any() and
                np.isfinite(endpoint_velocity).all())


def goal_wheels_on_support(terrain, wheels):
    for x, y, z in wheels:
        hit=terrain.raycast([x,y,z-base.tyre_design.RADIUS+.03],[0.,0.,-1.])
        if not hit['valid'] or abs(z-base.tyre_design.RADIUS-hit['point_world_m'][2])>=.03:
            return False
    return True


def manual_height_selection(height):
    # Same three measured clearance levels as the original manual demo.
    protocol = base.ROOT/'wheelleg_warp/results/multiskill_execution/round206_common_jump_20261101/middle/execution_protocol.json'
    samples = [HeightSample(s['sample_name'], s['selected_nominal_clearance_m'], s['com_vz_limit_m_s'],
                            s['momentum_roll_rate_rad_s']) for s in base.read(protocol)['amplitude_api_preflight']]
    return HeightCalibration(samples).select(HeightRequest('fixed', fixed_height_m=height))


def plan_manual_jump(executor, goals, selection, stamp):
    direction = goals[-1]-goals[0]
    direction /= np.linalg.norm(direction)
    terrain = executor.global_map
    # Use the flat CAD6 runway before the raised road. No fictional obstacle.
    def floor(distance):
        xy = goals[0]+distance*direction
        return terrain.raycast([*xy,terrain.world_translation[2]], [0.,0.,-1.])
    takeoff = floor(1.2)
    landing = floor(1.2 + 2.*selection.com_vz_limit_m_s/9.81)  # 1 m/s on level ground
    if any(not h['valid'] or h['part_id'] != 6 for h in (takeoff, landing)):
        return dict(accepted=False, reason='manual_runway_support_missing')
    geometry = dict(source='official_CAD_prior', time_s=stamp, landing_part_id=6,
                    front_position_world_m=takeoff['point_world_m'].tolist(),
                    front_lateral_span_m=[-.34,.34], approach_direction_world=[*direction,0.])
    return executor.plan_landing(geometry, takeoff['point_world_m'], landing['point_world_m'],
                                 'manual_fixed', stamp, fixed_height=selection)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=(*GROUND_TASKS, *SEQUENCES, FLY_RAMP, UNDERPASS, PLATFORM, MANUAL), default='fortress_navigation')
    parser.add_argument('--height-m', type=float, help='Requested simultaneous wheel clearance for the manual flat jump')
    parser.add_argument('--run-id')
    parser.add_argument('--goal-cad-xy',nargs=2,type=float,metavar=('X','Y'),help='Publish a destination in official CAD metres')
    parser.add_argument('--spawn-cad-xy',nargs=2,type=float,metavar=('X','Y'),help='Simulation starting position for a point goal')
    parser.add_argument('--goal-policy-checkpoint',type=Path,help='Frozen policy for manual point-goal navigation')
    parser.add_argument('--sample-policy', action='store_true', help='Collect one frozen high-level policy episode')
    parser.add_argument('--policy-episodes', type=int, help='Total episodes in this checkpointed sampling session')
    parser.add_argument('--resume-policy-session', action='store_true')
    parser.add_argument('--live', action='store_true', help='Publish current MuJoCo camera frames during the physical run')
    parser.add_argument('--sensor-package', choices=('original', 'low_front'),
                        help='Fixed sensor installation for the entire route')
    parser.add_argument('--forward-brake', action='store_true', help='Perform the classic emergency stop at the route endpoint')
    parser.add_argument('--start-yaw-offset-deg', type=float, default=0., help='Rotate the declared spawn heading on the undulating route')
    parser.add_argument('--wave-friction', type=float, help='Sliding friction coefficient of the two official undulating road surfaces')
    parser.add_argument('--wave-from-full-entry', action='store_true', help='Run only the wave section in the complete route direction, starting at waypoint 12')
    parser.add_argument('--wave-course-control', action='store_true', help='Use terrain suspension on the v23 heading-controlled route')
    parser.add_argument('--wave-v23-heading-hold', action='store_true', help='Run the v23 posture and drive settings with continuous route-heading correction on the undulating road')
    parser.add_argument('--wave-fixed-leg-m', type=float, help='Use one common leg length on the mapped undulating section')
    parser.add_argument('--wave-base-leg-m', type=float, default=.235, help='Valley-datum virtual leg length on the undulating road (m)')
    parser.add_argument('--disturbance-seed', type=int, help='Apply a reproducible external lateral impulse during mapped transit')
    args = parser.parse_args()
    goal_mode=args.goal_cad_xy is not None
    if args.wave_friction is None:args.wave_friction=1.1 if goal_mode else .8
    if goal_mode:
        args.task=GOAL_NAV
        args.run_id=args.run_id or f'point_goal_{time.time_ns()}'
        args.sample_policy=args.policy_led=args.route_choice=True
        args.sensor_package=args.sensor_package or 'low_front'
        args.spawn_cad_xy=args.spawn_cad_xy or [-9.,1.625]
        args.wave_v23_heading_hold=True
    elif args.spawn_cad_xy is not None or args.goal_policy_checkpoint is not None:
        parser.error('A point goal needs --goal-cad-xy X Y')
    if not args.run_id:parser.error('Specify --run-id for predefined missions')
    if args.wave_from_full_entry and args.task != UNDULATING:
        parser.error('The isolated full-route wave entry applies only to the undulating road')
    if (args.height_m is not None) != (args.task == MANUAL):
        parser.error('--height-m is required for the manual flat jump only')
    if not np.isfinite(args.wave_friction) or args.wave_friction <= 0 or (args.wave_friction != .8 and args.task not in (UNDULATING,FULL_FIELD,GOAL_NAV)):
        parser.error('Use a positive finite road friction on the undulating route')
    if args.wave_course_control:
        args.wave_v23_heading_hold = True
    if args.wave_v23_heading_hold and (args.task not in (UNDULATING,FULL_FIELD,GOAL_NAV) or args.wave_fixed_leg_m is not None or args.wave_base_leg_m != .235):
        parser.error('The v23 heading trial uses dynamic 235 mm posture on the undulating route')
    if args.wave_fixed_leg_m is not None and (args.task != UNDULATING or not .15 <= args.wave_fixed_leg_m <= .30):
        parser.error('Use a fixed leg length in [0.15, 0.30] m on the undulating route')
    if not .15 <= args.wave_base_leg_m <= .30 or (args.wave_base_leg_m != .235 and args.task != UNDULATING):
        parser.error('Use a wave base leg length in [0.15, 0.30] m on the undulating route')
    if args.start_yaw_offset_deg and (args.task != UNDULATING or not np.isfinite(args.start_yaw_offset_deg)):
        parser.error('Use a finite start yaw offset on the undulating route')
    if Path(args.run_id).name != args.run_id:
        parser.error('run-id must be one directory name')
    if args.disturbance_seed is not None and (args.task not in (GROUND_SEQUENCE, PLATFORM_SEQUENCE, FULL_FIELD) or args.disturbance_seed < 0):
        parser.error('Use a nonnegative seed on a route with a defined transit impulse')
    if args.resume_policy_session and args.policy_episodes is None:
        parser.error('Specify --policy-episodes as the desired total when resuming')
    if args.policy_episodes is not None and (not args.sample_policy or args.policy_episodes < 1):
        parser.error('--policy-episodes requires --sample-policy and a positive total')
    with (base.ROOT/'work/mission_20261111/mission_execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.sample_policy:
            execute_route(args)
            return
        stopping = False
        def request_stop(signum, frame):
            nonlocal stopping
            stopping = True
        previous = {sig:signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            if args.policy_episodes is None:
                frozen=None
                if goal_mode:
                    import torch
                    from wheelleg_warp.autonomy.multiskill_policy import PublicSkillActorCritic
                    ckpt=args.goal_policy_checkpoint or ROOT/'navigation_runs'/'goal_policy.pt'
                    saved=torch.load(ckpt,map_location='cpu',weights_only=True)
                    actor=PublicSkillActorCritic(mapped_route=True).eval()
                    actor.load_state_dict(saved['actor'])
                    frozen=SimpleNamespace(actor=actor,seed=saved['seed'],config=saved['config'])
                execute_route(args, session=frozen,interrupted=lambda: stopping)
            else:
                from .policy_session import collect_episodes
                collect_episodes(args, ROOT/'navigation_runs', execute_route, lambda: stopping)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def combined_route(name,tasks):
    sections = SEQUENCES[name]
    entry = tasks[sections[0]]['waypoints_cad_xy_m']
    waypoints, required_points, connectors = list(entry), list(entry), []
    section_starts = {sections[0]:0}
    for section in sections[1:]:
        route = list(tasks[section]['waypoints_cad_xy_m'])
        if section == THRESHOLD:
            # Join the exposed approach on the same straight line; the
            # standalone spawn lies inside the transit planner's clearance band.
            route[0] = list(tasks[section]['transit_entry_cad_xy_m'])
        if name == FLY_UNDERPASS or (name == FULL_FIELD and section in (UNDERPASS, UNDULATING)):
            route = route[::-1]
        connector = ground_connector(ROOT, np.asarray(waypoints[-1]), np.asarray(route[0]))
        connectors.append(connector.tolist())
        waypoints.extend(connector[1:-1].tolist())
        section_starts[section] = len(waypoints)
        waypoints.extend(route)
        required_points.extend(route)
    task = dict(id=name, start_task=sections[0], sections=list(sections),
                waypoints_cad_xy_m=waypoints, connectors_cad_xy_m=connectors, section_starts=section_starts)
    task['required_waypoints_cad_xy_m'] = required_points
    if len(connectors)==1:
        task['connector_cad_xy_m'] = connectors[0]
    return task


def execute_route(args, *, out=None, session=None, interrupted=lambda: False):
    manual = args.task == MANUAL
    if out is None:
        out = ROOT / 'navigation_runs' / args.run_id
    if manual:
        selection = manual_height_selection(args.height_m)
    if manual and session is None:
        out = base.ROOT/'wheelleg_warp/results/multiskill_execution/mission_allterrain_20261111/manual_height/prepared'/args.run_id/'run'
    out.mkdir(parents=True, exist_ok=False)
    sampler = None
    if getattr(args, 'sample_policy', False):
        from .policy_sampling import OfficialSampler
        sampler = OfficialSampler(out, seed=session.seed if session else 0, actor=session.actor if session else None,
                                  policy_led=getattr(args,'policy_led',False),tracker_owned=getattr(args,'route_choice',True),
                                  speed_head_scale=getattr(session,'config',{}).get('speed_head_scale',1.),
                                  reward_contract=getattr(session,'config',{}).get('reward_contract'))
    tasks = {t['id']: t for t in json.loads((ROOT/'NAVIGATION_TASKS.json').read_text())['tasks']}
    if manual:
        tasks[MANUAL] = dict(id=MANUAL, waypoints_cad_xy_m=[[-5.55,-1.05],[-5.55,-3.40]],
                             start_surface_part_id=6, height_selection=asdict(selection))
    goal_mode=args.task==GOAL_NAV
    is_sequence = args.task in SEQUENCES or goal_mode
    if goal_mode:
        task=plan_to_goal(ROOT,tasks,args.spawn_cad_xy,args.goal_cad_xy)
        base.write(out/'goal_plan.json',task)
        for kind,points in task['selected_sections'].items():
            tasks[kind]=dict(tasks.get(kind,{}),waypoints_cad_xy_m=points)
    else:
        task = combined_route(args.task,tasks) if is_sequence else tasks[args.task]
    if args.wave_from_full_entry:
        task = dict(task, waypoints_cad_xy_m=task['waypoints_cad_xy_m'][::-1],
                    start_surface_part_id=314, full_route_wave_entry=True)
    section_starts = task.get('section_starts', {args.task:0})
    section_kind={name:task.get('section_kinds',{}).get(name,name) for name in section_starts}
    span={start:len(tasks[name]['waypoints_cad_xy_m']) for name,start in section_starts.items()}
    low_route = args.task==UNDERPASS or UNDERPASS in task.get('sections', ())
    task = dict(task, sensor_package=args.sensor_package or ('low_front' if low_route else 'original'))
    if getattr(args,'cuda_lidar',False):
        task['cuda_lidar'] = True
    if args.wave_friction != .8:
        task['wave_friction'] = args.wave_friction
    if args.wave_course_control:
        task['wave_course_control'] = True
    if args.wave_v23_heading_hold:
        task['wave_v23_heading_hold'] = True
    if args.wave_fixed_leg_m is not None:
        task['wave_fixed_leg_m'] = args.wave_fixed_leg_m
    if args.wave_base_leg_m != .235:
        task['wave_base_leg_m'] = args.wave_base_leg_m
    if args.start_yaw_offset_deg:
        task['start_yaw_offset_deg'] = args.start_yaw_offset_deg
    wave_terminal = args.task == UNDULATING
    wave_clock = WaveSectionClock() if UNDULATING in section_starts else None
    if wave_clock is not None:
        task['wave_section_timeout_s'] = WAVE_SECTION_TIMEOUT_S
    task['terminal_forward_brake'] = args.forward_brake or wave_terminal
    wave_exit_cruise = None
    brake_request = None
    horizon = 360. if args.task==FULL_FIELD else (120. if is_sequence else 60.)
    print({'stage': 'initialize_full_field', 'task': args.task}, flush=True)
    try:
        model, data, state, executor, meta, registration, configuration = initialize(task)
    except Exception:
        base.write(out / 'initialization_failure.json', dict(task=args.task, physical_steps=0,
            task_completed=False, software_exception=traceback.format_exc()))
        raise
    hip_joints = np.array([[model.joint(name+side).id for name in ('alpha','beta')] for side in 'LR'])
    goals = np.asarray(task['waypoints_cad_xy_m']) + np.asarray(registration['cad_to_simulation_translation_m'])[:2]
    tunnel = None
    if low_route:
        tunnel_entry = section_starts[UNDERPASS]
        tunnel_route = goals[tunnel_entry:tunnel_entry+len(tasks[UNDERPASS]['waypoints_cad_xy_m'])]
        with np.load(ROOT/'full_map_meshes/part_00170.npz') as mesh:
            tunnel = underpass.TunnelPassage(mesh['vertices'][:,:2]+executor.global_map.world_translation[:2], tunnel_route)
    flat_grid = flat_cruise_grid(ROOT, executor.global_map.world_translation[:2])
    terrain_speed_limit = executor.bridge.forward_limit_m_s
    state.wave_course_control = args.wave_course_control
    wave_entry = section_starts.get(UNDULATING, len(goals))
    wave_end = wave_entry+len(tasks[UNDULATING]['waypoints_cad_xy_m'])
    wave_heading_armed = False
    if UNDULATING in section_starts:
        axis = goals[wave_end-1]-goals[wave_entry]
        axis /= np.linalg.norm(axis)
        with np.load(ROOT/'full_map_meshes/part_00153.npz') as mesh:
            world_xy = mesh['vertices'][:, :2]+np.asarray(registration['cad_to_simulation_translation_m'])[:2]
        stations = world_xy @ axis
        road_side = np.array([-axis[1], axis[0]])
        lateral_bounds = (min(world_xy @ road_side), max(world_xy @ road_side))
        road_exit_station = stations.max()+base.tyre_design.RADIUS
        wave_heading_line = (axis, road_exit_station)
        if wave_terminal and args.wave_v23_heading_hold:
            state.lqr6.wave_heading_line = wave_heading_line
            wave_heading_armed = True
        state.wave_road_span = (axis, stations.min(), stations.max())
    terrain_kinds=dict(SECTION_KINDS,**{SHELF:'platform'})
    entries = MappedTerrainEntries(goals, {} if manual else section_starts,
                                  {name:terrain_kinds[k] for name,k in section_kind.items() if k in terrain_kinds})
    preparing_jump = None
    entry_lengths = None
    ramp = None
    threshold_route = THRESHOLD in section_starts
    mapped_threshold = None
    if threshold_route:
        start = section_starts[THRESHOLD]
        mapped_threshold = threshold_geometry(executor.global_map, goals[start:start+len(tasks[THRESHOLD]['waypoints_cad_xy_m'])])
    goal_captured = False
    platform_route = PLATFORM in section_starts
    platform_entries=[i for name,i in section_starts.items() if section_kind[name]==PLATFORM]
    mapped_platforms={}
    if goal_mode:
        for i in platform_entries:
            mapped_platforms[i]=platform_geometry(executor.global_map,goals[i],goals[i+span[i]-1])
    jump_entries = [(index, section_kind[name]) for name, index in section_starts.items()
                    if section_kind[name] in (FLY_RAMP, PLATFORM, THRESHOLD, MANUAL)]
    auxiliary = np.ones(len(goals), dtype=bool)
    ground_transit = np.ones(len(goals), dtype=bool)
    for section, start in section_starts.items():
        end = start+len(tasks[section]['waypoints_cad_xy_m'])
        auxiliary[start:end] = False
        if section_kind[section] in (FLY_RAMP, PLATFORM, THRESHOLD, UNDULATING):
            ground_transit[start:end] = False
    world_grid = None
    if auxiliary.any():
        origin, cell, cost = connector_grid(ROOT)
        world_grid = (origin+executor.global_map.world_translation[:2], cell, cost)
    corner_passes = []
    route_choice = getattr(args,'route_choice',True)
    bank_connector = not goal_mode and route_choice and FLY_RAMP in section_starts and UNDERPASS in section_starts
    shelf_start=section_starts.get(SHELF)
    connector_end=section_starts.get(UNDERPASS,-1)
    if shelf_start is not None:
        connector_end=shelf_start+len(tasks[SHELF]['waypoints_cad_xy_m'])-1
    connector_finished=False
    shelf_prepared=sampler is None or shelf_start is None
    connector_tracker = connector_offer = connector_record = None
    if bank_connector:
        exit_guide = section_starts[FLY_RAMP]+len(tasks[FLY_RAMP]['waypoints_cad_xy_m'])-1
        auxiliary[exit_guide] = True
    if ground_transit.any():
        executor.finite_tread = FiniteTreadSupport(executor.observer)
    jump_entries.sort()
    jump_route = bool(jump_entries) or shelf_start is not None
    next_jump = 0
    platform_plans = {}
    threshold_plan = None
    landing_handoff = None
    if FLY_RAMP in section_starts:
        ramp_goals = np.asarray(tasks[FLY_RAMP]['waypoints_cad_xy_m'])+executor.global_map.world_translation[:2]
        nominal = executor.observer.model
        layout = mujoco.MjData(nominal)
        for side in 'LR':
            base.place_leg(nominal, layout, side, 0., .15)
        mujoco.mj_kinematics(nominal, layout)
        left, right = layout.geom_xpos[executor.observer.wheels, :2]
        width = np.linalg.norm(left-right)
        ramp = fly_ramp_geometry(executor.global_map, ramp_goals, width, registration['cad_to_simulation_translation_m'][2])
    disturbance = None
    perturb_start = None
    if args.disturbance_seed is not None:
        rng = np.random.default_rng(args.disturbance_seed)
        entry = tasks[task['start_task']]['waypoints_cad_xy_m']
        start = goals[len(entry)-1]
        connector = np.asarray(task['connectors_cad_xy_m'][0])
        delta = connector[-1]-connector[0]
        forward = delta/np.linalg.norm(delta)
        force = float(rng.choice([-1., 1.])*rng.uniform(8., 16.))
        disturbance = dict(seed=args.disturbance_seed, start_cad_xy_m=entry[-1],
                           trigger_progress_m=float(rng.uniform(.5, 1.5)),
                           force_world_N=[-forward[1]*force, forward[0]*force, 0.],
                           duration_s=.1, body='chassis')
        chassis = model.body('chassis').id
    sources = {}
    for module in tuple(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if path.is_file() and path.suffix == '.py' and path.is_relative_to(base.ROOT) and not path.is_relative_to(base.ROOT / '.venv'):
            relative = path.relative_to(base.ROOT)
            sources[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
            saved = out / 'source_snapshot' / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, saved)
    if executor.finite_tread is not None:
        path = executor.finite_tread.source
        relative = path.relative_to(base.ROOT)
        sources[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copy2(path, out / 'source_snapshot' / relative)
    base.write(out / 'protocol.json', dict(task=task, registration=registration, source_sha256=sources,
        collision_configuration=configuration,
        fixed_surface_contact_ids={str(-i-1):base.environment_contact_name(model,-i-1) for i in range(model.nflex)},
        fly_ramp_geometry=ramp, external_disturbance=disturbance, maximum_physical_time_s=horizon, physical_dt_s=float(model.opt.timestep), classic_motor_limits_unchanged=True,
        maximum_nonwheel_penetration_m=MAX_NONWHEEL_PENETRATION_M, moving_turn_min_rad_s=MOVING_TURN_MIN_RAD_S,
        joint_excursion_scoring=dict(software_tolerance_deg=JOINT_SOFTWARE_TOLERANCE_DEG,
            peak_and_duration='diagnostic',
            require_recovery_at_endpoint=True),
        fly_ramp_scoring="Verified airborne crossing and bilateral far-bank landing; contact depth during this skill is diagnostic.",
        no_navigation_progress_failure_after_s=15.,
        mapped_terrain_entry_fields=list(terrain_entry_fields),
        mapped_terrain_entry_source='ordered official CAD route and public pose estimate',
        prior='official CAD plus actual incoming LiDAR/IMU/encoders',
        initial_pose=registration.get('declared_initial_pose', 'declared registered spawn; no in-run reset'),
        trajectory_purpose='Actual full-field navigation development, with one initialization per route'))
    model.vis.global_.offwidth, model.vis.global_.offheight = 800, 600
    renderer = mujoco.Renderer(model, width=800, height=600, max_geom=model.ngeom + 100)
    option = mujoco.MjvOption()
    option.geomgroup[3:] = 0
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 2.8, -120, -25
    (out / 'frames').mkdir()
    rows, decisions, scans, scan_rows, contacts = [], [], [], [], []
    steps = 0
    chunks = []
    next_plan = next_frame = next_live = 0.
    waypoint = 1 if registration.get('declared_initial_pose') is not None else 0
    started = False
    previous_contact = None
    progress_waypoint = None
    progress_time = 0.
    measured_road_friction = None
    wave_contacts = wave_surface_ids(model) if UNDULATING in section_starts else set()
    reason = 'administrative_horizon'
    error = None
    # Position and velocity stages for this tick are current from mj_forward.
    # mj_step2 reuses them; RK4 and user control callbacks require the full step.
    advance_physics = (mujoco.mj_step if model.opt.integrator == mujoco.mjtIntegrator.mjINT_RK4
                       or mujoco.get_mjcb_control() is not None else mujoco.mj_step2)
    runtime_phases = dict(forward=0., control=0., post_control=0., record=0., render=0., frame_io=0., physics=0.)
    wall_start = time.time()
    try:
        while sampler is not None or data.time <= horizon + 1e-9:
            if disturbance is not None:
                if (perturb_start is None and waypoint >= len(entry)
                        and (data.qpos[:2]-start)@forward >= disturbance['trigger_progress_m']):
                    perturb_start = float(data.time)
                active = perturb_start is not None and data.time-perturb_start < disturbance['duration_s']-1e-9
                data.xfrc_applied[chassis, :3] = disturbance['force_world_N'] if active else 0.
            tick = time.perf_counter()
            mujoco.mj_forward(model, data)
            runtime_phases['forward'] += time.perf_counter() - tick
            if args.task == FULL_FIELD:
                # Use the fly-ramp observer on the ramp, then the rolling observer on terrain.
                executor.observer.rolling_height = waypoint >= len(tasks[FLY_RAMP]['waypoints_cad_xy_m'])
            landed_bank = bank_connector and executor.mapped_stage=='DONE' and waypoint<=exit_guide
            executor.observer.ground_registration = bool((ground_transit[waypoint] or landed_bank) and executor.mode=='GROUND'
                                                         and executor.mapped_stage not in ('APPROACH','EXECUTE'))
            jump_owned = executor.mapped_stage == 'EXECUTE'
            if goal_mode and FLY_RAMP in section_starts:
                fi=section_starts[FLY_RAMP]
                executor.observer.rolling_height=not (fi<=waypoint<fi+len(tasks[FLY_RAMP]['waypoints_cad_xy_m']))
            executor.observer.supported_threshold_runup = bool(
                (executor.mapped_stage == 'APPROACH' or (executor.mapped_stage=='EXECUTE' and state.jp=='JUMP'))
                and executor.active_plan['geometry'].get('threshold')
                and executor.contact_estimate['contact'].all())
            tick = time.perf_counter()
            executor(model, data, state)
            runtime_phases['control'] += time.perf_counter() - tick
            warm = data.qacc_warmstart.copy()
            # Only ctrl changed; reuse this tick's kinematics and collision geometry.
            tick = time.perf_counter()
            mujoco.mj_forwardSkip(model, data, mujoco.mjtStage.mjSTAGE_VEL, 0)
            runtime_phases['post_control'] += time.perf_counter() - tick
            tick = time.perf_counter()
            row, contact = base.record(model, data, state, executor, meta, warm)
            runtime_phases['record'] += time.perf_counter() - tick
            row['jump_owns_motion'] = executor.mapped_stage in ('APPROACH','EXECUTE')
            row['official_fly_ramp_motion'] = row['jump_owns_motion'] and executor.landing_domain == 'gap'
            if manual:
                row['wheel_bottom_z_m'] = [base.wheel_geometry.lower_height(model, data, g) for g in meta.wheels]
            if wave_contacts and measured_road_friction is None:
                for hit in data.contact:
                    if (any(g in meta.wheels for g in hit.geom)
                            and any(base.environment_contact_id(hit,side) in wave_contacts for side in (0,1))):
                        measured_road_friction = float(hit.friction[0])
                        break
            row['cmd_turn'] = float(state.cmd_turn)
            if args.wave_v23_heading_hold:
                row['route_heading_rate_request_rad_s'] = state.lqr6.wave_rate_request
            if UNDULATING in section_starts:
                row['wave_valley_trim_Nm'] = state.wave_valley_trim.copy()
                row['wave_drive_torque_Nm'] = float(state.wave_drive_torque)
                row['wave_climb_lead_m'] = state.wave_climb_lead_m
                row['wave_climb_assist_Nm'] = state.wave_climb_assist_Nm
                row['wave_vertical_support_N'] = state.wave_vertical_support_N.copy()
                row['wave_load_mode_valid'] = state.wave_unloaded is not None
                row['wave_unloaded'] = (np.zeros(2, bool) if state.wave_unloaded is None else state.wave_unloaded.copy())
            if jump_route:
                landing = executor.landing_control
                diag = landing.diagnostic if landing.last_stamp == state.boot_t and state.jp == 'LAND' else {}
                row['landing_wheel_ground_weight'] = diag.get('ground_weight', np.full(2, np.nan)).copy()
                row['landing_ground_wheel_request_Nm'] = diag.get('ground_wheel_request_Nm', np.full(2, np.nan)).copy()
            if ramp is not None:
                row['fly_ramp_drive_torque_Nm'] = float(state.fly_ramp_drive_torque)
                for key in ('ramp_pitch_momentum', 'ramp_tangent_trim_N'):
                    row[key] = getattr(state, key, np.nan) if state.jp == 'JUMP' else np.nan
                for key in ('ramp_contact_eta_s', 'ramp_predicted_pitch', 'ramp_landing_blend'):
                    row[key] = getattr(state, key) if state.jp == 'FLY' and state.fly_ramp_pitch_control else np.nan
            if task['terminal_forward_brake']:
                hips = data.xanchor[hip_joints].mean(axis=1)
                heading = data.xmat[model.body('chassis').id].reshape(3,3)[:,0]
                row['leg_forward_actual_m'] = (data.geom_xpos[meta.wheels]-hips)@heading
            if low_route:
                row['height_update_accepted'] = bool(executor.estimate['lidar_height_accepted'])

            row['support_clearance_m'] = executor.contact_reference['wheel_clearance'].copy()
            row['last_planar_match_s'] = executor.observer.last_planar_match
            row['finite_tread_valid'] = np.isfinite(executor.observed_support.get('tread_gap_m', [np.inf,np.inf]))
            row['support_normal_velocity_m_s'] = executor.contact_reference['wheel_center_vz'].copy()
            row['support_static_prior'] = executor.observed_support['static_prior'].copy()
            row['contact_unload_evidence'] = executor.contact_estimate['unload_evidence'].copy()
            if disturbance is not None:
                row['external_force_world_N'] = data.xfrc_applied[chassis, :3].copy()
            if low_route:
                row['sensor_aperture_world_m'] = data.site_xpos[model.site('front_lidar').id].copy()
            rows.append(row)
            if len(rows)==2048:
                chunks.append({k:np.asarray([sample[k] for sample in rows]) for k in row})
                rows.clear()
            if contact:
                contacts.append(dict(row=steps, contacts=contact))
            if executor.scan_packet is not None:
                scans.append(executor.scan_packet)
                scan_rows.append(steps)
            if not all(np.isfinite(row[k]).all() for k in ('qpos', 'qvel', 'ctrl')):
                reason = 'nonfinite'
                break
            stamp = float(data.time)
            position = executor.estimate['position_world'][:2]
            previous_waypoint = waypoint
            if bank_connector and jump_owned and executor.mapped_stage=='DONE' and landing_handoff is not None and landing_handoff[0]==exit_guide:
                via = np.vstack((position,goals[exit_guide:tunnel_entry+1]))
                if (via[1]-position)@(via[2]-via[1])<=0.:
                    via = np.delete(via,1,axis=0)
                shortcut = shelf_corridor(executor.global_map,position,goals[tunnel_entry])
                if shortcut is None and getattr(args,'assigned_shelf_hop',False):
                    reason='shelf_hop_corridor_unavailable'
                    break
                connector_offer = (via,shortcut)
                waypoint,landing_handoff = exit_guide,None
                next_plan = stamp
            connector_target = connector_cap = None
            executor.rolling_drop = False
            if shelf_start is not None and connector_tracker is None and shelf_start<waypoint<=connector_end and executor.mode=='GROUND':
                section_path=goals[shelf_start:connector_end+1]
                shelf=shelf_corridor(executor.global_map,section_path[0],section_path[-1])
                if shelf is None:
                    reason='shelf_hop_corridor_unavailable'
                    break
                stations_c=np.cumsum(np.linalg.norm(np.diff(section_path,axis=0),axis=1))
                connector_tracker=ConnectorTracker(goals[shelf_start:min(len(goals),connector_end+2)],stations_c,shelf_start+1,shelf)
                connector_progress=0.
                connector_record=dict(choice='shelf_hop',assigned_by_planner=True,time_s=stamp,
                    path_world_m=section_path.tolist(),shelf={k:v for k,v in shelf.items() if k!='path'})
                base.write(out/'connector_choice.json',connector_record)
            tracking = connector_tracker is not None and not connector_finished and waypoint<=connector_end
            if tracking:
                idx,connector_target,connector_cap,executor.rolling_drop = connector_tracker.update(executor,state.cmd_vel)
                connector_tracker.try_shelf_hop(executor,state,stamp,model.opt.timestep,requested=shelf_prepared)
                waypoint=min(len(goals)-1,max(waypoint,idx))
                if idx>connector_end:
                    connector_finished=True
                    tracking=False
                    connector_target=connector_cap=None
            if landing_handoff is not None and executor.mapped_stage == 'DONE':
                end, completed_plan = landing_handoff
                waypoint = resume_landing_route(goals, waypoint, end, position, completed_plan)
                if waypoint >= end or (position-goals[waypoint]) @ np.asarray(
                        completed_plan['geometry']['approach_direction_world'][:2]) < 0.:
                    landing_handoff = None
            if started:
                if waypoint == wave_entry and wave_entry < len(goals)-1:
                    lane = goals[wave_entry+1]-goals[wave_entry]
                    lane /= np.linalg.norm(lane)
                    offset = position-goals[wave_entry]
                    if offset @ lane >= 0. and abs(offset @ np.array([-lane[1],lane[0]])) < .10:
                        waypoint += 1
                if (wave_entry < waypoint < wave_end-1 and waypoint < len(goals)-1
                        and lateral_bounds[0] <= position @ road_side <= lateral_bounds[1]
                        and (position-goals[waypoint]) @ axis >= 0.):
                    waypoint += 1
                if not tracking and connector_offer is None:
                    waypoint = advance_waypoints(goals, waypoint, position, auxiliary, world_grid, corner_passes, stamp,
                                                 rolling_capture_m=.30 if goal_mode else .10)
            distance = np.linalg.norm(position-goals[waypoint])
            terminal_ground = (started and waypoint == len(goals)-1 and next_jump == len(jump_entries)
                               and executor.mapped_stage in ('IDLE', 'DONE')
                               and (not task['terminal_forward_brake'] or brake_request is not None))
            goal_captured = capture_terminal_goal(distance, goal_captured, terminal_ground=terminal_ground)
            if wave_terminal and started and waypoint == len(goals)-1 and position @ axis >= road_exit_station:
                remaining = (goals[-1]-position) @ axis
                speed = executor.estimate['velocity_world'][:2] @ axis
                cruise, request = wave_exit_brake(remaining, speed, state.cmd_vel, wave_exit_cruise, brake_request, stamp)
                if wave_exit_cruise is None or request != brake_request:
                    next_plan = stamp
                wave_exit_cruise, brake_request = cruise, request
            landed = jump_owned and executor.mapped_stage == 'DONE'
            if waypoint != previous_waypoint or landed:
                next_plan = stamp
            preview_waypoint = 0 if not started else waypoint
            preview = entries.observe(preview_waypoint, executor.estimate)
            yaw = float(np.arctan2(executor.estimate['pose_world'][1, 0], executor.estimate['pose_world'][0, 0]))
            delta = goals[waypoint]-position
            bearing = np.arctan2(delta[1], delta[0])-yaw
            heading_error = abs(np.arctan2(np.sin(bearing), np.cos(bearing)))
            if waypoint != progress_waypoint:
                progress_waypoint, best_distance, best_heading, progress_time = waypoint, distance, heading_error, stamp
            if not tracking and best_distance-distance >= .01:
                best_distance, progress_time = distance, stamp
            if tracking:
                # Rotation about a guide is not advancement along a selected corridor.
                if connector_tracker.progress >= connector_progress+.02:
                    connector_progress,progress_time = connector_tracker.progress,stamp
            elif best_heading-heading_error >= np.deg2rad(5.):
                best_heading, progress_time = heading_error, stamp
            if (not started and stamp >= 15.) or (started and stamp-progress_time >= 15.):
                reason = 'navigation_no_progress' if started else 'initial_support_not_acquired'
                break
            public_contact = executor.contact_estimate['contact']
            contact_changed = previous_contact is None or not np.array_equal(public_contact, previous_contact)
            # A brief support loss must not latch a stop until the next 10 Hz tick.
            committed = executor.mapped_stage in ('APPROACH', 'EXECUTE')
            approaching = None
            if not committed and next_jump < len(jump_entries):
                index, jump = jump_entries[next_jump]
                if waypoint > index or (index == 0 and jump in (FLY_RAMP, MANUAL)):
                    approaching = jump
            aligned = True
            if approaching and is_sequence and index > 0:
                direction = goals[index+1]-goals[index]
                heading = np.arctan2(direction[1], direction[0])
                aligned = np.cos(yaw-heading) >= np.cos(JUMP_RELEASE_YAW)
            can_jump = approaching if aligned and public_contact.all() else None
            scheduled = stamp + 1e-9 >= next_plan or contact_changed
            check_stop_file = (scheduled and not committed) or steps % 100 == 0
            stop = interrupted() or (check_stop_file and (out/'STOP').exists())
            cut = sampler is not None and (stop or stamp + 1e-9 >= horizon)
            tunnel_state = (tunnel.observe(executor.estimate, waypoint >= tunnel_entry)
                            if tunnel is not None and not committed and (scheduled or cut) else None)
            on_bumps = False
            if wave_entry <= waypoint < wave_end and not committed and (scheduled or cut):
                centres = executor.observer.wheel_state(executor.estimate, executor.estimate['position_world'],
                                                       executor.estimate['velocity_world'])[0][:,:2]
                along = centres @ axis
                across = centres @ road_side
                on_bumps = bool(along.max() >= stations.min()-base.tyre_design.RADIUS
                                and along.min() <= road_exit_station
                                and across.min() >= lateral_bounds[0] and across.max() <= lateral_bounds[1])
            choice = None
            if sampler is not None and (cut or (not committed and scheduled)):
                sampler.connector_features = {}
                if connector_offer is not None and connector_offer[1] is not None:
                    via,short = connector_offer
                    savings = np.linalg.norm(np.diff(via,axis=0),axis=1).sum()-np.linalg.norm(np.diff(short['path'],axis=0),axis=1).sum()
                    sampler.connector_features=dict(height_m=short['drop_m'],route_extra_m=float(savings),
                        alternative_required=float(not getattr(args,'assigned_shelf_hop',False)))
                if sampler.policy_led and (approaching==THRESHOLD or goal_mode and approaching in (PLATFORM,FLY_RAMP)):
                    if approaching==FLY_RAMP:
                        geometry,takeoff=ramp,np.asarray(ramp['tracks'][1]['crest_world_m'])
                    else:
                        geometry,takeoff,_ = mapped_threshold if approaching==THRESHOLD else mapped_platforms[index]
                    axis_xy = np.asarray(geometry['approach_direction_world'][:2])
                    head = np.array([np.cos(yaw),np.sin(yaw)])
                    preview = np.zeros_like(preview)
                    preview[:4] = (1.,head@axis_xy,head[0]*axis_xy[1]-head[1]*axis_xy[0],max(0.,(takeoff[:2]-position)@axis_xy))
                    preview[terrain_entry_fields.index(SECTION_KINDS[approaching])] = 1.
                    executor.estimate['mapped_terrain_entry'] = preview
                upcoming = entries.upcoming[preview_waypoint]
                section_ahead = section_kind.get(upcoming[0],upcoming[0]) if upcoming else None
                current_section = next((section_kind[k] for k, start in section_starts.items()
                                        if start <= waypoint < start + len(tasks[k]['waypoints_cad_xy_m'])), None)
                prepare_section = approaching or (UNDULATING if current_section == UNDULATING else section_ahead)
                observation_args = (executor, state, goals, waypoint, stamp,
                    prepare_section in (FLY_RAMP, PLATFORM, THRESHOLD, UNDULATING, MANUAL) or (tracking and shelf_start is not None),
                    tunnel_crouch_available(tunnel_state, approaching, section_ahead, current_section),
                    can_jump, TASK_CRUISE_M_S)
                held_low = bool(tunnel and tunnel.low)
                if connector_offer is not None:
                    observation_args = (executor,state,goals,waypoint,stamp,False,False,None,TASK_CRUISE_M_S)
                if cut:
                    image, body, _ = sampler.observation(*observation_args, hold_crouch=held_low, hold_wave=on_bumps, committed=committed)
                    sampler.save_endpoint(stamp, image, body)
                    reason = 'user_stop' if stop else 'administrative_horizon'
                    break
                choice = sampler.choose(*observation_args, GROUND_TURN_RATE, hold_crouch=held_low, hold_wave=on_bumps)
                if tracking and shelf_start is not None and choice=='PrepareRolling':
                    shelf_prepared=True
            if can_jump and (sampler is None or (choice and choice.startswith('Jump'))):
                end = index+span[index]
                paced=goal_mode and sampler is not None and sampler.policy_led and approaching in (PLATFORM,FLY_RAMP)
                pace=sampler.jump_pace() if paced else 1.
                if approaching == MANUAL:
                    plan = plan_manual_jump(executor, goals[index:end], selection, stamp)
                elif approaching == THRESHOLD:
                    plan = threshold_plan = plan_threshold(executor, goals[index:end], stamp, state, mapped=mapped_threshold)
                    if sampler is not None and sampler.policy_led and plan['accepted']:
                        (plan['runup_accel_m_s2'], plan['straighten_distance_m'],
                         plan['straighten_rate_rad_s']) = sampler.threshold_runup()
                elif approaching == PLATFORM:
                    distance=sampler.platform_takeoff_distance() if paced else None
                    plan = platform_plans[index] = plan_platform(executor, goals[index], goals[end-1], stamp, state,
                        cruise_scale=pace,mapped=mapped_platforms.get(index),takeoff_distance_m=distance)
                else:
                    plan = plan_fly_ramp(executor, ramp, stamp)
                if paced:
                    plan['jump_pace_scale']=pace
                    if plan['accepted']:
                        (plan['runup_accel_m_s2'],plan['straighten_distance_m'],
                         plan['straighten_rate_rad_s'])=sampler.threshold_runup()
                filename = 'mapped_plan.json'
                if approaching == PLATFORM and index > 0:
                    filename = 'mapped_platform_plan.json' if index==platform_entries[0] else f'mapped_platform_plan_{index}.json'
                elif approaching == THRESHOLD and platform_plans:
                    filename = 'mapped_threshold_plan.json'
                base.write(out/filename, plan)
                if not plan['accepted']:
                    if sampler is not None:
                        sampler.rows[-1].update(rejected=True, refusal=plan['reason'])
                        sampler.record_execution()
                    reason = plan['reason']
                    break
                executor.bridge.forward_limit_m_s = terrain_speed_limit
                executor.landing_terminal_xy = goals[-1] if end >= len(goals)-1 else None
                event = executor.start_mapped_plan(state, plan, stamp)
                if sampler is not None:
                    sampler.rows[-1].update(accepted=bool(event.get('accepted')), continued=bool(event.get('continued')),
                                            rejected=not bool(event.get('accepted') or event.get('continued')), executor_event=event)
                    sampler.record_execution()
                if not (event.get('accepted') or event.get('continued')):
                    reason = event.get('event', 'mapped_plan_rejected')
                    break
                started = True
                landing_handoff = end-1, plan
                next_jump += 1
            elif not committed and scheduled:
                if connector_offer is not None:
                    via,short = connector_offer
                    assigned=getattr(args,'assigned_shelf_hop',False)
                    use_drop = assigned
                    if short is not None and not assigned:
                        log_ratio=float(np.log(np.linalg.norm(np.diff(via,axis=0),axis=1).sum()/
                                               np.linalg.norm(np.diff(short['path'],axis=0),axis=1).sum()))
                        use_drop = sampler.choose_descent(log_ratio) if sampler is not None else log_ratio>0.
                    path = short['path'] if use_drop else via
                    stations_c=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
                    count=tunnel_entry-exit_guide+1
                    guides=stations_c[1:] if len(path)-1==count else np.linspace(0.,stations_c[-1],count+1)[1:]
                    goals[exit_guide:tunnel_entry+1]=np.column_stack([np.interp(guides,stations_c,v) for v in path.T])
                    connector_tracker=ConnectorTracker(np.vstack((path,goals[tunnel_entry+1])),guides,exit_guide,short if use_drop else None)
                    connector_progress=0.
                    entries=MappedTerrainEntries(goals, section_starts, SECTION_KINDS)
                    connector_record=dict(choice='shelf_hop' if use_drop else 'rolling',time_s=stamp,
                        assigned_by_task=assigned,
                        drive_off_available=short is not None, path_world_m=path.tolist(),effective_waypoints_world_m=goals.tolist(),
                        shelf=None if short is None else {k:v for k,v in short.items() if k!='path'})
                    base.write(out/'connector_choice.json',connector_record)
                    connector_offer=None
                    waypoint,connector_target,connector_cap,executor.rolling_drop=connector_tracker.update(executor,state.cmd_vel)
                following = goals[waypoint+1] if waypoint+1 < len(goals) else None
                # The last connector and threshold entry share a capture radius.
                # Preview the runup direction while still approaching the connector.
                if (threshold_route and waypoint+1 == section_starts[THRESHOLD] and auxiliary[waypoint]
                        and np.linalg.norm(following-goals[waypoint]) < .10):
                    following = goals[waypoint+2]
                leg_length, posture = .15, None
                if started and low_route and sampler is None:
                    leg_length, posture = underpass.mapped_crouch(executor, goals[waypoint], stamp)
                if tunnel_state and tunnel_state['available'] and (choice == 'CrouchRolling' or leg_length == underpass.CROUCH):
                    tunnel.low = True
                if choice == 'CrouchRolling' or (tunnel and tunnel.low):
                    leg_length = underpass.CROUCH
                section, lookahead = rule_entry_guidance(entries.upcoming[preview_waypoint], preview,
                    goals[preview_waypoint], executor.estimate['position_world'][:2])
                section = section_kind.get(section,section)
                if sampler is not None:
                    section = prepare_section if choice == 'PrepareRolling' else None
                    # Distant terrain is visible to the policy. Apply the entry posture and pace
                    # only inside the same approach window as the mapped route guidance.
                    if (not approaching and current_section != UNDULATING
                            and preview[0] and preview[3] >= 1.2):
                        section = None
                    if choice == 'Roll':
                        lookahead = None
                if preview_waypoint != waypoint:
                    lookahead = None
                under_roof = low_route and leg_length == underpass.CROUCH
                pending_jump = section if section in (FLY_RAMP, PLATFORM, THRESHOLD) else None
                if approaching and (sampler is None or choice == 'PrepareRolling'):
                    pending_jump = approaching
                if pending_jump != preparing_jump or under_roof:
                    preparing_jump = None
                if started and pending_jump and not under_roof:
                    if preparing_jump is None:
                        _, entry_lengths = rolling_takeoff_targets(executor.estimate['joint_position'],
                                                                 state.ground_posture.minimum_length_m)
                        preparing_jump = pending_jump
                    leg_length = entry_lengths
                on_wave_route = (wave_entry < waypoint < wave_end or section == UNDULATING) and not under_roof
                if sampler is not None:
                    on_wave_route = (on_wave_route or on_bumps) and choice == 'PrepareRolling'
                if args.task==FULL_FIELD or (goal_mode and UNDULATING in section_starts):
                    executor.bridge._reference.set_wave_tracking(on_wave_route)
                    if (args.wave_v23_heading_hold and not wave_heading_armed and on_wave_route and
                            wave_heading_ready(waypoint, wave_entry, wave_end, position, goals[wave_entry], axis,
                                               executor.estimate['pose_world'][:2,0])):
                        state.lqr6.wave_heading_line = wave_heading_line
                        wave_heading_armed = True
                if started and on_wave_route:
                    wave_goal = goals[waypoint]
                    if section == UNDULATING and waypoint == wave_entry:
                        wave_goal = goals[wave_entry+1]
                    if on_bumps:
                        wave_goal = position + axis
                    leg_length, posture = mapped_roughness_posture(executor, state, wave_goal, stamp, args.wave_base_leg_m,
                                                                preview_floor=not args.wave_v23_heading_hold, on_bumps=on_bumps)
                target = goals[waypoint]
                preparing_wave_entry = on_wave_route and waypoint == wave_entry and following is not None
                if on_bumps and following is not None:
                    lookahead = wave_entry_guidance(position, target, axis)
                if preparing_wave_entry:
                    direction = following-target
                    lookahead = wave_entry_guidance(position, target, direction/np.linalg.norm(direction))
                if wave_exit_cruise is not None:
                    target = target + 1.5*axis if brake_request is None else position
                elif args.forward_brake and not wave_terminal and started and waypoint == len(goals)-1:
                    direction = goals[-1]-goals[-2]
                    direction /= np.linalg.norm(direction)
                    remaining = float((target-executor.estimate['position_world'][:2])@direction)
                    if brake_request is None and remaining <= .105:
                        brake_request = stamp
                    # Continue at cruise up to the calibrated physical stopping distance.
                    target = target+direction if brake_request is None else executor.estimate['position_world'][:2]
                rough = bool(posture and 'wheel_preview_height_m' in posture)
                if rough and args.wave_fixed_leg_m is not None:
                    posture['cad_target_leg_lengths_m'] = posture['target_leg_lengths_m']
                    leg_length = np.full(2, args.wave_fixed_leg_m)
                    posture['target_leg_lengths_m'] = leg_length.tolist()
                if following is not None and lookahead is None and not (rough or under_roof):
                    lookahead = rolling_corner_lookahead(flat_grid, position, target, following,
                                                        lead_m=.25 if auxiliary[waypoint] else .08)
                state.rolling_uneven_surface = rough
                wave_surface = on_wave_route and not preparing_wave_entry
                state.mapped_ground_compensation = bool(started and not (
                    on_wave_route or on_bumps or under_roof or pending_jump or wave_exit_cruise is not None))
                if state.mapped_ground_compensation:
                    leg_length = mapped_ground_lengths(executor.observed_support,state.ground_posture)
                cruise = (posture['rolling_speed_m_s'] if rough else .4) if wave_surface else TASK_CRUISE_M_S
                calibrated_stop = wave_exit_cruise is not None or (
                    args.forward_brake and not wave_terminal and waypoint == len(goals)-1)
                if wave_exit_cruise is not None:
                    cruise = wave_exit_cruise
                forward = executor.estimate['pose_world'][:2, 0]
                if not (under_roof or pending_jump or calibrated_stop):
                    cruise = uphill_cruise(cruise, state.cmd_vel, executor.observed_support, forward,
                                           .9 if wave_surface else FLAT_CRUISE_M_S)
                if not (rough or on_wave_route or under_roof or pending_jump or calibrated_stop):
                    if clear_segment(flat_grid, position, position + .8*forward):
                        cruise = FLAT_CRUISE_M_S
                    elif world_grid is not None and clear_segment(world_grid, position, position + .8*forward):
                        # A mapped rolling slope is not a reason to drop to 0.6 before its foot.
                        cruise = max(1.05, min(FLAT_CRUISE_M_S, state.cmd_vel))
                # The flat-road lookup ends at the lip. The checked shelf approach
                # supplies its own reachable forward range for the policy and bridge.
                if connector_target is not None and connector_tracker.speed_floor>0.:
                    cruise=max(cruise,connector_cap)
                executor.bridge.forward_limit_m_s = cruise if wave_surface else max(terrain_speed_limit, cruise)
                turn_grid = None if rough or under_roof or on_wave_route else flat_grid
                if connector_target is not None:
                    target=goals[waypoint]
                    lookahead=connector_target-target
                path_aim = None
                if (turn_grid is not None and lookahead is None and connector_target is None
                        and not pending_jump and not calibrated_stop):
                    path_aim = rolling_segment_aim(turn_grid,position,goals[waypoint-1],target)
                started, decision = navigate(executor, state, target, started, stamp, following, leg_length, cruise,
                                             lookahead, turn_grid=turn_grid, wave_surface=wave_surface, sampler=sampler,
                                             terminal_stop=goal_captured,connector_cap=connector_cap,
                                             connector_floor=connector_tracker.speed_floor if connector_target is not None else 0.,
                                             path_aim=path_aim)
                if UNDULATING in section_starts:
                    decision['axles_on_wave_road'] = on_bumps
                decision['cruise_limit_m_s'] = cruise
                decision['mapped_terrain_entry'] = preview.tolist()
                decision['rule_preparing_section'] = section if preparing_jump is None else preparing_jump
                decision['waypoint'] = waypoint
                if posture is not None:
                    decision['mapped_posture'] = posture
                if sampler is not None:
                    if tunnel_state:
                        sampler.rows[-1]['tunnel'] = dict(tunnel_state, low=tunnel.low)
                    sampler.record_execution()
                decisions.append(decision)
                maneuvering = abs(decision['heading_error_rad']) > np.deg2rad(15.) or distance < .25
                next_plan = stamp + (.025 if on_wave_route or maneuvering else .1)
            previous_contact = public_contact.copy()
            ready = bool(goal_captured and
                         np.linalg.norm(executor.estimate['velocity_world']) < .05 and
                         executor.contact_estimate['support_recovery_candidate'])
            stopped_at_goal = ready and abs(state.cmd_vel)<.01 and abs(state.cmd_turn)<.01
            if wave_clock is not None and wave_clock.expired(stamp,
                    entered=wave_terminal or waypoint > wave_entry,
                    finished=waypoint >= wave_end or stopped_at_goal):
                reason = 'wave_section_timeout'
                break
            # The support estimator already requires one continuous second of recovery.
            if stopped_at_goal:
                reason = 'estimated_goal_recovered'
                break
            save_frame = stamp + 1e-9 >= next_frame
            live_frame = getattr(args,'live',False) and time.monotonic() >= next_live
            if sampler is None and stop:
                reason = 'user_stop'
                break
            if save_frame or live_frame:
                tick = time.perf_counter()
                camera.lookat[:] = data.qpos[:3]
                renderer.update_scene(data, camera=camera, scene_option=option)
                frame = Image.fromarray(renderer.render())
                runtime_phases['render'] += time.perf_counter() - tick
                tick = time.perf_counter()
                if live_frame:
                    speed = np.linalg.norm(data.qvel[:2])
                    frame.save(out/'live.tmp', format='JPEG',quality=85)
                    (out/'live_status.txt').write_text(f'{stamp:.3f} s  ·  航点 {waypoint}/{len(goals)-1}  ·  {speed:.2f} m/s  ·  {state.jp}')
                    (out/'live.tmp').replace(out/'live.jpg')
                    next_live = time.monotonic()+.22
                if save_frame:
                    frame.save(out / 'frames' / f'{steps:07d}.png')
                runtime_phases['frame_io'] += time.perf_counter() - tick
            if save_frame:
                next_frame = stamp + 1.
                print(dict(time_s=stamp, steps=steps, waypoint=waypoint, position_m=data.qpos[:3].tolist(),
                           yaw_deg=float(np.rad2deg(row['attitude'][2])),
                           public_contact=public_contact.tolist(),
                           support_clearance_m=row['support_clearance_m'].tolist(),
                           command_m_s=float(state.cmd_vel), command_rad_s=float(state.cmd_turn),
                           wall_s=time.time()-wall_start), flush=True)
            if state.cmd_vel < 0.:
                reason = 'reverse_motion_requested'
                break
            before = float(data.time)
            tick = time.perf_counter()
            advance_physics(model, data)
            runtime_phases['physics'] += time.perf_counter() - tick
            steps += 1
            if abs(data.time-before-model.opt.timestep) > 1e-9:
                raise RuntimeError('Physical clock discontinuity')
            failure = executor.failure or executor._ground.failure
            if failure:
                reason = failure
                break
    except LandingAxisOutOfRange:
        reason = 'landing_leg_axis_out_of_range'
    except RangeSupportTimeout:
        reason = 'range_support_timeout'
    except Exception:
        if executor.failure or executor._ground.failure:
            reason = executor.failure or executor._ground.failure
        else:
            reason = 'software_exception'
            error = traceback.format_exc()
            (out / 'failure.txt').write_text(error)
    finally:
        renderer.close()
    measured_wall = time.time() - wall_start
    base.write(out/'runtime_profile.json', dict(steps=steps, physical_s=float(data.time), wall_s=measured_wall,
        phase_s=runtime_phases, other_s=measured_wall-sum(runtime_phases.values())))
    if rows:
        chunks.append({k:np.asarray([sample[k] for sample in rows]) for k in rows[0]})
        rows.clear()
    arrays = {k:np.concatenate([c.pop(k) for c in chunks]) for k in list(chunks[0])} if chunks else {}
    np.savez_compressed(out / 'trajectory.npz', **arrays)
    if scans:
        np.savez_compressed(out / 'lidar_packets.npz', row_index=scan_rows,
                            **{k:np.stack([p[k] for p in scans]) for k in scans[0]})
    np.savez_compressed(out / 'endpoint.npz', time=data.time, qpos=data.qpos, qvel=data.qvel, ctrl=data.ctrl)
    base.write(out / 'navigation_decisions.json', decisions)
    base.write(out / 'contacts.json.gz', contacts)
    base.write(out / 'ground_events.json', executor._ground.events)
    if jump_route:
        base.write(out/'jump_events.json', dict(mapped=executor.mapped_events, classic=executor.events,
                                               landing_checks=executor.landing_revalidation_events))
    if arrays:
        a = arrays
        torque = a['joint_torque'][:steps]
        speeds = np.vstack([a['motor_speed'], data.qvel[meta.motors]])
        work = float(np.sum(.5*(np.maximum(torque*speeds[:len(torque)],0)+
                                 np.maximum(torque*speeds[1:len(torque)+1],0))*model.opt.timestep))
        duration = np.diff(np.r_[a['time'], float(data.time)])
        closure = assess_linkage_closure(a['closure_error'], a['phase'], duration)
        q = data.qpos[model.jnt_qposadr[meta.limited]]
        bounds = model.jnt_range[meta.limited]
        endpoint_margin = np.minimum(q-bounds[:,0], bounds[:,1]-q).min()
        joint_excursion = assess_joint_excursions(a['joint_margin'], duration, endpoint_margin)
        physics = bool(a['torque_excess'].max() <= 1e-9 and joint_excursion['within_task_tolerance']
                       and closure['closure_within_task_tolerance']
                       and np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(a['attitude']))
                       and np.cos(a['attitude'][:,0]).min()>0 and np.cos(a['attitude'][:,1]).min()>0)
        moving_request = abs(a['cmd_vel']) >= .01
        reverse_requested = a['cmd_vel'] < 0.
        centre = a['wheel_center'].mean(axis=1)
        terminal = centre[-1] if duration[-1] == 0. else data.geom_xpos[meta.wheels].mean(axis=0)
        travel = np.diff(np.vstack([centre, terminal]), axis=0)[:, :2]
        yaw = a['attitude'][:,2]
        forward_travel = np.einsum('ij,ij->i', travel, np.c_[np.cos(yaw), np.sin(yaw)])
        metrics = dict(
            path_length_m=float(np.linalg.norm(np.diff(np.vstack([a['qpos'][:, :2], data.qpos[:2]]), axis=0), axis=1).sum()),
            zero_speed_command_time_s=float(duration[~moving_request].sum()),
            turning_in_place_time_s=float(duration[(~moving_request) & (abs(a['cmd_turn']) >= .01)].sum()),
            reverse_command_time_s=float(duration[reverse_requested].sum()),
            negative_command_samples=int(reverse_requested.sum()),
            measured_axle_backward_distance_m=float(np.maximum(-forward_travel, 0.).sum()),
            stop_start_transitions=int(np.count_nonzero(np.diff(moving_request))),
            measured_leg_length_range_m=[float(a['leg_lengths'].min()), float(a['leg_lengths'].max())],
            final_target_leg_lengths_m=(state.ground_posture.target_lengths_m.tolist()
                                        if state.ground_posture is not None else None),
            nonwheel_normal_force_peak_N=float(a['nonwheel_normal_force'].max()),
            nonwheel_loaded_time_s=float(duration[a['nonwheel_normal_force'] > 1.].sum()),
            nonwheel_penetration_peak_m=max(0., -min((c[2] for event in contacts for c in event['contacts']
                                                     if c[0] not in meta.wheels), default=0.)),
            contact_penetration_peak_m=max(0., -min((c[2] for event in contacts for c in event['contacts']), default=0.)))
        positions = a['qpos'][:, :2]
        origin, cell, flat_cost = flat_grid
        ij = np.floor((positions-origin)/cell).astype(int)
        inside = ((ij>=0)&(ij<flat_cost.shape)).all(axis=1)
        flat = np.zeros(len(duration), bool)
        flat[inside] = np.isfinite(flat_cost[ij[inside,0],ij[inside,1]])
        flat &= (a['phase']=='DRIVE') & ~a['jump_owns_motion']
        flat_time = duration[flat].sum()
        flat_travel = float(np.sum(duration[flat]*np.linalg.norm(a['qvel'][flat,:2],axis=1)))
        metrics.update(flat_ground_navigation_s=float(flat_time), flat_ground_travel_m=flat_travel,
                       flat_ground_mean_speed_m_s=float(flat_travel/flat_time) if flat_time else None,
                       flat_ground_speed_definition='Footprint-clear flat CAD cells during ground navigation, including turns, holds and terminal braking; excludes jump-owned motion.')
        timestamps = a['time']
        if data.time > timestamps[-1]:
            positions = np.vstack([positions, data.qpos[:2]])
            timestamps = np.r_[timestamps, float(data.time)]
        visits = reached_route(positions, timestamps, goals)
        metrics['physical_waypoint_visits'] = visits
        metrics['connector_corner_passes'] = corner_passes
        # Interior jump waypoints guide navigation. The physical crossing is checked
        # below using wheel trajectories and contacts on the prescribed surface.
        required_mask = ~auxiliary
        if connector_record is not None and not goal_mode:
            required_mask[tunnel_entry] = False  # Actual passage through CAD170 is scored below.
        for index, section in jump_entries:
            required_mask[index+1:index+span[index]-1] = False
        required = goals[required_mask]
        if goal_mode:required=goals[-1:]
        required_visits = reached_route(positions, timestamps, required)
        at_goal = settled_at_goal(a, data.qpos[:2], data.qvel, goals[-1])
        if goal_mode:
            # A settled chassis under the same xy on a different deck cannot satisfy a point goal.
            deck_ok=goal_wheels_on_support(executor.global_map,a['wheel_center'][-1])
            metrics['goal_surface_verified']=bool(deck_ok)
            metrics['planned_skills']=task['sections']
            metrics['planned_length_m']=task['path_length_m']
            at_goal=at_goal and deck_ok
        metrics.update(physical_goal_settled=at_goal, required_waypoint_visits=required_visits)
        crouch_ok = True
        if low_route:
            # Validate the optical aperture against the original roof as it crosses the throat.
            throat = np.asarray(tasks[UNDERPASS]['waypoints_cad_xy_m'][1])+executor.global_map.world_translation[:2]
            crossing = ((abs(a['sensor_aperture_world_m'][:,0]-throat[0]) < .15) &
                        (abs(a['sensor_aperture_world_m'][:,1]-throat[1]) < .35))
            roof = underpass.measure_roof_passage(executor.global_map, a['qpos'], throat,
                aperture=model.site_pos[model.site('front_lidar').id],
                has_housing=task['sensor_package']=='low_front',time_s=float(a['time'][-1]))
            crouch_ok = bool(roof['all_points_under_roof'] and roof['minimum_housing_roof_m'] is not None
                             and roof['minimum_housing_roof_m']>0
                             and roof['minimum_aperture_roof_m']>0 and crossing.any()
                             and a['leg_lengths'][crossing].mean(axis=1).min() < a['leg_lengths'][0].mean())
            metrics.update(throat_rows=int(crossing.sum()), crouch_verified=crouch_ok, **roof)
        brake_ok = True
        if task['terminal_forward_brake']:
            metrics['terminal_brake'] = measure_braking(a, brake_request, model.opt.timestep)
            brake_ok = metrics['terminal_brake']['complete'] if args.forward_brake else brake_request is not None
        flight_ok = True
        if manual:
            airborne = (a['phase']=='FLY') & (a['wheel_normal_magnitude']<=1.).all(axis=1) & (a['nonwheel_normal_force']<=1.)
            peak = 0.
            if airborne.any() and executor.active_plan is not None:
                takeoff_floor = executor.active_plan['takeoff_axle_world_m'][2]
                peak = float(a['wheel_bottom_z_m'][airborne].min(axis=1).max()-takeoff_floor)
            flight_ok = bool(peak >= args.height_m and executor.mapped_stage == 'DONE')
            manual_checks = dict(roll_pitch_below5deg=bool(np.rad2deg(abs(a['attitude'][:,:2])).max()<5.),
                                 closure_below100um=bool(np.max(a['closure_error'])<=.0001),
                                 no_nonwheel_support=bool(np.max(a['nonwheel_normal_force'])<=1.))
            physics = physics and all(manual_checks.values())
            metrics.update(requested_clearance_m=args.height_m, height_target_attained=peak>=args.height_m,
                           peak_simultaneous_min_wheel_clearance_m=peak, height_selection=asdict(selection),
                           physical_recovery=at_goal, mission_physical_checks=manual_checks,
                           counts_toward_representative_suite=False)
        if platform_route:
            on_top=np.zeros(len(duration),bool)
            crossings=[]
            platform_contact_sets={}
            airborne=(a['wheel_normal_magnitude']<=1.).all(axis=1) & (a['nonwheel_normal_force']<=1.)
            for entry in platform_entries:
                plan=platform_plans.get(entry)
                verified=False
                if plan and plan['accepted']:
                    geometry=plan['geometry']
                    start=np.searchsorted(a['time'],geometry['time_s'])
                    later=[p['geometry']['time_s'] for i,p in platform_plans.items() if i>entry and p['accepted']]
                    end=np.searchsorted(a['time'],min(later)) if later else len(duration)
                    front=np.asarray(geometry['front_position_world_m'])
                    normal=np.asarray(geometry['approach_direction_world'][:2])
                    delta=a['wheel_center'][:,:,:2]-front[:2]
                    along=delta@normal
                    lateral=delta@np.array([-normal[1],normal[0]])
                    top=((along.min(axis=1)>.05) & (along.max(axis=1)<geometry['thickness_interval_m'][1]+base.tyre_design.RADIUS)
                         & (abs(lateral).max(axis=1)<=.34) & (a['wheel_normal_magnitude']>1.).all(axis=1))
                    parts=tuple(geometry['landing_part_ids'])
                    if parts not in platform_contact_sets:
                        prefixes=tuple(f'field_cad_{part:05d}_' for part in parts)
                        surface_ids={g for g in range(-model.nflex,model.ngeom)
                                     if (base.environment_contact_name(model,g) or '').startswith(prefixes)}
                        loads=np.zeros((len(duration),2),bool)
                        for event in contacts:
                            for robot,other,_,force in event['contacts']:
                                if other in surface_ids and robot in meta.wheels and force>1.:
                                    loads[event['row'],int(robot==meta.wheels[1])]=True
                        platform_contact_sets[parts]=loads.all(axis=1)
                    top &= platform_contact_sets[parts]
                    top[:start]=False
                    top[end:]=False
                    if top.any():
                        verified=bool(airborne[start:np.flatnonzero(top)[0]].any() and (is_sequence or top[-1]))
                    on_top |= top
                crossings.append(verified)
            flight_ok=all(crossings)
            metrics.update(verified_top_support_s=float(duration[on_top].sum()),platform_jump_verified=flight_ok,
                           platform_crossings_verified=crossings)
        if ramp is not None:
            metrics.update(assess_fly_ramp_crossing(a, duration, ramp, a['official_fly_ramp_motion']))
            flight_ok = flight_ok and metrics['fly_ramp_verified']
        disturbance_ok = True
        if disturbance is not None:
            impulse = (a['external_force_world_N']*duration[:, None]).sum(axis=0)
            expected = np.asarray(disturbance['force_world_N'])*disturbance['duration_s']
            disturbance_ok = bool(np.allclose(impulse, expected, atol=1e-8, rtol=0.))
            metrics.update(disturbance_start_s=perturb_start, applied_impulse_world_Ns=impulse.tolist(),
                           required_impulse_delivered=disturbance_ok)
        threshold_ok = True
        if threshold_route:
            # CAD1 contains both the narrow crest and the lower shelf. Check
            # loaded wheel contacts on the shelf beyond the crest, per wheel.
            on_shelf = np.zeros((len(duration), 2), bool)
            for event in contacts:
                i = event['row']
                for robot, other, _, force in event['contacts']:
                    if robot not in meta.wheels or force <= 1.:
                        continue
                    side = int(robot == meta.wheels[1])
                    if a['wheel_center'][i, side, 0] < goals[-2, 0]:
                        continue
                    name = base.environment_contact_name(model, other)
                    if name.startswith('field_cad_00001_surface_'):
                        on_shelf[i, side] = True
            supported_s = float(duration[on_shelf.all(axis=1)].sum())
            threshold_ok = bool(on_shelf[-1].all() and supported_s > 0.)
            landed = np.flatnonzero(on_shelf.all(axis=1))
            crossed = False
            if threshold_plan and threshold_plan['accepted'] and len(landed):
                edge = np.asarray(threshold_plan['geometry']['front_position_world_m'])
                start = np.searchsorted(timestamps, threshold_plan['geometry']['time_s'])
                if platform_route and on_top.any():
                    start = max(start, np.flatnonzero(on_top)[0])
                across = ((abs(centre[:,0]-edge[0])<base.tyre_design.RADIUS)
                          & (abs(centre[:,1]-edge[1])<.34)
                          & (a['wheel_normal_magnitude']<=1.).all(axis=1) & (a['nonwheel_normal_force']<=1.))
                crossed = bool(across[start:landed[0]].any())
            threshold_ok = threshold_ok and crossed
            metrics.update(low_threshold_verified=threshold_ok, lower_shelf_bilateral_support_s=supported_s)
            if platform_route:
                metrics['two_distinct_jumps_verified'] = flight_ok and threshold_ok
        wave_ok = True
        if UNDULATING in section_starts:
            metrics['wave_section_clock'] = dict(limit_s=WAVE_SECTION_TIMEOUT_S,
                started_s=wave_clock.started_s, finished_s=wave_clock.finished_s,
                elapsed_s=None if wave_clock.started_s is None else
                (wave_clock.finished_s if wave_clock.finished_s is not None else float(data.time))-wave_clock.started_s)
            # Only a wheel carrying load on the designated CAD road is evidence of rolling on its bumps.
            wave_road = wave_surface_ids(model,(153,))
            if not wave_road:
                raise ValueError('Official undulating road collision mesh is missing')
            wave_route_xy = goals[wave_entry:wave_end]
            forward = wave_route_xy[-1]-wave_route_xy[0]
            forward /= np.linalg.norm(forward)
            loads = np.zeros(len(duration),bool)
            for event in contacts:
                loads[event['row']] = any(other in wave_road and g in meta.wheels and force>1.
                                          for g,other,_,force in event['contacts'])
            stations = (centre[loads,:2]-wave_route_xy[0])@forward
            span = float(np.ptp(stations)) if stations.size else 0.
            visits_on_road = reached_route(positions, timestamps, wave_route_xy)
            wave_ok = bool(len(visits_on_road)==len(wave_route_xy) and loads.any())
            metrics.update(measured_road_wheel_friction=measured_road_friction, undulating_road_verified=bool(wave_ok),wave_loaded_span_m=span,
                           wave_wheel_support_s=float(duration[loads].sum()))
        scored_peak = metrics['nonwheel_penetration_peak_m']
        if metrics.get('fly_ramp_verified'):
            scored_peak = scored_nonwheel_peak(contacts, meta.wheels, a['official_fly_ramp_motion'])
        metrics['scored_nonwheel_penetration_peak_m'] = scored_peak
        collision_ok = scored_peak <= MAX_NONWHEEL_PENETRATION_M
        physics = physics and collision_ok
        connector_ok=True
        if connector_record is not None:
            metrics['connector_choice']=connector_record['choice']
            if connector_record['choice']=='shelf_hop':
                crossing=shelf_crossing_metrics(a,connector_record)
                metrics['shelf_crossing']=crossing
                connector_ok=crossing['loaded_on_lower_deck'] and len(crossing['events'])==2 and crossing['speed_met']
                hop=connector_tracker.hop_time
                metrics['shelf_hop_release_s']=hop
                if hop is not None:
                    t=a['time']
                    i=np.searchsorted(t,hop)
                    pre=np.searchsorted(t,hop-.02)
                    movement=(a['wheel_center'][i,:,:2]-a['wheel_center'][pre,:,:2]).mean(axis=0)/(t[i]-t[pre])
                    normal=np.array(connector_record['shelf']['normal_xy'])
                    before_land=(t>=hop)&(t<hop+.6)
                    air=(a['wheel_normal_magnitude']<1.).all(axis=1)&before_land
                    vz=a['qvel'][:,2]
                    metrics.update(shelf_hop_release_speed_m_s=float(movement@normal),
                        shelf_hop_rise_m=float(a['qpos'][before_land,2].max()-a['qpos'][i,2]),
                        shelf_hop_air_s=float(duration[air].sum()))
                    connector_ok=bool(connector_ok and movement@normal>=MIN_DESCENT_SPEED_M_S and (air&(vz>.1)).any())
                else:
                    connector_ok=False
                metrics['shelf_hop_verified']=connector_ok
        result = dict(task=args.task, physical_steps=steps, physical_time_s=float(data.time), stop_reason=reason,
            task_completed=bool(reason not in ('wave_section_timeout','landing_leg_axis_out_of_range','range_support_timeout') and at_goal and not reverse_requested.any() and crouch_ok and brake_ok
                                and flight_ok and connector_ok and disturbance_ok and threshold_ok and wave_ok and len(required_visits)==len(required) and physics),
            physical_constraints_satisfied=physics, collision_constraints_satisfied=collision_ok,
            joint_excursion=joint_excursion,
            mechanical_positive_work_J=work,
            max_roll_pitch_deg=np.rad2deg(abs(a['attitude'][:, :2]).max(0)).tolist(),
            maximum_closure_m=float(a['closure_error'].max()), maximum_torque_excess=float(a['torque_excess'].max()),
            final_position_m=data.qpos[:3].tolist(), goal_world_xy_m=goals[-1].tolist(), waypoints_reached=waypoint,
            software_exception=error, representative_success_claim=False, no_physical_reset=True, **metrics, **closure)
    else:
        result = dict(task=args.task, physical_steps=steps, stop_reason=reason, software_exception=error, task_completed=False)
    if sampler is not None:
        result['policy_sampling'] = sampler.finish(out, arrays, data, data.qvel[meta.motors], goals[-1], result, base.write)
    if session is not None:
        import torch
        torch.save(torch.get_rng_state(), out/'policy_rng_after.pt')
    base.write(out / 'report.tmp', result)
    (out/'report.tmp').replace(out/'report.json')
    print(result, flush=True)
    return result


if __name__ == '__main__':
    main()
