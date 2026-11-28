"""Current public observations; separate measured returns from traversability permission."""
from collections import deque
import numpy as np
from . import terrain_map as terrain
from .high_level_observation import heading_rotation
from .skill_frame import waypoint_observation

CONTRACT = 'public_classic_multiskill_observation_v1'
MAPPED_CONTRACT = 'public_classic_multiskill_observation_mapped_v2'
LAYERS = ('highest_return', 'highest_return_below_body', 'lowest_return_above_body')
HISTORY = 3
VISITS = 20
VISIT_SPACING_M = .5
REFERENCE_AGE_CLIP_S = 30.
SKILLS = ('Roll', 'AdjustLegs', 'ThresholdTraverse', 'Jump')
PHASES = ('DRIVE', 'SQUAT', 'JUMP', 'FLY', 'LAND')
CONTEXTS = ('moving20', 'static30')
DOMAINS = ('ground', 'top', 'gap', 'manual_fixed')
OWNERS = ('GROUND', 'NAV', 'ALIGN', 'JUMP', 'POSTURE', 'BRAKE')
PROPRIO_FIELDS = tuple([f'gravity_body_{axis}' for axis in 'xyz'] +
    [f'{name}_{axis}' for name in ('gyro', 'accel', 'velocity_heading') for axis in 'xyz'] +
    ['estimated_reference_height_m'] + [f'joint_{name}_{i}' for name in ('position', 'velocity') for i in range(4)] +
    [f'wheel_{name}_{i}' for name in ('sin', 'cos', 'speed') for i in range(2)] +
    [f'public_contact_{i}' for i in range(2)])
EXECUTION_FIELDS = tuple([f'skill_{x}' for x in SKILLS] + [f'phase_{x}' for x in PHASES] +
    [f'seen_phase_{x}' for x in PHASES] +
    [f'context_{x}' for x in CONTEXTS] + [f'domain_{x}' for x in DOMAINS] + [f'owner_{x}' for x in OWNERS] +
    ['ground_reference_suspended', 'jump_triggered', 'jump_plan_present', 'prepare_pending', 'public_jump_ready', 'executor_fault',
     'phase_age_s', 'command_age_s', 'lidar_reference_seen', 'lidar_reference_age_s',
     'velocity_reference_m_s', 'yaw_reference_rad_s', 'leg_reference_m'] +
    [f'{state}_{axis}' for state in ('applied', 'target') for axis in ('left_leg_m', 'right_leg_m', 'roll_rad')] +
    ['jump_com_vz_limit_m_s', 'jump_approach_speed_m_s', 'jump_preparation_distance_m', 'jump_commit_remaining_m'])
ACTOR_KEYS = ('surface_height_history_m', 'surface_valid_history', 'surface_age_history_s',
    'history_valid', 'history_dt_s', 'proprio_history', 'execution_history',
    'waypoints_relative_m', 'waypoint_valid', 'visited_positions_relative_m', 'visited_valid')


class PublicMultiSkillObservation:
    def __init__(self):
        self.frames = deque(maxlen=HISTORY)
        self.visits = deque(maxlen=VISITS)
        self.last_time = -np.inf

    def update(self, visible_frames, estimate, execution, waypoints, waypoint_valid):
        now, pose, points, stamps = _inputs(visible_frames, estimate, execution, waypoints, waypoint_valid, self.last_time)
        heading = heading_rotation(pose)
        layers, valid, ages, selected = _surfaces(points, stamps, pose, now)
        contact = execution['public_contact']
        pro = np.r_[-pose[2, :3], estimate['gyro'], estimate['accel'],
            np.asarray(estimate['velocity_world']) @ heading, pose[2, 3],
            np.asarray(estimate['joint_position']).ravel(), np.asarray(estimate['joint_velocity']).ravel(),
            np.sin(estimate['wheel_angle']), np.cos(estimate['wheel_angle']), estimate['wheel_speed'], contact].astype(np.float32)
        exe = _execution_features(execution)
        self.frames.append(dict(time=now, points=points[selected], stamps=stamps[selected], proprio=pro, execution=exe))
        if not self.visits or np.linalg.norm(pose[:2, 3]-self.visits[-1]) >= VISIT_SPACING_M:
            self.visits.append(pose[:2, 3].copy())
        maps = np.zeros((HISTORY, len(LAYERS), *terrain.SHAPE), np.float32)
        masks = np.zeros_like(maps, dtype=bool)
        age_history = np.full_like(maps, terrain.MAX_AGE)
        proprio = np.zeros((HISTORY, len(PROPRIO_FIELDS)), np.float32)
        status = np.zeros((HISTORY, len(EXECUTION_FIELDS)), np.float32)
        present = np.zeros(HISTORY, bool); dt = np.zeros(HISTORY, np.float32)
        for i, frame in enumerate(reversed(self.frames)):
            if now-frame['time'] > terrain.MAX_AGE+1e-9:
                continue
            present[i] = True; dt[i] = now-frame['time']
            proprio[i], status[i] = frame['proprio'], frame['execution']
            if i == 0:
                maps[i], masks[i], age_history[i] = layers, valid, ages
            else:
                maps[i], masks[i], age_history[i], _ = _surfaces(frame['points'], frame['stamps'], pose, now)
        route = waypoint_observation(np.asarray(waypoints), np.asarray(waypoint_valid), estimate, now)
        route['waypoints_body_heading_xy_m'][~route['valid']] = 0.
        visit_points = np.zeros((VISITS, 2), np.float32); visit_valid = np.zeros(VISITS, bool)
        for i, point in enumerate(reversed(self.visits)):
            visit_points[i] = (point-pose[:2, 3]) @ heading[:2, :2]
            visit_valid[i] = True
        self.last_time = now
        packet = dict(contract=CONTRACT, time_s=now, surface_height_history_m=maps,
            surface_valid_history=masks, surface_age_history_s=age_history,
            history_valid=present, history_dt_s=dt, proprio_history=proprio, execution_history=status,
            waypoints_relative_m=route['waypoints_body_heading_xy_m'].astype(np.float32),
            waypoint_valid=route['valid'].copy(), visited_positions_relative_m=visit_points,
            visited_valid=visit_valid)
        if 'mapped_terrain_entry' in estimate:
            packet.update(contract=MAPPED_CONTRACT, mapped_terrain_entry=estimate['mapped_terrain_entry'].copy())
        return packet


def runtime_execution(executor, state, macro, stamp, *, requested_skill=None, context=None, jump_ready=None):
    """Read the live classical owner; these fields grant no new request permission."""
    e = executor; bridge = e._ground; reference = bridge._reference
    owner = getattr(macro, 'owner', 'GROUND')
    if getattr(macro, 'family', 'NAV') != 'NAV':
        owner = 'POSTURE'
    elif macro.stage.startswith('BRAKE_'):
        owner = 'BRAKE'
    elif owner == 'HOP':
        owner = 'JUMP'
    if requested_skill is None:
        requested_skill = 'Jump' if owner in ('ALIGN', 'JUMP') or e.mode != 'GROUND' else bridge._request['mode']
    parameters = e.parameters
    return dict(skill=requested_skill, phase=state.jp, executed_phases=np.array([phase in e.seen_phases for phase in PHASES]),
        context=e.context_name if context is None else context, domain=e.landing_domain,
        owner=owner, ground_reference_suspended=e.mode != 'GROUND', jump_triggered=e.triggered,
        jump_plan_present=e.active_plan is not None,
        prepare_pending=state.jp_pending, public_jump_ready=state.public_jump_ready if jump_ready is None else jump_ready,
        executor_fault=bool(e.failure or bridge.failure),
        phase_age_s=max(0., state.boot_t-state.jp_t0),
        command_age_s=max(0., stamp-(e.started if e.mode != 'GROUND' else bridge._command_since)),
        lidar_age_s=float(e.estimate['lidar_age_s']),
        software_references=np.array([state.cmd_vel, state.cmd_turn, state.L_cur]),
        posture_reference=np.r_[reference.lengths_m, reference.roll_rad, reference.target_lengths_m, reference.target_roll_rad],
        jump_parameters=np.array([parameters.com_vz_limit_m_s, parameters.approach_speed_m_s,
            parameters.preparation_distance_m, parameters.commit_x_m-e.skill_frame.progress(e.estimate['position_world'])])
            if e.active_plan is not None else np.zeros(4),
        public_contact=np.asarray(e.contact_estimate['contact']).copy())


def actor_inputs(packet):
    keys = ACTOR_KEYS + (('mapped_terrain_entry',) if 'mapped_terrain_entry' in packet else ())
    return {key: packet[key] for key in keys}


def _inputs(frames, estimate, execution, waypoints, waypoint_valid, previous):
    now = float(estimate['time_s']); pose = terrain.checked_pose(estimate['pose_world'])
    if not np.isfinite(now) or now <= previous:
        raise ValueError('Strictly increasing public observation time required')
    shapes = dict(position_world=(3,), gyro=(3,), accel=(3,), velocity_world=(3,), joint_position=(2, 2),
        joint_velocity=(2, 2), wheel_angle=(2,), wheel_speed=(2,))
    for name, shape in shapes.items():
        value = np.asarray(estimate[name])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('Finite public proprioception required: '+name)
    if not np.array_equal(np.asarray(estimate['position_world']), pose[:3, 3]):
        raise ValueError('Public position and pose must share the same estimate')
    for key, allowed in (('skill', SKILLS), ('phase', PHASES), ('context', CONTEXTS), ('domain', DOMAINS), ('owner', OWNERS)):
        if execution[key] not in allowed:
            raise ValueError('Unknown current execution field: '+key)
    for key, shape in (('software_references', (3,)), ('posture_reference', (6,)), ('jump_parameters', (4,)),
                       ('public_contact', (2,)), ('executed_phases', (len(PHASES),))):
        value = np.asarray(execution[key])
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError('Finite executed references required: '+key)
    times = [execution[key] for key in ('phase_age_s', 'command_age_s')]
    if not np.isfinite(times).all() or min(times) < 0:
        raise ValueError('Nonnegative causal execution ages required')
    if np.isnan(execution['lidar_age_s']) or execution['lidar_age_s'] < 0:
        raise ValueError('Height-reference age must be nonnegative or unknown positive infinity')
    points = np.asarray(waypoints); valid = np.asarray(waypoint_valid)
    if points.shape != (2, 2) or valid.shape != (2,) or valid.dtype != np.bool_ or not np.isfinite(points).all():
        raise ValueError('Two finite public route commands and their valid mask required')
    current = [(float(t), p) for t, p in frames if now-terrain.MAX_AGE-1e-9 <= t <= now+1e-9]
    if any(t > now+1e-9 for t, _ in frames):
        raise ValueError('Future returns are not actor observations')
    points = np.concatenate([p for _, p in current]) if current else np.empty((0, 3))
    stamps = np.concatenate([np.full(len(p), t) for t, p in current]) if current else np.empty(0)
    return now, pose, points, stamps


def _surfaces(points, stamps, pose, now):
    local = (points-pose[:3, 3]) @ heading_rotation(pose)
    keep = ((local[:, 0] >= terrain.X_MIN) & (local[:, 0] < terrain.X_MAX) &
        (local[:, 1] >= terrain.Y_MIN) & (local[:, 1] < terrain.Y_MAX) & (now-stamps <= terrain.MAX_AGE+1e-9))
    ids = np.flatnonzero(keep); local = local[ids]
    cells = np.floor((local[:, :2]-[terrain.X_MIN, terrain.Y_MIN])/terrain.RESOLUTION).astype(int)
    cells = np.minimum(cells, np.array(terrain.SHAPE)-1)
    flat = cells[:, 0]*terrain.SHAPE[1]+cells[:, 1]
    heights = np.zeros((len(LAYERS), *terrain.SHAPE), np.float32)
    valid = np.zeros_like(heights, bool); ages = np.full_like(heights, terrain.MAX_AGE)
    selected = []
    for layer, condition in enumerate((np.ones(len(ids), bool), local[:, 2] < 0., local[:, 2] >= 0.)):
        candidates = np.flatnonzero(condition)
        if not len(candidates):
            continue
        z = local[candidates, 2] * (-1. if layer == 2 else 1.)
        order = candidates[np.lexsort((z, stamps[ids[candidates]], flat[candidates]))]
        chosen = order[np.r_[flat[order][1:] != flat[order][:-1], True]]
        indices = flat[chosen]
        heights[layer].flat[indices] = local[chosen, 2]
        valid[layer].flat[indices] = True
        ages[layer].flat[indices] = np.clip(now-stamps[ids[chosen]], 0., terrain.MAX_AGE)
        selected.extend(ids[chosen])
    return heights, valid, ages, np.unique(selected).astype(int)


def _execution_features(status):
    indicators = [np.eye(len(names))[names.index(status[key])] for key, names in
        (('skill', SKILLS), ('phase', PHASES), ('context', CONTEXTS), ('domain', DOMAINS), ('owner', OWNERS))]
    indicators.insert(2, status['executed_phases'])
    scalar_names = ('ground_reference_suspended', 'jump_triggered', 'jump_plan_present', 'prepare_pending', 'public_jump_ready',
        'executor_fault', 'phase_age_s', 'command_age_s')
    age = status['lidar_age_s']
    return np.concatenate([*indicators, [status[key] for key in scalar_names],
        [np.isfinite(age), min(age, REFERENCE_AGE_CLIP_S)], status['software_references'],
        status['posture_reference'], status['jump_parameters']]).astype(np.float32)
