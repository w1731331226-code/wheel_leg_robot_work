"""Fixed low-profile sensor packaging candidate and mapped crouch for the official road."""
import mujoco
import numpy as np

from wheelleg_warp.autonomy.ground_posture import TerrainFollowingReference
from wheelleg_warp.autonomy.known_field_jump import TASK_CRUISE_M_S
from wheelleg_warp.results.multiskill_execution.round219_moving_observation_20261102.posture import SmoothPostureReference

HOUSING = 'front_lidar_housing'
APERTURE = (.233, 0., .058)
HALF_SIZE = (.022, .020, .009)
HOUSING_CENTRE = (.209, 0., .048)
CROUCH = .115


def fit_sensor(spec):
    spec.site('front_lidar').pos = APERTURE
    # Housing is part of the chassis mass budget in this packaging candidate.
    spec.body('chassis').add_geom(name=HOUSING, type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=HOUSING_CENTRE, size=HALF_SIZE, mass=0., contype=2, conaffinity=1, group=1)


class MappedGroundReference(SmoothPostureReference):
    maximum_difference_m = .15


class CrouchReference(MappedGroundReference):
    minimum_length_m = CROUCH


class FieldPostureReference(CrouchReference):
    """Keep one posture owner through waves, jump handoffs and the tunnel."""
    def __init__(self):
        super().__init__()
        self.wave_tracking = False
        self._rates = np.zeros(2)

    def advance(self, dt):
        if self.wave_tracking:
            before = self._lengths.copy()
            super().advance(dt)
            rate = TerrainFollowingReference.maximum_radial_rate_m_s
            self._rates = np.clip((self._target_lengths-before)/.06, -rate, rate)
            self._lengths = before + dt*self._rates
        else:
            super().advance(dt)
            self._rates.fill(0.)

    def velocity_reference(self):
        return self._rates.copy(), 0.

    def set_wave_tracking(self, active):
        if self.wave_tracking and not active:
            self.set_target(self.target_lengths_m,self.target_roll_rad)
        self.wave_tracking = active


class TunnelPassage:
    """Track the body envelope along the travel direction through the official CAD170 roof."""
    def __init__(self, roof_xy, route):
        axis = route[-1] - route[0]
        self.axis = axis / np.linalg.norm(axis)
        self.side = np.array([-self.axis[1], self.axis[0]])
        self.entry, self.exit = np.min(roof_xy @ self.axis), np.max(roof_xy @ self.axis)
        self.sides = np.array([min(roof_xy @ self.side), max(roof_xy @ self.side)])
        self.low = False
        self.cleared = False

    def observe(self, estimate, on_approach):
        pose = estimate['pose_world']
        # Same full-body envelope as the clearance preview, rotated with the measured chassis.
        corners = np.array([[-.20,-.11],[-.20,.11],[.35,-.11],[.35,.11]]) @ pose[:2,:2].T + pose[:2,3]
        station, lateral = corners @ self.axis, corners @ self.side
        front_remaining = float(self.entry - max(station))
        tail_clear = float(min(station) - self.exit)
        if self.low and tail_clear > 0.:
            self.low, self.cleared = False, True
        available = (on_approach and not self.cleared and tail_clear <= 0.
                     and max(lateral) >= self.sides[0] and min(lateral) <= self.sides[1])
        speed = max(TASK_CRUISE_M_S, float(estimate['velocity_world'][:2] @ self.axis))
        if available and front_remaining <= .44*speed:
            self.low = True
        return dict(available=bool(available), front_remaining_m=front_remaining,
                    tail_clear_m=tail_clear, cleared=self.cleared)

def mapped_crouch(executor, goal, stamp):
    estimate = executor.estimate
    xy = estimate['position_world'][:2]
    delta = goal-xy
    if np.linalg.norm(delta) < .04:
        direction = estimate['pose_world'][:2, 0].copy()
    else:
        direction = delta.copy()
    direction /= np.linalg.norm(direction)
    left = np.array([-direction[1], direction[0]])
    reference = executor.reference_z
    # Front and rear extent include the physical sensor, lid and rear caster.
    # Keep the front extent plus the distance travelled during the crouch transition.
    speed = max(TASK_CRUISE_M_S, float(estimate['velocity_world'][:2] @ direction))
    front = .35 + .44*speed
    clearances = []
    for along in np.linspace(-.20, front, int(np.ceil((front+.20)/.06))+1):
        for lateral in (-.11, 0., .11):
            column = executor.global_map.terrain_at(xy+along*direction+lateral*left, reference, stamp)
            if column['support_height_m'] is None:
                return CROUCH, dict(source='official_CAD_prior', reason='unknown_overhead_clearance',
                                    dedicated_observation_action=False)
            clearances.append(column['clearance_m'])
    clearance = min(clearances, default=np.inf)
    return (CROUCH if clearance < .30 else .15), dict(source='official_CAD_prior',
        minimum_preview_clearance_m=float(clearance) if np.isfinite(clearance) else None,
        dedicated_observation_action=False)


def measure_roof_passage(terrain, poses, throat_xy, aperture=APERTURE, has_housing=True, time_s=0.):
    """Measure world-vertical clearance at the upper housing corners and aperture under CAD170."""
    from scipy.spatial.transform import Rotation
    local = np.array([[HOUSING_CENTRE[0]+sx*HALF_SIZE[0], sy*HALF_SIZE[1], HOUSING_CENTRE[2]+HALF_SIZE[2]]
                      for sx in (-1.,1.) for sy in (-1.,1.)]+[list(aperture)])
    if not has_housing:
        local = local[-1:]
    rotation = Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
    points = poses[:,None,:3]+np.einsum('nij,kj->nki',rotation,local)
    near = ((abs(points[:,:,0]-throat_xy[0])<.20)&(abs(points[:,:,1]-throat_xy[1])<.35))
    indices = np.flatnonzero(near.any(axis=1))
    column=terrain.query(throat_xy,time_s)
    roof=column['surface_heights_m'][column['surface_part_ids']==170]
    if not len(roof):
        raise ValueError('Official tunnel roof absent from CAD prior')
    floor_candidates=column['surface_heights_m'][
        (column['surface_heights_m']<roof.min()-.03)&(column['surface_normals_world'][:,2]>.95)]
    if not len(floor_candidates):
        raise ValueError('Official tunnel floor absent from CAD prior')
    floor_z=float(floor_candidates.max())
    minimum = np.full(len(local), np.inf)
    samples = np.zeros(len(local),int)
    for i in indices:
        for k in np.flatnonzero(near[i]):
            centre = points[i,k]
            # Start below the roof at known road elevation to retain signed clearance on intrusion.
            floor = terrain.raycast([centre[0],centre[1],floor_z+.06],[0.,0.,-1.])
            if not floor['valid']:
                continue
            hit = terrain.raycast(floor['point_world_m']+[0.,0.,.003],[0.,0.,1.])
            if hit['valid'] and hit['part_id']==170:
                minimum[k]=min(minimum[k],hit['point_world_m'][2]-centre[2])
                samples[k]+=1
    return dict(roof_samples_per_point=samples.tolist(), all_points_under_roof=bool((samples>0).all()),
                minimum_housing_roof_m=float(min(minimum[:-1])) if samples[:-1].any() else None,
                minimum_aperture_roof_m=float(minimum[-1]) if samples[-1] else None)
