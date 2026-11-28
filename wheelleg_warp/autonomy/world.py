"""New-task worlds with robot/environment collisions and a genuinely unsupported gap."""
import mujoco

from wheelleg_warp.autonomy.lidar_sensor import XML, add_lidar, hw

ROBOT_GEOMS = (
    'chassis_box', 'chassis_lid',
    'motor_alphaL', 'motor_betaL', 'motor_alphaR', 'motor_betaR',
    'thighA_L', 'thighB_L', 'shankA_L', 'shankB_L',
    'thighA_R', 'thighB_R', 'shankA_R', 'shankB_R',
    'wheel_stator_L', 'wheel_stator_R', 'wheel_collide_L', 'wheel_collide_R',
    'caster_front', 'caster_back',
)
SCENES = ('flat', 'threshold', 'gap')
GAP_CENTER, GAP_WIDTH = 1.1, .15
LIDAR_MOUNT = (.22, 0., .12)


def build_spec(scene='flat'):
    """Construct an independent spec; source XML and historical control stay untouched.

    Robot geoms collide with the environment, not with overlapping mechanism links.
    This covers environment contact on the supplied model shapes, not CAD accuracy
    or robot self-collision. Wheel display cylinders duplicate the ellipsoid contact
    geometry and remain visual only.
    """
    if scene not in SCENES:
        raise ValueError(f'Unknown development scene: {scene}')
    spec = mujoco.MjSpec.from_file(str(XML))
    hw.configure_spec(spec)
    add_lidar(spec)
    # Forward mounting clears the chassis shadow in the declared pitch fixtures.
    spec.site('front_lidar').pos = LIDAR_MOUNT
    for name in ROBOT_GEOMS:
        geom = spec.geom(name)
        geom.contype, geom.conaffinity, geom.group = 2, 1, 1
    for side in ('L', 'R'):
        visual = spec.geom('wheel_geom_' + side)
        visual.contype = visual.conaffinity = 0
        visual.group = 1
    floor = spec.geom('floor')
    floor.contype, floor.conaffinity = 1, 2
    if scene == 'threshold':
        spec.worldbody.add_geom(name='threshold', type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[1.1, 0, .015], size=[.12, .45, .015],
            contype=1, conaffinity=2, friction=[.8, .02, .001],
            rgba=[.9, .35, .1, 1])
    elif scene == 'gap':
        spec.delete(floor)
        edges = ((-4., GAP_CENTER - GAP_WIDTH / 2),
                 (GAP_CENTER + GAP_WIDTH / 2, 6.))
        for name, (start, end) in zip(('floor', 'far_floor'), edges):
            spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=[(start + end) / 2, 0, -.1], size=[(end - start) / 2, 3., .1],
                contype=1, conaffinity=2, friction=[.8, .02, .001], material='plane')
    return spec


def load_world(scene='flat'):
    model = build_spec(scene).compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.keyframe('stand').id)
    mujoco.mj_forward(model, data)
    return model, data
