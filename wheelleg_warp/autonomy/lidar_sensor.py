"""Instantaneous spherical 3D LiDAR scan; robot occlusion remains occlusion."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'wheelleg_ppo/tools'))
import hardware_profile as hw

# Same model entry as ppo_env/native; the former depth prototype used a different XML.
XML = ROOT / 'wheelleg_ppo/xml/wheelleg.xml'
SITE = 'front_lidar'
MOUNT = np.array([.075, 0., .12])
NEAR, FAR = .1, 5.
AZIMUTH = np.linspace(-np.pi, np.pi, 720, endpoint=False)
ELEVATION = np.deg2rad(np.linspace(-60., 30., 32))
_az, _el = np.meshgrid(AZIMUTH, ELEVATION)
DIRECTIONS = np.stack([np.cos(_el) * np.cos(_az), np.cos(_el) * np.sin(_az),
                       np.sin(_el)], axis=-1)


def add_lidar(spec):
    spec.body('chassis').add_site(name=SITE, pos=MOUNT, size=[.005, .005, .005])


def scan(model, data):
    """Return range and XYZ in sensor frame (x forward, y left, z up), in metres.

    Invalid includes no return, out of range, and a first hit on the robot itself.
    No second ray is cast through these surfaces. No geometry labels enter the packet.
    """
    sensor_id = model.site(SITE).id
    origin = data.site_xpos[sensor_id]
    rotation = data.site_xmat[sensor_id].reshape(3, 3)
    directions_world = np.ascontiguousarray(DIRECTIONS.reshape(-1, 3) @ rotation.T)
    count = len(directions_world)
    geoms = np.full(count, -1, dtype=np.int32)
    distances = np.full(count, -1., dtype=np.float64)
    mujoco.mj_multiRay(model, data, origin, directions_world.ravel(), None, True, -1,
                      geoms, distances, None, count, FAR)
    chassis = model.body('chassis').id
    robot_bodies = np.zeros(model.nbody, dtype=bool)
    for body in range(1, model.nbody):
        robot_bodies[body] = body == chassis or robot_bodies[model.body_parentid[body]]
    hit = geoms >= 0
    self_hit = np.zeros(count, dtype=bool)
    self_hit[hit] = robot_bodies[model.geom_bodyid[geoms[hit]]]
    valid = hit & ~self_hit & np.isfinite(distances) & (distances >= NEAR) & (distances <= FAR)
    distances[~valid] = np.nan
    ranges = distances.astype(np.float32).reshape(DIRECTIONS.shape[:2])
    return dict(ranges_m=ranges, valid=valid.reshape(ranges.shape),
                points_sensor_m=(DIRECTIONS * ranges[..., None]).astype(np.float32),
                time_s=np.array(data.time, dtype=np.float64))


def check_independent_rays(model, data, packet):
    sensor = model.site(SITE).id
    rotation = data.site_xmat[sensor].reshape(3, 3)
    valid_indices = np.argwhere(packet['valid'])
    assert len(valid_indices) > 24, 'Fixture must produce enough environmental returns'
    selected = valid_indices[np.linspace(0, len(valid_indices) - 1, 24, dtype=int)]
    errors = []
    for row, column in selected:
        geom = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(model, data, data.site_xpos[sensor],
            rotation @ DIRECTIONS[row, column], None, True, -1, geom)
        errors.append(abs(float(packet['ranges_m'][row, column]) - distance))
    assert max(errors) < 1e-5, f'Batch/single ray distance mismatch: {max(errors)}'
    return dict(checked_pixels=len(errors), max_range_error_m=max(errors))


def preview(output):
    output.mkdir(parents=True, exist_ok=False)
    try:
        spec = mujoco.MjSpec.from_file(str(XML))
        hw.configure_spec(spec)
        add_lidar(spec)
        spec.worldbody.add_geom(name='low_threshold', type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[1.1, 0, .015], size=[.12, .45, .015], rgba=[.9, .35, .1, 1])
        spec.worldbody.add_geom(name='side_obstacle', type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[1.9, .55, .25], size=[.18, .2, .25], rgba=[.15, .4, .9, 1])
        model = spec.compile()
        data = mujoco.MjData(model)
        frames, packets = [], []
        for pitch_deg in (0, -10, 10):
            mujoco.mj_resetDataKeyframe(model, data, model.keyframe('stand').id)
            pitch = np.deg2rad(pitch_deg)
            data.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
            mujoco.mj_forward(model, data)
            packet = scan(model, data)
            checks = check_independent_rays(model, data, packet)
            assert np.isnan(packet['points_sensor_m'][~packet['valid']]).all()
            assert np.allclose(np.linalg.norm(packet['points_sensor_m'][packet['valid']], axis=1),
                               packet['ranges_m'][packet['valid']], atol=1e-6)
            filename = f'pitch_{pitch_deg:+d}.npz'
            np.savez_compressed(output / filename, **packet)
            # Ground-truth transform is used only for fixture coverage diagnostics.
            sensor_id = model.site(SITE).id
            world_points = (packet['points_sensor_m'][packet['valid']]
                            @ data.site_xmat[sensor_id].reshape(3, 3).T + data.site_xpos[sensor_id])
            coverage = {}
            for name in ('low_threshold', 'side_obstacle'):
                geom = model.geom(name).id
                inside = np.abs(world_points - data.geom_xpos[geom]) <= model.geom_size[geom] + 1e-5
                coverage[name] = int(np.all(inside, axis=1).sum())
            frames.append(dict(pitch_deg=pitch_deg, frame=filename,
                valid_returns=int(packet['valid'].sum()), fixture_aabb_returns=coverage, **checks))
            packets.append(packet)
        assert not np.allclose(packets[0]['ranges_m'], packets[1]['ranges_m'], equal_nan=True)
        assert not np.allclose(packets[0]['ranges_m'], packets[2]['ranges_m'], equal_nan=True)

        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(12, 7), constrained_layout=True)
        cmap = plt.get_cmap('viridis').copy()
        cmap.set_bad('#d6d6d6')
        for i, packet in enumerate(packets):
            ax = fig.add_subplot(2, 3, i + 1)
            im = ax.imshow(packet['ranges_m'], origin='lower', aspect='auto',
                           extent=[-180, 180, -60, 30], vmin=NEAR, vmax=FAR, cmap=cmap)
            ax.set_title(f'Body pitch {frames[i]["pitch_deg"]:+d} deg')
            ax.set_xlabel('Azimuth (deg)')
            ax.set_ylabel('Elevation (deg)')
            ax3 = fig.add_subplot(2, 3, i + 4, projection='3d')
            points = packet['points_sensor_m'][packet['valid']][::3]
            ax3.scatter(*points.T, c=np.linalg.norm(points, axis=1), s=.3,
                        vmin=NEAR, vmax=FAR, cmap=cmap)
            ax3.set(xlim=(-3, 3), ylim=(-3, 3), zlim=(-1.5, 1.5),
                    xlabel='Forward x (m)', ylabel='Left y (m)', zlabel='Up z (m)')
        fig.colorbar(im, ax=fig.axes[:], shrink=.65, label='Range (m); grey = invalid / occluded')
        fig.savefig(output / 'preview.png', dpi=140, bbox_inches='tight')
        plt.close(fig)
        sources = [Path(__file__), XML, Path(hw.__file__)]
        summary = dict(status='passed', scope='instantaneous geometric LiDAR only',
            physics_steps=0, learning_updates=0, mujoco_version=mujoco.__version__,
            sensor=dict(type='3D_LiDAR', implementation='CPU mj_multiRay',
                mount_body='chassis', mount_position_m=MOUNT.tolist(),
                azimuth_count=len(AZIMUTH), horizontal_fov_deg=360,
                vertical_channels=len(ELEVATION), vertical_angles_deg=np.rad2deg(ELEVATION).tolist(),
                range_m=[NEAR, FAR], range_convention='Euclidean distance',
                frame='sensor: x forward, y left, z up', extrinsic_rotation='identity',
                self_occlusion='first hit retained as occlusion, robot returns masked',
                timing='instantaneous snapshot at time_s; no spinning-motion model'),
            frames=frames,
            all_fixture_obstacles_visible_each_pose=all(all(f['fixture_aabb_returns'].values()) for f in frames),
            limitations=['No noise, reflectivity, dropout, motion distortion or transport delay',
                'No local elevation mapping, state estimation or policy integration',
                'Generic simulation design; no physical LiDAR model or mounting mass selected'],
            source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sources})
        (output / 'verification.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(summary, ensure_ascii=False))
    except Exception:
        (output / 'failure.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New evidence directory; never overwrite')
    preview(parser.parse_args().output)
