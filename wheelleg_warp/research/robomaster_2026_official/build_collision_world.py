"""Complete CAD visuals plus native collision geometry, without whole-part convex filling.

Large low-polygon terrain uses 0.2mm surface prisms, preserving its exact slopes
and openings. Complex parts use MuJoCo's native mesh SDF; closed convex parts use
ordinary mesh collision. The original visual/LiDAR surfaces remain unchanged.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import argparse
import json
import math
import os
import struct
import time

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent
HALF_THICKNESS = .0001
COLLISION_DIRECTORY = ROOT / 'mujoco_full_map_collision_v8'
EXACT_SURFACE_PARTS = {153, 181, 183}
PRISM_FACES = np.array([[0, 2, 1], [3, 4, 5], [0, 1, 4], [0, 4, 3],
                        [1, 2, 5], [1, 5, 4], [2, 0, 3], [2, 3, 5]], np.int32)


def surface_prisms(vertices, faces):
    triangle = vertices[faces]
    normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    length = np.linalg.norm(normal, axis=1)
    keep = length > 1e-16
    triangle, normal = triangle[keep], normal[keep] / length[keep, None]
    vertices = np.concatenate([triangle - HALF_THICKNESS * normal[:, None],
                               triangle + HALF_THICKNESS * normal[:, None]], axis=1)
    return vertices, np.broadcast_to(PRISM_FACES, (len(vertices), 8, 3)).copy()


def add_collision(spec, name, meshname, kind, pos=(0., 0., 0.)):
    return spec.worldbody.add_geom(name=name, type=kind, meshname=meshname,
        pos=pos,
        contype=1, conaffinity=2, group=3, rgba=[.7, .3, .2, 0.],
        friction=[.8, .02, .001])


def add_mesh(spec, name, vertices, faces):
    # Local binary coordinates avoid XML decimal rounding flattening thin prisms.
    centre = vertices.mean(axis=0)
    path = COLLISION_DIRECTORY / 'collision_meshes' / (name + '.msh')
    path.parent.mkdir(exist_ok=True)
    with path.open('wb') as handle:
        handle.write(struct.pack('<4i', len(vertices), 0, 0, len(faces)))
        handle.write((vertices - centre).astype('<f4').tobytes())
        handle.write(faces.astype('<i4').tobytes())
    spec.add_mesh(name=name, file=str(path), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    return centre


def build_spec(*, merge_coplanar=False, remote_details=False):
    destination = COLLISION_DIRECTORY
    if merge_coplanar or remote_details:
        from .merge_collision_faces import build_merged_map
        if not (destination/'collision_spec.xml').is_file():
            build_spec()
        destination = build_merged_map()
        if remote_details:
            from .merge_remote_details import build_detail_map
            destination = build_detail_map()
    destination.mkdir(exist_ok=True)
    cache = destination / 'collision_spec.xml'
    if cache.exists():
        spec = mujoco.MjSpec.from_file(str(cache))
        configuration = json.loads((destination / 'conversion.json').read_text())
        for part in configuration['parts']:
            if part['method'] == 'native_mesh_sdf':
                mesh = spec.mesh(f'cad_{part["index"]:05d}')
                mesh.needsdf = True
                mesh.octree_maxdepth = part['sdf_octree_maxdepth']
        return spec, configuration
    classification = json.loads((ROOT / 'collision_classification.json').read_text())
    pruning = json.loads((ROOT / 'pruned_details.json').read_text())
    removed = set(pruning['removed_part_ids'])
    spec = mujoco.MjSpec.from_file(str(ROOT / 'pruned_map_preview/scene.xml'))
    spec.compiler.usethread = False
    records = []
    methods = Counter()
    for part in classification['parts']:
        index = part['index']
        if index in removed:
            continue
        base = f'cad_{index:05d}'
        category = part['category']
        extent = np.subtract(part['bounds_m'][1], part['bounds_m'][0])
        if index in EXACT_SURFACE_PARTS:
            method, count, depth = 'fixed_triangle_surface', 0, None
        elif category == 'closed_convex':
            add_collision(spec, base + '_contact', base, mujoco.mjtGeom.mjGEOM_MESH)
            method, count, depth = 'convex_mesh', 1, None
        elif max(extent) > 1. and part['triangles'] <= 2000:
            with np.load(ROOT / 'full_map_meshes' / part['file']) as data:
                prism, faces = surface_prisms(data['vertices'], data['triangles'])
            for k, (v, f) in enumerate(zip(prism, faces)):
                name = f'{base}_surface_{k}'
                centre = add_mesh(spec, name, v, f)
                add_collision(spec, name, name, mujoco.mjtGeom.mjGEOM_MESH, centre)
            method, count, depth = 'original_surface_prisms', len(prism), None
        elif category.startswith('planar_'):
            with np.load(ROOT / 'full_map_meshes' / part['file']) as data:
                v, f = data['vertices'], data['triangles']
            prism, faces = surface_prisms(v, f)
            name = base + '_thin_surface'
            if category == 'planar_convex':
                vertices = np.unique(prism.reshape(-1, 3), axis=0)
                hull = ConvexHull(vertices)
                # Vertex cloud is sufficient for this certified convex planar polygon.
                centre = vertices.mean(axis=0)
                spec.add_mesh(name=name, uservert=(vertices[hull.vertices]-centre).ravel().tolist(),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                add_collision(spec, name, name, mujoco.mjtGeom.mjGEOM_MESH, centre)
                method, count, depth = 'convex_thin_surface', 1, None
            else:
                # Separate prisms retain cutouts without requiring a signed-distance
                # approximation of a sub-millimetre-thick non-manifold union.
                for k, (vertices, triangles) in enumerate(zip(prism, faces)):
                    leaf = f'{name}_{k}'
                    centre = add_mesh(spec, leaf, vertices, triangles)
                    add_collision(spec, leaf, leaf, mujoco.mjtGeom.mjGEOM_MESH, centre)
                method, count, depth = 'planar_surface_prisms', len(prism), None
        else:
            mesh = spec.mesh(base)
            mesh.needsdf = True
            depth = max(4, min(5, int(math.ceil(math.log2(max(extent) / .002)))))
            mesh.octree_maxdepth = depth
            mesh.maxhullvert = 64  # SDF uses the original triangles, not this auxiliary hull.
            add_collision(spec, base + '_sdf', base, mujoco.mjtGeom.mjGEOM_SDF)
            method, count = 'native_mesh_sdf', 1
        records.append(dict(index=index, method=method, collision_geoms=count,
                            sdf_octree_maxdepth=depth, source_category=category))
        methods[method] += 1
        if index % 500 == 0:
            print({'parts_done': index + 1, 'methods': dict(methods)}, flush=True)
    configuration = dict(source_parts=len(classification['parts']), retained_parts=len(records), parts=records,
                         pruned_details_manifest='pruned_details.json',
                         collision_geoms=sum(r['collision_geoms'] for r in records),
                         surface_prism_half_thickness_m=HALF_THICKNESS,
                         sdf_cell_target_m=.002, sdf_maximum_depth=5,
                         exact_surface_parts=sorted(EXACT_SURFACE_PARTS),
                         retained_source_visuals_unchanged=True, geometry_qualified=False,
                         all_terrain_tasks_verified=False)
    (destination / 'conversion.json').write_text(json.dumps(configuration, indent=2) + '\n')
    spec.meshdir = str(ROOT / 'mujoco_full_map_preview/assets')
    cache.write_text(spec.to_xml())
    return spec, configuration


@lru_cache(maxsize=1)
def compile_world(with_robot=False, low_sensor=False, wave_friction=.8, *, merge_coplanar=False, remote_details=False):
    spec, configuration = build_spec(merge_coplanar=merge_coplanar, remote_details=remote_details)
    if with_robot:
        from wheelleg_warp.autonomy.tyre_design import build_spec as robot_spec
        registration = json.loads((ROOT / 'world_registration.json').read_text())
        robot = robot_spec('flat')
        if low_sensor:
            from .underpass import fit_sensor
            fit_sensor(robot)
        robot.compiler.usethread = False
        robot.delete(robot.geom('floor'))
        frame = robot.worldbody.add_frame(pos=registration['cad_to_simulation_translation_m'])
        robot.attach(spec, prefix='field_', frame=frame)
        # Legacy contact-proxy code needs an environment geom named floor.
        # Alias an existing CAD facet; no extra supporting plane is added.
        robot.geom('field_cad_00006_surface_0').name = 'floor'
        spec = robot
    translation = np.asarray(registration['cad_to_simulation_translation_m']) if with_robot else np.zeros(3)
    for part in configuration['parts']:
        if part['method'] != 'fixed_triangle_surface':
            continue
        index = part['index']
        with np.load(ROOT / 'full_map_meshes' / f'part_{index:05d}.npz') as data:
            vertices, triangles = data['vertices']+translation, data['triangles']
        prefix = 'field_' if with_robot else ''
        # Every vertex belongs to world: this is rigid terrain, not extra robot DOFs.
        spec.add_flex(name=f'{prefix}cad_{index:05d}_fixed_surface', dim=2, radius=HALF_THICKNESS,
                      vertbody=['world'], vert=vertices.ravel(), elem=triangles.ravel(), selfcollide=0,
                      contype=1, conaffinity=2, friction=[wave_friction if index in (153, 181) else .8, .02, .001],
                      group=3, rgba=[.7, .3, .2, 0.])
    if wave_friction != .8:
        configuration = dict(configuration, undulating_road_sliding_friction=wave_friction,
                             friction_override_parts=[153,181], friction_source='simulation experiment')
    print({'stage': 'compile_full_collision_world', 'collision_geoms': configuration['collision_geoms']}, flush=True)
    return spec.compile(), configuration


def load_robot_world(low_sensor=False, wave_friction=.8):
    """Use the compiled model directly; large-MJB serialization is not a runtime prerequisite."""
    # CAD geometry is identical between training routes. Reset the two road friction
    # coefficients before creating data instead of recompiling a 4 GB model per change.
    legacy = os.environ.get('WHEELLEG_MERGE_COPLANAR')
    version = os.environ.get('WHEELLEG_COLLISION_MAP', 'v10' if legacy is None else
                             ('v9' if legacy == '1' else 'v8'))
    if version not in ('v8', 'v9', 'v10', 'compact_v2'):
        raise ValueError(f'Unknown official collision map {version}')
    if version == 'compact_v2':
        from .build_compact_gpu_map import OUTPUT, compile_cpu_model
        model, data = compile_cpu_model(low_sensor=low_sensor)
        for part in (153, 181):
            geom = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,
                                     f'field_cad_{part:05d}_gpu_heightfield')
            if geom < 0:
                raise ValueError(f'Missing compact wave surface {part}')
            model.geom_friction[geom,0] = wave_friction
        configuration = json.loads((OUTPUT/'manifest.json').read_text())
        configuration['undulating_road_sliding_friction'] = wave_friction
        return model, data, configuration
    model, configuration = compile_world(with_robot=True, low_sensor=low_sensor,
                                         merge_coplanar=version == 'v9', remote_details=version == 'v10')
    for part in (153,181):
        flex = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_FLEX,f'field_cad_{part:05d}_fixed_surface')
        if flex < 0:
            raise ValueError(f'Missing official road surface {part}')
        model.flex_friction[flex,0] = wave_friction
    if version == 'v10':
        # The 1 mm CAD floor markings have a separate, load-bearing floor beneath them.
        for part in (232,233,234,298,299):
            geom = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,f'field_cad_{part:05d}_sdf')
            if geom < 0:
                raise ValueError(f'Missing CAD floor marking {part}')
            model.geom_contype[geom] = model.geom_conaffinity[geom] = 0
        configuration = dict(configuration, visual_only_floor_markings=[232,233,234,298,299])
    if wave_friction != .8:
        configuration = dict(configuration, undulating_road_sliding_friction=wave_friction,
                             friction_override_parts=[153,181], friction_source='simulation experiment')
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.keyframe('stand').id)
    mujoco.mj_forward(model, data)
    return model, data, configuration


def main():
    parser = argparse.ArgumentParser()
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--merge-coplanar', action='store_true', help='build the v9 map')
    variant.add_argument('--remote-details', action='store_true', help='build the v9-derived v10 map')
    parser.add_argument('--with-robot', action='store_true')
    args = parser.parse_args()
    started = time.time()
    model, configuration = compile_world(with_robot=args.with_robot, merge_coplanar=args.merge_coplanar,
                                         remote_details=args.remote_details)
    destination = ROOT / 'mujoco_robot_world' if args.with_robot else COLLISION_DIRECTORY
    if args.merge_coplanar:
        from .merge_collision_faces import DESTINATION
        destination = DESTINATION/('with_robot' if args.with_robot else 'without_robot')
    elif args.remote_details:
        from .merge_remote_details import DESTINATION
        destination = DESTINATION/('with_robot' if args.with_robot else 'without_robot')
    destination.mkdir(exist_ok=True)
    report = dict(source_parts=configuration['source_parts'], retained_parts=configuration['retained_parts'], model_geoms=model.ngeom, meshes=model.nmesh,
                  sdf_octree_nodes=model.noct, compile_and_build_s=time.time() - started,
                  robot_included=args.with_robot, actuators=model.nu,
                  model_buffer_bytes=model.nbuffer, binary_model_bytes=mujoco.mj_sizeModel(model),
                  physical_steps=0, collision_model_compiled=True,
                  collision_accuracy_verified=False, full_task_qualified=False)
    (destination / 'load_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report, flush=True)
    try:
        mujoco.mj_saveModel(model, str(destination / 'scene.mjb'))
        report['binary_model_saved'] = True
    except mujoco.FatalError as error:
        report['binary_model_saved'] = False
        report['binary_save_error'] = str(error)
    (destination / 'load_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()
