"""CAD-derived rigid training map for MuJoCo Warp; CPU CAD remains authoritative."""
import json
import struct
import xml.etree.ElementTree as ET

import matplotlib.tri as mtri
import numpy as np
from scipy.spatial import cKDTree

from .build_collision_world import ROOT


SOURCE = ROOT/'mujoco_full_map_collision_v10/collision_spec.xml'
OUTPUT = ROOT/'mujoco_gpu_training_v1'
WAVE_PARTS = (153, 181)
HFIELD_CELL_M = .005


def wave_heightfield(part):
    with np.load(ROOT/'full_map_meshes'/f'part_{part:05d}.npz') as source:
        vertices, faces = source['vertices'], source['triangles']
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    upward = normals[:, 2]/np.maximum(np.linalg.norm(normals, axis=1), 1e-15) > .3
    used = np.unique(faces[upward])
    samples = vertices[used]
    xy, inverse = np.unique(np.round(samples[:, :2], 7), axis=0, return_inverse=True)
    height = np.full(len(xy), -np.inf)
    np.maximum.at(height, inverse, samples[:, 2])
    mapped = np.full(len(vertices), -1)
    mapped[used] = inverse
    triangles = mtri.Triangulation(xy[:, 0], xy[:, 1], mapped[faces[upward]])
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    x = np.linspace(lo[0], hi[0], int(np.ceil((hi[0]-lo[0])/HFIELD_CELL_M))+1)
    y = np.linspace(lo[1], hi[1], int(np.ceil((hi[1]-lo[1])/HFIELD_CELL_M))+1)
    xx, yy = np.meshgrid(x, y)
    query = np.column_stack((xx.ravel(), yy.ravel()))
    found = triangles.get_trifinder()(query[:, 0], query[:, 1])
    plane = triangles.calculate_plane_coefficients(height)
    surface = np.empty(len(query))
    valid = found >= 0
    surface[valid] = (plane[found[valid], 0]*query[valid, 0]
                      + plane[found[valid], 1]*query[valid, 1]
                      + plane[found[valid], 2])
    missing = ~valid
    if missing.any():
        surface[missing] = height[cKDTree(xy).query(query[missing])[1]]
    surface = surface.reshape(len(y), len(x))
    zmin, zmax = float(surface.min()), float(surface.max())
    data = ((surface-zmin)/(zmax-zmin)).astype('<f4')
    filename = OUTPUT/f'cad_{part:05d}.hfield'
    with filename.open('wb') as stream:
        stream.write(struct.pack('<ii', *data.shape))
        stream.write(data.tobytes())
    return dict(part_id=part,rows=len(y),columns=len(x),cell_m=[float(x[1]-x[0]),float(y[1]-y[0])],
                minimum_z_m=zmin,maximum_z_m=zmax,
                geom_position_m=[float((lo[0]+hi[0])/2),float((lo[1]+hi[1])/2),zmin],
                hfield_size_m=[float((hi[0]-lo[0])/2),float((hi[1]-lo[1])/2),zmax-zmin,.01],
                file=str(filename))


def sparse_surface_boxes(world):
    with np.load(ROOT/'terrain_prior.npz') as prior:
        origin, cell = prior['origin_m'], float(prior['resolution_m'])
        shape, offsets = prior['shape'], prior['offsets']
        ids, heights = prior['part_id'], prior['z_m']
        cells = np.repeat(np.arange(len(offsets)-1), np.diff(offsets))[ids == 183]
        z = heights[ids == 183]
    unique, inverse = np.unique(cells, return_inverse=True)
    top = np.full(len(unique), -np.inf)
    np.maximum.at(top, inverse, z)
    ij = np.column_stack(np.unravel_index(unique, shape))
    centres = origin+(ij+.5)*cell
    for index, ((x, y), height) in enumerate(zip(centres, top)):
        ET.SubElement(world, 'geom', name=f'cad_00183_gpu_cell_{index:04d}', type='box',
                      pos=f'{x:.9g} {y:.9g} {height-.0005:.9g}',
                      size=f'{cell/2:.9g} {cell/2:.9g} .0005',
                      contype='1', conaffinity='2', group='3', friction='.8 .02 .001')
    return dict(part_id=183,cell_m=cell,rigid_cells=len(unique),source='original CAD layered ray map',
                limitation='Sparse surface cell envelope is approximate; official CPU collision remains final acceptance')


def build():
    OUTPUT.mkdir(exist_ok=True)
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    root.set('model', 'RMUC2026_CAD_derived_GPU_training')
    world, asset = root.find('worldbody'), root.find('asset')
    visual = [geom for geom in world.findall('geom')
              if geom.get('contype') == '0' and geom.get('conaffinity') == '0']
    for geom in visual:
        world.remove(geom)
    waves = []
    for part in WAVE_PARTS:
        item = wave_heightfield(part)
        name = f'cad_{part:05d}_gpu_heightfield'
        ET.SubElement(asset, 'hfield', name=name, file=item['file'],
                      size=' '.join(map(str, item['hfield_size_m'])))
        ET.SubElement(world, 'geom', name=name, type='hfield', hfield=name,
                      pos=' '.join(map(str, item['geom_position_m'])),
                      contype='1', conaffinity='2', group='3', friction='1.1 .02 .001')
        waves.append(item)
    sparse = sparse_surface_boxes(world)
    referenced = {geom.get('mesh') for geom in root.findall('.//geom') if geom.get('mesh')}
    for mesh in asset.findall('mesh'):
        if mesh.get('name') not in referenced:
            asset.remove(mesh)
    output = OUTPUT/'collision_spec.xml'
    tree.write(output, encoding='utf-8', xml_declaration=True)
    manifest = dict(source=str(SOURCE),training_only=True,official_final_model_unchanged=True,
                    removed_visual_only_geoms=len(visual),retained_collision_geoms=sum(
                        geom.get('contype') != '0' for geom in world.findall('geom')),
                    fixed_flex_replacements=dict(waves=waves,sparse_surface=sparse),
                    geometry_notes='All other v10 collision geoms retained; original CAD visual and LiDAR prior remain separate.')
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output


def load_gpu_model():
    """Compile the CAD-derived map with the same robot, then transfer one world to CUDA."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from wheelleg_warp.autonomy.tyre_design import build_spec
    from .underpass import fit_sensor

    spec = mujoco.MjSpec.from_file(str(OUTPUT/'collision_spec.xml'))
    conversion = json.loads((ROOT/'mujoco_full_map_collision_v10/conversion.json').read_text())
    for part in conversion['parts']:
        if part['method'] == 'native_mesh_sdf':
            mesh = spec.mesh(f'cad_{part["index"]:05d}')
            mesh.needsdf = True
            mesh.octree_maxdepth = part['sdf_octree_maxdepth']
    robot = build_spec('flat')
    fit_sensor(robot)
    robot.compiler.usethread = spec.compiler.usethread = False
    robot.delete(robot.geom('floor'))
    shift = json.loads((ROOT/'world_registration.json').read_text())['cad_to_simulation_translation_m']
    frame = robot.worldbody.add_frame(pos=shift)
    robot.attach(spec, prefix='field_', frame=frame)
    robot.geom('field_cad_00006_surface_0').name = 'floor'
    model = robot.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.keyframe('stand').id)
    mujoco.mj_forward(model, data)
    with wp.ScopedDevice('cuda:0'):
        gpu_model = mjw.put_model(model)
        gpu_data = mjw.put_data(model, data, nworld=1, nconmax=128, njmax=512)
    return model, gpu_model, gpu_data


if __name__ == '__main__':
    print(build())
