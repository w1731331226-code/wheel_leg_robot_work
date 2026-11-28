"""Compact full-field CAD surrogate for batched GPU training, not official scoring."""
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from copy import deepcopy
from functools import lru_cache

import numpy as np

from .build_collision_world import ROOT
from .build_gpu_training_map import OUTPUT as DETAILED, sparse_surface_boxes


OUTPUT = ROOT/'mujoco_gpu_training_v2'
# Original floor and wave border prevent lowered hfield cells from creating artificial seam pits.
EXACT_PARTS = (1, 6, 82, 112, 161, 170, 176, 188, 189, 305, 308, 314, 317, 321, 322, 323)


def hfield_file(path, heights):
    low, high = float(heights.min()), float(heights.max())
    data = ((heights-low)/(high-low)).astype('<f4')
    with path.open('wb') as stream:
        stream.write(struct.pack('<ii', *data.shape))
        stream.write(data.tobytes())
    return low, high


def build():
    OUTPUT.mkdir(exist_ok=True)
    reference = json.loads((DETAILED/'manifest.json').read_text())
    with np.load(ROOT/'terrain_navigation_layers.npz') as layers:
        origin, cell = layers['origin_m'], float(layers['resolution_m'])
        heights = (layers['world_floor_z_m']+layers['height_above_floor_m']).copy()
        top_parts = layers['part_id']
    finite = np.isfinite(heights)
    deep = float(heights[finite].min())-1.
    heights[~finite] = deep
    root = ET.Element('mujoco', model='RMUC2026_compact_CAD_GPU_training')
    ET.SubElement(root, 'compiler', angle='radian')
    asset = ET.SubElement(root, 'asset')
    world = ET.SubElement(root, 'worldbody')
    exact = ET.parse(ROOT/'mujoco_full_map_collision_v10/collision_spec.xml').getroot()
    root.find('compiler').set('meshdir', exact.find('compiler').get('meshdir'))
    meshes = {mesh.get('name'):mesh for mesh in exact.findall('asset/mesh')}
    exact_geoms = 0
    copied_meshes = set()
    for geom in exact.findall('worldbody/geom'):
        name = geom.get('name','')
        if not name.startswith('cad_') or int(name[4:9]) not in EXACT_PARTS or geom.get('contype') == '0':
            continue
        world.append(deepcopy(geom))
        exact_geoms += 1
        mesh = geom.get('mesh')
        if mesh and mesh not in copied_meshes:
            asset.append(deepcopy(meshes[mesh]))
            copied_meshes.add(mesh)
    heights[np.isin(top_parts, tuple(part for part in EXACT_PARTS if part != 170))] -= .05

    with np.load(ROOT/'terrain_prior.npz') as prior:
        cells = np.repeat(np.arange(len(prior['offsets'])-1), np.diff(prior['offsets']))
        ids, z, offsets = prior['part_id'], prior['z_m'], prior['offsets']
        for part in (170, 183):
            chosen = ids == part
            unique = np.unique(cells[chosen])
            for index in unique:
                start, end = prior['offsets'][index:index+2]
                surface_ids, surface_z = ids[start:end], z[start:end]
                layer = surface_z[surface_ids == part]
                below = surface_z[(surface_ids != part) & (surface_z < layer.min()-.002)]
                if len(below):
                    heights.ravel()[index] = below.max()
    parts = {item['index']:item for item in json.loads((ROOT/'collision_classification.json').read_text())['parts']}
    upstream, downstream = parts[161]['bounds_m'], parts[323]['bounds_m']
    x = origin[0]+(np.arange(heights.shape[0])+.5)*cell
    y = origin[1]+(np.arange(heights.shape[1])+.5)*cell
    gap = ((x[:,None] >= upstream[1][0]-.10) & (x[:,None] <= downstream[0][0]+.10)
           & (y[None,:] >= upstream[0][1]) & (y[None,:] <= upstream[1][1]))
    for i,j in np.argwhere(gap):
        index = np.ravel_multi_index((i,j),heights.shape)
        start,end = offsets[index:index+2]
        floor = z[start:end][ids[start:end] == 6]
        heights[i,j] = floor.max() if len(floor) else min(heights[i,j],-1.823)
    gap_cells = int(gap.sum())
    sparse = sparse_surface_boxes(world)

    waves = []
    centres_x = origin[0]+(np.arange(heights.shape[0])+.5)*cell
    centres_y = origin[1]+(np.arange(heights.shape[1])+.5)*cell
    for wave in reference['fixed_flex_replacements']['waves']:
        source = DETAILED/f"cad_{wave['part_id']:05d}.hfield"
        target = OUTPUT/source.name
        shutil.copy2(source, target)
        sx, sy, sz, base = wave['hfield_size_m']
        x, y, zmin = wave['geom_position_m']
        region = ((abs(centres_x[:,None]-x) <= sx) & (abs(centres_y[None,:]-y) <= sy))
        heights[region] = np.minimum(heights[region], zmin-.05)
        name = f"cad_{wave['part_id']:05d}_gpu_heightfield"
        ET.SubElement(asset, 'hfield', name=name, file=str(target),
                      size=' '.join(map(str, (sx,sy,sz,base))))
        ET.SubElement(world, 'geom', name=name, type='hfield', hfield=name,
                      pos=' '.join(map(str, (x,y,zmin))),
                      contype='1', conaffinity='2', friction='1.1 .02 .001')
        waves.append(wave['part_id'])

    ground = heights.T
    low, high = hfield_file(OUTPUT/'cad_global_ground.hfield', ground)
    nx, ny = heights.shape
    centre = origin+np.array([nx,ny])*cell/2
    size = [(nx-1)*cell/2,(ny-1)*cell/2,high-low,.1]
    ET.SubElement(asset, 'hfield', name='cad_global_ground', file=str(OUTPUT/'cad_global_ground.hfield'),
                  size=' '.join(map(str,size)))
    ET.SubElement(world, 'geom', name='cad_global_ground', type='hfield', hfield='cad_global_ground',
                  pos=' '.join(map(str, (centre[0],centre[1],low))),
                  contype='1', conaffinity='2', friction='.8 .02 .001')
    # This map renders its collision surfaces directly; there is no separate visual CAD layer.
    for geom in world.findall('geom'):
        geom.set('group', '0')
        rgba = geom.get('rgba', '.6 .65 .7 1').split()
        if geom.get('name', '').startswith('cad_00006_'):
            rgba = ['.6', '.65', '.7', '1']
        rgba[3] = '1'
        geom.set('rgba', ' '.join(rgba))
    output = OUTPUT/'collision_spec.xml'
    ET.ElementTree(root).write(output, encoding='utf-8', xml_declaration=True)
    manifest = dict(source='RMUC2026 original CAD terrain prior and v1 wave surfaces',training_only=True,
                    official_cpu_scene_unchanged=True,global_cell_m=cell,
                    global_grid_shape=[int(nx),int(ny)],global_height_range_m=[low,high],
                    wave_heightfield_parts=waves,exact_collision_parts=list(EXACT_PARTS),
                    exact_collision_geoms=exact_geoms,
                    fly_gap_base_cells=gap_cells,
                    sparse_183_boxes=sparse['rigid_cells'],collision_geoms=len(world.findall('geom')),
                    limitations='Critical CAD collision edges retained; global 5 cm terrain and thin-cell overhead remain approximations. Official CAD CPU physics is final acceptance.')
    (OUTPUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return output


@lru_cache(maxsize=2)
def compiled_model(low_sensor=False):
    import mujoco
    from wheelleg_warp.autonomy.tyre_design import build_spec
    from .underpass import fit_sensor

    field = mujoco.MjSpec.from_file(str(OUTPUT/'collision_spec.xml'))
    conversion = {part['index']:part for part in json.loads(
        (ROOT/'mujoco_full_map_collision_v10/conversion.json').read_text())['parts']}
    for part in EXACT_PARTS:
        record = conversion[part]
        if record['method'] == 'native_mesh_sdf':
            mesh = field.mesh(f'cad_{part:05d}')
            mesh.needsdf = True
            mesh.octree_maxdepth = record['sdf_octree_maxdepth']
    robot = build_spec('flat')
    if low_sensor:
        fit_sensor(robot)
    robot.delete(robot.geom('floor'))
    shift = json.loads((ROOT/'world_registration.json').read_text())['cad_to_simulation_translation_m']
    robot.attach(field, prefix='field_', frame=robot.worldbody.add_frame(pos=shift))
    robot.geom('field_cad_global_ground').name = 'floor'
    return robot.compile()


def compile_cpu_model(low_sensor=False):
    import mujoco

    model = compiled_model(low_sensor)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,model.keyframe('stand').id)
    mujoco.mj_forward(model,data)
    return model,data


def load_gpu_model():
    import mujoco_warp as mjw
    import warp as wp

    model,data = compile_cpu_model()
    with wp.ScopedDevice('cuda:0'):
        gpu_model = mjw.put_model(model)
        gpu_data = mjw.put_data(model,data,nworld=1,nconmax=128,njmax=512)
    return model,gpu_model,gpu_data


if __name__ == '__main__':
    print(build())
