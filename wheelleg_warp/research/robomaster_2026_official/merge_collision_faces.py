"""Build an optional compact collision map from adjacent, coplanar CAD triangles."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

from .build_collision_world import HALF_THICKNESS, ROOT, COLLISION_DIRECTORY

DESTINATION = ROOT/'mujoco_full_map_collision_v9'
# Ends have opposite winding; the remaining eight triangles close the four side walls.
QUAD_FACES = [(0,2,1),(0,3,2),(4,5,6),(4,6,7)] + [
    face for i in range(4) for face in ((i,(i+1)%4,4+(i+1)%4),(i,4+(i+1)%4,4+i))]


def convex_pairs(vertices, faces):
    # Weld only exactly coincident CAD vertices. Prism indices skip degenerate triangles in v8.
    vertices, ids = np.unique(vertices, axis=0, return_inverse=True)
    faces = ids[faces]
    tri = vertices[faces]
    cross = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
    area2 = np.linalg.norm(cross,axis=1)
    keep = area2 > 1e-16
    faces, normals = faces[keep], cross[keep]/area2[keep,None]
    edges = defaultdict(list)
    for i,(a,b,c) in enumerate(faces):
        for u,v,tip in ((a,b,c),(b,c,a),(c,a,b)):
            edges[min(u,v),max(u,v)].append((i,u,v,tip))
    used = set()
    for edge in sorted(edges,key=lambda e: -np.linalg.norm(vertices[e[1]]-vertices[e[0]])):
        sides = edges[edge]
        if len(sides)!=2:
            continue
        (i,a,b,c),(j,u,v,d) = sides
        if i in used or j in used or u!=b or v!=a or np.linalg.norm(normals[i]-normals[j])>1e-10:
            continue
        quad = vertices[[a,d,b,c]]
        n = normals[i]
        if abs((quad[1]-quad[0])@n)>1e-10:
            continue
        delta = np.roll(quad,-1,axis=0)-quad
        if not np.all(np.cross(delta,np.roll(delta,-1,axis=0))@n>1e-16):
            continue
        used.update((i,j))
        yield i,j,quad,n


def numbers(values):
    return ' '.join(format(float(x),'.17g') for x in np.asarray(values).flat)


def build_merged_map():
    if (DESTINATION/'collision_spec.xml').is_file():
        return DESTINATION
    xml = ET.parse(COLLISION_DIRECTORY/'collision_spec.xml')
    report = json.loads((COLLISION_DIRECTORY/'conversion.json').read_text())
    asset, world = xml.find('asset'), xml.find('worldbody')
    meshes = {e.get('name'):e for e in asset.findall('mesh')}
    geoms = {e.get('name'):e for e in world.findall('geom')}
    removed = set()
    old_total = report['collision_geoms']
    changes = {}
    for part in report['parts']:
        method = part['method']
        if method not in ('original_surface_prisms','planar_surface_prisms'):
            continue
        prefix = f"cad_{part['index']:05d}_" + ('surface_' if method=='original_surface_prisms' else 'thin_surface_')
        merged = []
        with np.load(ROOT/'full_map_meshes'/f"part_{part['index']:05d}.npz") as source:
            for i,j,quad,normal in convex_pairs(source['vertices'],source['triangles']):
                first, second = prefix+str(i),prefix+str(j)
                def contact_settings(e):
                    return {k:v for k,v in e.attrib.items() if k not in ('name','mesh','pos','quat')}
                if contact_settings(geoms[first])!=contact_settings(geoms[second]):
                    continue
                if any(geoms[key].get('quat','1 0 0 0')!='1 0 0 0' for key in (first,second)):
                    raise ValueError('Unexpected transformed CAD prism')
                centre = quad.mean(axis=0)
                local = quad-centre
                shell = np.vstack((local-HALF_THICKNESS*normal, local+HALF_THICKNESS*normal))
                mesh = meshes[first]
                del mesh.attrib['file']
                mesh.attrib.pop('content_type',None)
                mesh.set('vertex',numbers(shell))
                mesh.set('face',' '.join(str(k) for f in QUAD_FACES for k in f))
                geoms[first].set('pos',numbers(centre))
                removed.add(second)
                merged.append((int(i),int(j)))
        if merged:
            changes[prefix]=merged
            part['collision_geoms']-=len(merged)
    for parent in (asset,world):
        parent[:] = [e for e in parent if e.get('name') not in removed]
    report.update(collision_geoms=sum(p['collision_geoms'] for p in report['parts']),
                  source_collision_geoms=old_total,merged_pairs=len(removed),geometry_qualified=False,
                  all_terrain_tasks_verified=False,revision_reason='Merge same-part coplanar convex pairs from original CAD',
                  source_variant=COLLISION_DIRECTORY.name)
    assert report['collision_geoms']==old_total-len(removed)
    assert world.find("geom[@name='cad_00006_surface_0']") is not None
    with TemporaryDirectory(dir=ROOT) as temp:
        stage=Path(temp)/'map'
        stage.mkdir()
        xml.write(stage/'collision_spec.xml',encoding='utf-8',xml_declaration=True)
        (stage/'merged_pairs.json').write_text(json.dumps(changes,separators=(',',':'))+'\n')
        (stage/'conversion.json').write_text(json.dumps(report,indent=2)+'\n')
        try:
            stage.rename(DESTINATION)
        except OSError:
            if not (DESTINATION/'collision_spec.xml').is_file():
                raise
    return DESTINATION


if __name__=='__main__':
    path=build_merged_map()
    report=json.loads((path/'conversion.json').read_text())
    print(path,report['source_collision_geoms'],report['merged_pairs'],report['collision_geoms'])
