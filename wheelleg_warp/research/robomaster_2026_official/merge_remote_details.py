"""Further combine convex coplanar faces on small off-route CAD fittings."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

from .build_collision_world import HALF_THICKNESS, ROOT
from .merge_collision_faces import build_merged_map, numbers

DESTINATION = ROOT / 'mujoco_full_map_collision_v10'
TASK_PARTS = {1, 6, 82, 151, 152, 153, 159, 160, 161, 162, 163, 170, 181, 183, 230, 314, 322, 323}


def route_segments():
    from .run_navigation import SEQUENCES, combined_route
    tasks = {t['id']: t for t in json.loads((ROOT/'NAVIGATION_TASKS.json').read_text())['tasks']}
    routes = [t['waypoints_cad_xy_m'] for t in tasks.values()]
    routes += [combined_route(name, tasks)['waypoints_cad_xy_m'] for name in SEQUENCES]
    routes.append([[-5.55, -1.05], [-5.55, -3.40]])  # Manual flat-jump run.
    start = np.concatenate([r[:-1] for r in routes])
    delta = np.concatenate([r[1:] for r in routes]) - start
    moving = np.any(delta != 0, axis=1)
    return start[moving], delta[moving]


def patches(vertices, triangles, pairs):
    vertices, ids = np.unique(vertices, axis=0, return_inverse=True)
    triangles = ids[triangles]
    xyz = vertices[triangles]
    cross = np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    valid = area2 > 1e-16
    triangles, normals, area2 = triangles[valid], cross[valid]/area2[valid, None], area2[valid]
    polys = {i: list(face) for i, face in enumerate(triangles)}
    members = {i: [i] for i in polys}

    def edges(poly):
        return list(zip(poly, poly[1:]+poly[:1]))

    def join(i, j, edge):
        a, b = edge
        left, right = polys[i], polys[j]
        u, v = left.index(b), right.index(a)
        return left[u:]+left[:u]+(right[v:]+right[:v])[1:-1]

    # Reconstruct the exact patches present in v9 before considering larger unions.
    for i, j in pairs:
        edge, = set(edges(polys[i])) & {(b, a) for a, b in edges(polys[j])}
        polys[i] = join(i, j, edge)
        del polys[j]

    while True:
        owners = defaultdict(list)
        for i, poly in polys.items():
            for a, b in edges(poly):
                owners[min(a, b), max(a, b)].append((i, a, b))
        used = set()
        for sides in owners.values():
            if len(sides) != 2:
                continue
            (i, a, b), (j, u, v) = sides
            if i == j or i in used or j in used or (u, v) != (b, a):
                continue
            if np.linalg.norm(normals[i]-normals[j]) > 1e-10:
                continue
            poly = join(i, j, (a, b))
            if len(set(poly)) != len(poly):
                continue
            points = vertices[poly]
            if np.max(np.abs((points-points[0]) @ normals[i])) > 1e-10:
                continue
            # All vertices must lie in every interior half-plane. Shared edges
            # therefore cannot bridge a concavity or span an opening.
            side = np.roll(points, -1, axis=0)-points
            inward = np.cross(normals[i], side)
            if np.min(np.einsum('ijk,ik->ij', points[None, :, :]-points[:, None, :],
                                inward/np.linalg.norm(inward, axis=1)[:, None])) < -1e-12:
                continue
            polys[i] = poly
            del polys[j]
            members[i].extend(members.pop(j))
            used.update((i, j))
        if not used:
            break

    paired = dict(pairs)
    for i, poly in polys.items():
        if len(members[i]) == 1:
            continue
        points, n = vertices[poly], normals[i]
        hull = ConvexHull(np.delete(points-points[0], np.argmax(np.abs(n)), axis=1))
        corners = points[hull.vertices]
        # An area check against the original triangles also detects a filled hole.
        source = members[i]+[paired[k] for k in members[i] if k in paired]
        projected = hull.volume/np.max(np.abs(n))
        assert np.isclose(projected, area2[source].sum()/2, rtol=1e-9, atol=1e-16)
        yield members[i], corners, n


def build_detail_map():
    if (DESTINATION/'collision_spec.xml').is_file():
        return DESTINATION
    source = build_merged_map()
    xml = ET.parse(source/'collision_spec.xml')
    report = json.loads((source/'conversion.json').read_text())
    pairs = json.loads((source/'merged_pairs.json').read_text())
    geometry = json.loads((ROOT/'collision_classification.json').read_text())
    bounds = {p['index']: np.array(p['bounds_m']) for p in geometry['parts']}
    with np.load(ROOT/'terrain_prior.npz') as prior:
        protected = TASK_PARTS | set(np.unique(prior['part_id']))
    start, delta = route_segments()
    length2 = (delta*delta).sum(axis=1)
    asset, world = xml.find('asset'), xml.find('worldbody')
    meshes = {m.get('name'): m for m in asset.findall('mesh')}
    geoms = {g.get('name'): g for g in world.findall('geom')}
    removed, changes = set(), {}
    for part in report['parts']:
        i = part['index']
        if part['method'] != 'planar_surface_prisms' or i in protected:
            continue
        size = np.ptp(bounds[i], axis=0)
        if size.max() > .60:
            continue
        offset = bounds[i].mean(axis=0)[:2]-start
        t = np.clip((offset*delta).sum(axis=1)/length2, 0, 1)
        distance = np.linalg.norm(offset-t[:, None]*delta, axis=1).min()-np.linalg.norm(size[:2])/2
        if distance < 1.0:
            continue
        prefix = f'cad_{i:05d}_thin_surface_'
        groups = []
        with np.load(ROOT/'full_map_meshes'/f'part_{i:05d}.npz') as data:
            for ids, corners, normal in patches(data['vertices'], data['triangles'], pairs.get(prefix, [])):
                names = [prefix+str(k) for k in ids]
                geom = geoms[names[0]]
                settings = {k: v for k, v in geom.attrib.items() if k not in ('mesh', 'name', 'pos', 'quat')}
                assert all({k: v for k, v in geoms[n].attrib.items() if k not in ('mesh','name','pos','quat')} == settings
                           for n in names)
                assert all(geoms[n].get('quat', '1 0 0 0') == '1 0 0 0' for n in names)
                assert geom.get('group') == '3'
                centre = corners.mean(axis=0)
                local = corners-centre
                shell = np.vstack((local-HALF_THICKNESS*normal, local+HALF_THICKNESS*normal))
                mesh = meshes[names[0]]
                for k in ('file','content_type','face'):
                    mesh.attrib.pop(k, None)
                mesh.set('vertex', numbers(shell))
                geom.set('pos', numbers(centre))
                removed.update(names[1:])
                groups.append(ids)
        if groups:
            part['collision_geoms'] -= sum(len(g)-1 for g in groups)
            changes[i] = dict(route_clearance_lower_bound_m=distance, groups=groups)
    for parent in (asset, world):
        parent[:] = [e for e in parent if e.get('name') not in removed]
    old_total = report['collision_geoms']
    total = sum(p['collision_geoms'] for p in report['parts'])
    assert total == old_total-len(removed) and total < old_total
    report.update(source_variant=source.name, source_collision_geoms=old_total, collision_geoms=total,
                  revision_reason='Combine convex coplanar collision patches on remote CAD fittings',
                  remote_parts_changed=len(changes), remote_geoms_removed=len(removed))
    with TemporaryDirectory(dir=ROOT) as temp:
        stage = Path(temp)/'map'
        stage.mkdir()
        xml.write(stage/'collision_spec.xml', encoding='utf-8', xml_declaration=True)
        for name, obj in [('remote_groups', changes), ('conversion', report)]:
            (stage/f'{name}.json').write_text(json.dumps(obj, indent=2)+'\n')
        try:
            stage.rename(DESTINATION)
        except OSError:
            if not (DESTINATION/'collision_spec.xml').is_file():
                raise
    return DESTINATION


if __name__ == '__main__':
    print(build_detail_map())
