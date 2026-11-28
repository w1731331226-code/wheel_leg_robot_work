"""Explicit rounded-annulus tyre proposal; original ellipsoid world is retained.

Dimensions and 100g mass are design targets, not measured material properties.
The simulator uses its convex collision hull; the CAD mesh keeps the inner bore.
"""
from pathlib import Path

import mujoco
import numpy as np

from wheelleg_warp.autonomy import world

RADIUS = .050
HALF_WIDTH = .0275
BORE_RADIUS = .0445
CORNER = .001
MASS = .100
AZIMUTHS = 128
MESH_NAME = 'rounded_annulus_100x55_fillet1'


def outer_radius(y):
    a = np.asarray(y)
    edge = np.maximum(abs(a)-(HALF_WIDTH-CORNER), 0.)
    if np.any(abs(a) > HALF_WIDTH+1e-12):
        raise ValueError('Axial coordinate outside tyre')
    return RADIUS-CORNER+np.sqrt(np.maximum(0., CORNER**2-edge**2))


def mass_properties(order=96):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    volume = spin = transverse = 0.
    cuts = (-HALF_WIDTH, -HALF_WIDTH+CORNER, HALF_WIDTH-CORNER, HALF_WIDTH)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        y = (lo+hi)/2+(hi-lo)/2*nodes; w = weights*(hi-lo)/2
        radius = outer_radius(y)
        area = np.pi*(radius**2-BORE_RADIUS**2)
        fourth = np.pi*(radius**4-BORE_RADIUS**4)
        volume += float(w@area)
        spin += float(w@(fourth/2))
        transverse += float(w@(fourth/4+y*y*area))
    density = MASS/volume
    return dict(volume_m3=volume, target_mass_kg=MASS, implied_density_kg_m3=density,
                inertia_kg_m2=[transverse*density, spin*density, transverse*density],
                density_is_design_requirement_not_material_measurement=True)


def mesh():
    theta = np.arange(AZIMUTHS)*2*np.pi/AZIMUTHS
    phi = np.linspace(0, np.pi/2, 9)
    positive_y = HALF_WIDTH-CORNER+CORNER*np.sin(phi)
    y = np.r_[-positive_y[::-1], positive_y]
    radii = outer_radius(y)
    vertices = [np.c_[r*np.cos(theta), np.full(AZIMUTHS, a), r*np.sin(theta)] for a, r in zip(y, radii)]
    vertices += [np.c_[BORE_RADIUS*np.cos(theta), np.full(AZIMUTHS, a), BORE_RADIUS*np.sin(theta)]
                 for a in (-HALF_WIDTH, HALF_WIDTH)]
    vertices = np.concatenate(vertices)
    faces = []
    for j in range(len(y)-1):
        for i in range(AZIMUTHS):
            k = (i+1)%AZIMUTHS
            faces += [(j*AZIMUTHS+i, (j+1)*AZIMUTHS+i, (j+1)*AZIMUTHS+k),
                      (j*AZIMUTHS+i, (j+1)*AZIMUTHS+k, j*AZIMUTHS+k)]
    inner = len(y)*AZIMUTHS
    for i in range(AZIMUTHS):
        k = (i+1)%AZIMUTHS
        faces += [(inner+i, inner+AZIMUTHS+k, inner+AZIMUTHS+i), (inner+i, inner+k, inner+AZIMUTHS+k)]
        for end in (0, 1):
            out = (len(y)-1)*AZIMUTHS if end else 0
            inside = inner+end*AZIMUTHS
            cap = [(out+i, inside+i, inside+k), (out+i, inside+k, out+k)]
            faces += cap if end else [tuple(reversed(f)) for f in cap]
    return vertices, np.asarray(faces, dtype=int)


def configure(spec):
    vertices, faces = mesh()
    spec.add_mesh(name=MESH_NAME, uservert=vertices.ravel().tolist(), userface=faces.ravel().tolist())
    properties = mass_properties()
    old_spin = world.hw.TIRE_MASS*world.hw.WHEEL_RADIUS**2
    old_transverse = old_spin/2+world.hw.TIRE_MASS*world.hw.WHEEL_WIDTH**2/12
    old_tyre = np.array([old_transverse, old_spin, old_transverse])
    for side in ('L', 'R'):
        body = spec.body('wheel'+side)
        body.inertia = np.asarray(body.inertia)-old_tyre+properties['inertia_kg_m2']
        for prefix in ('wheel_collide_', 'wheel_geom_'):
            geom = spec.geom(prefix+side)
            geom.type = mujoco.mjtGeom.mjGEOM_MESH
            geom.meshname = MESH_NAME
            geom.quat = [1, 0, 0, 0]
            geom.size = [1, 1, 1]
    return spec


def build_spec(scene='flat'):
    return configure(world.build_spec(scene))


def export_stl(path):
    """Export the closed annulus in millimetres for geometric CAD inspection."""
    vertices, faces = mesh(); vertices = vertices*1000
    with Path(path).open('w') as stream:
        stream.write('solid rounded_annulus_mm\n')
        for face in faces:
            points = vertices[face]
            normal = np.cross(points[1]-points[0], points[2]-points[0]); normal /= np.linalg.norm(normal)
            stream.write('facet normal '+' '.join(f'{v:.9g}' for v in normal)+'\nouter loop\n')
            for point in points:
                stream.write('vertex '+' '.join(f'{v:.9g}' for v in point)+'\n')
            stream.write('endloop\nendfacet\n')
        stream.write('endsolid rounded_annulus_mm\n')
