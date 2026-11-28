"""Connect official ground task endpoints on the registered static CAD grid."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, distance_transform_edt

from wheelleg_warp.autonomy.terrain_navigation import astar


FOOTPRINT_RADIUS_M = .30


@lru_cache(maxsize=1)
def connector_grid(root):
    with np.load(root/'terrain_navigation_layers.npz') as layers:
        origin = layers['origin_m']
        cell = float(layers['resolution_m'])
        height = layers['world_floor_z_m'] + layers['height_above_floor_m']
        slope = layers['slope_deg']
        part_id = layers['part_id']
    # Ground transit only. Stairs, walls and drop-offs require a separate skill.
    known = np.isfinite(height)
    surface = np.where(known, height, 0.)
    relief = maximum_filter(surface, 3) - minimum_filter(surface, 3)
    usable = known & (slope <= 25.) & (relief < .075)
    # The exposed side edges of CAD19/37 caught a wheel stator on a nominally clear rolling route.
    usable &= ~np.isin(part_id, (19, 37))
    with np.load(root/'terrain_prior.npz') as prior:
        count = np.diff(prior['offsets'])
        floor = np.repeat(surface.ravel(), count)
        z = prior['z_m']
        ids = np.repeat(np.arange(surface.size), count)
        occupied = np.zeros(surface.size, bool)
        occupied[ids[(z > floor + .03) & (z < floor + .36)]] = True
    usable &= ~occupied.reshape(usable.shape)
    clearance = distance_transform_edt(usable)*cell
    cost = np.where(clearance >= FOOTPRINT_RADIUS_M + cell/np.sqrt(2), 1. + .12/np.maximum(clearance, cell), np.inf)

    return origin, cell, cost


def clear_segment(grid, a, b):
    origin, cell, cost = grid
    samples = np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)/(.25*cell)))+1))
    ij = np.floor((samples-origin)/cell).astype(int)
    if (ij < 0).any() or (ij >= cost.shape).any():
        return False
    return np.isfinite(cost[ij[:, 0], ij[:, 1]]).all()


@lru_cache(maxsize=1)
def _flat_grid_cad(root):
    origin, cell, cost = connector_grid(root)
    with np.load(root/'terrain_navigation_layers.npz') as layers:
        z = layers['world_floor_z_m'] + layers['height_above_floor_m']
        relief = maximum_filter(z, 3) - minimum_filter(z, 3)
        flat = np.isfinite(z) & (layers['slope_deg'] <= 3.) & (relief <= .015)
    room = distance_transform_edt(flat) * cell
    flat_cost = np.where(room >= FOOTPRINT_RADIUS_M + cell/np.sqrt(2), cost, np.inf)
    flat_cost.setflags(write=False)
    return origin, cell, flat_cost


def flat_cruise_grid(root, translation):
    origin, cell, cost = _flat_grid_cad(root)
    return origin+translation, cell, cost


def passed_connector_corner(grid, position, previous, corner, following):
    # Past the incoming finish line, a clear forward continuation can replace chasing the corner.
    offset = position-corner
    return (offset @ (corner-previous) > 0. and offset @ offset <= FOOTPRINT_RADIUS_M**2
            and clear_segment(grid, position, following))


def ground_connector(root, start, finish):
    grid = connector_grid(root)
    origin, cell, cost = grid
    def index(xy):
        return tuple(np.floor((xy-origin)/cell).astype(int))

    nodes = astar(cost, index(start), index(finish))
    if nodes is None:
        raise ValueError('No footprint-clear ground connector between official task endpoints')
    points = np.vstack((start, origin+(nodes[1:-1]+.5)*cell, finish))

    waypoints = [points[0]]
    anchor = 0
    while anchor < len(points)-1:
        for end in range(len(points)-1, anchor, -1):
            if clear_segment(grid, points[anchor], points[end]):
                waypoints.append(points[end])
                anchor = end
                break
        else:
            raise ValueError('CAD grid path contains an uncleared diagonal')
    return np.asarray(waypoints)
