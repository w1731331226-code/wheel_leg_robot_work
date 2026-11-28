"""Plan a rolling-entry assisted hop over the original highland edge onto its lower shelf."""
import numpy as np


def threshold_geometry(terrain, route):
    forward = route[-1]-route[0]
    forward /= np.linalg.norm(forward)
    left = np.array([-forward[1], forward[0]])
    start = route[0]
    length = np.linalg.norm(route[-1]-start)
    stations = np.linspace(0., length, int(np.ceil(length/.005))+1)
    tracks = []
    for lateral in (-.15, 0., .15):
        origin = start+lateral*left
        hits = [terrain.raycast([*(origin+s*forward), terrain.world_translation[2]], [0., 0., -1.])
                for s in stations]
        heights = np.array([h['point_world_m'][2] for h in hits])
        rise = int(np.argmax(np.diff(heights)))
        drop = int(np.argmin(np.diff(heights)))
        if not (rise < drop and hits[rise]['part_id']==82 and hits[drop+1]['part_id']==1):
            raise ValueError('Expected one exposed highland lip and its lower road shelf')
        tracks.append(dict(front=hits[rise]['point_world_m'], height=heights[rise+1]-heights[rise],
                           depth=stations[drop+1]-stations[rise], crest_to_bank_m=stations[drop+1]-stations[rise],
                           crest_to_bank_drop_m=heights[rise]-heights[drop+1]))
    middle = tracks[1]
    geometry = dict(threshold=True, status='known_map_front', source='official_CAD_prior',
                    front_position_world_m=middle['front'].tolist(), approach_direction_world=[*forward, 0.],
                    height=dict(height_m=max(t['height'] for t in tracks)),
                    thickness_interval_m=[middle['depth'], max(t['depth'] for t in tracks)],
                    front_lateral_span_m=[-.34,.34])
    geometry['landing_part_id'] = 1
    takeoff = middle['front'].copy()
    # Shift both endpoints forward on the exposed surfaces: the previous rear
    # tread and shank still swept the top edge while descending to the shelf.
    takeoff[:2] -= .11*forward
    xy = middle['front'][:2]+(middle['depth']+.23)*forward
    landing = terrain.raycast([*xy,terrain.world_translation[2]],[0.,0.,-1.])['point_world_m']
    return geometry,takeoff,landing


def plan_threshold(executor, route, stamp, state=None, *, mapped=None):
    geometry,takeoff,landing = mapped if mapped is not None else threshold_geometry(executor.global_map,route)
    return executor.plan_landing(dict(geometry,time_s=stamp,threshold_stop_xy_m=np.asarray(route[-1]).tolist()),
                                 takeoff,landing,'ground',stamp)
