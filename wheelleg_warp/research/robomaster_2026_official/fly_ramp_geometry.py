"""Measure the approach lip and far road along each wheel track in the official map."""
import json
from pathlib import Path

import numpy as np

from wheelleg_warp.autonomy.known_field_lidar_map import KnownFieldLidarMap


def fly_ramp_geometry(terrain, route_xy, track_width_m, ray_height_m):
    route = np.asarray(route_xy, float)
    forward = route[-1] - route[0]
    distance = np.linalg.norm(forward)
    forward /= distance
    # Follow the declared route normal to the straight CAD crest. A heading
    # up the steepest grade lets one wheel pass the crest before the other.
    left = np.array([-forward[1], forward[0]])
    tracks = []
    for lateral in (-track_width_m / 2, 0., track_width_m / 2):
        origin = route[0] + lateral * left

        def sample(s):
            return terrain.raycast([*(origin + s * forward), ray_height_m], [0., 0., -1.])

        stations = np.linspace(0., distance, int(np.ceil(distance / .025)) + 1)
        hits = [sample(s) for s in stations]
        ids = [hit['part_id'] for hit in hits]
        launch = max(i for i, part in enumerate(ids) if part == 161)
        landing = next(i for i in range(launch + 1, len(ids)) if ids[i] == 323)
        if not all(part == 6 for part in ids[launch + 1:landing]) or landing <= launch + 1:
            raise ValueError('Expected exposed field floor between ramp and landing road')

        def edge(index, part, approach):
            a, b = stations[index:index + 2]
            for _ in range(12):
                mid = (a + b) / 2
                if (sample(mid)['part_id'] == part) == approach:
                    a = mid
                else:
                    b = mid
            return sample(a if approach else b)['point_world_m']

        lip = edge(launch, 161, True)
        # The CAD nose slopes down past the crest. Locate the end of the rising face.
        rising = [i for i, hit in enumerate(hits[:launch + 1]) if hit['part_id'] == 161
                  and -hit['normal_world'][:2] @ forward > .1]
        i = rising[-1]
        a, b = stations[i:i + 2]
        for _ in range(12):
            mid = (a + b) / 2
            hit = sample(mid)
            if hit['part_id'] == 161 and -hit['normal_world'][:2] @ forward > .1:
                a = mid
            else:
                b = mid
        crest = sample(a)['point_world_m']
        bank = edge(landing - 1, 323, False)
        tracks.append(dict(lateral_m=float(lateral), lip_world_m=lip.tolist(),
                           bank_world_m=bank.tolist(), horizontal_span_m=float((bank[:2]-lip[:2])@forward),
                           landing_drop_m=float(lip[2]-bank[2]), crest_world_m=crest.tolist(),
                           crest_to_bank_m=float((bank[:2]-crest[:2])@forward),
                           crest_to_bank_drop_m=float(crest[2]-bank[2])))
    return dict(source='official_CAD_prior', approach_direction_world=[*forward, 0.],
                ramp_part=161, far_road_part=323, floor_part=6, tracks=tracks)


def plan_fly_ramp(executor, geometry, stamp):
    forward = np.asarray(geometry['approach_direction_world'])[:2]
    centre = geometry['tracks'][1]
    takeoff = np.asarray(centre['crest_world_m'])
    xy = np.asarray(centre['bank_world_m'][:2])+.08*forward
    landing = executor.global_map.raycast([*xy,takeoff[2]],[0.,0.,-1.])['point_world_m']
    front = dict(geometry,status='known_map_front',time_s=stamp,landing_part_id=geometry['far_road_part'],
                 front_position_world_m=centre['bank_world_m'])
    return executor.plan_landing(front,takeoff,landing,'gap',stamp)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    translation = json.loads((root/'world_registration.json').read_text())['cad_to_simulation_translation_m']
    tasks = json.loads((root/'NAVIGATION_TASKS.json').read_text())['tasks']
    route = next(t for t in tasks if t['id'] == 'official_fly_ramp_navigation')
    terrain = KnownFieldLidarMap.official(world_translation_m=translation)
    xy = np.asarray(route['waypoints_cad_xy_m']) + translation[:2]
    print(json.dumps(fly_ramp_geometry(terrain, xy, .30, translation[2]), indent=2))
