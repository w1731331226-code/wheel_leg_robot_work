"""Measure a platform face and its approach and landing surfaces on the official CAD."""
import numpy as np
from wheelleg_warp.autonomy.tyre_design import RADIUS


PLATFORM_LINK_SWEEP_MARGIN_M = .020


def rising_lip(cast, distance, offset):
    """Locate an exposed step within the height range of the platform skill."""
    lower = None
    for station in np.linspace(0., distance, int(np.ceil(distance/.05))+1):
        hit = cast(station, offset)
        if not hit['valid']:
            lower = None
            continue
        # A ray can land halfway up the near-vertical face and split one step into two smaller rises.
        if abs(hit['normal_world'][2]) < .95:
            continue
        height = hit['point_world_m'][2]
        if lower is not None:
            lo, base = lower
            rise = height-base
            if station-lo <= .101 and .14 <= rise <= .23:
                hi = station
                for _ in range(14):
                    mid = (lo+hi)/2
                    middle = cast(mid, offset)
                    if not middle['valid']:
                        raise ValueError('Gap in platform face')
                    if middle['point_world_m'][2] > base+rise/2:
                        hi = mid
                    else:
                        lo = mid
                return hi
        lower = station, height
    raise ValueError('No platform rise across this wheel track')


def platform_geometry(terrain,start,goal):
    distance = np.linalg.norm(goal-start)
    if distance < .01:
        raise ValueError('No platform approach')
    direction = (goal-start)/distance
    lateral = np.array([-direction[1],direction[0]])

    def cast(station, offset=0.):
        xy = start+station*direction+offset*lateral
        return terrain.raycast([*xy,terrain.world_translation[2]], [0.,0.,-1.])

    edge = rising_lip(cast, distance, 0.)
    depth = distance-edge
    if edge < .90 or depth < .42:
        raise ValueError('Insufficient runway or landing strip')
    lower, upper = cast(edge-.015), cast(edge+.015)
    if not lower['valid'] or not upper['valid']:
        raise ValueError('Missing platform support')
    rise = upper['point_world_m'][2]-lower['point_world_m'][2]
    if not .16 <= rise <= .21:
        raise ValueError('Platform outside supported jump height')
    landing_parts={upper["part_id"]}
    for offset in (-.34, 0., .34):
        if offset and abs(rising_lip(cast,distance,offset)-edge) > .01:
            raise ValueError('Both tracks must meet the face along its normal')
        for a,b,plane in ((0.,edge-.015,lower),(edge+.015,distance,upper)):
            for station in np.linspace(a,b,1+int(np.ceil((b-a)/.05))):
                hit=cast(station,offset)
                if (not hit['valid'] or abs(hit['normal_world'][2])<.95 or
                        abs((hit['point_world_m']-plane['point_world_m'])@plane['normal_world'])>.005):
                    raise ValueError('Platform runway or landing strip is obstructed')
                if plane is upper:
                    landing_parts.add(hit['part_id'])
    base=lower['point_world_m'][2]
    geometry=dict(status='known_map_front',source='official_CAD_prior',
                  front_position_world_m=[*(start+edge*direction),base],
                  approach_direction_world=[*direction,0.],front_lateral_span_m=[-.34,.34],
                  height=dict(height_m=float(rise)),thickness_interval_m=[depth,depth],
                  region_is_bounded_top_prefix=True,part_id=upper['part_id'],landing_part_id=upper['part_id'],
                  landing_part_ids=sorted(landing_parts), link_sweep_margin_m=PLATFORM_LINK_SWEEP_MARGIN_M)
    takeoff = np.r_[start+(edge-.20-PLATFORM_LINK_SWEEP_MARGIN_M)*direction,base]
    landing = cast(edge+.20)['point_world_m']
    return geometry,takeoff,landing


def plan_platform(executor,start,goal,stamp,state=None,*,cruise_scale=1.,mapped=None,takeoff_distance_m=None):
    geometry,takeoff,landing=mapped if mapped is not None else platform_geometry(executor.global_map,start,goal)
    if takeoff_distance_m is not None:
        front=np.asarray(geometry['front_position_world_m'])
        direction=np.asarray(geometry['approach_direction_world'])
        takeoff=front-takeoff_distance_m*direction
    plan=executor.plan_landing(dict(geometry,time_s=stamp),takeoff,landing,'top',stamp,cruise_scale=cruise_scale)
    if takeoff_distance_m is not None:
        plan['takeoff_distance_m']=takeoff_distance_m
        plan['expected_axle_release_distance_m']=takeoff_distance_m+RADIUS
    return plan
