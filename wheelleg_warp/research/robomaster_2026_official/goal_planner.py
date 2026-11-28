"""Shortest paths in metres over CAD rolling corridors and directed skill crossings."""
from functools import lru_cache
import heapq
import json

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from wheelleg_warp.autonomy.known_field_lidar_map import KnownFieldLidarMap
from .ground_connector import connector_grid, clear_segment
from .shelf_connector import shelf_corridor
from .platform_jump import platform_geometry, rising_lip
from .threshold_jump import threshold_geometry

GOAL_NAV = 'point_goal_navigation'
SHELF = 'shelf_hop'
PLATFORM = 'raised_road_platform_navigation'
THRESHOLD = 'highland_low_threshold_navigation'
WAVE = 'undulating_road_navigation'
TUNNEL = 'road_underpass_navigation'
RAMP = 'official_fly_ramp_navigation'


def length(points):
    return float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())


def shortest(arcs,segments,*,rolling_only=False):
    costs={0:0.};previous={};queue=[(0.,0)]
    while queue:
        distance,a=heapq.heappop(queue)
        if distance!=costs[a]:continue
        if a==1:break
        for key,weight in arcs.items():
            src,b=key
            if src!=a or (rolling_only and segments[key][0] in (PLATFORM,THRESHOLD,RAMP,SHELF)):continue
            if distance+weight<costs.get(b,np.inf):
                costs[b]=distance+weight;previous[b]=a;heapq.heappush(queue,(costs[b],b))
    if 1 not in previous:return None,[]
    keys=[];b=1
    while b!=0:keys.append((previous[b],b));b=previous[b]
    return costs[1],keys[::-1]


@lru_cache(maxsize=1)
def rolling_graph(root):
    grid=connector_grid(root)
    _,cell,cost=grid
    safe=np.isfinite(cost)
    indices=np.arange(safe.size).reshape(safe.shape)
    rows,cols,weights=[],[],[]
    for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
        x,y=np.nonzero(safe)
        xx,yy=x+dx,y+dy
        inside=(xx<safe.shape[0])&(yy>=0)&(yy<safe.shape[1])
        x,y,xx,yy=x[inside],y[inside],xx[inside],yy[inside]
        ok=safe[xx,yy] & safe[x,yy] & safe[xx,y]
        a,b=indices[x[ok],y[ok]],indices[xx[ok],yy[ok]]
        rows.extend((a,b));cols.extend((b,a))
        weights.extend([np.full(len(a),cell*np.hypot(dx,dy))]*2)
    graph=coo_matrix((np.concatenate(weights),(np.concatenate(rows),np.concatenate(cols))),
                     shape=(safe.size,safe.size)).tocsr()
    shift=json.loads((root/'world_registration.json').read_text())['cad_to_simulation_translation_m']
    return grid,graph,KnownFieldLidarMap.official(world_translation_m=shift)


def surface(terrain,xy):
    return terrain.raycast([*(xy+terrain.world_translation[:2]),terrain.world_translation[2]],[0.,0.,-1.])


def platform_crossings(terrain,start,goal):
    """Find a common vertical face across both tracks and approach along its normal."""
    distance=np.linalg.norm(goal-start)
    if distance<1.:return []
    axis=(goal-start)/distance
    lateral=np.array([-axis[1],axis[0]])
    def cast(station,offset):
        return surface(terrain,start+axis*station+lateral*offset)
    try:
        lips=[start+axis*rising_lip(cast,distance,off)+lateral*off for off in (-.15,0.,.15)]
    except ValueError:
        return []
    tangent=lips[2]-lips[0];tangent/=np.linalg.norm(tangent)
    normal=np.array([-tangent[1],tangent[0]])
    if axis@normal<0:normal=-normal
    crossings=[]
    for x in (lips[1],start,goal):
        lip=lips[1]+tangent*((x-lips[1])@tangent)
        entry=lip-np.clip((lip-start)@normal,.95,1.5)*normal
        exit_xy=lip+np.clip((goal-lip)@normal,.43,1.05)*normal
        if any(np.linalg.norm(path[0]-entry)<.001 for path in crossings):continue
        shift=terrain.world_translation[:2]
        try:
            platform_geometry(terrain,entry+shift,exit_xy+shift)
        except ValueError:
            continue
        path=np.array([entry,lip-.40*normal,lip+.25*normal,exit_xy])
        crossings.append(path)
        # Hand back to rolling on the checked strip so an offset goal can be approached diagonally.
        if (exit_xy-lip)@normal>.43 and abs((goal-exit_xy)@tangent)>.001:
            short=path.copy()
            short[-1]=lip+.43*normal
            crossings.append(short)
    return crossings


@lru_cache(maxsize=1)
def mapped_platform_crossings(root):
    """Find intermediate platform crossings even when neither endpoint lies on that platform."""
    grid,_,terrain=rolling_graph(root)
    origin,cell,cost=grid
    with np.load(root/'terrain_navigation_layers.npz') as layers:
        z=layers['world_floor_z_m']+layers['height_above_floor_m']
    def at(xy):
        ij=np.floor((xy-origin)/cell).astype(int)
        return tuple(np.clip(ij,0,np.array(z.shape)-1).T)
    crossings=[]
    for dim in range(2):
        for sign in (-1,1):
            normal=sign*np.eye(2)[dim]
            tangent=np.roll(normal,1)
            dz=np.diff(z,axis=dim)*sign
            cells=np.argwhere((dz>.14)&(dz<.23))
            lips=origin+(cells+.5+abs(normal)*.5)*cell
            before=lips-1.25*normal
            after=lips+.85*normal
            valid=np.isfinite(cost[at(before)]) & np.isfinite(cost[at(after)])
            for offset in (-.34,0.,.34):
                xy=lips+offset*tangent
                rise=z[at(xy+.10*normal)]-z[at(xy-.10*normal)]
                valid &= (rise>.14)&(rise<.23)
            accepted=[]
            for lip,entry,exit_xy in zip(lips[valid],before[valid],after[valid]):
                if any(np.linalg.norm(lip-other)<.18 for other in accepted):continue
                paths=platform_crossings(terrain,entry,exit_xy)
                if paths:
                    accepted.append(lip)
                    crossings.append(paths[0])
    return crossings


def tunnel_approach_aligned(path,direction,*,from_start=False):
    remaining=2.15
    for delta in np.diff(path,axis=0)[::-1]:
        distance=np.linalg.norm(delta)
        if distance<1e-8:continue
        if delta@direction < np.cos(np.deg2rad(30.))*distance:return False
        remaining-=distance
        if remaining<=1e-6:return True
    return from_start


def plan_to_goal(root,tasks,start,goal):
    start=np.asarray(start,float);goal=np.asarray(goal,float)
    if start.shape!=(2,) or goal.shape!=(2,) or not np.isfinite([start,goal]).all():
        raise ValueError('Start and goal must be finite CAD xy coordinates in metres')
    grid,ground,terrain=rolling_graph(root)
    origin,cell,cost=grid
    def cell_id(xy):
        ij=np.floor((xy-origin)/cell).astype(int)
        if (ij<0).any() or (ij>=cost.shape).any() or not np.isfinite(cost[tuple(ij)]):return None
        return int(np.ravel_multi_index(ij,cost.shape))
    if not surface(terrain,start)['valid'] or not surface(terrain,goal)['valid']:
        raise ValueError('Start or goal has no exposed CAD surface')
    if np.linalg.norm(goal-start)<1e-8:
        return dict(id=GOAL_NAV,waypoints_cad_xy_m=[start.tolist(),goal.tolist()],sections=[],section_starts={},
                    start_surface_part_id=surface(terrain,start)['part_id'],selected_sections={},legs=[],
                    start_cad_xy_m=start.tolist(),goal_cad_xy_m=goal.tolist(),path_length_m=0.,wheel_only_length_m=0.,metric='horizontal metres')
    points=[start,goal]; arcs={};segments={}
    def vertex(xy):
        for i,point in enumerate(points):
            if np.linalg.norm(point-xy)<1e-6:return i
        points.append(np.array(xy));return len(points)-1
    def add(kind,path):
        a,b=vertex(path[0]),vertex(path[-1]);key=(a,b);distance=length(path)
        if a!=b and (distance<arcs.get(key,np.inf) or kind=='roll' and distance==arcs.get(key)):
            arcs[key]=distance;segments[key]=(kind,path)
    def add_forward_entry(kind,path):
        segment=path[1]-path[0]
        distance=np.linalg.norm(segment)
        direction=segment/distance
        offset=start-path[0]
        along=offset@direction
        if 0.<along<min(.40,distance) and np.linalg.norm(offset-along*direction)<.10:
            entered=path.copy()
            entered[0]=start
            add(kind,entered)

    for kind in (PLATFORM,THRESHOLD,RAMP,WAVE,TUNNEL):
        path=np.asarray(tasks[kind]['waypoints_cad_xy_m'],float)
        if kind==THRESHOLD:
            path[0]=tasks[kind]['transit_entry_cad_xy_m']
            # A target on this narrow lower shelf may lie outside the ordinary rolling grid.
            if surface(terrain,goal)['part_id']==1 and np.linalg.norm(goal-path[-1])<.20:
                variant=path.copy()
                variant[:,1]+=goal[1]-path[-1,1]
                variant[-1]=goal
                for dx in np.arange(0.,.31,cell):
                    variant[0,0]=path[0,0]+dx
                    if cell_id(variant[0]) is not None:break
                if all(surface(terrain,goal+[0.,dy])['part_id']==1 for dy in (-.19,0.,.19)):
                    add(kind,variant)
                    if (surface(terrain,start)['part_id']==82 and 1.15<=goal[0]-start[0]<=2.6
                            and abs(goal[1]-start[1])<.12):
                        direct=variant.copy();direct[0]=start
                        if direct[1,0]>start[0]:
                            try:
                                threshold_geometry(terrain,direct+terrain.world_translation[:2])
                            except ValueError:
                                pass
                            else:
                                add(kind,direct)
        add(kind,path)
        if kind in (WAVE,TUNNEL):add(kind,path[::-1].copy())
        if kind in (RAMP,WAVE):add_forward_entry(kind,path)
        if kind==WAVE:add_forward_entry(kind,path[::-1].copy())
    tunnel=np.asarray(tasks[TUNNEL]['waypoints_cad_xy_m'],float)
    if abs(goal[1]-tunnel[0,1]) <= .20:
        column=terrain.query(goal+terrain.world_translation[:2],0.)
        roof=column['surface_heights_m'][column['surface_part_ids']==170]
        road=(column['surface_part_ids']==6)&(column['surface_normals_world'][:,2]>.95)
        if len(roof) and np.any(road & (column['surface_heights_m']<roof.min()-.03)):
            for mouth in (tunnel[0],tunnel[-1]):
                add(TUNNEL,np.vstack((mouth,goal)))
    for crossing in (*mapped_platform_crossings(root), *platform_crossings(terrain,start,goal)):
        add(PLATFORM,crossing)
    # The upper anchor lives on CAD323. The same swept-CAD check is used by the executor.
    upper=np.array([1.40,-5.36]);mouth=np.asarray(tasks[TUNNEL]['waypoints_cad_xy_m'][-1])
    shelf=shelf_corridor(terrain,upper+terrain.world_translation[:2],mouth+terrain.world_translation[:2])
    if shelf is not None:
        path=shelf['path']-terrain.world_translation[:2]
        add(SHELF,path)
        add_forward_entry(SHELF,path)

    tunnel_entries={}
    for lane in (tunnel,tunnel[::-1]):
        direction=lane[1]-lane[0];direction/=np.linalg.norm(direction)
        stage=lane[0]-2.15*direction
        if clear_segment(grid,stage,lane[0]):
            vertex(stage)
            tunnel_entries[vertex(lane[0])]=direction

    indices=[cell_id(v) for v in points]
    for a,source in enumerate(indices):
        if source is None:continue
        pred=None
        for b in range(a+1,len(points)):
            dest=indices[b]
            if dest is None:continue
            if clear_segment(grid,points[a],points[b]):
                path=np.array([points[a],points[b]])
            else:
                if pred is None:
                    _,pred=dijkstra(ground,indices=source,return_predecessors=True)
                if pred[dest]<0:continue
                nodes=[dest]
                while nodes[-1]!=source:nodes.append(int(pred[nodes[-1]]))
                centers=origin+(np.array(np.unravel_index(nodes[::-1],cost.shape)).T+.5)*cell
                chain=np.vstack((points[a],centers,points[b]))
                picked=[0]
                while picked[-1]<len(chain)-1:
                    j=next((j for j in range(len(chain)-1,picked[-1],-1)
                            if clear_segment(grid,chain[picked[-1]],chain[j])),None)
                    if j is None:break
                    picked.append(j)
                if picked[-1]!=len(chain)-1:continue
                path=chain[picked]
            for src,dst,route in ((a,b,path),(b,a,path[::-1].copy())):
                if dst not in tunnel_entries or tunnel_approach_aligned(
                        route,tunnel_entries[dst],from_start=src==0):
                    add('roll',route)
    distance,keys=shortest(arcs,segments)
    if distance is None:raise ValueError('No feasible route to the requested goal on the CAD skill graph')
    wheel_only,_=shortest(arcs,segments,rolling_only=True)
    path=[start.tolist()];sections={};selected={};kinds={};legs=[]
    for key in keys:
        kind,segment=segments[key]
        legs.append(dict(skill=kind,length_m=arcs[key]))
        if kind!='roll':
            name=kind if kind not in sections else f'{kind}@{len(path)-1}'
            sections[name]=len(path)-1
            kinds[name]=kind
            selected[name]=segment.tolist()
        path.extend(segment[1:].tolist())
    return dict(id=GOAL_NAV,waypoints_cad_xy_m=path,sections=list(kinds.values()),section_starts=sections,section_kinds=kinds,
                start_surface_part_id=surface(terrain,start)['part_id'],selected_sections=selected,
                start_cad_xy_m=start.tolist(),goal_cad_xy_m=goal.tolist(),legs=legs,
                path_length_m=distance,wheel_only_length_m=wheel_only,
                metric='horizontal metres on footprint-clear rolling and directed CAD skill corridors')


def training_goals(count, seed):
    """Sample destinations, not skill sequences. Keep the test endpoints separate."""
    regions=[
        ((-5.64,-2.40),(-5.64,-4.60),(.09,.12),(.09,.09)),
        ((2.52,2.10),(4.46,2.10),(.07,.025),(.035,.025)),
        ((-5.68,-1.35),(4.47,2.10),(.10,.12),(.035,.025)),
        ((1.40,-5.36),(.35,-4.35),(0.,0.),(.04,.02)),
        ((-7.20,1.62),(-5.84,1.63),(.09,.06),(.08,.06)),
        ((-1.42,-2.71),(4.45,2.10),(.12,.10),(.035,.025)),
        ((-9.37,-4.82),(-5.60,-4.82),(.04,.015),(.04,.015)),
        ((-2.25,-5.30),(2.25,-5.30),(.05,.025),(.04,.025)),
        ((-.05,-4.35),(1.82,-4.35),(.05,.015),(.03,.015)),
    ]
    rng=np.random.default_rng(seed)
    cases=[]
    for i in range(count):
        start,goal,ds,dg=regions[i%len(regions)]
        a=np.array(start)+rng.uniform(-1.,1.,2)*ds
        b=np.array(goal)+rng.uniform(-1.,1.,2)*dg
        if i==0:b[0]=a[0]
        cases.append(dict(spawn_cad_xy=np.round(a,4).tolist(),goal_cad_xy=np.round(b,4).tolist()))
    return cases


HOLDOUT_GOALS=[
    dict(spawn_cad_xy=[-5.7,-1.4],goal_cad_xy=[-5.38,-4.6]),
    dict(spawn_cad_xy=[-5.25,-1.9],goal_cad_xy=[-5.18,-1.05]),
    dict(spawn_cad_xy=[-1.45,-2.55],goal_cad_xy=[4.49,2.13]),
    dict(spawn_cad_xy=[.35,-4.35],goal_cad_xy=[1.92,-4.37]),
]

FOCUS_HOLDOUT_GOALS=[
    dict(spawn_cad_xy=[-5.7,-1.4],goal_cad_xy=[-5.38,-4.6]),
    dict(spawn_cad_xy=[7.30,3.65],goal_cad_xy=[5.82,8.05]),
    dict(spawn_cad_xy=[-2.32,-5.32],goal_cad_xy=[2.31,-5.32]),
    dict(spawn_cad_xy=[-1.45,-2.55],goal_cad_xy=[4.49,2.13]),
]
