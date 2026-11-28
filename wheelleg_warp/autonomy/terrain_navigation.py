"""Perception-only rule navigation for a declared static, known-flat operating domain.

Unknown is never a measured floor. Short planar interpolation and a known clear
spawn prior are labelled separately. Optimistic exploration paths are not direct
permission to move through unobserved support.
"""
import heapq
import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay, QhullError

from wheelleg_warp.autonomy import terrain_map as tm

RESOLUTION = .05
ORIGIN = np.array([-1., -1.5])
SHAPE = (80, 60)
ROBOT_RADIUS = .30
GRID_MARGIN = math.sqrt(2)*RESOLUTION/2
INTERPOLATION_EDGE = .12
STATIC_MEMORY_S = 30.


def grid_centres():
    indices = np.indices(SHAPE).reshape(2, -1).T
    return ORIGIN+(indices+.5)*RESOLUTION


def index_of(points):
    return np.floor((np.asarray(points)-ORIGIN)/RESOLUTION).astype(int)


def inside(indices):
    return np.all((indices >= 0) & (indices < SHAPE), axis=-1)


def clearance(mask):
    return distance_transform_edt(np.pad(mask, 1, constant_values=False))[1:-1, 1:-1]*RESOLUTION


def astar(cost, start, goal):
    shape = np.array(cost.shape)
    def in_grid(point): return bool(np.all((np.asarray(point)>=0)&(np.asarray(point)<shape)))
    if not in_grid(start) or not in_grid(goal) or not np.isfinite(cost[start]) or not np.isfinite(cost[goal]):
        return None
    queue = [(0., 0., start)]; best = {start: 0.}; parent = {}
    directions = [(a, b) for a in (-1,0,1) for b in (-1,0,1) if a or b]
    while queue:
        _, distance, node = heapq.heappop(queue)
        if distance > best.get(node, np.inf)+1e-12: continue
        if node == goal:
            path = [node]
            while node in parent: node = parent[node]; path.append(node)
            return np.array(path[::-1], dtype=int)
        for dx, dy in directions:
            nxt = (node[0]+dx, node[1]+dy)
            if not in_grid(nxt) or not np.isfinite(cost[nxt]): continue
            if dx and dy and (not np.isfinite(cost[node[0]+dx,node[1]]) or not np.isfinite(cost[node[0],node[1]+dy])):
                continue
            trial = distance+math.hypot(dx,dy)*float(cost[nxt])
            if trial < best.get(nxt,np.inf)-1e-12:
                best[nxt] = trial; parent[nxt] = node
                heuristic = math.hypot(nxt[0]-goal[0],nxt[1]-goal[1])
                heapq.heappush(queue,(trial+heuristic,trial,nxt))
    return None


class StaticFloorMap:
    def __init__(self):
        self.floor_time = np.full(SHAPE,-np.inf)
        self.blocked = np.zeros(SHAPE,bool)
        self.spawn_prior = np.zeros(SHAPE,bool)
        self.spawn_time = None
        self.now = -np.inf
        self.centres = grid_centres()

    def update(self, observation, pose):
        pose = tm.checked_pose(pose)
        now = float(observation['time_s'])
        height = np.asarray(observation['height_m']); valid = np.asarray(observation['valid'])
        age = np.asarray(observation['age_s'])
        if (height.shape != tm.SHAPE or valid.shape != tm.SHAPE or age.shape != tm.SHAPE or valid.dtype != np.bool_
                or not np.isfinite(now) or now < self.now or not np.isfinite(height[valid]).all()
                or not np.isfinite(age[valid]).all() or np.any(age[valid] < 0)):
            raise ValueError('Valid time/height/mask/age observation required')
        if self.spawn_time is None:
            self.spawn_time = now
            self.spawn_prior = (np.linalg.norm(self.centres-pose[:2,3],axis=1) <= .42).reshape(SHAPE)
        self.now = now
        fresh = valid & (age <= tm.MAX_AGE+1e-6)
        ij = np.argwhere(fresh)
        local = np.array([tm.X_MIN,tm.Y_MIN])+(ij+.5)*tm.RESOLUTION
        yaw = math.atan2(pose[1,0],pose[0,0]); c,s = math.cos(yaw),math.sin(yaw)
        xy = local@np.array([[c,s],[-s,c]])+pose[:2,3]
        indices = index_of(xy); keep = inside(indices)
        indices = indices[keep]; ij = ij[keep]
        z = height[ij[:,0],ij[:,1]]+pose[2,3]
        ground = abs(z) <= .015
        obstacle = (z > .02) | (z < -.02)
        target = indices[ground]
        np.maximum.at(self.floor_time,(target[:,0],target[:,1]),now-age[ij[ground,0],ij[ground,1]])
        target = indices[obstacle]
        self.blocked[target[:,0],target[:,1]] = True  # Static scene; later missing returns do not clear obstacles.
        measured = (self.floor_time >= now-STATIC_MEMORY_S) & ~self.blocked
        prior = self.spawn_prior & (now-self.spawn_time <= STATIC_MEMORY_S) & ~self.blocked
        seeds = measured | prior
        inferred = np.zeros(SHAPE,bool)
        if seeds.sum() >= 3:
            points = self.centres[seeds.ravel()]
            try:
                triangles = Delaunay(points)
                vertices = points[triangles.simplices]
                edges = np.stack([np.linalg.norm(vertices[:,a]-vertices[:,b],axis=1) for a,b in ((0,1),(1,2),(2,0))],axis=1)
                allowed = edges.max(axis=1) <= INTERPOLATION_EDGE+1e-9
                simplex = triangles.find_simplex(self.centres)
                inferred.ravel()[:] = (simplex >= 0) & allowed[np.maximum(simplex,0)]
            except QhullError:
                pass
        inferred &= ~seeds & ~self.blocked
        support = seeds | inferred
        safe = clearance(support) >= ROBOT_RADIUS+GRID_MARGIN
        optimistic = clearance(~self.blocked) >= ROBOT_RADIUS+GRID_MARGIN
        cost = np.where(measured | prior,1.,np.where(inferred,1.5,5.))
        cost[~optimistic] = np.inf
        return dict(measured_floor=measured,spawn_prior=prior,inferred_floor=inferred,
                    blocked=self.blocked.copy(),safe_centres=safe,optimistic_cost=cost,
                    floor_age_s=np.minimum(now-self.floor_time,STATIC_MEMORY_S).astype(np.float32))


def known_segment(a,b,safe):
    number = max(2,int(np.ceil(np.linalg.norm(np.asarray(b)-a)/(RESOLUTION/2)))+1)
    cells = index_of(np.linspace(a,b,number))
    return bool(inside(cells).all() and safe[cells[:,0],cells[:,1]].all())


def predicted_motion(position,yaw,velocity,turn):
    t = np.linspace(0,.5,11)
    if abs(turn) < 1e-8:
        return np.asarray(position)+t[:,None]*velocity*np.array([math.cos(yaw),math.sin(yaw)])
    lateral=-turn*.075  # Base origin is 75mm behind the rolling axle midpoint.
    return np.asarray(position)+np.c_[velocity/turn*(np.sin(yaw+turn*t)-math.sin(yaw))+lateral/turn*(np.cos(yaw+turn*t)-math.cos(yaw)),
                                     -velocity/turn*(np.cos(yaw+turn*t)-math.cos(yaw))+lateral/turn*(np.sin(yaw+turn*t)-math.sin(yaw))]


def control_prediction(body_position,yaw,velocity,turn):
    body=predicted_motion(body_position,yaw,velocity,turn)
    angle=yaw+turn*np.linspace(0,.5,11)
    return body,body+.075*np.c_[np.cos(angle),np.sin(angle)]


class TerrainNavigator:
    def __init__(self):
        self.map = StaticFloorMap()

    def update(self, observation, estimate, goal):
        if estimate['support_assumption'] != 'flat_double_support':
            raise ValueError('This engineering navigator requires its declared flat-support estimate')
        pose = tm.checked_pose(estimate['pose_world']); goal = np.asarray(goal,float)
        if goal.shape != (2,) or not np.isfinite(goal).all(): raise ValueError('Finite planar goal required')
        view = self.map.update(observation,pose)
        body_position=pose[:2,3]; yaw = math.atan2(pose[1,0],pose[0,0])
        position=body_position+.075*np.array([math.cos(yaw),math.sin(yaw)])
        planning_goal=goal+.075*np.array([math.cos(yaw),math.sin(yaw)])
        start, finish = map(tuple,index_of(np.array([position,planning_goal])))
        result = dict(velocity=0.,turn=0.,status='no_safe_path',path=np.empty((0,2)),
                      waypoints=np.tile(position,(2,1)),view=view,predicted=np.tile(position,(11,1)),
                      predicted_body=np.tile(body_position,(11,1)),prediction_frame='wheel_axle_midpoint')
        if np.linalg.norm(goal-body_position) <= .035:
            result['status']='estimated_goal'; return result
        if not inside(np.array(start)) or not view['safe_centres'][start]: return result
        path = astar(view['optimistic_cost'],start,finish)
        if path is None: return result
        world_path = ORIGIN+(path+.5)*RESOLUTION
        prefix = []
        for cell, point in zip(path,world_path):
            if not view['safe_centres'][tuple(cell)]: break
            prefix.append(point)
        if not prefix: return result
        prefix = np.asarray(prefix)
        if len(prefix)==len(path) and known_segment(prefix[-1],planning_goal,view['safe_centres']):
            prefix=np.vstack([prefix,planning_goal])  # A grid-cell centre is not the continuous arrival target.
        carrots=[]
        for horizon in (.35,.65):
            chosen=prefix[0]
            for point in prefix:
                if np.linalg.norm(point-position)>horizon: break
                if known_segment(position,point,view['safe_centres']): chosen=point
            carrots.append(chosen)
        target=carrots[0]; delta=target-position
        if np.linalg.norm(delta)<.025:
            future=world_path[min(len(prefix),len(world_path)-1)]
            error=math.atan2(math.sin(math.atan2(future[1]-position[1],future[0]-position[0])-yaw),
                             math.cos(math.atan2(future[1]-position[1],future[0]-position[0])-yaw))
            turn=float(np.clip(2*error,-.3,.3))
            body_prediction,prediction=control_prediction(body_position,yaw,0.,turn)
            cells=index_of(prediction)
            if not (inside(cells).all() and view['safe_centres'][cells[:,0],cells[:,1]].all()):
                turn=0.;prediction=np.tile(position,(11,1));body_prediction=np.tile(body_position,(11,1))
            result.update(turn=turn,status='frontier_turn',path=world_path,waypoints=np.array([target,future]),
                          predicted=prediction,predicted_body=body_prediction)
            return result
        error=math.atan2(math.sin(math.atan2(delta[1],delta[0])-yaw),math.cos(math.atan2(delta[1],delta[0])-yaw))
        turn=float(np.clip(2*error,-.3,.3))
        velocity=min(.20,.8*np.linalg.norm(goal-body_position))*max(0.,math.cos(error))**2
        if abs(error)>math.radians(15): velocity=0.
        near_goal=np.linalg.norm(goal-body_position)<.15 and known_segment(position,planning_goal,view['safe_centres'])
        if near_goal:
            # Control the non-collocated base point, rather than chasing a heading around the axle midpoint.
            goal_delta=goal-body_position
            forward=math.cos(yaw)*goal_delta[0]+math.sin(yaw)*goal_delta[1]
            lateral=-math.sin(yaw)*goal_delta[0]+math.cos(yaw)*goal_delta[1]
            velocity=float(np.clip(.8*forward,-.08,.08))
            turn=float(np.clip(-.8*lateral/.075,-.3,.3))
        for _ in range(8):
            body_prediction,prediction=control_prediction(body_position,yaw,velocity,turn)
            actual_rate=float(np.asarray(estimate.get('gyro',[0,0,0]))[2])
            actual_body,actual_prediction=control_prediction(body_position,yaw,velocity,actual_rate)
            prediction=np.vstack([prediction,actual_prediction]);body_prediction=np.vstack([body_prediction,actual_body])
            cells=index_of(prediction)
            if inside(cells).all() and view['safe_centres'][cells[:,0],cells[:,1]].all(): break
            velocity*=.5
        else:
            velocity=0.;body_prediction,prediction=control_prediction(body_position,yaw,0.,turn)
        result.update(velocity=float(velocity),turn=turn,path=world_path,waypoints=np.asarray(carrots),
                      predicted=prediction,predicted_body=body_prediction,
                      status='point_goal' if near_goal else ('known_route' if len(prefix)>=len(path) else 'frontier_prefix'))
        return result
