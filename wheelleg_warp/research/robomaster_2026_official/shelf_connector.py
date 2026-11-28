"""Rolling connections from the fly-ramp bank to the eastern tunnel entrance."""
import numpy as np
from wheelleg_warp.autonomy.tyre_design import HALF_WIDTH

# Cross normal to CAD323 and turn east of CAD232–234, clear of the stator sweep.
DIRECT_GUIDES = np.array([[2.08,-5.53],[2.66,-5.53],[3.06,-5.18],[3.06,-4.17],[2.77,-4.26]])
NORMAL_TOLERANCE_DEG = 5.5
MIN_DESCENT_SPEED_M_S = .8


def shelf_corridor(terrain, position, tunnel_entry):
    shift = terrain.world_translation
    path = np.vstack((position, DIRECT_GUIDES+shift[:2], tunnel_entry))
    # Check the swept footprint (including front sensor, back caster and both tyre edges)
    # against original CAD. Ray heights reveal solid obstructions as well as holes.
    origin = np.r_[path[3], shift[2]]
    upper = terrain.raycast(origin,[0.,0.,-1.])
    lower = terrain.raycast([*path[4],shift[2]],[0.,0.,-1.])
    if not (upper['valid'] and lower['valid'] and upper['part_id']==323 and lower['part_id']==6):
        return None
    top, bottom = upper['point_world_m'][2],lower['point_world_m'][2]
    if not .17 < top-bottom < .23:
        return None
    flat_band = .045
    directions = np.diff(path,axis=0)
    lengths = np.linalg.norm(directions,axis=1)
    if lengths.min()<.01 or (position-shift[:2])[1] > -4.85:
        return None
    directions /= lengths[:,None]
    edges, drops = [], []
    for dx in (-.15,0.,.15):
        points=np.linspace(path[3]+[dx,0.],path[4]+[dx,0.],81)
        hits=[terrain.raycast([*xy,shift[2]],[0.,0.,-1.]) for xy in points]
        if not all(h['valid'] for h in hits):
            return None
        heights=np.array([h['point_world_m'][2] for h in hits])
        high=np.flatnonzero(abs(heights-top)<flat_band)
        low=np.flatnonzero(abs(heights-bottom)<flat_band)
        if not len(high) or not len(low):
            return None
        lip,bank = high[-1],low[0]
        if not 0 < points[bank,1]-points[lip,1] < .06 or hits[lip]['part_id']!=323 or hits[bank]['part_id']!=6:
            return None
        edges.append((points[lip,1]+points[bank,1])*.5)
        drops.append(heights[lip]-heights[bank])
    if np.ptp(edges)>.035 or min(drops)<.17 or max(drops)>.23:
        return None
    edge_y=float(np.mean(edges))
    downhill_normal=np.array([-(edges[-1]-edges[0])/.30, 1.])
    downhill_normal/=np.linalg.norm(downhill_normal)
    for a,axis,length in zip(path,directions,lengths):
        normal=np.array([-axis[1],axis[0]])
        for distance in np.arange(-.20,length+.35+.025,.05):
            for across in (-.19,-.095,0.,.095,.19):
                xy=a+distance*axis+across*normal
                hit=terrain.raycast([*xy,shift[2]],[0.,0.,-1.])
                if not hit['valid']:
                    return None
                z=hit['point_world_m'][2]
                if abs(xy[1]-edge_y)<.035 and bottom-flat_band<=z<=top+flat_band:
                    continue
                if abs(z-(top if xy[1]<edge_y else bottom)) > flat_band:
                    return None
    return dict(path=path, edge_y=edge_y, crossing_x=float(path[3,0]),
                normal_xy=downhill_normal.tolist(),
                top_z=float(top), bottom_z=float(bottom), drop_m=float(np.mean(drops)))


class ConnectorTracker:
    """Monotone path station and a forward steering point, common to both branches."""
    def __init__(self, path, guide_stations, start_index, shelf=None):
        self.path=np.asarray(path)
        d=np.diff(self.path,axis=0)
        self.length=np.linalg.norm(d,axis=1)
        self.axis=d/self.length[:,None]
        self.station=np.r_[0.,np.cumsum(self.length)]
        self.guide_stations=guide_stations
        self.start_index=start_index
        self.progress=0.
        self.shelf=shelf
        self.cleared_lip=False
        self.speed_floor=0.
        self.hop_time=None

    def update(self, executor, speed):
        estimate=executor.estimate
        xy=estimate['position_world'][:2]
        heading=estimate['pose_world'][:2,0]
        # Search only the local forward corridor; adjacent returning lanes cannot shortcut across the shelf edge.
        along=np.clip(np.sum((xy-self.path[:-1])*self.axis,axis=1),0.,self.length)
        at=self.station[:-1]+along
        miss=np.linalg.norm(self.path[:-1]+along[:,None]*self.axis-xy,axis=1)
        local=(at>=self.progress-.30)&(at<=self.progress+.85)
        if local.any():
            i=np.argmin(np.where(local,miss,np.inf))
            if miss[i]<.40:
                self.progress=max(self.progress,float(at[i]))
        next_guide=np.searchsorted(self.guide_stations,self.progress+.08,side='right')
        look=self.progress+float(np.clip(.28+.24*speed,.28,.55))
        target=np.array([np.interp(look,self.station,c) for c in self.path.T])
        crossing=False
        cap=1.35
        self.speed_floor=0.
        if self.shelf is not None and not self.cleared_lip:
            cap=min(cap,np.sqrt(.6**2+2.*1.1*max(0.,self.station[2]-.18-self.progress)))
            if self.progress>=self.station[2]-.12:
                centres,velocities=executor.estimated_axles
                origin=np.array([self.shelf['crossing_x'],self.shelf['edge_y']])
                normal=np.asarray(self.shelf['normal_xy'])
                signed=(centres[:,:2]-origin)@normal
                self.cleared_lip=bool(signed.min()>.18 and executor.contact_estimate['contact'].all())
                if not self.cleared_lip:
                    target,cap,self.speed_floor=self.normal_guidance(xy,heading,estimate['gyro'][2],normal,
                                                                     velocities[:,:2].mean(axis=0),signed)
                    crossing=signed.max()>-.15
        delta=target-xy
        bearing=np.arctan2(heading[0]*delta[1]-heading[1]*delta[0],heading@delta)
        curvature=2*abs(np.sin(bearing))/max(np.linalg.norm(delta),.08)
        cap=min(cap,1.2/max(curvature,1e-6))
        self.speed_floor=min(self.speed_floor,cap)
        return self.start_index+int(next_guide),target,cap,crossing

    @staticmethod
    def normal_guidance(xy,heading,yaw_rate,normal,velocity,wheel_stations):
        tangent=np.array([-normal[1],normal[0]])
        yaw_error=np.arctan2(heading@tangent,heading@normal)
        forward=float(velocity@normal)
        course_error=np.arctan2(velocity@tangent,forward) if np.linalg.norm(velocity)>.10 else 0.
        # Anticipate the slew-limited turn. Bound slip compensation so the
        # axle orientation and the ground velocity both converge to the CAD normal.
        correction=-.18*yaw_rate-np.clip(.6*yaw_error,-.25,.25)-np.clip(.35*course_error,-.045,.045)
        target=xy+.48*(np.cos(correction)*normal+np.sin(correction)*tangent)
        error=max(abs(yaw_error),abs(course_error),abs(yaw_error+.18*yaw_rate))
        cap=1.18
        remaining=-wheel_stations.max()
        if remaining>0. and error>np.deg2rad(NORMAL_TOLERANCE_DEG):
            # Leave room on the upper deck to gain the required normal speed
            # once straight, including the measured drive response delay.
            runway=max(0.,MIN_DESCENT_SPEED_M_S**2-max(0.,forward)**2)/(2.*.8)
            usable=max(0.,remaining-runway-.10-.10*max(0.,forward))
            cap=min(cap,np.sqrt(2.*1.1*usable),usable/max(.12,error/1.2))
        floor=0.
        if abs(yaw_error)<np.deg2rad(20.):
            floor=min(cap,.96+max(0.,MIN_DESCENT_SPEED_M_S-forward))
        return target,cap,floor

    def try_shelf_hop(self,executor,state,stamp,dt,*,requested=True):
        if self.shelf is None or self.hop_time is not None or self.progress<self.station[2]-.12:
            return
        normal=np.asarray(self.shelf['normal_xy'])
        origin=np.array([self.shelf['crossing_x'],self.shelf['edge_y']])
        centres,velocities=executor.estimated_axles
        remaining=-float(np.max((centres[:,:2]-origin)@normal))
        velocity=velocities[:,:2].mean(axis=0)
        speed=float(velocity@normal)
        if remaining>max(.10,.12*speed):
            return
        tangent=np.array([-normal[1],normal[0]])
        heading=executor.estimate['pose_world'][:2,0]
        direction_error=max(abs(np.arctan2(v@tangent,v@normal)) for v in (velocity,heading))
        if remaining<=0.:
            executor.failure='shelf_hop_missed_release'
        elif (requested and speed>=MIN_DESCENT_SPEED_M_S and direction_error<=np.deg2rad(NORMAL_TOLERANCE_DEG)
              and executor.contact_estimate['contact'].all()):
            if executor.start_shelf_hop(state,stamp,dt,self.shelf,normal,velocity):
                self.hop_time=stamp


def shelf_crossing_metrics(arrays, selected):
    shelf=selected['shelf']
    wheels=arrays['wheel_center']
    normal=np.asarray(shelf.get('normal_xy',[0.,1.]))
    tangent=np.array([-normal[1],normal[0]])
    offset=wheels[:,:,:2]-[shelf['crossing_x'],shelf['edge_y']]
    on_track=np.all(abs(offset@tangent)<.45+HALF_WIDTH,axis=1)
    loaded=np.all(arrays['wheel_normal_magnitude']>1.,axis=1)
    times=arrays['time']
    y=offset@normal
    top=on_track & loaded & (times>=selected['time_s']) & np.all((y<0.)&(y>-.45),axis=1)
    lower=on_track & loaded & np.all((y>0.)&(y<.55),axis=1)
    lower &= np.all(abs(wheels[:,:,2]-(shelf['bottom_z']+.05))<.05,axis=1)
    events=[]
    for side in range(2):
        hits=np.flatnonzero(on_track[1:] & (times[1:]>=selected['time_s']) &
                            (y[:-1,side]<0.) & (y[1:,side]>=0.))+1
        if hits.size:
            i=hits[0]
            start=np.searchsorted(times,times[i]-.02)
            displacement=(wheels[i,:,:2]-wheels[start,:,:2]).mean(axis=0)
            normal_speed=float(displacement@normal/(times[i]-times[start]))
            course=np.arctan2(displacement@tangent,displacement@normal)
            yaw=arrays['attitude'][i,2]-np.arctan2(normal[1],normal[0])
            events.append(dict(wheel=('left','right')[side],time_s=float(times[i]),
                              normal_speed_m_s=normal_speed,
                              course_error_deg=float(np.rad2deg(course)),
                              yaw_error_deg=float(np.rad2deg(np.arctan2(np.sin(yaw),np.cos(yaw))))))
    events.sort(key=lambda event:event['time_s'])
    perpendicular=len(events)==2 and all(abs(e['course_error_deg'])<=NORMAL_TOLERANCE_DEG for e in events)
    return dict(events=events, perpendicular=perpendicular,
                speed_met=bool(events and events[0]['normal_speed_m_s']>=MIN_DESCENT_SPEED_M_S),
                loaded_on_lower_deck=bool(top.any() and lower[np.flatnonzero(top)[0]+1:].any()))
