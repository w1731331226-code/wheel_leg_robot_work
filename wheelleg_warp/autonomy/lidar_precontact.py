"""LiDAR/IMU measurement replacement, with explicitly oracle outer jump control."""
import numpy as np
from wheelleg_warp.autonomy import sensor_precontact,precontact_jump,proprioception,lidar_inertial_height,lidar_sector_stream,world


class LidarPrecontact(sensor_precontact.SensorPrecontact):
    def __init__(self,*,closed_loop=False):
        super().__init__(1.,closed_loop=closed_loop)
        self.observer=lidar_inertial_height.LidarInertialHeight(mount_position=world.LIDAR_MOUNT,
            range_velocity_update=False,temporal_normal=True)
        self.stream=lidar_sector_stream.SectorStream();self.scan_packet=None

    def __call__(self,model,data,state):
        self.packet=proprioception.capture_sensors(model,data)
        self.scan_packet=self.stream.capture(model,data)
        self.estimate=self.observer.update(self.packet,self.scan_packet)
        if self.closed_loop and state.jp in ('JUMP','FLY') and (not np.isfinite(self.estimate['lidar_age_s']) or self.estimate['lidar_age_s']>.05):
            raise RuntimeError('Precontact prototype lost declared fresh reference-height support')
        precontact_jump.PrecontactJump.__call__(self,model,data,state)
