"""Sensor precontact override; the surrounding legacy phase/LQR remains oracle."""
from wheelleg_warp.autonomy import inertial_bridge,precontact_jump,proprioception


class SensorPrecontact(precontact_jump.PrecontactJump):
    def __init__(self,approach_speed=1.,*,closed_loop=False):
        super().__init__(approach_speed)
        self.observer=inertial_bridge.InertialBridge();self.closed_loop=bool(closed_loop)
        self.estimate=None;self.packet=None

    def __call__(self,model,data,state):
        self.packet=proprioception.capture_sensors(model,data)
        self.estimate=self.observer.update(self.packet)
        super().__call__(model,data,state)

    def measurements(self,model,data,ground):
        if not self.closed_loop:
            return super().measurements(model,data,ground)
        e=self.estimate
        if e is None:raise RuntimeError('Sensor update required before control')
        rotation=e['pose_world'][:3,:3]
        return dict(clear=e['wheel_clearance'],velocities=e['wheel_center_vz'],rotation=rotation,
            omega_world=rotation@e['gyro'],base_vz=float(e['velocity_world'][2]))
