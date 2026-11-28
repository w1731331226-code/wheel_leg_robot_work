"""Classical differential virtual-leg-angle PD; mean LQR task remains unchanged."""
import math
import numpy as np
from state_estimation import leg_kinematics
from rm_controller import SixStateController

def difference(q,dq):
    legs=[leg_kinematics(q[j],dq[j]) for j in range(2)]
    angles=np.array([math.atan2(v[0][0],-v[0][1]) for v in legs])
    rates=np.array([legs[j][3][:,1]@dq[j] for j in range(2)])
    return float(angles[0]-angles[1]),float(rates[0]-rates[1]),legs

class CoordinatedGround(SixStateController):
    def __init__(self,model,design,*,stiffness,damping):
        super().__init__(model,design)
        if not np.isfinite([stiffness,damping]).all() or min(stiffness,damping)<=0:raise ValueError('Positive model-derived differential gains required')
        self.stiffness=float(stiffness);self.damping=float(damping);self.started=None;self.diagnostic={}

    def apply(self,model,data,state):
        super().apply(model,data,state)
        delta,rate,legs=difference(data.qpos[self.qadr],data.qvel[self.vadr])
        enabled=bool(getattr(state,'leg_coordination_enabled',False) and state.jp=='DRIVE')
        if not enabled:self.started=None
        elif self.started is None:self.started=float(state.boot_t)
        u=0. if not enabled else float(np.clip((state.boot_t-self.started)/.1,0.,1.))
        blend=u*u*(3.-2.*u);torque=blend*(-self.stiffness*delta-self.damping*rate)
        for j,sign in enumerate((1.,-1.)):
            data.ctrl[self.hip_actuators[j]]+=legs[j][3][:,1]*(sign*torque)
        self.diagnostic=dict(enabled=enabled,angle_difference_rad=delta,rate_difference_rad_s=rate,blend=blend,virtual_differential_torque_Nm=torque)
        # sim.control still owns the unique final six-motor limits/peak clock.
