"""Shared classic departure confirmation for ground, top and gap landing domains."""
import numpy as np
from wheelleg_warp.autonomy.confirmed_lift_hop import make_control
from wheelleg_warp.autonomy.support_aware_hop import SupportAwareHop
from wheelleg_warp.autonomy.top_landing_hop import TopLandingHop
from wheelleg_warp.autonomy.gap_hop import GapHop


class ConfirmedDeparture:
    def configure(self,parameters):
        super().configure(parameters)
        self._classic=make_control(parameters.force_scale,2.)

    def _run_classic(self,model,feedback,state,residual=None):
        # Keep measured contact loss separate from completion of wheel lift.
        feedback.jump_lift_confirmed=bool(np.min(self.contact_reference['wheel_clearance'])>=.003)
        return super()._run_classic(model,feedback,state,residual=residual)


class ConfirmedGroundHop(ConfirmedDeparture,SupportAwareHop):
    pass


class ConfirmedTopHop(ConfirmedDeparture,TopLandingHop):
    pass


class ConfirmedGapHop(ConfirmedDeparture,GapHop):
    pass
