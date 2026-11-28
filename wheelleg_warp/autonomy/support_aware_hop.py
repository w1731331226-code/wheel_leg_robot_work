"""Feed the previous completed public support estimate into the next inertial update."""
from wheelleg_warp.autonomy.landmark_landing_hop import LandmarkLandingHop
from wheelleg_warp.autonomy.support_referenced_observer import SupportReferencedWheelHeight


class SupportAwareHop(LandmarkLandingHop):
    def __init__(self,model,nominal,parameters,*,known_horizontal_reference_m):
        super().__init__(model,nominal,parameters,known_horizontal_reference_m=known_horizontal_reference_m)
        self.observer=SupportReferencedWheelHeight(nominal)

    def evaluate(self,model,estimate,state):
        output=super().evaluate(model,estimate,state)
        contact=self.contact_reference
        offsets=contact['wheel_clearance_global']-contact['wheel_clearance']
        self.observer.set_support_reference(offsets,self.observed_support['valid'],float(estimate['time_s']))
        return output
