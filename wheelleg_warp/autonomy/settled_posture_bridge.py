"""Finish a ground posture request's deadline when its measured target is reached."""
from .ground_skill_bridge import GroundSkillBridge


class SettledPostureBridge(GroundSkillBridge):
    def after_control(self,state,estimate,confidence):
        super().after_control(state,estimate,confidence)
        if self._deadline is not None and self._target_met and not self.failure:
            self.events.append(dict(time_s=float(estimate['time_s']),event='posture_target_reached',
                completed_deadline_s=self._deadline,physical_success_claim=False))
            self._deadline=None
