"""Small public-only actor/critic forward prototype;no collector,optimizer or action execution.

Voxel z bins remain separate channels. The map carries short-lived ray history in
current heading coordinates;legacy2D/proprioception/execution histories remain explicit.
"""
import numpy as np
import torch
from torch import nn
from wheelleg_warp.autonomy import clearance_observation as view,local_ray_space as space,high_level_observation as base
from wheelleg_warp.autonomy.ground_skill_bridge import STATE_FIELDS
from wheelleg_warp.autonomy.high_level_actions import MODES,WIDTH

CHANNELS=3*space.OUTPUT_SHAPE[0]+9
BODY_WIDTH=3*len(base.PROPRIO_FIELDS)+3*len(base.EXECUTION_FIELDS)+18+3*len(STATE_FIELDS)+3+3+4+2+6+6


def public_tensors(features,*,device='cpu'):
    view.checked_view(features)
    state=np.asarray(features['space_state']);age=np.asarray(features['space_age_s'])
    volume=np.concatenate([(state==space.OCCUPIED).astype(np.float32),(state==space.FREE).astype(np.float32),age.astype(np.float32)/space.MAX_AGE])
    valid=np.asarray(features['map_valid_history'])
    legacy=np.concatenate([np.where(valid,np.clip(features['map_height_history_m']/.6,-1.,1.),0.).astype(np.float32),
        valid.astype(np.float32),np.asarray(features['map_age_history_s'],dtype=np.float32)/space.MAX_AGE])
    image=np.concatenate([volume,legacy])
    keys=('proprio_history','execution_history','posture_reference_history','bridge_state_history','history_valid','history_dt_s',
          'waypoints_relative_m','waypoint_valid','request_allowed_modes','formal_mode_admitted')
    body=np.concatenate([np.asarray(features[k],dtype=np.float32).ravel() for k in keys])
    if image.shape!=(CHANNELS,*space.OUTPUT_SHAPE[1:]) or body.shape!=(BODY_WIDTH,) or not np.isfinite(image).all() or not np.isfinite(body).all():
        raise ValueError('Finite explicit public actor inputs required')
    return torch.as_tensor(image,device=device),torch.as_tensor(body,device=device)


class PublicActorCritic(nn.Module):
    def __init__(self,*,body_width=BODY_WIDTH):
        super().__init__()
        if type(body_width) is not int or body_width<=0:raise ValueError('Positive declared body input width required')
        self.body_width=body_width
        self.map_encoder=nn.Sequential(nn.Conv2d(CHANNELS,16,3,stride=2,padding=1),nn.ELU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.ELU(),nn.AdaptiveAvgPool2d((3,2)),nn.Flatten())
        self.shared=nn.Sequential(nn.Linear(192+body_width,128),nn.ELU(),nn.Linear(128,128),nn.ELU())
        self.skill_head=nn.Linear(128,len(MODES));self.parameter_head=nn.Linear(128,len(MODES)*WIDTH*2);self.value_head=nn.Linear(128,1)

    def encode(self,image,body):
        if image.ndim!=4 or image.shape[1:]!=(CHANNELS,*space.OUTPUT_SHAPE[1:]) or body.shape!=(image.shape[0],self.body_width) or not image.shape[0]:
            raise ValueError('Matched batched public spatial/body tensors required')
        if not torch.isfinite(image).all() or not torch.isfinite(body).all():raise ValueError('Nonfinite network input')
        return self.shared(torch.cat([self.map_encoder(image),body],dim=1))

    def forward(self,image,body):
        hidden=self.encode(image,body)
        return dict(skill_logits=self.skill_head(hidden),parameter_raw=self.parameter_head(hidden).reshape(-1,len(MODES),WIDTH,2),
                    value=self.value_head(hidden).squeeze(-1))
