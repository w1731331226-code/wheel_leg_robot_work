"""Whitelisted owned-software reference features;no inferred skill admission or physical labels."""
import numpy as np

FIELDS=('applied_left_length_m','applied_right_length_m','applied_roll_rad',
        'accepted_left_length_m','accepted_right_length_m','accepted_roll_rad')
CONTRACT='owned_ground_posture_reference_v0.1'


def reference_features(reference):
    if reference is None:return dict(contract=CONTRACT,available=False,values=np.zeros(len(FIELDS),dtype=np.float32))
    value=np.r_[reference.lengths_m,reference.roll_rad,reference.target_lengths_m,reference.target_roll_rad]
    if value.shape!=(len(FIELDS),) or not np.isfinite(value).all():raise ValueError('Finite owned posture reference required')
    return dict(contract=CONTRACT,available=True,values=value.astype(np.float32))
