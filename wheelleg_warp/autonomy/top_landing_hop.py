"""Observed top-footprint validation with causal per-wheel support estimation."""
from types import FunctionType
from wheelleg_warp.autonomy.support_aware_hop import SupportAwareHop
from wheelleg_warp.autonomy.landmark_landing_hop import LandmarkLandingHop
from wheelleg_warp.autonomy.top_landing_plan import top_footprint_support


class TopLandingHop(SupportAwareHop):
    _revalidate_landing=FunctionType(LandmarkLandingHop._revalidate_landing.__code__,
        dict(LandmarkLandingHop._revalidate_landing.__globals__,footprint_support=top_footprint_support),'revalidate_observed_top',
        LandmarkLandingHop._revalidate_landing.__defaults__,LandmarkLandingHop._revalidate_landing.__closure__)
