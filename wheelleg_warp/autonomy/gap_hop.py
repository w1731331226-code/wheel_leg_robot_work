"""Use the observed far-bank face for the existing public landmark alignment."""
from wheelleg_warp.autonomy.top_landing_hop import TopLandingHop
from wheelleg_warp.autonomy.front_landmark import FrontLandmarkAlignment
from wheelleg_warp.autonomy.lidar_gap import LidarGapGeometry


class GapFaceAlignment(FrontLandmarkAlignment):
    def __init__(self):
        super().__init__();self.sensor=LidarGapGeometry()

    def update(self,packet,estimate):
        result=super().update(packet,estimate);result['domain']='Same observed far-bank vertical face;normal translation only,not general SLAM';return result


class GapHop(TopLandingHop):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.terrain_geometry=LidarGapGeometry();self.front_alignment=GapFaceAlignment()
