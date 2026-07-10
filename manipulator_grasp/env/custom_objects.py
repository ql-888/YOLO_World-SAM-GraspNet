"""
自定义物体类，用于添加Apple和Banana到robosuite环境
"""
import numpy as np
import os
from robosuite.models.objects import MujocoXMLObject, BoxObject as RobosuiteBoxObject, BallObject, CylinderObject
from robosuite.utils.mjcf_utils import xml_path_completion

class AppleObject(MujocoXMLObject):
    """
    苹果物体 - 使用真正的Apple.STL文件
    """
    def __init__(self, name="apple"):
        xml_path = os.path.join(os.path.dirname(__file__), "../assets/objects/apple.xml")
        print(f"✅ 创建AppleObject: {name}")
        super().__init__(
            fname=xml_path,
            name=name,
            joints=[dict(type="free", damping="0.0005")],  # 按照官方文档添加joints
            obj_type="all",
            duplicate_collision_geoms=True,
        )

class BananaObject(MujocoXMLObject):
    """
    香蕉物体 - 使用真正的Banana.STL文件
    """
    def __init__(self, name="banana"):
        xml_path = os.path.join(os.path.dirname(__file__), "../assets/objects/banana.xml")
        print(f"✅ 创建BananaObject: {name}")
        super().__init__(
            fname=xml_path,
            name=name,
            joints=[dict(type="free", damping="0.0005")],  # 按照官方文档添加joints
            obj_type="all",
            duplicate_collision_geoms=True,
        )

class BoxObject(RobosuiteBoxObject):
    """
    盒子物体 - 使用robosuite的BoxObject
    """
    def __init__(self, name="box"):
        print(f"✅ 创建BoxObject: {name}")
        super().__init__(
            name=name,
            size=[0.025, 0.025, 0.025],  # 边长2.5cm
            rgba=[0.6, 0.4, 0.2, 1.0],  # 棕色
            density=600,
        )
