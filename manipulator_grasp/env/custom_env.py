# objects_mod.py
import os
from robosuite.models.objects import MujocoXMLObject

ASSETS_DIR = "/home/dpy/Desktop/YOLO_World-SAM-GraspNet/manipulator_grasp/assets/objects"

class BananaObject(MujocoXMLObject):
    """香蕉单体对象（来源：assets/objects/banana.xml）"""
    def __init__(self, name="banana_obj"):
        xml_path = os.path.join(ASSETS_DIR, "banana.xml")
        super().__init__(
            fname=xml_path,
            name=name,                       # merge 后顶层命名空间
            joints=[dict(type="free", damping="0.0005")],  # 冗余声明，无妨
            obj_type="all",
            duplicate_collision_geoms=True,
        )

class AppleObject(MujocoXMLObject):
    """苹果单体对象（来源：assets/objects/apple.xml）"""
    def __init__(self, name="apple_obj"):
        xml_path = os.path.join(ASSETS_DIR, "apple.xml")
        super().__init__(
            fname=xml_path,
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,
        )
class BoxObject(MujocoXMLObject):
    """方盒单体对象（来源：assets/objects/box.xml）"""
    def __init__(self, name="box_obj"):
        xml_path = "/home/dpy/Desktop/YOLO_World-SAM-GraspNet/manipulator_grasp/assets/objects/box.xml"
        super().__init__(
            fname=xml_path,
            name=name,
            joints=[dict(type="free", damping="0.0005")],
            obj_type="all",
            duplicate_collision_geoms=True,
        )
class TableObject(MujocoXMLObject):
    """桌子（静态网格）"""
    def __init__(self, name="table_obj"):
        xml_path = "/home/dpy/Desktop/YOLO_World-SAM-GraspNet/manipulator_grasp/assets/objects/table.xml"
        super().__init__(
            fname=xml_path,
            name=name,
            # 桌子无 joint（静态），这里不声明 joints
            obj_type="all",
            duplicate_collision_geoms=True,
        )
