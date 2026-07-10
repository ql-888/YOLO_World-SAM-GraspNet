# manipulator_grasp/assets/objects/objects.py
# 作用：把 assets/objects 下的 XML 物体注册成 Python 类，便于场景中统一创建/放置

import os
from typing import Dict, Type, Optional, Sequence

from robosuite.models.objects import MujocoXMLObject


_ASSETS_DIR = os.path.join(os.path.dirname(__file__))

def _asset(path: str) -> str:
    return os.path.normpath(os.path.join(_ASSETS_DIR, path))


# -------------------- 物体封装类 --------------------

class AppleObject(MujocoXMLObject):
    """苹果（网格 + 贴图），默认自由体（free joint）"""
    def __init__(self, name: str = "Apple",
                 joints: Optional[Sequence[dict]] = None):
        xml_path = _asset("apple.xml")
        super().__init__(
            fname=xml_path,
            name=name,
            joints=joints if joints is not None else [dict(type="free", damping=5e-4)],
            obj_type="all",
            duplicate_collision_geoms=True,
        )

class BananaObject(MujocoXMLObject):
    """香蕉（网格 + 贴图），默认自由体（free joint）"""
    def __init__(self, name: str = "Banana",
                 joints: Optional[Sequence[dict]] = None):
        xml_path = _asset("banana.xml")
        super().__init__(
            fname=xml_path,
            name=name,
            joints=joints if joints is not None else [dict(type="free", damping=5e-4)],
            obj_type="all",
            duplicate_collision_geoms=True,
        )

class BoxObject(MujocoXMLObject):
    """木盒（长方体），默认自由体（free joint）"""
    def __init__(self, name: str = "Box",
                 joints: Optional[Sequence[dict]] = None):
        xml_path = _asset("box.xml")
        super().__init__(
            fname=xml_path,
            name=name,
            joints=joints if joints is not None else [dict(type="free", damping=0.1)],
            obj_type="all",
            duplicate_collision_geoms=True,
        )

class TBlockObject(MujocoXMLObject):
    """T 形块（由两个 box 组成），默认自由体（free joint）"""
    def __init__(self, name: str = "T_block",
                 joints: Optional[Sequence[dict]] = None):
        xml_path = _asset("t_block.xml")
        super().__init__(
            fname=xml_path,
            name=name,
            joints=joints if joints is not None else [dict(type="free", damping=5e-4)],
            obj_type="all",
            duplicate_collision_geoms=True,
        )

class TableObject(MujocoXMLObject):
    """桌子（静态网格，不加关节）"""
    def __init__(self, name: str = "Table",
                 joints: Optional[Sequence[dict]] = None):
        xml_path = _asset("table.xml")
        # 桌子是静态物体 -> joints=None（或空列表）
        super().__init__(
            fname=xml_path,
            name=name,
            joints=[],
            obj_type="all",
            duplicate_collision_geoms=True,
        )


# -------------------- 统一注册表 --------------------

OBJECTS_REGISTRY: Dict[str, Type[MujocoXMLObject]] = {
    "apple":  AppleObject,
    "banana": BananaObject,
    "box":    BoxObject,
    "tblock": TBlockObject,
    "table":  TableObject,
}


# -------------------- 便捷工厂函数 --------------------

def make_object(kind: str, name: Optional[str] = None, **kwargs) -> MujocoXMLObject:
    """
    便捷创建：
      obj = make_object("banana", name="Banana", joints=[...])
    """
    key = kind.lower()
    assert key in OBJECTS_REGISTRY, f"未知物体类型：{kind}，可选 {list(OBJECTS_REGISTRY.keys())}"
    cls = OBJECTS_REGISTRY[key]
    if name is None:
        # 默认首字母大写作为实例名
        name = cls.__name__.replace("Object", "")
    return cls(name=name, **kwargs)
