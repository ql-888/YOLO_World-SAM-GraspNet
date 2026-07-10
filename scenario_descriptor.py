"""
场景描述器 (Scenario Descriptor)

作用：把感知与状态转成可比对、可嵌入的简短文本
论文依据：场景编码是记忆检索的关键 (图6)
"""

import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class ScenarioData:
    """结构化场景数据"""
    env: str = "tabletop"
    target: str = ""
    occlusion: float = 0.0
    reflective: bool = False
    boundary_dist: float = 0.0
    last_outcome: str = "none"
    cam_elev_deg: float = 0.0
    best_grasp_hint: str = ""
    risk: str = "none"
    
    # 扩展字段
    detection_conf: float = 0.0
    mask_quality: float = 0.0
    attempts: int = 0
    ee_position: List[float] = None


class ScenarioDescriptor:
    """
    场景描述器：结构化数据 → 固定格式文本
    
    设计原则：
    1. 固定字段顺序（保证检索稳定性）
    2. 简洁（2-4句话）
    3. 包含关键决策信息
    """
    
    def __init__(self):
        # 固定字段顺序模板
        self.template_fields = [
            "env", "target", "occlusion", "reflective",
            "boundary_dist", "last_outcome", "cam_elev_deg",
            "best_grasp_hint", "risk"
        ]
    
    def describe(self, scenario: ScenarioData) -> str:
        """
        生成场景描述文本
        
        格式：
        "桌面场景；不锈钢杯在箱体后方遮挡60%，镜面反光强；
         上次吸盘滑移；相机俯视35°；最佳候选抓取为侧向平行夹爪，
         需从右侧留5cm安全距离。"
        """
        parts = []
        
        # 环境与目标
        parts.append(f"{self._translate_env(scenario.env)}")
        parts.append(f"{scenario.target}")
        
        # 遮挡与反光
        if scenario.occlusion > 0:
            occlusion_desc = f"遮挡{int(scenario.occlusion*100)}%"
            if scenario.reflective:
                occlusion_desc += "，镜面反光强"
            parts.append(occlusion_desc)
        elif scenario.reflective:
            parts.append("镜面反光强")
        
        # 边界距离
        if scenario.boundary_dist > 0 and scenario.boundary_dist < 0.10:
            parts.append(f"距边界{scenario.boundary_dist*100:.0f}cm")
        
        # 上次结果
        if scenario.last_outcome != "none":
            parts.append(f"上次{self._translate_outcome(scenario.last_outcome)}")
        
        # 相机视角
        if scenario.cam_elev_deg > 0:
            parts.append(f"相机俯视{int(scenario.cam_elev_deg)}°")
        
        # 抓取建议
        if scenario.best_grasp_hint:
            parts.append(f"建议{self._translate_grasp(scenario.best_grasp_hint)}")
        
        # 风险标记
        if scenario.risk != "none":
            parts.append(f"风险：{self._translate_risk(scenario.risk)}")
        
        # 拼接成固定格式
        description = "；".join(parts) + "。"
        return description
    
    def describe_structured(self, scenario: ScenarioData) -> Dict:
        """
        生成结构化描述（供向量化或LLM阅读）
        
        返回固定字段顺序的字典
        """
        return {
            "environment": scenario.env,
            "target_object": scenario.target,
            "occlusion_ratio": scenario.occlusion,
            "is_reflective": scenario.reflective,
            "boundary_distance": scenario.boundary_dist,
            "previous_outcome": scenario.last_outcome,
            "camera_elevation": scenario.cam_elev_deg,
            "grasp_hint": scenario.best_grasp_hint,
            "risk_level": scenario.risk,
            "detection_confidence": scenario.detection_conf,
            "mask_quality": scenario.mask_quality,
            "attempt_count": scenario.attempts
        }
    
    # 翻译辅助函数
    def _translate_env(self, env: str) -> str:
        mapping = {
            "tabletop": "桌面场景",
            "bin": "箱体场景",
            "shelf": "货架场景"
        }
        return mapping.get(env, env)
    
    def _translate_outcome(self, outcome: str) -> str:
        mapping = {
            "slip": "吸盘滑移",
            "collision": "碰撞",
            "timeout": "超时",
            "fail": "失败",
            "none": "无"
        }
        return mapping.get(outcome, outcome)
    
    def _translate_grasp(self, hint: str) -> str:
        mapping = {
            "parallel_side": "侧向平行夹爪",
            "top_down": "俯视抓取",
            "angular": "倾斜抓取"
        }
        return mapping.get(hint, hint)
    
    def _translate_risk(self, risk: str) -> str:
        mapping = {
            "edge": "边界",
            "force": "力过大",
            "occlusion": "遮挡严重",
            "none": "无"
        }
        return mapping.get(risk, risk)


def test_scenario_descriptor():
    """测试场景描述器"""
    descriptor = ScenarioDescriptor()
    
    # 测试案例1
    scenario1 = ScenarioData(
        env="tabletop",
        target="不锈钢杯",
        occlusion=0.60,
        reflective=True,
        boundary_dist=0.05,
        last_outcome="slip",
        cam_elev_deg=35,
        best_grasp_hint="parallel_side",
        risk="edge"
    )
    
    text1 = descriptor.describe(scenario1)
    print("场景描述1:")
    print(text1)
    print()
    
    # 测试案例2
    scenario2 = ScenarioData(
        env="bin",
        target="banana",
        occlusion=0.30,
        reflective=False,
        boundary_dist=0.15,
        last_outcome="none",
        cam_elev_deg=45,
        best_grasp_hint="top_down",
        risk="none"
    )
    
    text2 = descriptor.describe(scenario2)
    print("场景描述2:")
    print(text2)
    print()
    
    # 结构化输出
    struct = descriptor.describe_structured(scenario1)
    print("结构化描述:")
    import json
    print(json.dumps(struct, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    test_scenario_descriptor()
