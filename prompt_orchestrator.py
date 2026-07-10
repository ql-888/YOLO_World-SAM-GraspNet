"""
Prompt 编排器 (Prompt Orchestrator)

作用：System + Scene + Few-shot → 子任务Prompt
论文依据：结构化提示 + CoT推理 (图8, 附录A)
"""

from typing import Dict, List, Optional
from memory_service import ExperienceEntry
import json


class PromptOrchestrator:
    """
    Prompt编排器
    
    支持三种子任务：
    1. 方向判定 (DirectionJudge)
    2. 换视角决策 (ViewShift)
    3. 步长缩放 (ScaleFuzzyGain)
    """
    
    def __init__(self):
        self.system_prompts = {
            'direction': self._build_direction_system_prompt(),
            'viewshift': self._build_viewshift_system_prompt(),
            'scale': self._build_scale_system_prompt()
        }
    
    def build_prompt(
        self,
        task: str,  # 'direction' | 'viewshift' | 'scale'
        scene_text: str,
        experiences: List[Dict],  # from memory.search()
        constraints: Optional[Dict] = None
    ) -> str:
        """
        构建完整Prompt
        
        结构：
        1. System提示（任务定义+输出格式+硬约束）
        2. Scene当前场景
        3. Few-shot经验（Top-3）
        4. Output要求
        
        论文：三段式Prompt结构
        """
        # 1. System
        system = self.system_prompts.get(task, "")
        if constraints:
            system += self._format_constraints(constraints)
        
        # 2. Scene
        scene = self._format_scene(scene_text)
        
        # 3. Few-shot
        fewshot = self._format_fewshot_examples(experiences, task)
        
        # 4. Output
        output_spec = self._get_output_specification(task)
        
        # 拼接
        prompt = f"""{system}

{scene}

{fewshot}

{output_spec}

请严格按照JSON格式输出，不要有任何额外文字。"""
        
        return prompt
    
    # ========================================================================
    # System Prompts (针对每个子任务)
    # ========================================================================
    
    def _build_direction_system_prompt(self) -> str:
        """方向判定任务系统提示"""
        return """# 任务：物体方向与姿态判定

你是机器人视觉专家。根据场景描述和历史经验，判断目标物体的最佳接近方向。

## 输出字段：
- **heading**: 方向标签 (如 "north", "east", "northeast" 等)
- **label**: 姿态标签 (如 "upright", "lying", "tilted")
- **confidence**: 置信度 (0.0-1.0)
- **reasons**: 推理要点 (1-3条)

## 方向定义：
- north: 向北(+Y)
- south: 向南(-Y)
- east: 向东(+X)
- west: 向西(-X)
- up: 向上(+Z)
- down: 向下(-Z)
- northeast, northwest, southeast, southwest: 对角线方向"""
    
    def _build_viewshift_system_prompt(self) -> str:
        """换视角任务系统提示"""
        return """# 任务：是否需要换视角及参数

你是机器人规划专家。根据当前场景和历史经验，判断是否需要先换视角以减少遮挡/反光。

## 输出字段：
- **action**: "ViewShift" 或 "NoShift"
- **params**: {"dx": float, "dy": float, "dz": float, "dyaw": float}  # 单位：米和度
  - dx, dy, dz: 末端位置增量 (米)
  - dyaw: 偏航角增量 (度)
- **confidence**: 置信度 (0.0-1.0)
- **reasons**: 推理要点 (1-3条)

## 决策原则：
1. 遮挡>50% 或 反光强：优先换视角
2. 边界距离<5cm：需绕行
3. 上次失败：尝试不同视角
4. 可见度已足够：NoShift"""
    
    def _build_scale_system_prompt(self) -> str:
        """步长缩放任务系统提示"""
        return """# 任务：步长缩放建议

你是机器人控制专家。根据场景风险和不确定性，给出步长缩放系数。

## 输出字段：
- **action**: "ScaleFuzzyGain"
- **params**: {"multiplier": float}  # 缩放系数 (0.5-2.0)
  - <1.0: 减小步长（高风险/不确定）
  - =1.0: 保持默认
  - >1.0: 增大步长（低风险/清晰）
- **confidence**: 置信度 (0.0-1.0)
- **reasons**: 推理要点 (1-3条)

## 决策原则：
1. 边界近/遮挡高/反光强 → multiplier<1.0
2. 可见度高/无障碍 → multiplier>1.0
3. 上次失败 → multiplier<0.8"""
    
    # ========================================================================
    # 辅助格式化函数
    # ========================================================================
    
    def _format_constraints(self, constraints: Dict) -> str:
        """格式化硬约束"""
        lines = ["\n## 硬约束："]
        if 'force_limit' in constraints:
            lines.append(f"- 最大力：{constraints['force_limit']}N")
        if 'speed_limit' in constraints:
            lines.append(f"- 最大速度：{constraints['speed_limit']}m/s")
        if 'forbidden_zones' in constraints:
            lines.append(f"- 禁区：{constraints['forbidden_zones']}")
        return "\n".join(lines)
    
    def _format_scene(self, scene_text: str) -> str:
        """格式化当前场景"""
        return f"""## 当前场景：
{scene_text}"""
    
    def _format_fewshot_examples(
        self,
        experiences: List[Dict],
        task: str
    ) -> str:
        """
        格式化Few-shot经验
        
        论文：Top-3经验作为示例
        """
        if not experiences:
            return "## 历史经验：\n（无相关经验）"
        
        lines = ["## 历史经验（学习这些成功案例）："]
        
        for i, exp_dict in enumerate(experiences, 1):
            exp = exp_dict['experience']
            sim = exp_dict['similarity']
            
            lines.append(f"\n### 示例 {i} (相似度={sim:.2f}):")
            lines.append(f"**场景**: {exp.scene}")
            lines.append(f"**决策**: {json.dumps(exp.decision, ensure_ascii=False)}")
            lines.append(f"**推理**: {', '.join(exp.reasoning)}")
            lines.append(f"**结果**: 成功={exp.outcome['success']}, 质量={exp.outcome.get('quality', 0):.2f}, 时间={exp.outcome.get('time', 0):.1f}s")
            lines.append(f"**标签**: {', '.join(exp.tags)}")
        
        return "\n".join(lines)
    
    def _get_output_specification(self, task: str) -> str:
        """输出格式说明"""
        if task == 'direction':
            example = {
                "heading": "northeast",
                "label": "upright",
                "confidence": 0.85,
                "reasons": ["物体主轴朝向东北", "俯视视角适合判断"]
            }
        elif task == 'viewshift':
            example = {
                "action": "ViewShift",
                "params": {"dx": 0.15, "dy": -0.05, "dz": 0.10, "dyaw": 20},
                "confidence": 0.77,
                "reasons": ["遮挡大先换视角", "边界近右侧绕行"]
            }
        else:  # scale
            example = {
                "action": "ScaleFuzzyGain",
                "params": {"multiplier": 0.7},
                "confidence": 0.82,
                "reasons": ["边界距离近需谨慎", "反光强降低步长"]
            }
        
        return f"""## 要求输出：
严格按以下JSON格式输出，不要有任何额外文字：

```json
{json.dumps(example, indent=2, ensure_ascii=False)}
```"""


def test_prompt_orchestrator():
    """测试Prompt编排器"""
    print("="*70)
    print("🧪 测试Prompt编排器")
    print("="*70)
    
    orchestrator = PromptOrchestrator()
    
    # 模拟场景
    scene = "桌面场景；不锈钢杯；遮挡60%，镜面反光强；距边界5cm；上次吸盘滑移；相机俯视35°；建议侧向平行夹爪；风险：边界。"
    
    # 模拟经验（来自memory.search()的结果）
    from memory_service import ExperienceEntry
    experiences = [
        {
            'experience': ExperienceEntry(
                scene="桌面场景；不锈钢杯；遮挡55%，镜面反光强；距边界6cm。",
                decision={"type": "ViewShift", "params": {"dx": 0.15, "dy": -0.05, "dz": 0.10, "dyaw": 20}},
                reasoning=["遮挡大先换视角", "边界近需绕行"],
                outcome={"success": True, "quality": 0.84, "time": 13.2, "travel": 2.1},
                tags=["高反光", "边界抓取"],
                timestamp="2024-11-08T10:00:00",
                entry_id="exp_001"
            ),
            'similarity': 0.92
        },
        {
            'experience': ExperienceEntry(
                scene="桌面场景；玻璃杯；遮挡50%，镜面反光强。",
                decision={"type": "ViewShift", "params": {"dx": 0.12, "dy": 0.08, "dz": 0.05, "dyaw": 15}},
                reasoning=["反光强需调整角度"],
                outcome={"success": True, "quality": 0.78, "time": 11.5, "travel": 1.8},
                tags=["高反光"],
                timestamp="2024-11-08T09:00:00",
                entry_id="exp_002"
            ),
            'similarity': 0.85
        }
    ]
    
    # 测试各个子任务
    print("\n1. 方向判定Prompt:")
    print("-"*70)
    prompt1 = orchestrator.build_prompt('direction', scene, experiences[:2])
    print(prompt1[:500] + "...\n")
    
    print("\n2. 换视角决策Prompt:")
    print("-"*70)
    prompt2 = orchestrator.build_prompt('viewshift', scene, experiences)
    print(prompt2[:500] + "...\n")
    
    print("\n3. 步长缩放Prompt:")
    print("-"*70)
    prompt3 = orchestrator.build_prompt('scale', scene, experiences[:1])
    print(prompt3[:500] + "...\n")
    
    print("✅ 测试完成")


if __name__ == "__main__":
    test_prompt_orchestrator()
