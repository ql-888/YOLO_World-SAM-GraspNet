"""
LLM-NBV Advisor: 大模型辅助的NBV方向选择器

功能：
1. 根据目标物体名称和当前检测状态，让大模型推荐探索方向
2. 大模型可以基于物体的语义特征（形状、常见摆放方式等）给出建议
3. 与模糊控制器结合，提供更智能的探索策略

使用方法：
    advisor = LLMNBVAdvisor(api_key="your_key", model="gpt-4")
    recommendations = advisor.get_direction_recommendations(
        target_object="banana",
        current_detection={"confidence": 0.5, "area": 5000},
        history=[...]
    )
"""

import json
import numpy as np
from typing import Dict, List, Optional, Tuple
import os


class LLMNBVAdvisor:
    """
    大模型辅助的NBV方向选择器
    """
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        model: str = "gpt-4",
        api_base: Optional[str] = None,
        use_local: bool = False,
        local_model: str = "qwen2.5:7b"
    ):
        """
        初始化LLM顾问
        
        参数:
            api_key: OpenAI API密钥（如果使用OpenAI，默认从环境变量读取）
            model: 模型名称（gpt-4, gpt-3.5-turbo等）
            api_base: API基础URL（用于自定义端点，默认从环境变量OPENAI_BASE_URL读取）
            use_local: 是否使用本地模型（如Ollama）
            local_model: 本地模型名称
        """
        self.use_local = use_local
        self.model = model
        self.local_model = local_model
        
        if use_local:
            print(f"🤖 使用本地LLM: {local_model}")
            try:
                import ollama
                self.client = ollama
                print(f"   ✅ Ollama客户端已加载")
            except ImportError:
                print(f"   ❌ 请安装ollama: pip install ollama")
                raise
        else:
            # 从环境变量读取配置
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            api_base = api_base or os.getenv("OPENAI_BASE_URL")
            
            print(f"🤖 使用OpenAI API: {model}")
            print(f"   API Base: {api_base or 'https://api.openai.com/v1 (默认)'}")
            
            if not api_key:
                raise ValueError("未找到OPENAI_API_KEY！请设置环境变量或传入api_key参数")
            
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=api_key,
                    base_url=api_base  # 支持中转API
                )
                print(f"   ✅ OpenAI客户端已加载")
            except ImportError:
                print(f"   ❌ 请安装openai: pip install openai")
                raise
        
        # 方向映射（与NBV探索器一致）
        self.direction_names = {
            0: "中心点",
            1: "XY-0° (正东)",
            2: "XY-45° (东北)",
            3: "XY-90° (正北)",
            4: "XY-135° (西北)",
            5: "XY-180° (正西)",
            6: "XY-225° (西南)",
            7: "XY-270° (正南)",
            8: "XY-315° (东南)",
            9: "Z+7cm (向上)",
            10: "Z-7cm (向下)"
        }
    
    def _build_prompt(
        self,
        target_object: str,
        current_detection: Dict,
        history: List[Dict],
        round_num: int,
        available_directions: List[int]
    ) -> str:
        """
        构建发送给大模型的提示词（参考LMP的few-shot prompt设计）
        """
        # 历史信息摘要
        history_summary = ""
        if history:
            recent = history[-3:]  # 最近3轮
            history_summary = "\n".join([
                f"Round {h['round']}: direction={h['direction']} ({self.direction_names.get(h['direction'], 'unknown')}), "
                f"score={h['score']:.1f}, confidence={h.get('confidence', 0):.2f}"
                for h in recent
            ])
        
        # 可用方向列表
        available_dirs_list = [
            f"  {d}: {self.direction_names.get(d, 'unknown')}"
            for d in available_directions
        ]
        available_dirs_str = "\n".join(available_dirs_list)
        
        # 参考LMP风格的few-shot prompt
        prompt = f"""You are a robot vision expert helping a robot arm find the best viewing angle to detect objects using an eye-in-hand camera.

# Few-shot Examples:

## Example 1:
target_object = "banana"
current_state = {{"confidence": 0.35, "area": 5000, "score": 450}}
available_directions = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
# Analysis: Banana is elongated and curved. Side views (perpendicular to the curve) show more distinctive features.
# Recommendation:
{{
    "recommended_directions": [
        {{"direction": 3, "reason": "Side view from north captures the curved shape profile", "priority": 1}},
        {{"direction": 7, "reason": "Side view from south provides alternative angle", "priority": 2}},
        {{"direction": 9, "reason": "Slightly higher angle shows more surface area", "priority": 3}}
    ],
    "directions_to_exclude": [
        {{"direction": 1, "reason": "End-on view shows minimal distinctive features"}},
        {{"direction": 5, "reason": "Opposite end-on view, also poor"}}
    ],
    "overall_strategy": "Prioritize side views perpendicular to banana's curve, avoid end-on views"
}}

## Example 2:
target_object = "apple"
current_state = {{"confidence": 0.45, "area": 8000, "score": 600}}
available_directions = [2, 3, 4, 5, 6, 7, 8, 9, 10]
# Analysis: Apple is spherical. Any horizontal angle works, but slightly elevated view shows more surface.
# Recommendation:
{{
    "recommended_directions": [
        {{"direction": 9, "reason": "Elevated view shows more of the round surface", "priority": 1}},
        {{"direction": 2, "reason": "45-degree angle provides good perspective", "priority": 2}},
        {{"direction": 4, "reason": "Alternative 45-degree angle", "priority": 3}}
    ],
    "directions_to_exclude": [
        {{"direction": 10, "reason": "Lower angle may have table occlusion"}}
    ],
    "overall_strategy": "Slightly elevated angles work best for spherical objects"
}}

## Example 3:
target_object = "bottle"
current_state = {{"confidence": 0.50, "area": 6500, "score": 580}}
available_directions = [1, 3, 5, 7, 9, 10]
# Analysis: Bottle is tall and cylindrical. Side views show the full height and label.
# Recommendation:
{{
    "recommended_directions": [
        {{"direction": 3, "reason": "Side view shows full height and any labels", "priority": 1}},
        {{"direction": 7, "reason": "Opposite side view for comparison", "priority": 2}},
        {{"direction": 9, "reason": "Slightly elevated to see bottle top", "priority": 3}}
    ],
    "directions_to_exclude": [
        {{"direction": 10, "reason": "Lower angle may miss bottle top"}}
    ],
    "overall_strategy": "Side views at medium height capture bottle features best"
}}

# Now solve this problem:

target_object = "{target_object}"
current_state = {{"confidence": {current_detection.get('confidence', 0):.2f}, "area": {current_detection.get('area', 0):.0f}, "score": {current_detection.get('score', 0):.1f}}}
round_number = {round_num}
history = [
{history_summary if history_summary else "  # No history yet (first round)"}
]
available_directions = {available_directions}
# Available direction meanings:
{available_dirs_str}

# Note: Camera coordinate system - x: back-to-front, y: left-to-right, z: bottom-to-up
# Consider object shape, typical placement, occlusion, and lighting

# Your recommendation (JSON only, no explanation outside JSON):"""
        
        return prompt
    
    def _call_llm(self, prompt: str) -> str:
        """
        调用大模型API
        """
        try:
            if self.use_local:
                # 使用本地Ollama
                response = self.client.chat(
                    model=self.local_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "你是一个机器人视觉探索专家，擅长分析物体特征并给出最佳观察角度建议。"
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    options={
                        "temperature": 0.7,
                        "top_p": 0.9
                    }
                )
                return response['message']['content']
            else:
                # 使用OpenAI API
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {
                            "role": "system",
                            "content": "你是一个机器人视觉探索专家，擅长分析物体特征并给出最佳观察角度建议。"
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.7,
                    max_tokens=1000
                )
                return response.choices[0].message.content
        
        except Exception as e:
            print(f"   ❌ LLM调用失败: {e}")
            return None
    
    def _parse_response(self, response: str) -> Dict:
        """
        解析大模型返回的JSON
        """
        try:
            # 尝试提取JSON（可能包含markdown代码块）
            if "```json" in response:
                json_str = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                json_str = response.split("```")[1].split("```")[0].strip()
            else:
                json_str = response.strip()
            
            result = json.loads(json_str)
            return result
        
        except Exception as e:
            print(f"   ⚠️  JSON解析失败: {e}")
            print(f"   原始响应: {response[:200]}...")
            return {
                "recommended_directions": [],
                "directions_to_exclude": [],
                "overall_strategy": "解析失败，使用默认策略"
            }
    
    def get_direction_recommendations(
        self,
        target_object: str,
        current_detection: Dict,
        history: List[Dict],
        round_num: int,
        available_directions: List[int]
    ) -> Dict:
        """
        获取大模型的方向推荐
        
        参数:
            target_object: 目标物体名称
            current_detection: 当前检测结果 {"confidence": 0.5, "area": 5000, "score": 600}
            history: 历史探索记录
            round_num: 当前轮次
            available_directions: 可用的方向列表
        
        返回:
            {
                "recommended_directions": [...],
                "directions_to_exclude": [...],
                "overall_strategy": "..."
            }
        """
        print(f"\n🤖 正在咨询大模型...")
        print(f"   目标: {target_object}")
        print(f"   轮次: {round_num}")
        print(f"   可用方向: {len(available_directions)}个")
        
        # 构建提示词
        prompt = self._build_prompt(
            target_object=target_object,
            current_detection=current_detection,
            history=history,
            round_num=round_num,
            available_directions=available_directions
        )
        
        # 调用大模型
        response = self._call_llm(prompt)
        
        if response is None:
            print(f"   ⚠️  使用默认策略（LLM不可用）")
            return {
                "recommended_directions": [],
                "directions_to_exclude": [],
                "overall_strategy": "LLM不可用，使用默认探索策略"
            }
        
        # 解析响应
        result = self._parse_response(response)
        
        # 打印结果
        print(f"\n   ✅ 大模型建议:")
        if result.get("recommended_directions"):
            print(f"   📍 推荐方向:")
            for rec in result["recommended_directions"][:3]:
                dir_num = rec.get("direction", -1)
                dir_name = self.direction_names.get(dir_num, "未知")
                reason = rec.get("reason", "无")
                priority = rec.get("priority", 0)
                print(f"      {priority}. 方向{dir_num}({dir_name}): {reason}")
        
        if result.get("directions_to_exclude"):
            print(f"   🚫 建议排除:")
            for exc in result["directions_to_exclude"]:
                dir_num = exc.get("direction", -1)
                dir_name = self.direction_names.get(dir_num, "未知")
                reason = exc.get("reason", "无")
                print(f"      - 方向{dir_num}({dir_name}): {reason}")
        
        if result.get("overall_strategy"):
            print(f"   💡 整体策略: {result['overall_strategy']}")
        
        return result
    
    def filter_directions_with_llm(
        self,
        target_object: str,
        current_detection: Dict,
        history: List[Dict],
        round_num: int,
        candidate_directions: List[int]
    ) -> Tuple[List[int], List[int]]:
        """
        使用LLM过滤方向，返回推荐和排除的方向
        
        返回:
            (recommended_dirs, excluded_dirs)
        """
        recommendations = self.get_direction_recommendations(
            target_object=target_object,
            current_detection=current_detection,
            history=history,
            round_num=round_num,
            available_directions=candidate_directions
        )
        
        # 提取推荐的方向
        recommended = [
            rec["direction"] 
            for rec in recommendations.get("recommended_directions", [])
            if rec["direction"] in candidate_directions
        ]
        
        # 提取排除的方向
        excluded = [
            exc["direction"]
            for exc in recommendations.get("directions_to_exclude", [])
            if exc["direction"] in candidate_directions
        ]
        
        return recommended, excluded


# ==================== 测试代码 ====================
def test_llm_advisor():
    """
    测试LLM顾问功能
    """
    print("="*70)
    print("🧪 测试LLM-NBV Advisor")
    print("="*70)
    
    # 创建顾问（使用本地Ollama）
    advisor = LLMNBVAdvisor(
        use_local=True,
        local_model="qwen2.5:7b"  # 或 "llama2", "mistral" 等
    )
    
    # 模拟当前检测状态
    current_detection = {
        "confidence": 0.45,
        "area": 6500,
        "score": 580
    }
    
    # 模拟历史记录
    history = [
        {"round": 1, "direction": 0, "score": 566, "confidence": 0.35},
        {"round": 2, "direction": 3, "score": 732, "confidence": 0.65},
    ]
    
    # 可用方向（排除了中心点）
    available_directions = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    
    # 获取建议
    recommendations = advisor.get_direction_recommendations(
        target_object="banana",
        current_detection=current_detection,
        history=history,
        round_num=3,
        available_directions=available_directions
    )
    
    print("\n" + "="*70)
    print("✅ 测试完成")
    print("="*70)


if __name__ == "__main__":
    test_llm_advisor()
