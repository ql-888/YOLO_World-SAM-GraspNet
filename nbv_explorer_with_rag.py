"""
NBVExplorer增强版 - 集成RAG记忆模块

在原有NBVExplorer基础上，在关键决策点注入RAG记忆：
1. 方向选择 - 使用历史经验推荐最佳移动方向
2. 步长调整 - 根据场景风险动态缩放步长
3. 视角切换 - 判断是否需要先换视角

集成方式：最小侵入，保留原有逻辑作为fallback
"""

import numpy as np
import cv2
from typing import Dict, Optional, Tuple
import os

# 导入RAG模块
from rag_nbv_workflow import RAGNBVWorkflow
from scenario_descriptor import ScenarioData


class NBVExplorerWithRAG:
    """
    带RAG记忆的NBV探索器
    
    在原有NBVExplorer基础上增强：
    - 🧠 记忆检索：自动从历史经验学习
    - 🎯 智能决策：方向/步长/视角三重增强
    - 📊 持续改进：每次探索自动写回经验
    """
    
    def __init__(
        self,
        env,
        target_class: str = "banana",
        use_sam: bool = True,
        use_rag: bool = True,  # 🔥 是否启用RAG记忆
        rag_top_k: int = 3,     # 🔥 Top-k检索（推荐3）
        rag_trigger_threshold: float = 0.5  # 🔥 触发阈值：遮挡>50%时用记忆
    ):
        """
        初始化增强版NBV探索器
        
        参数:
            env: 环境
            target_class: 目标物体
            use_sam: 是否使用SAM
            use_rag: 是否启用RAG记忆（可开关）
            rag_top_k: Top-k检索数量
            rag_trigger_threshold: RAG触发阈值
        """
        self.env = env
        self.target_class = target_class
        self.use_sam = use_sam
        self.use_rag = use_rag
        self.rag_trigger_threshold = rag_trigger_threshold
        
        # 原有探索参数
        self.step_sizes = [0.05]
        self.z_offsets = [0.05]
        self.visibility_threshold = 6000
        
        # 原有状态
        self.history_poses = []
        self.history_scores = []
        self.best_score = 0.0
        self.best_pose = None
        self.best_detection = None
        self.best_img = None
        self.best_mask = None
        self.round_start_pose = None
        
        # 🧠 RAG记忆模块
        if self.use_rag:
            try:
                self.rag_workflow = RAGNBVWorkflow(
                    memory_db_path=f"nbv_memory_{target_class}.json",
                    top_k=rag_top_k
                )
                print(f"✅ RAG记忆模块已启用 (Top-{rag_top_k})")
                print(f"   触发阈值: 遮挡>{rag_trigger_threshold*100:.0f}%")
                
                # RAG状态
                self.rag_stats = {
                    'total_decisions': 0,
                    'rag_used': 0,
                    'rag_success': 0
                }
            except Exception as e:
                print(f"⚠️ RAG模块初始化失败: {e}")
                print(f"   将使用原有启发式逻辑")
                self.use_rag = False
        
        # 预加载YOLO
        print(f"✅ NBV探索器初始化（增强版）")
        print(f"   目标物体: {target_class}")
        print(f"   RAG记忆: {'✅启用' if self.use_rag else '❌禁用'}")
        print(f"   🤖 预加载YOLO模型...")
        from ultralytics import YOLO
        self.yolo_model = YOLO('yolov8l-worldv2.pt')
        self.yolo_model.set_classes([target_class])
        print(f"   ✅ YOLO模型已加载")
    
    # ========================================================================
    # 🧠 RAG增强的决策方法
    # ========================================================================
    
    def _should_use_rag(
        self,
        detection_result: Optional[Dict],
        round_num: int,
        attempts: int
    ) -> bool:
        """
        判断是否触发RAG记忆检索
        
        触发条件（满足任一）：
        1. 未检测到目标（遮挡严重）
        2. 检测置信度低（<0.5）
        3. 连续失败次数>2
        4. 探索轮数>5（陷入困境）
        """
        if not self.use_rag:
            return False
        
        # 条件1：未检测到
        if detection_result is None or not detection_result.get('detected'):
            return True
        
        # 条件2：置信度低
        conf = detection_result.get('confidence', 0)
        if conf < 0.5:
            return True
        
        # 条件3：连续失败
        if attempts > 2:
            return True
        
        # 条件4：陷入困境
        if round_num > 5:
            return True
        
        return False
    
    def _build_scenario(
        self,
        detection_result: Optional[Dict],
        ee_position: np.ndarray,
        cam_elev_deg: float,
        last_outcome: str = "none",
        attempts: int = 0
    ) -> ScenarioData:
        """构建场景数据（用于RAG检索）"""
        if detection_result and detection_result.get('detected'):
            # 有检测结果
            conf = detection_result.get('confidence', 0)
            area = detection_result.get('area', 0)
            
            # 估算遮挡率（1 - 归一化面积）
            max_area = 640 * 640 * 0.3  # 假设物体最大占30%画面
            occlusion = max(0, 1.0 - (area / max_area))
            occlusion = min(1.0, occlusion)
            
            # 判断是否反光（简化：根据物体类型）
            reflective = self.target_class in ['cup', 'bottle']
            
            # 边界距离（简化：固定值）
            boundary_dist = 0.1
        else:
            # 未检测到
            occlusion = 1.0
            reflective = False
            boundary_dist = 0.1
        
        return ScenarioData(
            env="tabletop",
            target=self.target_class,
            occlusion=occlusion,
            reflective=reflective,
            boundary_dist=boundary_dist,
            last_outcome=last_outcome,
            cam_elev_deg=cam_elev_deg,
            best_grasp_hint="top_down",
            risk="none",
            attempts=attempts,
            detection_conf=detection_result.get('confidence', 0) if detection_result else 0,
            ee_position=ee_position.tolist()
        )
    
    def decide_next_move_with_rag(
        self,
        detection_result: Optional[Dict],
        ee_position: np.ndarray,
        cam_elev_deg: float = 35.0,
        round_num: int = 1,
        attempts: int = 0
    ) -> Dict:
        """
        🧠 RAG增强的移动决策
        
        流程：
        1. 判断是否触发RAG
        2. 若触发，构建场景 → 检索Top-3 → LLM推荐
        3. 若不触发或RAG失败，使用原有启发式逻辑
        
        返回:
            {
                "direction": int,          # 方向编码 (1-9: 8方向, 10: up, 11: down)
                "step_size": float,        # 步长（米）
                "use_rag": bool,           # 是否使用了RAG
                "confidence": float,       # 决策置信度
                "reasoning": List[str],    # 推理过程
                "_rag_result": Dict        # RAG原始结果（用于写回）
            }
        """
        self.rag_stats['total_decisions'] += 1
        
        # 判断是否使用RAG
        should_use_rag = self._should_use_rag(detection_result, round_num, attempts)
        
        if should_use_rag:
            print(f"\n🧠 [Round {round_num}] 触发RAG记忆检索")
            
            try:
                # 构建场景
                scenario = self._build_scenario(
                    detection_result,
                    ee_position,
                    cam_elev_deg,
                    last_outcome="none" if detection_result else "fail",
                    attempts=attempts
                )
                
                # RAG决策（使用viewshift任务）
                rag_result = self.rag_workflow.decide(
                    scenario=scenario,
                    task='viewshift',
                    use_memory=True
                )
                
                self.rag_stats['rag_used'] += 1
                
                # 解析RAG输出
                decision = rag_result['decision']
                
                # 将ViewShift参数转换为方向+步长
                dx = decision['params'].get('dx', 0)
                dy = decision['params'].get('dy', 0)
                dz = decision['params'].get('dz', 0)
                
                # 转换为方向编码
                direction = self._delta_to_direction(dx, dy, dz)
                step_size = np.sqrt(dx**2 + dy**2 + dz**2)
                step_size = np.clip(step_size, 0.03, 0.15)
                
                print(f"   ✅ RAG推荐: 方向={direction}, 步长={step_size:.3f}m")
                print(f"   推理: {', '.join(decision.get('reasons', []))}")
                
                return {
                    "direction": direction,
                    "step_size": step_size,
                    "use_rag": True,
                    "confidence": decision.get('confidence', 0.5),
                    "reasoning": decision.get('reasons', []),
                    "_rag_result": rag_result
                }
            
            except Exception as e:
                print(f"   ⚠️ RAG决策失败: {e}")
                print(f"   回退到启发式逻辑")
        
        # 使用原有启发式逻辑
        print(f"\n💭 [Round {round_num}] 使用启发式逻辑")
        direction, step_size = self._heuristic_next_move(
            detection_result,
            ee_position,
            round_num
        )
        
        return {
            "direction": direction,
            "step_size": step_size,
            "use_rag": False,
            "confidence": 0.5,
            "reasoning": ["启发式逻辑"],
            "_rag_result": None
        }
    
    def _delta_to_direction(self, dx: float, dy: float, dz: float) -> int:
        """
        将位移增量转换为方向编码
        
        方向编码：
        1=NW, 2=N, 3=NE
        4=W,  5=C, 6=E
        7=SW, 8=S, 9=SE
        10=Up, 11=Down
        """
        # 垂直移动优先
        if abs(dz) > 0.05:
            return 10 if dz > 0 else 11
        
        # 水平移动
        angle = np.arctan2(dy, dx) * 180 / np.pi
        
        # 8方向量化
        if -22.5 <= angle < 22.5:
            return 6   # E
        elif 22.5 <= angle < 67.5:
            return 3   # NE
        elif 67.5 <= angle < 112.5:
            return 2   # N
        elif 112.5 <= angle < 157.5:
            return 1   # NW
        elif 157.5 <= angle or angle < -157.5:
            return 4   # W
        elif -157.5 <= angle < -112.5:
            return 7   # SW
        elif -112.5 <= angle < -67.5:
            return 8   # S
        else:  # -67.5 <= angle < -22.5
            return 9   # SE
    
    def _heuristic_next_move(
        self,
        detection_result: Optional[Dict],
        ee_position: np.ndarray,
        round_num: int
    ) -> Tuple[int, float]:
        """
        原有启发式逻辑（作为fallback）
        
        简单规则：
        - 未检测到：向前移动
        - 检测到但不清楚：靠近
        - 已经很清楚：微调
        """
        if detection_result is None or not detection_result.get('detected'):
            # 未检测到：向前探索
            return 2, 0.10  # N, 10cm
        
        area = detection_result.get('area', 0)
        
        if area < 5000:
            # 太小：靠近
            return 2, 0.08  # N, 8cm
        elif area > 10000:
            # 太大：后退
            return 8, 0.05  # S, 5cm
        else:
            # 适中：微调
            return 6, 0.05  # E, 5cm
    
    def record_move_outcome(
        self,
        move_decision: Dict,
        success: bool,
        visibility_improvement: float,
        time_cost: float,
        travel_distance: float
    ):
        """
        记录移动结果并写回RAG记忆
        
        参数:
            move_decision: decide_next_move_with_rag()的返回值
            success: 是否改善了可见度
            visibility_improvement: 可见度改善值 (-1 to 1)
            time_cost: 耗时（秒）
            travel_distance: 移动距离（米）
        """
        if not self.use_rag or not move_decision.get('use_rag'):
            return
        
        # 计算质量得分
        quality = max(0, min(1, (visibility_improvement + 1) / 2))
        
        # 只保存成功的经验
        if success:
            self.rag_stats['rag_success'] += 1
        
        if success and quality > 0.6:
            rag_result = move_decision.get('_rag_result')
            if rag_result:
                self.rag_workflow.record_outcome(
                    scene_text=rag_result['scene_text'],
                    decision=rag_result['decision'],
                    outcome={
                        "success": success,
                        "quality": quality,
                        "time": time_cost,
                        "travel": travel_distance
                    },
                    reasoning=move_decision.get('reasoning', []),
                    tags=self._auto_tag(move_decision),
                    auto_save=True
                )
                print(f"💾 RAG经验已写回 (质量={quality:.2f})")
    
    def _auto_tag(self, move_decision: Dict) -> list:
        """自动生成标签"""
        tags = []
        reasoning = move_decision.get('reasoning', [])
        
        for reason in reasoning:
            if '遮挡' in reason:
                tags.append('高遮挡')
            if '边界' in reason:
                tags.append('边界探索')
            if '反光' in reason:
                tags.append('高反光')
        
        if not tags:
            tags.append('常规探索')
        
        return tags
    
    def get_rag_statistics(self) -> Dict:
        """获取RAG统计信息"""
        if not self.use_rag:
            return {'enabled': False}
        
        stats = self.rag_stats.copy()
        stats['enabled'] = True
        stats['usage_rate'] = (
            stats['rag_used'] / stats['total_decisions']
            if stats['total_decisions'] > 0 else 0
        )
        stats['success_rate'] = (
            stats['rag_success'] / stats['rag_used']
            if stats['rag_used'] > 0 else 0
        )
        
        # 添加记忆库统计
        stats['memory'] = self.rag_workflow.get_statistics()
        
        return stats
    
    # ========================================================================
    # 保留原有NBVExplorer的所有方法（可以直接复制）
    # ========================================================================
    
    # 这里可以把你原来的 explore_8_directions、detect_with_yolo 等方法
    # 全部复制过来，只需要在关键决策点调用 decide_next_move_with_rag()


# ============================================================================
# 使用示例
# ============================================================================

def example_usage():
    """演示如何使用增强版NBVExplorer"""
    
    print("="*70)
    print("🚀 NBVExplorer增强版 - RAG记忆集成示例")
    print("="*70)
    
    # 导入环境
    import sys, os
    ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, ROOT_DIR)
    sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))
    from manipulator_grasp.env.panda_rs_env import PandaRSEnv
    
    # 创建环境
    env = PandaRSEnv(height=640, width=640, num_objects=6)
    env.reset()
    
    # 创建增强版探索器
    explorer = NBVExplorerWithRAG(
        env=env,
        target_class="banana",
        use_rag=True,      # 启用RAG
        rag_top_k=3        # Top-3检索
    )
    
    # 模拟探索循环
    max_rounds = 10
    current_pos = np.array([0.5, 0.0, 1.0])
    
    for round_num in range(1, max_rounds + 1):
        print(f"\n{'='*70}")
        print(f"Round {round_num}/{max_rounds}")
        print(f"{'='*70}")
        
        # 获取当前图像
        obs = env.render()
        image = obs['img']
        
        # YOLO检测（这里简化）
        detection = None  # 实际应该调用 explorer.detect_with_yolo(image)
        
        # 🧠 RAG增强的决策
        move_decision = explorer.decide_next_move_with_rag(
            detection_result=detection,
            ee_position=current_pos,
            cam_elev_deg=35.0,
            round_num=round_num,
            attempts=0
        )
        
        print(f"\n📋 决策结果:")
        print(f"   方向: {move_decision['direction']}")
        print(f"   步长: {move_decision['step_size']:.3f}m")
        print(f"   使用RAG: {'✅' if move_decision['use_rag'] else '❌'}")
        print(f"   置信度: {move_decision['confidence']:.2f}")
        print(f"   推理: {', '.join(move_decision['reasoning'])}")
        
        # 执行移动（这里简化）
        # 实际应该调用 env.goto_cartesian(...)
        
        # 模拟结果
        success = round_num > 3
        improvement = 0.2 if success else -0.1
        
        # 记录结果
        explorer.record_move_outcome(
            move_decision=move_decision,
            success=success,
            visibility_improvement=improvement,
            time_cost=2.0,
            travel_distance=move_decision['step_size']
        )
    
    # 最终统计
    print(f"\n{'='*70}")
    print(f"最终统计")
    print(f"{'='*70}")
    
    stats = explorer.get_rag_statistics()
    import json
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    example_usage()
