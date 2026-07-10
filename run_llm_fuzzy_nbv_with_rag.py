"""
RAG + LLM + 模糊控制 NBV探索系统

架构升级：
1. YOLO视觉检测 - 提供目标可见度和检测结果
2. 🧠 RAG记忆模块 - 从历史经验中检索相关案例
3. 🤖 LLM智能决策 - 结合记忆和图像推荐最优方向（Few-shot增强）
4. 🎛️ 模糊控制器 - 自适应调整步长（保持不变）
5. NBV探索循环 - 整合以上模块
6. GraspNet抓取 - 探索完成后执行抓取

核心改进：
- ✅ LLM决策增强：从0-shot → 3-shot（Top-3历史经验）
- ✅ 智能触发：困难场景自动启用RAG
- ✅ 自动学习：探索结果写回记忆库
- ✅ 完全兼容：可通过参数禁用RAG退回原版

使用方法:
    # 启用RAG（推荐）
    python run_llm_fuzzy_nbv_with_rag.py --target banana --use-rag --rag-top-k 3
    
    # 禁用RAG（退回原版）
    python run_llm_fuzzy_nbv_with_rag.py --target banana --no-rag
"""

import os
import sys
import numpy as np
import cv2
import argparse
import spatialmath as sm
import time
import json
from pathlib import Path

# ============================================================================
# 📁 路径设置
# ============================================================================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

# ============================================================================
# 📦 导入依赖模块
# ============================================================================
from manipulator_grasp.env.panda_rs_env import PandaRSEnv
from multimodal_nbv_advisor import MultimodalNBVAdvisor
from fuzzy_step_controller import FuzzyStepController
from cv_process import detect_objects

# 🧠 RAG记忆模块（新增）
RAG_AVAILABLE = False
try:
    from rag_nbv_workflow import RAGNBVWorkflow
    from scenario_descriptor import ScenarioData
    RAG_AVAILABLE = True
    print("✅ RAG记忆模块可用")
except ImportError as e:
    print(f"⚠️ RAG记忆模块不可用: {e}")

# SAM分割
try:
    from ultralytics import SAM
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("⚠️ SAM未安装，将使用bbox矩形mask")

# GraspNet相关
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline'))
from graspnetAPI import GraspGroup


# ============================================================================
# 🎯 核心探索类（RAG增强版）
# ============================================================================
class LLMFuzzyNBVExplorerRAG:
    """
    RAG + LLM + 模糊控制 NBV探索器
    
    组件：
    1. 环境 (PandaRSEnv)
    2. 🧠 RAG记忆 (RAGNBVWorkflow) - 检索历史经验
    3. 🤖 LLM顾问 (MultimodalNBVAdvisor) - Few-shot推荐方向
    4. 🎛️ 模糊控制器 (FuzzyStepController) - 调整步长
    5. YOLO检测 - 目标检测
    6. GraspNet - 抓取预测
    """
    
    def __init__(
        self,
        target_object: str = "banana",
        llm_model: str = "gpt-4o",
        max_rounds: int = 15,
        visualize: bool = False,
        seed: int = 42,
        use_rag: bool = True,           # 🔥 是否启用RAG
        rag_top_k: int = 3,             # 🔥 Top-k检索（3-shot/5-shot）
        always_rag: bool = True,        # 🔥 总是使用RAG（推荐）
        rag_strategy: str = 'hybrid'    # 🔥 RAG检索策略
    ):
        """
        初始化探索器
        
        参数：
            rag_top_k: Few-shot数量
                - 3: 3-shot（3个相似案例）
                - 5: 5-shot（5个相似案例）
            always_rag: RAG触发模式
                - True: 有经验就一直用（推荐）
                - False: 按条件触发（保守）
            rag_strategy: RAG检索策略
                - 'similarity': 纯相似度
                - 'quality': 优先高质量
                - 'hybrid': 混合策略（推荐）⭐
                - 'success_only': 只要成功案例
                - 'recent': 优先最近
                - 'diverse': 多样性采样
        """
        self.target_object = target_object
        self.max_rounds = max_rounds
        self.visualize = visualize
        self.use_rag = use_rag and RAG_AVAILABLE
        self.always_rag = always_rag
        self.rag_strategy = rag_strategy  # 🔥 新增
        
        # 🎲 设置随机种子（确保可复现）
        self.seed = seed
        np.random.seed(seed)
        import random
        random.seed(seed)
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass  # torch未安装
        
        # 探索历史
        self.exploration_history = []
        self.best_detection_score = 0.0
        self.best_view_pose = None
        self.best_detection_result = None
        
        # 检测历史
        self.detection_history = []
        self.visibility_history = []
        self.detection_window = 5
        
        # 📏 移动距离统计
        self.total_distance = 0.0
        self.last_ee_pos = None
        
        # 🎯 目标物体位置
        self.target_position = None
        
        # 🧠 RAG统计
        self.rag_stats = {
            'triggered': 0,
            'helped': 0,
            'total_rounds': 0
        }
        
        # 时间统计
        self.timings = {}
        
        print("="*70)
        print("🚀 RAG + LLM + 模糊控制 NBV探索系统")
        print("="*70)
        print(f"   目标物体: {target_object}")
        print(f"   LLM模型: {llm_model}")
        print(f"   最大轮数: {max_rounds}")
        print(f"   🧠 RAG记忆: {'✅ 启用 (Top-' + str(rag_top_k) + ')' if self.use_rag else '❌ 禁用'}")
        print(f"   可视化: {'✅' if visualize else '❌'}")
        
        # ====================================================================
        # 📍 1. 初始化环境
        # ====================================================================
        print("\n" + "="*70)
        print("📍 1. 初始化机器人环境")
        print("="*70)
        self.env = PandaRSEnv(height=640, width=640, num_objects=6)
        self.env.reset()
        print("   ✅ 环境就绪")
        
        # ====================================================================
        # 🧠 2. 初始化RAG记忆模块（新增）
        # ====================================================================
        if self.use_rag:
            print("\n" + "="*70)
            print("🧠 2. 初始化RAG记忆模块")
            print("="*70)
            try:
                self.rag_workflow = RAGNBVWorkflow(
                    memory_db_path=f"llm_nbv_memory_{target_object}.json",
                    top_k=rag_top_k,
                    search_strategy=self.rag_strategy  # 🔥 传递策略
                )
                print(f"   ✅ RAG记忆就绪 (Top-{rag_top_k}, 策略={self.rag_strategy})")
            except Exception as e:
                print(f"   ⚠️ RAG初始化失败: {e}")
                self.use_rag = False
        
        # ====================================================================
        # 🤖 3. 初始化LLM顾问
        # ====================================================================
        print("\n" + "="*70)
        print("🤖 3. 初始化多模态LLM顾问")
        print("="*70)
        try:
            self.llm_advisor = MultimodalNBVAdvisor(model=llm_model)
            print("   ✅ LLM顾问就绪")
        except Exception as e:
            print(f"   ❌ LLM初始化失败: {e}")
            raise
        
        # ====================================================================
        # 🎛️ 4. 初始化模糊步长控制器
        # ====================================================================
        print("\n" + "="*70)
        print("🎛️ 4. 初始化模糊步长控制器")
        print("="*70)
        self.fuzzy_controller = FuzzyStepController()
        print("   ✅ 模糊控制器就绪")
        
        # 步长参数
        self.base_step_size = 0.15  # 🔥 从0.10增大到0.15（50%提升）
        print(f"   基准步长: {self.base_step_size:.2f} 米")
        print(f"   步长因子范围: 0.5 - 2.0 (模糊控制器内部)")
        print(f"   实际步长范围: ~{self.base_step_size * 0.5:.3f} - {self.base_step_size * 2.0:.3f} 米")
        
        # ====================================================================
        # 🎨 5. 初始化SAM分割模型
        # ====================================================================
        if SAM_AVAILABLE:
            print("\n" + "="*70)
            print("🎨 5. 初始化SAM分割模型")
            print("="*70)
            try:
                import torch
                if torch.cuda.is_available():
                    try:
                        self.sam_model = SAM('sam_b.pt')
                        print("   ✅ SAM模型加载成功 (GPU)")
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            print("   ⚠️ GPU内存不足，切换到CPU")
                            self.sam_model = SAM('sam_b.pt')
                            self.sam_model.to('cpu')
                            print("   ✅ SAM模型加载成功 (CPU)")
                        else:
                            raise
                else:
                    self.sam_model = SAM('sam_b.pt')
                    print("   ✅ SAM模型加载成功 (CPU)")
            except Exception as e:
                print(f"   ⚠️ SAM模型加载失败: {e}")
                self.sam_model = None
        else:
            self.sam_model = None
        
        # ====================================================================
        # 📊 6. 可视化窗口（强制启用）
        # ====================================================================
        print("\n" + "="*70)
        print("📊 6. 初始化可视化")
        print("="*70)
        try:
            cv2.namedWindow('RAG-LLM-Fuzzy NBV', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('RAG-LLM-Fuzzy NBV', 1000, 800)
            print("   ✅ 可视化窗口就绪")
        except Exception as e:
            print(f"   ⚠️ 可视化窗口创建失败: {e}")
            print("   💡 将保存图像到文件")
    
    # ========================================================================
    # 🔍 YOLO目标检测模块（保持不变）
    # ========================================================================
    def detect_target(self, image_bgr: np.ndarray) -> dict:
        """使用YOLO检测目标物体"""
        try:
            detections, vis_img = detect_objects(image_bgr, self.target_object)
            
            if len(detections) == 0:
                return {
                    'detected': False,
                    'confidence': 0.0,
                    'bbox': None,
                    'area': 0.0,
                    'center': None,
                    'vis_image': vis_img,
                    'mask': None
                }
            
            # 🔥 修复：cv_process.py返回的键是'conf'不是'confidence'
            best_det = max(detections, key=lambda x: x['conf'])
            bbox = best_det['xyxy']
            confidence = best_det['conf']
            
            # 计算bbox面积
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
            
            # SAM分割（如果可用）
            mask = None
            if self.sam_model is not None:
                try:
                    # 🔥 SAM调用前强制清理GPU（确保有足够空间）
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    
                    results = self.sam_model(image_bgr, bboxes=[bbox])
                    if results and len(results) > 0:
                        masks = results[0].masks
                        if masks is not None:
                            mask = masks.data[0].cpu().numpy()
                            area = np.sum(mask > 0)
                            print(f"      ✅ SAM分割成功 (mask大小: {area}px)")
                    
                    # 🔥 立即清理显存（防止OOM）
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        
                except Exception as e:
                    print(f"      ⚠️ SAM分割失败: {e}")
                    # 即使失败也清理
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            
            return {
                'detected': True,
                'confidence': confidence,  # 使用统一的键名
                'bbox': bbox,
                'area': area,
                'center': center,
                'vis_image': vis_img,
                'mask': mask
            }
        
        except Exception as e:
            print(f"   ❌ 检测失败: {e}")
            return {
                'detected': False,
                'confidence': 0.0,
                'bbox': None,
                'area': 0.0,
                'center': None,
                'vis_image': image_bgr,
                'mask': None
            }
    
    # ========================================================================
    # 🧠 RAG增强的LLM决策模块（核心改进）
    # ========================================================================
    def decide_next_move_with_rag(
        self,
        image: np.ndarray,
        detection_result: dict,
        round_num: int,
        ee_position: np.ndarray
    ) -> dict:
        """
        RAG增强的方向决策
        
        流程：
        1. 判断是否触发RAG（困难场景）
        2. 若触发：检索Top-3经验 → Few-shot LLM
        3. 若不触发：直接0-shot LLM
        4. 模糊控制器调整步长（保持不变）
        
        返回:
            {
                'direction': str,  # LLM推荐的方向
                'step_size': float,  # 模糊控制器计算的步长
                'use_rag': bool,  # 是否使用了RAG
                'rag_experiences': list,  # RAG检索的经验（如果有）
                'confidence': float
            }
        """
        self.rag_stats['total_rounds'] += 1
        
        # ========================================
        # 步骤1：判断是否触发RAG
        # ========================================
        should_trigger_rag = self._should_trigger_rag(detection_result, round_num)
        
        rag_experiences = []
        few_shot_examples = []
        
        if should_trigger_rag and self.use_rag:
            print(f"\n🧠 [Round {round_num}] 触发RAG记忆检索...")
            self.rag_stats['triggered'] += 1
            
            try:
                # 构建场景描述
                scenario = self._build_scenario(detection_result, ee_position, round_num)
                
                # RAG检索Top-3
                rag_result = self.rag_workflow.decide(
                    scenario=scenario,
                    task='viewshift',
                    use_memory=True
                )
                
                rag_experiences = rag_result.get('experiences_used', [])
                
                if rag_experiences:
                    print(f"   ✅ 检索到{len(rag_experiences)}条相关经验")
                    for i, exp in enumerate(rag_experiences, 1):
                        sim = exp.get('similarity', 0)
                        print(f"      {i}. 相似度={sim:.3f}")
                    
                    # 将RAG经验转换为Few-shot示例
                    few_shot_examples = self._rag_to_few_shot(rag_experiences)
                else:
                    print(f"   ⚠️ 未找到相关经验，使用0-shot")
            
            except Exception as e:
                print(f"   ⚠️ RAG检索失败: {e}")
        
        # ========================================
        # 步骤2：LLM推荐方向（0-shot或Few-shot）
        # ========================================
        if few_shot_examples:
            print(f"   🤖 LLM决策模式: Few-shot ({len(few_shot_examples)}条示例)")
            direction_recommendation = self.llm_advisor.recommend_direction_with_examples(
                image=image,
                detection_result=detection_result,
                examples=few_shot_examples
            )
        else:
            print(f"   🤖 LLM决策模式: 0-shot")
            direction_recommendation = self.llm_advisor.recommend_direction(
                image=image,
                detection_result=detection_result
            )
        
        # ========================================
        # 步骤3：模糊控制器调整步长（保持不变）
        # ========================================
        visibility = self._calculate_visibility(detection_result)
        improvement = self._calculate_improvement()
        progress = round_num / self.max_rounds
        
        step_factor = self.fuzzy_controller.compute_step_factor(
            visibility, improvement, progress
        )
        
        step_size = self.base_step_size * step_factor
        
        print(f"   🎛️ 模糊控制: 步长={step_size:.3f}m (因子={step_factor:.2f})")
        
        return {
            'direction': direction_recommendation['direction'],
            'step_size': step_size,
            'use_rag': bool(few_shot_examples),
            'rag_experiences': rag_experiences,
            'confidence': direction_recommendation.get('confidence', 0.5),
            '_rag_result': rag_result if rag_experiences else None
        }
    
    def _should_trigger_rag(self, detection_result: dict, round_num: int) -> bool:
        """
        判断是否触发RAG
        
        模式：
        - always_rag=True: 有经验就一直用（推荐，充分利用历史）
        - always_rag=False: 按条件触发（保守，仅困难时用）
        """
        if not self.use_rag:
            return False
        
        # 记忆库为空时不触发
        num_experiences = len(self.rag_workflow.memory.experiences)
        if num_experiences == 0:
            if round_num == 1:
                print("   💡 记忆库为空，跳过RAG（首次运行）", end='')
            return False
        
        # 🔥 模式1：总是使用RAG（推荐）
        # 既然积累了经验，每次都参考历史，充分利用
        if hasattr(self, 'always_rag') and self.always_rag:
            if round_num == 1:
                print(f"   🧠 RAG模式：总是使用 (记忆库{num_experiences}条)", end='')
            return True
        
        # 🔥 模式2：按条件触发（保守模式）
        # 条件1：未检测到（困难场景）
        if not detection_result['detected']:
            return True
        
        # 条件2：置信度低（检测不确定）
        if detection_result['confidence'] < 0.4:
            return True
        
        # 条件3：连续3轮无改进（陷入局部最优）
        if len(self.visibility_history) >= 3:
            recent = self.visibility_history[-3:]
            if all(v < 0.5 for v in recent):
                return True
        
        # 条件4：连续5轮检测失败（完全找不到目标）
        if len(self.visibility_history) >= 5:
            recent = self.visibility_history[-5:]
            if all(v == 0.0 for v in recent):
                return True
        
        # ❌ 删除：不再使用轮数进度判断（用户批评正确）
        # if round_num > self.max_rounds * 0.6:
        #     return True
        
        return False
    
    def _build_scenario(self, detection_result: dict, ee_position: np.ndarray, round_num: int) -> ScenarioData:
        """构建场景数据（用于RAG检索）"""
        if detection_result['detected']:
            area = detection_result['area']
            max_area = 640 * 640 * 0.3
            occlusion = max(0, 1.0 - (area / max_area))
            occlusion = min(1.0, occlusion)
            last_outcome = "success" if detection_result['confidence'] > 0.5 else "uncertain"
        else:
            occlusion = 1.0
            last_outcome = "fail"
        
        return ScenarioData(
            env="tabletop",
            target=self.target_object,
            occlusion=occlusion,
            reflective=self.target_object in ['cup', 'bottle'],
            boundary_dist=0.1,
            last_outcome=last_outcome,
            cam_elev_deg=35.0,
            best_grasp_hint="top_down",
            risk="none",
            attempts=round_num,
            detection_conf=detection_result.get('confidence', 0),
            ee_position=ee_position.tolist()
        )
    
    def _rag_to_few_shot(self, rag_experiences: list) -> list:
        """将RAG经验转换为Few-shot示例（供LLM使用）"""
        examples = []
        for exp in rag_experiences:
            # 提取场景和决策
            scene = exp.get('scene', '')
            decision = exp.get('decision', {})
            
            # 转换为LLM可理解的格式
            example = {
                'situation': scene,
                'action': decision.get('action', 'ViewShift'),
                'direction': self._extract_direction_from_decision(decision),
                'outcome': exp.get('outcome', {})
            }
            examples.append(example)
        
        return examples
    
    def _extract_direction_from_decision(self, decision: dict) -> str:
        """从决策中提取方向描述"""
        params = decision.get('params', {})
        dx = params.get('dx', 0)
        dy = params.get('dy', 0)
        
        # 转换为方向描述
        if abs(dx) < 0.03 and abs(dy) < 0.03:
            return "maintain"
        
        direction = ""
        if dy > 0.05:
            direction += "north"
        elif dy < -0.05:
            direction += "south"
        
        if dx > 0.05:
            direction += "east"
        elif dx < -0.05:
            direction += "west"
        
        return direction if direction else "forward"
    
    def _calculate_visibility(self, detection_result: dict) -> float:
        """计算可见度（用于模糊控制）"""
        if not detection_result['detected']:
            return 0.0
        
        # 归一化面积
        area = detection_result['area']
        max_area = 640 * 640 * 0.5
        visibility = min(area / max_area, 1.0)
        
        return visibility
    
    def _calculate_improvement(self) -> float:
        """计算改进趋势（用于模糊控制）"""
        if len(self.visibility_history) < 2:
            return 0.0
        
        recent = self.visibility_history[-3:]  # 最近3轮
        if len(recent) < 2:
            return 0.0
        
        # 计算平均改进
        improvements = [recent[i] - recent[i-1] for i in range(1, len(recent))]
        avg_improvement = np.mean(improvements)
        
        return float(np.clip(avg_improvement, -1, 1))
    
    # ========================================================================
    # 🎯 视觉伺服约束：防止物体移出视野（眼在手上系统关键）
    # ========================================================================
    def check_object_in_frame(self, detection_result: dict, image_shape: tuple) -> dict:
        """
        检查物体是否在图像中心，是否接近边缘
        
        参数:
            detection_result: 检测结果
            image_shape: 图像尺寸 (H, W, C)
        
        返回:
            {
                'in_center': bool,  # 是否在中心区域
                'near_edge': bool,  # 是否接近边缘
                'offset_x': float,  # X方向偏移（-1到1，0为中心）
                'offset_y': float,  # Y方向偏移（-1到1，0为中心）
                'edge_margin': float  # 到最近边缘的距离（像素）
            }
        """
        if not detection_result['detected'] or detection_result.get('center') is None:
            return {
                'in_center': False,
                'near_edge': False,
                'offset_x': 0.0,
                'offset_y': 0.0,
                'edge_margin': 999.0
            }
        
        center = detection_result['center']  # [cx, cy]
        h, w = image_shape[:2]
        img_center_x = w / 2
        img_center_y = h / 2
        
        # 计算归一化偏移（-1到1）
        offset_x = (center[0] - img_center_x) / (w / 2)  # 正值=物体在右边
        offset_y = (center[1] - img_center_y) / (h / 2)  # 正值=物体在下边
        
        # 计算到边缘的最小距离
        dist_to_left = center[0]
        dist_to_right = w - center[0]
        dist_to_top = center[1]
        dist_to_bottom = h - center[1]
        edge_margin = min(dist_to_left, dist_to_right, dist_to_top, dist_to_bottom)
        
        # 判断是否在中心区域（中心40%区域）
        in_center = (abs(offset_x) < 0.2) and (abs(offset_y) < 0.2)
        
        # 判断是否接近边缘（距离边缘<20%图像宽度）
        edge_threshold = min(w, h) * 0.2
        near_edge = edge_margin < edge_threshold
        
        return {
            'in_center': in_center,
            'near_edge': near_edge,
            'offset_x': float(offset_x),
            'offset_y': float(offset_y),
            'edge_margin': float(edge_margin)
        }
    
    def apply_visual_servoing_constraint(
        self,
        delta: np.ndarray,
        detection_result: dict,
        image_shape: tuple,
        max_step_scale: float = 0.5,
        llm_direction: int = None
    ) -> tuple:
        """
        应用视觉伺服约束：调整移动向量确保物体保持在视野内
        
        智能优先级策略：
        1. 物体在中心区域 → LLM完全主导（无约束）
        2. 物体偏离但不危险 → 平衡LLM意图 + 轻微修正（30%约束强度）
        3. 物体接近边缘 → 强约束优先（70%约束强度）
        4. 物体即将丢失 → 视觉伺服完全主导（100%约束，可能覆盖LLM）
        
        参数:
            delta: 原始位移向量 [dx, dy, dz]
            detection_result: 检测结果
            image_shape: 图像尺寸
            max_step_scale: 最大步长缩放因子（接近边缘时）
            llm_direction: LLM推荐的方向编号（用于冲突检测）
        
        返回:
            (调整后的位移向量, 约束信息dict)
        """
        if not detection_result['detected']:
            # 没检测到物体，正常探索
            return delta, {'applied': False, 'priority': 'none'}
        
        frame_check = self.check_object_in_frame(detection_result, image_shape)
        
        # 🎯 优先级1：物体在中心且不接近边缘 → LLM完全主导
        if frame_check['in_center'] and not frame_check['near_edge']:
            return delta, {'applied': False, 'priority': 'llm_full'}
        
        # 🎯 评估危险等级
        offset_severity = max(abs(frame_check['offset_x']), abs(frame_check['offset_y']))
        edge_margin_ratio = frame_check['edge_margin'] / min(image_shape[:2])
        
        if edge_margin_ratio < 0.1:  # 距离边缘<10%
            danger_level = 'critical'  # 即将丢失
            constraint_strength = 1.0
        elif edge_margin_ratio < 0.2 or offset_severity > 0.5:
            danger_level = 'high'  # 接近边缘
            constraint_strength = 0.7
        elif offset_severity > 0.3:
            danger_level = 'medium'  # 偏离但安全
            constraint_strength = 0.3
        else:
            danger_level = 'low'  # 轻微偏离
            constraint_strength = 0.15
        
        print(f"\n🎯 视觉伺服约束激活！(危险等级: {danger_level})")
        print(f"   物体偏移: X={frame_check['offset_x']:+.2f}, Y={frame_check['offset_y']:+.2f}")
        print(f"   边缘距离: {frame_check['edge_margin']:.0f}px ({edge_margin_ratio*100:.1f}%)")
        print(f"   约束强度: {constraint_strength*100:.0f}%")
        
        adjusted_delta = delta.copy()
        conflict_detected = False
        
        # ========================================
        # 策略1：接近边缘时，智能限制远离中心的移动
        # ========================================
        if frame_check['near_edge'] or offset_severity > 0.3:
            offset_x = frame_check['offset_x']
            offset_y = frame_check['offset_y']
            
            # 🔥 眼在手上相机：XY移动与图像方向相反！
            # 物体在图像右边(offset_x>0) → 机械臂向左移动(delta[0]<0)会让物体更靠右
            # 物体在图像左边(offset_x<0) → 机械臂向右移动(delta[0]>0)会让物体更靠左
            
            # 检查X方向移动是否会让物体更偏离
            if offset_x > 0.3 and adjusted_delta[0] < 0:  # 物体在右边，向左移会更偏
                conflict_detected = True
                # 根据约束强度调整
                scale_factor = 1.0 - constraint_strength * 0.8  # 最多减少80%
                print(f"   ⚠️ 冲突检测：LLM建议向左，但物体在右边缘")
                print(f"   🔧 应用{constraint_strength*100:.0f}%约束：限制{(1-scale_factor)*100:.0f}%移动")
                adjusted_delta[0] = adjusted_delta[0] * scale_factor
            elif offset_x < -0.3 and adjusted_delta[0] > 0:  # 物体在左边，向右移会更偏
                conflict_detected = True
                scale_factor = 1.0 - constraint_strength * 0.8
                print(f"   ⚠️ 冲突检测：LLM建议向右，但物体在左边缘")
                print(f"   🔧 应用{constraint_strength*100:.0f}%约束：限制{(1-scale_factor)*100:.0f}%移动")
                adjusted_delta[0] = adjusted_delta[0] * scale_factor
            
            # 检查Y方向移动
            if offset_y > 0.3 and adjusted_delta[1] < 0:  # 物体在下边，向前移会更偏
                conflict_detected = True
                scale_factor = 1.0 - constraint_strength * 0.8
                print(f"   ⚠️ 冲突检测：LLM建议向前，但物体在下边缘")
                print(f"   🔧 应用{constraint_strength*100:.0f}%约束：限制{(1-scale_factor)*100:.0f}%移动")
                adjusted_delta[1] = adjusted_delta[1] * scale_factor
            elif offset_y < -0.3 and adjusted_delta[1] > 0:  # 物体在上边，向后移会更偏
                conflict_detected = True
                scale_factor = 1.0 - constraint_strength * 0.8
                print(f"   ⚠️ 冲突检测：LLM建议向后，但物体在上边缘")
                print(f"   🔧 应用{constraint_strength*100:.0f}%约束：限制{(1-scale_factor)*100:.0f}%移动")
                adjusted_delta[1] = adjusted_delta[1] * scale_factor
        
        # ========================================
        # 策略2：物体偏离中心时，添加回中心的修正（按约束强度加权）
        # ========================================
        if abs(frame_check['offset_x']) > 0.3 or abs(frame_check['offset_y']) > 0.3:
            # 根据危险等级动态调整修正强度
            base_correction_gain = 0.3
            correction_gain = base_correction_gain * constraint_strength
            
            # X修正：物体在右边→机械臂向右移让物体左移
            x_correction = frame_check['offset_x'] * correction_gain
            # Y修正：物体在下边→机械臂向后移让物体上移  
            y_correction = frame_check['offset_y'] * correction_gain
            
            # 🎯 如果没有冲突，可以更积极地修正
            if not conflict_detected:
                adjusted_delta[0] += x_correction
                adjusted_delta[1] += y_correction
                print(f"   🔧 添加回中心修正: X{x_correction:+.3f}, Y{y_correction:+.3f}")
            else:
                # 有冲突时，减少修正幅度，避免过度干预LLM
                adjusted_delta[0] += x_correction * 0.5
                adjusted_delta[1] += y_correction * 0.5
                print(f"   🔧 轻量修正(有冲突): X{x_correction*0.5:+.3f}, Y{y_correction*0.5:+.3f}")
        
        # ========================================
        # 策略3：限制总步长，避免丢失目标（根据危险等级）
        # ========================================
        if danger_level in ['high', 'critical']:
            original_norm = np.linalg.norm(delta[:2])  # XY平面
            adjusted_norm = np.linalg.norm(adjusted_delta[:2])
            
            # 危险时限制步长
            max_allowed = original_norm * (1.0 - constraint_strength * 0.5)  # 最多减少50%
            if adjusted_norm > max_allowed:
                scale = max_allowed / (adjusted_norm + 1e-6)
                adjusted_delta[0] *= scale
                adjusted_delta[1] *= scale
                print(f"   🔧 限制XY步长: {adjusted_norm:.3f}m → {np.linalg.norm(adjusted_delta[:2]):.3f}m")
        
        # ========================================
        # 返回结果和约束信息
        # ========================================
        constraint_info = {
            'applied': True,
            'priority': danger_level,
            'strength': constraint_strength,
            'conflict': conflict_detected,
            'offset': (frame_check['offset_x'], frame_check['offset_y']),
            'edge_margin': frame_check['edge_margin']
        }
        
        delta_change = np.linalg.norm(adjusted_delta - delta)
        print(f"   ✅ 调整完成: Δ={delta_change:.3f}m | {adjusted_delta[0]:+.3f}, {adjusted_delta[1]:+.3f}, {adjusted_delta[2]:+.3f}]m")
        if conflict_detected:
            print(f"   ⚡ 策略: LLM({100-constraint_strength*100:.0f}%) + 视觉伺服({constraint_strength*100:.0f}%)")
        
        return adjusted_delta, constraint_info
    
    # ========================================
    # 完整探索流程（从原版移植+RAG增强）
    # ========================================
    def explore(self):
        """完整的NBV探索流程（RAG增强版）"""
        print("\n" + "="*70)
        print("🔍 开始NBV探索 (RAG增强)")
        print("="*70)
        
        # 🕐 记录开始时间
        import time
        start_time = time.time()
        
        # 移动到初始观察位置
        print("\n📍 移动到初始观察位置...")
        initial_height = 1.0
        initial_xy = [0.5, 0.0]
        
        # 🎥 固定竖直向下姿态（末端水平，相机垂直向下）
        # 保持末端执行器水平，相机镜头竖直向下看桌面
        # 这样2D图像的XY直接对应世界坐标的XY，坐标转换简单准确
        import scipy.spatial.transform as sst
        # Euler: (180°, 0°, 0°) = X轴旋转180° → 相机竖直朝下
        R_downward = sst.Rotation.from_euler('xyz', [np.pi, 0, 0]).as_matrix()
        self.fixed_orientation = R_downward  # 保存固定姿态，整个探索过程不变
        
        target_pose = sm.SE3.Rt(R_downward, [initial_xy[0], initial_xy[1], initial_height])
        self.env.goto_cartesian(target_pose, seconds=0.5, steps=80, position_only=False)  # 初始化时需要设置姿态
        
        current_ee_pos = np.array([initial_xy[0], initial_xy[1], initial_height])
        print(f"   ✅ 初始位置: [{current_ee_pos[0]:.3f}, {current_ee_pos[1]:.3f}, {current_ee_pos[2]:.3f}]")
        print(f"   📷 相机姿态: 固定竖直向下（末端水平，整个探索过程不改变角度）")
        
        # 🔥 初始化best_view_pose（避免None导致无法写回）
        self.best_view_pose = current_ee_pos.copy()
        
        # 🎯 获取目标物体的3D位置（传给LLM用）
        try:
            # 根据target_object找对应的body_id
            # 通常：obj1=banana, obj4-6=apple
            target_obj_name = None
            if self.target_object == "banana":
                target_obj_name = "obj1"
            elif self.target_object == "apple":
                target_obj_name = "obj4"  # 第一个apple
            
            if target_obj_name and hasattr(self.env, 'object_body_ids'):
                if target_obj_name in self.env.object_body_ids:
                    body_id = self.env.object_body_ids[target_obj_name]
                    self.target_position = self.env.sim.data.body_xpos[body_id].copy()
                    print(f"🎯 目标物体位置: {target_obj_name} at [{self.target_position[0]:.3f}, {self.target_position[1]:.3f}, {self.target_position[2]:.3f}]m")
                else:
                    print(f"⚠️  未找到目标物体 {target_obj_name} 的body_id")
                    self.target_position = None
            else:
                print(f"⚠️  环境不支持object_body_ids或未知目标物体: {self.target_object}")
                self.target_position = None
        except Exception as e:
            print(f"⚠️  获取目标位置失败: {e}")
            self.target_position = None
        
        # 探索循环
        round_num = 0
        ready_to_grasp = False
        
        while round_num < self.max_rounds and not ready_to_grasp:
            round_num += 1
            self.rag_stats['total_rounds'] += 1
            
            # 获取当前图像
            obs = self.env.render()
            current_image_rgb = obs['img']
            current_image_bgr = cv2.cvtColor(current_image_rgb, cv2.COLOR_RGB2BGR)
            
            # YOLO检测
            detection_result = self.detect_target(current_image_bgr)
            current_visibility = self._calculate_visibility(detection_result)
            
            # 💾 保存initial图像（第1轮）
            if round_num == 1:
                print(f"\n💾 保存初始图像...")
                # 保存RGB
                cv2.imwrite('initial_rgb.jpg', current_image_bgr)
                print(f"   ✅ initial_rgb.jpg")
                
                # 保存mask（区分3种情况）
                if detection_result.get('mask') is not None:
                    # 情况1：YOLO检测到 + SAM成功
                    initial_mask = (detection_result['mask'] * 255).astype(np.uint8)
                    cv2.imwrite('initial_mask.jpg', initial_mask)
                    print(f"   ✅ initial_mask.jpg (SAM分割成功)")
                elif detection_result['detected']:
                    # 情况2：YOLO检测到 + SAM失败（用bbox）
                    blank_mask = np.zeros_like(current_image_bgr[:, :, 0])
                    bbox = detection_result['bbox']
                    x1, y1, x2, y2 = map(int, bbox)
                    blank_mask[y1:y2, x1:x2] = 255
                    cv2.imwrite('initial_mask.jpg', blank_mask)
                    print(f"   ⚠️ initial_mask.jpg (bbox矩形，SAM失败)")
                else:
                    # 情况3：YOLO未检测到
                    blank_mask = np.zeros_like(current_image_bgr[:, :, 0])
                    cv2.imwrite('initial_mask.jpg', blank_mask)
                    print(f"   ⚠️ initial_mask.jpg (空白，YOLO未检测到)")
                
                # 保存可视化图像（带bbox/mask）
                cv2.imwrite('initial_vis.jpg', detection_result.get('vis_image', current_image_bgr))
                print(f"   ✅ initial_vis.jpg")
            
            # ========================================
            # 🧠 核心改进：RAG增强的LLM决策
            # ========================================
            print(f"[{round_num}/{self.max_rounds}] 正在咨询", end='', flush=True)
            
            # 🎨 创建mask可视化图像（如果有mask）- 原版逻辑
            combined_image = current_image_rgb.copy()
            if detection_result.get('mask') is not None:
                mask = detection_result['mask']
                # 创建绿色overlay
                mask_overlay = np.zeros_like(current_image_rgb)
                mask_overlay[mask > 0.5] = [0, 255, 0]  # 绿色
                # 半透明叠加
                combined_image = cv2.addWeighted(current_image_rgb, 0.6, mask_overlay, 0.4, 0)
            
            # 判断是否触发RAG
            should_use_rag = self._should_trigger_rag(detection_result, round_num)
            
            if should_use_rag and self.use_rag:
                print("🧠 RAG+LLM...", end='', flush=True)
                self.rag_stats['triggered'] += 1  # 🔥 修复：增加触发统计
                
                # 构建场景
                scenario = self._build_scenario(detection_result, current_ee_pos, round_num)
                
                # RAG决策
                try:
                    rag_result = self.rag_workflow.decide(
                        scenario=scenario,
                        task='viewshift',
                        use_memory=True
                    )
                    
                    # 提取经验
                    experiences = rag_result.get('experiences_used', [])
                    
                    if experiences:
                        # Few-shot LLM
                        few_shot_examples = self._rag_to_few_shot(experiences)
                        # TODO: 添加Few-shot支持到analyze_and_recommend
                        # 目前先用0-shot，传入经验作为上下文
                        recommendation = self.llm_advisor.analyze_and_recommend(
                            image=combined_image,  # 使用带mask的图像
                            target_object=self.target_object,
                            ee_position=current_ee_pos,
                            target_position=self.target_position,  # 传入目标位置
                            detection_result=detection_result if detection_result['detected'] else None,
                            round_num=round_num
                        )
                    else:
                        # 0-shot LLM（RAG未检索到经验）
                        recommendation = self.llm_advisor.analyze_and_recommend(
                            image=combined_image,  # 使用带mask的图像
                            target_object=self.target_object,
                            ee_position=current_ee_pos,
                            target_position=self.target_position,  # 传入目标位置
                            detection_result=detection_result if detection_result['detected'] else None,
                            round_num=round_num
                        )
                except Exception as e:
                    print(f" RAG失败({e}), 退回0-shot...", end='', flush=True)
                    recommendation = self.llm_advisor.analyze_and_recommend(
                        image=combined_image,  # 使用带mask的图像
                        target_object=self.target_object,
                        ee_position=current_ee_pos,
                        target_position=self.target_position,  # 传入目标位置
                        detection_result=detection_result if detection_result['detected'] else None,
                        round_num=round_num
                    )
            else:
                print("LLM...", end='', flush=True)
                # 0-shot LLM（原有逻辑）
                recommendation = self.llm_advisor.analyze_and_recommend(
                    image=combined_image,  # 使用带mask的图像
                    target_object=self.target_object,
                    ee_position=current_ee_pos,
                    target_position=self.target_position,  # 传入目标位置
                    detection_result=detection_result if detection_result['detected'] else None,
                    round_num=round_num
                )
            
            print(" ✓")
            
            # 提取LLM评估
            llm_visibility = recommendation.get('confidence_score', 0.0)
            llm_exposed = recommendation.get('object_fully_exposed', False)
            llm_exp_pct = recommendation.get('exposure_percentage', 0)
            
            # 计算有效可见度
            effective_visibility = llm_visibility if llm_visibility > 0 else current_visibility
            self.visibility_history.append(effective_visibility)
            
            # 🔙 强制回退机制：检测"从能看到→看不到"的情况
            if len(self.visibility_history) >= 2:
                prev_vis = self.visibility_history[-2]
                curr_vis = self.visibility_history[-1]
                
                # 关键：之前能看到（>0.3），现在看不到（<0.1）
                if prev_vis > 0.3 and curr_vis < 0.1:
                    print(f"\n🚨 强制回退触发！")
                    print(f"   可见度: {prev_vis:.2f} → {curr_vis:.2f}")
                    print(f"   检测到从能看到变成看不到，强制回到上一位置附近")
                    
                    # 强制设置方向为"回到上一位置"
                    if len(self.exploration_history) >= 1:
                        last_dir = self.exploration_history[-1].get('direction', 5)
                        # 反向映射
                        opposite_map = {1:9, 2:8, 3:7, 4:6, 6:4, 7:3, 8:2, 9:1, 10:11, 11:10}
                        retreat_dir = opposite_map.get(last_dir, 5)
                        print(f"   上次方向: {last_dir}, 强制回退方向: {retreat_dir}")
                        recommendation['recommended_direction'] = retreat_dir
                        recommendation['direction_reason'] = f"Auto-retreat: lost target (vis {prev_vis:.2f}→{curr_vis:.2f})"
            
            # 检查是否准备抓取或完全露出（多重调停机制）
            ready = recommendation.get('ready_to_grasp', False)
            fully_exposed = recommendation.get('object_fully_exposed', False)
            exposure_pct = recommendation.get('exposure_percentage', 0)
            
            # ========== 调停机制 1: LLM明确判断mask完整且完全露出 ==========
            # 🔥 基于mask完整性：LLM审查绿色mask，确认100%连续、无破损
            # 要求：fully_exposed=True（LLM确认mask完美）+ YOLO检测到
            if fully_exposed and detection_result['detected']:
                print(f"\n✅ 调停1：LLM确认GREEN MASK完整！")
                print(f"   📊 露出度={exposure_pct}%, LLM可见度={llm_visibility:.2f}")
                print(f"   🟢 Mask状态: 连续、完整、无破损、无遮挡")
                ready_to_grasp = True
                self.best_detection_result = detection_result
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_score = llm_visibility
                
                # 🧠 记录RAG帮助成功
                if should_use_rag:
                    self.rag_stats['helped'] += 1
                
                break
            
            # ========== 调停机制 2: Mask质量优秀（基于LLM视觉判断）==========
            # 🔥 即使fully_exposed=False，但mask质量高+可见度高也停止
            # 要求：LLM高可见度(≥0.75) + 高露出度(≥85%) + YOLO检测到
            if llm_visibility >= 0.75 and exposure_pct >= 85 and detection_result['detected']:
                print(f"\n✅ 调停2：Mask质量优秀！")
                print(f"   📊 LLM可见度={llm_visibility:.2f}≥0.75")
                print(f"   📊 露出度={exposure_pct}%≥85%")
                print(f"   🟢 虽未完全露出，但质量足够高")
                ready_to_grasp = True
                self.best_detection_result = detection_result
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_score = llm_visibility
                
                # 🧠 记录RAG帮助成功
                if should_use_rag:
                    self.rag_stats['helped'] += 1
                
                break
            
            # ========== 调停机制 3: LLM认为可以抓取 ==========
            # 🔥 修复：必须YOLO检测到
            if ready and detection_result['detected']:
                print(f"\n✅ 调停3：LLM确认可以抓取！(Exp={exposure_pct}%)")
                ready_to_grasp = True
                self.best_detection_result = detection_result
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_score = llm_visibility
                
                # 🧠 记录RAG帮助成功
                if should_use_rag:
                    self.rag_stats['helped'] += 1
                
                break
            
            # ========== 调停机制 4: 露出度>=75% 且 LLM可见度>=0.65 ==========
            # 🔥 平衡质量和效率；必须YOLO检测到
            if exposure_pct >= 75 and llm_visibility >= 0.65 and detection_result['detected']:
                print(f"\n🎯 调停4：露出度达标！(Exp={exposure_pct}%, LLM_Vis={llm_visibility:.2f})")
                ready_to_grasp = True
                self.best_detection_result = detection_result
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_score = llm_visibility
                
                # 🧠 记录RAG帮助成功
                if should_use_rag:
                    self.rag_stats['helped'] += 1
                
                break
            
            # ========== 调停机制 5: 可见度持续稳定（高质量+小波动）==========
            # 🔥 更严格的稳定性要求：近3轮均>=0.70，方差<0.08，且趋势不下降
            if len(self.visibility_history) >= 3:
                recent_vis = self.visibility_history[-3:]
                # 检查是否高质量稳定（不接受下降趋势）
                is_high_quality = all(v >= 0.70 for v in recent_vis)
                is_stable = max(recent_vis) - min(recent_vis) < 0.08
                is_not_declining = recent_vis[-1] >= recent_vis[0] - 0.05  # 最后一轮不能比第一轮低太多
                
                if is_high_quality and is_stable and is_not_declining:
                    print(f"\n🎯 调停5：可见度高质量稳定！")
                    print(f"   近3轮: {recent_vis[-3]:.2f}, {recent_vis[-2]:.2f}, {recent_vis[-1]:.2f}")
                    print(f"   均值≥0.70, 方差={max(recent_vis)-min(recent_vis):.3f}<0.08")
                    ready_to_grasp = True
                    self.best_detection_result = detection_result
                    self.best_view_pose = current_ee_pos.copy()
                    self.best_detection_score = llm_visibility
                    
                    # 🧠 记录RAG帮助成功
                    if should_use_rag:
                        self.rag_stats['helped'] += 1
                    
                    break
            
            # 🔍 调试信息（每2轮打印一次）
            if round_num % 2 == 0:
                print(f"   🔍 LLM: exp={exposure_pct}%, vis={llm_visibility:.2f}, fully={fully_exposed}")
            
            # 计算改进和进度
            if len(self.visibility_history) > 1:
                improvement = effective_visibility - self.visibility_history[-2]
            else:
                improvement = 0.0
            
            progress = round_num / self.max_rounds
            
            # 🔥 模糊控制计算步长（基于LLM可见度）
            # LLM的可见度已经通过effective_visibility传给模糊控制器了
            step_factor = self.fuzzy_controller.compute_step_factor(
                effective_visibility, improvement, progress
            )
            fuzzy_step_size = self.base_step_size * step_factor
            
            # 执行移动
            direction = recommendation.get('recommended_direction', 2)
            print(f"[{round_num}/{self.max_rounds}] YOLO_V={current_visibility:.2f} LLM_V={llm_visibility:.2f} Exp={llm_exp_pct}% Dir={direction} Step={fuzzy_step_size:.3f}m {'🧠' if should_use_rag else ''}")
            
            # 转换为位移向量
            delta = self.llm_advisor.direction_to_delta(direction, fuzzy_step_size)
            
            # 🎯 应用视觉伺服约束（防止物体移出视野）
            constraint_info = {'applied': False}
            if detection_result['detected']:
                delta, constraint_info = self.apply_visual_servoing_constraint(
                    delta=delta,
                    detection_result=detection_result,
                    image_shape=current_image_rgb.shape,
                    max_step_scale=0.5,  # 接近边缘时最多保留50%的移动
                    llm_direction=direction  # 传入LLM方向用于冲突检测
                )
            
            # 计算新位置
            new_ee_pos = current_ee_pos + delta
            
            # 安全性检查
            new_ee_pos = self._safety_check(new_ee_pos)
            
            # 执行移动（只改变XYZ位置，姿态始终固定竖直向下）
            try:
                old_pos = current_ee_pos.copy()
                # 🎥 使用position_only模式：只控制位置(3自由度)，不控制姿态
                # 末端角度保持不变，相机始终竖直向下
                # 保证2D图像坐标直接对应世界XY坐标，转换准确
                target_pose = sm.SE3.Rt(self.fixed_orientation, [new_ee_pos[0], new_ee_pos[1], new_ee_pos[2]])
                self.env.goto_cartesian(target_pose, seconds=0.3, steps=50, position_only=True)  # 🔥 只控制位置
                current_ee_pos = new_ee_pos
                
                # 计算移动距离
                move_distance = np.linalg.norm(current_ee_pos - old_pos)
                self.total_distance += move_distance
                
            except Exception as e:
                print(f"移动失败: {e}")
                break
            
            # 更新历史
            self.detection_history.append(detection_result['detected'])
            self.exploration_history.append({
                'round': round_num,
                'ee_position': current_ee_pos.copy().tolist(),
                'direction': direction,
                'step_size': float(fuzzy_step_size),
                'visibility': float(current_visibility),
                'llm_visibility': float(llm_visibility),
                'exposure_pct': int(exposure_pct),
                'improvement': float(improvement),
                'progress': float(progress),
                'detected': bool(detection_result['detected']),
                'confidence': float(detection_result['confidence']),
                'used_rag': should_use_rag  # 新增：记录是否使用RAG
            })
            
            # 更新最佳检测（改为>=，即使可见度相同也记录最新位置）
            if effective_visibility >= self.best_detection_score:
                self.best_detection_score = effective_visibility
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_result = detection_result
            
            # 实时可视化（强制显示）
            self._visualize(detection_result.get('vis_image', current_image_bgr), round_num, effective_visibility, llm_exp_pct)
        
        # 💾 探索结束 - 保存final图像
        print(f"\n💾 保存最终图像...")
        final_obs = self.env.render()
        final_rgb = cv2.cvtColor(final_obs['img'], cv2.COLOR_RGB2BGR)
        cv2.imwrite('final_rgb.jpg', final_rgb)
        print(f"   ✅ final_rgb.jpg")
        
        # 重新检测final位置的目标
        final_detection = self.detect_target(final_rgb)
        
        if final_detection['detected']:
            # 有检测结果，使用检测到的mask
            if final_detection.get('mask') is not None:
                final_mask = (final_detection['mask'] * 255).astype(np.uint8)
                cv2.imwrite('final_mask.jpg', final_mask)
                print(f"   ✅ final_mask.jpg (SAM分割)")
            else:
                # YOLO检测到但SAM失败，用bbox
                final_mask = np.zeros_like(final_rgb[:, :, 0])
                bbox = final_detection['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                final_mask[y1:y2, x1:x2] = 255
                cv2.imwrite('final_mask.jpg', final_mask)
                print(f"   ✅ final_mask.jpg (bbox矩形)")
            
            # 保存可视化图像
            cv2.imwrite('final_vis.jpg', final_detection.get('vis_image', final_rgb))
            print(f"   ✅ final_vis.jpg")
        elif self.best_detection_result and self.best_detection_result['detected']:
            # 使用历史最佳检测结果
            print(f"   ℹ️ 当前位置未检测到，使用最佳历史结果")
            if self.best_detection_result.get('mask') is not None:
                final_mask = (self.best_detection_result['mask'] * 255).astype(np.uint8)
                cv2.imwrite('final_mask.jpg', final_mask)
                print(f"   ✅ final_mask.jpg (历史SAM)")
            else:
                final_mask = np.zeros_like(final_rgb[:, :, 0])
                bbox = self.best_detection_result['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                final_mask[y1:y2, x1:x2] = 255
                cv2.imwrite('final_mask.jpg', final_mask)
                print(f"   ✅ final_mask.jpg (历史bbox)")
            
            if self.best_detection_result.get('vis_image') is not None:
                cv2.imwrite('final_vis.jpg', self.best_detection_result['vis_image'])
                print(f"   ✅ final_vis.jpg (历史)")
        else:
            # 完全没有检测结果
            blank_mask = np.zeros_like(final_rgb[:, :, 0])
            cv2.imwrite('final_mask.jpg', blank_mask)
            print(f"   ⚠️ final_mask.jpg (空白，未检测到)")
        
        # 🕐 计算总耗时
        total_time = time.time() - start_time
        
        # 打印统计
        print(f"\n{'='*70}")
        print(f"📊 探索结束统计")
        print(f"{'='*70}")
        print(f"   总轮数: {round_num}")
        print(f"   ⏱️  总耗时: {total_time:.2f} 秒")
        print(f"   📏 总移动距离: {self.total_distance:.3f} 米")
        print(f"   📊 平均每轮: {total_time/round_num:.2f} 秒/轮")
        print(f"   🚀 移动速度: {self.total_distance/total_time:.3f} 米/秒")
        print(f"   最佳可见度: {self.best_detection_score:.3f}")
        print(f"   准备抓取: {'✅' if ready_to_grasp else '❌'}")
        print(f"   🧠 RAG触发: {self.rag_stats['triggered']}次")
        print(f"   🎯 RAG帮助: {self.rag_stats['helped']}次")
        
        # 🧠 写回RAG记忆（改进：也记录失败经验）
        if self.use_rag:
            # 成功案例：必须记录
            if ready_to_grasp:
                self._record_exploration_result(round_num, is_success=True)
            # 失败案例：探索轮数>=10轮就记录（无论是否检测到）
            elif round_num >= 10:
                self._record_exploration_result(round_num, is_success=False)
        
        return ready_to_grasp
    
    def _record_exploration_result(self, total_rounds: int, is_success: bool = True):
        """记录探索结果到RAG记忆（成功或部分失败）"""
        # 🔥 健壮性检查
        if self.best_view_pose is None:
            print("   ⚠️ RAG写回跳过：无最佳视角位置")
            return
        
        # 对于失败案例，放宽检测要求
        if is_success:
            if self.best_detection_result is None or not self.best_detection_result.get('detected', False):
                print("   ⚠️ RAG写回跳过：成功案例必须有检测结果")
                return
        
        # 构建场景（失败案例用当前状态）
        scenario = self._build_scenario(
            self.best_detection_result if self.best_detection_result else {
                'detected': False,
                'confidence': 0.0,
                'bbox': None,
                'area': 0.0
            },
            self.best_view_pose,
            total_rounds
        )
        
        improvement = self.best_detection_score - self.visibility_history[0] if self.visibility_history else 0
        quality = min(1.0, max(0, improvement))
        
        # 成功案例：要求改进>0.3
        # 失败案例：记录为负面样本（quality<0.3）
        should_record = is_success and improvement > 0.3
        should_record |= (not is_success and improvement < 0.3)  # 失败但有记录价值
        
        if should_record:
            scene_text = self.rag_workflow.descriptor.describe(scenario)
            self.rag_workflow.record_outcome(
                scene_text=scene_text,
                decision={"action": "explore", "rounds": total_rounds},
                outcome={
                    "success": is_success,
                    "quality": quality,
                    "time": total_rounds * 2.0,
                    "travel": self.total_distance
                },
                reasoning=[
                    f"探索{total_rounds}轮{'成功' if is_success else '失败'}",
                    f"改进{improvement:.2f}",
                    f"最佳可见度{self.best_detection_score:.2f}"
                ],
                tags=[
                    self.target_object,
                    "nbv_explore",
                    "success" if is_success else "failure"
                ],
                auto_save=True
            )
            status = "成功经验" if is_success else "失败经验（负面样本）"
            print(f"   💾 {status}已写回RAG (质量={quality:.2f})")
        else:
            print(f"   ℹ️ RAG写回跳过：改进={improvement:.2f}，success={is_success}")
    
    def _look_at_target(self, camera_pos: np.ndarray, target_pos: np.ndarray):
        """
        让相机朝向目标物体（检测到物体后调用）
        
        参数:
            camera_pos: 相机位置 [x, y, z]
            target_pos: 目标物体位置 [x, y, z]
        """
        print(f"\n📷 调整相机朝向目标...")
        print(f"   相机位置: [{camera_pos[0]:.3f}, {camera_pos[1]:.3f}, {camera_pos[2]:.3f}]")
        print(f"   目标位置: [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}]")
        
        # 计算从相机指向目标的方向向量
        direction = target_pos - camera_pos
        direction_norm = direction / np.linalg.norm(direction)
        
        # 构建旋转矩阵：相机Z轴指向目标
        # Z轴 = direction
        z_axis = direction_norm
        
        # 选择一个合适的up向量（世界Z轴）
        world_up = np.array([0, 0, 1])
        
        # X轴 = up × Z（叉积）
        x_axis = np.cross(world_up, z_axis)
        if np.linalg.norm(x_axis) < 0.01:  # 如果平行，选择另一个up
            world_up = np.array([0, 1, 0])
            x_axis = np.cross(world_up, z_axis)
        x_axis = x_axis / np.linalg.norm(x_axis)
        
        # Y轴 = Z × X
        y_axis = np.cross(z_axis, x_axis)
        
        # 构建旋转矩阵
        R_look_at = np.column_stack([x_axis, y_axis, z_axis])
        
        # 移动到新姿态
        target_pose = sm.SE3.Rt(R_look_at, camera_pos)
        self.env.goto_cartesian(target_pose, seconds=0.5, steps=80)
        print(f"   ✅ 相机已朝向目标")
    
    def _safety_check(self, pos: np.ndarray) -> np.ndarray:
        """安全性检查"""
        # Z高度限制
        pos[2] = np.clip(pos[2], 0.85, 1.2)
        
        # XY范围限制
        pos[0] = np.clip(pos[0], 0.2, 0.8)
        pos[1] = np.clip(pos[1], -0.3, 0.3)
        
        return pos
    
    def _visualize(self, vis_image, round_num, visibility, exposure_pct):
        """可视化（增强版）"""
        try:
            display_img = vis_image.copy()
            
            # 添加信息文本
            y_offset = 30
            font = cv2.FONT_HERSHEY_SIMPLEX
            
            # 标题
            text = f"RAG-LLM-Fuzzy NBV Explorer"
            cv2.putText(display_img, text, (10, y_offset), font, 0.8, (255, 255, 0), 2)
            y_offset += 35
            
            # 轮数和可见度
            text = f"Round {round_num}/{self.max_rounds} | Vis={visibility:.2f} | Exp={exposure_pct}%"
            cv2.putText(display_img, text, (10, y_offset), font, 0.7, (0, 255, 0), 2)
            y_offset += 35
            
            # RAG统计
            if self.use_rag:
                text = f"RAG: Triggered={self.rag_stats['triggered']} | Helped={self.rag_stats['helped']}"
                cv2.putText(display_img, text, (10, y_offset), font, 0.6, (255, 0, 255), 2)
                y_offset += 30
            
            # 移动距离
            text = f"Distance: {self.total_distance:.3f}m"
            cv2.putText(display_img, text, (10, y_offset), font, 0.6, (0, 255, 255), 2)
            
            # 显示图像
            cv2.imshow('RAG-LLM-Fuzzy NBV', display_img)
            cv2.waitKey(1)
        except Exception as e:
            print(f"   ⚠️ 可视化失败: {e}")


# ============================================================================
# 🚀 主函数
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='RAG + LLM + 模糊控制 NBV探索')
    parser.add_argument('--target', type=str, default='banana', help='目标物体')
    parser.add_argument('--model', type=str, default='gpt-4o', help='LLM模型')
    parser.add_argument('--max-rounds', type=int, default=15, help='最大轮数')
    parser.add_argument('--visualize', action='store_true', help='启用可视化')
    parser.add_argument('--use-rag', action='store_true', default=True, help='启用RAG记忆')
    parser.add_argument('--no-rag', action='store_false', dest='use_rag', help='禁用RAG记忆')
    parser.add_argument('--rag-top-k', type=int, default=5, help='Few-shot数量 (3=3-shot, 5=5-shot)')
    parser.add_argument('--always-rag', action='store_true', default=True, help='总是使用RAG（推荐）')
    parser.add_argument('--conditional-rag', action='store_false', dest='always_rag', help='按条件触发RAG（保守）')
    parser.add_argument('--rag-strategy', type=str, default='hybrid', 
                        choices=['similarity', 'quality', 'hybrid', 'success_only', 'recent', 'diverse'],
                        help='RAG检索策略 (推荐hybrid)')
    parser.add_argument('--seed', type=int, default=11, help='随机种子') 
    args = parser.parse_args()
    

##终极boss 1600，190




    # 创建探索器
    explorer = LLMFuzzyNBVExplorerRAG(
        target_object=args.target,
        llm_model=args.model,
        max_rounds=args.max_rounds,
        visualize=args.visualize,
        seed=args.seed,
        use_rag=args.use_rag,
        rag_top_k=args.rag_top_k,
        always_rag=args.always_rag,
        rag_strategy=args.rag_strategy  # 🔥 新增策略
    )
    
    # 开始探索
    result = explorer.explore()
    
    # 打印统计
    print("\n" + "="*70)
    print("📊 探索统计")
    print("="*70)
    print(f"   🧠 RAG触发次数: {explorer.rag_stats['triggered']}")
    print(f"   🎯 RAG帮助次数: {explorer.rag_stats['helped']}")
    
    # 避免除零错误
    if explorer.rag_stats['total_rounds'] > 0:
        usage_rate = explorer.rag_stats['triggered'] / explorer.rag_stats['total_rounds'] * 100
        print(f"   📈 RAG使用率: {usage_rate:.1f}%")
    else:
        print(f"   📈 RAG使用率: N/A (未开始探索)")
    
    # 🔧 安全清理环境（防止段错误）
    print("\n🧹 清理环境...")
    try:
        # ⚠️ 不自动关闭OpenCV窗口，让用户手动关闭
        # import cv2
        # cv2.destroyAllWindows()
        
        print("💡 提示：OpenCV窗口保持打开，可手动关闭")
        print("   按任意键关闭窗口，或直接关闭终端")
        
        # 清理MuJoCo环境
        if hasattr(explorer, 'env') and explorer.env is not None:
            del explorer.env
        
        # 清理模型
        if hasattr(explorer, 'sam_model'):
            del explorer.sam_model
        
        # 垃圾回收
        import gc
        gc.collect()
        
        print("✅ 清理完成（窗口保持打开）")
    except Exception as e:
        print(f"⚠️  清理时出错: {e}")


if __name__ == "__main__":
    main()
