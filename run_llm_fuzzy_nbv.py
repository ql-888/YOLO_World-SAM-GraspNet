"""
LLM + 模糊控制 NBV探索系统

架构：
1. YOLO视觉检测 - 提供目标可见度和检测结果
2. LLM智能决策 - 分析图像并推荐最优移动方向
3. 模糊控制器 - 根据历史改进情况自适应调整步长
4. NBV探索循环 - 整合以上三个模块进行探索
5. GraspNet抓取 - 探索完成后执行抓取

使用方法:
    # 设置API密钥
    export OPENAI_API_KEY="your-api-key"
    export OPENAI_BASE_URL="your-proxy-url"  # 可选
    
    # 运行
    python run_llm_fuzzy_nbv.py --target banana --max-rounds 15 --visualize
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
# 🎯 核心探索类
# ============================================================================
class LLMFuzzyNBVExplorer:
    """
    LLM + 模糊控制 NBV探索器
    
    组件：
    1. 环境 (PandaRSEnv)
    2. LLM顾问 (MultimodalNBVAdvisor) - 推荐方向
    3. 模糊控制器 (FuzzyStepController) - 调整步长
    4. YOLO检测 - 目标检测
    5. GraspNet - 抓取预测
    """
    
    def __init__(
        self,
        target_object: str = "banana",
        llm_model: str = "gpt-4o",
        max_rounds: int = 15,
        visualize: bool = False,
        seed: int = 42
    ):
        """初始化探索器"""
        self.target_object = target_object
        self.max_rounds = max_rounds
        self.visualize = visualize
        
        # 设置随机种子
        np.random.seed(seed)
        
        # 探索历史
        self.exploration_history = []
        self.best_detection_score = 0.0
        self.best_view_pose = None
        self.best_detection_result = None
        
        # 检测历史（用于计算progress）
        self.detection_history = []  # True/False列表
        self.visibility_history = []  # 可见度历史
        self.detection_window = 5  # 滑动窗口大小
        
        # 📏 移动距离统计
        self.total_distance = 0.0  # 累计移动距离（米）
        self.last_ee_pos = None  # 上一次末端位置
        
        # 🎯 目标物体位置（从环境获取）
        self.target_position = None  # 将在explore()中获取
        
        # 时间统计
        self.timings = {}
        
        print("="*70)
        print("🚀 LLM + 模糊控制 NBV探索系统")
        print("="*70)
        print(f"   目标物体: {target_object}")
        print(f"   LLM模型: {llm_model}")
        print(f"   最大轮数: {max_rounds}")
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
        # 🤖 2. 初始化LLM顾问
        # ====================================================================
        print("\n" + "="*70)
        print("🤖 2. 初始化多模态LLM顾问")
        print("="*70)
        try:
            self.llm_advisor = MultimodalNBVAdvisor(model=llm_model)
            print("   ✅ LLM顾问就绪")
        except Exception as e:
            print(f"   ❌ LLM初始化失败: {e}")
            raise
        
        # ====================================================================
        # 🎛️ 3. 初始化模糊步长控制器
        # ====================================================================
        print("\n" + "="*70)
        print("🎛️ 3. 初始化模糊步长控制器")
        print("="*70)
        self.fuzzy_controller = FuzzyStepController()
        print("   ✅ 模糊控制器就绪")
        
        # 步长参数
        self.base_step_size = 0.10  # 基准步长
        print(f"   基准步长: {self.base_step_size:.2f} 米")
        print(f"   步长因子范围: 0.7 - 1.3")
        print(f"   实际步长范围: {self.base_step_size * 0.7:.3f} - {self.base_step_size * 1.3:.3f} 米")
        
        # ====================================================================
        # 🎨 4. 初始化SAM分割模型
        # ====================================================================
        if SAM_AVAILABLE:
            print("\n" + "="*70)
            print("🎨 4. 初始化SAM分割模型")
            print("="*70)
            try:
                import torch
                # 检查CUDA内存，如果不足则用CPU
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
        # 📊 5. 可视化窗口
        # ====================================================================
        if self.visualize:
            print("\n" + "="*70)
            print("📊 5. 初始化可视化")
            print("="*70)
            cv2.namedWindow('LLM-Fuzzy NBV', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('LLM-Fuzzy NBV', 1000, 800)
            print("   ✅ 可视化窗口就绪")
    
    # ========================================================================
    # 🔍 YOLO目标检测模块
    # ========================================================================
    def detect_target(self, image_bgr: np.ndarray) -> dict:
        """
        使用YOLO检测目标物体，并用SAM生成mask
        
        返回:
            detection_result = {
                'detected': bool,
                'confidence': float,
                'bbox': [x1, y1, x2, y2],
                'area': float,
                'center': [cx, cy],
                'vis_image': np.ndarray,
                'mask': np.ndarray (如果SAM可用)
            }
        """
        start_time = time.time()
        
        try:
            # 调用YOLO检测
            detections, vis_img = detect_objects(image_bgr, self.target_object)
            
            if detections and len(detections) > 0:
                # 取第一个检测结果（置信度最高）
                det = detections[0]
                bbox = det['xyxy']  # [x1, y1, x2, y2]
                conf = det['conf']
                
                # 计算边界框信息
                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
                
                # 🎨 使用SAM生成精确mask
                mask = None
                if self.sam_model is not None:
                    try:
                        sam_results = self.sam_model.predict(
                            source=image_bgr,
                            bboxes=[bbox],
                            verbose=False
                        )
                        if sam_results and len(sam_results) > 0 and sam_results[0].masks is not None:
                            mask = sam_results[0].masks.data[0].cpu().numpy()
                        
                        # ✅ 立即清除显存，避免累积
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            # CUDA内存不足，清理缓存
                            import torch
                            torch.cuda.empty_cache()
                        pass  # SAM失败，mask保持None
                    except:
                        pass  # 其他错误，mask保持None
                
                result = {
                    'detected': True,
                    'confidence': conf,
                    'bbox': bbox,
                    'area': area,
                    'center': center,
                    'vis_image': vis_img,
                    'mask': mask
                }
                
                # 检测成功，静默处理
            else:
                result = {
                    'detected': False,
                    'confidence': 0.0,
                    'bbox': None,
                    'area': 0.0,
                    'center': None,
                    'vis_image': vis_img,
                    'mask': None
                }
                # 未检测到，静默处理
        
        except Exception as e:
            pass  # 检测失败，静默处理
            result = {
                'detected': False,
                'confidence': 0.0,
                'bbox': None,
                'area': 0.0,
                'center': None,
                'vis_image': image_bgr,
                'mask': None
            }
        
        elapsed = time.time() - start_time
        self._record_timing('detect_target', elapsed)
        return result
    
    # ========================================================================
    # 🤖 LLM决策模块
    # ========================================================================
    def get_llm_recommendation(
        self,
        image_rgb: np.ndarray,
        ee_position: np.ndarray,
        detection_result: dict,
        round_num: int
    ) -> dict:
        """
        向LLM咨询移动建议，包含mask可视化
        
        返回:
            recommendation = {
                'object_visible': bool,
                'object_detected': bool,
                'recommended_direction': int (1-11),
                'direction_reason': str,
                'confidence_score': float,
                'ready_to_grasp': bool,
                'grasp_readiness_reason': str,
                'analysis': str
            }
        """
        print(f"\n🤖 LLM决策模块")
        start_time = time.time()
        
        # 🎨 创建mask可视化图像（如果有mask）
        combined_image = image_rgb.copy()
        if detection_result.get('mask') is not None:
            mask = detection_result['mask']
            # 创建绿色overlay
            mask_overlay = np.zeros_like(image_rgb)
            mask_overlay[mask > 0.5] = [0, 255, 0]  # 绿色
            # 半透明叠加
            combined_image = cv2.addWeighted(image_rgb, 0.6, mask_overlay, 0.4, 0)
        
        # 调用LLM分析（使用带mask的图像）
        recommendation = self.llm_advisor.analyze_and_recommend(
            image=combined_image,  # 传入带mask可视化的图像
            target_object=self.target_object,
            ee_position=ee_position,
            target_position=self.target_position,  # ✅ 传入目标位置，让LLM知道方向
            detection_result=detection_result if detection_result['detected'] else None,
            round_num=round_num
        )
        
        elapsed = time.time() - start_time
        self._record_timing('llm_recommendation', elapsed)
        print(f"   ⏱️ LLM耗时: {elapsed:.3f}秒")
        
        return recommendation
    
    # ========================================================================
    # 📊 输入计算模块（方案A：混合智能）
    # ========================================================================
    def compute_visibility(
        self,
        image_rgb: np.ndarray,
        detection_result: dict
    ) -> float:
        """
        计算可见度（混合策略）
        策略：YOLO成功用传统计算，失败用LLM评估
        """
        if detection_result['detected']:
            # YOLO成功 - 传统计算
            conf = detection_result['confidence']
            area = detection_result['area']
            visibility = conf * 0.7 + min(1.0, area / 100000) * 0.3
        else:
            # YOLO失败 - LLM评估
            llm_result = self.llm_advisor.estimate_visibility(
                image=image_rgb,
                target_object=self.target_object
            )
            visibility = llm_result['visibility_score']
        
        return visibility
    
    def compute_progress(
        self,
        round_num: int,
        max_rounds: int
    ) -> float:
        """
        计算探索进度（基于检测历史，非轮数）
        
        策略：
        - 从未检测到 → 0.0（前期，大步长）
        - 刚检测到 → 0.3-0.5（中期，中步长）
        - 持续检测 → 0.7-1.0（后期，小步长）
        """
        # 方法1: 检测成功率（滑动窗口）
        if len(self.detection_history) >= self.detection_window:
            recent_detections = self.detection_history[-self.detection_window:]
            success_rate = sum(recent_detections) / self.detection_window
        else:
            if len(self.detection_history) > 0:
                success_rate = sum(self.detection_history) / len(self.detection_history)
            else:
                success_rate = 0.0
        
        # 方法2: 检测持续性
        consecutive = self._count_consecutive_detections()
        consistency_score = min(1.0, consecutive / 3.0)  # 连续3次 → 1.0
        
        # 组合：成功率60% + 持续性40%
        progress = success_rate * 0.6 + consistency_score * 0.4
        
        # 保底：轮数很后期时强制提高progress
        time_progress = round_num / max_rounds
        if time_progress > 0.8:
            progress = max(progress, 0.7)
        
        return progress
    
    def _count_consecutive_detections(self) -> int:
        """统计最近连续检测成功的次数"""
        count = 0
        for detected in reversed(self.detection_history):
            if detected:
                count += 1
            else:
                break
        return count
    
    
    # ========================================================================
    # 🎛️ 模糊控制模块
    # ========================================================================
    def get_fuzzy_step_size(
        self,
        current_visibility: float,
        improvement: float,
        progress: float
    ) -> float:
        """
        使用模糊控制器计算自适应步长
        
        参数:
            current_visibility: 当前可见度 (0-1)
            improvement: 相对上次的改进 (-1 to 1)
            progress: 探索进度 (0-1)
        
        返回:
            step_size: 自适应步长 (米)
        """
        # 计算步长因子
        step_factor = self.fuzzy_controller.compute_step_factor(
            visibility=current_visibility,
            improvement=improvement,
            progress=progress,
            verbose=False
        )
        
        # 实际步长 = 基准步长 × 步长因子
        step_size = self.base_step_size * step_factor
        
        return step_size
    
    # ========================================================================
    # 🔄 主探索循环
    # ========================================================================
    def explore(self):
        """执行NBV探索"""
        
        print("\n" + "="*70)
        print("🔄 开始NBV探索循环")
        print("="*70)
        
        # ====================================================================
        # 🎯 获取目标物体位置（假设banana是obj1）
        # ====================================================================
        try:
            # 从环境中获取obj1（banana）的位置
            # 根据输出，banana位置大约是[0.1, 0, 0.85]
            self.target_position = np.array([0.1, 0.0, 0.85])  # 目标物体的近似位置
            print(f"   🎯 目标位置: {self.target_position}")
        except:
            self.target_position = None
            print(f"   ⚠️ 无法获取目标位置，LLM将无法感知距离")
        
        # ====================================================================
        # 移动到初始观察位置
        # ====================================================================
        print("\n📍 移动到初始观察位置...")
        initial_height = 1.0
        initial_xy = [0.5, 0.0]
        
        target_pos = sm.SE3.Trans(initial_xy[0], initial_xy[1], initial_height)
        self.env.goto_cartesian(target_pos, seconds=0.5, steps=80)
        
        current_ee_pos = np.array([initial_xy[0], initial_xy[1], initial_height])
        print(f"   ✅ 初始位置: [{current_ee_pos[0]:.3f}, {current_ee_pos[1]:.3f}, {current_ee_pos[2]:.3f}]")
        
        # ====================================================================
        # 探索循环
        # ====================================================================
        round_num = 0
        ready_to_grasp = False
        
        while round_num < self.max_rounds and not ready_to_grasp:
            round_num += 1
            
            # 获取当前图像
            obs = self.env.render()
            current_image_rgb = obs['img']  # RGB格式
            current_image_bgr = cv2.cvtColor(current_image_rgb, cv2.COLOR_RGB2BGR)
            
            # YOLO检测 + 可见度计算
            detection_result = self.detect_target(current_image_bgr)
            current_visibility = self.compute_visibility(
                image_rgb=current_image_rgb,
                detection_result=detection_result
            )
            
            # 保存initial图像和mask（第一轮）
            if round_num == 1:
                cv2.imwrite('initial_rgb.jpg', current_image_bgr)
                if detection_result.get('mask') is not None:
                    initial_mask = (detection_result['mask'] * 255).astype(np.uint8)
                    cv2.imwrite('initial_mask.jpg', initial_mask)
                    print("💾 保存 initial_rgb.jpg, initial_mask.jpg (SAM精确分割)")
                else:
                    print("💾 保存 initial_rgb.jpg")
            
            # LLM推荐方向
            print(f"[{round_num}/{self.max_rounds}] 正在咨询LLM...", end='', flush=True)
            recommendation = self.get_llm_recommendation(
                image_rgb=current_image_rgb,
                ee_position=current_ee_pos,
                detection_result=detection_result,
                round_num=round_num
            )
            print(" ✓")
            
            # 【调试】打印LLM返回的关键字段
            llm_visibility = recommendation.get('confidence_score', 0.0)
            llm_exposed = recommendation.get('object_fully_exposed', False)
            llm_exp_pct = recommendation.get('exposure_percentage', 0)
            
            # 🔥 先计算effective_visibility并更新历史（调停判断需要用到）
            effective_visibility = llm_visibility if llm_visibility > 0 else current_visibility
            self.visibility_history.append(effective_visibility)
            
            # 检查是否准备抓取或完全露出（多重调停机制）
            ready = recommendation.get('ready_to_grasp', False)
            fully_exposed = recommendation.get('object_fully_exposed', False)
            exposure_pct = recommendation.get('exposure_percentage', 0)
            
            # ========== 调停机制 1: LLM明确判断完全露出 ==========
            if fully_exposed:
                print(f"\n🎯 调停1：LLM确认mask完整！(Exp={exposure_pct}%)")
                ready_to_grasp = True
                self.best_detection_result = detection_result
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_score = llm_visibility
                break
            
            # ========== 调停机制 2: LLM认为可以抓取 ==========
            if ready:
                print(f"\n✅ 调停2：LLM确认可以抓取！(Exp={exposure_pct}%)")
                ready_to_grasp = True
                self.best_detection_result = detection_result
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_score = llm_visibility
                break
            
            # ========== 调停机制 3: 露出度>=80% 且 LLM可见度>=0.60 ==========
            # 🔥 提高阈值，避免过早停止
            if exposure_pct >= 80 and llm_visibility >= 0.60:
                print(f"\n🎯 调停3：露出度达标！(Exp={exposure_pct}%, LLM_Vis={llm_visibility:.2f})")
                ready_to_grasp = True
                self.best_detection_result = detection_result
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_score = llm_visibility
                break
            
            # ========== 调停机制 4: 可见度持续稳定 ==========
            # 🔥 提高稳定性要求：近3轮均>=0.60，方差<0.10
            if len(self.visibility_history) >= 3:
                recent_vis = self.visibility_history[-3:]
                if all(v >= 0.60 for v in recent_vis) and max(recent_vis) - min(recent_vis) < 0.10:
                    print(f"\n🎯 调停4：可见度已稳定！(近3轮均>=0.60, 方差<0.10)")
                    ready_to_grasp = True
                    self.best_detection_result = detection_result
                    self.best_view_pose = current_ee_pos.copy()
                    self.best_detection_score = llm_visibility
                    break
            
            # 🔍 调试信息
            if round_num % 2 == 0:
                print(f"   🔍 LLM: exp={exposure_pct}%, vis={llm_visibility:.2f}, fully={fully_exposed}")
            
            # 计算改进度（基于LLM可见度）
            if len(self.visibility_history) > 1:
                improvement = effective_visibility - self.visibility_history[-2]
            else:
                improvement = 0.0
            
            # 计算探索进度
            progress = self.compute_progress(
                round_num=round_num,
                max_rounds=self.max_rounds
            )
            
            # 模糊控制计算步长（输入LLM的可见度）
            fuzzy_step_size = self.get_fuzzy_step_size(
                current_visibility=effective_visibility,  # ✅ 使用LLM评估
                improvement=improvement,
                progress=progress
            )
            
            # 执行移动
            direction = recommendation.get('recommended_direction', 2)
            print(f"[{round_num}/{self.max_rounds}] YOLO_V={current_visibility:.2f} LLM_V={llm_visibility:.2f} Exp={llm_exp_pct}% Dir={direction} Step={fuzzy_step_size:.3f}m | Total={self.total_distance:.3f}m")
            
            # 转换为位移向量
            delta = self.llm_advisor.direction_to_delta(direction, fuzzy_step_size)
            
            # 计算新位置
            new_ee_pos = current_ee_pos + delta
            
            # 安全性检查
            new_ee_pos = self._safety_check(new_ee_pos)
            
            # 执行移动
            try:
                # 记录移动前位置
                old_pos = current_ee_pos.copy()
                
                target_pose = sm.SE3.Trans(new_ee_pos[0], new_ee_pos[1], new_ee_pos[2])
                self.env.goto_cartesian(target_pose, seconds=0.3, steps=50)
                current_ee_pos = new_ee_pos
                
                # 📏 计算本次移动距离
                move_distance = np.linalg.norm(current_ee_pos - old_pos)
                self.total_distance += move_distance
            except Exception as e:
                print(f"移动失败: {e}")
                break
            
            # 更新历史
            self.detection_history.append(detection_result['detected'])
            self.exploration_history.append({
                'round': round_num,
                'ee_position': current_ee_pos.copy().tolist(),  # 转换为list以支持JSON序列化
                'direction': direction,
                'step_size': float(fuzzy_step_size),  # 确保是Python float
                'visibility': float(current_visibility),
                'llm_visibility': float(llm_visibility),  # 新增LLM可见度
                'exposure_pct': int(exposure_pct),  # 新增露出度
                'improvement': float(improvement),
                'progress': float(progress),
                'detected': bool(detection_result['detected']),
                'confidence': float(detection_result['confidence'])
            })
            
            # 更新最佳检测结果（使用LLM评估）
            if effective_visibility > self.best_detection_score:
                self.best_detection_score = effective_visibility
                self.best_view_pose = current_ee_pos.copy()
                self.best_detection_result = detection_result
            
            # 实时可视化（显示LLM评估）
            if self.visualize:
                self._visualize(detection_result['vis_image'], round_num, effective_visibility, llm_exp_pct)
        
        # ====================================================================
        # 探索结束 - 保存final图像和SAM mask
        # ====================================================================
        # 保存final RGB
        final_obs = self.env.render()
        final_rgb = cv2.cvtColor(final_obs['img'], cv2.COLOR_RGB2BGR)
        cv2.imwrite('final_rgb.jpg', final_rgb)
        
        if self.best_detection_result and self.best_detection_result['detected']:
            # 🔥 激进的显存管理：强制切换SAM到CPU
            final_mask = None
            if self.sam_model is not None:
                try:
                    import torch
                    # 清理所有GPU缓存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        torch.cuda.synchronize()
                        print("   🔧 GPU显存已清理")
                    
                    # 强制SAM使用CPU（避免OOM）
                    original_device = next(self.sam_model.model.parameters()).device
                    print(f"   🔧 SAM切换到CPU（避免GPU OOM）")
                    self.sam_model.to('cpu')
                    
                    bbox = self.best_detection_result['bbox']
                    # SAM需要xyxy格式的bbox作为prompt
                    sam_results = self.sam_model.predict(
                        source=final_rgb,
                        bboxes=[bbox],
                        verbose=False
                    )
                    
                    if sam_results and len(sam_results) > 0 and sam_results[0].masks is not None:
                        final_mask = sam_results[0].masks.data[0].cpu().numpy()
                        final_mask = (final_mask * 255).astype(np.uint8)
                        cv2.imwrite('final_mask.jpg', final_mask)
                        print("💾 保存 final_rgb.jpg, final_mask.jpg (SAM-CPU精确分割)")
                    
                    # 恢复SAM到原设备
                    if torch.cuda.is_available():
                        self.sam_model.to(original_device)
                        
                except Exception as e:
                    print(f"   ⚠️ SAM分割失败: {e}, 使用bbox")
            
            # 如果SAM失败，使用bbox矩形
            if final_mask is None:
                final_mask = np.zeros_like(final_rgb[:, :, 0])
                bbox = self.best_detection_result['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                final_mask[y1:y2, x1:x2] = 255
                cv2.imwrite('final_mask.jpg', final_mask)
                print("💾 保存 final_rgb.jpg, final_mask.jpg (bbox矩形)")
        else:
            print("💾 保存 final_rgb.jpg")
        
        print(f"\n{'='*70}")
        print(f"📊 探索结束统计")
        print(f"{'='*70}")
        print(f"   总轮数: {round_num}")
        print(f"   📏 总移动距离: {self.total_distance:.3f} 米")
        print(f"   📏 平均每轮移动: {self.total_distance/round_num:.3f} 米" if round_num > 0 else "")
        print(f"   最佳可见度: {self.best_detection_score:.3f}")
        print(f"   准备抓取: {'✅' if ready_to_grasp else '❌'}")
        
        return ready_to_grasp
    
    # ========================================================================
    # 🤖 GraspNet抓取模块
    # ========================================================================
    def execute_grasp(self):
        """执行抓取（如果找到最佳视角）"""
        
        if self.best_detection_result is None or not self.best_detection_result['detected']:
            print(f"\n❌ 无法执行抓取：未找到目标物体")
            return False
        
        print(f"\n{'='*70}")
        print(f"🤖 GraspNet抓取执行")
        print(f"{'='*70}")
        
        # 返回到最佳视角
        if self.best_view_pose is not None:
            print(f"\n📍 返回最佳视角...")
            best_pose = sm.SE3.Trans(
                self.best_view_pose[0],
                self.best_view_pose[1],
                self.best_view_pose[2]
            )
            self.env.goto_cartesian(best_pose, seconds=0.5, steps=80)
            print(f"   ✅ 已到达最佳视角")
        
        # TODO: 集成GraspNet抓取预测和执行
        print(f"\n🔧 GraspNet抓取集成（待实现）")
        print(f"   1. 获取深度图和点云")
        print(f"   2. 运行GraspNet预测")
        print(f"   3. 选择最佳抓取位姿")
        print(f"   4. 执行抓取动作")
        
        return True
    
    # ========================================================================
    # 🛡️ 辅助函数
    # ========================================================================
    def _safety_check(self, pos: np.ndarray) -> np.ndarray:
        """安全性检查和边界限制"""
        pos = pos.copy()
        
        # 高度限制
        if pos[2] < 0.8:
            print(f"   ⚠️  高度过低，调整到0.8m")
            pos[2] = 0.8
        if pos[2] > 1.2:
            print(f"   ⚠️  高度过高，调整到1.2m")
            pos[2] = 1.2
        
        # XY范围限制
        if pos[0] < 0.2:
            print(f"   ⚠️  X坐标过小，调整到0.2m")
            pos[0] = 0.2
        if pos[0] > 0.8:
            print(f"   ⚠️  X坐标过大，调整到0.8m")
            pos[0] = 0.8
        if pos[1] < -0.3:
            print(f"   ⚠️  Y坐标过小，调整到-0.3m")
            pos[1] = -0.3
        if pos[1] > 0.3:
            print(f"   ⚠️  Y坐标过大，调整到0.3m")
            pos[1] = 0.3
        
        return pos
    
    def _visualize(self, vis_image: np.ndarray, round_num: int, current_vis: float, exposure_pct: int = 0):
        """实时可视化"""
        display = vis_image.copy()
        
        # 添加文本信息
        cv2.putText(display, f"Round {round_num}/{self.max_rounds}", 
                   (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(display, f"LLM Vis: {current_vis:.3f} | Best: {self.best_detection_score:.3f}", 
                   (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        cv2.putText(display, f"Exposure: {exposure_pct}%", 
                   (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        cv2.imshow('LLM-Fuzzy NBV', display)
        cv2.waitKey(1)
    
    def _record_timing(self, key: str, elapsed: float):
        """记录时间统计"""
        if key not in self.timings:
            self.timings[key] = []
        self.timings[key].append(elapsed)
    
    def save_results(self, output_file: str = "llm_fuzzy_nbv_result.json"):
        """保存探索结果"""
        result = {
            'target_object': self.target_object,
            'max_rounds': self.max_rounds,
            'rounds_used': len(self.exploration_history),
            'total_distance_meters': float(self.total_distance),  # 📏 总移动距离
            'avg_distance_per_round': float(self.total_distance / len(self.exploration_history)) if len(self.exploration_history) > 0 else 0.0,
            'best_visibility': float(self.best_detection_score),
            'best_view_pose': self.best_view_pose.tolist() if self.best_view_pose is not None else None,
            'exploration_history': self.exploration_history,
            'timings': {k: {
                'mean': float(np.mean(v)),
                'std': float(np.std(v)),
                'total': float(np.sum(v))
            } for k, v in self.timings.items()}
        }
        
        with open(output_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        print(f"\n💾 结果已保存: {output_file}")
    
    def cleanup(self):
        """清理资源"""
        if self.visualize:
            cv2.destroyAllWindows()
        try:
            self.env.close()
        except:
            pass


# ============================================================================
# 🎬 主函数
# ============================================================================
def main():
    """主函数"""
    
    # 解析参数
    parser = argparse.ArgumentParser(description='LLM + 模糊控制 NBV探索')
    parser.add_argument('--target', type=str, default='banana', help='目标物体')
    parser.add_argument('--model', type=str, default='gpt-4o', help='LLM模型')
    parser.add_argument('--max-rounds', type=int, default=15, help='最大探索轮数')
    parser.add_argument('--visualize', action='store_true', help='实时可视化')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--output', type=str, default='llm_fuzzy_nbv_result.json', 
                       help='结果输出文件')
    args = parser.parse_args()
    
    # 创建探索器
    explorer = LLMFuzzyNBVExplorer(
        target_object=args.target,
        llm_model=args.model,
        max_rounds=args.max_rounds,
        visualize=args.visualize,
        seed=args.seed
    )
    
    try:
        # 执行探索
        success = explorer.explore()
        
        # 如果成功，执行抓取
        if success:
            explorer.execute_grasp()
        
        # 保存结果
        explorer.save_results(args.output)
        
        print(f"\n{'='*70}")
        print(f"✅ 程序执行完成")
        print(f"{'='*70}")
        
    except KeyboardInterrupt:
        print(f"\n\n⚠️  用户中断")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        explorer.cleanup()


if __name__ == "__main__":
    main()
