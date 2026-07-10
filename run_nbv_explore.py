import os, sys, numpy as np, cv2
import spatialmath as sm
import torch  # 用于GPU缓存管理

# === 路径设置 ===
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

from manipulator_grasp.env.panda_rs_env import PandaRSEnv

# 🔥 导入模糊控制器（支持两个版本）
FUZZY_AVAILABLE = False
FUZZY_ERROR = None
USE_SIMPLE_FUZZY = False  # 🔧 设置为True使用简化版，False使用复杂版（当前使用激进版）

try:
    if USE_SIMPLE_FUZZY:
        # 简化版：1输入5规则（借鉴RRT*设计）
        from fuzzy_step_controller_simple import (
            FuzzyStepControllerSimple as FuzzyStepController,
            calculate_visibility, 
            calculate_improvement, 
            calculate_progress
        )
        print("✅ 简化版模糊步长控制器已加载（1输入5规则）")
    else:
        # 原版：3输入27规则
        from fuzzy_step_controller import (
            FuzzyStepController, 
            calculate_visibility, 
            calculate_improvement, 
            calculate_progress,
            calculate_direction_convergence_factor,  # 🎯 方向收敛（离散阈值）
            calculate_direction_convergence_factor_exponential,  # 🎯 方向收敛（指数衰减）
        )
        print("✅ 完整版模糊步长控制器已加载（3输入27规则 + 收敛加速）")
    
    FUZZY_AVAILABLE = True
except ImportError as e:
    FUZZY_ERROR = str(e)
    print(f"⚠️ 模糊控制器导入失败: {e}")
    if "skfuzzy" in str(e) or "scikit-fuzzy" in str(e):
        print(f"   💡 请安装: pip install scikit-fuzzy")
    else:
        print(f"   💡 请检查 fuzzy_step_controller_simple.py 文件是否存在")
except Exception as e:
    FUZZY_ERROR = str(e)
    print(f"⚠️ 模糊控制器加载异常: {e}")


# ==================== NBV探索器 ====================
class NBVExplorer:
    """
    NBV探索器 - 纯探索，不执行抓取
    目的：找到能最清楚看到目标的观测位置
    """
    
    def __init__(self, env, target_class="banana", use_sam=True):
        self.env = env
        self.target_class = target_class
        self.use_sam = use_sam  # 是否使用SAM进行精确分割
        
        # 搜索参数
        self.step_sizes = [0.05]  # 移动步长（米）
        self.z_offsets = [0.05]   # 垂直偏移（米）
        self.visibility_threshold = 6000  # 检测框面积阈值（像素²）🔥 提高阈值，只有面积>6000才算高可见度
        
        # 搜索状态
        self.history_poses = []
        self.history_scores = []  # 记录每次检测的score
        self.best_score = 0.0
        self.best_pose = None
        self.best_detection = None
        self.best_img = None  # 🖼️ 新增：保存全局最佳位置的图像
        self.best_mask = None  # 🖼️ 新增：保存全局最佳位置的mask
        self.round_start_pose = None  # ✅ 新增：记录每轮的起始位置（用于计算运动代价）
        
        # 预加载YOLO模型（避免重复初始化）
        print(f"✅ NBV探索器初始化")
        print(f"   目标物体: {target_class}")
        print(f"   可见性阈值: {self.visibility_threshold}像素²")
        print(f"   🤖 预加载YOLO模型...")
        from ultralytics import YOLO
        self.yolo_model = YOLO('yolov8l-worldv2.pt')
        self.yolo_model.set_classes([target_class])
        print(f"   ✅ YOLO模型已加载")
        
        if use_sam:
            print(f"   💡 将使用YOLO+SAM组合获取精确mask")
        else:
            print(f"   ⚠️  SAM已禁用，将使用bbox面积（节省GPU内存）")
    # ==================== 8方向试探搜索 ====================
    
    def explore_8_directions(
        self, 
        target_estimate, 
        initial_height=1.0,
        step_size=0.08,
        max_rounds=12,  # 最大轮数上限
        min_rounds=3,   # 最小轮数下限（保证充分探索）
        patience=3,     # Patience：连续N轮无显著改进则停止
        rel_tol=0.01,   # 相对改进阈值：1%（improvement/best_score < 1%视为无改进）
        use_fuzzy=True, # 是否使用模糊控制器动态调整步长
        fixed_step_size=None,  # 固定步长（米），如果设置则忽略use_fuzzy
        use_direction_convergence=True,  # 是否启用方向收敛（Score梯度机制）
        use_exponential_decay=False,  # 是否使用指数衰减（True=平滑惩罚，False=离散阈值）
        direction_convergence_aggressive=False,  # 方向收敛激进模式（仅use_exponential_decay=False时有效）
        direction_convergence_k=2.0,  # 指数衰减系数（仅use_exponential_decay=True时有效，k越大惩罚越严）
        min_step_threshold=0.03,  # 最小步长阈值（米），小于此值则跳过该方向
        num_directions=11,      # 探索方向数量（8/11可选，启用收敛加速时可减少）
        skip_initial_move=False,
        true_initial_img=None,
        true_initial_mask=None
    ):
        """
        8方向试探搜索 - 模糊控制自适应步长 + Early Stopping
        
        策略：
        1. 移动到初始位置（目标上方）
        2. 每轮：遍历11个方向（1个中心点 + 8个XY + 2个Z）
        3. 每个方向都实际移动+检测+计算score
        4. 选择最佳方向，移动过去
        5. 🧠 模糊控制：根据可见度、改进趋势、探索进度动态调整步长
        6. 🔥 Early Stopping: 连续patience轮相对改进<rel_tol则停止
        
        停止条件（科学的多准则停止策略）：
        - ✅ 最小轮数约束：至少探索min_rounds轮
        - ✅ Patience机制：连续patience轮相对改进<rel_tol%
        - ✅ 最大轮数限制：达到max_rounds上限
        - ✅ 步长自适应：模糊控制器自动调整（0.5×-1.6×基准步长，温和模式）
        
        Args:
            target_estimate: 目标位置估计[x,y,z]
            initial_height: 初始观测高度
            step_size: 基准步长（米）
            max_rounds: 最大轮数上限（默认12）
            min_rounds: 最小轮数下限（默认3，保证充分探索）
            patience: 容忍连续无显著改进的轮数（默认3）
            rel_tol: 相对改进阈值（默认0.01即1%，常用值：0.01-0.05）
            skip_initial_move: 跳过初始移动
            true_initial_img: 真正的初始图像（移动前拍摄）
            true_initial_mask: 真正的初始mask
        
        Returns:
            探索结果字典
        
        参考文献：
        - Early Stopping: Prechelt (1998) "Early Stopping - But When?"
        - NBV: Daudelin & Campbell (2017) "An Adaptable, Probabilistic NBV Planner"
        """
        print("\n" + "="*70)
        print("🚀 NBV探索 - 模糊控制自适应步长 + Early Stopping")
        print("="*70)
        print(f"   目标: {self.target_class}")
        print(f"   基准步长: {step_size*100:.1f}cm (XY), Z=±7.0cm")
        print(f"   轮数范围: {min_rounds}-{max_rounds}轮（最少-最多）")
        print(f"   🔥 Patience: {patience}轮（连续无显著改进则停止）")
        print(f"   🔥 相对改进阈值: {rel_tol*100:.1f}% (改进率<此值视为无改进)")
        print(f"   探索方向: 11个/轮（1中心 + 8XY + 2Z）")
        print(f"   Score权重: √面积×5 + 置信度×300 - 运动×200")
        print(f"   🧠 步长策略: 模糊控制自动调整（0.5×-1.6×基准，温和模式）")
        
        # 步骤1：获取初始位置
        if skip_initial_move:
            print(f"\n🔧 步骤1：使用当前位置作为起点（跳过移动）...")
            current_pose = self._get_current_pose()
            print(f"   当前位置: [{current_pose[0]:+.3f}, {current_pose[1]:+.3f}, {current_pose[2]:+.3f}]")
        else:
            print(f"\n🔧 步骤1：移动到初始观测位置...")
            current_pose = self._move_to_initial_observation(target_estimate, initial_height)
        
        # 初始检测
        print(f"\n🔧 步骤2：初始位置检测...")
        initial_detection = self._detect_target()
        
        # 💾 使用真正的初始图像（如果提供）或当前图像
        if true_initial_img is not None:
            print(f"   ✅ 使用预先拍摄的初始图像（移动前）")
            initial_img = true_initial_img.copy()
            initial_mask = true_initial_mask.copy() if true_initial_mask is not None else None
        else:
            print(f"   ⚠️  使用当前位置图像作为初始图像")
            camera_data = self.env.render()
            initial_img = camera_data['img'].copy()  # RGB
            initial_mask = initial_detection.get('mask', None)
            if initial_mask is not None:
                initial_mask = initial_mask.copy()
        
        if initial_detection['found']:
            # 计算初始运动距离（用于score计算）
            self.round_start_pose = current_pose.copy()
            
            # 计算初始score并显示详细分解
            self.best_score = self._calculate_score(
                initial_detection, 
                current_pose, 
                target_estimate,
                verbose=True  # ✅ 启用详细输出
            )
            self.best_pose = current_pose.copy()
            self.best_detection = initial_detection
            # 🖼️ 保存初始最佳图像
            self.best_img = initial_img.copy()
            self.best_mask = initial_mask.copy() if initial_mask is not None else None
            
            print(f"\n   ✅ 初始检测结果:")
            print(f"      置信度: {initial_detection['confidence']:.3f}")
            print(f"      面积: {initial_detection['area']:.0f} 像素²")
            print(f"      类型: {initial_detection.get('area_type', 'unknown')}")
            print(f"\n   📊 初始baseline score: {self.best_score:.1f} (作为后续改进的基准)")
        else:
            self.best_score = -999.0
            self.best_pose = current_pose.copy()
            self.round_start_pose = current_pose.copy()
            print(f"   ⚠️  初始位置未检测到目标")
            print(f"   📊 初始score: {self.best_score:.1f} (惩罚值)")
        
        self.history_poses.append(current_pose.copy())
        self.history_scores.append(self.best_score)
        
        # ✅ 新增：记录每轮的最佳score（用于显示迭代过程）
        round_best_scores = [self.best_score]  # 初始score
        
        # 🔥 模糊控制器初始化
        if use_fuzzy and FUZZY_AVAILABLE:
            fuzzy_controller = FuzzyStepController()
        elif use_fuzzy:
            print(f"⚠️ 模糊控制器不可用: {FUZZY_ERROR}")
            print(f"   将使用固定步长")
            use_fuzzy = False
        
        # 🎯 方向收敛：保存上一轮各方向的结果
        last_round_results = []  # 用于方向级别的收敛
        
        # 🚀 累计跳过方向集合（跨轮次）：一旦跳过，永久排除
        permanently_skipped_directions = set()  # 存储方向名称，如'XY-0°', 'XY-45°'等
        
        # ========== 2. 开始迭代优化 ==========
        score_history = []  # 记录每轮最终的score
        
        # 🧠 模糊控制自适应步长策略
        if not (use_fuzzy and FUZZY_AVAILABLE):
            error_msg = "模糊控制器不可用！\n"
            if FUZZY_ERROR:
                error_msg += f"\n导入错误: {FUZZY_ERROR}\n"
            error_msg += "\n请确保:\n"
            error_msg += "1. 已安装 scikit-fuzzy:\n"
            error_msg += "   conda activate mujoco_graspnet\n"
            error_msg += "   pip install scikit-fuzzy\n"
            error_msg += "2. fuzzy_step_controller.py 文件存在于当前目录\n"
            error_msg += "3. use_fuzzy=True (当前配置)\n"
            raise RuntimeError(error_msg)
        
        # 🧠 初始化模糊控制器
        print(f"\n🧠 步长控制策略: 模糊控制（Fuzzy Logic）")
        print(f"   基准步长: {step_size*100:.1f}cm")
        print(f"   动态范围: {step_size*0.5*100:.1f}cm - {step_size*1.6*100:.1f}cm（0.5×-1.6×基准，温和模式）")
        print(f"   输入变量: 目标可见度 + 改进趋势 + 探索进度")
        print(f"   输出: 步长调整因子（0.5-1.6）")
        
        fuzzy_controller = FuzzyStepController()
        print(f"   ✅ 模糊控制器初始化成功")
        
        # 🔥 Early Stopping状态跟踪
        patience_counter = 0           # 当前连续无显著改进次数
        global_best_score = self.best_score  # 全局最佳score（用于相对改进计算）
        score_history = [self.best_score]  # 用于模糊控制器计算改进趋势
        
        print(f"\n🎯 Early Stopping机制:")
        print(f"   相对改进定义: Δscore/best_score ≥ {rel_tol*100:.1f}%")
        print(f"   Patience阈值: {patience}轮")
        print(f"   轮数范围: {min_rounds}-{max_rounds}")
        
        # 主搜索循环（迭代优化）
        for round_idx in range(max_rounds):
            # 🧠 动态计算本轮步长（模糊控制）
            visibility = calculate_visibility(self.best_detection)
            improvement = calculate_improvement(
                self.best_score, 
                score_history[:-1] if len(score_history) > 1 else [], 
                window=3
            )
            progress = calculate_progress(round_idx + 1, max_rounds)
            
            # 调用模糊控制器
            step_factor = fuzzy_controller.compute_step_factor(
                visibility, improvement, progress, verbose=(round_idx == 0)
            )
            
            # 计算实际步长
            current_step = step_size * step_factor
            phase_name = f"模糊({step_factor:.2f}×)"
            
            # 🔥 打印模糊控制器的计算详情
            if round_idx == 0:
                print(f"\n🧠 模糊控制器详细输出（第{round_idx+1}轮）:")
                print(f"   输入 → 可见度={visibility:.2f}, 改进={improvement:+.2f}, 进度={progress:.2f}")
                print(f"   输出 → 步长因子={step_factor:.2f}")
                print(f"   计算 → {step_size*100:.1f}cm × {step_factor:.2f} = {current_step*100:.1f}cm")
            else:
                print(f"\n🧠 第{round_idx+1}轮步长: {current_step*100:.1f}cm (因子={step_factor:.2f}×, 可见度={visibility:.2f}, 改进={improvement:+.2f})")
            
            # 定义本轮探索方向
            directions = []
            xy_step = current_step
            z_step = 0.07
            
            # 0. 中心点
            directions.append((0.0, 0.0, 0.0, "中心点"))
            
            # 1. XY平面8个方向
            for i in range(8):
                angle = i * np.pi / 4
                dx = np.cos(angle) * xy_step
                dy = np.sin(angle) * xy_step
                dz = 0.0
                directions.append((dx, dy, dz, f"XY-{i*45}°"))
            
            # 2. Z方向探索（可选，根据num_directions参数）
            if num_directions >= 11:
                directions.append((0.0, 0.0, +z_step, f"Z+{z_step*100:.0f}cm"))
                directions.append((0.0, 0.0, -z_step, f"Z-{z_step*100:.0f}cm"))
            elif num_directions == 10:
                # 只添加一个Z方向（向上）
                directions.append((0.0, 0.0, +z_step, f"Z+{z_step*100:.0f}cm"))
            # else: num_directions <= 9，不添加Z方向
            
            print(f"\n{'─'*70}")
            print(f"📍 第 {round_idx+1}/{max_rounds} 轮探索（{phase_name}）")
            print(f"{'─'*70}")
            if round_idx == 0:
                print(f"   起始位置: [{current_pose[0]:+.3f}, {current_pose[1]:+.3f}, {current_pose[2]:+.3f}]")
            else:
                print(f"   起点（上轮最佳位置）: [{current_pose[0]:+.3f}, {current_pose[1]:+.3f}, {current_pose[2]:+.3f}]")
            print(f"   当前全局最佳score: {self.best_score:.1f}")
            print(f"   📏 实时步长: XY={xy_step*100:.1f}cm, Z=±{z_step*100:.1f}cm")
            print(f"   探索策略: {phase_name}阶段")
            
            # 🚀 显示累计跳过的方向（渐进式筛选）
            if use_direction_convergence and len(permanently_skipped_directions) > 0:
                print(f"   🚀 已永久排除: {len(permanently_skipped_directions)}个方向 {sorted(permanently_skipped_directions)}")
                print(f"      本轮实际探索: {len(directions) - len(permanently_skipped_directions)}个方向")
            
            # ✅ 记录本轮起始位置（用于计算运动代价）
            self.round_start_pose = current_pose.copy()
            
            # 🚀 记录本轮开始前的累计跳过数量（用于统计）
            num_permanently_skipped_before_round = len(permanently_skipped_directions)
            
            # 试探所有方向（8个XY + 2个Z = 10个）
            round_results = []
            skipped_directions = []  # 🚀 记录本轮新跳过的方向
            
            for dir_idx, (dx, dy, dz, direction_name) in enumerate(directions):
                # 🚀 渐进式筛选：检查是否已被永久跳过
                if use_direction_convergence and direction_name in permanently_skipped_directions:
                    # 该方向在之前某轮已被判定无效，直接跳过
                    continue
                
                # 🎯 方向收敛：计算该方向的Score梯度收敛因子β
                direction_beta = 1.0
                if use_direction_convergence and round_idx > 0:
                    if use_exponential_decay:
                        # 指数衰减版本：β = e^(-k · |improvement_rate|)
                        direction_beta = calculate_direction_convergence_factor_exponential(
                            direction_name,
                            last_round_results,
                            self.best_score,
                            k=direction_convergence_k
                        )
                    else:
                        # 离散阈值版本：根据improvement_rate区间返回固定值
                        direction_beta = calculate_direction_convergence_factor(
                            direction_name,
                            last_round_results,
                            self.best_score,
                            aggressive=direction_convergence_aggressive
                        )
                
                # 计算调整后的步长
                original_step = np.sqrt(dx**2 + dy**2 + dz**2)
                adjusted_step_length = original_step * direction_beta
                
                # 🎯 关键检查：如果调整后步长太小，跳过该方向
                if use_direction_convergence and adjusted_step_length < min_step_threshold:
                    skip_reason = f"步长{adjusted_step_length*100:.1f}cm < 阈值{min_step_threshold*100:.1f}cm"
                    skipped_directions.append({
                        'name': direction_name,
                        'beta': direction_beta,
                        'original_step': original_step,
                        'adjusted_step': adjusted_step_length,
                        'reason': skip_reason
                    })
                    
                    # 🚀 添加到永久跳过集合（后续轮次不再考虑）
                    permanently_skipped_directions.add(direction_name)
                    
                    print(f"\n   ⏭️  方向 {dir_idx+1}/{len(directions)} ({direction_name}): 🎯跳过并永久排除 - {skip_reason} (β={direction_beta:.2f})")
                    continue
                
                # 应用方向收敛因子调整步长
                if use_direction_convergence and direction_beta < 1.0:
                    dx = dx * direction_beta
                    dy = dy * direction_beta
                    dz = dz * direction_beta
                    conv_info = f" (🎯β={direction_beta:.2f}, 步长{adjusted_step_length*100:.1f}cm)"
                else:
                    conv_info = ""
                
                print(f"\n   🔍 试探方向 {dir_idx+1}/{len(directions)} ({direction_name}): dx={dx:+.3f}, dy={dy:+.3f}, dz={dz:+.3f}{conv_info}")
                
                # 计算新位置（改变XYZ）
                new_pos = current_pose[:3].copy()
                new_pos[0] += dx
                new_pos[1] += dy
                new_pos[2] += dz  # ✅ 允许Z方向变化
                
                # 安全检查
                if not self._is_safe(new_pos):
                    print(f"      ❌ 位置不安全，跳过")
                    continue
                
                # ✅ 保持初始姿态不变（不重新计算朝向）
                new_quat = current_pose[3:7].copy()  # 复用当前姿态
                new_pose = np.concatenate([new_pos, new_quat])
                
                # 实际移动到新位置
                try:
                    self._move_to(new_pose, verbose=False)
                except Exception as e:
                    print(f"      ❌ 移动失败: {e}")
                    continue
                
                # 检测目标
                detection = self._detect_target()
                
                # ✅ 获取移动后的实际位姿（而非目标位姿）
                actual_pose = self._get_current_pose()
                
                # 🖼️ 获取当前图像（用于后续保存最佳位置）
                current_camera_data = self.env.render()
                current_img = current_camera_data['img'].copy()  # RGB
                current_mask = detection.get('mask', None)
                if current_mask is not None:
                    current_mask = current_mask.copy()
                
                if detection['found']:
                    # 计算score（使用实际位姿）
                    score = self._calculate_score(detection, actual_pose, target_estimate)
                    improvement = score - self.best_score
                    
                    print(f"      ✅ 检测成功: conf={detection['confidence']:.3f}, area={detection['area']:.1f}")
                    print(f"      📊 Score: {score:.1f} (改进: {improvement:+.1f})")
                    
                    round_results.append({
                        'direction': direction_name,  # ✅ 使用方向名称
                        'pose': actual_pose.copy(),  # 使用实际位姿
                        'detection': detection,
                        'score': score,
                        'improvement': improvement,
                        'img': current_img,  # 🖼️ 保存图像
                        'mask': current_mask  # 🖼️ 保存mask
                    })
                    
                    # 记录历史
                    self.history_poses.append(actual_pose.copy())
                    self.history_scores.append(score)
                else:
                    print(f"      ❌ 未检测到目标")
            
            # 分析本轮结果
            if len(round_results) == 0:
                print(f"\n   ⚠️  本轮没有有效检测，停止探索")
                break
            
            # 选择最佳方向
            best_result = max(round_results, key=lambda x: x['score'])
            improvement = best_result['improvement']
            
            # 计算本轮探索情况
            num_actually_checked = len(directions) - num_permanently_skipped_before_round
            
            print(f"\n   📊 本轮统计:")
            print(f"      候选方向: {len(directions)}个")
            if use_direction_convergence and num_permanently_skipped_before_round > 0:
                print(f"      之前已排除: {num_permanently_skipped_before_round}个 (直接跳过)")
                print(f"      实际遍历: {num_actually_checked}个")
            else:
                print(f"      实际遍历: {num_actually_checked}个")
            print(f"      本轮新排除: {len(skipped_directions)}个")
            print(f"      有效检测: {len(round_results)}个")
            print(f"      累计已排除: {len(permanently_skipped_directions)}个 (后续不再考虑)")
            
            # 🎯 显示本轮新跳过的方向详情
            if use_direction_convergence and len(skipped_directions) > 0:
                print(f"   🎯 本轮新排除方向（后续不再考虑）:")
                for skip in skipped_directions:
                    print(f"      ⏭️  {skip['name']}: β={skip['beta']:.2f}, "
                          f"步长{skip['original_step']*100:.1f}cm→{skip['adjusted_step']*100:.1f}cm")
            
            print(f"   📊 最佳方向: {best_result['direction']}")
            print(f"   📊 最佳Score: {best_result['score']:.1f} (改进: {improvement:+.1f})")
            
            # ❌ 容错机制已暂时关闭（与自适应步长冲突）
            # # ✅ 容错机制：如果最佳点是中心点（没移动），尝试从次优点探索
            # # 判断最佳方向是否就是中心点（移动距离<1cm）
            # is_center_best = np.linalg.norm(best_result['pose'][:3] - current_pose[:3]) < 0.01
            # 
            # # 触发条件：最佳点是中心点 且 至少有其他方向可尝试
            # if is_center_best and len(round_results) >= 2:
            #     print(f"   ℹ️  最佳点是中心点，improvement={improvement:+.1f}")
            #     print(f"\n   🔄 检测到最佳点是中心点（容错机制）")
            #     # 找到次优点
            #     sorted_results = sorted(round_results, key=lambda x: x['score'], reverse=True)
            #     second_best = sorted_results[1]  # 次优点
            #     
            #     print(f"      尝试从次优点探索: {second_best['direction']}")
            #     print(f"      次优score: {second_best['score']:.1f}")
            #     
            #     # 移动到次优点
            #     self._move_to(second_best['pose'], verbose=False)
            #     temp_pose = self._get_current_pose()
            #     
            #     # 从次优点再探索一轮
            #     print(f"      从次优点遍历10个方向...")
            #     alternative_results = []
            #     for dir_idx, (dx, dy, dz, direction_name) in enumerate(directions):
            #         test_pos = temp_pose[:3] + np.array([dx, dy, dz])
            #         
            #         if not self._is_safe(test_pos):
            #             continue
            #         
            #         try:
            #             self._move_to_position(test_pos, num_steps=50)
            #         except Exception:
            #             continue
            #         
            #         detection = self._detect_target()
            #         if detection['found']:
            #             actual_pose = self._get_current_pose()
            #             score = self._calculate_score(detection, actual_pose, target_estimate)
            #             alternative_results.append({
            #                 'direction': direction_name,
            #                 'pose': actual_pose.copy(),
            #                 'detection': detection,
            #                 'score': score,
            #                 'improvement': score - self.best_score
            #             })
            #     
            #     # 比较结果
            #     if len(alternative_results) > 0:
            #         alt_best = max(alternative_results, key=lambda x: x['score'])
            #         if alt_best['score'] > best_result['score']:
            #             print(f"      ✅ 从次优点找到更好位置！score: {alt_best['score']:.1f} > {best_result['score']:.1f}")
            #             best_result = alt_best
            #             improvement = alt_best['improvement']
            #         else:
            #             print(f"      📍 次优点探索无更好结果，保持中心点")
            #             # 移回中心点
            #             self._move_to(best_result['pose'], verbose=False)
            #     else:
            #         print(f"      ⚠️ 次优点探索失败，保持中心点")
            #         self._move_to(best_result['pose'], verbose=False)
            
            # 🔥 Early Stopping with Patience机制
            # ========================================
            # 计算相对改进率: (当前score - 全局最佳) / |全局最佳|
            if abs(global_best_score) > 1e-6:  # 避免除零
                rel_improvement = (best_result['score'] - global_best_score) / abs(global_best_score)
            else:
                rel_improvement = 1.0 if best_result['score'] > 0 else 0.0
            
            # 判断是否有显著改进
            has_significant_improvement = (rel_improvement >= rel_tol)
            
            if has_significant_improvement:
                # ✅ 有显著改进：重置patience计数器
                patience_counter = 0
                global_best_score = best_result['score']  # 更新全局最佳
                print(f"   ✅ 显著改进: {rel_improvement*100:.2f}% (>{rel_tol*100:.1f}%)")
                print(f"      全局最佳score更新: {global_best_score:.1f}")
            else:
                # ⚠️ 无显著改进：patience计数器+1
                patience_counter += 1
                print(f"   ⚠️  改进不显著: {rel_improvement*100:.2f}% (<{rel_tol*100:.1f}%)")
                print(f"      Patience计数: {patience_counter}/{patience}")
            
            # ========================================
            # 🛑 停止条件检查
            # ========================================
            
            # 条件1：最小轮数约束（保证充分探索）
            if round_idx + 1 < min_rounds:
                print(f"   ℹ️  未达到最小轮数 ({round_idx+1}/{min_rounds})，继续探索...")
            
            # 条件2：Patience触发（核心停止机制）
            elif patience_counter >= patience:
                # 🛑 模糊控制已自动调整步长，Patience触发 → 停止探索
                print(f"\n   🛑 Early Stopping触发！")
                print(f"      停止原因: {phase_name}连续{patience_counter}轮相对改进<{rel_tol*100:.1f}%")
                print(f"      当前轮数: {round_idx+1}/{max_rounds}")
                print(f"      全局最佳score: {global_best_score:.1f}")
                print(f"      💡 模糊控制器已自动将步长调整至最优，探索收敛")
                print(f"      ✅ 停止迭代")
                
                # 移动到最佳位置
                if improvement > 0:
                    print(f"      📍 移动到最终最佳位置...")
                    self._move_to(best_result['pose'], verbose=False)
                    current_pose = best_result['pose'].copy()
                    self.best_score = best_result['score']
                    self.best_pose = current_pose.copy()
                    self.best_detection = best_result['detection']
                    # 🖼️ 保存最终最佳图像
                    self.best_img = best_result['img'].copy()
                    self.best_mask = best_result['mask'].copy() if best_result['mask'] is not None else None
                
                break  # 停止搜索
            
            # ✅ 移动到最佳位置，作为下一轮的起点（正常情况）
            print(f"\n   🎯 移动到本轮最佳位置...")
            print(f"      目标位置: [{best_result['pose'][0]:+.3f}, {best_result['pose'][1]:+.3f}, {best_result['pose'][2]:+.3f}]")
            print(f"      本轮最佳score: {best_result['score']:.1f}")
            
            self._move_to(best_result['pose'], verbose=False)
            
            # ✅ 关键：获取实际到达位置，作为下一轮的起点
            current_pose = self._get_current_pose()
            print(f"      ✅ 实际到达: [{current_pose[0]:+.3f}, {current_pose[1]:+.3f}, {current_pose[2]:+.3f}]")
            print(f"      📏 本轮使用步长: XY={xy_step*100:.1f}cm, Z=±{z_step*100:.1f}cm ({phase_name})")
            print(f"      👉 下一轮将从此位置继续探索")
            
            # 🎯 关键修复：只在score真正提高时才更新全局最佳
            if best_result['score'] > self.best_score:
                print(f"      🏆 发现新的全局最佳！{self.best_score:.1f} → {best_result['score']:.1f} (提升{best_result['score']-self.best_score:.1f})")
                self.best_score = best_result['score']
                self.best_pose = current_pose.copy()  # 使用实际位置
                self.best_detection = best_result['detection']
                # 🖼️ 保存全局最佳图像
                self.best_img = best_result['img'].copy()
                self.best_mask = best_result['mask'].copy() if best_result['mask'] is not None else None
            else:
                print(f"      ⚠️  本轮最佳{best_result['score']:.1f} < 全局最佳{self.best_score:.1f}，不更新")
                # 只更新位置，不更新score和图像
                self.best_pose = current_pose.copy()
            
            # ✅ 记录本轮最终最佳score（用于显示迭代过程和模糊控制）
            round_best_scores.append(self.best_score)
            score_history.append(self.best_score)
            
            # 🎯 保存本轮结果供下一轮方向收敛使用
            if use_direction_convergence:
                last_round_results = round_results.copy()
        
        # 🎯 探索结束：确保移动到全局最佳位置（停止帧）
        print(f"\n🎯 探索循环结束，确保机械臂位于全局最佳位置...")
        current_pos = self._get_current_pose()
        best_pos_distance = np.linalg.norm(current_pos[:3] - self.best_pose[:3])
        
        if best_pos_distance > 0.01:  # 如果距离全局最佳位置>1cm
            print(f"   当前位置: [{current_pos[0]:+.3f}, {current_pos[1]:+.3f}, {current_pos[2]:+.3f}]")
            print(f"   全局最佳位置: [{self.best_pose[0]:+.3f}, {self.best_pose[1]:+.3f}, {self.best_pose[2]:+.3f}]")
            print(f"   距离: {best_pos_distance*100:.1f}cm，需要移动")
            print(f"   🚀 移动到全局最佳位置（score={self.best_score:.1f}）...")
            self._move_to(self.best_pose, verbose=False)
            final_current_pose = self._get_current_pose()
            print(f"   ✅ 已到达全局最佳位置: [{final_current_pose[0]:+.3f}, {final_current_pose[1]:+.3f}, {final_current_pose[2]:+.3f}]")
        else:
            print(f"   ✅ 当前已在全局最佳位置（距离{best_pos_distance*100:.1f}cm）")
        
        # 💾 保存最终图像和mask（全局最佳位置）
        print(f"\n📸 保存最终状态（全局最佳位置）...")
        
        # ✅ 关闭检测窗口
        cv2.destroyWindow('NBV Detection')
        cv2.waitKey(1)
        
        # 🎯 使用历史保存的全局最佳图像（而不是重新渲染）
        final_img = self.best_img.copy() if self.best_img is not None else None
        final_mask = self.best_mask.copy() if self.best_mask is not None else None
        
        if final_img is None:
            # 如果没有保存的图像，才重新渲染
            print(f"   ⚠️  未找到历史最佳图像，重新渲染...")
            final_camera_data = self.env.render()
            final_img = final_camera_data['img'].copy()
            if self.best_detection and self.best_detection.get('mask') is not None:
                final_mask = self.best_detection['mask'].copy()
        
        # 检查best_detection是否有效
        if self.best_detection and isinstance(self.best_detection, dict):
            print(f"   ✅ 使用历史全局最佳图像（score={self.best_score:.1f}, conf={self.best_detection['confidence']:.3f}, area={self.best_detection['area']:.0f}）")
        else:
            print(f"   ⚠️  未找到有效检测结果（score={self.best_score:.1f}）")
        
        # 总结（迭代优化结果）
        print(f"\n" + "="*70)
        print(f"🎯 NBV探索完成 (Early Stopping)")
        print(f"="*70)
        print(f"   实际执行轮数: {round_idx+1} (范围: {min_rounds}-{max_rounds})")
        print(f"   停止原因: ", end="")
        if round_idx + 1 >= max_rounds:
            print(f"达到最大轮数限制")
        elif patience_counter >= patience:
            print(f"连续{patience}轮相对改进<{rel_tol*100:.1f}%（模糊控制已收敛）")
        else:
            print(f"正常完成探索")
        print(f"   最终Patience计数: {patience_counter}/{patience}")
        print(f"   最终步长因子: {step_factor:.2f}× (实际步长: {current_step*100:.1f}cm)")
        print(f"   🏆 全局最佳score: {self.best_score:.1f}")
        print(f"   🎯 停止帧位置: [{self.best_pose[0]:+.3f}, {self.best_pose[1]:+.3f}, {self.best_pose[2]:+.3f}]")
        print(f"   ✅ 机械臂已停在全局最佳观测位置（停止帧）")
        
        if self.best_detection and isinstance(self.best_detection, dict) and self.best_detection.get('found', False):
            print(f"   最终最佳检测: conf={self.best_detection['confidence']:.3f}, area={self.best_detection['area']:.1f}")
            
            # ✅ 打印最终得分明细（面积、置信度、运动代价的详细分解）
            print(f"\n   📊 最终得分明细（v7优化权重：面积50% + 置信度30% + 运动20%）:")
            
            # 计算各部分得分（新公式）
            visibility_raw = np.sqrt(self.best_detection.get('area', 0)) if self.best_detection.get('area', 0) > 0 else 0
            visibility_score = visibility_raw * 5.0
            confidence_score = self.best_detection.get('confidence', 0) * 300.0
            
            # 运动代价
            if self.round_start_pose is not None:
                movement = np.linalg.norm(self.best_pose[:3] - self.round_start_pose[:3])
            else:
                movement = 0.0
            movement_score = -movement * 200.0
            
            # 计算实际占比
            total_abs = abs(visibility_score) + abs(confidence_score) + abs(movement_score) if self.best_score != 0 else 1
            
            area_pct = (abs(visibility_score) / total_abs * 100) if total_abs > 0 else 0
            conf_pct = (abs(confidence_score) / total_abs * 100) if total_abs > 0 else 0
            move_pct = (abs(movement_score) / total_abs * 100) if total_abs > 0 else 0
            
            print(f"      ┌─────────────────────────────────┐")
            print(f"      │ 面积得分:   {visibility_score:7.1f} 分 (~{area_pct:.0f}%)  │")
            print(f"      │   └─ 原始面积: {self.best_detection.get('area', 0):.0f} 像素²  │")
            print(f"      │   └─ √面积×5: {visibility_raw:.1f}×5.0       │")
            print(f"      │                                 │")
            print(f"      │ 置信度得分: {confidence_score:7.1f} 分 (~{conf_pct:.0f}%)  │")
            print(f"      │   └─ YOLO置信度: {self.best_detection.get('confidence', 0):.3f}     │")
            print(f"      │   └─ conf×300: {self.best_detection.get('confidence', 0)*100:.1f}×3.0      │")
            print(f"      │                                 │")
            print(f"      │ 运动代价:   {movement_score:7.1f} 分 (~{move_pct:.0f}%)  │")
            print(f"      │   └─ 移动距离: {movement:.3f} m          │")
            print(f"      │   └─ -dist×200: {movement:.3f}×200      │")
            print(f"      │                                 │")
            print(f"      │ 总分: {self.best_score:7.1f} 分                │")
            print(f"      └─────────────────────────────────┘")
        
        # 显示迭代历史（标识全局最佳）
        if len(round_best_scores) > 0:
            print(f"\n   📈 迭代优化历史（每轮最佳score）:")
            # 找到全局最佳轮次
            max_score = max(round_best_scores)
            max_score_idx = round_best_scores.index(max_score)
            
            for i, score in enumerate(round_best_scores):
                if i == 0:
                    print(f"      初始位置: {score:.1f}")
                else:
                    improvement = score - round_best_scores[i-1]
                    marker = "🔺" if improvement > 0 else "▫️"
                    # 🏆 标识全局最佳轮次
                    best_marker = " 🏆 [全局最佳/停止帧]" if i == max_score_idx else ""
                    print(f"      {marker} 第{i}轮: {score:.1f} (改进{improvement:+.1f}){best_marker}")
        
        # 🖼️ 显示最终结果（等待用户按q键退出）
        print(f"\n{'='*70}")
        print(f"🖼️  显示全局最佳观测结果")
        print(f"{'='*70}")
        print(f"   💡 窗口操作:")
        print(f"      - 按 'q' 键: 退出窗口并继续")
        print(f"   🎯 当前显示: 全局最佳位置的观测结果（score={self.best_score:.1f}）")
        
        # 准备显示图像
        display_img = final_img.copy()  # RGB
        
        # 如果有mask，叠加显示
        if final_mask is not None:
            # 创建彩色mask覆盖层
            mask_overlay = np.zeros_like(display_img)
            mask_overlay[final_mask > 0] = [0, 255, 0]  # 绿色
            # 半透明叠加
            display_img = cv2.addWeighted(display_img, 0.7, mask_overlay, 0.3, 0)
            
            # 添加文字信息
            if self.best_detection and isinstance(self.best_detection, dict):
                bbox = self.best_detection.get('bbox', None)
                if bbox is not None:
                    x1, y1, x2, y2 = map(int, bbox)
                    cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    # 显示置信度和面积
                    conf = self.best_detection.get('confidence', 0)
                    text = f"{self.target_class}: {conf:.2f}"
                    cv2.putText(display_img, text, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 添加标题信息
        title_text = f"Best View (Score: {self.best_score:.1f})"
        cv2.putText(display_img, title_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        
        # 转换为BGR显示
        display_img_bgr = cv2.cvtColor(display_img, cv2.COLOR_RGB2BGR)
        
        # 🔥 立即保存文件（在显示窗口之前），防止用户Ctrl+C导致不保存
        print(f"\n💾 保存最佳观测结果...")
        cv2.imwrite('nbv_final_rgb.jpg', display_img_bgr)
        print(f"   ✅ 最佳RGB: nbv_final_rgb.jpg")
        
        if final_mask is not None:
            # 有SAM mask，直接保存
            final_mask_vis = (final_mask * 255).astype(np.uint8)
            cv2.imwrite('nbv_final_mask.jpg', final_mask_vis)
            # 检查是CPU还是GPU模式
            area_type = self.best_detection.get('area_type', 'sam_mask')
            if 'cpu' in area_type:
                print(f"   ✅ 最佳Mask: nbv_final_mask.jpg (SAM-CPU精确分割)")
            else:
                print(f"   ✅ 最佳Mask: nbv_final_mask.jpg (SAM-GPU精确分割)")
        elif self.best_detection and self.best_detection.get('bbox') is not None:
            # 没有SAM mask但有bbox，创建矩形mask
            bbox = self.best_detection['bbox']
            x1, y1, x2, y2 = map(int, bbox)
            bbox_mask = np.zeros(final_img.shape[:2], dtype=np.uint8)
            bbox_mask[y1:y2, x1:x2] = 255
            cv2.imwrite('nbv_final_mask.jpg', bbox_mask)
            print(f"   ✅ 最佳Mask: nbv_final_mask.jpg (bbox矩形，GPU内存不足未用SAM)")
        else:
            print(f"   ⚠️  无法保存mask（无检测结果）")
        
        # 创建窗口并显示
        cv2.namedWindow('NBV Final Result - Press Q to Exit', cv2.WINDOW_NORMAL)
        cv2.imshow('NBV Final Result - Press Q to Exit', display_img_bgr)
        
        # 等待用户按q键
        print(f"\n   ⏳ 等待用户按 'q' 键退出...")
        while True:
            key = cv2.waitKey(100)
            if key == ord('q') or key == ord('Q'):
                print(f"   ✅ 用户按下 'q' 键，关闭窗口")
                break
        
        # 关闭窗口
        cv2.destroyWindow('NBV Final Result - Press Q to Exit')
        cv2.waitKey(1)
        print(f"{'='*70}\n")
        
        # 返回结果（包含图像、mask和Early Stopping信息）
        return {
            'success': self.best_detection is not None and self.best_detection['found'],
            'best_pose': self.best_pose,
            'best_score': self.best_score,
            'best_detection': self.best_detection,
            'history_poses': self.history_poses,
            'history_scores': self.history_scores,
            'total_rounds': round_idx + 1,
            # ✅ 图像和mask
            'initial_img': initial_img,
            'initial_mask': initial_mask,
            'final_img': final_img,
            'final_mask': final_mask,
            # 🔥 Early Stopping信息
            'patience_counter': patience_counter,
            'final_step_factor': step_factor,
            'final_step_size': current_step,
            'stopped_early': (patience_counter >= patience),
            'min_rounds': min_rounds,
            'max_rounds': max_rounds,
            'patience': patience,
            'rel_tol': rel_tol
        }
    
    # ==================== 工具函数 ====================
    
    def _move_to_initial_observation(self, target_pos, height):
        """
        移动到初始观测位置
        
        Args:
            target_pos: 目标位置[x,y,z]
            height: 观测高度
            
        Returns:
            初始位姿[x,y,z,qx,qy,qz,qw]
        """
        # 计算初始观测位置：在目标上方
        obs_pos = np.array([target_pos[0], target_pos[1], height])
        
        print(f"  目标估计: [{target_pos[0]:+.3f}, {target_pos[1]:+.3f}, {target_pos[2]:+.3f}]")
        print(f"  初始位置: [{obs_pos[0]:+.3f}, {obs_pos[1]:+.3f}, {obs_pos[2]:+.3f}]")
        
        # 计算朝向目标的姿态
        quat = self._look_at_target(obs_pos, target_pos)
        
        # 构造SE3变换（位置+姿态）
        from scipy.spatial.transform import Rotation as R
        rot_matrix = R.from_quat(quat).as_matrix()
        T_obs = sm.SE3.Rt(rot_matrix, obs_pos)
        
        # 移动到观测位置
        self.env.goto_cartesian(T_obs, seconds=1.5, steps=150)
        
        print(f"  ✅ 已到达初始观测位置（朝向目标）")
        
        # 返回当前位姿
        return self._get_current_pose()
    
    def _get_current_pose(self):
        """获取当前末端位姿"""
        # 使用_eef_pose方法获取位姿（与panda_rs_env.py一致）
        try:
            # 获取末端执行器site ID
            eef_site_id = self.env.env.robots[0].eef_site_id
            if isinstance(eef_site_id, dict):
                if 'right' in eef_site_id:
                    eef_site_id = eef_site_id['right']
                else:
                    eef_site_id = list(eef_site_id.values())[0]
            eef_site_id = int(eef_site_id)
            
            # 获取位置
            ee_pos = self.env.env.sim.data.site_xpos[eef_site_id].copy()
            
            # 获取四元数（从旋转矩阵转换）
            ee_mat = self.env.env.sim.data.site_xmat[eef_site_id].copy().reshape(3, 3)
            from scipy.spatial.transform import Rotation as R
            ee_quat = R.from_matrix(ee_mat).as_quat()  # [x,y,z,w]
            
            return np.concatenate([ee_pos, ee_quat])
        except Exception as e:
            print(f"⚠️ 获取位姿失败: {e}")
            # 备用方案：返回默认位姿
            return np.array([0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 1.0])
    
        return candidates
    
    def _look_at_target(self, camera_pos, target_pos):
        """
        计算相机朝向目标的四元数（v4：Gram-Schmidt正交化，完全自由）
        
        改进历史：
        - v1：固定world up → 夹爪总是竖直 ❌
        - v2：动态选择up → 部分自由 ⚠️
        - v3：使用径向up → 夹爪自由旋转 ✅
        - v4：Gram-Schmidt正交化 → 完全自由，智能选择参考 ✅✅
        
        v4关键改进：
        - 不固定up向量，智能选择不与Z轴平行的向量作为临时参考
        - 使用Gram-Schmidt正交化，数值稳定性更好
        - 允许机械臂达到任何可能的姿态，真正实现多角度观测
        
        Args:
            camera_pos: 相机位置 [x, y, z]
            target_pos: 目标位置 [x, y, z]
        
        Returns:
            四元数 [x, y, z, w] (相机Z轴指向目标)
        """
        from scipy.spatial.transform import Rotation as R
        
        # 计算从相机指向目标的向量
        direction = target_pos - camera_pos
        dist = np.linalg.norm(direction)
        if dist < 1e-6:
            return np.array([0.0, 0.0, 0.0, 1.0])
        direction = direction / dist
        
        # 相机Z轴指向目标
        z_axis = direction
        
        # ✅ v4核心：智能选择临时参考向量（不与Z轴平行）
        # 使用Gram-Schmidt正交化，数值更稳定
        if abs(z_axis[2]) < 0.9:  # Z轴不接近垂直
            temp_up = np.array([0.0, 0.0, 1.0])
        elif abs(z_axis[0]) < 0.9:  # X轴不接近水平
            temp_up = np.array([1.0, 0.0, 0.0])
        else:  # Y轴不接近水平
            temp_up = np.array([0.0, 1.0, 0.0])
        
        # X轴 = temp_up × Z (Gram-Schmidt第一步)
        x_axis = np.cross(temp_up, z_axis)
        x_norm = np.linalg.norm(x_axis)
        if x_norm < 1e-6:
            # 极端退化情况，强制使用另一个向量
            temp_up = np.array([0.0, 1.0, 0.0]) if abs(z_axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            x_axis = np.cross(temp_up, z_axis)
            x_norm = np.linalg.norm(x_axis)
        x_axis = x_axis / x_norm
        
        # Y轴 = Z × X (Gram-Schmidt第二步，确保正交)
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / np.linalg.norm(y_axis)
        
        # 构造旋转矩阵 [X, Y, Z]
        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
        
        # 转换为四元数
        rot = R.from_matrix(rotation_matrix)
        quat = rot.as_quat()  # [x, y, z, w]
        
        return quat
    
    def _geometric_score(self, candidate, current, target, return_breakdown=False):
        """几何得分（不需要实际检测）"""
        cand_pos = candidate[:3]
        curr_pos = current[:3]
        target_pos = target
        
        # 1. 朝向目标（XY平面）
        to_target = np.linalg.norm(cand_pos[:2] - target_pos[:2])
        distance_score = 1.0 / (to_target + 0.1)
        distance_final = distance_score * 100
        
        # 2. 运动代价（只计算轮与轮之间的移动，不包含探索内部移动）
        if self.round_start_pose is not None:
            # ✅ 使用轮起始位置而非当前探索位置
            movement = np.linalg.norm(cand_pos - self.round_start_pose[:3])
        else:
            # 初始化阶段回退到当前位置
            movement = np.linalg.norm(cand_pos - curr_pos)
        movement_cost = -movement * 10.0
        
        # 3. 高度偏好
        height_diff = cand_pos[2] - target_pos[2]
        height_score = 0.0
        if 0.2 < height_diff < 0.4:
            height_score = 20.0
        
        # 4. 历史惩罚
        history_penalty = 0.0
        for hist_pose in self.history_poses:
            dist = np.linalg.norm(cand_pos - hist_pose[:3])
            if dist < 0.03:
                history_penalty -= 50.0
        
        total = distance_final + movement_cost + height_score + history_penalty
        
        if return_breakdown:
            breakdown = {
                'distance': distance_final,
                'movement': movement_cost,
                'height': height_score,
                'history': history_penalty
            }
            return total, breakdown
        else:
            return total
    
    def _calculate_score(self, detection, pose, target, verbose=False):
        """
        计算综合得分（包含检测结果）
        
        改进版本v7（优化权重平衡）：
        1. 面积得分：√面积 × 5.0 → 值域0-500（面积10000像素²时=500）
        2. 置信度得分：conf × 100 × 3.0 → 值域0-300（置信度1.0时=300）
        3. 运动代价：-movement × 100 × 2.0 → 值域-200~0（移动1m时=-200）
        
        公式: Score = √面积×5 + 置信度×300 - 移动距离×200
              理想总分约500-800（面积大+置信度高+移动少）
        
        权重比例（理想情况）：
        - 面积：500/1000 = 50%
        - 置信度：300/1000 = 30%
        - 运动：200/1000 = 20%
        
        设计思路：
        - √面积保留适度区分度（4000→316分, 9000→474分，差158分）
        - 置信度有显著影响（0.2→60分, 0.3→90分，差30分）
        - 运动代价适度惩罚（6cm→-12分，可忽略；20cm→-40分，有影响）
        """
        # 1️⃣ 面积得分：平方根归一化
        # 假设最大面积约10000像素²，√10000=100
        visibility_raw = np.sqrt(detection['area']) if detection['area'] > 0 else 0
        visibility_score = visibility_raw * 5.0  # 值域0-500
        
        # 2️⃣ 置信度得分：直接放大300倍
        confidence_raw = detection['confidence']
        confidence_score = confidence_raw * 300.0  # 值域0-300
        
        # 3️⃣ 运动代价：显著惩罚大移动
        if self.round_start_pose is not None:
            movement = np.linalg.norm(pose[:3] - self.round_start_pose[:3])
        else:
            movement = 0.0
        movement_score = -movement * 200.0  # 1m移动惩罚200分
        
        # 综合得分
        total_score = visibility_score + confidence_score + movement_score
        
        # 保留几何得分的详细信息（用于调试）
        geometry_score, geom_breakdown = self._geometric_score(pose, pose, target, return_breakdown=True)
        
        # 详细日志输出
        if verbose:
            # 计算实际占比
            total_abs = abs(visibility_score) + abs(confidence_score) + abs(movement_score) if total_score != 0 else 1
            
            area_pct = (abs(visibility_score) / total_abs * 100) if total_abs > 0 else 0
            conf_pct = (abs(confidence_score) / total_abs * 100) if total_abs > 0 else 0
            move_pct = (abs(movement_score) / total_abs * 100) if total_abs > 0 else 0
            
            print(f"      ┌─ Score详细分解（v7优化权重）─────┐")
            print(f"      │ 面积分:   {visibility_score:6.1f}  (√{detection['area']:.0f}×5, 占{area_pct:.0f}%)")
            print(f"      │ 置信分:   {confidence_score:6.1f}  ({detection['confidence']:.3f}×300, 占{conf_pct:.0f}%)")
            print(f"      │ 运动惩罚: {movement_score:6.1f}  ({movement:.3f}m×200, 占{move_pct:.0f}%)")
            print(f"      │ ────────────────────────────────")
            print(f"      │ 总分:     {total_score:6.1f}")
            print(f"      │")
            print(f"      │ [几何分析-仅供调试]")
            print(f"      │   距离分: {geom_breakdown['distance']:6.1f}")
            print(f"      │   高度分: {geom_breakdown['height']:6.1f}")
            print(f"      │   历史分: {geom_breakdown['history']:6.1f}")
            print(f"      └────────────────────────────────┘")
        
        return total_score
    
    def _is_safe(self, pos):
        """
        安全检查（NBV探索版本 - 放宽限制）
        
        策略：
        - Z轴：0.70-1.20m（放宽范围支持多高度探索）
        - XY：以目标为中心±0.60m（足够大的探索空间）
        """
        x, y, z = pos
        # ✅ 放宽Z轴范围：0.70-1.20m
        if z < 0.70 or z > 1.20:
            print(f"      [调试] Z={z:.3f}不在[0.70, 1.20]范围内")
            return False

        # ✅ 以目标物体[0.4, 0.0]为中心的圆形区域，半径0.60m
        target_xy = np.array([0.4, 0.0])
        pos_xy = np.array([x, y])
        dist_to_target = np.linalg.norm(pos_xy - target_xy)
        
        if dist_to_target > 0.60:  # 距离目标超过60cm
            print(f"      [调试] 距离目标{dist_to_target:.3f}m > 0.60m")
            return False
        
        return True
    
    def _direction_to_str(self, direction):
        """将方向向量转换为易读的字符串"""
        x, y, z = direction
        
        # 主方向
        dirs = []
        if abs(x) > 0.3:
            dirs.append("前" if x > 0 else "后")
        if abs(y) > 0.3:
            dirs.append("左" if y > 0 else "右")
        if abs(z) > 0.3:
            dirs.append("上" if z > 0 else "下")
        
        if len(dirs) == 0:
            return "微调"
        return "+".join(dirs)
    
    def _move_to(self, target_pose, verbose=False):
        """
        移动到目标位姿（改进版：验证姿态正交性）
        
        关键改进：
        - 验证旋转矩阵的正交性（行列式应为1）
        - 如果不正交，使用SVD正交化修复
        - 更平滑的运动轨迹（50步）
        - 详细的错误处理
        
        Args:
            target_pose: [x, y, z, qx, qy, qz, qw] 位置和四元数
            verbose: 是否显示详细调试信息
        """
        target_pos = target_pose[:3]
        target_quat = target_pose[3:7]  # [x, y, z, w]
        
        # 从四元数构造旋转矩阵
        from scipy.spatial.transform import Rotation as R
        rot = R.from_quat(target_quat)
        rot_matrix = rot.as_matrix()
        
        # ✅ 验证旋转矩阵的正交性
        det = np.linalg.det(rot_matrix)
        if abs(det - 1.0) > 0.1:
            if verbose:
                print(f"      ⚠️  姿态矩阵不正交，det={det:.3f}，使用SVD修复")
            # 使用SVD正交化
            U, _, Vt = np.linalg.svd(rot_matrix)
            rot_matrix = U @ Vt
            det_fixed = np.linalg.det(rot_matrix)
            if verbose:
                print(f"      ✅ 修复后det={det_fixed:.3f}")
        
        # 🔍 调试：显示姿态信息
        if verbose:
            euler = rot.as_euler('xyz', degrees=True)
            print(f"      [调试] 四元数: [{target_quat[0]:.3f}, {target_quat[1]:.3f}, {target_quat[2]:.3f}, {target_quat[3]:.3f}]")
            print(f"      [调试] 欧拉角(度): Roll={euler[0]:.1f}°, Pitch={euler[1]:.1f}°, Yaw={euler[2]:.1f}°")
            print(f"      [调试] 旋转矩阵det={det:.3f}")
        
        # 构造SE3变换（位置+姿态）
        T_target = sm.SE3.Rt(rot_matrix, target_pos)
        
        # 移动到目标位姿（加速：50步，0.3秒 - 比原来快3倍）
        try:
            self.env.goto_cartesian(T_target, seconds=0.3, steps=50)
        except Exception as e:
            if verbose:
                print(f"      ⚠️  笛卡尔运动失败: {e}")
            # 不尝试关节空间运动，因为我们需要精确的末端姿态
            raise
    
    def _save_detection_images(self, detection, prefix="view"):
        """
        保存检测结果的RGB图和mask图
        
        Args:
            detection: 检测结果字典
            prefix: 文件名前缀（如'initial', 'final'）
        """
        try:
            # 获取当前相机图像
            camera_data = self.env.render()
            rgb_img = camera_data['img']  # RGB格式
            
            # 保存RGB图
            rgb_bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            rgb_filename = f"nbv_{prefix}_rgb.jpg"
            cv2.imwrite(rgb_filename, rgb_bgr)
            print(f"   💾 RGB图已保存: {rgb_filename}")
            
            # 保存mask图（如果有）
            if detection and detection.get('found') and detection.get('mask') is not None:
                mask = detection['mask']
                area_type = detection.get('area_type', 'unknown')
                
                # 确保mask是uint8格式
                if mask.dtype == np.bool_ or mask.max() <= 1:
                    mask_uint8 = (mask * 255).astype(np.uint8)
                else:
                    mask_uint8 = mask.astype(np.uint8)
                
                # 根据mask类型保存
                if area_type == 'sam_mask':
                    mask_filename = f"nbv_{prefix}_sam_mask.png"
                    print(f"   💾 SAM精确Mask已保存: {mask_filename}")
                else:
                    mask_filename = f"nbv_{prefix}_mask.png"
                    print(f"   💾 Mask图已保存: {mask_filename}")
                
                cv2.imwrite(mask_filename, mask_uint8)
                
            elif detection and detection.get('found'):
                # 如果没有mask但有检测，说明SAM失败，提示用户
                print(f"   ⚠️  仅有bbox检测，无精确mask（SAM可能失败）")
                print(f"   💡 建议: 检查SAM模型是否正确加载")
            else:
                print(f"   ⚠️  未检测到目标，跳过mask保存")
                
        except Exception as e:
            print(f"   ⚠️  保存图像失败: {e}")
    
    def _detect_target(self):
        """
        检测目标物体（使用YOLO + SAM精确分割）
        改进：使用SAM获取精确mask，而不是YOLO的粗糙mask
        """
        try:
            camera_data = self.env.render()
            color_img = camera_data['img']  # RGB
            bgr_img = cv2.cvtColor(color_img, cv2.COLOR_RGB2BGR)
            
            # 步骤1：使用YOLO检测目标
            # ✅ 置信度阈值：0.25（过滤低质量检测）
            # 0.01→0.25：避免噪声检测，确保检测质量
            results = self.yolo_model.predict(bgr_img, conf=0.25, verbose=False)
            
            detections = []
            all_detections_debug = []  # 🔍 调试：记录所有检测
            
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    conf = float(box.conf[0])
                    cls = int(box.cls[0])
                    class_name = result.names[cls]
                    
                    # 🔍 调试：记录所有检测
                    all_detections_debug.append(f"{class_name}({conf:.3f})")
                    
                    if class_name == self.target_class:
                        xyxy = box.xyxy[0].cpu().numpy()
                        detections.append({
                            'conf': conf,
                            'xyxy': xyxy,
                            'class': class_name
                        })
            
            # 🔍 调试输出：显示所有检测到的物体
            if len(all_detections_debug) > 0:
                print(f"      [YOLO] 检测到: {', '.join(all_detections_debug)}")
                
                # ✅ 实时显示检测窗口（自动更新）
                cv2.imshow('NBV Detection', bgr_img)
                cv2.waitKey(1)  # 1ms等待，实时刷新
                
                # 只保存最新的检测图像（会覆盖）
                cv2.imwrite('debug_detection.jpg', bgr_img)
            else:
                print(f"      [YOLO] 未检测到任何物体")
                # 显示"未检测到"的画面
                cv2.imshow('NBV Detection', bgr_img)
                cv2.waitKey(1)
                cv2.imwrite('debug_no_detection.jpg', bgr_img)
            
            if len(detections) == 0:
                return {
                    'found': False,
                    'confidence': 0.0,
                    'bbox': None,
                    'area': 0.0,
                    'area_type': None,
                    'mask': None
                }
            
            # 选择置信度最高的检测
            best_det = max(detections, key=lambda x: x['conf'])
            
            # ✅ 二次检查：如果置信度太低，可能是误检
            if best_det['conf'] < 0.20:
                print(f"      ⚠️ 警告: 最佳检测置信度很低({best_det['conf']:.3f} < 0.20)")
                print(f"         检测质量不佳，可能影响后续处理")
            
            # 步骤2：使用SAM进行精确分割（如果启用）
            if not self.use_sam:
                # SAM禁用，直接使用bbox
                x1, y1, x2, y2 = best_det['xyxy']
                bbox_area = float((x2 - x1) * (y2 - y1))
                return {
                    'found': True,
                    'confidence': float(best_det['conf']),
                    'bbox': best_det['xyxy'],
                    'area': bbox_area,
                    'area_type': 'bbox',
                    'mask': None
                }
            
            try:
                # 懒加载SAM（首次调用时初始化）
                if not hasattr(self, 'sam_predictor'):
                    print("   🔧 初始化SAM模型...")
                    from cv_process import choose_model
                    self.sam_predictor = choose_model()
                    # 标记当前使用的设备
                    self.sam_on_cpu = False
                    print("   ✅ SAM模型已加载（GPU模式）")
                
                # 清理GPU缓存，释放内存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # 设置图像（RGB格式）
                try:
                    self.sam_predictor.set_image(color_img)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and not self.sam_on_cpu:
                        # GPU OOM，切换到CPU模式
                        print("   ⚠️ GPU内存不足，重新加载SAM到CPU...")
                        del self.sam_predictor
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                        # 在CPU上重新加载SAM
                        from cv_process import choose_model
                        self.sam_predictor = choose_model()
                        # 将模型移到CPU
                        self.sam_predictor.model.to('cpu')
                        self.sam_on_cpu = True
                        print("   ✅ SAM已切换到CPU模式（速度较慢但可用）")
                        
                        # 重新设置图像
                        self.sam_predictor.set_image(color_img)
                    else:
                        raise
                
                # 使用bbox提示SAM分割
                sam_results = self.sam_predictor(bboxes=[best_det['xyxy']])
                
                # 处理SAM结果获取mask
                if sam_results and len(sam_results) > 0:
                    # SAM返回的mask
                    from cv_process import process_sam_results
                    center, mask = process_sam_results(sam_results)
                    
                    if mask is not None:
                        # 使用SAM精确mask
                        mask_binary = (mask > 0).astype(np.uint8)
                        mask_area = float(np.sum(mask_binary))
                        
                        # ✅ SAM结果合理性检查
                        bbox_area = float((best_det['xyxy'][2] - best_det['xyxy'][0]) * 
                                        (best_det['xyxy'][3] - best_det['xyxy'][1]))
                        image_area = float(color_img.shape[0] * color_img.shape[1])
                        
                        # ✅ SAM扩展比例限制（根据YOLO置信度调整）
                        # 检查1：mask面积不应超过bbox的N倍（SAM可能扩展，但不应过度）
                        # 检查2：mask面积不应超过图像的25%（防止包含整个桌面）
                        # 检查3：置信度越低，限制越严格
                        if best_det['conf'] >= 0.5:
                            max_ratio = 3.0  # 高置信度：允许3倍扩展
                        elif best_det['conf'] >= 0.3:
                            max_ratio = 2.0  # 中等置信度：允许2倍扩展
                        else:
                            max_ratio = 1.5  # 低置信度：仅允许1.5倍扩展
                        
                        # 立即清理SAM的图像特征缓存（无论结果如何都要清理）
                        if hasattr(self.sam_predictor, 'reset_image'):
                            self.sam_predictor.reset_image()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                        # 检查SAM结果是否合理
                        if mask_area > bbox_area * max_ratio:
                            print(f"   ⚠️ SAM mask过大: {mask_area:.0f} > bbox×{max_ratio} ({bbox_area*max_ratio:.0f})")
                            print(f"      可能包含其他物体，改用bbox面积")
                        elif mask_area > image_area * 0.25:
                            print(f"   ⚠️ SAM mask占图像{mask_area/image_area*100:.1f}% (>25%)")
                            print(f"      可能包含整个桌面，改用bbox面积")
                        else:
                            # SAM结果合理，使用它
                            result = {
                                'found': True,
                                'confidence': float(best_det['conf']),
                                'bbox': best_det['xyxy'],
                                'area': mask_area,
                                'area_type': 'sam_mask',
                                'mask': mask_binary
                            }
                            
                            # 🔥 立即清理CUDA显存（SAM成功分支）
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                                torch.cuda.synchronize()
                            
                            return result
                
                # SAM失败，退化到bbox
                print("   ⚠️ SAM分割失败，使用bbox面积")
                
            except RuntimeError as e:
                if "CUDA out of memory" in str(e) or "out of memory" in str(e).lower():
                    if not hasattr(self, 'sam_on_cpu') or not self.sam_on_cpu:
                        # 尝试切换到CPU模式重新推理
                        print(f"   ⚠️ GPU内存不足，尝试切换SAM到CPU...")
                        try:
                            del self.sam_predictor
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            
                            # 在CPU上重新加载
                            from cv_process import choose_model
                            self.sam_predictor = choose_model()
                            self.sam_predictor.model.to('cpu')
                            self.sam_on_cpu = True
                            print("   ✅ SAM已切换到CPU，重新尝试分割（速度较慢）...")
                            
                            # 重新执行分割
                            self.sam_predictor.set_image(color_img)
                            sam_results = self.sam_predictor(bboxes=[best_det['xyxy']])
                            
                            if sam_results and len(sam_results) > 0:
                                from cv_process import process_sam_results
                                center, mask = process_sam_results(sam_results)
                                if mask is not None:
                                    mask_binary = (mask > 0).astype(np.uint8)
                                    mask_area = float(np.sum(mask_binary))
                                    print(f"   ✅ CPU模式SAM分割成功 (area={mask_area:.0f})")
                                    return {
                                        'found': True,
                                        'confidence': float(best_det['conf']),
                                        'bbox': best_det['xyxy'],
                                        'area': mask_area,
                                        'area_type': 'sam_mask_cpu',
                                        'mask': mask_binary
                                    }
                        except Exception as cpu_e:
                            print(f"   ⚠️ CPU模式也失败: {cpu_e}，使用bbox")
                    else:
                        print(f"   ⚠️ CPU模式下仍OOM，使用bbox")
                    
                    # 清理
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    # 重新抛出非OOM的RuntimeError
                    raise
                
            except Exception as e:
                print(f"   ⚠️ SAM处理失败: {e}，使用bbox面积")
            
            # 退化方案：使用bbox面积
            x1, y1, x2, y2 = best_det['xyxy']
            bbox_area = float((x2 - x1) * (y2 - y1))
            
            result = {
                'found': True,
                'confidence': float(best_det['conf']),
                'bbox': best_det['xyxy'],
                'area': bbox_area,
                'area_type': 'bbox',
                'mask': None
            }
            
            # 🔥 关键优化：立即清理CUDA显存，防止多次检测累积
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()  # 确保所有CUDA操作完成
            
            return result
            
        except Exception as e:
            print(f"   ⚠️ 检测失败: {e}")
            import traceback
            traceback.print_exc()
            
            # 🔥 异常情况下也清理显存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return {
                'found': False,
                'confidence': 0.0,
                'bbox': None,
                'area': 0.0,
                'area_type': None,
                'mask': None
            }
    
    # ==================== Active Grasp NBV 核心算法 ====================
    
    def generate_views_active_grasp(self, current_pose, target_pos, q_current):
        """
        生成候选视角（Active Grasp方法）
        
        策略（参考 active_grasp/nbv.py）：
        - 球面采样：2个仰角 × 8个方位角 = 16个候选
        - IK验证：只保留运动学可达的候选
        - 相机朝向：每个候选都朝向目标
        
        Args:
            current_pose: 当前位姿[x,y,z,qx,qy,qz,qw]
            target_pos: 目标物体位置[x,y,z]
            q_current: 当前关节角度（用于IK）
        
        Returns:
            候选位姿列表
        """
        import itertools
        
        print(f"   🌐 Active Grasp球面采样...")
        
        # 球面半径（当前位置到目标的距离）
        current_pos = current_pose[:3]
        radius = np.linalg.norm(current_pos - target_pos)
        # ✅ Active Grasp优化：使用更小的半径（20-25cm）避免超出范围
        radius = max(0.20, min(radius, 0.25))  # 限制在[0.20m, 0.25m]
        
        print(f"      球心（目标）: [{target_pos[0]:.2f}, {target_pos[1]:.2f}, {target_pos[2]:.2f}]")
        print(f"      球面半径: {radius:.3f}m")
        
        # Active Grasp采样策略：2个仰角 × 8个方位角
        thetas = np.deg2rad([15, 30])  # 2个仰角（度 → 弧度）
        phis = np.arange(8) * np.deg2rad(45)  # 8个方位角（0°, 45°, ..., 315°）
        
        candidates = []
        filtered_by_safety = 0
        filtered_by_pose = 0
        
        for theta, phi in itertools.product(thetas, phis):
            # 球面坐标转笛卡尔坐标
            x = radius * np.sin(theta) * np.cos(phi)
            y = radius * np.sin(theta) * np.sin(phi)
            z = radius * np.cos(theta)
            
            new_pos = target_pos + np.array([x, y, z])
            
            # 安全检查
            if not self._is_safe(new_pos):
                filtered_by_safety += 1
                continue
            
            # 计算朝向目标的姿态
            quat = self._look_at_target(new_pos, target_pos)
            
            # 姿态变化检查
            from scipy.spatial.transform import Rotation as R
            current_quat = current_pose[3:7]
            rot_current = R.from_quat(current_quat)
            rot_new = R.from_quat(quat)
            rot_diff = rot_new * rot_current.inv()
            angle_deg = np.rad2deg(rot_diff.magnitude())
            
            if angle_deg < 180.0:
                candidates.append(np.concatenate([new_pos, quat]))
            else:
                filtered_by_pose += 1
        
        print(f"      候选数: {len(candidates)}个（仰角:2 × 方位角:8）")
        print(f"      ✅ 有效: {len(candidates)}个")
        print(f"      ❌ 过滤（安全）: {filtered_by_safety}个")
        print(f"      ❌ 过滤（姿态）: {filtered_by_pose}个")
        
        return candidates
    
    def compute_information_gain(self, detection):
        """
        计算信息增益（Information Gain）
        
        Active Grasp原版：统计TSDF背面未观察的体素数量
        本版改进：使用YOLO置信度 + 检测覆盖率
        
        IG越高，说明该视角提供的新信息越多
        
        Args:
            detection: YOLO检测结果
        
        Returns:
            信息增益值（float）
        """
        if not detection or not detection.get('found'):
            return 0.0
        
        # 置信度贡献（0-1）
        conf_gain = detection['confidence']
        
        # 面积覆盖率贡献（归一化到0-1）
        area = detection.get('area', 0.0)
        max_area = 480 * 640 * 0.5  # 假设最大50%画面
        area_gain = min(area / max_area, 1.0)
        
        # 综合信息增益
        ig = conf_gain * 0.6 + area_gain * 0.4
        
        return ig
    
    def compute_cost(self, candidate_pose, current_pose):
        """
        计算移动代价
        
        Active Grasp策略：考虑运动距离
        
        Args:
            candidate_pose: 候选位姿[x,y,z,qx,qy,qz,qw]
            current_pose: 当前位姿[x,y,z,qx,qy,qz,qw]
        
        Returns:
            移动代价（归一化到0-1）
        """
        # 位置距离
        pos_dist = np.linalg.norm(candidate_pose[:3] - current_pose[:3])
        
        # 姿态变化
        from scipy.spatial.transform import Rotation as R
        rot_curr = R.from_quat(current_pose[3:7])
        rot_cand = R.from_quat(candidate_pose[3:7])
        rot_diff = rot_cand * rot_curr.inv()
        angle_rad = rot_diff.magnitude()
        
        # 综合代价（归一化）
        pos_cost = min(pos_dist / 0.5, 1.0)  # 50cm为满代价
        angle_cost = min(angle_rad / np.pi, 1.0)  # 180°为满代价
        
        cost = pos_cost * 0.7 + angle_cost * 0.3
        
        return cost
    
    def compute_utility(self, gains, costs):
        """
        计算效用函数（Utility）
        
        Active Grasp核心：
        utility = normalized_gain - normalized_cost
        
        Args:
            gains: 所有候选的信息增益列表
            costs: 所有候选的移动代价列表
        
        Returns:
            效用值列表
        """
        gains = np.array(gains)
        costs = np.array(costs)
        
        # 归一化
        gain_sum = np.sum(gains)
        cost_sum = np.sum(costs)
        
        if gain_sum > 0:
            norm_gains = gains / gain_sum
        else:
            norm_gains = np.zeros_like(gains)
        
        if cost_sum > 0:
            norm_costs = costs / cost_sum
        else:
            norm_costs = np.zeros_like(costs)
        
        # 效用 = 归一化增益 - 归一化代价
        utilities = norm_gains - norm_costs
        
        return utilities
    
    def is_grasp_stable(self, window_size=5):
        """
        检查抓取预测是否稳定（Active Grasp停止条件）
        
        如果连续多个视角检测到同一位置的高质量目标，认为已稳定
        
        Args:
            window_size: 窗口大小
        
        Returns:
            是否稳定（bool）
        """
        if len(self.history_scores) < window_size:
            return False
        
        # 检查最近window_size个得分是否都很高且稳定
        recent_scores = self.history_scores[-window_size:]
        
        # 所有得分都>阈值
        if all(s > 150.0 for s in recent_scores):
            # 得分变化小（标准差<10%均值）
            mean_score = np.mean(recent_scores)
            std_score = np.std(recent_scores)
            if std_score < 0.1 * mean_score:
                return True
        
        return False
    
    def explore_active_grasp(self, target_estimate, max_views=10, min_gain=5.0, show_window=False):
        """
        Active Grasp NBV探索主循环
        
        核心策略（完全移植自 active_grasp/nbv.py）：
        1. 生成候选视角（球面采样2×8）
        2. 计算每个候选的信息增益（IG）和移动代价
        3. 选择效用最大的候选
        4. 移动并检测
        5. 检查停止条件：
           - 达到最大视角数
           - 增益低于阈值
           - 抓取预测稳定
        
        Args:
            target_estimate: 目标物体位置估计[x,y,z]
            max_views: 最大视角数
            min_gain: 最小信息增益阈值
            show_window: 是否显示可视化窗口
        
        Returns:
            探索结果字典
        """
        print("\n" + "="*70)
        print("🚀 Active Grasp NBV探索开始")
        print("="*70)
        print(f"   最大视角数: {max_views}")
        print(f"   最小增益阈值: {min_gain}")
        print(f"   目标位置: [{target_estimate[0]:.2f}, {target_estimate[1]:.2f}, {target_estimate[2]:.2f}]")
        
        self.target_estimate = target_estimate
        current_pose = self._get_current_pose()
        view_count = 0
        
        # 初始检测
        print(f"\n🔧 步骤0：初始位置检测...")
        initial_detection = self._detect_target()
        if initial_detection['found']:
            print(f"   ✅ 初始检测: conf={initial_detection['confidence']:.3f}")
            initial_score = self._calculate_score(initial_detection, current_pose, target_estimate, verbose=False)
            self.best_score = initial_score
            self.best_pose = current_pose.copy()
            self.best_detection = initial_detection
            self.history_scores.append(initial_score)
            print(f"   📊 初始score: {initial_score:.1f}")
        else:
            print(f"   ⚠️  初始位置未检测到目标")
        
        while view_count < max_views:
            view_count += 1
            print(f"\n{'─'*70}")
            print(f"📍 视角 {view_count}/{max_views}")
            print(f"{'─'*70}")
            
            # ✅ 步骤1：生成候选视角（Active Grasp球面采样）
            print(f"🔧 步骤1：生成候选视角...")
            candidates = self.generate_views_active_grasp(
                current_pose, 
                target_estimate,
                q_current=None  # 暂时不用IK
            )
            
            if len(candidates) == 0:
                print("⚠️ 没有有效候选，探索结束")
                break
            
            # ✅ 步骤2：计算信息增益和代价
            print(f"\n🔧 步骤2：计算效用函数...")
            gains = []
            costs = []
            
            for i, cand in enumerate(candidates):
                # 快速估算（不实际移动）- 基于历史数据
                # 这里简化：假设所有候选的增益相同，主要看代价
                estimated_gain = 1.0  # 简化版本
                cost = self.compute_cost(cand, current_pose)
                
                gains.append(estimated_gain)
                costs.append(cost)
            
            # ✅ 步骤3：计算效用并选择最佳
            utilities = self.compute_utility(gains, costs)
            best_idx = np.argmax(utilities)
            nbv = candidates[best_idx]
            
            print(f"   最佳候选: #{best_idx+1}")
            print(f"   位置: [{nbv[0]:+.3f}, {nbv[1]:+.3f}, {nbv[2]:+.3f}]")
            print(f"   效用: {utilities[best_idx]:.3f}")
            print(f"   代价: {costs[best_idx]:.3f}")
            
            # ✅ 步骤4：移动到NBV并检测
            print(f"\n🔧 步骤4：移动到NBV...")
            self._move_to(nbv, verbose=False)
            
            print(f"🔧 步骤5：检测目标...")
            detection = self._detect_target()
            
            if detection['found']:
                conf = detection['confidence']
                area = detection['area']
                print(f"   ✅ 检测成功: conf={conf:.3f}, area={area:.0f}")
                
                # 计算实际信息增益
                ig = self.compute_information_gain(detection)
                print(f"   📊 信息增益: {ig:.3f}")
                
                # 计算score
                score = self._calculate_score(detection, nbv, target_estimate, verbose=False)
                self.history_scores.append(score)
                
                # 更新最佳
                if score > self.best_score:
                    self.best_score = score
                    self.best_pose = nbv.copy()
                    self.best_detection = detection
                    print(f"   🎯 新的最佳score: {score:.1f}")
                
                # ✅ 步骤6：检查停止条件
                # 条件1：信息增益低于阈值
                if ig < min_gain / 100.0 and view_count > 3:
                    print(f"\n🛑 停止探索：信息增益({ig:.3f}) < 阈值({min_gain/100.0:.3f})")
                    break
                
                # 条件2：抓取预测稳定
                if self.is_grasp_stable(window_size=3):
                    print(f"\n🛑 停止探索：抓取预测已稳定")
                    break
            else:
                print(f"   ❌ 未检测到目标")
            
            # 更新当前位姿
            current_pose = nbv.copy()
            self.history_poses.append(current_pose)
        
        # 探索完成
        print(f"\n{'='*70}")
        print(f"🎯 Active Grasp NBV探索完成")
        print(f"{'='*70}")
        print(f"   总视角数: {view_count}")
        print(f"   最佳score: {self.best_score:.1f}")
        if self.best_pose is not None:
            print(f"   最佳位置: [{self.best_pose[0]:+.3f}, {self.best_pose[1]:+.3f}, {self.best_pose[2]:+.3f}]")
        print(f"{'='*70}")
        
        return {
            'best_pose': self.best_pose,
            'best_score': self.best_score,
            'best_detection': self.best_detection,
            'total_views': view_count
        }


# ==================== 主函数 ====================
def main():
    """
    主函数 - NBV持续探索
    
    功能说明:
        1. 创建环境并重置
        2. 初始化NBV探索器（预加载YOLO）
        3. 机械臂上升到初始观测高度
        4. 持续探索max_steps轮，每轮:
           - 生成候选位置
           - 逐个移动并检测
           - 实时更新全局最佳score
        5. 输出全局最佳结果
    """
    print("="*70)
    print("🔍 NBV探索 - 持续运动寻找全局最佳位置")
    print("="*70)
    print("目的: 机械臂持续探索，找到全局最大score的观测位置")
    print("策略: 不提前停止，遍历所有候选位置")
    print("输出: 最佳观测位姿、最高score、完整探索路径")
    print("="*70)
    
    # ========== 配置参数 ==========
    target_class = "banana"      # 目标物体类别
    max_steps = 10                # 最大探索步数
    initial_height = 1.2         # 初始观测高度（米）
    show_window = True           # 是否显示图像窗口（按'q'关闭）
    use_sam = True               # ✅ 使用SAM精确分割（精确mask但占显存）
    
    # 🎲 随机种子设置（控制物体位置随机性）
    # 选项1：固定种子（可复现实验）
    seed = 11                  # 使用42或任何其他数字（123, 456等）
    
    # 选项2：完全随机（每次运行不同）

    # seed = None                # 取消注释此行，注释上面的seed=42
    
    #42--夹   11--长 边  #12--贴 边
    
    print(f"\n⚙️  配置:")
    print(f"   目标: {target_class}")
    print(f"   探索轮数: {max_steps}")
    print(f"   窗口显示: {'开启（按q关闭）' if show_window else '关闭（仅保存图片）'}")
    print(f"   SAM分割: {'✅ 启用（精确mask）' if use_sam else '❌ 禁用（bbox面积，省显存）'}")
    print(f"   随机种子: {seed} （保证实验可复现）")
    
    # ✅ 设置随机种子（保证可复现）
    print(f"\n🎲 设置随机种子: {seed}")
    
    # 检查是否有之前的实验记录
    import os
    if os.path.exists('nbv_result.json'):
        try:
            import json
            with open('nbv_result.json', 'r') as f:
                prev_result = json.load(f)
                prev_seed = prev_result.get('seed', '未知')
                prev_score = prev_result.get('best_score', '未知')
                print(f"   ℹ️  发现上次实验：seed={prev_seed}, 最佳score={prev_score}")
                if prev_seed != seed:
                    print(f"   ⚠️  当前seed({seed})与上次({prev_seed})不同，结果可能不同")
        except:
            pass
    
    import random
    random.seed(seed)
    np.random.seed(seed)
    
    # 1. 创建环境
    print("\n1️⃣ 创建环境...")
    env = PandaRSEnv()
    env.reset()  # MuJoCo的随机性主要来自物体初始位置
    
    # ✅ 调整物体位置（放远一点）
    print("\n🔧 调整物体位置...")
    try:
        # 获取mujoco数据
        sim = env.env.sim
        
        # obj1 是香蕉，设置到新位置 [0.4, 0, 0.85]
        obj1_body_id = sim.model.body_name2id('obj1')
        sim.data.set_joint_qpos('obj1', [0.4, 0.0, 0.85, 1.0, 0.0, 0.0, 0.0])  # [x,y,z, qw,qx,qy,qz]
        
        # obj2 是圆盘遮挡板，也移到新位置上方
        obj2_body_id = sim.model.body_name2id('obj2')
        sim.data.set_joint_qpos('obj2', [0.4, 0.0, 0.89, 1.0, 0.0, 0.0, 0.0])
        
        # 前进模拟让物体稳定
        for _ in range(50):
            sim.step()
        
        print(f"   ✅ 香蕉移动到: [0.4, 0.0, 0.85]")
        print(f"   ✅ 遮挡板移动到: [0.4, 0.0, 0.89]")
    except Exception as e:
        print(f"   ⚠️  物体移动失败: {e}")
        print(f"   💡 将使用默认位置")
    
    print("   ✅ 环境就绪")
    
    # 2. 拍摄初始状态（移动前）
    print("\n2️⃣ 📸 拍摄初始状态（移动前）...")
    true_initial_camera_data = env.render()
    true_initial_img = true_initial_camera_data['img'].copy()  # RGB
    true_initial_depth = true_initial_camera_data.get('depth', None)
    
    initial_bgr = cv2.cvtColor(true_initial_img, cv2.COLOR_RGB2BGR)
    cv2.imwrite('initial_camera_view.jpg', initial_bgr)
    print(f"   💾 初始相机视角已保存: initial_camera_view.jpg")
    print(f"   📏 图像尺寸: {true_initial_img.shape}")
    
    # 3. 创建NBV探索器
    print("\n3️⃣ 创建NBV探索器...")
    explorer = NBVExplorer(env, target_class=target_class, use_sam=use_sam)
    
    # ✅ 使用explorer的模型检测初始图像并获取mask
    print(f"\n🔍 对初始图像进行YOLO+SAM检测...")
    true_initial_mask = None
    if use_sam:
        try:
            # 复用explorer已加载的YOLO模型
            temp_results = explorer.yolo_model.predict(initial_bgr, conf=0.01, verbose=False)
            
            # 检查是否检测到目标
            for box in temp_results[0].boxes:
                cls_name = temp_results[0].names[int(box.cls[0])]
                if cls_name == target_class:
                    print(f"   ✅ 初始图像检测到{target_class}")
                    # 使用SAM获取精确mask
                    try:
                        from cv_process import choose_model, process_sam_results
                        sam_predictor = choose_model()
                        sam_predictor.set_image(true_initial_img)
                        xyxy = box.xyxy[0].cpu().numpy()
                        sam_results = sam_predictor(bboxes=[xyxy])
                        if sam_results and len(sam_results) > 0:
                            center, mask = process_sam_results(sam_results)
                            if mask is not None:
                                true_initial_mask = (mask > 0).astype(np.uint8)
                                print(f"   ✅ 获取到初始SAM mask")
                        # 及时清理SAM缓存
                        if hasattr(sam_predictor, 'reset_image'):
                            sam_predictor.reset_image()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception as e:
                        print(f"   ⚠️  SAM处理失败: {e}")
                    break
        except Exception as e:
            print(f"   ⚠️  初始图像检测失败: {e}")
    
    if true_initial_mask is None:
        print(f"   ℹ️  初始图像无mask（未检测到或SAM未启用）")
    
    # ========== 第一步：直接移动到固定高度 ==========
    print("\n📡 移动到固定观察高度: 1.1m...")
    
    # 目标中心（香蕉位置）
    target_center = np.array([0.4, 0.0, 0.85])
    
    # 固定观察参数
    scan_xy = [0.55, 0.0]  # 从侧面观察（目标在0.4，偏移0.15）
    fixed_height = 1.1     # ✅ 固定高度1.1m
    
    print(f"   固定高度: {fixed_height:.2f}m")
    print(f"   XY位置: [{scan_xy[0]:+.2f}, {scan_xy[1]:+.2f}]（侧面观察）\n")
    
    # 计算观察位置
    scan_pos = [scan_xy[0], scan_xy[1], fixed_height]
    
    # 计算朝向目标的姿态
    from scipy.spatial.transform import Rotation as R
    direction = target_center - np.array(scan_pos)
    direction = direction / np.linalg.norm(direction)
    
    z_axis = direction
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(z_axis, world_up)) > 0.99:
        world_up = np.array([1.0, 0.0, 0.0])
    
    x_axis = np.cross(world_up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    rot_matrix = np.column_stack([x_axis, y_axis, z_axis])
    
    # 移动到固定观察位置
    T_scan = sm.SE3.Rt(rot_matrix, scan_pos)
    env.goto_cartesian(T_scan, seconds=0.8, steps=80)
    print(f"   ✅ 已到达观察位置: [{scan_pos[0]:+.3f}, {scan_pos[1]:+.3f}, {scan_pos[2]:+.3f}]")
    
    # 设置best_result用于后续使用
    best_result = {
        'height': fixed_height,
        'position': np.array(scan_pos),
        'confidence': 1.0,  # 占位值
        'pose_matrix': rot_matrix.copy()
    }
    best_scan_pos = np.array(scan_pos)
    best_height = fixed_height
    
    # ✅ 关键：设置正确的目标物体位置（用于球面探索的球心）
    # target_estimate 是目标物体的实际位置（不是观察位置）
    target_object_pos = np.array([0.4, 0.0, 0.85])  # 香蕉的实际位置（球心）- 放远一点
    
    print(f"\n🌐 开始8方向探索...")
    print(f"   目标物体: [{target_object_pos[0]:+.3f}, {target_object_pos[1]:+.3f}, {target_object_pos[2]:+.3f}]")
    print(f"   起始位置: [{best_scan_pos[0]:+.3f}, {best_scan_pos[1]:+.3f}, {best_scan_pos[2]:+.3f}]")
    print(f"   固定高度: {best_height:.2f}m")
    
    # 构造最佳位姿（位置 + 四元数）
    from scipy.spatial.transform import Rotation as R
    best_rot_quat = R.from_matrix(best_result['pose_matrix']).as_quat()
    best_pose_full = np.concatenate([best_scan_pos, best_rot_quat])  # [x,y,z, qx,qy,qz,qw]
    
    # ========== 使用模糊控制+Early Stopping多方向搜索 ==========
    print(f"\n🌟 使用模糊控制自适应步长 + Early Stopping探索")
    print(f"   策略: 中心点 + XY平面8方向 + Z方向2个 = 11个方向")
    print(f"   🧠 自适应: 模糊控制动态调整步长（0.5×-1.6×，温和模式） + Patience提前停止")
    
    # ========== 🎯 探索策略配置（可修改，不影响seed=42场景）==========
    # 📝 修改这里来优化探索，详见 EXPLORATION_TUNING.md
    exploration_config = {
        'step_size': 0.1,          # 📏 基准步长（米）：实际步长=基准×因子(0.5-1.6,温和)
                                   #    0.08m → 范围4.0cm-12.8cm（推荐）
                                   #    0.10m → 范围5.0cm-16.0cm（平衡）
                                   #    0.12m → 范围6.0cm-19.2cm（激进）
        'max_rounds': 12,          # 🔥 最大轮数上限（默认12）
        'min_rounds': 4,           # 🔥 最小轮数下限（从3增加到4，保证充分探索）
        'patience': 5,             # 🔥 Patience：连续5轮无显著改进则停止（从3增加到5）
        'rel_tol': 0.01,          # 🔥 相对改进阈值：1.0%（改进率低于此值视为无改进）
        'use_fuzzy': True,           # 🧠 使用模糊控制器动态调整步长（必须为True）
        'use_direction_convergence': True,  # 🎯 方向收敛：基于Score梯度的方向筛选
        'use_exponential_decay': False,  # 🎯 指数衰减：True=平滑惩罚(e^(-k·x))，False=离散阈值
        'direction_convergence_aggressive': True,  # 🎯 激进模式：更快排除差方向（推荐NBV）🔥
        'direction_convergence_k': 1.0,  # 🎯 指数衰减系数k（仅use_exponential_decay=True时，越大惩罚越严）
        'min_step_threshold': 0.025,  # 🎯 最小步长阈值3.5cm：平衡排除速度和准确率 🔥
        'num_directions': 11,         # 🎯 探索方向数量（11=全方向，9=仅XY平面，8=去掉中心点）
    }
    # 🎯 根据seed=42实际结果调整（³√×7配置）：
    #   之前(√×7): step=0.10, rounds=12, thresh=0.5 → 2轮停止, score=317
    #   当前(³√×7): step=0.06, rounds=15, thresh=0.3 → 预期6-10轮, score=200-250
    #   三次根号使面积得分降低：9598像素² → ³√9598≈21.3 → 21.3×7≈149分
    #   置信度重要性提升：0.232×100×2=46分，占比约24%
    #   如果还是提前停止 → 降低thresh到0.1
    # ================================================================
    
    print(f"   📝 探索配置（可修改第{1947}-{1962}行）:")
    print(f"      基准步长: {exploration_config['step_size']*100:.1f}cm")
    print(f"      轮数范围: {exploration_config['min_rounds']}-{exploration_config['max_rounds']}轮")
    print(f"      🔥 Patience: {exploration_config['patience']}轮")
    print(f"      🔥 相对改进阈值: {exploration_config['rel_tol']*100:.1f}%")
    print(f"      🧠 步长控制: 模糊控制（Fuzzy Logic，0.5×-1.6×温和调整）")
    if exploration_config['use_direction_convergence']:
        if exploration_config['use_exponential_decay']:
            print(f"      🎯 方向收敛: 启用 (指数衰减e^(-k·x)，k={exploration_config['direction_convergence_k']:.1f}，阈值>{exploration_config['min_step_threshold']*100:.1f}cm)")
        else:
            mode = '激进' if exploration_config['direction_convergence_aggressive'] else '温和'
            print(f"      🎯 方向收敛: 启用 (离散阈值，{mode}模式，阈值>{exploration_config['min_step_threshold']*100:.1f}cm)")
    print(f"      📍 探索方向: {exploration_config['num_directions']}个方向")
    print(f"   📊 得分权重（v7优化）: 面积50%(√×5) + 置信度30%(×300) + 运动20%(×200)")
    print(f"   💡 平方根保留区分度，三因素均有显著影响，运动代价已激活")
    
    result = explorer.explore_8_directions(
        target_estimate=target_object_pos,
        initial_height=best_height,  # 从最佳高度开始
        step_size=exploration_config['step_size'],
        max_rounds=exploration_config['max_rounds'],
        min_rounds=exploration_config['min_rounds'],
        patience=exploration_config['patience'],
        rel_tol=exploration_config['rel_tol'],
        use_fuzzy=exploration_config['use_fuzzy'],  # 🧠 模糊控制器开关
        use_direction_convergence=exploration_config['use_direction_convergence'],  # 🎯 方向收敛开关
        use_exponential_decay=exploration_config['use_exponential_decay'],  # 🎯 指数衰减开关
        direction_convergence_aggressive=exploration_config['direction_convergence_aggressive'],  # 🎯 离散模式激进度
        direction_convergence_k=exploration_config['direction_convergence_k'],  # 🎯 指数衰减系数
        min_step_threshold=exploration_config['min_step_threshold'],  # 🎯 最小步长阈值
        num_directions=exploration_config['num_directions'],    # 🎯 探索方向数量
        skip_initial_move=True,  # ✅ 跳过初始移动，直接从当前最佳位置开始
        true_initial_img=true_initial_img,  # ✅ 传入真正的初始图像（移动前）
        true_initial_mask=true_initial_mask  # ✅ 传入初始mask
    )
    
    # 补充结果字段（兼容原有输出）
    result['steps_used'] = result.get('total_rounds', 1)
    result['detection'] = result.get('best_detection', {})
    
    # 4. 输出结果供后续使用
    print("\n4️⃣ 探索结果（可用于后续抓取）:")
    print("─"*70)
    if result['success']:
        print(f"✅ 找到最佳观测位置")
        print(f"\n📍 位姿信息:")
        print(f"   X: {result['best_pose'][0]:+.6f} m")
        print(f"   Y: {result['best_pose'][1]:+.6f} m")
        print(f"   Z: {result['best_pose'][2]:+.6f} m")
        print(f"   四元数: [{result['best_pose'][3]:.3f}, {result['best_pose'][4]:.3f}, "
              f"{result['best_pose'][5]:.3f}, {result['best_pose'][6]:.3f}]")
        
        print(f"\n🎯 检测信息:")
        print(f"   置信度: {result['detection']['confidence']:.3f}")
        if result['detection'].get('bbox') is not None:
            bbox = result['detection']['bbox']
            print(f"   边界框: [{bbox[0]:.2f}, {bbox[1]:.2f}, {bbox[2]:.2f}, {bbox[3]:.2f}]")
        print(f"   面积: {result['detection']['area']:.0f}像素²")
        print(f"   面积类型: {result['detection'].get('area_type', 'bbox')}")
        
        print(f"\n📊 探索统计:")
        print(f"   总步数: {result['steps_used']}")
        print(f"   最终得分: {result['best_score']:.1f}")
        
        print(f"\n💡 后续使用:")
        print(f"   现在机械臂已经在最佳观测位置")
        print(f"   可以运行你的 run_panda_grasp_rs.py 进行抓取")
        print(f"   或者使用返回的位姿信息进行其他操作")
    else:
        print(f"❌ 未找到满意的观测位置")
        print(f"   建议: 增加探索步数或调整参数")
    
    print("─"*70)
    print("\n✅ NBV探索完成！")
    
    # ✅ 添加seed到结果中（方便复现）
    result['seed'] = seed
    result['config'] = {
        'target_class': target_class,
        'max_steps': max_steps,
        'initial_height': initial_height,
        'use_sam': use_sam,
        'seed': seed
    }
    
    # 💾 保存initial图像和mask（final已在explore_8_directions内部保存）
    if 'initial_img' in result and result['initial_img'] is not None:
        print(f"\n💾 保存初始图像...")
        
        # 保存initial RGB
        initial_bgr = cv2.cvtColor(result['initial_img'], cv2.COLOR_RGB2BGR)
        cv2.imwrite('nbv_initial_rgb.jpg', initial_bgr)
        print(f"   ✅ 初始RGB: nbv_initial_rgb.jpg")
        
        # 保存initial mask
        if result.get('initial_mask') is not None:
            initial_mask_vis = (result['initial_mask'] * 255).astype(np.uint8)
            cv2.imwrite('nbv_initial_mask.jpg', initial_mask_vis)
            print(f"   ✅ 初始Mask: nbv_initial_mask.jpg")
        else:
            print(f"   ⚠️  初始位置无mask")
        
        print(f"   💡 最佳图像已在探索过程中保存（nbv_final_rgb.jpg, nbv_final_mask.jpg）")
    
    # 返回结果（如果作为模块调用）
    return result


if __name__ == "__main__":
    try:
        result = main()
        
        # 可选：保存结果到文件
        import json
        
        # 转换numpy数组为list（排除大图像数据）
        def convert_to_serializable(obj, exclude_keys={'initial_img', 'final_img', 'initial_mask', 'final_mask'}):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v, exclude_keys) 
                        for k, v in obj.items() if k not in exclude_keys}
            elif isinstance(obj, list):
                return [convert_to_serializable(item, exclude_keys) for item in obj]
            else:
                return obj
        
        result_serializable = convert_to_serializable(result)
        print(f"   ℹ️  图像数据已保存为jpg文件，不包含在JSON中")
        
        with open("nbv_result.json", "w") as f:
            json.dump(result_serializable, f, indent=2)
        print("\n💾 结果已保存到: nbv_result.json")
        print(f"   📝 包含配置信息（含seed={result.get('seed')}）")
        print(f"\n💡 复现此实验：")
        print(f"   1. 打开 run_nbv_explore.py")
        print(f"   2. 设置 seed = {result.get('seed')}")
        print(f"   3. 运行 python run_nbv_explore.py")
    
    finally:
        # 确保所有窗口都被关闭
        print("\n🧹 清理资源...")
        cv2.destroyAllWindows()
        cv2.waitKey(1)
        print("✅ 所有窗口已关闭")