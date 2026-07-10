"""
模糊控制器 - 自适应步长调整
Based on Fuzzy Logic Control for Adaptive Step Size in NBV Exploration


输入:
1. Visibility (目标可见度): 0-1, 低→高
2. Improvement (改进趋势): -1到+1, 下降→上升  
3. Progress (探索进度): 0-1, 初期→后期


输出:
- StepFactor (步长因子): 0.3-2.0, 极小→极大


核心思想：
- 可见度低 + 改进快 + 初期 → 大步长（快速搜索）
- 可见度高 + 改进慢 + 后期 → 小步长（精细调整）
- 可见度中 + 改进中 + 中期 → 中步长（平衡）
"""


import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl



class FuzzyStepController:
    """模糊控制器：根据探索状态动态调整步长"""
    
    def __init__(self):
        """初始化模糊控制系统"""
        # ========== 第一步：定义输入/输出变量 ==========
        
        # 输入1：目标可见度 (0-1)
        # 反映当前检测质量：面积大、置信度高 → 可见度高
        self.visibility = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'visibility')
        
        # 输入2：改进趋势 (-1到+1)
        # 最近几轮score变化：负数=下降，正数=上升
        self.improvement = ctrl.Antecedent(np.arange(-1, 1.01, 0.01), 'improvement')
        
        # 输入3：探索进度 (0-1)
        # 当前轮数/最大轮数：0=初期，1=后期
        self.progress = ctrl.Antecedent(np.arange(0, 1.01, 0.01), 'progress')
        
        # 输出：步长调整因子 (0.5-2.0) - 动态适应模式
        # 最终步长 = 基准步长 × 步长因子
        # 扩大范围，让步长变化更灵活，提升探索效率
        self.step_factor = ctrl.Consequent(np.arange(0.5, 2.01, 0.01), 'step_factor')
        
        # ========== 第二步：定义隶属度函数 ==========
        self._define_membership_functions()
        
        # ========== 第三步：定义模糊规则 ==========
        self._define_fuzzy_rules()
        
        # ========== 创建控制系统 ==========
        self.ctrl_system = ctrl.ControlSystem(self.rules)
        self.controller = ctrl.ControlSystemSimulation(self.ctrl_system)
        
        print("✅ 模糊步长控制器初始化完成（动态适应模式）")
        print(f"   输入: Visibility(0-1), Improvement(-1~+1), Progress(0-1)")
        print(f"   输出: StepFactor(0.5-2.0) - 灵活动态调整")
    
    def _define_membership_functions(self):
        """定义隶属度函数（三角形/梯形）"""
        
        # 1️⃣ Visibility (可见度)：低、中、高
        # 🔥 提高"高可见度"的门槛：只有>0.75才算高，避免过早收敛
        self.visibility['low'] = fuzz.trapmf(self.visibility.universe, [0, 0, 0.4, 0.6])
        self.visibility['medium'] = fuzz.trimf(self.visibility.universe, [0.4, 0.6, 0.75])
        self.visibility['high'] = fuzz.trapmf(self.visibility.universe, [0.65, 0.75, 1.0, 1.0])
        
        # 2️⃣ Improvement (改进趋势)：负、零、正
        self.improvement['negative'] = fuzz.trapmf(self.improvement.universe, [-1, -1, -0.3, 0])
        self.improvement['zero'] = fuzz.trimf(self.improvement.universe, [-0.3, 0, 0.3])
        self.improvement['positive'] = fuzz.trapmf(self.improvement.universe, [0, 0.3, 1, 1])
        
        # 3️⃣ Progress (探索进度)：初期、中期、后期
        self.progress['early'] = fuzz.trapmf(self.progress.universe, [0, 0, 0.25, 0.5])
        self.progress['middle'] = fuzz.trimf(self.progress.universe, [0.25, 0.5, 0.75])
        self.progress['late'] = fuzz.trapmf(self.progress.universe, [0.5, 0.75, 1.0, 1.0])
        
        # 4️⃣ StepFactor (步长因子)：很小、小、中、大、很大
        # 动态适应模式：范围0.5-2.0，中心点1.0，变化灵活
        self.step_factor['very_small'] = fuzz.trapmf(self.step_factor.universe, [0.5, 0.5, 0.6, 0.8])    # 0.5-0.8
        self.step_factor['small'] = fuzz.trimf(self.step_factor.universe, [0.7, 0.85, 1.0])              # 中心0.85
        self.step_factor['medium'] = fuzz.trimf(self.step_factor.universe, [0.9, 1.0, 1.1])              # 中心1.0
        self.step_factor['large'] = fuzz.trimf(self.step_factor.universe, [1.0, 1.3, 1.6])               # 中心1.3
        self.step_factor['very_large'] = fuzz.trapmf(self.step_factor.universe, [1.4, 1.7, 2.0, 2.0])    # 1.4-2.0
    
    def _define_fuzzy_rules(self):
        """定义模糊规则（经验法则）"""
        
        self.rules = []
        
        # ========== 核心规则思想 ==========
        # 1. 初期 + 可见度低 → 大步长（快速探索）
        # 2. 后期 + 可见度高 → 小步长（精细调整）
        # 3. 改进快 → 保持/增大步长（趋势好）
        # 4. 改进慢 → 减小步长（需要精细搜索）
        
        # ========== 规则集（27条规则）==========
        
        # 📍 初期阶段（探索为主）
        # Rule 1: 初期 + 低可见度 + 正改进 → 很大步长（快速搜索）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['low'] & self.improvement['positive'],
            self.step_factor['very_large']
        ))
        
        # Rule 2: 初期 + 低可见度 + 零/负改进 → 很大步长（🔥改进不明显=需要大幅移动）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['low'] & self.improvement['zero'],
            self.step_factor['very_large']  # 从large→very_large
        ))
        
        # Rule 3: 初期 + 低可见度 + 负改进 → 很大步长（🔥快速离开当前区域）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['low'] & self.improvement['negative'],
            self.step_factor['very_large']  # 从medium→very_large
        ))
        
        # Rule 4: 初期 + 中可见度 + 正改进 → 大步长
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['medium'] & self.improvement['positive'],
            self.step_factor['large']
        ))
        
        # Rule 5: 初期 + 中可见度 + 零改进 → 大步长（🔥改进不明显需要探索）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['medium'] & self.improvement['zero'],
            self.step_factor['large']  # 从medium→large
        ))
        
        # Rule 6: 初期 + 中可见度 + 负改进 → 大步长（🔥改进下降需要大幅调整）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['medium'] & self.improvement['negative'],
            self.step_factor['large']  # 从small→large
        ))
        
        # Rule 7: 初期 + 高可见度 + 正改进 → 大步长（🔥趋势好，继续前进）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['high'] & self.improvement['positive'],
            self.step_factor['large']  # 从medium→large
        ))
        
        # Rule 8: 初期 + 高可见度 + 零改进 → 中步长（🔥可以尝试调整）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['high'] & self.improvement['zero'],
            self.step_factor['medium']  # 从small→medium
        ))
        
        # Rule 9: 初期 + 高可见度 + 负改进 → 中步长（🔥尝试微调）
        self.rules.append(ctrl.Rule(
            self.progress['early'] & self.visibility['high'] & self.improvement['negative'],
            self.step_factor['medium']  # 从very_small→medium
        ))
        
        # 📍 中期阶段（平衡探索与利用）
        # Rule 10: 中期 + 低可见度 + 正改进 → 大步长
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['low'] & self.improvement['positive'],
            self.step_factor['large']
        ))
        
        # Rule 11: 中期 + 低可见度 + 零改进 → 大步长（🔥需要探索）
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['low'] & self.improvement['zero'],
            self.step_factor['large']  # 从medium→large
        ))
        
        # Rule 12: 中期 + 低可见度 + 负改进 → 大步长（🔥改变策略）
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['low'] & self.improvement['negative'],
            self.step_factor['large']  # 从small→large
        ))
        
        # Rule 13: 中期 + 中可见度 + 正改进 → 中步长
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['medium'] & self.improvement['positive'],
            self.step_factor['medium']
        ))
        
        # Rule 14: 中期 + 中可见度 + 零改进 → 中步长
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['medium'] & self.improvement['zero'],
            self.step_factor['medium']
        ))
        
        # Rule 15: 中期 + 中可见度 + 负改进 → 小步长
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['medium'] & self.improvement['negative'],
            self.step_factor['small']
        ))
        
        # Rule 16: 中期 + 高可见度 + 正改进 → 小步长
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['high'] & self.improvement['positive'],
            self.step_factor['small']
        ))
        
        # Rule 17: 中期 + 高可见度 + 零改进 → 小步长
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['high'] & self.improvement['zero'],
            self.step_factor['small']
        ))
        
        # Rule 18: 中期 + 高可见度 + 负改进 → 很小步长
        self.rules.append(ctrl.Rule(
            self.progress['middle'] & self.visibility['high'] & self.improvement['negative'],
            self.step_factor['very_small']
        ))
        
        # 📍 后期阶段（精细调整为主）
        # Rule 19: 后期 + 低可见度 + 正改进 → 中步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['low'] & self.improvement['positive'],
            self.step_factor['medium']
        ))
        
        # Rule 20: 后期 + 低可见度 + 零改进 → 小步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['low'] & self.improvement['zero'],
            self.step_factor['small']
        ))
        
        # Rule 21: 后期 + 低可见度 + 负改进 → 很小步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['low'] & self.improvement['negative'],
            self.step_factor['very_small']
        ))
        
        # Rule 22: 后期 + 中可见度 + 正改进 → 小步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['medium'] & self.improvement['positive'],
            self.step_factor['small']
        ))
        
        # Rule 23: 后期 + 中可见度 + 零改进 → 小步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['medium'] & self.improvement['zero'],
            self.step_factor['small']
        ))
        
        # Rule 24: 后期 + 中可见度 + 负改进 → 很小步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['medium'] & self.improvement['negative'],
            self.step_factor['very_small']
        ))
        
        # Rule 25: 后期 + 高可见度 + 正改进 → 很小步长（精细调整）
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['high'] & self.improvement['positive'],
            self.step_factor['very_small']
        ))
        
        # Rule 26: 后期 + 高可见度 + 零改进 → 很小步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['high'] & self.improvement['zero'],
            self.step_factor['very_small']
        ))
        
        # Rule 27: 后期 + 高可见度 + 负改进 → 很小步长
        self.rules.append(ctrl.Rule(
            self.progress['late'] & self.visibility['high'] & self.improvement['negative'],
            self.step_factor['very_small']
        ))
    
    def compute_step_factor(self, visibility, improvement, progress, verbose=False):
        """
        计算步长调整因子
        
        Args:
            visibility: 目标可见度 (0-1)
            improvement: 改进趋势 (-1到+1)
            progress: 探索进度 (0-1)
            verbose: 是否打印详细信息
            
        Returns:
            step_factor: 步长调整因子 (0.3-1.6)
        """
        # 限制输入范围
        visibility = np.clip(visibility, 0, 1)
        improvement = np.clip(improvement, -1, 1)
        progress = np.clip(progress, 0, 1)
        
        # 输入到模糊控制器
        self.controller.input['visibility'] = visibility
        self.controller.input['improvement'] = improvement
        self.controller.input['progress'] = progress
        
        # 模糊推理 + 解模糊化
        self.controller.compute()
        
        # 获取输出
        step_factor = self.controller.output['step_factor']
        
        if verbose:
            print(f"   📊 模糊控制器输入:")
            print(f"      Visibility: {visibility:.3f} ({'低' if visibility < 0.4 else '中' if visibility < 0.6 else '高'})")
            print(f"      Improvement: {improvement:+.3f} ({'负' if improvement < -0.1 else '零' if improvement < 0.1 else '正'})")
            print(f"      Progress: {progress:.3f} ({'初期' if progress < 0.4 else '中期' if progress < 0.7 else '后期'})")
            print(f"   🎯 模糊控制器输出:")
            print(f"      StepFactor: {step_factor:.3f} (基准步长×{step_factor:.2f})")
        
        return step_factor



# ========== 辅助函数：从探索状态计算输入 ==========


def calculate_visibility(detection):
    """
    计算目标可见度 (0-1)
    
    基于：
    - 面积：大面积 → 高可见度
    - 置信度：高置信度 → 高可见度
    """
    if detection is None or not detection.get('found', False):
        return 0.0
    
    # 面积归一化（🔥提高阈值：15000像素²才算满分，避免过早认为可见度高）
    area_norm = np.clip(detection['area'] / 15000, 0, 1)
    
    # 置信度
    conf = detection['confidence']
    
    # 综合评分：60%面积 + 40%置信度
    visibility = 0.6 * area_norm + 0.4 * conf
    
    return float(np.clip(visibility, 0, 1))



def calculate_improvement(current_score, previous_scores, window=3):
    """
    计算改进趋势 (-1到+1)
    
    基于：
    - 最近几轮的score变化
    - 正数=上升趋势，负数=下降趋势
    """
    if len(previous_scores) == 0:
        return 0.0
    
    # 取最近window轮的平均score
    recent_scores = previous_scores[-window:] if len(previous_scores) >= window else previous_scores
    avg_score = np.mean(recent_scores)
    
    # 相对改进率
    if abs(avg_score) > 1e-6:
        improvement = (current_score - avg_score) / abs(avg_score)
    else:
        improvement = 0.0
    
    # 归一化到[-1, 1]
    return float(np.clip(improvement, -1, 1))



def calculate_progress(current_round, max_rounds):
    """
    计算探索进度 (0-1)
    
    进度 = 当前轮数 / 最大轮数
    """
    progress = current_round / max(max_rounds, 1)
    return float(np.clip(progress, 0, 1))


def calculate_convergence_factor(current_pos, start_pos, target_pos, k1=2.0):
    """
    收敛加速机制：基于垂直距离的步长缩放因子
    
    核心思想：
    - 当采样点偏离"起点→目标点"连线时，减小步长
    - 限制在低价值区域的探索，加速收敛
    
    Args:
        current_pos: 当前位置 [x, y, z] (numpy array)
        start_pos: 起点位置 [x, y, z] (numpy array)
        target_pos: 目标物体位置 [x, y, z] (numpy array)
        k1: 衰减系数，控制惩罚强度（默认2.0）
            - k1越大，惩罚越严重
            - k1越小，惩罚越宽松
    
    Returns:
        α: 缩放因子 (0-1)，α = e^(-k1 * D_line)
        其中D_line是当前点到起点-目标点连线的垂直距离
    
    Example:
        - 当前点在连线上：D_line=0 → α=1.0（无惩罚）
        - 当前点偏离10cm：D_line=0.1 → α=e^(-2*0.1)=0.82（轻度惩罚）
        - 当前点偏离20cm：D_line=0.2 → α=e^(-2*0.2)=0.67（中度惩罚）
        - 当前点偏离30cm：D_line=0.3 → α=e^(-2*0.3)=0.55（重度惩罚）
    """
    # 只考虑XY平面（忽略Z方向）
    current_xy = np.array(current_pos[:2])
    start_xy = np.array(start_pos[:2])
    target_xy = np.array(target_pos[:2])
    
    # 计算起点→目标点的方向向量
    line_vec = target_xy - start_xy
    line_length = np.linalg.norm(line_vec)
    
    if line_length < 1e-6:
        # 起点和目标点重合，无法定义连线，返回1.0
        return 1.0
    
    # 归一化方向向量
    line_vec_normalized = line_vec / line_length
    
    # 计算起点→当前点的向量
    point_vec = current_xy - start_xy
    
    # 计算当前点到连线的垂直距离（点到直线距离）
    # 方法：向量叉积的模 / 连线长度
    # 在2D中，叉积的模 = |x1*y2 - x2*y1|
    cross_product = abs(point_vec[0] * line_vec_normalized[1] - 
                       point_vec[1] * line_vec_normalized[0])
    
    # D_line就是垂直距离（米）
    D_line = cross_product
    
    # 计算缩放因子：α = e^(-k1 * D_line)
    alpha = np.exp(-k1 * D_line)
    
    return float(np.clip(alpha, 0, 1))


def calculate_direction_convergence_factor(
    direction_name,
    last_round_results,
    current_best_score,
    aggressive=False
):
    """
    🎯 基于Score梯度的方向级别收敛因子
    
    核心思想：
    - 上一轮该方向score提升大 → 该方向有潜力，保持大步长
    - 上一轮该方向score下降大 → 该方向价值低，减小步长或跳过
    
    ⚙️ 与模糊控制器的关系：
    - 模糊控制器：提供全局步长因子α（基于轮次、可见性、改进）
    - 本函数：提供方向级别步长因子β（基于各方向历史表现）
    - 最终步长 = 基准步长 × α(模糊) × β(方向)
    
    Args:
        direction_name: 方向名称，如'XY-0°', '中心点'等
        last_round_results: 上一轮所有方向的探索结果
            格式: [{'direction': 'XY-0°', 'score': 850, 'improvement': 50}, ...]
        current_best_score: 当前全局最佳score
        aggressive: 是否激进模式（更大的惩罚差异）
    
    Returns:
        beta: 方向收敛因子 (0.3-1.0)
            - 1.0: 该方向上轮表现优秀，全速探索
            - 0.8: 该方向上轮小幅改进，适度探索
            - 0.6: 该方向上轮无改进，减速探索
            - 0.4: 该方向上轮下降，大幅减速
            - 0.3: 该方向上轮大幅下降，最小步长
    
    Example:
        >>> # 第2轮，上一轮XY-0°方向score提升了50分
        >>> last_results = [
        ...     {'direction': 'XY-0°', 'score': 850, 'improvement': 50},
        ...     {'direction': 'XY-90°', 'score': 790, 'improvement': -10}
        ... ]
        >>> beta_0 = calculate_direction_convergence_factor('XY-0°', last_results, 800)
        >>> # beta_0 = 1.0 (改进6.25%，全速探索)
        >>> 
        >>> beta_90 = calculate_direction_convergence_factor('XY-90°', last_results, 800)
        >>> # beta_90 = 0.6 (下降1.25%，减速探索)
    """
    # 第一轮或没有历史数据：所有方向全速
    if not last_round_results or len(last_round_results) == 0:
        return 1.0
    
    # 查找上一轮该方向的结果
    last_result = None
    for r in last_round_results:
        if r['direction'] == direction_name:
            last_result = r
            break
    
    # 如果上一轮没有探索该方向，全速探索
    if last_result is None:
        return 1.0
    
    # 计算该方向的改进率（相对于当前全局最佳score）
    improvement = last_result.get('improvement', 0)
    improvement_rate = improvement / max(abs(current_best_score), 1e-6)
    
    # 映射改进率到方向收敛因子β
    if aggressive:
        # 激进模式：更大的区分度（奖励好方向，严惩差方向）
        if improvement_rate > 0.05:      # 改进>5%
            return 1.0  # 优秀方向，全速
        elif improvement_rate > 0.02:    # 改进2-5%
            return 0.9  # 良好方向，接近全速
        elif improvement_rate > 0:       # 改进0-2%
            return 0.7  # 一般方向，适度减速
        elif improvement_rate > -0.02:   # 轻微下降<2%
            return 0.5  # 微差方向，显著减速
        elif improvement_rate > -0.05:   # 下降2-5%
            return 0.4  # 差方向，大幅减速
        else:                            # 下降>5%
            return 0.3  # 很差方向，最小步长
    else:
        # 温和模式：较小的区分度（更宽容）
        if improvement_rate > 0.03:      # 改进>3%
            return 1.0  # 优秀方向
        elif improvement_rate > 0.01:    # 改进1-3%
            return 0.85 # 良好方向
        elif improvement_rate > 0:       # 改进0-1%
            return 0.75 # 一般方向
        elif improvement_rate > -0.02:   # 轻微下降<2%
            return 0.6  # 微差方向
        elif improvement_rate > -0.05:   # 下降2-5%
            return 0.5  # 差方向
        else:                            # 下降>5%
            return 0.4  # 很差方向


def calculate_direction_convergence_factor_exponential(
    direction_name,
    last_round_results,
    current_best_score,
    k=2.0
):
    """
    🎯 基于指数衰减的方向收敛因子（更平滑的惩罚）
    
    核心公式：
    - 改进方向（improvement_rate > 0）: β = 1.0（全速探索）
    - 下降方向（improvement_rate < 0）: β = e^(-k · |improvement_rate|)
    
    与离散版本的区别：
    - 离散版：阈值判断（0.03→1.0, 0.01→0.85, ...）
    - 指数版：连续衰减，惩罚更平滑
    
    Args:
        direction_name: 方向名称
        last_round_results: 上一轮结果
        current_best_score: 当前全局最佳score
        k: 衰减系数（默认2.0）
            - k=1.0: 温和惩罚
            - k=2.0: 平衡（推荐）
            - k=5.0: 严格惩罚
    
    Returns:
        beta: 方向收敛因子 (0.3-1.0)
    
    Example:
        改进+5%: β = 1.0 ✅
        改进+1%: β = 1.0 ✅
        下降-1%: β = e^(-2×0.01) = 0.98 ✅
        下降-3%: β = e^(-2×0.03) = 0.94
        下降-5%: β = e^(-2×0.05) = 0.90
        下降-10%: β = e^(-2×0.10) = 0.82
        下降-20%: β = e^(-2×0.20) = 0.67
    """
    # 第一轮或没有历史数据：所有方向全速
    if not last_round_results or len(last_round_results) == 0:
        return 1.0
    
    # 查找上一轮该方向的结果
    last_result = None
    for r in last_round_results:
        if r['direction'] == direction_name:
            last_result = r
            break
    
    # 如果上一轮没有探索该方向，全速探索
    if last_result is None:
        return 1.0
    
    # 计算该方向的改进率
    improvement = last_result.get('improvement', 0)
    improvement_rate = improvement / max(abs(current_best_score), 1e-6)
    
    # 指数衰减映射
    if improvement_rate >= 0:
        # 任何改进（包括0）都全速探索
        return 1.0
    else:
        # 下降方向：指数衰减惩罚
        # β = e^(-k · |improvement_rate|)
        beta = np.exp(-k * abs(improvement_rate))
        return float(np.clip(beta, 0.3, 1.0))  # 最小0.3，避免完全放弃


def calculate_adaptive_step_with_convergence(
    base_step_size,
    fuzzy_factor,
    current_pos,
    start_pos,
    target_pos,
    k1=2.0,
    use_convergence=True
):
    """
    综合计算自适应步长（模糊控制 + 收敛加速）
    
    最终步长 = 基准步长 × 模糊因子 × 收敛因子
    
    Args:
        base_step_size: 基准步长（米）
        fuzzy_factor: 模糊控制器输出的步长因子（0.3-2.0）
        current_pos: 当前位置 [x, y, z]
        start_pos: 探索起点位置 [x, y, z]
        target_pos: 目标物体位置 [x, y, z]
        k1: 收敛加速系数（默认2.0）
        use_convergence: 是否启用收敛加速（默认True）
    
    Returns:
        final_step: 最终步长（米）
        alpha: 收敛因子（用于调试）
    """
    if use_convergence:
        alpha = calculate_convergence_factor(current_pos, start_pos, target_pos, k1)
    else:
        alpha = 1.0
    
    final_step = base_step_size * fuzzy_factor * alpha
    
    return final_step, alpha


if __name__ == "__main__":
    # 测试示例
    print("="*70)
    print("🧪 模糊步长控制器测试")
    print("="*70)
    
    # 创建控制器
    fuzzy_ctrl = FuzzyStepController()
    
    # 测试场景
    test_cases = [
        # (visibility, improvement, progress, 预期)
        (0.2, 0.5, 0.1, "初期+低可见度+正改进 → 很大步长"),
        (0.5, 0.0, 0.5, "中期+中可见度+零改进 → 中步长"),
        (0.8, -0.3, 0.9, "后期+高可见度+负改进 → 很小步长"),
        (0.3, 0.2, 0.3, "初期偏后+低可见度+正改进 → 大步长"),
        (0.9, 0.1, 0.7, "后期+高可见度+正改进 → 很小步长"),
    ]
    
    print(f"\n📝 测试{len(test_cases)}个场景:\n")
    
    for i, (vis, imp, prog, desc) in enumerate(test_cases, 1):
        print(f"场景{i}: {desc}")
        step_factor = fuzzy_ctrl.compute_step_factor(vis, imp, prog, verbose=True)
        print(f"   ✅ 如果基准步长=10cm，实际步长={step_factor*10:.1f}cm")
        print()
    
    print("="*70)
    print("✅ 测试完成！")