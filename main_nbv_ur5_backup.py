"""
NBV探索 + 抓取 统一脚本 (UR5版本)
======================================
从 adapt/ 目录中的 Panda 实现移植而来，适配 UR5 + MuJoCo 环境。

核心模块：
1. 模糊自适应步长控制器 (FuzzyStepController) → 来自 adapt/fuzzy_step_controller.py
2. 场景记忆管理器 (SceneMemoryManager) → 来自 adapt/SceneMemoryManager.py
3. 11方向NBV探索 (1中心 + 8XY + 2Z) → 来自 adapt/run_nbv_explore.py
4. LLM视觉推理 → 来自 main_llm_agent_adaptive.py
5. 抓取流水线 (YOLO→SAM→GraspNet→execute) → 来自 main_llm_agent_adaptive.py
6. 轨迹管理器 (TrajectoryManager) → 来自 main_llm_agent_adaptive.py（反向重放避免奇异点）

使用方式：
    python main_nbv_ur5.py
"""

import os
import sys
import numpy as np
import cv2
import torch
import base64
import time
import spatialmath as sm
import mujoco

# === 路径设置 ===
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'adapt'))

# === UR5 环境 + 抓取 ===
from main_yoloWorld_sam_check import (
    UR5GraspEnv, execute_grasp, get_and_process_data,
    generate_grasps, yolo_model
)
from manipulator_grasp.utils import mj
from cv_process import choose_model, process_sam_results
from llm_utils import client

# === 自适应模糊步长控制器 ===
try:
    from fuzzy_step_controller import (
        FuzzyStepController,
        calculate_visibility,
        calculate_improvement,
        calculate_progress,
    )
    FUZZY_AVAILABLE = True
    print("✅ 模糊步长控制器已加载（3输入27规则）")
except ImportError as e:
    FUZZY_AVAILABLE = False
    print(f"⚠️ 模糊控制器导入失败: {e}  →  pip install scikit-fuzzy")

# === 场景记忆管理器 ===
try:
    from SceneMemoryManager import SceneMemoryManager
    MEMORY_AVAILABLE = True
    print("✅ 场景记忆管理器已加载")
except ImportError as e:
    MEMORY_AVAILABLE = False
    print(f"⚠️ 场景记忆管理器导入失败: {e}")


# ======================= 工具函数 =======================

def encode_image_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def draw_boxes_on_image(img_rgb, results, save_path="nbv_detect.jpg"):
    """在图像上绘制 YOLO 检测框并保存"""
    img = img_rgb.copy()
    boxes_info = []
    for idx, r in enumerate(results):
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            conf = float(box.conf[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, f"{idx}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            boxes_info.append({
                'id': idx, 'box': [x1, y1, x2, y2],
                'conf': conf,
                'area': float((x2 - x1) * (y2 - y1))
            })
    cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return img, boxes_info


# ======================= 轨迹管理器 =======================

class TrajectoryManager:
    """记录来时路径 → 反向重放回退，绕开 IK 奇异点"""

    def __init__(self):
        self.trajectories = {}
        self.current_trajectory = []
        self.home_q = None
        self._current_name = "default"

    def set_home(self, q_home):
        self.home_q = q_home.copy()

    def start_recording(self, name="default"):
        self.current_trajectory = []
        self._current_name = name

    def record_point(self, q):
        self.current_trajectory.append(q.copy())

    def stop_recording(self):
        if self.current_trajectory:
            self.trajectories[self._current_name] = list(self.current_trajectory)
        return self._current_name

    def get_trajectory(self, name):
        return self.trajectories.get(name, [])


def replay_trajectory_reverse(env, traj_points, steps_per_point=15):
    """反向重放关节轨迹"""
    if not traj_points:
        return
    robot = env.robot
    reversed_points = list(reversed(traj_points))
    for pt in reversed_points:
        q_curr = robot.get_joint()
        for i in range(steps_per_point):
            t = (i + 1) / steps_per_point
            alpha = 3 * t**2 - 2 * t**3
            q_interp = q_curr + (pt - q_curr) * alpha
            action = np.zeros(7)
            action[:6] = q_interp
            env.step(action)
    print("[Trajectory] 反向重放完成")


def smooth_move_to_q(env, q_target, steps=200):
    """
    平滑关节空间插值移动到目标关节角。
    使用抛物线混合（Hermite）避免突然跳变 / 夹爪抽动。
    """
    robot = env.robot
    q_curr = robot.get_joint()
    for i in range(steps):
        t = (i + 1) / steps
        alpha = 3 * t**2 - 2 * t**3        # smooth ease-in-out
        q_interp = q_curr + (q_target - q_curr) * alpha
        action = np.zeros(7)
        action[:6] = q_interp
        env.step(action)


def smooth_move_to_pose(env, T_target, steps=200):
    """
    平滑移动到目标末端位姿（先 IK 再关节插值）。
    返回 True/False。
    """
    q_target = env.robot.ikine(T_target)
    if q_target is None:
        return False
    smooth_move_to_q(env, q_target, steps)
    return True


# ======================= 运动辅助 =======================

def move_camera_rel(env, dx, dy, dz, traj_mgr=None, record_name=None):
    """
    TCP 坐标系下相对运动（同 main_llm_agent_adaptive.py）。
    dx = 相机光轴方向（远离 / 靠近场景）
    dy = 相机水平方向（左 / 右）
    dz = 相机垂直方向（上 / 下）

    返回：SE3 增量矩阵 dT
    """
    robot = env.robot
    q = robot.get_joint()
    T_current = robot.fkine(q)

    dT = sm.SE3.Trans(dx, dy, dz)
    T_target = T_current * dT

    q_target = robot.ikine(T_target)
    if q_target is None:
        print(f"[Move] IK 失败 dx={dx:.3f} dy={dy:.3f} dz={dz:.3f}")
        return None

    if traj_mgr and record_name:
        traj_mgr.start_recording(record_name)

    q_curr = robot.get_joint()
    steps = 120
    for i in range(steps):
        t = (i + 1) / steps
        alpha = 3 * t**2 - 2 * t**3
        q_interp = q_curr + (q_target - q_curr) * alpha
        action = np.zeros(7)
        action[:6] = q_interp
        env.step(action)
        if traj_mgr and record_name and i % 4 == 0:
            traj_mgr.record_point(q_interp)

    if traj_mgr and record_name:
        traj_mgr.stop_recording()

    return dT


def reset_robot_only(env, q_home):
    """强制将机械臂关节重置到 q_home（不影响场景物体）"""
    for i, jn in enumerate(env.joint_names):
        joint_id = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        qpos_adr = env.mj_model.jnt_qposadr[joint_id]
        dof_adr = env.mj_model.jnt_dofadr[joint_id]
        env.mj_data.qpos[qpos_adr] = q_home[i]
        env.mj_data.qvel[dof_adr] = 0.0
    env.mj_data.ctrl[6] = 0.0
    env.mj_data.ctrl[:6] = q_home
    mujoco.mj_forward(env.mj_model, env.mj_data)
    env.robot.set_joint(q_home)
    mj.attach(env.mj_model, env.mj_data, "attach", "2f85", env.robot.fkine(q_home))
    for _ in range(20):
        action = np.zeros(7)
        action[:6] = q_home
        env.step(action)


def move_from_home(env, T_home, T_target, traj_mgr=None, record_name=None):
    """从 home 位姿出发，沿路径移动到 T_target"""
    robot = env.robot
    q_target = robot.ikine(T_target)
    if q_target is None:
        print("[MoveFromHome] IK 失败")
        return False

    if traj_mgr and record_name:
        traj_mgr.start_recording(record_name)

    q_curr = robot.get_joint()
    steps = 200
    for i in range(steps):
        t = (i + 1) / steps
        alpha = 3 * t**2 - 2 * t**3
        q_interp = q_curr + (q_target - q_curr) * alpha
        action = np.zeros(7)
        action[:6] = q_interp
        env.step(action)
        if traj_mgr and record_name and i % 5 == 0:
            traj_mgr.record_point(q_interp)

    if traj_mgr and record_name:
        traj_mgr.stop_recording()
    return True


# ======================= 检测 / Score =======================

def detect_objects(env, yolo_mdl, classes=None, conf_thres=0.15):
    """使用 YOLO 检测当前视野物体，返回 (annotated_img_rgb, boxes_info, results)"""
    if classes:
        yolo_mdl.set_classes(classes)
    imgs = env.render()
    rgb = imgs['img']
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    results = yolo_mdl.predict(bgr, conf=conf_thres, verbose=False)
    img_ann, boxes = draw_boxes_on_image(rgb, results)
    return img_ann, boxes, results


def calculate_score(detection_boxes, round_start_pos=None, current_pos=None):
    """
    Score = Σ(√area × 5 + conf × 300) - movement × 200
    与 adapt/run_nbv_explore.py 保持一致
    """
    if not detection_boxes:
        return -999.0
    vis_score = sum(np.sqrt(b['area']) * 5.0 for b in detection_boxes)
    conf_score = sum(b['conf'] * 300.0 for b in detection_boxes)
    move_score = 0.0
    if round_start_pos is not None and current_pos is not None:
        dist = np.linalg.norm(np.array(current_pos) - np.array(round_start_pos))
        move_score = -dist * 200.0
    return vis_score + conf_score + move_score


# ======================= LLM 视觉推理 =======================

def llm_vision_reasoning(image_path, target_name, detected_objects,
                         last_feedback="", action_history=None):
    """
    与 main_llm_agent_adaptive.py 中的 llm_vision_reasoning 完全一致。
    返回格式：THOUGHT: ... ACTION: EXPLORE/GRASP/CLEAR ...
    """
    if action_history is None:
        action_history = []
    if not client:
        return "THOUGHT: No LLM client. ACTION: EXPLORE up"

    base64_img = encode_image_base64(image_path)
    num_obj = len(detected_objects)
    id_list = ", ".join([f"ID {i}" for i in range(num_obj)])

    history_str = ""
    if action_history:
        history_str = ("历史操作记录 (History):\n"
                       + "\n".join([f"- {h}" for h in action_history[-3:]]))

    prompt = f"""
    你是一个负责机器人高层控制的视觉大脑。你的唯一目标是：在当前视野中找到并抓取目标物体：'{target_name}'。
    你必须严格遵守"先确保可被执行器选中（被绿框单独框住）→再清障→最后抓取"的顺序。任何"盲抓"都禁止。

    {history_str}

    ======== 输入说明 ========
    1) 图中所有可被 YOLO 识别的物体已用绿色方框标出；每个框左上角数字为唯一 ID。
    2) **重要：标签名称不可靠且已去除。你必须依赖：**
       - 常识：目标通常的形状/材质/颜色/用途
       - 视觉特征：颜色、轮廓、纹理、反光、孔洞、按键、边缘等
       - 空间关系：遮挡、堆叠、压住、前后/上下/左右
    3) 当前视野内全部 ID 集合：[{id_list}]。

    ======== 核心原则 ========
    P0. 只有当目标满足以下 3 条，才允许 GRASP：
        (a) 目标在画面中清晰可见
        (b) 目标被某个绿色框单独框住
        (c) 目标没有被其他物体明显遮挡或紧贴干扰
    P1. 若目标未被单独框住 → CLEAR 或 EXPLORE
    P2. 若目标被框住但有遮挡 → 先 CLEAR
    P3. 若无法确定 → EXPLORE up

    ======== 探索方向选择 ========
    1) 画面上方/远处存在截断 → EXPLORE up
    2) 目标可能在画面左侧 → EXPLORE left
    3) 目标可能在画面右侧 → EXPLORE right
    4) 前方遮挡较多 → EXPLORE back
    5) 无信息 → EXPLORE up

    ======== 抓取策略 ========
    - 周围拥挤：TOP_DOWN
    - 侧面空旷：SIDE
    - 左侧空：LEFT；右侧空：RIGHT
    - 一端被压：从空的一端 FRONT / BACK

    ======== 输出格式（必须严格一致）========
    THOUGHT: <分析>
    ACTION: <CLEAR X | GRASP Y [STRATEGIES] | EXPLORE up/left/right/back>
    """

    if last_feedback:
        prompt += f"\n\n!!! CRITICAL FEEDBACK !!!\n{last_feedback}\nDO NOT REPEAT THE SAME MISTAKE."

    try:
        resp = client.chat.completions.create(
            model="gpt-5.2-chat-latest",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                ]
            }],
            max_tokens=400,
            temperature=0.0,
        )
        content = resp.choices[0].message.content.strip()
        if not content:
            return "THOUGHT: Empty. ACTION: EXPLORE up"
        return content
    except Exception as e:
        print(f"[LLM Error] {e}")
        return "THOUGHT: Error. ACTION: EXPLORE up"


def parse_llm_action(llm_response):
    """
    解析 LLM 输出
    返回 (action_type, action_detail, strategies)
      action_type: EXPLORE / GRASP / CLEAR
      action_detail: 方向字符串 或 ID
      strategies: GRASP 策略列表

    兼容多种 LLM 输出格式：
      GRASP 0 TOP_DOWN
      GRASP ID 0 [TOP_DOWN]
      CLEAR ID 2
      EXPLORE up
    """
    import re

    action_line = ""
    for line in llm_response.split("\n"):
        if line.strip().upper().startswith("ACTION:"):
            action_line = line.strip()[len("ACTION:"):].strip()
            break
    if not action_line:
        return "EXPLORE", "up", []

    # 清理方括号
    action_line = action_line.replace("[", "").replace("]", "")
    # 去掉 "ID" 前缀（大小写不敏感）
    action_line = re.sub(r'\bID\s+', '', action_line, flags=re.IGNORECASE)

    parts = action_line.split()
    action_type = parts[0].upper() if parts else "EXPLORE"

    if action_type == "EXPLORE":
        direction = parts[1].lower() if len(parts) > 1 else "up"
        return "EXPLORE", direction, []
    elif action_type == "GRASP":
        target_id = 0
        strategies = []
        for p in parts[1:]:
            try:
                target_id = int(p)
            except ValueError:
                s = p.strip().upper()
                if s in ("TOP_DOWN", "SIDE", "LEFT", "RIGHT", "FRONT", "BACK"):
                    strategies.append(s)
        return "GRASP", target_id, strategies
    elif action_type == "CLEAR":
        clear_id = 0
        for p in parts[1:]:
            try:
                clear_id = int(p)
                break
            except ValueError:
                continue
        return "CLEAR", clear_id, []
    else:
        return "EXPLORE", "up", []


# ======================= 抓取流水线 =======================

def run_grasp_pipeline(env, target_box, strategies=None):
    """
    YOLO box → SAM mask → GraspNet → execute_grasp
    与 main_llm_agent_adaptive.py 保持一致
    返回 (success: bool, info: str)
    """
    robot = env.robot
    q_before = robot.get_joint()

    # 策略裁剪 box
    if strategies:
        x1, y1, x2, y2 = target_box
        mid_y = (y1 + y2) / 2
        if "FRONT" in strategies:
            target_box = [x1, mid_y, x2, y2]
        elif "BACK" in strategies:
            target_box = [x1, y1, x2, mid_y]

    torch.cuda.empty_cache()
    imgs = env.render()
    sam_pred = choose_model()
    sam_pred.set_image(imgs['img'])
    sam_results = sam_pred(bboxes=[target_box])
    _, mask = process_sam_results(sam_results)
    if mask is None:
        torch.cuda.empty_cache()
        return False, "SAM mask 为空"

    color_norm = imgs['img'].astype(np.float32) / 255.0
    end_points, cloud = get_and_process_data(color_norm, imgs['depth'], mask)
    gg = generate_grasps(end_points, cloud, visual=False)
    if gg is None:
        torch.cuda.empty_cache()
        return False, "GraspNet 未生成抓取"

    # --- 策略过滤 ---
    q_curr = robot.get_joint()
    T_wt = robot.fkine(q_curr)
    T_tc = sm.SE3(np.array([
        [-0., 0., -1., -0.098],
        [1., -0., -0., -0.],
        [-0., -1., -0., -0.047],
        [0., 0., 0., 1.],
    ]))
    T_wc = T_wt * T_tc * sm.SE3.Rx(np.pi)

    if strategies:
        filtered = []
        for i in range(len(gg)):
            n_co = gg.rotation_matrices[i][:, 0]
            n_wo = T_wc.R @ n_co
            z_w = n_wo[2]
            x_c = n_co[0]
            dirs = [s for s in strategies if s in ("TOP_DOWN", "SIDE", "LEFT", "RIGHT")]
            if dirs:
                ok = False
                for s in dirs:
                    if s == "TOP_DOWN" and z_w < -0.8:
                        ok = True
                    elif s == "SIDE" and abs(z_w) < 0.3:
                        ok = True
                    elif s == "LEFT" and x_c > 0.5:
                        ok = True
                    elif s == "RIGHT" and x_c < -0.5:
                        ok = True
                if ok:
                    filtered.append(i)
            else:
                filtered.append(i)
        if filtered:
            gg = gg[filtered]

    # Z 安全校验
    t_co = gg.translations[0]
    T_wo = T_wc * sm.SE3.Trans(t_co)
    grasp_z = T_wo.t[2]
    if grasp_z < 0.825:
        print(f"[Grasp] Z={grasp_z:.4f} 过低，放弃")
        torch.cuda.empty_cache()
        return False, f"Z 过低 {grasp_z:.4f}"

    print(f"[Grasp] 执行抓取 Z={grasp_z:.4f}")
    execute_grasp(env, gg)
    torch.cuda.empty_cache()
    return True, "OK"


# ======================= NBV 探索核心类 =======================

class NBVExplorerUR5:
    """
    NBV 探索器 ‒ UR5 版本
    移植自 adapt/run_nbv_explore.py (Panda 版本)

    核心功能：
    - 11 方向试探探索（1 中心 + 8 XY + 2 Z）
    - 模糊自适应步长（FuzzyStepController）
    - Early Stopping（Patience 机制）
    - 场景记忆（SceneMemoryManager）
    - LLM 视觉推理 + 抓取决策
    - TrajectoryManager 防奇异点
    """

    # ---- 探索方向映射（LLM 输出 → TCP 偏移）----
    DIRECTION_MAP = {
        'up':    (0.0,  0.0, -0.01),     # TCP-Z 负 = 世界上移
        'down':  (0.0,  0.0,  0.01),
        'left':  (0.0,  0.01, 0.0),      # TCP-Y 正 = 世界左移
        'right': (0.0, -0.01, 0.0),
        'back':  (-0.01, 0.0, 0.0),      # TCP-X 负 = 远离场景
        'forward': (0.01, 0.0, 0.0),
    }

    def __init__(self, env, target_name,
                 scene_file='scene_llm_explore.xml',
                 base_step=0.06,          # 基准步长 6cm
                 max_rounds=12,
                 min_rounds=3,
                 patience=3,
                 rel_tol=0.01,
                 yolo_classes=None):
        self.env = env
        self.target_name = target_name
        self.base_step = base_step
        self.max_rounds = max_rounds
        self.min_rounds = min_rounds
        self.patience = patience
        self.rel_tol = rel_tol

        # YOLO 类别
        if yolo_classes:
            yolo_model.set_classes(yolo_classes)
        else:
            yolo_model.set_classes([
                'bottle', 'remote control', 'spray can', 'marker',
                'pen', 'cup', 'mouse', 'object'
            ])

        # 轨迹管理器
        self.traj_mgr = TrajectoryManager()

        # 模糊控制器
        self.fuzzy = FuzzyStepController() if FUZZY_AVAILABLE else None

        # 场景记忆
        self.memory = SceneMemoryManager() if MEMORY_AVAILABLE else None

        # 状态
        self.action_history = []
        self.score_history = []
        self.best_score = -999.0
        self.best_boxes = []
        self.explore_transform_acc = sm.SE3()   # 累计探索变换
        self.q_home = None
        self.T_home = None

    # ============ 初始化 ============

    def init_robot(self):
        """复位机器人并记录 home"""
        env = self.env
        # 等待稳定
        settle_action = np.zeros(7)
        settle_action[:6] = env.robot.get_joint()
        for _ in range(500):
            env.step(settle_action)
        time.sleep(0.3)

        self.q_home = env.robot.get_joint().copy()
        self.T_home = env.robot.fkine(self.q_home)
        self.traj_mgr.set_home(self.q_home)
        self.explore_transform_acc = sm.SE3()

        print(f"[Init] Home q = {np.round(self.q_home, 3)}")
        print(f"[Init] Home TCP = {np.round(self.T_home.t, 4)}")

    # ============ 探索移动 ============

    def _explore_move(self, direction_str, step_factor=1.0):
        """
        按 LLM 给出的方向探索。
        使用 TCP 坐标系下相对运动 + 平滑关节插值。
        """
        base_dx, base_dy, base_dz = self.DIRECTION_MAP.get(direction_str, (0, 0, -0.01))
        dx = base_dx * step_factor * self.base_step / 0.01
        dy = base_dy * step_factor * self.base_step / 0.01
        dz = base_dz * step_factor * self.base_step / 0.01

        dT = sm.SE3.Trans(dx, dy, dz)
        self.explore_transform_acc = self.explore_transform_acc * dT
        T_target = self.T_home * self.explore_transform_acc

        # 检查 IK
        q_target = self.env.robot.ikine(T_target)
        if q_target is None:
            print(f"[Explore] IK 不可达，回退")
            self.explore_transform_acc = self.explore_transform_acc * dT.inv()
            return False

        # 平滑插值移动（不硬重置）
        self.traj_mgr.start_recording("explore")
        smooth_move_to_q(self.env, q_target, steps=200)
        self.traj_mgr.record_point(self.env.robot.get_joint())
        self.traj_mgr.stop_recording()

        # 稳定
        settle = np.zeros(7)
        settle[:6] = self.env.robot.get_joint()
        for _ in range(80):
            self.env.step(settle)
        time.sleep(0.15)
        return True

    # ============ 11方向探测 (NBV 核心) ============

    def _probe_directions(self, step_factor=1.0):
        """
        11 方向试探：记录当前位姿 → 逐方向平滑移动+检测 → 平滑回退。
        全程使用关节空间平滑插值，不做硬重置，避免夹爪抽动。
        返回 (best_direction_name, best_score, round_results)
        """
        # 记录出发状态
        acc_before = sm.SE3(self.explore_transform_acc.A.copy())
        q_start = self.env.robot.get_joint().copy()
        T_start = self.env.robot.fkine(q_start)
        start_tcp = T_start.t.copy()

        xy_step = self.base_step * step_factor
        z_step = 0.05 * step_factor       # Z 方向较小

        # 11 个方向: 中心 + 8 XY + 2 Z
        directions = [(0, 0, 0, "中心点")]
        for i in range(8):
            angle = i * np.pi / 4
            dx_tcp = np.cos(angle) * xy_step
            dy_tcp = np.sin(angle) * xy_step
            directions.append((dx_tcp, dy_tcp, 0, f"XY-{i*45}°"))
        directions.append((0, 0, z_step, f"Z+{z_step*100:.0f}cm"))
        directions.append((0, 0, -z_step, f"Z-{z_step*100:.0f}cm"))

        round_results = []

        for dx, dy, dz, name in directions:
            # 跳过中心点的实际移动
            if name != "中心点":
                dT = sm.SE3.Trans(dx, dy, dz)
                test_acc = acc_before * dT
                T_test = self.T_home * test_acc

                q_test = self.env.robot.ikine(T_test)
                if q_test is None:
                    continue

                # 平滑移动到测试位姿
                smooth_move_to_q(self.env, q_test, steps=120)

                # 稳定
                settle = np.zeros(7)
                settle[:6] = self.env.robot.get_joint()
                for _ in range(40):
                    self.env.step(settle)

            # 检测
            _, boxes, _ = detect_objects(self.env, yolo_model)
            tcp_now = self.env.robot.fkine(self.env.robot.get_joint()).t
            score = calculate_score(boxes, start_tcp, tcp_now)

            round_results.append({
                'direction': name,
                'score': score,
                'boxes': boxes,
                'improvement': score - self.best_score,
            })
            print(f"   [{name}] score={score:.1f}  Δ={score - self.best_score:+.1f}  "
                  f"objs={len(boxes)}")

            # 平滑回到出发点
            if name != "中心点":
                smooth_move_to_q(self.env, q_start, steps=120)
                settle = np.zeros(7)
                settle[:6] = self.env.robot.get_joint()
                for _ in range(30):
                    self.env.step(settle)

        if not round_results:
            return None, -999, []

        best = max(round_results, key=lambda r: r['score'])
        return best['direction'], best['score'], round_results

    # ============ 执行最佳方向的正式移动 ============

    def _apply_best_direction(self, direction_name, step_factor=1.0):
        """把选中的方向真正写入 explore_transform_acc，平滑移动"""
        xy_step = self.base_step * step_factor
        z_step = 0.05 * step_factor

        if direction_name == "中心点":
            return True  # 不动

        if direction_name.startswith("XY-"):
            angle_deg = int(direction_name.split("-")[1].replace("°", ""))
            angle = np.deg2rad(angle_deg)
            dx = np.cos(angle) * xy_step
            dy = np.sin(angle) * xy_step
            dz = 0.0
        elif direction_name.startswith("Z+"):
            dx, dy, dz = 0, 0, z_step
        elif direction_name.startswith("Z-"):
            dx, dy, dz = 0, 0, -z_step
        else:
            return False

        dT = sm.SE3.Trans(dx, dy, dz)
        self.explore_transform_acc = self.explore_transform_acc * dT
        T_target = self.T_home * self.explore_transform_acc

        q_t = self.env.robot.ikine(T_target)
        if q_t is None:
            self.explore_transform_acc = self.explore_transform_acc * dT.inv()
            return False

        # 平滑移动 + 记录轨迹
        self.traj_mgr.start_recording("explore")
        smooth_move_to_q(self.env, q_t, steps=200)
        self.traj_mgr.record_point(self.env.robot.get_joint())
        self.traj_mgr.stop_recording()

        settle = np.zeros(7)
        settle[:6] = self.env.robot.get_joint()
        for _ in range(80):
            self.env.step(settle)
        time.sleep(0.15)
        return True

    # ============ 抓取 & 回退 ============

    def _do_grasp(self, target_id, boxes, strategies):
        """执行抓取 → 反向重放平滑回退"""
        if target_id >= len(boxes):
            return False, "ID 超出范围"
        box = boxes[target_id]['box']
        try:
            success, info = run_grasp_pipeline(self.env, box, strategies)
        except Exception as e:
            print(f"[Grasp] 异常: {e}")
            success, info = False, str(e)
        # 抓取后通过轨迹反向重放回退
        traj = self.traj_mgr.get_trajectory("explore")
        if traj:
            print("[PostGrasp] 反向重放回退...")
            replay_trajectory_reverse(self.env, traj)
        # 最后平滑回 home
        smooth_move_to_q(self.env, self.q_home, steps=300)
        self.explore_transform_acc = sm.SE3()
        return success, info

    def _do_clear(self, clear_id, boxes):
        """清障：抓起干扰物 → 扔到旁边 → 平滑回 home"""
        if clear_id >= len(boxes):
            return False
        box = boxes[clear_id]['box']
        try:
            success, info = run_grasp_pipeline(self.env, box, ["TOP_DOWN"])
        except Exception as e:
            print(f"[Clear] 异常: {e}")
            success = False
        # 反向重放 + 平滑回 home
        traj = self.traj_mgr.get_trajectory("explore")
        if traj:
            replay_trajectory_reverse(self.env, traj)
        smooth_move_to_q(self.env, self.q_home, steps=300)
        self.explore_transform_acc = sm.SE3()
        return success

    # ============ 主循环 ============

    def run(self):
        """
        主执行循环 —— 融合 NBV 探索 + LLM 决策 + 模糊自适应步长 + 抓取

        流程：
        1. 初始检测 + LLM 判断
        2. 若 EXPLORE → 11 方向试探 → 选最佳 → 模糊控制步长 → 移动 → 记忆
        3. 若 GRASP → 执行抓取
        4. 若 CLEAR → 清障 → 回到探索
        5. Early Stopping：连续 patience 轮无显著改进则停止探索
        """
        print("\n" + "=" * 70)
        print(f"🚀 NBV-UR5 统一探索+抓取 (目标: {self.target_name})")
        print("=" * 70)

        self.init_robot()

        patience_counter = 0
        global_best_score = -999.0

        for round_idx in range(self.max_rounds):
            print(f"\n{'─'*60}")
            print(f"📍 第 {round_idx+1}/{self.max_rounds} 轮")
            print(f"{'─'*60}")

            # ---- 1. 检测 ----
            img_ann, boxes, results = detect_objects(self.env, yolo_model)
            tcp_now = self.env.robot.fkine(self.env.robot.get_joint()).t
            current_score = calculate_score(boxes, self.T_home.t if self.T_home else None, tcp_now)
            self.score_history.append(current_score)

            print(f"[Detect] 检测到 {len(boxes)} 个物体  score={current_score:.1f}")

            # 保存检测图
            detect_img_path = f"nbv_round_{round_idx+1}.jpg"
            cv2.imwrite(detect_img_path, cv2.cvtColor(img_ann, cv2.COLOR_RGB2BGR))

            # ---- 2. LLM 推理 ----
            llm_resp = llm_vision_reasoning(
                detect_img_path, self.target_name, boxes,
                action_history=self.action_history
            )
            print(f"[LLM] {llm_resp}")
            action_type, detail, strategies = parse_llm_action(llm_resp)
            self.action_history.append(f"Round{round_idx+1}: {action_type} {detail} {strategies}")

            # ---- 3. 场景记忆 ----
            if self.memory:
                llm_analysis = {
                    'analysis': llm_resp,
                    'object_detected': action_type == "GRASP",
                    'recommended_direction': detail if action_type == "EXPLORE" else None,
                }
                self.memory.record_scene(
                    position=tcp_now,
                    image=img_ann,
                    llm_analysis=llm_analysis,
                    round_num=round_idx + 1,
                )

            # ======== GRASP ========
            if action_type == "GRASP":
                target_id = detail
                print(f"\n🎯 GRASP ID={target_id}  strategies={strategies}")
                success, info = self._do_grasp(target_id, boxes, strategies)
                if success:
                    print("✅ 抓取成功！任务完成。")
                    break
                else:
                    print(f"❌ 抓取失败: {info}  继续探索...")
                    self.action_history[-1] += f" → FAIL({info})"
                continue

            # ======== CLEAR ========
            if action_type == "CLEAR":
                clear_id = detail
                print(f"\n🧹 CLEAR ID={clear_id}")
                self._do_clear(clear_id, boxes)
                self.action_history[-1] += " → cleared"
                continue

            # ======== EXPLORE ========
            print(f"\n🔍 EXPLORE 方向={detail}")

            # -- 模糊步长 --
            if self.fuzzy:
                visibility = calculate_visibility({
                    'found': len(boxes) > 0,
                    'area': max((b['area'] for b in boxes), default=0),
                    'confidence': max((b['conf'] for b in boxes), default=0),
                })
                improvement = calculate_improvement(
                    current_score,
                    self.score_history[:-1] if len(self.score_history) > 1 else [],
                    window=3,
                )
                progress = calculate_progress(round_idx + 1, self.max_rounds)
                step_factor = self.fuzzy.compute_step_factor(
                    visibility, improvement, progress, verbose=(round_idx == 0)
                )
                print(f"[Fuzzy] vis={visibility:.2f} imp={improvement:+.2f} "
                      f"prog={progress:.2f} → factor={step_factor:.2f}")
            else:
                step_factor = 1.0

            # -- 11 方向试探 --
            print(f"\n🧭 11 方向试探 (step_factor={step_factor:.2f}) ...")
            best_dir, best_dir_score, probe_results = self._probe_directions(step_factor)
            if best_dir is None:
                print("⚠️ 所有方向不可达，尝试 LLM 方向")
                self._explore_move(detail, step_factor)
                continue

            print(f"[Probe] 最佳方向: {best_dir}  score={best_dir_score:.1f}")

            # 如果 probe 最佳 score 比 LLM 方向更好，采用 probe 结果
            # 否则使用 LLM 建议方向
            if best_dir_score > current_score:
                print(f"[Decision] 采用 probe 最佳方向 {best_dir}")
                self._apply_best_direction(best_dir, step_factor)
            else:
                print(f"[Decision] probe 无改善，使用 LLM 方向 {detail}")
                self._explore_move(detail, step_factor)

            # 更新 best
            if best_dir_score > self.best_score:
                self.best_score = best_dir_score

            # -- Early Stopping --
            if abs(global_best_score) > 1e-6:
                rel_imp = (best_dir_score - global_best_score) / abs(global_best_score)
            else:
                rel_imp = 1.0 if best_dir_score > 0 else 0.0

            if rel_imp >= self.rel_tol:
                patience_counter = 0
                global_best_score = best_dir_score
                print(f"[EarlyStop] 显著改进 {rel_imp*100:.1f}% → patience 重置")
            else:
                patience_counter += 1
                print(f"[EarlyStop] 无显著改进 → patience {patience_counter}/{self.patience}")

            if round_idx + 1 >= self.min_rounds and patience_counter >= self.patience:
                print(f"\n🛑 Early Stopping! 连续 {patience_counter} 轮无显著改进")
                # 停止探索后做一次 LLM 最终判断
                break

        # ---- 探索结束：最终一次检测+LLM 决策 ----
        print(f"\n{'='*60}")
        print("🏁 探索结束，最终检测 + LLM 决策")
        print(f"{'='*60}")
        img_ann, boxes, results = detect_objects(self.env, yolo_model)
        cv2.imwrite("nbv_final.jpg", cv2.cvtColor(img_ann, cv2.COLOR_RGB2BGR))

        final_resp = llm_vision_reasoning(
            "nbv_final.jpg", self.target_name, boxes,
            action_history=self.action_history
        )
        print(f"[LLM-Final] {final_resp}")
        act, det, strat = parse_llm_action(final_resp)
        if act == "GRASP":
            success, info = self._do_grasp(det, boxes, strat)
            print(f"{'✅ 最终抓取成功！' if success else f'❌ 最终抓取失败: {info}'}")
        else:
            print(f"[Final] LLM 未决定抓取 (action={act} {det})")

        # 保存记忆
        if self.memory:
            self.memory.save_memory()
            self.memory.print_summary()

        print("\n🏁 NBV-UR5 流程结束\n")


# ========================= main =========================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NBV探索+抓取 (UR5)")
    parser.add_argument('--target', type=str, default='驱蚊液',
                        help='目标物体名称')
    parser.add_argument('--scene', type=str, default='scene_llm_explore.xml',
                        help='场景文件')
    parser.add_argument('--max-rounds', type=int, default=12)
    parser.add_argument('--base-step', type=float, default=0.06,
                        help='基准步长（米）')
    parser.add_argument('--patience', type=int, default=3)
    args = parser.parse_args()

    # 创建环境
    print(f"\n📦 加载场景: {args.scene}")
    env = UR5GraspEnv(scene_file=args.scene)
    env.reset()

    # 创建探索器并运行
    explorer = NBVExplorerUR5(
        env=env,
        target_name=args.target,
        scene_file=args.scene,
        base_step=args.base_step,
        max_rounds=args.max_rounds,
        patience=args.patience,
        yolo_classes=[
            'bottle', 'remote control', 'spray can', 'marker',
            'pen', 'cup', 'mouse', 'object'
        ],
    )
    explorer.run()
