"""
自适应NBV探索 + GraspNet抓取 —— UR5e 一体化脚本
=================================================

整合 adapt/ 目录中的核心算法：
  • 11方向试探搜索 (center + 8XY + 2Z)
  • 简化版模糊步长控制器 (1输入5规则)
  • Early Stopping (patience + rel_tol)
  • 高置信度直接触发抓取 (GRASP_CONF_THRESH)
  • Score = √area×5 + conf×300 - movement×200

探索完成后调用 main_yoloWorld_sam.py 的 GraspNet 流水线：
  detect → segment → pointcloud → GraspNet → execute_grasp

用法:
    conda activate mujoco_graspnet
    python main_adaptive_explore_grasp.py
"""

import os, sys, copy, time
import numpy as np
import cv2
import torch
import spatialmath as sm
from scipy.spatial.transform import Rotation as R

# ==================== 路径设置 ====================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'utils'))
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

# ==================== UR5 环境与运动规划 ====================
from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv
from manipulator_grasp.arm.motion_planning import *
from manipulator_grasp.utils import mj as mj_utils
import mujoco
import planners

# ==================== GraspNet 推理 ====================
from graspnet import GraspNet, pred_decode
from graspnetAPI import GraspGroup
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image
import open3d as o3d

# ==================== 检测 & 分割 ====================
from cv_process import segment_image, choose_model as sam_choose_model, process_sam_results

# ==================== 视频录制 ====================
VIDEO_RECORD = True                    # 是否录制 D435 视角视频（末端 D435 相机）
VIDEO_FPS    = 30                      # 输出视频帧率
VIDEO_SKIP   = 2                       # 每隔 N 个 step 录一帧（2=较流畅）

class VideoRecorder:
    """全局视角视频录制器 — 录制 viewer 当前 Free 视角"""
    def __init__(self, env, fps=30, skip=2, enabled=True):
        self.env = env
        self.fps = fps
        self.skip = skip
        self.enabled = enabled
        self.frames = []
        self._step_count = 0

    def capture(self):
        """每次 env.step 后调用，按 skip 间隔采集全局视角帧"""
        if not self.enabled:
            return
        self._step_count += 1
        if self._step_count % self.skip == 0:
            try:
                frame = self.env.render_global()
                if frame is not None:
                    self.frames.append(frame.copy())
            except Exception:
                pass

    def capture_hold(self, n_frames=15):
        """在关键时刻多录几帧（如停顿观察）"""
        if not self.enabled:
            return
        for _ in range(n_frames):
            try:
                frame = self.env.render_global()
                if frame is not None:
                    self.frames.append(frame.copy())
            except Exception:
                pass

    def save(self, path='d435_recording.mp4'):
        """保存为 MP4（先写mp4v，再用ffmpeg转H.264保证兼容性）"""
        if not self.enabled or len(self.frames) == 0:
            print("[Video] ⚠️ 无帧可保存")
            return
        import subprocess, shutil
        h, w = self.frames[0].shape[:2]

        # 如果有 ffmpeg，先写临时文件再转码；否则直接写 mp4v
        has_ffmpeg = shutil.which('ffmpeg') is not None
        tmp_path = path + '.tmp.mp4' if has_ffmpeg else path

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(tmp_path, fourcc, self.fps, (w, h))
        for frame in self.frames:
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr)
        writer.release()

        if has_ffmpeg:
            try:
                subprocess.run([
                    'ffmpeg', '-y', '-i', tmp_path,
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    path
                ], capture_output=True, timeout=120)
                os.remove(tmp_path)
                print(f"[Video] ✅ 已保存 {len(self.frames)} 帧 → {path} (H.264, {len(self.frames)/self.fps:.1f}s)")
            except Exception as e:
                # ffmpeg 失败则保留 mp4v 版本
                os.rename(tmp_path, path)
                print(f"[Video] ⚠️ ffmpeg转码失败({e})，已保存 mp4v 版本 → {path}")
        else:
            print(f"[Video] ✅ 已保存 {len(self.frames)} 帧 → {path} ({len(self.frames)/self.fps:.1f}s)")

# 全局录制器（main中初始化）
video_recorder: VideoRecorder = None

# ==================== 配置参数 ====================
TARGET_CLASS = "remote controller"    # YOLO 目标类别 (与物体文件名一致)
PLANNER_TYPE = "sc-birrt"             # 默认规划器类型 (会被命令行参数覆盖)
SCENE_FILE   = "scene_llm_explore.xml"

# 探索参数（来自 adapt/run_nbv_explore.py）
BASE_STEP_SIZE    = 0.06              # 基准步长 6 cm
Z_STEP            = 0.07              # Z 方向步长 7 cm
MAX_ROUNDS        = 10                # 最大探索轮数
MIN_ROUNDS        = 3                 # 最小轮数
PATIENCE          = 4                 # Early Stopping patience
REL_TOL           = 0.01              # 相对改进阈值 1 %
GRASP_CONF_THRESH = 0.25              # YOLO 置信度 ≥ 此值 → 认为可以直接抓取

# 安全边界 —— 仅限制Z高度（防撞地面），XY方向由IK可达性自然约束
SAFE_Z_MIN, SAFE_Z_MAX = 0.08, 0.55      # Z 高度范围（地面场景，base在Z=0）
MAX_BLIND_ROUNDS = 5                      # 连续无检测时最多盲探索轮数
TABLE_CENTER = np.array([1.35, 0.80])     # 物体中心（盲探索前进方向）


# ╔═══════════════════════════════════════════════════════════╗
# ║            简化模糊步长控制器 (内嵌版)                      ║
# ╚═══════════════════════════════════════════════════════════╝
class SimpleFuzzyStepController:
    """
    1输入(quality) → 5规则 → 步长因子(0.5~2.0)
    借鉴 adapt/fuzzy_step_controller_simple.py，
    不依赖 scikit-fuzzy，使用分段线性插值实现。
    """

    def compute_step_factor(self, visibility: float, improvement: float,
                            progress: float = 0.0, verbose: bool = False) -> float:
        # quality = 0.6 × visibility + 0.4 × normalized_improvement
        imp_norm = (improvement + 1.0) / 2.0          # [-1,1] → [0,1]
        quality  = np.clip(0.6 * visibility + 0.4 * imp_norm, 0, 1)

        # 分段线性：quality → step_factor
        #   0.0 → 2.0  (very poor  → very large)
        #   0.25 → 1.5
        #   0.5 → 1.0
        #   0.75 → 0.75
        #   1.0 → 0.5
        xp = [0.0, 0.25, 0.5, 0.75, 1.0]
        fp = [2.0, 1.50, 1.0, 0.75, 0.5]
        step_factor = float(np.interp(quality, xp, fp))

        if verbose:
            print(f"   🧠 模糊控制: vis={visibility:.2f} imp={improvement:+.2f}"
                  f" → quality={quality:.2f} → factor={step_factor:.2f}")
        return step_factor


# ╔═══════════════════════════════════════════════════════════╗
# ║                辅助函数 — 可见度 / 改进 / 进度               ║
# ╚═══════════════════════════════════════════════════════════╝

def calc_visibility(det: dict) -> float:
    """目标可见度 0-1（来自 adapt/fuzzy_step_controller_simple.py）"""
    if det is None or not det.get('found'):
        return 0.0
    area = det.get('area', 0)
    conf = det.get('confidence', 0)
    return np.clip(0.6 * min(area / 10000.0, 1.0) + 0.4 * conf, 0, 1)


def calc_improvement(cur_score: float, history: list, window: int = 3) -> float:
    """改进趋势 -1~+1"""
    if len(history) == 0:
        return 0.0
    recent = history[-window:] if len(history) >= window else history
    avg = np.mean(recent)
    if avg == 0:
        return 0.0
    return float(np.clip((cur_score - avg) / abs(avg), -1, 1))


def calc_progress(cur_round: int, max_rounds: int) -> float:
    return cur_round / max(max_rounds, 1)


# ╔═══════════════════════════════════════════════════════════╗
# ║               Score 计算（v7权重）                          ║
# ╚═══════════════════════════════════════════════════════════╝

def calculate_score(detection: dict, pose_xyz: np.ndarray,
                    round_start_xyz: np.ndarray) -> float:
    """
    Score = √area × 5 + conf × 300 - movement × 200
    """
    if detection is None or not detection.get('found'):
        return -999.0
    area = detection.get('area', 0)
    conf = detection.get('confidence', 0)
    vis_score  = np.sqrt(max(area, 0)) * 5.0
    conf_score = conf * 300.0
    movement   = np.linalg.norm(pose_xyz - round_start_xyz) if round_start_xyz is not None else 0.0
    move_score = -movement * 200.0
    return vis_score + conf_score + move_score


# ╔═══════════════════════════════════════════════════════════╗
# ║                 安全检查                                    ║
# ╚═══════════════════════════════════════════════════════════╝

def is_safe(pos: np.ndarray) -> bool:
    """仅检查Z高度安全（防撞桌面/超臂展），XY方向由IK失败自然约束"""
    z = pos[2]
    if z < SAFE_Z_MIN or z > SAFE_Z_MAX:
        return False
    return True


# ╔═══════════════════════════════════════════════════════════╗
# ║           UR5e 笛卡尔运动辅助                               ║
# ╚═══════════════════════════════════════════════════════════╝

def move_cartesian_smooth(env: UR5GraspEnv, T_target: sm.SE3,
                          duration: float = 0.8, dt: float = 0.002):
    """
    用五次多项式笛卡尔轨迹规划，将 UR5e 从当前位姿平滑移动到 T_target。
    """
    robot = env.robot
    T_start = robot.fkine(robot.get_joint())

    pos_param  = LinePositionParameter(T_start.t, T_target.t)
    att_param  = OneAttitudeParameter(sm.SO3(T_start.R), sm.SO3(T_target.R))
    cart_param = CartesianParameter(pos_param, att_param)
    vel_param  = QuinticVelocityParameter(duration)
    traj_param = TrajectoryParameter(cart_param, vel_param)
    planner    = TrajectoryPlanner(traj_param)

    time_array   = [0.0, duration]
    time_cumsum  = np.cumsum(time_array)
    n_steps      = round(duration / dt) + 1
    times        = np.linspace(0.0, duration, n_steps)

    action = np.zeros(7)
    for t in times:
        if t == 0.0:
            continue
        for j in range(len(time_cumsum)):
            if t <= time_cumsum[j]:
                interp = planner.interpolate(t - time_cumsum[j - 1])
                if isinstance(interp, np.ndarray):
                    robot.move_joint(interp)
                    joint = interp
                else:
                    robot.move_cartesian(interp)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                if video_recorder:
                    video_recorder.capture()
                break


def get_tcp_pose(env: UR5GraspEnv) -> np.ndarray:
    """返回当前 TCP 位置 [x, y, z]"""
    q = env.robot.get_joint()
    T = env.robot.fkine(q)
    return np.array(T.t)


def get_tcp_SE3(env: UR5GraspEnv) -> sm.SE3:
    q = env.robot.get_joint()
    return env.robot.fkine(q)


# ╔═══════════════════════════════════════════════════════════╗
# ║                    YOLO 检测包装                            ║
# ╚═══════════════════════════════════════════════════════════╝

class TargetDetector:
    """复用 YOLO-World + SAM，对 UR5e 的 D435 图像做目标检测"""

    def __init__(self, target_class: str, use_sam: bool = True):
        self.target_class = target_class
        self.use_sam = use_sam

        # 加载 YOLO-World
        from ultralytics import YOLO
        model_path = os.path.join(ROOT_DIR, 'yolov8s-world.pt')
        self.yolo = YOLO(model_path)
        self.yolo.set_classes([target_class])
        print(f"✅ YOLO-World 已加载 → 目标: {target_class}")

        # 懒加载 SAM
        self.sam_predictor = None

    def detect(self, env: UR5GraspEnv) -> dict:
        """
        渲染 D435 图像 → YOLO 检测 → (可选) SAM 分割
        返回与 adapt/ 兼容的 dict:
          {found, confidence, bbox, area, area_type, mask, img_rgb}
        """
        cam = env.render()
        rgb = cam['img']            # shape (H,W,3) RGB
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        results = self.yolo.predict(bgr, conf=0.20, verbose=False)

        detections = []
        for res in results:
            for box in res.boxes:
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
                name = res.names[cls]
                if name == self.target_class:
                    xyxy = box.xyxy[0].cpu().numpy().tolist()
                    detections.append({'conf': conf, 'xyxy': xyxy})

        if not detections:
            return {'found': False, 'confidence': 0.0, 'bbox': None,
                    'area': 0.0, 'area_type': None, 'mask': None, 'img_rgb': rgb}

        best = max(detections, key=lambda d: d['conf'])
        x1, y1, x2, y2 = best['xyxy']
        bbox_area = (x2 - x1) * (y2 - y1)

        # SAM 精确分割
        mask = None
        area = bbox_area
        area_type = 'bbox'
        if self.use_sam:
            try:
                mask, area, area_type = self._sam_segment(rgb, best['xyxy'], bbox_area)
            except Exception as e:
                print(f"   ⚠️ SAM 失败: {e}，退化为 bbox")

        return {
            'found': True,
            'confidence': float(best['conf']),
            'bbox': best['xyxy'],
            'area': float(area),
            'area_type': area_type,
            'mask': mask,
            'img_rgb': rgb,
        }

    # ---- SAM 分割 ----
    def _sam_segment(self, rgb, xyxy, bbox_area):
        if self.sam_predictor is None:
            self.sam_predictor = sam_choose_model()
            print("   ✅ SAM 已加载")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.sam_predictor.set_image(rgb)
        sam_results = self.sam_predictor(bboxes=[xyxy])

        if sam_results and len(sam_results) > 0:
            _, mask_raw = process_sam_results(sam_results)
            if mask_raw is not None:
                mask_bin = (mask_raw > 0).astype(np.uint8)
                mask_area = float(np.sum(mask_bin))
                # 合理性：不超过 bbox 的 3 倍
                if mask_area <= bbox_area * 3.0:
                    if hasattr(self.sam_predictor, 'reset_image'):
                        self.sam_predictor.reset_image()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    return mask_bin, mask_area, 'sam_mask'

        # 退化
        if hasattr(self.sam_predictor, 'reset_image'):
            self.sam_predictor.reset_image()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None, bbox_area, 'bbox'


# ╔═══════════════════════════════════════════════════════════╗
# ║           NBV 探索器 (UR5e 专用)                           ║
# ╚═══════════════════════════════════════════════════════════╝

class UR5eNBVExplorer:
    """
    11-方向 NBV 探索（移植自 adapt/run_nbv_explore.py）
    底层使用 UR5e IK + 笛卡尔轨迹规划，而非 Panda 的 goto_cartesian。
    """

    def __init__(self, env: UR5GraspEnv, detector: TargetDetector):
        self.env = env
        self.detector = detector
        self.fuzzy = SimpleFuzzyStepController()

    # ----------------------------------------------------------
    def explore(self) -> dict:
        """
        主入口：从当前 TCP 位姿开始 NBV 探索。

        Returns:
            dict 包含:
              success, best_score, best_tcp_xyz,
              best_detection, final_img, final_mask,
              total_rounds, stopped_early
        """
        print("\n" + "=" * 70)
        print("🚀 UR5e 自适应 NBV 探索 (模糊步长 + Early Stopping)")
        print("=" * 70)
        print(f"   目标: {self.detector.target_class}")
        print(f"   基准步长: {BASE_STEP_SIZE*100:.1f} cm (XY), Z ±{Z_STEP*100:.1f} cm")
        print(f"   轮数范围: {MIN_ROUNDS}–{MAX_ROUNDS}")
        print(f"   Patience: {PATIENCE}, 改进阈值: {REL_TOL*100:.1f}%")
        print(f"   YOLO置信度 ≥ {GRASP_CONF_THRESH:.0%} → 直接抓取")
        print(f"   Score = √area×5 + conf×300 - movement×200")

        # ── 初始检测 ──
        tcp0 = get_tcp_pose(self.env)
        SE3_0 = get_tcp_SE3(self.env)     # 初始完整位姿（含朝向），用于回退
        round_start = tcp0.copy()
        det0 = self.detector.detect(self.env)

        best_score = calculate_score(det0, tcp0, round_start)
        best_det   = det0
        best_xyz   = tcp0.copy()
        best_img   = det0.get('img_rgb')
        best_mask  = det0.get('mask')

        if det0['found']:
            print(f"   ✅ 初始检测: conf={det0['confidence']:.3f} area={det0['area']:.0f}")
        else:
            print(f"   ⚠️  初始未检测到目标")
        print(f"   📊 初始 score: {best_score:.1f}")

        score_history = [best_score]
        global_best   = best_score
        patience_cnt  = 0

        stopped_early = False
        grasp_ready   = False     # 高置信度触发
        final_round = 0
        no_detect_count = 0       # 连续无检测轮数（盲探索计数）

        # 初始检测就满足抓取条件？
        if det0.get('found') and det0['confidence'] >= GRASP_CONF_THRESH:
            print(f"   🎯 初始置信度 {det0['confidence']:.3f} ≥ {GRASP_CONF_THRESH:.0%}，可直接抓取！")
            grasp_ready = True

        # ── 主循环 ──
        for rd in range(MAX_ROUNDS):
            if grasp_ready:
                break

            final_round = rd + 1

            # 动态步长
            vis = calc_visibility(best_det)
            imp = calc_improvement(best_score, score_history[:-1] if len(score_history) > 1 else [], window=3)
            prg = calc_progress(rd + 1, MAX_ROUNDS)
            factor = self.fuzzy.compute_step_factor(vis, imp, prg, verbose=(rd == 0))
            xy_step = BASE_STEP_SIZE * factor

            print(f"\n{'─'*70}")
            print(f"📍 第 {rd+1}/{MAX_ROUNDS} 轮  步长={xy_step*100:.1f}cm (×{factor:.2f})")
            print(f"{'─'*70}")

            # 当前 TCP
            cur_xyz = get_tcp_pose(self.env)
            cur_SE3 = get_tcp_SE3(self.env)
            round_start = cur_xyz.copy()

            # 构造 11 方向
            directions = self._build_directions(xy_step)

            # 逐方向试探
            round_results = []

            for idx, (dx, dy, dz, name) in enumerate(directions):
                new_pos = cur_xyz + np.array([dx, dy, dz])

                if not is_safe(new_pos):
                    if name in ('XY-0°', 'XY-180°', 'Z+7cm', 'Z-7cm'):  # 只对重要方向打日志
                        print(f"   ⚠️  {name}: 目标位置超出安全边界，跳过")
                    continue

                # 移动
                T_new = sm.SE3.Trans(new_pos) * sm.SE3(sm.SO3(cur_SE3.R))
                try:
                    move_cartesian_smooth(self.env, T_new, duration=0.4)
                except Exception as e:
                    print(f"   ❌ {name}: 运动失败 {e}")
                    continue

                # 检测
                det = self.detector.detect(self.env)
                actual_xyz = get_tcp_pose(self.env)

                if det['found']:
                    sc = calculate_score(det, actual_xyz, round_start)
                    improvement_val = sc - best_score
                    print(f"   ✅ {name}: conf={det['confidence']:.3f} area={det['area']:.0f}"
                          f" score={sc:.1f} (Δ{improvement_val:+.1f})")
                    round_results.append({
                        'name': name, 'xyz': actual_xyz.copy(),
                        'det': det, 'score': sc,
                    })
                    # 高置信度 → 直接标记可抓取，立即停止试探
                    if det['confidence'] >= GRASP_CONF_THRESH:
                        print(f"   🎯 {name}: 置信度 {det['confidence']:.3f} ≥ {GRASP_CONF_THRESH:.0%}，立即触发抓取！")
                        grasp_ready = True
                        # 不回起点了，直接留在这个好位置
                        break
                else:
                    print(f"   ❌ {name}: 未检测到")

                # 每个方向试探后回到本轮起点，防止累积漂移
                if name != "中心点":
                    T_ret = sm.SE3.Trans(cur_xyz) * sm.SE3(sm.SO3(cur_SE3.R))
                    try:
                        move_cartesian_smooth(self.env, T_ret, duration=0.3)
                    except Exception:
                        pass

            # 各方向试探后已逐个回到起点，无需额外回位

            # ── grasp_ready: 方向循环内已检测到高置信度，直接更新best并跳出 ──
            if grasp_ready and round_results:
                br = max(round_results, key=lambda r: r['score'])
                if br['score'] > best_score:
                    best_score = br['score']
                    best_det   = br['det']
                    best_xyz   = get_tcp_pose(self.env).copy()  # 当前就在好位置
                    best_img   = br['det'].get('img_rgb')
                    best_mask  = br['det'].get('mask')
                print(f"\n   🎯 高置信度触发，跳过剩余轮次直接抓取！")
                stopped_early = True
                break

            if not round_results:
                no_detect_count += 1
                if no_detect_count >= MAX_BLIND_ROUNDS:
                    print(f"   ⚠️  连续{MAX_BLIND_ROUNDS}轮盲探索仍无检测，停止探索")
                    break
                print(f"   🔍 本轮未检测到目标 (盲探索 {no_detect_count}/{MAX_BLIND_ROUNDS})")
                print(f"      线索分析: 视野中可能存在部分目标/色块，尝试向前推进或调整高度")

                # 盲探索策略：交替「向桌面中心前进」和「升高俯瞰」
                blind_pos = self._get_blind_explore_target(cur_xyz, xy_step, no_detect_count)
                blind_ok = False
                if blind_pos is not None:
                    T_blind = sm.SE3.Trans(blind_pos) * sm.SE3(sm.SO3(cur_SE3.R))
                    try:
                        move_cartesian_smooth(self.env, T_blind, duration=0.5)
                        new_xyz = get_tcp_pose(self.env)
                        print(f"      🔍 盲探索移动 → [{new_xyz[0]:.3f}, {new_xyz[1]:.3f}, {new_xyz[2]:.3f}]")
                        blind_ok = True
                    except Exception as e:
                        print(f"      ⚠️ 盲探索移动失败: {type(e).__name__}: {e}")

                if not blind_ok:
                    # 回退到初始位姿（安全位置），从那里重新开始
                    print(f"      🔄 回退到初始位姿 [{tcp0[0]:.3f}, {tcp0[1]:.3f}, {tcp0[2]:.3f}]")
                    T_home = sm.SE3.Trans(tcp0) * sm.SE3(sm.SO3(SE3_0.R))
                    try:
                        move_cartesian_smooth(self.env, T_home, duration=0.6)
                    except Exception:
                        # 关节空间回退
                        try:
                            robot = self.env.robot
                            q_init = np.array([-0.0, -0.9507, 2.0184, 0.2544, -1.51, 0.0])
                            robot.move_joint(q_init)
                            action = np.zeros(7)
                            action[:6] = q_init
                            for _ in range(200):
                                self.env.step(action)
                            print(f"      🔄 关节空间回退成功")
                        except Exception as e2:
                            print(f"      ❌ 回退也失败: {e2}")
                continue  # 进入下一轮，不break
            else:
                no_detect_count = 0  # 检测到目标，重置盲探索计数

            # 选最佳方向
            br = max(round_results, key=lambda r: r['score'])
            print(f"\n   📊 最佳方向: {br['name']}  score={br['score']:.1f}")

            # 高置信度 → 直接去最佳位置并触发抓取
            if br['det']['confidence'] >= GRASP_CONF_THRESH:
                print(f"   🎯 置信度 {br['det']['confidence']:.3f} ≥ {GRASP_CONF_THRESH:.0%}，准备抓取！")
                grasp_ready = True

            # Early Stopping 判定
            if abs(global_best) > 1e-6:
                rel_imp = (br['score'] - global_best) / abs(global_best)
            else:
                rel_imp = 1.0 if br['score'] > 0 else 0.0

            if rel_imp >= REL_TOL:
                patience_cnt = 0
                global_best = br['score']
                print(f"   ✅ 显著改进 {rel_imp*100:.2f}%")
            else:
                patience_cnt += 1
                print(f"   ⚠️  改进不显著 {rel_imp*100:.2f}% | patience={patience_cnt}/{PATIENCE}")

            # 移动到最佳
            T_best = sm.SE3.Trans(br['xyz']) * sm.SE3(sm.SO3(cur_SE3.R))
            try:
                move_cartesian_smooth(self.env, T_best, duration=0.5)
            except Exception:
                pass

            # 更新全局最佳
            if br['score'] > best_score:
                best_score = br['score']
                best_det   = br['det']
                best_xyz   = br['xyz'].copy()
                best_img   = br['det'].get('img_rgb')
                best_mask  = br['det'].get('mask')
                print(f"   🏆 全局最佳更新: {best_score:.1f}")

            score_history.append(best_score)

            # 停止检查
            if rd + 1 >= MIN_ROUNDS and patience_cnt >= PATIENCE:
                print(f"\n   🛑 Early Stopping! 连续{PATIENCE}轮无显著改进")
                stopped_early = True
                break

        # ── 回到全局最佳 ──
        print(f"\n🎯 探索结束，回到全局最佳位置 (score={best_score:.1f})")
        cur_SE3_final = get_tcp_SE3(self.env)
        T_final = sm.SE3.Trans(best_xyz) * sm.SE3(sm.SO3(cur_SE3_final.R))
        try:
            move_cartesian_smooth(self.env, T_final, duration=0.6)
        except Exception:
            pass

        # 总结
        print(f"\n{'='*70}")
        print(f"🎯 NBV 探索完成")
        print(f"{'='*70}")
        print(f"   总轮数: {final_round}/{MAX_ROUNDS}")
        print(f"   Early Stopping: {'是' if stopped_early else '否'}")
        print(f"   全局最佳 score: {best_score:.1f}")
        if best_det and best_det.get('found'):
            print(f"   conf={best_det['confidence']:.3f}  area={best_det['area']:.0f}")
        print(f"   最佳TCP位置: [{best_xyz[0]:.3f}, {best_xyz[1]:.3f}, {best_xyz[2]:.3f}]")

        return {
            'success':       best_det is not None and best_det.get('found', False),
            'best_score':    best_score,
            'best_tcp_xyz':  best_xyz,
            'best_detection': best_det,
            'final_img':     best_img,
            'final_mask':    best_mask,
            'total_rounds':  final_round,
            'stopped_early': stopped_early,
        }

    # ── 内部工具 ──

    @staticmethod
    def _build_directions(xy_step: float):
        """11 方向: 1 中心 + 8 XY + 2 Z"""
        dirs = [(0.0, 0.0, 0.0, "中心点")]
        for i in range(8):
            angle = i * np.pi / 4
            dx = np.cos(angle) * xy_step
            dy = np.sin(angle) * xy_step
            dirs.append((dx, dy, 0.0, f"XY-{i*45}°"))
        dirs.append((0.0, 0.0, +Z_STEP, f"Z+{Z_STEP*100:.0f}cm"))
        dirs.append((0.0, 0.0, -Z_STEP, f"Z-{Z_STEP*100:.0f}cm"))
        return dirs

    def _get_blind_explore_target(self, cur_xyz: np.ndarray, xy_step: float,
                                   no_detect_count: int) -> 'np.ndarray | None':
        """
        盲探索策略：未检测到目标时的启发式移动方向。

        思路：
          - 目标大概率在桌面上 → 优先朝桌面中心(TABLE_CENTER)前进
          - 交替配合高度变化以获得不同视角
          - 步长稍大（×1.5）以更快覆盖工作空间

        策略轮次:
          1: 向桌面中心前进（大步）
          2: 抬高（俯瞰可获更大视野）
          3: 继续向桌面中心前进
          4: 降低（靠近桌面看细节）
          5: 向桌面中心前进（最后一搏）
        """
        to_center = TABLE_CENTER - cur_xyz[:2]
        dist = np.linalg.norm(to_center)

        if dist > 0.01:
            fwd = to_center / dist
        else:
            fwd = np.array([1.0, 0.0])  # 已在中心 → 默认+x

        # 盲探索步长放大 3 倍以更快接近目标区域
        blind_step = xy_step * 3.0

        # 按轮次交替策略
        strategies = []
        if no_detect_count % 3 == 1:
            # 奇数轮：向前推进
            strategies.append(('前进', lambda: cur_xyz + np.array([fwd[0]*blind_step, fwd[1]*blind_step, 0.0])))
            strategies.append(('前进+抬高', lambda: cur_xyz + np.array([fwd[0]*blind_step*0.7, fwd[1]*blind_step*0.7, Z_STEP*0.5])))
        elif no_detect_count % 3 == 2:
            # 偶数轮：抬高
            strategies.append(('抬高', lambda: cur_xyz + np.array([0.0, 0.0, Z_STEP])))
            strategies.append(('前进+抬高', lambda: cur_xyz + np.array([fwd[0]*blind_step*0.5, fwd[1]*blind_step*0.5, Z_STEP*0.7])))
        else:
            # 前进+降低（接近桌面）
            strategies.append(('前进+降低', lambda: cur_xyz + np.array([fwd[0]*blind_step, fwd[1]*blind_step, -Z_STEP*0.3])))
            strategies.append(('前进', lambda: cur_xyz + np.array([fwd[0]*blind_step, fwd[1]*blind_step, 0.0])))

        for sname, calc_pos in strategies:
            new_pos = calc_pos()
            if is_safe(new_pos):
                print(f"      📐 策略: {sname}，目标→ [{new_pos[0]:.3f}, {new_pos[1]:.3f}, {new_pos[2]:.3f}]"
                      f" (距桌面中心 {np.linalg.norm(new_pos[:2]-TABLE_CENTER):.3f}m)")
                return new_pos

        return None


# ╔═══════════════════════════════════════════════════════════╗
# ║       GraspNet 流水线 (来自 main_yoloWorld_sam.py)         ║
# ╚═══════════════════════════════════════════════════════════╝

def get_and_process_data(color, depth, mask):
    """
    从 RGB / depth / mask 生成 GraspNet 输入（点云 + end_points）
    完全复用 main_yoloWorld_sam.py 的逻辑。
    """
    if isinstance(color, np.ndarray):
        c = color.astype(np.float32) / 255.0
    else:
        raise TypeError("color 应为 ndarray")

    d = depth if isinstance(depth, np.ndarray) else np.array(depth)
    wm = mask if isinstance(mask, np.ndarray) else np.array(mask)

    height, width = c.shape[:2]
    fovy = np.pi / 4               # 与 main_yoloWorld_sam.py 一致
    focal = height / (2.0 * np.tan(fovy / 2.0))
    cx, cy = width / 2.0, height / 2.0
    intrinsic = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])

    camera = CameraInfo(width, height, focal, focal, cx, cy, 1.0)
    cloud = create_point_cloud_from_depth_image(d, camera, organized=True)

    m = (wm > 0) & (d < 2.0)
    cloud_m = cloud[m]
    color_m = c[m]

    NUM_POINT = 3000
    n = len(cloud_m)
    if n == 0:
        raise ValueError("mask 内无有效点云！")
    if n >= NUM_POINT:
        idx = np.random.choice(n, NUM_POINT, replace=False)
    else:
        idx = np.concatenate([np.arange(n),
                              np.random.choice(n, NUM_POINT - n, replace=True)])

    cloud_s = cloud_m[idx]
    color_s = color_m[idx]

    cloud_o3d = o3d.geometry.PointCloud()
    cloud_o3d.points = o3d.utility.Vector3dVector(cloud_m.astype(np.float32))
    cloud_o3d.colors = o3d.utility.Vector3dVector(color_m.astype(np.float32))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cloud_t = torch.from_numpy(cloud_s[np.newaxis].astype(np.float32)).to(device)

    end_points = {'point_clouds': cloud_t, 'cloud_colors': color_s}
    return end_points, cloud_o3d


def generate_grasps(end_points, cloud, visual=False, env=None):
    """
    GraspNet 推理 + 碰撞检测 + NMS + 从上方抓取筛选
    （来自 main_yoloWorld_sam.py，增加 top-down 姿态偏好）
    """
    net = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
                   cylinder_radius=0.05, hmin=-0.02,
                   hmax_list=[0.01, 0.02, 0.03, 0.04], is_training=False)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    net.to(device)
    ckpt = torch.load(os.path.join(ROOT_DIR, 'logs', 'log_rs', 'checkpoint-rs.tar'))
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()

    with torch.no_grad():
        end_points = net(end_points)
        preds = pred_decode(end_points)
    gg = GraspGroup(preds[0].detach().cpu().numpy())

    # 碰撞检测
    mfc = ModelFreeCollisionDetector(np.asarray(cloud.points), voxel_size=0.01)
    col = mfc.detect(gg, approach_dist=0.05, collision_thresh=0.01)
    gg = gg[~col]

    gg.nms().sort_by_score()
    grasps = list(gg)
    if not grasps:
        print("⚠️  GraspNet 未产生可用抓取")
        return None

    # ── 纯按 GraspNet 分数选最佳抓取（不强制 top-down） ──
    grasps.sort(key=lambda g: g.score, reverse=True)
    best = grasps[0]
    print(f"[Grasp] ✅ 最佳抓取: score={best.score:.3f} (共{len(grasps)}个候选)")

    # 打印approach方向信息（调试用）
    if env is not None:
        try:
            robot = env.robot
            q_cur = robot.get_joint()
            T_wt  = robot.fkine(q_cur)
            T_tc_mujoco = sm.SE3(np.array([
                [-0.0, 0.0, -1.0, -0.098],
                [ 1.0,-0.0, -0.0, -0.0  ],
                [-0.0,-1.0, -0.0, -0.047],
                [ 0.0, 0.0,  0.0,  1.0  ],
            ]))
            T_gl_cv = sm.SE3.Rx(np.pi)
            T_tc = T_tc_mujoco * T_gl_cv
            T_wc = T_wt * T_tc
            approach_cam = best.rotation_matrix[:, 2]
            approach_world = T_wc.R @ approach_cam
            print(f"[Grasp]    approach世界系: [{approach_world[0]:.2f}, {approach_world[1]:.2f}, {approach_world[2]:.2f}]")
        except Exception:
            pass

    new_gg = GraspGroup()
    new_gg.add(best)

    if visual:
        grippers = new_gg.to_open3d_geometry_list()
        o3d.visualization.draw_geometries([cloud, *grippers])
    return new_gg


# ╔═══════════════════════════════════════════════════════════╗
# ║   简易 CEM 避障规划（固定 Z，仅优化 XY 偏移）              ║
# ╚═══════════════════════════════════════════════════════════╝

# 障碍球（与 scene_llm_explore.xml 一致，左右门型，臂从中间穿过）
# 门: 左球X=1.18, 右球X=1.52, 门缝 X∈[1.25, 1.45], 中心X=1.35
OBSTACLE_SPHERES = [
    {'center': np.array([1.20, 0.52, 0.33]), 'radius': 0.07},
    {'center': np.array([1.52, 0.55, 0.33]), 'radius': 0.07},
]


def cem_plan_avoid(start_xy, end_xy, z_fixed, n_wp=3,
                   n_samples=80, n_elite=8, n_iter=6):
    """
    极简 CEM 避障：固定 Z 高度，路径点沿一个方向做光滑弧形偏移。
    决策变量只有 1 个：峰值 X 偏移量（正=右绕，负=左绕）。
    每个路径点的偏移 = peak * sin(π·t)，形成平滑钟形弧。
    返回: (n_wp+2, 3) 的完整 3D 路径
    """
    best_cost, best_peak = float('inf'), 0.0
    mean_peak = 0.0
    sigma_peak = 0.12  # 初始 σ = 12cm

    for it in range(n_iter):
        peaks = np.random.randn(n_samples) * sigma_peak + mean_peak
        costs = np.zeros(n_samples)

        for si in range(n_samples):
            pk = peaks[si]
            pts = [start_xy.copy()]
            for j in range(n_wp):
                t = (j + 1) / (n_wp + 1)
                y_j = start_xy[1] * (1 - t) + end_xy[1] * t
                x_base = start_xy[0] * (1 - t) + end_xy[0] * t
                x_j = x_base + pk * np.sin(np.pi * t)  # 平滑弧形
                pts.append(np.array([x_j, y_j]))
            pts.append(end_xy.copy())
            pts = np.array(pts)

            c = 0.0
            # 障碍斥力（远离两侧球壁）
            for p in pts:
                for obs in OBSTACLE_SPHERES:
                    d = np.sqrt((p[0]-obs['center'][0])**2 +
                                (p[1]-obs['center'][1])**2 +
                                (z_fixed-obs['center'][2])**2) - obs['radius']
                    d = max(d, 0.005)
                    if d < 0.16:
                        c += 8.0 * (1.0/d - 1.0/0.16)**2
            # 门缝居中奖励：在门的Y附近时，X应该在门缝中心(1.35)
            gate_y = 0.55
            for p in pts:
                dy = abs(p[1] - gate_y)
                if dy < 0.15:  # 接近门时
                    gate_center_x = 0.5*(OBSTACLE_SPHERES[0]['center'][0]+OBSTACLE_SPHERES[1]['center'][0])
                    c += 2.0 * (p[0] - gate_center_x)**2
            # 路径长度
            for k in range(1, len(pts)):
                c += 2.0 * np.sum((pts[k] - pts[k-1])**2)
            costs[si] = c

        elite_idx = np.argsort(costs)[:n_elite]
        elite = peaks[elite_idx]
        mean_peak = np.mean(elite)
        sigma_peak = max(np.std(elite), 0.003)
        if costs[elite_idx[0]] < best_cost:
            best_cost = costs[elite_idx[0]]
            best_peak = elite[0]

    # 构建 3D 路径
    path = [np.array([start_xy[0], start_xy[1], z_fixed])]
    for j in range(n_wp):
        t = (j + 1) / (n_wp + 1)
        y_j = start_xy[1] * (1 - t) + end_xy[1] * t
        x_base = start_xy[0] * (1 - t) + end_xy[0] * t
        x_j = x_base + best_peak * np.sin(np.pi * t)
        path.append(np.array([x_j, y_j, z_fixed]))
    path.append(np.array([end_xy[0], end_xy[1], z_fixed]))
    path = np.array(path)

    direction = "→右绕" if best_peak > 0 else "←左绕"
    print(f"[CEM] ✅ 避障路径 ({len(path)} 点, Z={z_fixed:.2f}, "
          f"峰值偏移={best_peak:+.3f}m {direction}):")
    for i, p in enumerate(path):
        min_d = min(np.sqrt((p[0]-o['center'][0])**2+(p[1]-o['center'][1])**2+
                            (p[2]-o['center'][2])**2)-o['radius'] for o in OBSTACLE_SPHERES)
        print(f"   P{i}: [{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}]  障碍距={min_d:.3f}m")
    return path


# ╔═══════════════════════════════════════════════════════════╗
# ║        抓取执行 (来自 main_yoloWorld_sam.py)               ║
# ╚═══════════════════════════════════════════════════════════╝

def is_collision_free_mj(env, q):
    """ MuJoCo 环境碰撞检查回调 —— 仅检查机器人与环境的碰撞 """
    q_old = env.robot.get_joint()
    # 设到 q 处
    for i, jn in enumerate(env.joint_names):
        mj_utils.set_joint_q(env.mj_model, env.mj_data, jn, float(q[i]))
    mujoco.mj_forward(env.mj_model, env.mj_data)

    ncon = int(env.mj_data.ncon)
    robot_collision = False
    robot_keywords = ['ur5e', '2f85', 'bracket', 'camera', 'link', 'wrist', 'shoulder', 'forearm', 'base']

    if ncon > 0:
        for i in range(ncon):
            con = env.mj_data.contact[i]
            g1_name = env.mj_model.geom(con.geom1).name or f"geom_{con.geom1}"
            g2_name = env.mj_model.geom(con.geom2).name or f"geom_{con.geom2}"
            
            is_rob_g1 = any(kw in g1_name.lower() for kw in robot_keywords)
            is_rob_g2 = any(kw in g2_name.lower() for kw in robot_keywords)
            
            if is_rob_g1 and is_rob_g2:
                continue # 忽略自碰撞
            
            if is_rob_g1 or is_rob_g2:
                combined = (g1_name + g2_name).lower()
                if "base" in combined and "floor" in combined:
                    continue
                robot_collision = True
                break

    # 还原
    for i, jn in enumerate(env.joint_names):
        mj_utils.set_joint_q(env.mj_model, env.mj_data, jn, float(q_old[i]))
    mujoco.mj_forward(env.mj_model, env.mj_data)
    return not robot_collision

def execute_grasp(env: UR5GraspEnv, gg: GraspGroup):
    """
    8阶段抓取执行：
      1. (skip) 已在观测位  2. 接近  3. 抓取+闭爪
      4. 提升  5. 水平搬运  6. 下降+松爪  7. 抬爪  8. 回初始位
    完全复用 main_yoloWorld_sam.py 的 execute_grasp()。
    """
    robot = env.robot
    dt = 0.002

    # ── 坐标变换 ──
    q_cur = robot.get_joint()
    T_wt  = robot.fkine(q_cur)

    T_tc_mujoco = sm.SE3(np.array([
        [-0.0, 0.0, -1.0, -0.098],
        [ 1.0,-0.0, -0.0, -0.0  ],
        [-0.0,-1.0, -0.0, -0.047],
        [ 0.0, 0.0,  0.0,  1.0  ],
    ]))
    T_gl_cv = sm.SE3.Rx(np.pi)
    T_tc = T_tc_mujoco * T_gl_cv

    T_wc = T_wt * T_tc
    T_co = sm.SE3.Trans(gg.translations[0]) * sm.SE3(
        sm.SO3.TwoVectors(x=gg.rotation_matrices[0][:, 0],
                           y=gg.rotation_matrices[0][:, 1]))
    T_wo = T_wc * T_co

    print(f"\n[Grasp] T_wo 位置: {T_wo.t}")
    print(f"[Grasp] T_wo 姿态(RPY): {T_wo.rpy()}")

    action = np.zeros(7)
    q0 = robot.get_joint()

    # ── helper: 执行 planner 列表 ──
    def _run_planners(planners, durations):
        time_arr = [0.0] + list(durations)
        cumsum   = np.cumsum(time_arr)
        total    = sum(durations)
        n        = round(total / dt) + 1
        times    = np.linspace(0, total, n)
        for t in times:
            if t == 0.0:
                continue
            for j in range(len(cumsum)):
                if t <= cumsum[j]:
                    interp = planners[j - 1].interpolate(t - cumsum[j - 1])
                    if isinstance(interp, np.ndarray):
                        robot.move_joint(interp)
                        joint = interp
                    else:
                        robot.move_cartesian(interp)
                        joint = robot.get_joint()
                    action[:6] = joint
                    env.step(action)
                    if video_recorder:
                        video_recorder.capture()
                    break

    def _make_planner(T_a, T_b, dur):
        pp = LinePositionParameter(T_a.t, T_b.t)
        ap = OneAttitudeParameter(sm.SO3(T_a.R), sm.SO3(T_b.R))
        cp = CartesianParameter(pp, ap)
        vp = QuinticVelocityParameter(dur)
        tp = TrajectoryParameter(cp, vp)
        return TrajectoryPlanner(tp)

    # 2. 接近
    T1 = robot.get_cartesian()
    T2 = T_wo * sm.SE3(-0.1, 0, 0)
    p2 = _make_planner(T1, T2, 1.0)
    _run_planners([p2], [1.0])

    # 3. 到达抓取位 + 闭爪
    T3 = T_wo
    p3 = _make_planner(T2, T3, 1.0)
    _run_planners([p3], [1.0])
    for _ in range(1000):
        action[-1] = min(action[-1] + 0.2, 255)
        env.step(action)
        if video_recorder:
            video_recorder.capture()

    # 4. 提升
    T4 = sm.SE3.Trans(0, 0, 0.3) * T3
    p4 = _make_planner(T3, T4, 1.0)
    _run_planners([p4], [1.0])
    print(f"[Grasp] ✅ 提升完成 → {T4.t}")

    # 5. 搬运避障（支持 CEM 或 RRT 系列规划器）
    R_hold = sm.SO3(T4.R)              # 搬运全程保持姿态
    transport_z = T4.t[2]              # 搬运高度 ≈ 0.33
    start_xy = T4.t[:2].copy()         # 起点 XY
    end_xy   = np.array([1.40, 0.30])  # 终点 XY

    q_start_transport = robot.get_joint()

    # 搬运终点姿态（保持 T4 姿态，仅移动位置）
    T5_target = sm.SE3.Trans(end_xy[0], end_xy[1], transport_z) * sm.SE3(R_hold)
    q_goal_transport = robot.ikine(T5_target)

    if q_goal_transport is None:
        print("[Grasp] ⚠️ 搬运终点 IK 失败，尝试带 restPoses 重新计算...")
        q_goal_transport = robot.ikine(T5_target, q0=q_start_transport)

    # 1) 如果使用 CEM (原始逻辑)
    if PLANNER_TYPE.lower() == 'cem' or q_goal_transport is None:
        if q_goal_transport is None:
            print("[Grasp] ⚠️ 无法获取搬运终点关节角，强制退回 CEM 模式")
        cem_path = cem_plan_avoid(start_xy, end_xy, transport_z)
        T_prev = T4
        for wi in range(1, len(cem_path)):
            wp = cem_path[wi]
            T_next = sm.SE3.Trans(wp) * sm.SE3(R_hold)
            seg_dist = np.linalg.norm(wp - T_prev.t)
            seg_dur  = max(seg_dist / 0.08, 0.5)
            p_seg = _make_planner(T_prev, T_next, seg_dur)
            _run_planners([p_seg], [seg_dur])
            T_prev = T_next
    # 2) 如果使用 RRT / BiRRT / SC-BiRRT
    else:
        print(f"[Grasp] 🚀 使用 {PLANNER_TYPE} 进行搬运路径规划...")
        joint_limits = [(-np.pi, np.pi)] * len(q_start_transport)

        def collision_fn(q):
            return is_collision_free_mj(env, q)

        try:
            path, t_plan = planners.plan_by_model(
                PLANNER_TYPE, q_start_transport, q_goal_transport,
                joint_limits, collision_fn, max_iters=3000, step_size=0.10
            )

            if path and len(path) >= 2:
                print(f"[Grasp] ✅ {PLANNER_TYPE} 规划成功，路径点数: {len(path)}")
                # 执行关节空间路径
                for i in range(1, len(path)):
                    q_prev = np.array(path[i-1])
                    q_next = np.array(path[i])
                    # 简单线性插值一段时长
                    dist = np.linalg.norm(q_next - q_prev)
                    dur = max(dist * 1.5, 0.4)
                    jp = JointParameter(q_prev, q_next)
                    vp = QuinticVelocityParameter(dur)
                    tp = TrajectoryParameter(jp, vp)
                    _run_planners([TrajectoryPlanner(tp)], [dur])
            else:
                print(f"[Grasp] ⚠️ {PLANNER_TYPE} 规划失败或路径太短，尝试直连...")
                jp = JointParameter(np.array(q_start_transport), np.array(q_goal_transport))
                vp = QuinticVelocityParameter(2.0)
                _run_planners([TrajectoryPlanner(TrajectoryParameter(jp, vp))], [2.0])

        except Exception as e:
            print(f"[Grasp] ❌ 规划器执行异常: {e}")
            # 兜底直连
            jp = JointParameter(np.array(q_start_transport), np.array(q_goal_transport))
            _run_planners([TrajectoryPlanner(TrajectoryParameter(jp, QuinticVelocityParameter(2.0)))], [2.0])

    T_prev = robot.get_cartesian() # 统一更新 T_prev 供后续步骤使用
    T_final_transport = T_prev

    # 6. 下降
    T6 = sm.SE3.Trans(0, 0, -0.10) * T_prev
    p6 = _make_planner(T_prev, T6, 1.0)
    _run_planners([p6], [1.0])

    # 松爪
    for _ in range(1000):
        action[-1] = max(action[-1] - 0.2, 0)
        env.step(action)
        if video_recorder:
            video_recorder.capture()

    # 7. 抬爪到搬运高度
    T7 = sm.SE3.Trans(0, 0, 0.10) * T6
    p7 = _make_planner(T6, T7, 1.0)
    _run_planners([p7], [1.0])

    # 8. 回位：为了简单起见，这里我们直接让它回到 T4 高度再关节回 home
    print("[Grasp] 🔄 正在抬升并回位...")
    T8 = sm.SE3.Trans(0, 0, 0.3) * T7
    try:
        p8 = _make_planner(T7, T8, 1.0)
        _run_planners([p8], [1.0])
    except Exception:
        pass

    # 9. 从门外安全位置关节回初始
    q_end = robot.get_joint()
    jp = JointParameter(q_end, q0)
    vp8 = QuinticVelocityParameter(1.5)
    tp8 = TrajectoryParameter(jp, vp8)
    p8  = TrajectoryPlanner(tp8)
    _run_planners([p8], [1.5])

    print("[Grasp] ✅ 抓取执行完毕")


# ╔═══════════════════════════════════════════════════════════╗
# ║                         MAIN                              ║
# ╚═══════════════════════════════════════════════════════════╝

import argparse

def main():
    global PLANNER_TYPE, TARGET_CLASS
    
    parser = argparse.ArgumentParser(description="UR5e 自适应 NBV 探索 + GraspNet 抓取")
    parser.add_argument("--planner", type=str, default=PLANNER_TYPE, 
                        choices=["cem", "rrt", "sirrt", "birrt", "sc-birrt"],
                        help="选择搬运阶段的规划器 (默认: sc-birrt)")
    parser.add_argument("--target", type=str, default=TARGET_CLASS, help="YOLO 目标类别")
    args = parser.parse_args()

    PLANNER_TYPE = args.planner
    TARGET_CLASS = args.target

    print("=" * 70)
    print(f" UR5e 自适应 NBV 探索 + GraspNet 抓取 (Planner: {PLANNER_TYPE})")
    print("=" * 70)

    # 1. 环境初始化
    print("\n[1/5] 初始化 UR5e 环境...")
    env = UR5GraspEnv(scene_file=SCENE_FILE)
    env.reset()
    # 稳定
    for _ in range(500):
        env.step()
    print("   ✅ 环境就绪")

    # 初始化视频录制
    global video_recorder
    video_recorder = VideoRecorder(env, fps=VIDEO_FPS, skip=VIDEO_SKIP, enabled=VIDEO_RECORD)
    # 录几帧初始画面
    video_recorder.capture_hold(n_frames=30)

    # 2. 初始化检测器
    print("\n[2/5] 初始化 YOLO + SAM 检测器...")
    detector = TargetDetector(TARGET_CLASS, use_sam=True)

    # 3. NBV 探索
    print("\n[3/5] 开始 NBV 探索...")
    explorer = UR5eNBVExplorer(env, detector)
    result = explorer.explore()

    if not result['success']:
        print("\n❌ 探索失败：未找到目标，退出")
        env.close()
        return

    # 4. 在最佳观测位做检测+分割（单次渲染确保 color/depth/mask 对齐）
    print("\n[4/5] 复用检测器进行精确检测+分割...")

    # ── 只渲染一次 ──
    imgs = env.render()
    color_rgb = imgs['img']                                   # RGB
    color_bgr = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)    # BGR
    depth = imgs['depth']

    # ── 用已加载的 YOLO 检测（降低阈值避免遗漏） ──
    yolo_results = detector.yolo.predict(color_bgr, conf=0.05, verbose=False)
    yolo_dets = []
    for res in yolo_results:
        for box in res.boxes:
            conf_val = float(box.conf[0])
            cls_id   = int(box.cls[0])
            cls_name = res.names[cls_id]
            if cls_name == detector.target_class:
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                yolo_dets.append({'conf': conf_val, 'xyxy': xyxy})

    mask = None
    if yolo_dets:
        best = max(yolo_dets, key=lambda d: d['conf'])
        print(f"   ✅ YOLO 检测成功: conf={best['conf']:.3f}, bbox={[int(v) for v in best['xyxy']]}")

        # ── SAM 分割 ──
        try:
            if detector.sam_predictor is None:
                detector.sam_predictor = sam_choose_model()
                print("   ✅ SAM 已加载")
            detector.sam_predictor.set_image(color_rgb)
            sam_results = detector.sam_predictor(bboxes=[best['xyxy']])
            _, mask_raw = process_sam_results(sam_results)
            if mask_raw is not None:
                mask = mask_raw   # 已经是 0/255
                print(f"   ✅ SAM 分割成功")
            if hasattr(detector.sam_predictor, 'reset_image'):
                detector.sam_predictor.reset_image()
        except Exception as e:
            print(f"   ⚠️ SAM 异常: {e}")

        # ── SAM 失败则用 bbox 矩形 mask 兜底 ──
        if mask is None:
            print("   ⚠️ SAM 分割失败，使用 bbox 矩形 mask")
            x1, y1, x2, y2 = [int(v) for v in best['xyxy']]
            h, w = color_bgr.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = 255
    else:
        # YOLO 完全没检测到 → 最后兜底让用户点选
        print("   ⚠️ YOLO 未检测到目标，尝试 segment_image 手动选择...")
        mask = segment_image(color_bgr, target_class_name=TARGET_CLASS)

    # ── 释放检测模型显存 ──
    del detector
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if mask is None:
        print("❌ SAM 分割失败，无法生成抓取")
        env.close()
        return

    # 点云
    end_points, cloud = get_and_process_data(color_bgr, depth, mask)

    # GraspNet（传入env用于top-down筛选）
    gg = generate_grasps(end_points, cloud, visual=False, env=env)
    if gg is None:
        print("❌ GraspNet 未产生有效抓取")
        env.close()
        return

    # 5. 执行抓取
    print("\n[5/5] 执行抓取动作...")
    execute_grasp(env, gg)

    # 录几帧结束画面
    if video_recorder:
        video_recorder.capture_hold(n_frames=60)
        video_recorder.save(os.path.join(ROOT_DIR, 'd435_recording.mp4'))

    print("\n✅ 全流程完成！按 Ctrl+C 退出。")
    try:
        while True:
            env.step()
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    env.close()


if __name__ == '__main__':
    main()