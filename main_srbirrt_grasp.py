"""
SRBiRRT 版本的抓取算法，基于 main_adaptive_explore_grasp.py 修改。
"""

import os
import sys
import copy
import time
import numpy as np
import cv2
import torch
import spatialmath as sm
from scipy.spatial.transform import Rotation as R
import random

# 定义 Node 类
class Node:
    def __init__(self, angles, parent=None):
        self.angles = np.array(angles, dtype=float)
        self.parent = parent

# ==================== 路径设置 ====================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'utils'))
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

# ==================== UR5 环境与运动规划 ====================
from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv
from main_adaptive_with_mj_planners import plan_sc_birrt, plan_birrt, plan_rrt, is_collision_free

# ==================== GraspNet 推理 ====================
from graspnet_baseline.models.graspnet import GraspNet, pred_decode
from graspnet_baseline.utils.collision_detector import ModelFreeCollisionDetector
from graspnet_baseline.utils.data_utils import CameraInfo, create_point_cloud_from_depth_image
import open3d as o3d

# ==================== 检测 & 分割 ====================
from cv_process import segment_image, choose_model as sam_choose_model, process_sam_results

# ==================== SRBiRRT 路径规划 ====================
def plan_path_srbirrt(env, start_angles, goal_angles):
    """SRBiRRT 路径规划（基于已有 MuJoCo planner 的封装）。
    使用 `main_adaptive_with_mj_planners.py` 中的 planner（MuJoCo 实现），避免依赖 PyBullet。
    """
    print("🚀 开始 SRBiRRT（MuJoCo）轨迹规划（后台高速计算中...）")

    # 关节限制：使用保守默认值（UR5e 6-DOF）或根据 robot.dof 动态设置
    dof = getattr(env.robot, 'dof', None)
    if dof is None:
        dof = 6
    joint_limits = [(-np.pi, np.pi)] * dof

    def is_free(q):
        # q 可以是 ndarray 或 list
        return is_collision_free(env.mj_model, env.mj_data, env.joint_names, q, step=True)

    # 调用已有的平滑 BiRRT (SC-BiRRT) 作为 SRBiRRT 的实现
    path, t_plan = plan_sc_birrt(start_angles, goal_angles, is_free, joint_limits, step_size=0.03, max_iter=15000, max_time=20.0)

    if not path:
        print("⚠️ SRBiRRT（MuJoCo）未能找到路径。")
    else:
        print(f"✅ SRBiRRT（MuJoCo）完成，路径点数: {len(path)}，用时: {t_plan:.4f}s")
    return path, t_plan

# ==================== 主函数 ====================
def main():
    env = UR5GraspEnv()
    env.reset()

    # UR5e 是 6-DOF，使用 6 维起点/终点
    start_angles = [0.0, -0.9507, 2.0184, 0.2544, -1.5100, 0.0]
    goal_angles = [0.5, -0.95, 1.5, 0.25, -1.0, 0.1]

    raw_path, planning_time = plan_path_srbirrt(env, start_angles, goal_angles)
    print("规划路径:", raw_path)
    print("规划时间:", planning_time)

    # 将规划的关节轨迹下发到 MuJoCo 模型逐步执行
    try:
        from manipulator_grasp.utils import mj as mj_utils
        import mujoco
        if raw_path:
            for q in raw_path:
                for i, jn in enumerate(env.joint_names):
                    mj_utils.set_joint_q(env.mj_model, env.mj_data, jn, float(q[i]))
                mujoco.mj_forward(env.mj_model, env.mj_data)
                # 运行若干步以便仿真进展（可调整）
                for _ in range(5):
                    mujoco.mj_step(env.mj_model, env.mj_data)
    except Exception:
        pass

if __name__ == "__main__":
    main()