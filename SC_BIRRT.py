import argparse
import random
import time
import os
import sys
import numpy as np
import mujoco
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None

# ==================== 路径设置 ====================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv
from manipulator_grasp.utils import mj as mj_utils
import planners

# 全局变量
env = None
joint_limits = []

def setup_environment():
    global env, joint_limits
    print("🚀 正在通过 MuJoCo 初始化 UR5e 环境...")
    # 使用通用场景
    env = UR5GraspEnv(scene_file="scene_llm_explore.xml") 
    env.reset()
    
    # 稳定一下
    for _ in range(100):
        env.step()
        
    # 获取关节限制 (UR5e: 6 DOF)
    # 我们根据 env.robot.dof 动态设置，通常是 6
    dof = env.robot.dof
    joint_limits = [(-np.pi, np.pi)] * dof
    print(f"✅ 环境就绪，Robot DOF: {dof}")

def is_collision_free_mj(q, verbose=False):
    """ MuJoCo 环境碰撞检查回调 —— 仅检查机器人相关的碰撞 """
    q_old = env.robot.get_joint()
    # 设到 q 处
    for i, jn in enumerate(env.joint_names):
        mj_utils.set_joint_q(env.mj_model, env.mj_data, jn, float(q[i]))
    mujoco.mj_forward(env.mj_model, env.mj_data)

    ncon = int(env.mj_data.ncon)
    robot_collision = False
    
    # 机器人相关的关键字
    robot_keywords = ['ur5e', '2f85', 'bracket', 'camera', 'link', 'wrist', 'shoulder', 'forearm', 'base']

    if ncon > 0:
        for i in range(ncon):
            con = env.mj_data.contact[i]
            g1_name = env.mj_model.geom(con.geom1).name or f"geom_{con.geom1}"
            g2_name = env.mj_model.geom(con.geom2).name or f"geom_{con.geom2}"
            
            # 判断是否涉及机器人
            is_rob_g1 = any(kw in g1_name.lower() for kw in robot_keywords)
            is_rob_g2 = any(kw in g2_name.lower() for kw in robot_keywords)
            
            # 如果两个物体都是机器人部件，则视为自碰撞 (Self-collision)
            # 在没有精细调节碰撞排除项时，通常可以忽略自碰撞，或者只排查机器人与环境的碰撞
            if is_rob_g1 and is_rob_g2:
                continue

            if is_rob_g1 or is_rob_g2:
                # 排除底座与地面的接触（如果 base 在地上属于正常接触）
                combined = (g1_name + g2_name).lower()
                if "base" in combined and "floor" in combined:
                    continue
                
                robot_collision = True
                if verbose:
                    print(f"  [Robot-Env Collision] {g1_name} <-> {g2_name}")
                if not verbose:
                    break 

    # 还原
    for i, jn in enumerate(env.joint_names):
        mj_utils.set_joint_q(env.mj_model, env.mj_data, jn, float(q_old[i]))
    mujoco.mj_forward(env.mj_model, env.mj_data)
    
    return not robot_collision

def play_trajectory(path):
    """ 在仿真中播放路径 """
    if not path:
        return
    print(f"▶️ 正在播放规划路径 (共 {len(path)} 点)...")
    for q in path:
        # 1. 瞬间设置关节位置 (用于快速预览路径)
        for i, jn in enumerate(env.joint_names):
            mj_utils.set_joint_q(env.mj_model, env.mj_data, jn, float(q[i]))
        # 2. 同时更新控制量，防止内部控制器把机械臂拉走
        env.mj_data.ctrl[:6] = q
        
        mujoco.mj_forward(env.mj_model, env.mj_data)
        
        # 3. 关键：同步 MuJoCo Viewer 界面
        if env.mj_viewer is not None and env.mj_viewer.is_running():
            env.mj_viewer.sync()
            
        time.sleep(0.1) # 稍微慢一点，方便观察
    print("✅ 播放完毕")

def main(algo="sc-birrt"):
    setup_environment()

    # 定义一个安全的测试任务：从左侧移动到右侧
    # 起点 (略微偏左)
    start_angles = [0.2, -1.0, 1.8, 0.0, -1.5, 0.0]
    # 终点 (略微偏右且抬起)
    goal_angles = [1.2, -1.2, 1.5, 0.0, -1.5, 0.5]

    print(f"\n任务: {algo.upper()}")
    print(f"起点: {np.round(start_angles, 3)}")
    print(f"终点: {np.round(goal_angles, 3)}")

    # 检查起点终点是否合法
    if not is_collision_free_mj(start_angles, verbose=True):
        print("❌ 运行报错: start_angles 处于碰撞状态")
        env.close()
        return
    if not is_collision_free_mj(goal_angles, verbose=True):
        print("❌ 运行报错: goal_angles 处于碰撞状态")
        env.close()
        return

    try:
        path, t_plan = planners.plan_by_model(
            algo, start_angles, goal_angles, 
            joint_limits, is_collision_free_mj,
            max_iters=3000, step_size=0.10
        )
        
        if path and len(path) > 2:
            print(f"✅ 规划成功！用时: {t_plan:.4f}s, 路径点数: {len(path)}")
            play_trajectory(path)
        else:
            print("⚠️ 规划未成功找到路径。")
    except Exception as e:
        print(f"❌ 运行报错: {e}")

    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", type=str, default="sc-birrt", help="planner: rrt | sirrt | birrt | sc-birrt")
    parser.add_argument("--nogui", action="store_true", help="MuJoCo tests are usually headless unless viewer is open")
    args = parser.parse_args()
    main(algo=args.algo)
