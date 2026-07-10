#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最小自检：基于 Panda_Env 的 IK+执行测试
- 输入：世界系目标点 (x, y, z)，或从场景中按名字取 body/geom/site 的位置
- 行为：保持当前末端姿态，把 TCP 移动到该点（可选 z 偏置）
- 判定：位置误差 < 2 mm 且姿态误差 < 0.5°
"""

import argparse
import numpy as np
import mujoco
from spatialmath import SE3

# 你的环境封装（已含 PD+重力补偿与 ikine/move_cartesian）
from Panda_Env import PandaEyeInHandEnv

# ---------- 工具 ----------
def nearest_equivalent(qt, qn):
    """逐关节最近等价角，避免跨±π绕远路"""
    return qn + ((qt - qn + np.pi) % (2*np.pi) - np.pi)

def find_named_pos(env, names):
    """
    依次按 body/geom/site 在场景中查找名字，返回世界系位置
    names: list[str]，如 ["banana", "banana_body", "banana_geom", "banana_top"]
    """
    m, d = env.mj_model, env.mj_data
    # body
    for nm in names:
        try:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
            return d.xpos[bid].copy(), f"body:{nm}"
        except Exception:
            pass
    # geom
    for nm in names:
        try:
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, nm)
            return d.geom_xpos[gid].copy(), f"geom:{nm}"
        except Exception:
            pass
    # site
    for nm in names:
        try:
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, nm)
            return d.site_xpos[sid].copy(), f"site:{nm}"
        except Exception:
            pass
    raise RuntimeError(f"未在场景中找到名称：{names}")

def main():
    ap = argparse.ArgumentParser(description="Panda IK 执行自检：移动到指定世界点")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--xyz", nargs=3, type=float, metavar=("X","Y","Z"),
                   help="世界系目标点 (m)")
    g.add_argument("--name", nargs="+", help="按名字查找目标（可给多个候选名）")
    ap.add_argument("--dz", type=float, default=0.0, help="在找到/给定点基础上增加的 z 偏置 (m)")
    ap.add_argument("--iters", type=int, default=160, help="IK 外循环迭代上限")
    ap.add_argument("--max-step", type=float, default=0.01, help="每步最大关节变化 (rad)")
    ap.add_argument("--pos-th", type=float, default=0.002, help="位置达标阈值 (m)")
    ap.add_argument("--ang-th-deg", type=float, default=0.5, help="姿态达标阈值 (deg)")
    args = ap.parse_args()

    # 1) 启动环境
    env = PandaEyeInHandEnv()
    env.reset()  # 若使用远程/无显示，可在 Panda_Env.py 中将 Renderer 设为 offscreen=True

    # 2) 解析目标点
    if args.xyz is not None:
        target = np.array(args.xyz, dtype=float)
        src = "xyz"
    else:
        target, src = find_named_pos(env, args.name)
    target = target + np.array([0.0, 0.0, args.dz], dtype=float)
    print(f"[TARGET] from <{src}> → {target}")

    # 3) 构造目标位姿（保持当前末端姿态）
    T_now = env.robot.get_cartesian()
    T_goal = SE3.Rt(T_now.R, target)

    # 4) 三道“保险丝”+ IK 外环推进（不改你的控制结构，仍由关节PD执行）
    #    限位取自 MuJoCo 模型
    jnt_rng = np.zeros((env.nj, 2))
    for i, jn in enumerate(env.joint_names):
        jid = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if env.mj_model.jnt_limited[jid] == 1:
            jnt_rng[i] = env.mj_model.jnt_range[jid]
        else:
            jnt_rng[i] = [-1e9, 1e9]

    q_now = env.robot.get_joint().copy()
    reached = False
    for k in range(args.iters):
        # IK：用上一帧作为 seed，防跳变
        try:
            q_star = env.robot.ikine(T_goal, q0=q_now, iters=80, lam=1e-3)
        except Exception as e:
            print(f"[IK][WARN] {e}; 保持上一帧")
            q_star = q_now.copy()

        # 保险丝：最近等价角 → 限位 → 限速
        q_star = nearest_equivalent(q_star, q_now)
        q_star = np.clip(q_star, jnt_rng[:,0], jnt_rng[:,1])
        dq = np.clip(q_star - q_now, -args.max_step, +args.max_step)
        q_safe = q_now + dq

        env.q_ref = q_safe
        env.step()
        q_now = q_safe.copy()

        # 达标判定
        T_cur = env.robot.get_cartesian()
        pos_err = np.linalg.norm(T_cur.t - T_goal.t)
        dR = T_cur.R.T @ T_goal.R
        # 数值稳健的角度误差
        tr = np.trace(dR)
        tr = np.clip(tr, -1.0, 3.0)
        ang_err = np.arccos(np.clip((tr - 1.0)/2.0, -1.0, 1.0))

        if pos_err < args.pos_th and np.deg2rad(args.ang_th_deg) > ang_err:
            print(f"[OK] step={k}  pos_err={pos_err:.4f} m  ang_err={np.rad2deg(ang_err):.3f}°")
            reached = True
            break

    if not reached:
        print("[WARN] 未在迭代内达到阈值，继续保持姿态让 PD 收敛 0.5 s …")
        for _ in range(int(0.5 / 0.002)):
            env.q_ref = q_now
            env.step()
        T_cur = env.robot.get_cartesian()
        pos_err = np.linalg.norm(T_cur.t - T_goal.t)
        dR = T_cur.R.T @ T_goal.R
        tr = np.trace(dR); tr = np.clip(tr, -1.0, 3.0)
        ang_err = np.arccos(np.clip((tr - 1.0)/2.0, -1.0, 1.0))
        print(f"[RES] pos_err={pos_err:.4f} m  ang_err={np.rad2deg(ang_err):.3f}°")

    print("[DONE] 测试结束。可关闭窗口或 Ctrl+C 退出。")

if __name__ == "__main__":
    main()
