"""Minimal MuJoCo-based migration of RRT / SIRRT / BiRRT / SC-BiRRT planners.

This file provides:
- a small MuJoCo environment helper (load model, set/get joints, fk, ik, collision check)
- planner functions: `plan_rrt`, `plan_birrt`, `plan_sc_birrt`, `plan_sirrt`

Intended as a drop-in, headless-capable implementation for quick testing.
"""
import os
import time
import random
import numpy as np
import mujoco
from spatialmath import SE3

# Attempt to reuse UR5e robot kinematics from repository
from manipulator_grasp.arm.robot.ur5e import UR5e
from manipulator_grasp.utils import mj as mj_utils


def setup_mj_env(scene_file='scene_unseen.xml'):
    base = os.path.join(os.path.dirname(__file__), 'manipulator_grasp', 'assets', 'scenes')
    scene_path = os.path.join(base, scene_file)
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # robot kinematics helper
    robot = UR5e()
    # joint names used in scenes for UR5e (6 DOF)
    joint_names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                   "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]

    return model, data, robot, joint_names


def set_joints(model, data, joint_names, q):
    for i, jn in enumerate(joint_names):
        mj_utils.set_joint_q(model, data, jn, float(q[i]))
    # ensure forward kinematics and related caches are updated
    mujoco.mj_forward(model, data)


def get_joint_q(model, data, joint_names):
    qs = []
    for jn in joint_names:
        qs.append(float(mj_utils.get_joint_q(model, data, jn)))
    return np.array(qs)


def get_fk_ee(robot, q):
    T = robot.fkine(q)
    return np.array(T.t).tolist()


def ikine(robot, T_se3):
    # expects spatialmath.SE3
    qs = robot.ikine(T_se3)
    if qs is None or len(qs) == 0:
        return None
    return np.array(qs)


def is_collision_free(model, data, joint_names, q, step=True):
    # conservative collision test: set q, run one mj_step to generate contacts, and inspect data.ncon
    set_joints(model, data, joint_names, q)
    if step:
        # perform a single physics step (advances contact computation)
        mujoco.mj_step(model, data)
    else:
        mujoco.mj_forward(model, data)

    # data.ncon > 0 indicates contact pairs
    try:
        ncon = int(data.ncon)
    except Exception:
        # Fallback: no contact info available -> assume collision-free
        return True
    return ncon == 0


# ---------------- Planner utilities (copied/adapted from PyBullet implementations) ----------------
class Node:
    def __init__(self, angles, parent=None):
        self.angles = np.array(angles)
        self.parent = parent


def get_random_node(joint_limits):
    return np.array([random.uniform(l[0], l[1]) for l in joint_limits])


def get_nearest_node(tree, target_node):
    distances = [np.linalg.norm(node.angles - target_node) for node in tree]
    return tree[int(np.argmin(distances))]


def extend(tree, target_angles, step_size, is_collision_free_fn):
    nearest = get_nearest_node(tree, target_angles)
    direction = target_angles - nearest.angles
    dist = np.linalg.norm(direction)
    if dist < step_size:
        new_angles = target_angles
    else:
        new_angles = nearest.angles + (direction / dist) * step_size

    if is_collision_free_fn(new_angles):
        new_node = Node(new_angles, parent=nearest)
        tree.append(new_node)
        return new_node
    return None


def connect(tree, target_angles, step_size, is_collision_free_fn):
    last_added = None
    while True:
        nearest = get_nearest_node(tree, target_angles)
        if np.linalg.norm(target_angles - nearest.angles) < 1e-3:
            return last_added, "reached"
        new_node = extend(tree, target_angles, step_size, is_collision_free_fn)
        if new_node:
            last_added = new_node
            if np.linalg.norm(new_node.angles - target_angles) < 1e-3:
                return new_node, "reached"
        else:
            return last_added, "trapped"


# ---------------- Algorithms ----------------
def plan_rrt(start_angles, goal_angles, is_collision_free_fn, joint_limits,
             step_size=0.03, max_iter=10000, max_time=10.0):
    tree = [Node(start_angles)]
    t0 = time.time()
    for i in range(max_iter):
        if time.time() - t0 > max_time:
            break
        rand_angles = get_random_node(joint_limits) if random.random() > 0.15 else goal_angles
        new_node = extend(tree, rand_angles, step_size, is_collision_free_fn)
        if new_node and np.linalg.norm(new_node.angles - goal_angles) < 1e-3:
            path = []
            curr = new_node
            while curr:
                path.append(curr.angles.tolist()); curr = curr.parent
            return path[::-1], time.time() - t0
    return [], time.time() - t0


def plan_birrt(start_angles, goal_angles, is_collision_free_fn, joint_limits,
               step_size=0.03, max_iter=10000, max_time=10.0):
    treeA, treeB = [Node(start_angles)], [Node(goal_angles)]
    t0 = time.time()
    for _ in range(max_iter):
        if time.time() - t0 > max_time:
            break
        rand_angles = get_random_node(joint_limits) if random.random() > 0.2 else treeB[-1].angles
        new_nodeA = extend(treeA, rand_angles, step_size, is_collision_free_fn)
        if new_nodeA:
            connect_node, status = connect(treeB, new_nodeA.angles, step_size, is_collision_free_fn)
            if status == "reached":
                pathA = []; curr = new_nodeA
                while curr: pathA.append(curr.angles.tolist()); curr = curr.parent
                pathA.reverse()
                pathB = []; curr = connect_node
                while curr: pathB.append(curr.angles.tolist()); curr = curr.parent
                if np.linalg.norm(treeA[0].angles - start_angles) < 1e-3:
                    final_path = pathA + pathB
                else:
                    pathB.reverse(); pathA.reverse(); final_path = pathB + pathA
                return final_path, time.time() - t0
        treeA, treeB = treeB, treeA
    return [], time.time() - t0


def smooth_path_shortcutting(path, is_collision_free_fn, max_iters=200):
    if len(path) <= 2: return path
    smoothed = path.copy()
    for _ in range(max_iters):
        if len(smoothed) <= 2: break
        i, j = random.randint(0, len(smoothed)-2), random.randint(0, len(smoothed)-1)
        if i >= j or j - i <= 1: continue
        dist = np.linalg.norm(np.array(smoothed[i]) - np.array(smoothed[j]))
        steps = int(dist / 0.02) + 1; valid = True
        for step in range(1, steps):
            interp = np.array(smoothed[i]) * (1 - step/steps) + np.array(smoothed[j]) * (step/steps)
            if not is_collision_free_fn(interp): valid = False; break
        if valid: smoothed = smoothed[:i+1] + smoothed[j:]
    return smoothed


def smooth_path_chaikin(path, iterations=3):
    if len(path) <= 2: return path
    smoothed = np.array(path)
    for _ in range(iterations):
        new_path = [smoothed[0]]
        for i in range(len(smoothed)-1):
            p0, p1 = smoothed[i], smoothed[i+1]
            new_path.append(0.75 * p0 + 0.25 * p1)
            new_path.append(0.25 * p0 + 0.75 * p1)
        new_path.append(smoothed[-1])
        smoothed = np.array(new_path)
    return smoothed.tolist()


def plan_sc_birrt(start_angles, goal_angles, is_collision_free_fn, joint_limits,
                  step_size=0.03, max_iter=10000, max_time=10.0):
    path, t_plan = plan_birrt(start_angles, goal_angles, is_collision_free_fn, joint_limits,
                              step_size, max_iter, max_time)
    if not path: return [], t_plan
    t0 = time.time()
    shortcut = smooth_path_shortcutting(path, is_collision_free_fn, max_iters=200)
    final = smooth_path_chaikin(shortcut, iterations=3)
    return final, t_plan + (time.time() - t0)


def plan_sirrt(start_angles, goal_angles, is_collision_free_fn, joint_limits,
               step_size=0.03, max_iter=20000, max_time=10.0):
    tree = [Node(start_angles)]
    t0 = time.time()
    for i in range(max_iter):
        if time.time() - t0 > max_time:
            break
        sample = goal_angles if random.random() < 0.15 else get_random_node(joint_limits)
        new_node = extend(tree, sample, step_size, is_collision_free_fn)
        if new_node and np.linalg.norm(new_node.angles - goal_angles) < 1e-3:
            path = []
            curr = new_node
            while curr:
                path.append(curr.angles.tolist()); curr = curr.parent
            path.reverse()
            return path, time.time() - t0
    return [], time.time() - t0


if __name__ == '__main__':
    # Quick smoke test (headless)
    model, data, robot, joint_names = setup_mj_env('scene_unseen.xml')
    # use simple joint limits [-pi,pi] for UR5e 6-DOF
    joint_limits = [(-np.pi, np.pi)] * 6

    # safe start/goal: use robot default q0 and a small perturbation
    q0 = np.array([0.0, -0.95, 2.0184, 0.2544, -1.51, 0.0])
    q_goal = q0 + np.array([0.5, 0.0, -0.5, 0.0, 0.0, 0.0])

    def is_free(q):
        return is_collision_free(model, data, joint_names, q, step=True)

    print('Running test RRT...')
    path, t = plan_rrt(q0, q_goal, is_free, joint_limits, max_iter=2000, max_time=6.0)
    print('RRT: path len', len(path), 'time', t)

    print('Running test BiRRT...')
    path, t = plan_birrt(q0, q_goal, is_free, joint_limits, max_iter=2000, max_time=6.0)
    print('BiRRT: path len', len(path), 'time', t)

    print('Running test SIRRT...')
    path, t = plan_sirrt(q0, q_goal, is_free, joint_limits)
    print('SIRRT: path len', len(path), 'time', t)
