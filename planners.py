import time
import random
import numpy as np

class Node:
    def __init__(self, angles, parent=None):
        self.angles = np.array(angles, dtype=float)
        self.parent = parent


def get_random_config(joint_limits):
    """在关节上下限内随机采样"""
    return np.array([
        random.uniform(limit[0], limit[1]) for limit in joint_limits
    ], dtype=float)


def get_biased_sample(goal_angles, joint_limits, goal_bias=0.1):
    """带 goal bias 的采样"""
    if random.random() < goal_bias:
        return np.array(goal_angles, dtype=float)
    return get_random_config(joint_limits)


def nearest_node(tree, target_angles):
    """树中找最近节点"""
    dists = [np.linalg.norm(node.angles - target_angles) for node in tree]
    return tree[int(np.argmin(dists))]


def steer(from_angles, to_angles, step_size):
    """从 from 朝 to 走一步"""
    from_angles = np.array(from_angles, dtype=float)
    to_angles = np.array(to_angles, dtype=float)
    direction = to_angles - from_angles
    dist = np.linalg.norm(direction)
    if dist < 1e-12:
        return from_angles.copy()
    if dist <= step_size:
        return to_angles.copy()
    return from_angles + direction / dist * step_size


def edge_collision_free(q1, q2, is_collision_free, resolution=0.02):
    """检查关节空间线段 q1->q2 是否无碰撞"""
    q1 = np.array(q1, dtype=float)
    q2 = np.array(q2, dtype=float)
    dist = np.linalg.norm(q2 - q1)
    steps = max(2, int(dist / resolution) + 1)
    for i in range(steps + 1):
        alpha = i / steps
        q = (1 - alpha) * q1 + alpha * q2
        if not is_collision_free(q):
            return False
    return True


def extend_once(tree, sample, step_size, is_collision_free):
    """
    单次扩展：
    1) 找最近节点
    2) 朝 sample 迈一步
    3) 新边无碰撞则加入树
    """
    nearest = nearest_node(tree, sample)
    new_angles = steer(nearest.angles, sample, step_size)

    if not edge_collision_free(nearest.angles, new_angles, is_collision_free):
        return None

    new_node = Node(new_angles, parent=nearest)
    tree.append(new_node)
    return new_node


def backtrack_path(node):
    """从树节点回溯整条路径"""
    path = []
    cur = node
    while cur is not None:
        path.append(cur.angles.tolist())
        cur = cur.parent
    path.reverse()
    return path


def connect_trees(node_a, node_b):
    """
    把两棵树连起来：
    path(start -> node_a) + reverse(goal -> node_b)
    """
    path_a = backtrack_path(node_a)

    path_b = []
    cur = node_b
    while cur is not None:
        path_b.append(cur.angles.tolist())
        cur = cur.parent
    # path_b 当前是 node_b -> ... -> root(goal)
    return path_a + path_b


def interpolate_path(path, step=0.02):
    """对离散路径做简单插值，便于执行"""
    if len(path) <= 1:
        return path
    dense = []
    for i in range(len(path) - 1):
        q1 = np.array(path[i], dtype=float)
        q2 = np.array(path[i + 1], dtype=float)
        dist = np.linalg.norm(q2 - q1)
        n = max(1, int(dist / step))
        for k in range(n):
            alpha = k / n
            dense.append(((1 - alpha) * q1 + alpha * q2).tolist())
    dense.append(np.array(path[-1], dtype=float).tolist())
    return dense


def plan_path_rrt(start_angles,
                  goal_angles,
                  joint_limits,
                  is_collision_free,
                  max_iters=3000,
                  step_size=0.15,
                  goal_bias=0.05,
                  goal_thresh=0.12):
    """
    单树 RRT
    """
    planning_start = time.time()

    start_angles = np.array(start_angles, dtype=float)
    goal_angles = np.array(goal_angles, dtype=float)

    if not is_collision_free(start_angles):
        raise RuntimeError("start_angles 处于碰撞状态")
    if not is_collision_free(goal_angles):
        raise RuntimeError("goal_angles 处于碰撞状态")

    tree = [Node(start_angles)]

    for i in range(max_iters):
        sample = get_biased_sample(goal_angles, joint_limits, goal_bias=goal_bias)
        new_node = extend_once(tree, sample, step_size, is_collision_free)
        if new_node is None:
            continue

        # 已接近目标，尝试直接连接终点
        if np.linalg.norm(new_node.angles - goal_angles) < goal_thresh:
            if edge_collision_free(new_node.angles, goal_angles, is_collision_free):
                goal_node = Node(goal_angles, parent=new_node)
                planning_time = time.time() - planning_start
                path = backtrack_path(goal_node)
                return path, planning_time

    planning_time = time.time() - planning_start
    return [start_angles.tolist(), goal_angles.tolist()], planning_time


def plan_path_sirrt(start_angles,
                    goal_angles,
                    joint_limits,
                    is_collision_free,
                    max_iters=3000,
                    step_size=0.15,
                    strong_goal_bias=0.30,
                    goal_thresh=0.10):
    """
    SIRRT:
    - 单树
    - 更强 goal bias
    - 接近目标时使用更小步长，提高末端收敛稳定性
    """
    planning_start = time.time()

    start_angles = np.array(start_angles, dtype=float)
    goal_angles = np.array(goal_angles, dtype=float)

    if not is_collision_free(start_angles):
        raise RuntimeError("start_angles 处于碰撞状态")
    if not is_collision_free(goal_angles):
        raise RuntimeError("goal_angles 处于碰撞状态")

    tree = [Node(start_angles)]

    for i in range(max_iters):
        sample = get_biased_sample(goal_angles, joint_limits, goal_bias=strong_goal_bias)
        near = nearest_node(tree, sample)

        # 离目标越近，步子略缩小
        dist_to_goal = np.linalg.norm(near.angles - goal_angles)
        local_step = step_size
        if dist_to_goal < 0.5:
            local_step = step_size * 0.7
        if dist_to_goal < 0.25:
            local_step = step_size * 0.5

        new_angles = steer(near.angles, sample, local_step)
        if not edge_collision_free(near.angles, new_angles, is_collision_free):
            continue

        new_node = Node(new_angles, parent=near)
        tree.append(new_node)

        if np.linalg.norm(new_node.angles - goal_angles) < goal_thresh:
            if edge_collision_free(new_node.angles, goal_angles, is_collision_free):
                goal_node = Node(goal_angles, parent=new_node)
                planning_time = time.time() - planning_start
                path = backtrack_path(goal_node)
                return path, planning_time

    planning_time = time.time() - planning_start
    return [start_angles.tolist(), goal_angles.tolist()], planning_time


def try_connect(tree, target_angles, step_size, is_collision_free):
    """
    让 tree 尽量朝 target_angles 连续生长。
    返回:
        last_node, reached
    """
    last_node = None
    while True:
        new_node = extend_once(tree, target_angles, step_size, is_collision_free)
        if new_node is None:
            return last_node, False

        last_node = new_node
        if np.linalg.norm(new_node.angles - target_angles) < 1e-6:
            return last_node, True

        # 下一步继续朝 target_angles 推进
        if np.linalg.norm(new_node.angles - target_angles) < step_size:
            if edge_collision_free(new_node.angles, target_angles, is_collision_free):
                exact_node = Node(np.array(target_angles, dtype=float), parent=new_node)
                tree.append(exact_node)
                return exact_node, True


def plan_path_birrt(start_angles,
                    goal_angles,
                    joint_limits,
                    is_collision_free,
                    max_iters=2500,
                    step_size=0.15,
                    goal_bias=0.10):
    """
    双向 BiRRT
    """
    planning_start = time.time()

    start_angles = np.array(start_angles, dtype=float)
    goal_angles = np.array(goal_angles, dtype=float)

    if not is_collision_free(start_angles):
        raise RuntimeError("start_angles 处于碰撞状态")
    if not is_collision_free(goal_angles):
        raise RuntimeError("goal_angles 处于碰撞状态")

    tree_a = [Node(start_angles)]
    tree_b = [Node(goal_angles)]

    for i in range(max_iters):
        # 随机采样；适当给目标偏置
        if random.random() < goal_bias:
            sample = goal_angles if (i % 2 == 0) else start_angles
        else:
            sample = get_random_config(joint_limits)

        # A树朝 sample 生长
        new_a = extend_once(tree_a, sample, step_size, is_collision_free)
        if new_a is not None:
            # B树朝 new_a 尽量连接
            connect_b, reached = try_connect(tree_b, new_a.angles, step_size, is_collision_free)
            if reached and connect_b is not None:
                planning_time = time.time() - planning_start
                # tree_a rooted at start; tree_b rooted at goal
                path_a = backtrack_path(new_a)

                path_b = []
                cur = connect_b
                while cur is not None:
                    path_b.append(cur.angles.tolist())
                    cur = cur.parent
                # connect_b -> ... -> goal
                path = path_a + path_b
                return path, planning_time

        # 交换两棵树，保证双向均衡扩展
        tree_a, tree_b = tree_b, tree_a

    planning_time = time.time() - planning_start
    return [start_angles.tolist(), goal_angles.tolist()], planning_time


def smooth_path_shortcutting(path, is_collision_free, max_iters=200, resolution=0.02):
    """
    路径 shortcut 剪枝
    """
    if len(path) <= 2:
        return path

    smoothed = [np.array(q, dtype=float) for q in path]

    for _ in range(max_iters):
        if len(smoothed) <= 2:
            break

        i = random.randint(0, len(smoothed) - 2)
        j = random.randint(i + 1, len(smoothed) - 1)
        if j - i <= 1:
            continue

        if edge_collision_free(smoothed[i], smoothed[j], is_collision_free, resolution=resolution):
            smoothed = smoothed[:i + 1] + smoothed[j:]

    return [q.tolist() for q in smoothed]


def smooth_path_chaikin(path, iterations=3):
    """
    Chaikin 曲线细分
    """
    if len(path) <= 2:
        return path

    pts = np.array(path, dtype=float)
    for _ in range(iterations):
        new_pts = [pts[0]]
        for i in range(len(pts) - 1):
            p0 = pts[i]
            p1 = pts[i + 1]
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            new_pts.extend([q, r])
        new_pts.append(pts[-1])
        pts = np.array(new_pts, dtype=float)

    return pts.tolist()


def plan_path_sc_birrt(start_angles,
                       goal_angles,
                       joint_limits,
                       is_collision_free,
                       max_iters=2500,
                       step_size=0.15,
                       goal_bias=0.10,
                       shortcut_iters=200,
                       chaikin_iters=3):
    """
    SC-BiRRT = BiRRT + Shortcut + Chaikin
    """
    raw_path, planning_time = plan_path_birrt(
        start_angles=start_angles,
        goal_angles=goal_angles,
        joint_limits=joint_limits,
        is_collision_free=is_collision_free,
        max_iters=max_iters,
        step_size=step_size,
        goal_bias=goal_bias
    )

    shortcut_path = smooth_path_shortcutting(
        raw_path,
        is_collision_free=is_collision_free,
        max_iters=shortcut_iters
    )

    smooth_path = smooth_path_chaikin(
        shortcut_path,
        iterations=chaikin_iters
    )

    # 插值加密，执行更加顺
    smooth_path = interpolate_path(smooth_path, step=0.03)

    return smooth_path, planning_time


def plan_by_model(model,
                  start_angles,
                  goal_angles,
                  joint_limits,
                  is_collision_free,
                  max_iters=3000,
                  step_size=0.15):
    """
    统一调度接口
    """
    model = str(model).lower()

    if model == 'rrt':
        return plan_path_rrt(
            start_angles, goal_angles,
            joint_limits, is_collision_free,
            max_iters=max_iters,
            step_size=step_size,
            goal_bias=0.05
        )

    elif model == 'sirrt':
        return plan_path_sirrt(
            start_angles, goal_angles,
            joint_limits, is_collision_free,
            max_iters=max_iters,
            step_size=step_size,
            strong_goal_bias=0.30
        )

    elif model == 'birrt':
        return plan_path_birrt(
            start_angles, goal_angles,
            joint_limits, is_collision_free,
            max_iters=max_iters,
            step_size=step_size,
            goal_bias=0.10
        )

    elif model == 'sc-birrt':
        return plan_path_sc_birrt(
            start_angles, goal_angles,
            joint_limits, is_collision_free,
            max_iters=max_iters,
            step_size=step_size,
            goal_bias=0.10,
            shortcut_iters=200,
            chaikin_iters=3
        )

    else:
        raise ValueError(f"未知 model: {model}")
