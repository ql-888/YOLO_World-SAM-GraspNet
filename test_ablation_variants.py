#!/usr/bin/env python3
"""
消融变体实验快速验证脚本

功能：
- 检查所有变体规划函数是否可调用
- 验证基本的规划逻辑
- 不需要完整的UR5e环境
"""

import sys
import os
import numpy as np
import random
import time

# 添加路径
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

# 导入必要的函数
from main_adaptive_explore_grasp import (
    _plan_v7_birrt,
    _plan_v8_rrt,
    _plan_v9_scbirrt,
    _plan_sc_birrt_abl,
    OBS_ABLATION,
    WORKSPACE_BOUNDS_ABL
)

def test_variant(fn, name, start, goal, obs, bounds):
    """测试单个变体规划函数"""
    print(f"\n{'='*60}")
    print(f"测试 {name}")
    print(f"{'='*60}")

    try:
        t0 = time.time()
        path = fn(start, goal, obs, bounds, step=0.05, max_iter=3000)
        dt = time.time() - t0

        if path is not None and len(path) >= 2:
            length = np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))
            d_min = min(np.linalg.norm(pt - o['center']) - o['radius']
                       for pt in path for o in obs)
            print(f"✅ 成功!")
            print(f"   • 路径点数: {len(path)}")
            print(f"   • 路径长度: {length:.3f} m")
            print(f"   • 最小间隙: {d_min:.3f} m {'(穿透!)' if d_min < 0 else ''}")
            print(f"   • 计算时间: {dt:.2f} s")
            return True, path
        else:
            print(f"❌ 规划失败（未找到路径）")
            return False, None

    except Exception as e:
        print(f"❌ 异常: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def main():
    """主测试函数"""
    print("="*60)
    print("🧪 消融变体实验快速验证")
    print("="*60)

    # 设置随机种子
    np.random.seed(42)
    random.seed(42)

    # 测试参数
    start  = np.array([1.35, 0.79, 0.35])
    # 将终点 Y 从 0.25 调整为 0.55，使直线路径更可能与障碍物相交
    goal   = np.array([1.40, 0.55, 0.12])
    obs    = OBS_ABLATION
    bounds = WORKSPACE_BOUNDS_ABL

    print(f"\n配置:")
    print(f"  起点: {start}")
    print(f"  终点: {goal}")
    print(f"  障碍物数量: {len(obs)}")
    print(f"  工作空间: {bounds}")

    # 快速检查：直线路径是否与任一障碍物相交
    def check_collision_on_line(start, goal, obs_list, n_samples=200):
        for t in np.linspace(0, 1, n_samples):
            pt = start * (1 - t) + goal * t
            for o in obs_list:
                # 期望 obs_list 中每个元素为 {'center': np.array(...), 'radius': float}
                if np.linalg.norm(pt - o['center']) < o['radius']:
                    return True
        return False

    if not check_collision_on_line(start, goal, obs):
        print("⚠️ 直线无碰撞，请调整障碍物或起点/终点（已将 goal.y → 0.55，仍未碰撞）")

    # 测试各个变体
    results = {}

    # 1. Full (基准)
    results['Full'] = test_variant(
        _plan_sc_birrt_abl, "Full (完整系统)",
        start, goal, obs, bounds
    )

    # 2. v7
    results['v7'] = test_variant(
        _plan_v7_birrt, "v7 (移除方向感知惩罚)",
        start, goal, obs, bounds
    )

    # 3. v8
    results['v8'] = test_variant(
        _plan_v8_rrt, "v8 (移除预测性前瞻)",
        start, goal, obs, bounds
    )

    # 4. v9
    results['v9'] = test_variant(
        _plan_v9_scbirrt, "v9 (移除障碍物速度信息)",
        start, goal, obs, bounds
    )

    # 总结
    print(f"\n{'='*60}")
    print("📊 测试总结")
    print(f"{'='*60}")

    success_count = sum(1 for success, _ in results.values() if success)
    total_count = len(results)

    for name, (success, path) in results.items():
        status = "✅ 通过" if success else "❌ 失败"
        print(f"  {name:8s}: {status}")

    print(f"\n总计: {success_count}/{total_count} 通过")

    if success_count == total_count:
        print("\n✅ 所有变体测试通过！代码可以正常运行。")
        print(f"\n下一步：运行完整实验")
        print(f"  python main_adaptive_explore_grasp.py --ablation-variants")
        return 0
    else:
        print("\n⚠️  部分测试失败，请检查上述错误信息。")
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
