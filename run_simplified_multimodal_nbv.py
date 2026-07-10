"""
简化版多模态LLM引导的NBV探索

核心功能：
1. 移除YOLO检测，完全依赖多模态LLM视觉分析
2. LLM直接从图像判断目标物体的可见性和位置
3. LLM推荐移动方向和步长
4. 保持原有的移动逻辑

使用方法:
    # 设置API密钥
    export OPENAI_API_KEY="your-api-key"
    
    # 运行（无可视化）
    python run_simplified_multimodal_nbv.py --target banana
    
    # 运行（带可视化）
    python run_simplified_multimodal_nbv.py --target banana --visualize
"""

import os
import sys
import numpy as np
import cv2
import argparse
import spatialmath as sm

# 路径设置
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

from manipulator_grasp.env.panda_rs_env import PandaRSEnv
from multimodal_nbv_advisor import MultimodalNBVAdvisor


def main():
    """主函数"""
    # 解析参数
    parser = argparse.ArgumentParser(description='简化版多模态LLM-NBV探索')
    parser.add_argument('--target', type=str, default='banana', help='目标物体')
    parser.add_argument('--model', type=str, default='gpt-4o', help='LLM模型')
    parser.add_argument('--max-rounds', type=int, default=15, help='最大探索轮数')
    parser.add_argument('--visualize', action='store_true', help='实时可视化')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()
    
    print("="*70)
    print("🔍 简化版多模态LLM-NBV探索系统")
    print("="*70)
    print(f"   目标物体: {args.target}")
    print(f"   LLM模型: {args.model}")
    print(f"   最大轮数: {args.max_rounds}")
    print(f"   实时可视化: {'✅' if args.visualize else '❌'}")
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 1. 创建环境
    print("\n1️⃣ 创建机器人环境...")
    env = PandaRSEnv(height=640, width=640, num_objects=6)
    env.reset()
    print(f"   ✅ 环境就绪")
    
    # 2. 创建多模态LLM顾问
    print("\n2️⃣ 初始化多模态LLM顾问...")
    try:
        advisor = MultimodalNBVAdvisor(model=args.model)
    except Exception as e:
        print(f"   ❌ 初始化失败: {e}")
        print(f"\n💡 提示:")
        print(f"   1. 请确保已设置环境变量: export OPENAI_API_KEY='your-key'")
        print(f"   2. 如果使用代理，设置: export OPENAI_BASE_URL='your-proxy-url'")
        return
    
    # 3. 移动到初始观察位置
    print("\n3️⃣ 移动到初始观察位置...")
    initial_height = 1.0
    initial_xy = [0.5, 0.0]
    
    target_pos = sm.SE3.Trans(initial_xy[0], initial_xy[1], initial_height)
    env.goto_cartesian(target_pos, seconds=0.5, steps=80)
    
    current_ee_pos = np.array([initial_xy[0], initial_xy[1], initial_height])
    print(f"   ✅ 初始位置: [{current_ee_pos[0]:.3f}, {current_ee_pos[1]:.3f}, {current_ee_pos[2]:.3f}]")
    
    # 4. 获取目标物体的真实位置（用于参考）
    target_obj_pos = np.array([0.4, 0.0, 0.85])
    
    # 5. 创建可视化窗口（如果需要）
    if args.visualize:
        cv2.namedWindow('NBV Exploration', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('NBV Exploration', 800, 800)
    
    # 6. 开始探索循环
    print("\n4️⃣ 开始多模态LLM引导的探索...")
    print("="*70)
    
    round_num = 0
    max_rounds = args.max_rounds
    ready_to_grasp = False
    
    while round_num < max_rounds and not ready_to_grasp:
        round_num += 1
        
        print(f"\n{'='*70}")
        print(f"🔄 第 {round_num}/{max_rounds} 轮探索")
        print(f"{'='*70}")
        
        # 6.1 获取当前图像
        print(f"\n📷 获取当前视角图像...")
        obs = env.render()
        current_image = obs['img']  # RGB格式
        
        # 保存当前图像
        cv2.imwrite(f'exploration_round_{round_num}.jpg', 
                   cv2.cvtColor(current_image, cv2.COLOR_RGB2BGR))
        print(f"   💾 已保存: exploration_round_{round_num}.jpg")
        
        # 实时显示
        if args.visualize:
            display_img = cv2.cvtColor(current_image, cv2.COLOR_RGB2BGR)
            cv2.putText(display_img, f"Round {round_num}/{max_rounds}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('NBV Exploration', display_img)
            cv2.waitKey(500)
        
        # 6.2 调用多模态LLM分析（不传入detection_result，让LLM自己判断）
        print(f"\n🤖 咨询多模态LLM进行视觉分析...")
        
        recommendation = advisor.analyze_and_recommend(
            image=current_image,
            target_object=args.target,
            ee_position=current_ee_pos,
            target_position=target_obj_pos,
            detection_result=None,  # 不使用YOLO，让LLM自己判断
            round_num=round_num
        )
        
        # 6.3 决策逻辑：根据LLM的判断决定是否准备抓取
        print(f"\n📊 决策分析:")
        
        object_visible = recommendation.get('object_visible', False)
        object_detected = recommendation.get('object_detected', False)
        confidence_score = recommendation.get('confidence_score', 0.0)
        ready = recommendation.get('ready_to_grasp', False)
        
        print(f"   物体可见: {'✅' if object_visible else '❌'}")
        print(f"   物体识别: {'✅' if object_detected else '❌'}")
        print(f"   LLM置信度: {confidence_score:.2f}")
        print(f"   准备抓取: {'✅' if ready else '❌'}")
        
        # 判断是否可以结束探索
        if ready:
            print(f"\n🎯 ✅ LLM判断已找到最佳视角！")
            print(f"   理由: {recommendation.get('grasp_readiness_reason', 'N/A')}")
            ready_to_grasp = True
            break
        
        # 6.4 执行LLM推荐的移动
        direction = recommendation.get('recommended_direction', 2)
        step_size = recommendation.get('step_size', 0.10)
        
        print(f"\n🚀 执行移动:")
        print(f"   方向: {direction} - {advisor.direction_grid.get(direction, '未知')}")
        print(f"   步长: {step_size:.3f} 米")
        print(f"   理由: {recommendation.get('direction_reason', 'N/A')}")
        
        # 转换为位移向量
        delta = advisor.direction_to_delta(direction, step_size)
        
        # 计算新位置
        new_ee_pos = current_ee_pos + delta
        
        # 安全性检查
        if new_ee_pos[2] < 0.8:
            print(f"   ⚠️  高度过低，调整到0.8m")
            new_ee_pos[2] = 0.8
        if new_ee_pos[2] > 1.2:
            print(f"   ⚠️  高度过高，调整到1.2m")
            new_ee_pos[2] = 1.2
        
        # XY范围检查
        if new_ee_pos[0] < 0.2:
            print(f"   ⚠️  X坐标过小，调整到0.2m")
            new_ee_pos[0] = 0.2
        if new_ee_pos[0] > 0.8:
            print(f"   ⚠️  X坐标过大，调整到0.8m")
            new_ee_pos[0] = 0.8
        if new_ee_pos[1] < -0.3:
            print(f"   ⚠️  Y坐标过小，调整到-0.3m")
            new_ee_pos[1] = -0.3
        if new_ee_pos[1] > 0.3:
            print(f"   ⚠️  Y坐标过大，调整到0.3m")
            new_ee_pos[1] = 0.3
        
        # 执行移动
        try:
            target_pose = sm.SE3.Trans(new_ee_pos[0], new_ee_pos[1], new_ee_pos[2])
            env.goto_cartesian(target_pose, seconds=0.3, steps=50)
            current_ee_pos = new_ee_pos
            print(f"   ✅ 移动完成")
            print(f"   📍 新位置: [{current_ee_pos[0]:.3f}, {current_ee_pos[1]:.3f}, {current_ee_pos[2]:.3f}]")
        except Exception as e:
            print(f"   ❌ 移动失败: {e}")
            break
    
    # 7. 探索结束
    print(f"\n{'='*70}")
    if ready_to_grasp:
        print(f"✅ 探索成功完成！")
        print(f"   总轮数: {round_num}")
        print(f"   状态: 已找到最佳视角，可以开始抓取")
        
        # TODO: 这里可以调用抓取函数
        print(f"\n🤖 开始执行抓取...")
        print(f"   （抓取功能待集成）")
    else:
        print(f"⚠️  探索未完成")
        print(f"   总轮数: {round_num}/{max_rounds}")
        print(f"   状态: 达到最大轮数限制或移动失败")
    
    print(f"{'='*70}")
    
    # 8. 清理
    print(f"\n🧹 清理资源...")
    if args.visualize:
        cv2.destroyAllWindows()
    
    # 显式关闭环境以避免EGL清理错误
    try:
        env.close()
    except:
        pass
    
    print(f"✅ 程序结束")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        cv2.destroyAllWindows()
