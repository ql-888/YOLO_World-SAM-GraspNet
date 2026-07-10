"""
完全自定义的Apple和Banana抓取环境
不依赖robosuite的预定义环境，直接使用我们的Task
"""
import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler

class AppleBananaEnv(ManipulationEnv):
    """
    自定义的Apple和Banana抓取环境
    """
    
    def __init__(
        self,
        robots,
        env_configuration="single-arm-opposed",
        controller_configs=None,
        gripper_types="default",
        initialization_noise="default",
        use_camera_obs=True,
        use_object_obs=True,
        reward_scale=1.0,
        reward_shaping=False,
        placement_initializer=None,
        has_renderer=False,
        has_offscreen_renderer=True,
        render_camera="frontview",
        render_collision_mesh=False,
        render_visual_mesh=True,
        render_gpu_device_id=-1,
        control_freq=20,
        horizon=1000,
        ignore_done=True,
        hard_reset=True,
        camera_names="agentview",
        camera_heights=256,
        camera_widths=256,
        camera_depths=False,
    ):
        # 保存不被父类支持的参数
        self.placement_initializer = placement_initializer
        self.use_object_obs = use_object_obs
        self.reward_scale = reward_scale
        self.reward_shaping = reward_shaping
        
        # 只传入ManipulationEnv支持的参数，避免参数不匹配问题
        super().__init__(
            robots=robots,
            env_configuration=env_configuration,
            controller_configs=controller_configs,
            gripper_types=gripper_types,
            initialization_noise=initialization_noise,
            use_camera_obs=use_camera_obs,
            has_renderer=has_renderer,
            has_offscreen_renderer=has_offscreen_renderer,
            render_camera=render_camera,
            control_freq=control_freq,
            horizon=horizon,
            ignore_done=ignore_done,
            hard_reset=hard_reset,
            camera_names=camera_names,
            camera_heights=camera_heights,
            camera_widths=camera_widths,
            camera_depths=camera_depths,
        )

    def reward(self, action=None):
        """
        简单的奖励函数 - 总是返回0，因为我们主要关注抓取而不是强化学习
        """
        return 0

    def _check_success(self):
        """
        成功检查 - 简单返回False，因为我们不需要成功判定
        """
        return False
    
    def _load_model(self):
        """
        加载模型 - 创建arena、robots和objects的ManipulationTask
        """
        super()._load_model()
        
        # 调整机器人基座位置
        if len(self.robots) > 0:
            # 设置机器人基座位置（如果需要的话）
            xpos = self.robots[0].robot_model.base_xpos_offset.get("table", lambda x: [0, 0, 0])(0.8)
            self.robots[0].robot_model.set_base_xpos(xpos)
        
        # 创建桌面arena
        mujoco_arena = TableArena(
            table_full_size=[0.8, 0.8, 0.05],  # 桌子大小：80cm x 80cm x 5cm
            table_friction=[1.0, 0.005, 0.0001],  # 桌子摩擦力
            table_offset=[0, 0, 0.82],  # 桌子偏移：稍微提高桌面高度到82cm
        )
        
        # Arena设置为零原点
        mujoco_arena.set_origin([0, 0, 0])
        
        # 获取placement_initializer中的物体
        mujoco_objects = []
        if self.placement_initializer is not None:
            mujoco_objects = self.placement_initializer.mujoco_objects
            print(f"🎯 加载了 {len(mujoco_objects)} 个自定义物体")
            for obj in mujoco_objects:
                print(f"   - {obj.__class__.__name__}: {obj.name}")
        
        # 创建ManipulationTask
        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=mujoco_objects,
        )

    def _setup_references(self):
        """
        设置重要组件的引用
        """
        super()._setup_references()
        
        # 🔧 设置堆叠物理参数
        self._setup_stacking_physics()
        
        # 为每个物体设置body_id引用
        self.object_body_ids = {}
        if self.placement_initializer is not None:
            for obj in self.placement_initializer.mujoco_objects:
                try:
                    body_id = self.sim.model.body_name2id(obj.root_body)
                    self.object_body_ids[obj.name] = body_id
                    print(f"✅ 设置物体引用: {obj.name} -> body_id: {body_id}")
                except Exception as e:
                    print(f"❌ 无法设置物体引用 {obj.name}: {e}")
    
    def _setup_stacking_physics(self):
        """
        设置物理参数（标准参数，悬浮策略不需要强接触）
        """
        print("🔧 配置物理参数（标准参数，悬浮策略）...")
        
        # 标准求解器迭代次数
        self.sim.model.opt.iterations = 50
        self.sim.model.opt.ls_iterations = 50
        
        # 设置所有物体的接触参数 - 标准接触
        for i in range(self.sim.model.ngeom):
            geom_name = self.sim.model.geom_id2name(i)
            if geom_name and ('obj' in geom_name or 'table' in geom_name):
                # solimp: [dmin, dmax, width, midpoint, power]
                self.sim.model.geom_solimp[i] = [0.9, 0.95, 0.001, 0.5, 2]
                # solref: [timeconst, dampratio]  
                self.sim.model.geom_solref[i] = [0.02, 1.0]
                # 摩擦: [sliding, torsional, rolling]
                self.sim.model.geom_friction[i] = [1.0, 0.1, 0.001]
        
        print("✅ 物理参数配置完成（标准接触）")

    def _reset_internal(self):
        """
        重置仿真内部配置，包括物体位置
        遮挡场景：1个banana在中心，红色圆柱体部分遮挡，多个apple分散在周围
        """
        super()._reset_internal()
        
        # 导入必要的库
        import numpy as np
        from scipy.spatial.transform import Rotation as R
        
        # 使用placement_initializer重置所有物体位置
        if self.placement_initializer is not None and not self.deterministic_reset:
            print("🔄 重置物体位置...")
            
            # 从placement_initializer采样物体位置（不使用，只是为了获取物体列表）
            object_placements = self.placement_initializer.sample()
            
            # 🎯 遮挡场景：1个banana + 2个竖立圆柱 + apple
            print("🎯 创建双遮挡场景：两个竖立圆柱体部分遮挡...")
            print("   🍌 Banana（黄色）在桌子中央[0.1, 0]Z=0.85m")
            print("   🔴 红色圆柱：高8cm竖立在banana前方（机械臂方向）")
            print("   🔵 蓝色圆柱：高12cm竖立在banana左侧（您可调整位置）")
            print("   🍎 3个Apple（红色）分散在周围")
            print("   👁️ 遮挡效果：从机械臂侧面看，圆柱部分遮挡banana")
            print("   📏 圆柱设计：红色8cm直径12cm，蓝色12cm直径8cm")
            
            # 📍 固定位置配置（侧面遮挡策略）
            # 🎯 策略：高圆柱站在banana和机械臂之间（X正方向）
            # ⚠️  桌面高度0.8m，圆柱高10cm，中心在0.85m
            fixed_positions = {
                "obj1": np.array([0.10, 0.0, 0.85]),         # 🍌 Banana - 桌子正中央
                "obj2": np.array([0, 0.0, 0.85]),           # 🏛️ 红色圆柱 - banana前方
                "obj3": np.array([0.14, 0.13, 0.86]),      # 🏛️ 蓝色圆柱 - banana左侧（您可修改）
                "obj4": np.array([0.0, -0.08, 0.85]),      # 🍎 Apple - 右后方
                "obj5": np.array([-0.1, 0.12, 0.85]),       # 🍎 Apple - 右前方
                "obj6": np.array([-0.1, -0.10, 0.85]),     # 🍎 Apple - 左后方
            }
            
            # 🔄 圆柱朝向：CylinderObject默认就是竖立的（沿Z轴），不需要旋转
            # 保持默认朝向即可
            fixed_orientations = {
                # obj2不设置，使用默认朝向（竖立）
            }
            
            # 🚫 临时禁用重力，设置堆叠位置
            old_gravity = self.sim.model.opt.gravity.copy()
            self.sim.model.opt.gravity[:] = 0  # 禁用重力
            
            # 为每个物体设置固定位置
            for obj_pos, obj_quat, obj in object_placements.values():
                try:
                    # 使用固定位置
                    if obj.name in fixed_positions:
                        obj_pos = fixed_positions[obj.name]
                        
                        # 使用固定朝向（如果有指定）
                        if obj.name in fixed_orientations:
                            obj_quat = fixed_orientations[obj.name]
                        
                        if obj.name == "obj1":
                            print(f"  🍌 唯一目标 {obj.name} (Banana-黄色): {obj_pos} - 桌子中央[{obj_pos[0]:.2f},{obj_pos[1]:.2f}]Z={obj_pos[2]:.3f}")
                        elif obj.name == "obj2":
                            print(f"  🔴 红色圆柱 {obj.name} (Cylinder-红色): {obj_pos} - banana前方[{obj_pos[0]:.2f},{obj_pos[1]:.2f}]Z={obj_pos[2]:.3f} (高8cm直径12cm)")
                        elif obj.name == "obj3":
                            print(f"  🔵 蓝色圆柱 {obj.name} (Cylinder-蓝色): {obj_pos} - banana左侧[{obj_pos[0]:.2f},{obj_pos[1]:.2f}]Z={obj_pos[2]:.3f} (高12cm直径8cm)")
                        else:
                            print(f"  🍎 物体 {obj.name} (Apple-红色): {obj_pos} - 分散[{obj_pos[0]:.2f},{obj_pos[1]:.2f}]Z={obj_pos[2]:.3f}")
                    else:
                        # 不在配置中的物体放到桌面边缘
                        obj_pos = np.array([0.15, 0.15, 0.93])
                        print(f"  📍 其他物体 {obj.name}: {obj_pos} - 桌面边缘")
                    
                    # 设置物体的关节位置（位置+四元数）
                    joint_pos = np.concatenate([np.array(obj_pos), np.array(obj_quat)])
                    self.sim.data.set_joint_qpos(obj.joints[0], joint_pos)
                    # 设置速度为0
                    self.sim.data.set_joint_qvel(obj.joints[0], np.zeros(6))
                    
                except Exception as e:
                    print(f"❌ 无法设置物体位置 {obj.name}: {e}")
            
            print("✅ 双遮挡场景创建完成！")
            print("   🎯 obj1(Banana-黄色)在桌子中央[0.1, 0]Z=0.85m - 唯一目标")
            print("   🔴 obj2(红色圆柱高8cm直径12cm)竖立在banana前方X=0m")
            print("   🔵 obj3(蓝色圆柱高12cm直径8cm)竖立在banana左侧X=-0.1m（可修改位置）")
            print("   🍎 obj4-6(Apple-红色)分散在周围")
            print("   👁️ 遮挡效果：两个圆柱从不同角度遮挡banana")
            print("   💡 NBV策略：需要探索多个角度才能完整观察banana")
            print("   🔄 圆柱朝向：默认竖立（沿Z轴）")
            
            # 🔄 让物理稳定（无重力）
            print("\n⌛ 稳定位置（无重力）...")
            for _ in range(150):  # 增加到150步
                self.sim.forward()
            
            # ✅ 逐步启用重力，避免突然冲击
            print("⌛ 逐步启用重力（100步）...")
            gravity_steps = 100  # 增加到100步，更平缓
            for i in range(gravity_steps):
                # 线性增加重力强度
                alpha = (i + 1) / gravity_steps
                self.sim.model.opt.gravity[:] = old_gravity * alpha
                self.sim.forward()
            print("✅ 重力已完全启用")
            
            # 🔧 让物理引擎充分稳定
            print("⌛ 等待物理引擎充分稳定（防止抖动）...")
            for _ in range(200):  # 增加到200步
                self.sim.forward()
            print("✅ 物理稳定完成")
            
            # 🔍 检查实际位置
            print("\n🔍 检查物体位置:")
            for obj_name in ["obj1", "obj2", "obj3"]:
                if obj_name in self.object_body_ids:
                    body_id = self.object_body_ids[obj_name]
                    actual_pos = self.sim.data.body_xpos[body_id]
                    print(f"   {obj_name}: 实际位置 Z={actual_pos[2]:.3f}m")
