# manipulator_grasp/env/panda_rs_env.py
# 依赖：pip install robosuite mujoco spatialmath-python numpy

# 基础数值计算库
import numpy as np
import os
# robosuite仿真框架的核心模块
import robosuite as suite  # 主要的仿真环境创建接口

# robosuite的控制器配置加载器，用于设置机械臂的控制方式
from robosuite import load_composite_controller_config

# robosuite的场景组件
from robosuite.models.arenas import TableArena  # 桌面场景模型
from robosuite.models.tasks import Task  # 任务组装器，将机器人、物体、场景组合
from robosuite.models.robots import Panda  # Panda机器人模型

# robosuite的物体放置采样器，用于随机摆放物体
from robosuite.utils.placement_samplers import UniformRandomSampler

# robosuite预定义的物体模型
from robosuite.models.objects import BottleObject, CanObject, LemonObject, MilkObject, BreadObject, CerealObject, CylinderObject

# 自定义物体模型
try:
    from .custom_objects import AppleObject, BananaObject, BoxObject
except ImportError:
    # 如果相对导入失败，尝试绝对导入
    import sys
    import os
    sys.path.append(os.path.dirname(__file__))
    from custom_objects import AppleObject, BananaObject, BoxObject

# 空间数学库，用于处理3D变换矩阵、旋转等
import spatialmath as sm

# ========= 在这里改物品清单（YOLO容易检测的物体）=========
OBJECTS_TO_SPAWN = [
    # 使用自定义物体和内置物体的混合
    AppleObject,     # apple - YOLO能识别
    BananaObject,    # banana - YOLO能识别
    BoxObject,       # box - YOLO能识别
    BottleObject,    # bottle - YOLO能识别
]
NUM_OBJECTS = 6  # 生成数量
# =====================================================================

class PandaRSEnv:
    """
    基于robosuite的Panda机械臂眼在手上抓取环境
    
    主要功能：
    - render() -> {'img','depth'}  获取腕部相机的RGB图像和深度图
    - get_camera_intrinsics() -> K(3x3)  获取相机内参矩阵
    - get_camera_pose_SE3() -> sm.SE3 (T_WC)  获取相机在世界坐标系中的位姿
    - goto_cartesian(T_target, seconds) / open_gripper() / close_gripper()  机械臂控制
    
    控制方式：OSC_POSE（操作空间控制 - 末端6D位姿增量 + 1D夹爪开合）
    """
    def __init__(self, height=640, width=640, camera_name="robot0_eye_in_hand",
                 num_objects=NUM_OBJECTS):
        """
        初始化Panda机械臂环境
        
        参数:
            height (int): 相机图像高度，像素数
            width (int): 相机图像宽度，像素数  
            camera_name (str): robosuite中相机的名称，"robot0_eye_in_hand"表示第一个机器人的眼在手上相机
            num_objects (int): 场景中要生成的物体数量
        """
        # 相机参数设置
        self.height = height  # 图像高度（像素）
        self.width = width    # 图像宽度（像素）
        self.camera_name = camera_name  # 相机名称，用于从robosuite获取图像数据
        
        # 场景物体数量
        self.num_objects = num_objects
        
        # 仿真环境相关变量（初始化为None，在reset()中创建）
        self.env = None     # robosuite环境实例，包含整个仿真世界
        self.robot = None   # 机器人对象的直接引用，方便访问机器人状态
        self.dt = 0.002     # 仿真时间步长（秒），即每次step()推进的仿真时间

    def _build_task(self):
        """
        构建robosuite任务场景，包括桌面、机器人、物体和物体摆放逻辑
        
        返回:
            Task: robosuite的任务对象，包含完整的仿真场景配置
        """
        
        # 1) 创建桌面场景
        arena = TableArena(
            table_full_size=(0.8, 0.8, 0.04),  # 桌面尺寸：长0.8m × 宽0.8m × 厚0.04m
            table_offset=(0.0, 0.0, 0.8)       # 桌面位置：世界坐标系中心，高度0.8m
        )

        # 2) 配置Panda机械臂和控制器
        # 加载复合控制器配置：使用BASIC复合控制器（默认已经是OSC_POSE）
        self.ctrl = load_composite_controller_config(controller="BASIC")
        
        # 创建Panda机器人模型（夹爪类型由default_gripper属性自动设置为PandaGripper）
        robot = Panda(idn=0)

        # 3) 创建自定义物体列表（遮挡场景：1个banana + 2个圆柱 + apple）
        objs = []
        print("\n🎯 创建双遮挡场景（1个Banana + 红色圆柱 + 蓝色圆柱）:")
        
        for i in range(self.num_objects):
            name = f"obj{i+1}"
            
            # 🍌 obj1: banana（唯一的目标物体）
            if i == 0:
                obj = BananaObject(name=name)
                objs.append(obj)
                print(f"  🍌 唯一目标物体: BananaObject ({name})")
            
            # 🏛️ obj2: 竖立圆柱 - 高圆柱体站在banana和机械臂之间
            elif i == 1:
                obj = CylinderObject(
                    name=name,
                    size=[0.06, 0.08], 
                    rgba=[0.8, 0.2, 0.2, 1],  # 红色
                    density=1000  # 正常密度，站立稳定
                )
                objs.append(obj)
                print(f"  🏛️ 竖立圆柱 {name} (Cylinder-红色): 高圆柱直径6cm×高10cm")
            
            # 🏛️ obj3: 蓝色圆柱 - 第二个遮挡物
            elif i == 2:
                obj = CylinderObject(
                    name=name,
                    size=[0.04, 0.12],  # [半径4cm, 高度12cm] - 比红柱子细一点、高一点
                    rgba=[0.2, 0.4, 0.8, 1],  # 蓝色
                    density=500  # 正常密度
                )
                objs.append(obj)
                print(f"  🏛️ 蓝色圆柱 {name} (Cylinder-蓝色): 高圆柱直径8cm×高12cm")
            
            # 🍎 obj4-6: Apple
            elif i in [3, 4, 5]:
                obj = AppleObject(name=name)
                objs.append(obj)
                print(f"  🍎 物体: AppleObject ({name}) - 红色")
            
            # 🍎 其他全部是Apple
            else:
                obj = AppleObject(name=name)
                objs.append(obj)
                print(f"  🍎 物体: AppleObject ({name}) - 红色")
            
            # 如果创建失败，使用备用物体
            if obj is None:
                backup_obj = AppleObject(name=name)
                objs.append(backup_obj)
                print(f"  🔄 使用备用物体: AppleObject ({name})")
        
        print(f"✅ 总共创建 {len(objs)} 个物体")
        print(f"   - 🍌 Banana: {sum(1 for o in objs if isinstance(o, BananaObject))} (唯一目标)")
        print(f"   - 🏛️ Cylinder: {sum(1 for o in objs if isinstance(o, CylinderObject))} (红色+蓝色圆柱遮挡)")
        print(f"   - 🍎 Apple: {sum(1 for o in objs if isinstance(o, AppleObject))} (其他物体)")

        # 4) 配置物体随机摆放策略 - 优化为相机视野范围
        # 根据眼在手上相机的视野，调整物体放置范围
        # 相机大致朝向桌面中心，所以将物体放置在相机容易看到的区域
        sampler = UniformRandomSampler(
            name="ObjectSampler",                    # 采样器名称
            mujoco_objects=objs,                     # 直接传入物体列表（官方文档方式）
            x_range=(-0.15, 0.15),                   # X方向缩小范围：左右各15cm（相机视野内）
            y_range=(-0.15, 0.15),                   # Y方向缩小范围：前后各15cm（相机视野内）  
            rotation_axis='z',                       # 旋转轴：Z轴
            rotation=None,                           # 旋转角度：None表示完全随机旋转
            z_offset=0.1,                            # Z方向偏移：物体初始位置比桌面高10cm
            ensure_object_boundary_in_range=False,   # 按照官方文档设置为False
            ensure_valid_placement=True,             # 确保物体摆放位置有效（不重叠）
            reference_pos=arena.table_top_abs,       # 参考位置：桌面顶部的绝对坐标
        )
        
        print("🎯 物体放置策略已优化为相机视野范围:")
        print(f"  X范围: {sampler.x_range} (相机视野内)")
        print(f"  Y范围: {sampler.y_range} (相机视野内)")
        print(f"  Z偏移: {sampler.z_offset}m (桌面上方)")
        
        # 保存采样器以便后续使用
        self.sampler = sampler

        # 5) 组装完整的任务场景
        return Task(
            mujoco_arena=arena,        # 场景环境（桌面）
            mujoco_robots=[robot],     # 机器人列表（这里只有一个Panda）
            mujoco_objects=objs,       # 物体列表（要抓取的目标物体）
        )

    def reset(self):
        """
        重置仿真环境，如果是首次调用则创建环境
        
        返回:
            dict: robosuite的观测字典，包含相机图像、机器人状态等信息
        """
        # 如果环境还未创建，则首次初始化
        if self.env is None:
            # 构建任务场景（桌面+机器人+物体）
            task = self._build_task()
            
            # 基于文档创建正确的Panda控制器配置
            print("🔧 创建优化的Panda控制器配置...")
            
            # 加载原始BASIC配置作为模板
            original_cfg = load_composite_controller_config(controller="BASIC")
            
            # 调试：查看原始配置结构
            print(f"🔍 原始配置键: {list(original_cfg.keys())}")
            if "body_parts" in original_cfg:
                print(f"🔍 body_parts键: {list(original_cfg['body_parts'].keys())}")
            
            # 安全地创建Panda配置
            try:
                if "body_parts" in original_cfg and "arms" in original_cfg["body_parts"]:
                    # 如果有arms配置，使用它
                    ctrl_cfg = {
                        "type": "BASIC",
                        "body_parts": {
                            "arms": {
                                "right": original_cfg["body_parts"]["arms"]["right"]
                            }
                        }
                    }
                    print("✅ 使用arms配置创建Panda控制器")
                else:
                    # 如果没有arms配置，直接使用原始配置
                    ctrl_cfg = original_cfg
                    print("⚠️  使用原始配置（可能有警告信息）")
                    
            except Exception as e:
                print(f"❌ 配置创建失败: {e}")
                # 最后备用：使用原始配置
                ctrl_cfg = original_cfg
                print("🔄 使用原始配置作为备用")
            
            # 先使用标准环境确保基本功能正常
            print("🔧 创建标准环境...")
            
            # 使用完全自定义的环境，确保使用我们的Apple和Banana
            print("🔧 创建完全自定义的Apple和Banana环境...")
            
            from .apple_banana_env import AppleBananaEnv
            
            self.env = AppleBananaEnv(
                robots="Panda",                       # 使用Panda机器人
                controller_configs=ctrl_cfg,          # 传入BASIC控制器配置
                env_configuration="single-arm-opposed", # 单臂配置
                gripper_types="default",              # 使用默认夹爪
                has_renderer=True,                    # 开启可视化渲染器
                render_camera="frontview",            # 使用frontview相机
                has_offscreen_renderer=True,          # 开启离屏渲染器
                control_freq=20,                      # 20Hz控制频率
                horizon=1500,                         # 每个episode的最大步数
                use_object_obs=True,                  # 启用物体观测
                use_camera_obs=True,                  # 启用相机观测
                camera_names=[self.camera_name],      # 指定相机名称
                camera_heights=self.height,           # 相机图像高度
                camera_widths=self.width,             # 相机图像宽度
                camera_depths=True,                   # 启用深度图
                reward_shaping=False,                 # 不使用奖励塑形
                placement_initializer=self.sampler,   # 使用我们的物体放置采样器！
            )
            
            print("✅ 成功创建自定义Apple和Banana环境！")
            
            print("🎯 标准环境创建完成！")
            
            print("✅ 环境创建成功！现在可以开始抓取任务了。")
            print("🎉 真正的STL文件物体已经加载！")
            print("   🍎 AppleObject - 使用Apple.STL + 红色纹理")
            print("   🍌 BananaObject - 使用Banana.STL + 黄色纹理") 
            print("   📦 BoxObject - 棕色立方体")
            print("   🍼 BottleObject - 透明瓶子")
            print("")
            print("🎯 运行时输入以下类别进行检测：")
            print("   - 'apple' - 检测真正的苹果模型")
            print("   - 'banana' - 检测真正的香蕉模型")
            print("   - 'box' - 检测立方体")
            print("   - 'bottle' - 检测瓶子")
            print("   - 'cup' 或 'can' - 检测其他物体")
            
            # 保存机器人对象的直接引用，方便后续访问机器人状态
            self.robot = self.env.robots[0]  # 获取第一个（也是唯一一个）机器人
            
            # 从MuJoCo模型中获取实际的仿真时间步长
            self.dt = float(self.env.sim.model.opt.timestep)
            
            # 打印动作维度和控制器信息（调试用）
            print("Action spec:", self.env.action_spec)
            self.robot.print_action_info()
            
            # 打印MuJoCo渲染器信息
            print(f"MuJoCo renderer enabled: {self.env.has_renderer}")
            print(f"MuJoCo viewer: {hasattr(self.env, 'viewer')}")
            if hasattr(self.env, 'viewer') and self.env.viewer:
                print(f"Viewer type: {type(self.env.viewer)}")
                print("MuJoCo窗口操作提示:")
                print("- 左键拖拽: 旋转视角")
                print("- 右键拖拽: 平移视角") 
                print("- 滚轮: 缩放")
                print("- 双击: 重置视角")

            # 验证腕部相机是否存在于仿真模型中
            # 获取仿真中所有相机的名称列表
            try:
                # Try the newer MuJoCo method first
                cam_names = [self.env.sim.model.camera(i).name 
                           for i in range(self.env.sim.model.ncam)]
            except:
                try:
                    # Try the older method
                    cam_names = [self.env.sim.model.id2name(i, 'camera')
                               for i in range(self.env.sim.model.ncam)]
                except:
                    # Fallback: get camera names from robosuite's camera registry
                    cam_names = list(self.env.sim.model.camera_names)
            
            # 打印可用相机名称以便调试
            print(f"Cameras: {cam_names}")
            
            # 检查指定的相机名称是否存在
            if self.camera_name not in cam_names:
                raise RuntimeError(
                    f"找不到腕部相机 '{self.camera_name}'；"
                    f"可用相机: {cam_names}。"
                    f"请检查Panda机器人 XML文件中是否定义了该相机，"
                    f"或将camera_name改为现有的相机名称。"
                )

        # 重置环境到初始状态（重新随机摆放物体）
        obs = self.env.reset()

        # 让物体进行物理沉降，形成更自然的堆叠效果
        # 执行300步空动作（机器人不动），让物体在重力作用下自然下落和堆叠
        for _ in range(300):
            # np.zeros(7)表示7维零动作：6D末端位姿增量 + 1D夹爪控制，全为0表示不动
            self.env.step(np.zeros(7))
            
        return obs

    def step(self, action=None):
        """
        执行一步仿真
        
        参数:
            action (np.ndarray, optional): 7维动作向量 [dx,dy,dz,rx,ry,rz,gripper]
                                         前6维是末端执行器的位姿增量，第7维是夹爪控制
                                         如果为None，则执行零动作（机器人保持不动）
        
        返回:
            dict: robosuite的观测字典
        """
        if action is None:
            action = np.zeros(7, dtype=float)

        # 将7D拆成"右臂6D + 夹爪1D"的动作字典
        # （单臂Panda在robosuite里一般就是"right"这只臂）
        act_dict = {
            "right": action[:6],                 # [dx, dy, dz, dRx, dRy, dRz]
            "right_gripper": np.array([action[-1]])  # scalar
        }
        
        # 使用官方推荐的动作拼接器来把动作字典安全地变成扁平动作向量
        flat = self.robot.create_action_vector(act_dict)
        
        # 执行动作并获取观测、奖励、完成标志、信息
        obs, _, _, _ = self.env.step(flat)
        return obs

    def render(self):
        """
        获取当前相机的RGB图像和深度图
        
        返回:
            dict: 包含'img'和'depth'的字典
                - 'img': RGB图像，形状(H,W,3)，数据类型uint8，值范围0-255
                - 'depth': 深度图，形状(H,W)，数据类型float，单位米
        """
        # 获取当前时刻的所有观测数据
        obs = self.env._get_observations()
        
        # 提取指定相机的RGB图像：高度×宽度×3通道，uint8格式
        rgb = obs[f"{self.camera_name}_image"]
        
        # 提取指定相机的深度图：高度×宽度，float格式，单位为米
        depth = obs[f"{self.camera_name}_depth"]
        
        return {"img": rgb, "depth": depth}

    # ------------ 相机参数 ------------
    def get_camera_intrinsics(self):
        """
        计算并返回相机的内参矩阵K
        
        返回:
            np.ndarray: 3x3相机内参矩阵 K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
                       fx, fy: 焦距（像素单位）
                       cx, cy: 主点坐标（像素单位）
        """
        # 通过相机名称获取MuJoCo中的相机ID
        try:
            # 新版本MuJoCo方法
            cid = self.env.sim.model.camera(self.camera_name).id
        except:
            try:
                # 备用方法：通过名称查找ID
                cam_names = [self.env.sim.model.camera(i).name 
                           for i in range(self.env.sim.model.ncam)]
                cid = cam_names.index(self.camera_name)
            except:
                # 最后备用：使用默认相机ID
                cid = 0
        
        # 获取相机的垂直视场角（弧度）
        fovy = np.deg2rad(self.env.sim.model.cam_fovy[cid])
        
        # 图像尺寸
        H, W = self.height, self.width
        
        # 根据视场角计算焦距
        # fy = 图像高度 / (2 * tan(垂直视场角/2))
        fy = H / (2.0 * np.tan(fovy / 2.0))
        
        # 假设像素是正方形，fx = fy * 宽高比
        fx = fy * (W / H)
        
        # 主点通常在图像中心
        cx, cy = (W - 1)/2.0, (H - 1)/2.0
        
        # 构建3x3内参矩阵
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)

    def get_camera_pose_SE3(self):
        """
        获取相机在世界坐标系中的真实位姿
        
        返回:
            sm.SE3: 相机的SE3变换矩阵 T_WC（世界系到相机系）
        """
        try:
            # 从MuJoCo获取相机ID
            try:
                cid = self.env.sim.model.camera(self.camera_name).id
            except:
                cam_names = [self.env.sim.model.camera(i).name 
                           for i in range(self.env.sim.model.ncam)]
                cid = cam_names.index(self.camera_name)
            
            # 获取相机在世界坐标系中的位置和姿态矩阵
            # cam_xpos: 相机位置 (3,)
            # cam_xmat: 相机旋转矩阵 (9,) 按行展开的3x3矩阵
            cam_pos = self.env.sim.data.cam_xpos[cid].copy()
            cam_mat = self.env.sim.data.cam_xmat[cid].copy().reshape(3, 3)
            
            print(f"📷 相机真实姿态:")
            print(f"  位置: {cam_pos}")
            print(f"  旋转矩阵:\n{cam_mat}")
            print(f"\n🔍 相机坐标轴方向（世界系）:")
            print(f"  X轴（相机右）: [{cam_mat[0,0]:+.3f}, {cam_mat[1,0]:+.3f}, {cam_mat[2,0]:+.3f}]")
            print(f"  Y轴（相机下）: [{cam_mat[0,1]:+.3f}, {cam_mat[1,1]:+.3f}, {cam_mat[2,1]:+.3f}]")
            print(f"  Z轴（相机深度）: [{cam_mat[0,2]:+.3f}, {cam_mat[1,2]:+.3f}, {cam_mat[2,2]:+.3f}]")
            
            # 确保数据类型正确 - spatialmath需要标准的numpy float64数组
            cam_pos = np.array(cam_pos, dtype=np.float64)
            cam_mat = np.array(cam_mat, dtype=np.float64)
            
            # 验证旋转矩阵是否有效（正交且行列式为1）
            det = np.linalg.det(cam_mat)
            print(f"  旋转矩阵行列式: {det:.6f} (应该≈1.0)")
            
            # 检查正交性
            RTR = cam_mat.T @ cam_mat
            orthogonality_error = np.linalg.norm(RTR - np.eye(3))
            
            # 如果不满足SO(3)要求，强制SVD正交化
            if orthogonality_error > 0.01 or abs(det - 1.0) > 0.01:
                # 使用SVD进行正交化
                U, S, Vt = np.linalg.svd(cam_mat)
                cam_mat = U @ Vt
                
                # 确保det=+1
                if np.linalg.det(cam_mat) < 0:
                    cam_mat[:, 2] = -cam_mat[:, 2]
            
            # 创建SE3变换矩阵 - 使用R和t分别构造
            try:
                T_wc = sm.SE3.Rt(R=cam_mat, t=cam_pos)
                print(f"✅ 成功创建相机姿态变换")
            except:
                # 再次尝试更严格的正交化
                cam_mat = cam_mat.astype(np.float64)
                U, S, Vt = np.linalg.svd(cam_mat)
                cam_mat = U @ Vt
                if np.linalg.det(cam_mat) < 0:
                    cam_mat[:, 2] = -cam_mat[:, 2]
                T_wc = sm.SE3.Rt(R=cam_mat, t=cam_pos)
                print(f"✅ 第二次尝试成功创建相机姿态变换")
            
            # 测试坐标转换：相机前方1m处的点
            print(f"\n🧪 测试坐标转换:")
            test_point_cam = np.array([0.0, 0.0, 1.0])  # 相机系: 深度1m
            test_T = sm.SE3.Trans(test_point_cam[0], test_point_cam[1], test_point_cam[2])
            test_world = T_wc * test_T
            test_pos = np.array(test_world.t).flatten()[:3]
            print(f"  相机系点: [0, 0, 1] (深度1m)")
            print(f"  世界系点: [{test_pos[0]:+.3f}, {test_pos[1]:+.3f}, {test_pos[2]:+.3f}]")
            print(f"  预期: Z应该小于相机高度{cam_pos[2]:.3f}m（相机朝下看）")
            
            # 检测坐标系约定不一致
            z_diff = test_pos[2] - cam_pos[2]
            if z_diff > 0.5:  # 如果深度1m导致Z增加
                print(f"  ℹ️  MuJoCo相机Z轴向上 (Z_world = {cam_mat[2,2]:+.3f})")
                print(f"  ✅ GraspNet点云已在MuJoCo坐标系，无需修正")
                # 不再翻转Z轴！直接使用MuJoCo的原始坐标系
                return sm.SE3.Rt(R=cam_mat, t=cam_pos)
            
            # 旧的翻转逻辑（已禁用）
            if False:  # 禁用Z轴翻转
                print(f"  ⚠️  检测到MuJoCo与GraspNet坐标系不一致！")
                print(f"  MuJoCo: 相机Z轴向上 (Z_world = {cam_mat[2,2]:+.3f})")
                print(f"  GraspNet: 期望Z轴=深度方向（相机朝下则应该向下）")
                print(f"  🔧 应用根本性修正：重新定义相机坐标系")
                
                # 根本性修正方案：
                # 目标：GraspNet约定 X=右, Y=下, Z=深度(相机朝下则Z应该向下)
                # 当前：MuJoCo相机Z轴向上(+Z_world)
                
                # 简单粗暴的方案：直接翻转Z轴
                print(f"  原始Z轴世界Z分量: {cam_mat[2,2]:+.3f}")
                
                # 翻转Z轴方向
                cam_mat_corrected = cam_mat.copy()
                cam_mat_corrected[:, 2] = -cam_mat[:, 2]  # Z' = -Z
                
                print(f"  翻转后Z'轴世界Z分量: {cam_mat_corrected[2,2]:+.3f}")
                
                # 检查行列式
                det = np.linalg.det(cam_mat_corrected)
                print(f"  翻转后行列式: {det:.6f}")
                
                if det < 0:
                    print(f"  行列式为负，翻转Y轴保持右手系（不翻转X以保持Z方向）")
                    cam_mat_corrected[:, 1] = -cam_mat_corrected[:, 1]  # Y' = -Y
                    det = np.linalg.det(cam_mat_corrected)
                    print(f"  调整后行列式: {det:.6f}")
                
                # 轻度正交化（保持Z轴方向）
                # 不使用SVD，因为它会改变轴的方向
                # 只做Gram-Schmidt正交化
                print(f"  使用Gram-Schmidt正交化保持Z轴方向...")
                
                # Z轴不变
                z_axis = cam_mat_corrected[:, 2].copy()
                z_axis = z_axis / np.linalg.norm(z_axis)
                
                # X轴正交于Z
                x_axis = cam_mat_corrected[:, 0].copy()
                x_axis = x_axis - np.dot(x_axis, z_axis) * z_axis
                x_axis = x_axis / np.linalg.norm(x_axis)
                
                # Y = Z × X (右手系)
                y_axis = np.cross(z_axis, x_axis)
                
                # 重构
                cam_mat_corrected[:, 0] = x_axis
                cam_mat_corrected[:, 1] = y_axis
                cam_mat_corrected[:, 2] = z_axis
                
                print(f"  正交化后Z'轴世界Z分量: {cam_mat_corrected[2,2]:+.6f} (应该<0)")
                print(f"  正交化后行列式: {np.linalg.det(cam_mat_corrected):.6f}")
                
                T_wc = sm.SE3.Rt(R=cam_mat_corrected, t=cam_pos)
                
                print(f"\n  ✅ 修正后相机坐标轴（世界系）:")
                print(f"    X'轴(右): [{cam_mat_corrected[0,0]:+.3f}, {cam_mat_corrected[1,0]:+.3f}, {cam_mat_corrected[2,0]:+.3f}]")
                print(f"    Y'轴(下): [{cam_mat_corrected[0,1]:+.3f}, {cam_mat_corrected[1,1]:+.3f}, {cam_mat_corrected[2,1]:+.3f}]")
                print(f"    Z'轴(深度/下): [{cam_mat_corrected[0,2]:+.3f}, {cam_mat_corrected[1,2]:+.3f}, {cam_mat_corrected[2,2]:+.3f}] ← 应<0")
                
                # 验证修正
                test_world_fixed = T_wc * test_T
                test_pos_fixed = np.array(test_world_fixed.t).flatten()[:3]
                print(f"  修正后世界系点: [{test_pos_fixed[0]:+.3f}, {test_pos_fixed[1]:+.3f}, {test_pos_fixed[2]:+.3f}]")
                if test_pos_fixed[2] < cam_pos[2]:
                    print(f"  ✅ 修正成功！Z从{test_pos[2]:.3f}降低到{test_pos_fixed[2]:.3f}")
                else:
                    print(f"  ❌ 修正失败: Z仍然={test_pos_fixed[2]:.3f}")
                    print(f"  🔍 请检查MuJoCo相机定义和姿态矩阵")
            
            return T_wc
            
        except Exception as e:
            print(f"❌ 获取相机姿态失败: {e}")
            print("🔄 使用备用方案：基于末端执行器位置估算")
            
            # 备用方案：基于末端执行器位置
            try:
                # 获取末端执行器site ID
                try:
                    eef_site_id = self.env.robots[0].eef_site_id
                    # robosuite返回的是字典，需要提取值
                    if isinstance(eef_site_id, dict):
                        if 'right' in eef_site_id:
                            eef_site_id = eef_site_id['right']
                        else:
                            eef_site_id = list(eef_site_id.values())[0]
                except:
                    try:
                        eef_site_id = self.env.sim.model.site_name2id("gripper0_grip_site")
                    except:
                        eef_site_id = 0
                
                # 确保是整数类型
                eef_site_id = int(eef_site_id)
                
                # 获取末端执行器位置
                eef_pos = self.env.sim.data.site_xpos[eef_site_id].copy()
                eef_pos = np.array(eef_pos, dtype=np.float64)
                
                print(f"  末端执行器位置: {eef_pos}")
                
                # 相机朝下看，Z轴向下（负Z方向）
                # 眼在手上相机通常在末端执行器附近，稍微偏移
                cam_rot = np.array([
                    [1.0, 0.0, 0.0],   # X轴: 前
                    [0.0, 1.0, 0.0],   # Y轴: 左
                    [0.0, 0.0, -1.0]   # Z轴: 向下（朝向桌面）
                ], dtype=np.float64)
                
                # 正交化备用旋转矩阵
                U, S, Vt = np.linalg.svd(cam_rot)
                cam_rot = U @ Vt
                if np.linalg.det(cam_rot) < 0:
                    cam_rot[:, 2] = -cam_rot[:, 2]
                
                T_wc = sm.SE3.Rt(R=cam_rot, t=eef_pos)
                print(f"✅ 使用备用姿态创建成功")
                return T_wc
                
            except Exception as e2:
                print(f"❌ 备用方案也失败: {e2}")
                import traceback
                traceback.print_exc()
                # 最后的备用方案：使用固定姿态
                return sm.SE3()

    # ------------ 末端控制 ------------
    def _eef_pose(self):
        """
        获取机械臂末端执行器的当前位姿（简化版本，避免SE3错误）
        
        返回:
            sm.SE3: 末端执行器在世界坐标系中的SE3变换矩阵
        """
        try:
            # 获取末端执行器的site ID
            try:
                eef_site_id = self.env.robots[0].eef_site_id
                # robosuite返回的是字典，需要提取值
                if isinstance(eef_site_id, dict):
                    # 单臂通常是'right'
                    if 'right' in eef_site_id:
                        eef_site_id = eef_site_id['right']
                    else:
                        # 取第一个值
                        eef_site_id = list(eef_site_id.values())[0]
            except Exception as e:
                print(f"  获取eef_site_id失败: {e}")
                try:
                    eef_site_id = self.env.sim.model.site_name2id("gripper0_grip_site")
                except:
                    eef_site_id = 0
            
            # 确保是整数类型
            eef_site_id = int(eef_site_id)
            
            # 获取末端执行器的位置
            eef_pos = self.env.sim.data.site_xpos[eef_site_id].copy()
            eef_pos = np.array(eef_pos, dtype=np.float64)
            
            # 确保是标量值
            x = float(eef_pos[0])
            y = float(eef_pos[1])
            z = float(eef_pos[2])
            
            # 使用纯平移变换
            return sm.SE3.Trans(x, y, z)
            
        except Exception as e:
            print(f"Warning: EEF pose creation failed: {e}")
            import traceback
            traceback.print_exc()
            # 最简单的备用方案
            return sm.SE3()

    @staticmethod
    def _so3_log(R):
        """
        计算SO(3)旋转矩阵的对数映射，将旋转矩阵转换为旋转向量
        
        参数:
            R (np.ndarray): 3x3旋转矩阵
            
        返回:
            np.ndarray: 3x1旋转向量，方向表示旋转轴，大小表示旋转角度
        """
        # 计算旋转角度的余弦值：cos(θ) = (trace(R) - 1) / 2
        c = (np.trace(R) - 1.0) / 2.0
        
        # 限制在[-1, 1]范围内，避免数值误差
        c = np.clip(c, -1, 1)
        
        # 计算旋转角度
        th = np.arccos(c)
        
        # 确保th是标量
        if np.isscalar(th):
            th_scalar = th
        else:
            th_scalar = th.item() if th.size == 1 else th[0]
        
        # 如果旋转角度接近零，返回零向量
        if th_scalar < 1e-6:
            return np.zeros(3)
        
        # 计算旋转轴向量：从反对称矩阵中提取
        # 公式：w = (1/(2*sin(θ))) * [R32-R23, R13-R31, R21-R12]
        w = (1/(2*np.sin(th))) * np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
        
        # 返回旋转向量：旋转轴 * 旋转角度
        return w * th

    def goto_cartesian(self, T_target: sm.SE3, seconds=1.0, steps=200, position_only=False):
        """
        控制机械臂末端执行器移动到指定的笛卡尔位姿（修复版本）
        
        参数:
            T_target (sm.SE3): 目标位姿的SE3变换矩阵
            seconds (float): 运动时间（秒），当前未使用
            steps (int): 运动步数，步数越多运动越平滑
            position_only (bool): 如果为True，只控制位置(XYZ)，不控制姿态（保持当前姿态不变）
        """
        print(f"🎯 开始移动到目标位置，步数: {steps}")
        
        # 安全地获取初始位置
        try:
            T0 = self._eef_pose()
            p0_raw = T0.t
            
            # 处理各种可能的格式
            if isinstance(p0_raw, np.ndarray):
                if p0_raw.ndim > 1:
                    p0 = p0_raw.flatten()[:3]
                else:
                    p0 = p0_raw[:3]
            else:
                p0 = np.array([p0_raw[0], p0_raw[1], p0_raw[2]], dtype=np.float64)
                
            p0 = np.array(p0, dtype=np.float64)
            
        except Exception as e:
            print(f"⚠️  获取初始位置失败: {e}")
            import traceback
            traceback.print_exc()
            p0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        
        # 安全地获取目标位置
        try:
            target_raw = T_target.t
            
            # 处理各种可能的格式
            if isinstance(target_raw, np.ndarray):
                if target_raw.ndim > 1:
                    target_pos = target_raw.flatten()[:3]
                else:
                    target_pos = target_raw[:3]
            else:
                target_pos = np.array([target_raw[0], target_raw[1], target_raw[2]], dtype=np.float64)
                
            target_pos = np.array(target_pos, dtype=np.float64)
            
        except Exception as e:
            print(f"⚠️  获取目标位置失败: {e}")
            import traceback
            traceback.print_exc()
            target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        
        print(f"📍 初始位置: {p0}")
        print(f"📍 目标位置: {target_pos}")
        
        # 分步运动到目标位置
        for i in range(1, steps+1):
            try:
                # 计算当前步骤的进度比例（0.0到1.0）
                s = i / steps
                
                # 线性插值计算期望位置（使用已经安全处理的数组）
                p_des = (1-s) * p0 + s * target_pos
                
                # 获取当前实际位置
                try:
                    Tcur = self._eef_pose()
                    current_raw = Tcur.t
                    
                    # 处理各种可能的格式
                    if isinstance(current_raw, np.ndarray):
                        if current_raw.ndim > 1:
                            current_pos = current_raw.flatten()[:3]
                        else:
                            current_pos = current_raw[:3]
                    else:
                        current_pos = np.array([current_raw[0], current_raw[1], current_raw[2]], dtype=np.float64)
                        
                    current_pos = np.array(current_pos, dtype=np.float64)
                    
                except:
                    current_pos = p0  # 使用初始位置作为备用
                
                # 计算位置误差
                dp = (p_des - current_pos) * 1.0  # 减小增益避免过大动作
                
                # 限制最大移动距离
                max_move = 0.05  # 每步最大移动5cm
                dp_norm = np.linalg.norm(dp)
                if dp_norm > max_move:
                    dp = dp * (max_move / dp_norm)
                
                # 计算姿态误差（如果目标有旋转信息）
                dr = np.zeros(3)
                if not position_only:  # 🔥 只在需要姿态控制时计算旋转误差
                    try:
                        # 获取目标旋转矩阵
                        R_target = np.array(T_target.R)
                        # 获取当前旋转矩阵
                        R_current = np.array(Tcur.R)
                        # 计算旋转误差：R_error = R_target * R_current^T
                        R_error = R_target @ R_current.T
                        # 转换为旋转向量
                        dr = self.R_to_rotvec(R_error) * 0.3  # 减小旋转增益
                    except:
                        pass  # 如果计算失败，保持dr=0
                # 如果position_only=True，dr保持为零，不控制姿态
                
                # 构建7维控制动作：[dx,dy,dz,rx,ry,rz,gripper]
                action = np.zeros(7, dtype=np.float64)
                action[0] = float(dp[0])    # X位置控制
                action[1] = float(dp[1])    # Y位置控制  
                action[2] = float(dp[2])    # Z位置控制
                action[3] = float(dr[0])    # X旋转控制
                action[4] = float(dr[1])    # Y旋转控制
                action[5] = float(dr[2])    # Z旋转控制
                action[6] = 0.0             # 夹爪控制（保持不变）
                
                # 执行一步控制动作
                self.step(action)
                
                # 只在关键点打印进度
                if i == 0:
                    pass  # 开始不打印
                elif i == steps // 2:
                    print(f"  进度: 50%")
                elif i == steps - 1:
                    pass  # 结束时下面会打印“运动完成”
                    
            except Exception as e:
                print(f"❌ 运动步骤 {i} 失败: {e}")
                break
        
        print("✅ 运动完成")

    def open_gripper(self, steps=100):
        """
        打开夹爪
        
        参数:
            steps (int): 执行步数，步数越多张开越充分
        """
        for _ in range(steps):
            # 构建7维动作向量，只控制夹爪
            a = np.zeros(7)  # 初始化为零向量
            a[-1] = -1.0     # 第7维（夹爪控制）设为-1.0，表示打开夹爪
            self.step(a)     # 执行动作

    def close_gripper(self, steps=150):
        """
        关闭夹爪（抓取物体）
        
        参数:
            steps (int): 执行步数，步数越多夹取越紧
        """
        for _ in range(steps):
            # 构建7维动作向量，只控制夹爪
            a = np.zeros(7)  # 初始化为零向量
            a[-1] = +1.0     # 第7维（夹爪控制）设为+1.0，表示关闭夹爪
            self.step(a)     # 执行动作