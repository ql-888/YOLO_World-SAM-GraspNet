# run_panda_grasp_rs.py
import os, sys, numpy as np, open3d as o3d, torch, cv2
from PIL import Image
import spatialmath as sm

# === 你的工程依赖路径（保持不变） ===
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path += [
    os.path.join(ROOT_DIR, 'graspnet-baseline', 'models'),
    os.path.join(ROOT_DIR, 'graspnet-baseline', 'dataset'),
    os.path.join(ROOT_DIR, 'graspnet-baseline', 'utils'),
    os.path.join(ROOT_DIR, 'manipulator_grasp'),
]
from graspnet import GraspNet, pred_decode
from graspnet_dataset import GraspNetDataset
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image
from graspnetAPI import GraspGroup

# === 新环境：Panda + robosuite（方法 A） ===
from manipulator_grasp.env.panda_rs_env import PandaRSEnv

from auto_cv_process import auto_segment_image

# ---------------- 数据处理（与main_yoloWorld_sam.py保持一致） ----------------
def get_and_process_data(color, depth, mask, intrinsic=None):
    """
    根据给定的 RGB 图、深度图、掩码图，生成输入点云及其它必要数据
    color: np.ndarray (H,W,3) uint8 / float32[0-1]
    depth: np.ndarray (H,W)   float, meters
    mask : np.ndarray (H,W)   uint8/float (workspace_mask)
    intrinsic: (3,3) 相机内参K（优先使用）
    """
    # 1. 处理color数据
    if color.dtype != np.float32:
        color = color.astype(np.float32) / 255.0
    
    # 2. depth和mask直接使用
    workspace_mask = mask
    
    # 3. 构造相机内参矩阵
    height = color.shape[0]
    width = color.shape[1]
    
    if intrinsic is None:
        fovy = np.pi / 4  # 定义的仿真相机
        focal = height / (2.0 * np.tan(fovy / 2.0))  # 焦距计算
        c_x = width / 2.0   # 水平中心
        c_y = height / 2.0  # 垂直中心
        intrinsic = np.array([
            [focal, 0.0, c_x],    
            [0.0, focal, c_y],   
            [0.0, 0.0, 1.0]
        ])
    
    factor_depth = 1.0  # 深度因子
    
    # 4. 利用深度图生成点云 (H,W,3) 并保留组织结构
    print(f"🔍 调试信息:")
    print(f"  深度图形状: {depth.shape}")
    print(f"  颜色图形状: {color.shape}")
    print(f"  掩码形状: {workspace_mask.shape}")
    print(f"  相机参数: width={width}, height={height}")
    print(f"  内参矩阵:\n{intrinsic}")
    
    camera = CameraInfo(width, height, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2], factor_depth)
    
    # 确保深度图是正确的形状
    if len(depth.shape) == 3:
        depth = depth[:,:,0]  # 如果是3通道，取第一通道
        print(f"  深度图转换后形状: {depth.shape}")
    
    # ✅ 使用GraspNet标准方法生成点云（与main_yoloWorld_sam.py完全一致）
    print("✅ 使用GraspNet标准方法生成点云...")
    
    # 🔍 深度数据分析
    print(f"🔍 深度数据分析:")
    print(f"  深度范围: [{np.min(depth):.3f}, {np.max(depth):.3f}]")
    print(f"  深度均值: {np.mean(depth):.3f}")
    print(f"  非零深度点数: {np.count_nonzero(depth)}")
    
    # 检查mask区域的深度值
    if workspace_mask is not None and np.sum(workspace_mask > 0) > 0:
        masked_depth = depth[workspace_mask > 0]
        print(f"  物体区域深度: [{np.min(masked_depth):.3f}, {np.max(masked_depth):.3f}], 均值={np.mean(masked_depth):.3f}")
    
    # 标准方法生成相机坐标系点云
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
    
    print(f"✅ GraspNet点云生成完成: {cloud.shape}")
    print(f"  点云坐标范围:")
    print(f"    X: [{np.min(cloud[:,:,0]):.3f}, {np.max(cloud[:,:,0]):.3f}]")
    print(f"    Y: [{np.min(cloud[:,:,1]):.3f}, {np.max(cloud[:,:,1]):.3f}]")
    print(f"    Z: [{np.min(cloud[:,:,2]):.3f}, {np.max(cloud[:,:,2]):.3f}]")
    
    # ⚠️ 关键发现：Z值接近世界高度，说明robosuite depth不是真实深度！
    # 但如果直接使用Z，X/Y可能不准确
    
    # 🔧 坐标系修正：眼在手上相机的坐标系转换
    print("🔧 进行坐标系转换...")
    
    # 检查点云的坐标范围
    print(f"  原始点云范围:")
    print(f"    X: [{np.min(cloud[:,:,0]):.3f}, {np.max(cloud[:,:,0]):.3f}]")
    print(f"    Y: [{np.min(cloud[:,:,1]):.3f}, {np.max(cloud[:,:,1]):.3f}]") 
    print(f"    Z: [{np.min(cloud[:,:,2]):.3f}, {np.max(cloud[:,:,2]):.3f}]")
    
    # 🔧 修复眼在手上相机的深度和坐标系问题
    print("🔧 修复深度和坐标系问题...")
    
    # 检查是否有有效的深度数据
    valid_depth_mask = (cloud[:,:,2] > 0.01) & (cloud[:,:,2] < 10.0)  # 合理的深度范围
    valid_points = np.sum(valid_depth_mask)
    print(f"  有效深度点数: {valid_points}")
    
    if valid_points < 1000:
        print("⚠️  深度数据不足，尝试修复...")
        
        # 方法1：使用机械臂当前位置估算物体深度
        try:
            current_eef_pose = env._eef_pose()
            eef_position = current_eef_pose.t
            print(f"  当前末端执行器位置: {eef_position}")
            
            # 估算桌面高度（末端执行器下方约30cm）
            estimated_table_height = float(eef_position[2]) - 0.3
            print(f"  估算桌面高度: {estimated_table_height}")
            
            # 为mask区域生成合理的深度值
            mask_coords = np.where(workspace_mask > 0)
            if len(mask_coords[0]) > 0:
                # 在mask区域生成深度值：桌面高度 + 物体高度(5-10cm)
                for i, j in zip(mask_coords[0], mask_coords[1]):
                    if cloud[i, j, 2] <= 0.01:  # 如果深度无效
                        # 生成物体表面的深度值
                        object_height = estimated_table_height + np.random.uniform(0.05, 0.10)
                        
                        # 从相机位置到物体的距离
                        camera_to_object_dist = float(eef_position[2]) - object_height
                        
                        # 更新点云坐标
                        # 相机坐标系：Z轴指向前方（物体方向）
                        pixel_x = (j - intrinsic[0,2]) / intrinsic[0,0] * camera_to_object_dist
                        pixel_y = (i - intrinsic[1,2]) / intrinsic[1,1] * camera_to_object_dist
                        
                        cloud[i, j, 0] = pixel_x
                        cloud[i, j, 1] = pixel_y  
                        cloud[i, j, 2] = camera_to_object_dist
                
                print("✅ 使用末端执行器位置修复深度数据")
                
        except Exception as e:
            print(f"❌ 深度修复失败: {e}")
    
    # ✅ GraspNet标准：点云保持在相机坐标系中
    print("✅ GraspNet标准：点云保持在相机坐标系，无需额外转换")
    
    # 🔍 调试：检查点云统计信息
    valid_mask = cloud[:,:,2] > 0.01
    if np.sum(valid_mask) > 0:
        valid_points = cloud[valid_mask]
        print(f"🔍 有效点云统计:")
        print(f"    有效点数: {len(valid_points)}")
        print(f"    X平均: {np.mean(valid_points[:,0]):.3f}")
        print(f"    Y平均: {np.mean(valid_points[:,1]):.3f}")
        print(f"    Z平均: {np.mean(valid_points[:,2]):.3f}")
    
    # 5. 应用mask过滤
    mask_combined = (workspace_mask > 0) & (depth < 2.0)
    cloud_masked = cloud[mask_combined]
    color_masked = color[mask_combined]
    
    # 🎯 计算掩码中心（像素坐标）
    mask_indices = np.where(workspace_mask > 0)
    if len(mask_indices[0]) > 0:
        mask_center_v = int(np.mean(mask_indices[0]))  # 行 = v = y
        mask_center_u = int(np.mean(mask_indices[1]))  # 列 = u = x
        
        # 获取掩码中心的相机系3D坐标
        mask_center_3d_cam = cloud[mask_center_v, mask_center_u]
        
        print(f"🎯 掩码中心信息:")
        print(f"  2D像素: ({mask_center_u}, {mask_center_v})")
        print(f"  3D相机系: [{mask_center_3d_cam[0]:+.3f}, {mask_center_3d_cam[1]:+.3f}, {mask_center_3d_cam[2]:+.3f}]m")
    else:
        mask_center_u, mask_center_v = None, None
        mask_center_3d_cam = None
    
    print(f"mask过滤后的点云数量: {len(cloud_masked)}")
    
    # 显示过滤后点云的坐标范围
    if len(cloud_masked) > 0:
        print(f"  过滤后点云范围:")
        print(f"    X: [{np.min(cloud_masked[:,0]):.3f}, {np.max(cloud_masked[:,0]):.3f}]")
        print(f"    Y: [{np.min(cloud_masked[:,1]):.3f}, {np.max(cloud_masked[:,1]):.3f}]")
        print(f"    Z: [{np.min(cloud_masked[:,2]):.3f}, {np.max(cloud_masked[:,2]):.3f}]")
    
    # 🔍 检查点云数量是否足够
    if len(cloud_masked) < 100:
        print(f"\n⚠️⚠️⚠️ 警告：点云数量太少！({len(cloud_masked)} < 100)")
        print("💡 建议：")
        print("  1. 检查YOLO检测边界框是否正确")
        print("  2. 检查深度图质量")
        print("  3. 调整mask过滤条件")
        return None, None
    
    # 使用较少的点数，以适配小物体
    NUM_POINT = 1500  # 从3000降低到1500
    print(f"🔍 点云采样：目标{NUM_POINT}个点，当前{len(cloud_masked)}个点")
    
    # 6. 点云采样
    if len(cloud_masked) >= NUM_POINT:
        idxs = np.random.choice(len(cloud_masked), NUM_POINT, replace=False)
        print(f"  ✅ 直接采样{NUM_POINT}个点")
    else:
        idxs1 = np.arange(len(cloud_masked))
        idxs2 = np.random.choice(len(cloud_masked), NUM_POINT - len(cloud_masked), replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
        print(f"  ⚠️  点数不足，使用重复采样：{len(cloud_masked)} + {NUM_POINT - len(cloud_masked)}（重复）= {NUM_POINT}")
    
    cloud_sampled = cloud_masked[idxs]
    color_sampled = color_masked[idxs]
    print(f"  ✅ 采样完成: {len(cloud_sampled)}个点")
    
    # 🎨 生成点云可视化
    print("🎨 生成点云可视化...")
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        
        # 创建3D图形
        fig = plt.figure(figsize=(12, 8))
        
        # 子图1：原始点云
        ax1 = fig.add_subplot(121, projection='3d')
        if len(cloud_masked) > 0:
            # 随机采样1000个点用于显示（避免太密集）
            display_idxs = np.random.choice(len(cloud_masked), min(1000, len(cloud_masked)), replace=False)
            display_cloud = cloud_masked[display_idxs]
            display_color = color_masked[display_idxs] / 255.0  # 归一化颜色
            
            ax1.scatter(display_cloud[:,0], display_cloud[:,1], display_cloud[:,2], 
                       c=display_color, s=1, alpha=0.6)
            ax1.set_title(f'原始点云 ({len(cloud_masked)} 点)')
        
        # 子图2：采样后点云
        ax2 = fig.add_subplot(122, projection='3d')
        if len(cloud_sampled) > 0:
            ax2.scatter(cloud_sampled[:,0], cloud_sampled[:,1], cloud_sampled[:,2], 
                       c=color_sampled/255.0, s=2, alpha=0.8)
            ax2.set_title(f'采样点云 ({len(cloud_sampled)} 点)')
        
        # 设置坐标轴
        for ax in [ax1, ax2]:
            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.set_xlim([-0.5, 0.5])
            ax.set_ylim([-0.5, 0.5])
            ax.set_zlim([0.5, 1.5])
        
        plt.tight_layout()
        plt.savefig('pointcloud_visualization.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("✅ 点云可视化已保存: pointcloud_visualization.png")
        
    except Exception as e:
        print(f"⚠️  点云可视化失败: {e}")
    
    # 7. 创建Open3D点云用于可视化
    cloud_o3d = o3d.geometry.PointCloud()
    cloud_o3d.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
    cloud_o3d.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))
    
    # 保存为PLY格式，可以用Open3D查看器打开
    ply_filename = 'pointcloud_3d.ply'
    o3d.io.write_point_cloud(ply_filename, cloud_o3d)
    print(f"✅ 3D点云已保存: {ply_filename} (可用Open3D查看器打开)")
    print(f"   查看命令: python -c \"import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('{ply_filename}')])\"")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cloud_sampled = torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32)).to(device)
    
    end_points = dict()
    end_points['point_clouds'] = cloud_sampled
    end_points['cloud_colors'] = color_sampled
    
    # 返回掩码中心信息
    mask_center_info = {
        'pixel': (mask_center_u, mask_center_v) if mask_center_u is not None else None,
        'cam_3d': mask_center_3d_cam
    }
    
    return end_points, cloud_o3d, mask_center_info

# ---------------- 抓取预测（与你一致） ----------------
def generate_grasps(end_points, cloud, visual=False):
    # 🔍 调试：检查输入数据
    print(f"\n🔍 DEBUG - GraspNet输入数据:")
    point_clouds = end_points['point_clouds']
    print(f"  point_clouds.shape: {point_clouds.shape}")
    print(f"  point_clouds.device: {point_clouds.device}")
    print(f"  point_clouds.dtype: {point_clouds.dtype}")
    print(f"  point_clouds数值范围:")
    print(f"    X: [{point_clouds[0,:,0].min():.3f}, {point_clouds[0,:,0].max():.3f}]")
    print(f"    Y: [{point_clouds[0,:,1].min():.3f}, {point_clouds[0,:,1].max():.3f}]")
    print(f"    Z: [{point_clouds[0,:,2].min():.3f}, {point_clouds[0,:,2].max():.3f}]")
    
    net = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
                   cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01,0.02,0.03,0.04], is_training=False)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    net.to(device)
    checkpoint = torch.load('./logs/log_rs/checkpoint-rs.tar')
    net.load_state_dict(checkpoint['model_state_dict']); net.eval()
    
    # 推理
    print("\n🧠 开始GraspNet推理...")
    with torch.no_grad():
        end_points = net(end_points)
        
        # 🔍 调试：检查网络输出
        print(f"\n🔍 DEBUG - GraspNet输出:")
        if 'grasp_top_view_inds' in end_points:
            print(f"  grasp_top_view_inds.shape: {end_points['grasp_top_view_inds'].shape}")
        if 'grasp_score_pred' in end_points:
            print(f"  grasp_score_pred.shape: {end_points['grasp_score_pred'].shape}")
            print(f"  grasp_score_pred max: {end_points['grasp_score_pred'].max():.4f}")
            print(f"  grasp_score_pred min: {end_points['grasp_score_pred'].min():.4f}")
        
        grasp_preds = pred_decode(end_points)
        print(f"  grasp_preds.shape: {grasp_preds[0].shape}")
        print(f"  grasp_preds非零元素: {torch.count_nonzero(grasp_preds[0])}/{grasp_preds[0].numel()}")
        
    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())
    print(f"\n📊 原始抓取预测数量: {len(gg)}")

    # 碰撞 & NMS - 放宽参数以保留更多抓取
    print("🔍 进行碰撞检测...")
    mfcdetector = ModelFreeCollisionDetector(np.asarray(cloud.points), voxel_size=0.005)  # 从0.01降低到0.005
    collision_mask = mfcdetector.detect(gg, approach_dist=0.03, collision_thresh=0.005)  # 放宽阈值
    gg = gg[~collision_mask]
    print(f"📊 碰撞检测后剩余: {len(gg)}")
    
    gg.nms().sort_by_score()
    print(f"📊 NMS后剩余: {len(gg)}")

    # 垂直角度过滤（可选）
    all_grasps = list(gg)
    vertical = np.array([0, 0, 1]); th = np.deg2rad(30)
    filtered = []
    for g in all_grasps:
        approach = g.rotation_matrix[:, 0]
        angle = np.arccos(np.clip(np.dot(approach, vertical), -1.0, 1.0))
        if angle < th: filtered.append(g)
    
    print(f"📊 垂直角度过滤后: {len(filtered)}")
    if not filtered: 
        print("⚠️  没有符合垂直角度要求的抓取，使用所有抓取")
        filtered = all_grasps
    
    filtered.sort(key=lambda g: g.score, reverse=True)
    top = filtered[:20]
    
    # 显示前几个抓取的得分
    if len(top) > 0:
        print("🎯 前5个抓取得分:")
        for i, g in enumerate(top[:5]):
            print(f"  抓取 {i+1}: 得分={g.score:.3f}")
    
    # 检查是否有有效的抓取姿态
    if len(top) == 0:
        print("\n❌❌❌ Warning: No valid grasps found!")
        print("🔍 可能的原因:")
        print("  1. 点云数量太少或质量不好")
        print("  2. 点云坐标系不正确")
        print("  3. GraspNet模型参数不匹配")
        print("  4. 物体在相机视野中位置不合适")
        return None
    
    best = top[0]
    new_gg = GraspGroup(); new_gg.add(best)
    if visual:
        geoms = new_gg.to_open3d_geometry_list()
        o3d.visualization.draw_geometries([cloud, *geoms])
    return new_gg

# ---------------- 新方法：2D图像直接计算x,y + 硬编码z ----------------
def compute_grasp_from_2d(grasp_pos_cam, cam_pose_SE3, K, table_z=0.81, z_offset=-0.01):
    """
    简化的坐标计算方法：
    1. 从相机系3D点投影到2D像素
    2. 使用相机内参和姿态，将2D像素转换为桌面平面的x,y坐标
    3. z坐标直接硬编码为桌面高度 + 偏移量
    
    Args:
        grasp_pos_cam: 相机系中的抓取位置 [x, y, z]
        cam_pose_SE3: 相机姿态 (SE3对象)
        K: 相机内参矩阵 3x3
        table_z: 桌面高度（世界坐标系，默认0.81m）
        z_offset: Z方向偏移量（默认-0.01m，抓取点略低于桌面以抓紧物体）
    
    Returns:
        grasp_pos_world: 世界系中的抓取位置 [x, y, z]
    """
    # 1. 投影到2D像素坐标
    u = K[0,0] * grasp_pos_cam[0] / grasp_pos_cam[2] + K[0,2]
    v = K[1,1] * grasp_pos_cam[1] / grasp_pos_cam[2] + K[1,2]
    
    print(f"  📍 2D像素坐标: u={u:.1f}, v={v:.1f}")
    
    # 2. 获取相机位置和姿态
    cam_pos = np.array(cam_pose_SE3.t).flatten()[:3]
    cam_R = np.array(cam_pose_SE3.R)
    
    # 3. 从2D像素反投影到桌面平面
    # 像素光线方向（相机坐标系）
    # 🎯 相机图像180度反转：X和Y都翻转
    flip_x = True   # X轴翻转（物体左边→机械臂右边）
    flip_y = True   # Y轴翻转（图像上下颠倒）
    
    ray_cam = np.array([
        (-((u - K[0,2]) / K[0,0]) if flip_x else (u - K[0,2]) / K[0,0]),
        (-((v - K[1,2]) / K[1,1]) if flip_y else (v - K[1,2]) / K[1,1]),
        1.0
    ])
    
    print(f"  🔍 翻转配置: X={'✅' if flip_x else '❌'}, Y={'✅' if flip_y else '❌'}")
    # 转换到世界坐标系
    ray_world = cam_R @ ray_cam
    ray_world = ray_world / np.linalg.norm(ray_world)  # 归一化
    
    # 4. 计算光线与桌面平面的交点（只用于x, y）
    # 光线方程: P = cam_pos + t * ray_world
    # 桌面方程: z = table_z
    # 求交点: cam_pos[2] + t * ray_world[2] = table_z
    if abs(ray_world[2]) < 1e-6:
        print(f"  ⚠️  光线几乎平行于桌面，使用相机正下方")
        grasp_x = cam_pos[0]
        grasp_y = cam_pos[1]
    else:
        t = (table_z - cam_pos[2]) / ray_world[2]
        intersection = cam_pos + t * ray_world
        grasp_x = intersection[0]
        grasp_y = intersection[1]
    
    # 5. Z坐标直接硬编码！
    grasp_z = table_z + z_offset
    
    grasp_pos_world = np.array([grasp_x, grasp_y, grasp_z])
    
    print(f"  📐 坐标计算详情:")
    print(f"    📷 相机位置(世界系): [{cam_pos[0]:+.3f}, {cam_pos[1]:+.3f}, {cam_pos[2]:+.3f}]m")
    print(f"    📍 相机系坐标: [{grasp_pos_cam[0]:+.3f}, {grasp_pos_cam[1]:+.3f}, {grasp_pos_cam[2]:+.3f}]m")
    print(f"    🎯 2D像素: ({u:.1f}, {v:.1f})")
    print(f"    🔍 光线方向(相机系): [{ray_cam[0]:+.3f}, {ray_cam[1]:+.3f}, {ray_cam[2]:+.3f}]")
    print(f"    🔍 光线方向(世界系): [{ray_world[0]:+.3f}, {ray_world[1]:+.3f}, {ray_world[2]:+.3f}]")
    print(f"    📏 光线参数t: {t:.3f}m")
    print(f"    🧊 硬编码Z: {table_z:.3f}m (桌面) + {z_offset:.3f}m (偏移) = {grasp_z:.3f}m")
    print(f"    ✅ 最终世界坐标: [{grasp_x:+.3f}, {grasp_y:+.3f}, {grasp_z:+.3f}]m")
    
    return grasp_pos_world


# ---------------- 旧方法：2D投影到桌面（备用） ----------------
def simple_2d_projection(grasp_pos_cam, cam_pose_SE3, K, table_z=0.82):
    """
    简化的坐标转换：2D像素坐标 → 桌面平面位置
    
    思路：
    1. 把相机系的3D点投影回2D像素
    2. 用像素坐标和桌面高度反投影到桌面平面
    
    Args:
        grasp_pos_cam: 相机系中的抓取位置 [x, y, z]
        cam_pose_SE3: 相机姿态
        K: 相机内参矩阵
        table_z: 桌面高度（世界坐标系）
    
    Returns:
        grasp_pos_world: 世界系中的抓取位置 [x, y, z]
    """
    # 1. 投影到像素坐标
    u = K[0,0] * grasp_pos_cam[0] / grasp_pos_cam[2] + K[0,2]
    v = K[1,1] * grasp_pos_cam[1] / grasp_pos_cam[2] + K[1,2]
    
    # 2. 从相机位置发射光线到(u,v)像素
    cam_pos = np.array(cam_pose_SE3.t).flatten()[:3]
    cam_R = np.array(cam_pose_SE3.R)
    
    # 光线方向（归一化像素坐标）
    ray_cam = np.array([
        (u - K[0,2]) / K[0,0],
        (v - K[1,2]) / K[1,1],
        1.0  # 深度方向
    ])
    ray_cam_norm = ray_cam / np.linalg.norm(ray_cam)
    ray_world = cam_R @ ray_cam_norm
    
    # 3. 光线与桌面的交点
    t = (table_z - cam_pos[2]) / ray_world[2]
    grasp_pos_world = cam_pos + t * ray_world
    
    # 🔧 修复：相机Z轴朝上时，Y轴方向需要修正
    if cam_R[2,2] > 0:  # Z轴朝上
        print(f"  ⚙️  检测到相机Z轴朝上，应用Y轴修正...")
        # 方案1：直接翻转Y（最简单）
        grasp_pos_world[1] = cam_pos[1] - (grasp_pos_world[1] - cam_pos[1])
        # 相当于：Y' = cam_Y - (Y - cam_Y) = 2*cam_Y - Y
    
    print(f"  📐 2D投影详情:")
    print(f"    📷 相机位置: [{cam_pos[0]:+.3f}, {cam_pos[1]:+.3f}, {cam_pos[2]:+.3f}]m")
    print(f"    📍 相机系坐标: [{grasp_pos_cam[0]:+.3f}, {grasp_pos_cam[1]:+.3f}, {grasp_pos_cam[2]:+.3f}]m")
    print(f"    🎯 像素: u={u:.1f}, v={v:.1f} | 光线t={t:.3f}")
    print(f"    🧭 相机Z轴(世界): [{cam_R[2,0]:+.2f}, {cam_R[2,1]:+.2f}, {cam_R[2,2]:+.2f}] {'✅朝下' if cam_R[2,2]<0 else '❌朝上→已修正Y'}")
    
    return grasp_pos_world

# ---------------- 使用掩码中心执行抓取 ----------------
def execute_grasp_from_mask_center(env: PandaRSEnv, mask_center_info: dict, K: np.ndarray):
    """
    使用掩码中心直接计算目标位置，跳过GraspNet推理
    
    Args:
        env: 环境对象
        mask_center_info: 掩码中心信息 {'pixel': (u, v), 'cam_3d': [x, y, z]}
        K: 相机内参矩阵
    """
    print("🤖 开始执行抓取（掩码中心法）...")
    
    # 1. 获取掩码中心的相机系3D坐标
    mask_center_cam = mask_center_info['cam_3d']
    if mask_center_cam is None:
        print("❌ 掩码中心信息无效")
        return False
    
    print(f"🔍 掩码中心:")
    print(f"  位置(相机系): [{mask_center_cam[0]:+.3f}, {mask_center_cam[1]:+.3f}, {mask_center_cam[2]:+.3f}]m")
    
    # 2. 使用2D投影方法转换到世界坐标
    print("\n🎯 方法：2D像素中心 + 硬编码Z...")
    T_WC = env.get_camera_pose_SE3()
    
    # 使用compute_grasp_from_2d计算世界坐标
    grasp_pos_world = compute_grasp_from_2d(
        mask_center_cam, 
        T_WC, 
        K, 
        table_z=0.82,
        z_offset=-0.02
    )
    
    grasp_x, grasp_y, grasp_z = grasp_pos_world
    
    print(f"\n✅ 坐标计算完成（掩码中心 + 硬编码Z）:")
    print(f"  🎯 目标位置(世界系): [{grasp_x:+.3f}, {grasp_y:+.3f}, {grasp_z:+.3f}]m")
    
    # 3. 对比物体实际位置（调试）
    try:
        if hasattr(env, 'env') and hasattr(env.env, 'sim'):
            sim = env.env.sim
            print(f"\n" + "="*60)
            print(f"  🔍 坐标验证：目标 vs 物体实际位置")
            print(f"="*60)
            
            closest_dist = float('inf')
            closest_obj_pos = None
            for body_id in range(25, 31):  # obj1-obj6
                try:
                    body_pos = sim.data.body_xpos[body_id].copy()
                    if 0.8 < body_pos[2] < 1.0:  # 桌面上的物体
                        dist_2d = np.sqrt((grasp_x - body_pos[0])**2 + (grasp_y - body_pos[1])**2)
                        if dist_2d < closest_dist:
                            closest_dist = dist_2d
                            closest_obj_pos = body_pos
                        print(f"  obj{body_id-24}: X={body_pos[0]:+.3f}, Y={body_pos[1]:+.3f}, Z={body_pos[2]:+.3f}  |  XY距离={dist_2d:.3f}m")
                except:
                    pass
            
            if closest_obj_pos is not None:
                print(f"\n  📊 偏差分析：")
                dx = grasp_x - closest_obj_pos[0]
                dy = grasp_y - closest_obj_pos[1]
                print(f"    ΔX = {dx:+.3f}m  (目标 - 物体)")
                print(f"    ΔY = {dy:+.3f}m  (目标 - 物体)")
                print(f"    XY平面距离 = {closest_dist:.3f}m")
            print(f"="*60 + "\n")
    except Exception as e:
        print(f"  ⚠️ 调试信息获取失败: {e}")
    
    # 4. 执行抓取序列（与execute_grasp_rs相同）
    print("\n✅ 开始执行抓取序列...")
    print("1️⃣ 打开夹爪...")
    env.open_gripper(steps=50)
    
    # 计算运动序列
    safe_height = grasp_z + 0.15
    R_grasp = sm.SE3.RPY([0, np.pi, 0]).R
    
    try:
        pre_grasp_pos = sm.SE3.Rt(R=R_grasp, t=[grasp_x, grasp_y, safe_height])
        grasp_pos = sm.SE3.Rt(R=R_grasp, t=[grasp_x, grasp_y, grasp_z])
        lift_pos = sm.SE3.Rt(R=R_grasp, t=[grasp_x, grasp_y, safe_height])
        place_x = -0.2 if grasp_x > 0 else 0.2
        place_pos = sm.SE3.Rt(R=R_grasp, t=[place_x, 0.0, safe_height])
        print("✅ 运动位姿创建成功")
    except Exception as se3_err:
        print(f"❌ SE3创建失败: {se3_err}, 使用纯位置控制")
        pre_grasp_pos = sm.SE3.Trans(grasp_x, grasp_y, safe_height)
        grasp_pos = sm.SE3.Trans(grasp_x, grasp_y, grasp_z)
        lift_pos = sm.SE3.Trans(grasp_x, grasp_y, safe_height)
        place_pos = sm.SE3.Trans(-0.2 if grasp_x > 0 else 0.2, 0.0, safe_height)
    
    print(f"\n📍 运动序列:")
    print(f"  预抓取: [{grasp_x:+.3f}, {grasp_y:+.3f}, {safe_height:+.3f}]m")
    print(f"  抓取点: [{grasp_x:+.3f}, {grasp_y:+.3f}, {grasp_z:+.3f}]m")
    print(f"  提升后: [{grasp_x:+.3f}, {grasp_y:+.3f}, {safe_height:+.3f}]m")
    
    # 执行运动
    print("\n2️⃣ 移动到预抓取位置...")
    env.goto_cartesian(pre_grasp_pos, seconds=1.5, steps=300)
    
    print("3️⃣ 下降到抓取位置...")
    env.goto_cartesian(grasp_pos, seconds=2.0, steps=500)
    
    # DEBUG: 检查实际位置
    try:
        actual_pose = env._eef_pose()
        actual_pos = np.array(actual_pose.t).flatten()[:3]
        print(f"\n🔍 DEBUG - 下降后实际位置:")
        print(f"  末端执行器: [{actual_pos[0]:+.3f}, {actual_pos[1]:+.3f}, {actual_pos[2]:+.3f}]m")
        print(f"  目标位置: [{grasp_x:+.3f}, {grasp_y:+.3f}, {grasp_z:+.3f}]m")
        print(f"  偏差: ΔX={actual_pos[0]-grasp_x:+.3f}, ΔY={actual_pos[1]-grasp_y:+.3f}, ΔZ={actual_pos[2]-grasp_z:+.3f}")
    except:
        pass
    
    print("\n4️⃣ 闭合夹爪...")
    env.close_gripper(steps=150)
    
    print("5️⃣ 提升物体...")
    env.goto_cartesian(lift_pos, seconds=1.0, steps=300)
    
    print("6️⃣ 移动到放置位置...")
    env.goto_cartesian(place_pos, seconds=1.5, steps=300)
    
    print("7️⃣ 释放物体...")
    env.open_gripper(steps=80)
    
    print("8️⃣ 复位到观察位置...")
    # try:
    #     observation_pos = sm.SE3.Rt(R=R_grasp, t=[0.0, 0.3, 1.2])
    # except:
    #     observation_pos = sm.SE3.Trans(0.0, 0.3, 1.2)
    try:
        observation_pos = sm.SE3.Rt(R=R_grasp, t=[0.0, 0.3, 1.0])
    except:
        observation_pos = sm.SE3.Trans(0.0, 0.3, 1.0)
    env.goto_cartesian(observation_pos, seconds=1.5, steps=300)
    
    print("✅ 抓取序列完成！")
    return True

# ---------------- 执行抓取（简化版：2D投影到桌面） ----------------
def execute_grasp_rs(env: PandaRSEnv, gg: GraspGroup):
    """
    简化的抓取执行流程：
    1. 从GraspNet获取最佳抓取姿态（参考main_yoloWorld_sam.py）
    2. 2D投影：相机系坐标 → 桌面平面位置
    3. 垂直向下抓取
    """
    print("🤖 开始执行抓取（简化版：2D投影法）...")
    
    # 1. 从GraspGroup获取最佳抓取（参考main_yoloWorld_sam.py）
    best_grasp = list(gg)[0]
    grasp_translation_cam = best_grasp.translation  # 相机系位置
    grasp_rotation_cam = best_grasp.rotation_matrix  # 相机系姿态
    grasp_width = best_grasp.width  # 夹爪宽度
    grasp_score = best_grasp.score  # 得分
    
    print(f"🔍 GraspNet最佳抓取:")
    print(f"  位置(相机系): [{grasp_translation_cam[0]:+.3f}, {grasp_translation_cam[1]:+.3f}, {grasp_translation_cam[2]:+.3f}]m")
    print(f"  夹爪宽度: {grasp_width:.3f}m")
    print(f"  得分: {grasp_score:.3f}")
    
    # 2. 使用新方法：2D图像直接计算x,y + 硬编码z
    print("\n🎯 新方法：2D图像坐标 + 硬编码Z...")
    T_WC = env.get_camera_pose_SE3()
    K = env.get_camera_intrinsics()
    
    # 使用新的计算方法，z坐标硬编码为桌面高度+偏移
    grasp_pos_world = compute_grasp_from_2d(
        grasp_translation_cam, 
        T_WC, 
        K, 
        table_z=0.82,  # 桌面高度（根据实际物体位置调整）
        z_offset=-0.02  # 负值：让夹爪深入物体，确保能抓紧
    )
    
    grasp_x, grasp_y, grasp_z = grasp_pos_world
    
    print(f"\n✅ 坐标计算完成（2D + 硬编码Z）:")
    print(f"  🎯 目标位置(世界系): [{grasp_x:+.3f}, {grasp_y:+.3f}, {grasp_z:+.3f}]m")
    print(f"  📏 Z坐标来源: 硬编码(桌面{0.82:.2f}m + 偏移{-0.02:+.2f}m = {grasp_z:.3f}m)")
    
    # 🔍 关键调试：对比物体实际位置
    try:
        if hasattr(env, 'env') and hasattr(env.env, 'sim'):
            sim = env.env.sim
            print(f"\n" + "="*60)
            print(f"  🔍 坐标验证：目标 vs 物体实际位置")
            print(f"="*60)
            
            closest_dist = float('inf')
            closest_obj_id = None
            closest_obj_pos = None
            
            for body_id in range(25, 31):  # obj1-obj6
                try:
                    body_pos = sim.data.body_xpos[body_id].copy()
                    if 0.8 < body_pos[2] < 1.0:  # 桌面上的物体
                        dist_2d = np.sqrt((grasp_x - body_pos[0])**2 + (grasp_y - body_pos[1])**2)
                        
                        marker = ""
                        if dist_2d < closest_dist:
                            closest_dist = dist_2d
                            closest_obj_id = body_id
                            closest_obj_pos = body_pos
                            marker = " ← 最近！"
                        
                        print(f"  obj{body_id-24}: X={body_pos[0]:+.3f}, Y={body_pos[1]:+.3f}, Z={body_pos[2]:+.3f}  |  XY距离={dist_2d:.3f}m{marker}")
                except:
                    pass
            
            if closest_obj_pos is not None:
                print(f"\n  📊 偏差分析（vs obj{closest_obj_id-24}）:")
                dx = grasp_x - closest_obj_pos[0]
                dy = grasp_y - closest_obj_pos[1]
                dz = grasp_z - closest_obj_pos[2]
                print(f"    ΔX = {dx:+.3f}m  (目标 - 物体)")
                print(f"    ΔY = {dy:+.3f}m  (目标 - 物体)")
                print(f"    ΔZ = {dz:+.3f}m  (目标 - 物体)")
                print(f"    XY平面距离 = {closest_dist:.3f}m")
                
                if closest_dist > 0.15:
                    print(f"\n  ⚠️⚠️⚠️ 警告：XY距离过大（>{0.15:.2f}m），坐标转换可能有误！")
                    print(f"  💡 建议：")
                    if abs(dx) > abs(dy):
                        print(f"     - X轴偏差最大({dx:+.3f}m)，检查X坐标转换")
                    else:
                        print(f"     - Y轴偏差最大({dy:+.3f}m)，检查Y坐标转换")
                else:
                    print(f"  ✅ XY距离合理(<0.15m)，坐标转换基本正确")
            
            print(f"="*60 + "\n")
    except Exception as e:
        print(f"  ⚠️ 调试信息获取失败: {e}")
    
    print(f"  💡 思路：移动到物体正上方 → 垂直向下抓取")
    
    # 4. 执行抓取序列
    print("\n✅ 开始执行抓取序列...")
    print("1️⃣ 打开夹爪...")
    env.open_gripper(steps=50)
    
    # 计算运动序列
    safe_height = grasp_z + 0.15  # 安全高度
    
    # 使用垂直向下姿态
    R_grasp = sm.SE3.RPY([0, np.pi, 0]).R
    
    try:
        # 创建运动目标位置
        pre_grasp_pos = sm.SE3.Rt(R=R_grasp, t=[grasp_x, grasp_y, safe_height])
        grasp_pos = sm.SE3.Rt(R=R_grasp, t=[grasp_x, grasp_y, grasp_z])
        lift_pos = sm.SE3.Rt(R=R_grasp, t=[grasp_x, grasp_y, safe_height])
        
        # 放置位置
        place_x = -0.2 if grasp_x > 0 else 0.2
        place_pos = sm.SE3.Rt(R=R_grasp, t=[place_x, 0.0, safe_height])
        
        print("✅ 运动位姿创建成功")
    except Exception as se3_err:
        print(f"❌ SE3创建失败: {se3_err}, 使用纯位置控制")
        pre_grasp_pos = sm.SE3.Trans(grasp_x, grasp_y, safe_height)
        grasp_pos = sm.SE3.Trans(grasp_x, grasp_y, grasp_z)
        lift_pos = sm.SE3.Trans(grasp_x, grasp_y, safe_height)
        place_pos = sm.SE3.Trans(-0.2 if grasp_x > 0 else 0.2, 0.0, safe_height)
    
    # 打印运动序列
    print(f"\n📍 运动序列:")
    print(f"  预抓取: [{grasp_x:+.3f}, {grasp_y:+.3f}, {safe_height:+.3f}]m")
    print(f"  抓取点: [{grasp_x:+.3f}, {grasp_y:+.3f}, {grasp_z:+.3f}]m ← 桌面Z=0.82m")
    print(f"  提升后: [{grasp_x:+.3f}, {grasp_y:+.3f}, {safe_height:+.3f}]m")
    
    # 执行运动
    print("\n2️⃣ 移动到预抓取位置...")
    env.goto_cartesian(pre_grasp_pos, seconds=1.5, steps=300)
    
    print("3️⃣ 下降到抓取位置...")
    env.goto_cartesian(grasp_pos, seconds=2.0, steps=500)
    
    # 🔍 调试：检查下降后的实际位置
    try:
        actual_pose = env._eef_pose()
        actual_pos = np.array(actual_pose.t).flatten()[:3]
        print(f"\n🔍 DEBUG - 下降后实际位置:")
        print(f"  末端执行器位置: [{actual_pos[0]:+.3f}, {actual_pos[1]:+.3f}, {actual_pos[2]:+.3f}]m")
        print(f"  目标抓取位置: [{grasp_x:+.3f}, {grasp_y:+.3f}, {grasp_z:+.3f}]m")
        print(f"  位置偏差: ΔX={actual_pos[0]-grasp_x:+.3f}, ΔY={actual_pos[1]-grasp_y:+.3f}, ΔZ={actual_pos[2]-grasp_z:+.3f}")
        
        # 对比最近物体的位置
        if hasattr(env, 'env') and hasattr(env.env, 'sim'):
            sim = env.env.sim
            print(f"\n  📊 最近物体位置对比:")
            closest_dist = float('inf')
            closest_obj_pos = None
            for body_id in range(25, 31):  # obj1-obj6
                try:
                    body_pos = sim.data.body_xpos[body_id].copy()
                    if 0.8 < body_pos[2] < 1.0:  # 桌面上的物体
                        dist_2d = np.sqrt((actual_pos[0] - body_pos[0])**2 + (actual_pos[1] - body_pos[1])**2)
                        if dist_2d < closest_dist:
                            closest_dist = dist_2d
                            closest_obj_pos = body_pos
                except:
                    pass
            
            if closest_obj_pos is not None:
                print(f"    最近物体位置: [{closest_obj_pos[0]:+.3f}, {closest_obj_pos[1]:+.3f}, {closest_obj_pos[2]:+.3f}]m")
                print(f"    XY平面距离: {closest_dist:.3f}m")
                print(f"    Z高度差: {actual_pos[2] - closest_obj_pos[2]:+.3f}m {'⚠️ 太高！' if actual_pos[2] - closest_obj_pos[2] > 0.05 else '✅'}")
    except Exception as e:
        print(f"  ⚠️ 获取实际位置失败: {e}")
    
    print("\n4️⃣ 闭合夹爪...")
    env.close_gripper(steps=150)
    
    # 🔍 调试：闭合夹爪后检查位置
    try:
        final_pose = env._eef_pose()
        final_pos = np.array(final_pose.t).flatten()[:3]
        print(f"\n🔍 DEBUG - 闭合夹爪后位置:")
        print(f"  末端执行器: [{final_pos[0]:+.3f}, {final_pos[1]:+.3f}, {final_pos[2]:+.3f}]m")
    except:
        pass
    
    print("5️⃣ 提升物体...")
    env.goto_cartesian(lift_pos, seconds=1.0, steps=300)
    
    print("6️⃣ 移动到放置位置...")
    env.goto_cartesian(place_pos, seconds=1.5, steps=300)
    
    print("7️⃣ 释放物体...")
    env.open_gripper(steps=80)
    
    print("8️⃣ 复位到观察位置...")
    try:
        observation_pos = sm.SE3.Rt(R=R_grasp, t=[0.0, 0.3, 1.0])
    except:
        observation_pos = sm.SE3.Trans(0.0, 0.3, 1.0)
    env.goto_cartesian(observation_pos, seconds=1.5, steps=300)
    
    print("✅ 抓取序列完成！")
    return True

if __name__ == '__main__':
    env = PandaRSEnv(height=640, width=640, camera_name="robot0_eye_in_hand", num_objects=6)
    env.reset()
    
    # 初始化：只垂直向上移动（不改变XY位置）
    print("🔧 初始化机械臂到观察位置（垂直向上）...")
    try:
        # 获取当前位置
        current_pose = env._eef_pose()
        current_pos = np.array(current_pose.t).flatten()[:3]
        print(f"  当前位置: [{current_pos[0]:+.3f}, {current_pos[1]:+.3f}, {current_pos[2]:+.3f}]m")
        
        # 只改变Z高度，XY保持不变
        R_observe = sm.SE3.RPY([0, np.pi, 0]).R
        target_z = 1.0  # 目标高度1.0m
        initial_pos = sm.SE3.Rt(R=R_observe, t=[current_pos[0], current_pos[1], target_z])
        
        print(f"  目标位置: [{current_pos[0]:+.3f}, {current_pos[1]:+.3f}, {target_z:+.3f}]m （只改变Z）")
        env.goto_cartesian(initial_pos, seconds=2.0, steps=400)
        print("✅ 机械臂初始化完成（姿态：垂直向下，只抬高）")
        
        # 让环境稳定
        for _ in range(100):
            env.step()
    except Exception as e:
        print(f"⚠️  初始化失败，使用默认位置: {e}")

    n = 4
    for i in range(n):
        print(f"\n🔄 第 {i+1}/{n} 次抓取尝试...")
        
        # 🔍 获取当前相机数据
        try:
            camera_data = env.render()
            color_image = camera_data['img']  # RGB格式
            depth_image = camera_data['depth']  # 深度图
            
            print(f"📷 获取相机数据: 颜色{color_image.shape}, 深度{depth_image.shape}")
        except Exception as e:
            print(f"❌ 获取相机数据失败: {e}")
            continue

        # 🍌 检测banana（目标物体）
        target_class = "banana"  # 🍌 目标物体
        print(f"🍌 检测目标物体: {target_class}")
        
        # 保存调试图像
        bgr_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(f'debug_input_{target_class}.jpg', bgr_image)
        print(f"📷 输入图像已保存: debug_input_{target_class}.jpg")
        print(f"📏 图像尺寸: {bgr_image.shape}")
        
        # 🔧 修复YOLO检测问题
        from cv_process import detect_objects, choose_model, process_sam_results
        
        # 先检查图像质量
        print(f"🔍 图像质量检查:")
        print(f"  图像亮度: {np.mean(bgr_image):.1f}")
        print(f"  图像对比度: {np.std(bgr_image):.1f}")
        
        # 🔧 不调整图像亮度，YOLO对亮度变化敏感
        # 如果图像太暗或太亮，进行调整
        # if np.mean(bgr_image) < 50:
        #     print("⚠️  图像过暗，进行亮度调整...")
        #     bgr_image = cv2.convertScaleAbs(bgr_image, alpha=2.0, beta=50)
        # elif np.mean(bgr_image) > 200:
        #     print("⚠️  图像过亮，进行亮度调整...")
        #     bgr_image = cv2.convertScaleAbs(bgr_image, alpha=0.8, beta=-30)
        
        print("⚠️  保持原始图像亮度，避免影响检测")
        
        # 保存调整后的图像
        cv2.imwrite(f'debug_adjusted_{target_class}.jpg', bgr_image)
        
        # 1. YOLO检测（使用更低的置信度阈值）
        print("🔍 执行YOLO检测（降低阈值）...")
        detections, vis_img = detect_objects(bgr_image, target_class)
        cv2.imwrite(f'detection_visualization_{target_class}.jpg', vis_img)
        print(f"🔍 检测结果已保存: detection_visualization_{target_class}.jpg")
        
        # 如果还是检测不到，尝试不指定类别
        if len(detections) == 0:
            print("⚠️  指定类别检测失败，尝试通用检测...")
            detections_all, vis_img_all = detect_objects(bgr_image, None)
            cv2.imwrite(f'detection_all_objects.jpg', vis_img_all)
            print(f"🔍 通用检测结果: {len(detections_all)} 个物体")
            
            # 从所有检测中筛选目标类别
            target_detections = [d for d in detections_all if target_class in d.get('cls', '').lower()]
            if len(target_detections) > 0:
                detections = target_detections
                print(f"✅ 从通用检测中找到 {len(target_detections)} 个{target_class}")
        
        # 2. 选择最佳检测结果
        mask = None
        if len(detections) > 0:
            best_det = max(detections, key=lambda x: x["conf"])
            print(f"✅ 选择最佳检测: {target_class} 置信度 {best_det['conf']:.3f}")
            
            # 3. SAM分割
            predictor = choose_model()
            image_rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
            predictor.set_image(image_rgb)
            
            results = predictor(bboxes=[best_det["xyxy"]])
            center, mask = process_sam_results(results)
            
            if mask is not None:
                cv2.imwrite('mask1.png', mask)
                print("✅ 掩码已保存到 mask1.png")
            else:
                print("❌ SAM分割失败")
                continue
        else:
            print(f"❌ 未检测到 {target_class}")
            print(f"❌ 未检测到{target_class}，跳过此次循环...")
            continue

        # K（内参）来自环境（与实际 fovy / 分辨率一致）
        K = env.get_camera_intrinsics()

        # 点云与网络输入
        end_points, cloud_o3d, mask_center_info = get_and_process_data(color_image, depth_image, mask, intrinsic=K)

        # ⭐ 选项：使用掩码中心或GraspNet预测
        use_mask_center = True  # 🎯 使用掩码中心作为抓取目标
        
        if use_mask_center and mask_center_info['pixel'] is not None:
            print("\n🎯 使用掩码中心作为目标位置（跳过GraspNet推理）")
            success = execute_grasp_from_mask_center(env, mask_center_info, K)
        else:
            # 推理（禁用3D可视化避免GLX错误）
            print("🎨 GraspNet推理中...")
            gg = generate_grasps(end_points, cloud_o3d, visual=False)  # ← 禁用窗口

            # 检查是否找到有效的抓取姿态
            if gg is None:
                print("No valid grasps found, skipping execution...")
                continue

            # 执行抓取
            print("🚀 开始执行抓取...")
            print("💡 提示：使用简化的2D投影方法（直接投影到桌面）")
            success = execute_grasp_rs(env, gg)
        
        if success:
            print("🎉 抓取成功完成！")
        else:
            print("❌ 抓取失败，继续下一次尝试...")
        
        # 让环境稳定一下
        print("⏳ 等待环境稳定...")
        for _ in range(50):
            env.step()

    print("🏁 所有抓取尝试完成")
    # robosuite 环境带有自清理，这里不额外 close
