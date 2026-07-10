import os
import sys
import numpy as np
import open3d as o3d
import scipy.io as scio
import torch
from PIL import Image
import spatialmath as sm

import cv2
import mujoco

from graspnetAPI import GraspGroup

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'models'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'dataset'))
sys.path.append(os.path.join(ROOT_DIR, 'graspnet-baseline', 'utils'))
sys.path.append(os.path.join(ROOT_DIR, 'manipulator_grasp'))

from graspnet import GraspNet, pred_decode
from graspnet_dataset import GraspNetDataset
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image

from manipulator_grasp.arm.motion_planning import *
from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv

# 导入 cv_process 中的 segment_image
from cv_process import segment_image
from ultralytics import YOLO

# Initialize YOLO model
try:
    yolo_model = YOLO("yolov8s-world.pt") #yolov8x-worldv2.pt
except:
    print("Warning: yolov8x-worldv2.pt not found, falling back to yolov8s-world.pt")
    yolo_model = YOLO("yolov8s-world.pt") 

# ================= 仿真执行抓取动作 ====================
def execute_grasp(env, gg):
    """
    执行抓取动作，控制机器人从初始位置移动到抓取位置，并完成抓取操作。
    """
    robot = env.robot
    T_wb = robot.base

    # 0.初始准备阶段
    q_current = robot.get_joint()
    T_wt = robot.fkine(q_current)  # TCP相对于世界坐标系的位姿
    
    # [Calibrated] Correct T_tc matrix
    T_tc_mujoco = sm.SE3(np.array([
        [-0.00000000, 0.00000000, -1.00000000, -0.09800000],
        [1.00000000, -0.00000000, -0.00000000, -0.00000000],
        [-0.00000000, -1.00000000, -0.00000000, -0.04700000],
        [0.00000000, 0.00000000, 0.00000000, 1.00000000],
    ]))
    
    # Convert from OpenGL frame (MuJoCo) to OpenCV Optical Frame (+Z forward)
    T_gl_cv = sm.SE3.Rx(np.pi)
    T_tc = T_tc_mujoco * T_gl_cv
    
    T_wc = T_wt * T_tc  # 相机(Optical Frame)相对于世界坐标系的位姿
    
    # [CRITICAL] Copying exact formulation from main_yoloWorld_sam.py
    T_co = sm.SE3.Trans(gg.translations[0]) * sm.SE3(sm.SO3.TwoVectors(x=gg.rotation_matrices[0][:, 0], y=gg.rotation_matrices[0][:, 1]))
    
    T_wo = T_wc * T_co
    
    print("\n[Debug] Grasp Execution Poses:")
    print(f"  Object (T_wo):    {T_wo.t}")

    action = np.zeros(7)

    # 2.接近抓取位姿
    time2 = 2.0
    q0 = robot.get_joint()
    robot.set_joint(q0)
    T1 = robot.get_cartesian()
    
    T2 = T_wo * sm.SE3(-0.1, 0.0, 0.0)
    if T2.t[2] < 0.825: T2.t[2] = 0.825 # 地面防撞保护 (桌面提高到 0.82)

    position_parameter1 = LinePositionParameter(T1.t, T2.t)
    attitude_parameter1 = OneAttitudeParameter(sm.SO3(T1.R), sm.SO3(T2.R))
    cartesian_parameter1 = CartesianParameter(position_parameter1, attitude_parameter1)
    velocity_parameter1 = QuinticVelocityParameter(time2)
    trajectory_parameter1 = TrajectoryParameter(cartesian_parameter1, velocity_parameter1)
    planner2 = TrajectoryPlanner(trajectory_parameter1)
    
    time_array = [0.0, time2]
    planner_array = [planner2]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    
    print("Moving to pre-grasp pose...")
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0: break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break

    # 3.执行抓取
    time3 = 1.5
    T3 = T_wo
    if T3.t[2] < 0.83: T3.t[2] = 0.83 # 抓取点防撞微调

    position_parameter2 = LinePositionParameter(T2.t, T3.t)
    attitude_parameter2 = OneAttitudeParameter(sm.SO3(T2.R), sm.SO3(T3.R))
    cartesian_parameter2 = CartesianParameter(position_parameter2, attitude_parameter2)
    velocity_parameter2 = QuinticVelocityParameter(time3)
    trajectory_parameter2 = TrajectoryParameter(cartesian_parameter2, velocity_parameter2)
    planner3 = TrajectoryPlanner(trajectory_parameter2)
    
    time_array = [0.0, time3]
    planner_array = [planner3]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num) 
    time_cumsum = np.cumsum(time_array)
    
    print("Moving to grasp pose...")
    for timei in times:
        for j in range(len(time_cumsum)): 
            if timei == 0.0: break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break
    
    print("Closing gripper...")
    for i in range(500):
        action[-1] += 1.0 # 加快闭合
        action[-1] = np.min([action[-1], 255])
        env.step(action)

    # 4.提起物体
    time4 = 1.5
    T4 = sm.SE3.Trans(0.0, 0.0, 0.3) * T3
    
    position_parameter3 = LinePositionParameter(T3.t, T4.t)
    attitude_parameter3 = OneAttitudeParameter(sm.SO3(T3.R), sm.SO3(T4.R))
    cartesian_parameter3 = CartesianParameter(position_parameter3, attitude_parameter3)
    velocity_parameter3 = QuinticVelocityParameter(time4)
    trajectory_parameter3 = TrajectoryParameter(cartesian_parameter3, velocity_parameter3)
    planner4 = TrajectoryPlanner(trajectory_parameter3)

    # 5.水平移动物体
    time5 = 2.5
    # 放置点修改为与 main_yoloWorld_sam.py 一致
    T5 = sm.SE3.Trans(1.4, 0.3, T4.t[2]) * sm.SE3(sm.SO3(T4.R)) 
    
    position_parameter4 = LinePositionParameter(T4.t, T5.t)
    attitude_parameter4 = OneAttitudeParameter(sm.SO3(T4.R), sm.SO3(T5.R))
    cartesian_parameter4 = CartesianParameter(position_parameter4, attitude_parameter4)
    velocity_parameter4 = QuinticVelocityParameter(time5)
    trajectory_parameter4 = TrajectoryParameter(cartesian_parameter4, velocity_parameter4)
    planner5 = TrajectoryPlanner(trajectory_parameter4)

    # 6.放置物体
    time6 = 1.5
    T6 = sm.SE3.Trans(0.0, 0.0, -0.1) * T5
    if T6.t[2] < 0.8: T6.t[2] = 0.8 # 放置高度控制

    position_parameter6 = LinePositionParameter(T5.t, T6.t)
    attitude_parameter6 = OneAttitudeParameter(sm.SO3(T5.R), sm.SO3(T6.R))
    cartesian_parameter6 = CartesianParameter(position_parameter6, attitude_parameter6)
    velocity_parameter6 = QuinticVelocityParameter(time6)
    trajectory_parameter6 = TrajectoryParameter(cartesian_parameter6, velocity_parameter6)
    planner6 = TrajectoryPlanner(trajectory_parameter6)

    print("Transporting and placing...")
    time_array = [0.0, time4, time5, time6]
    planner_array = [planner4, planner5, planner6]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0: break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break
    
    print("Opening gripper...")
    for i in range(500):
        action[-1] -= 1.0
        action[-1] = np.max([action[-1], 0])
        env.step(action)

    # 7.撤退
    time7 = 1.5
    T7 = sm.SE3.Trans(0.0, 0.0, 0.2) * T6
    position_parameter7 = LinePositionParameter(T6.t, T7.t)
    attitude_parameter7 = OneAttitudeParameter(sm.SO3(T6.R), sm.SO3(T7.R))
    cartesian_parameter7 = CartesianParameter(position_parameter7, attitude_parameter7)
    velocity_parameter7 = QuinticVelocityParameter(time7)
    trajectory_parameter7 = TrajectoryParameter(cartesian_parameter7, velocity_parameter7)
    planner7 = TrajectoryPlanner(trajectory_parameter7)
    
    time_array = [0.0, time7]
    planner_array = [planner7]
    total_time = np.sum(time_array)
    time_step_num = round(total_time / 0.002) + 1
    times = np.linspace(0.0, total_time, time_step_num)
    time_cumsum = np.cumsum(time_array)
    
    print("Retreating...")
    for timei in times:
        for j in range(len(time_cumsum)):
            if timei == 0.0: break
            if timei <= time_cumsum[j]:
                planner_interpolate = planner_array[j - 1].interpolate(timei - time_cumsum[j - 1])
                if isinstance(planner_interpolate, np.ndarray):
                    joint = planner_interpolate
                    robot.move_joint(joint)
                else:
                    robot.move_cartesian(planner_interpolate)
                    joint = robot.get_joint()
                action[:6] = joint
                env.step(action)
                break

# ================= 数据处理并生成输入 ====================
def get_and_process_data(color, depth, mask):
    height = color.shape[0]
    width = color.shape[1]
    fovy = np.pi / 4
    focal = height / (2.0 * np.tan(fovy / 2.0))
    c_x = width / 2.0
    c_y = height / 2.0
    intrinsic = np.array([
        [focal, 0.0, c_x],    
        [0.0, focal, c_y],   
        [0.0, 0.0, 1.0]
    ])
    factor_depth = 1.0

    camera = CameraInfo(width, height, intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2], factor_depth)
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)

    mask_bool = (mask > 0) & (depth < 2.0)
    cloud_masked = cloud[mask_bool]
    color_masked = color[mask_bool]

    NUM_POINT = 20000 
    if len(cloud_masked) >= NUM_POINT:
        idxs = np.random.choice(len(cloud_masked), NUM_POINT, replace=False)
    else:
        idxs1 = np.arange(len(cloud_masked))
        idxs2 = np.random.choice(len(cloud_masked), NUM_POINT - len(cloud_masked), replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)
    
    cloud_sampled = cloud_masked[idxs]
    color_sampled = color_masked[idxs]

    cloud_o3d = o3d.geometry.PointCloud()
    cloud_o3d.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
    cloud_o3d.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cloud_sampled_tensor = torch.from_numpy(cloud_sampled[np.newaxis].astype(np.float32)).to(device)

    end_points = dict()
    end_points['point_clouds'] = cloud_sampled_tensor
    end_points['cloud_colors'] = color_sampled

    return end_points, cloud_o3d

# =================== 获取抓取预测 ====================
def generate_grasps(end_points, cloud, visual=True):
    net = GraspNet(input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
                   cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01, 0.02, 0.03, 0.04], is_training=False)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    net.to(device)
    checkpoint = torch.load('./logs/log_rs/checkpoint-rs.tar')
    net.load_state_dict(checkpoint['model_state_dict'])
    net.eval()

    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)
    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy()) 
    
    if len(cloud.points) > 0:
        mfcdetector = ModelFreeCollisionDetector(np.asarray(cloud.points), voxel_size=0.01)
        collision_mask = mfcdetector.detect(gg, approach_dist=0.05, collision_thresh=0.01)
        gg = gg[~collision_mask]

    gg.nms()
    gg.sort_by_score()
    
    if len(gg) > 0:
        print(f"Found {len(gg)} valid grasps.")
        if visual:
            grippers = gg[:20].to_open3d_geometry_list() 
            o3d.visualization.draw_geometries([cloud, *grippers], window_name="GraspNet Result")
        return gg[:20]
    else:
        print("No valid grasps found.")
        return None

# ================= 主程序 ====================
if __name__ == '__main__':
    
    env = UR5GraspEnv(scene_file='scene.xml')
    env.reset()

    # 增加安定时间，确保物体完全掉落并静止
    for i in range(2000):
        env.step()
        
    print("\n[INFO] Starting Check Loop...")
    input(">>> Simulation settled. Press Enter to capture and open camera view... <<<")
    
    imgs = env.render()
    color_img_rgb = imgs['img']
    depth_img = imgs['depth']
    
    color_img_bgr = cv2.cvtColor(color_img_rgb, cv2.COLOR_RGB2BGR)
    
    cv2.imshow('Robot Eye-in-Hand Camera', color_img_bgr)
    print("Camera view captured. Press any key to continue...")
    cv2.waitKey(0) 

    print("Running YOLO-World detection...")

    target_classes = [
        "black marker", "bleach cleanser", "blue moon cleanser",
        "gelatin box", "magic clean", "pink tea box",
        "red marker", "remote controller", "repellent", "shampoo",
        "banana", "apple"
    ]
    yolo_model.set_classes(target_classes)
    
    temp_img_path = "temp_view.png"
    cv2.imwrite(temp_img_path, color_img_bgr)
    
    results = yolo_model.predict(temp_img_path, conf=0.05, iou=0.5)
    detected_boxes = results[0].boxes
    
    res_plotted = results[0].plot(conf=0.05)
    cv2.imshow('YOLO Detection Result', res_plotted)
    print("YOLO Detection finished. Press any key to continue...")
    cv2.waitKey(0) 
    cv2.destroyAllWindows()

    # === 交互选择 ===
    print("\nSelect an object to grasp:")
    detected_objects = []
    if len(detected_boxes) > 0:
        for i, box in enumerate(detected_boxes):
            cls_id = int(box.cls[0])
            name = results[0].names[cls_id]
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()
            detected_objects.append({'name': name, 'conf': conf, 'box': xyxy})
            print(f"  [{i}] {name} (conf: {conf:.2f})")
    
    target_idx_str = input("\nEnter object index (ID) or name to grasp (default 0): ").strip()
    
    target_box = None
    target_name = ""
    
    if not target_idx_str:
        if detected_objects:
            target_box = detected_objects[0]['box']
            target_name = detected_objects[0]['name']
            print(f"Selecting default: {target_name}")
    elif target_idx_str.isdigit():
        idx = int(target_idx_str)
        if 0 <= idx < len(detected_objects):
            target_box = detected_objects[idx]['box']
            target_name = detected_objects[idx]['name']
            print(f"Selecting index {idx}: {target_name}")
        else:
            print("Invalid index.")
    else:
        found = False
        for obj in detected_objects:
            if target_idx_str.lower() in obj['name'].lower():
                target_box = obj['box']
                target_name = obj['name']
                print(f"Selecting by name: {target_name}")
                found = True
                break
        if not found:
            print(f"Object '{target_idx_str}' not found.")

    if target_box is None:
        print("No Valid Target Selected. Exiting.")
        env.close()
        sys.exit()

    print(f"Running SAM segmentation for '{target_name}'...")
    from cv_process import choose_model, process_sam_results
    
    image_rgb = cv2.cvtColor(color_img_bgr, cv2.COLOR_BGR2RGB)
    
    sam_predictor = choose_model()
    sam_predictor.set_image(image_rgb)
    
    sam_results = sam_predictor(bboxes=[target_box])
    center, mask = process_sam_results(sam_results)
    
    if mask is None:
        print("SAM failed to generate mask.")
        env.close()
        sys.exit()
        
    mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(color_img_bgr, 0.7, mask_vis, 0.3, 0)
    cv2.imshow('SAM Segmentation', overlay)
    print("SAM Result shown.")
    cv2.waitKey(1000) # Show for 1 second
    cv2.destroyAllWindows()
    
    print(f"Running GraspNet on '{target_name}' point cloud...")
    
    color_normalized = color_img_rgb.astype(np.float32) / 255.0
    end_points, cloud_o3d = get_and_process_data(color_normalized, depth_img, mask)
    
    gg = generate_grasps(end_points, cloud_o3d, visual=True)
    
    if gg is not None:
        print(f"GraspNet finished for {target_name}. Executing grasp immediately...")
        execute_grasp(env, gg)
        print("Execution finished.")
            
    env.close()
