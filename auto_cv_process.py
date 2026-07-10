"""
自动化的图像分割模块，基于原有cv_process.py但移除用户交互
"""
import cv2
import numpy as np
from cv_process import detect_objects, choose_model, process_sam_results

def auto_segment_image(image_path, target_class="apple", output_mask='mask1.png'):
    """
    自动化版本的segment_image，无需用户输入
    
    Args:
        image_path: 图像路径(str)或图像数组(numpy array BGR)
        target_class: 目标类别名称
        output_mask: 输出掩码文件名
    
    Returns:
        mask: 分割掩码 (numpy array) 或 None
    """
    
    print(f"🔍 自动检测类别: {target_class}")
    
    # 保存输入图像用于调试
    if isinstance(image_path, str):
        input_img = cv2.imread(image_path)
    else:
        input_img = image_path.copy()
    
    cv2.imwrite(f'debug_input_{target_class}.jpg', input_img)
    print(f"📷 输入图像已保存: debug_input_{target_class}.jpg")
    print(f"📏 图像尺寸: {input_img.shape}")
    
    # 初步检测 - YOLO
    detections, vis_img = detect_objects(image_path, target_class)
    
    # 保存检测可视化结果
    cv2.imwrite(f'detection_visualization_{target_class}.jpg', vis_img)
    print(f"🔍 检测结果已保存: detection_visualization_{target_class}.jpg")
    print(f"📊 检测到 {len(detections)} 个目标")
    
    # 准备给SAM的图像 (RGB格式)
    if isinstance(image_path, str):
        # 如果是字符串，说明是图像路径
        bgr_img = cv2.imread(image_path)
        if bgr_img is None:
            raise ValueError(f"Failed to read image from path: {image_path}")
        image_rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    else:
        # 否则假设image_path就是一个BGR的numpy数组
        image_rgb = cv2.cvtColor(image_path, cv2.COLOR_BGR2RGB)
    
    # 初始化SAM predictor
    predictor = choose_model()
    predictor.set_image(image_rgb)
    
    # 如果有检测结果，选择置信度最高的
    if len(detections) > 0:
        # 按置信度排序，选择最高的
        detections.sort(key=lambda x: x["conf"], reverse=True)
        best_det = detections[0]
        
        print(f"✅ 从 {len(detections)} 个检测中选择最佳 {target_class}")
        print(f"   最高置信度: {best_det['conf']:.3f}")
        
        # 显示所有检测结果的置信度
        if len(detections) > 1:
            conf_list = [f"{det['conf']:.3f}" for det in detections]
            print(f"   所有检测置信度: {conf_list}")
        
        results = predictor(bboxes=[best_det["xyxy"]])
        center, mask = process_sam_results(results)
        
        if mask is not None:
            # 保存掩码
            cv2.imwrite(output_mask, mask)
            print(f"✅ 掩码已保存到 {output_mask}")
            return mask
        else:
            print("❌ SAM分割失败")
            return None
    else:
        print(f"❌ 未检测到 {target_class}")
        return None
