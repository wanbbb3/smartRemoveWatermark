import cv2
import numpy as np
import easyocr

def remove_watermark_with_contours(input_image_path, output_image_path):
    """
    使用轮廓检测优化水印移除
    相比矩形框,轮廓能更精确地贴合文字形状
    """
    print("=== 基于轮廓的智能水印移除 ===")
    print(f"输入文件: {input_image_path}")
    
    # 步骤1: 使用OCR检测水印位置
    print("\n[1/4] 正在检测水印位置...")
    reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)
    result = reader.readtext(input_image_path)
    
    if not result:
        print("未检测到文字,无法自动定位水印")
        return False
    
    print(f"检测到 {len(result)} 个文字区域:")
    for i, detection in enumerate(result):
        bbox, text, confidence = detection
        print(f"  {i+1}. '{text}' (置信度: {confidence:.2f})")
    
    # 步骤2: 读取图片
    print("\n[2/4] 正在读取图片...")
    img = cv2.imread(input_image_path)
    if img is None:
        print(f"无法读取图片: {input_image_path}")
        return False
    
    # 步骤3: 为每个检测到的文字区域创建精确轮廓掩码
    print("\n[3/4] 正在创建精确轮廓掩码...")
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    
    for idx, detection in enumerate(result):
        bbox, text, confidence = detection
        
        # 获取边界框的四个点
        points = np.array(bbox, dtype=np.int32)
        
        # 提取该区域的图像
        x_min = max(0, int(np.min(points[:, 0])) - 10)
        y_min = max(0, int(np.min(points[:, 1])) - 10)
        x_max = min(img.shape[1], int(np.max(points[:, 0])) + 10)
        y_max = min(img.shape[0], int(np.max(points[:, 1])) + 10)
        
        roi = img[y_min:y_max, x_min:x_max]
        
        if roi.size == 0:
            continue
        
        # 转换为灰度图
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 使用自适应阈值或Otsu阈值来二值化
        # 这里尝试多种方法找到最佳阈值
        _, binary = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 反转二值图(如果水印是深色的)
        # 检查哪种情况下前景像素更少
        white_pixels = np.sum(binary == 255)
        black_pixels = np.sum(binary == 0)
        if white_pixels > black_pixels:
            binary = cv2.bitwise_not(binary)
        
        # 形态学操作:闭运算填充文字内部的小孔
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        
        # 查找轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 创建临时掩码用于该ROI
        roi_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        
        # 绘制所有轮廓
        for contour in contours:
            # 过滤掉太小的轮廓(噪点)
            area = cv2.contourArea(contour)
            if area > 10:  # 最小面积阈值
                # 绘制填充的轮廓
                cv2.drawContours(roi_mask, [contour], -1, 255, thickness=cv2.FILLED)
        
        # 膨胀轮廓以确保完全覆盖文字边缘
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        roi_mask = cv2.dilate(roi_mask, kernel_dilate, iterations=2)
        
        # 将ROI掩码复制到主掩码
        mask[y_min:y_max, x_min:x_max] = cv2.bitwise_or(
            mask[y_min:y_max, x_min:x_max], 
            roi_mask
        )
        
        print(f"  处理区域 {idx+1}: '{text}' - 检测到 {len(contours)} 个轮廓")
    
    # 步骤4: 使用图像修复技术移除水印
    print("\n[4/4] 正在修复图像...")
    # 使用更大的修复半径以获得更好的效果
    result_img = cv2.inpaint(img, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    
    # 保存结果
    cv2.imwrite(output_image_path, result_img)
    print(f"\n✓ 水印移除完成!")
    print(f"✓ 原始图片: {input_image_path}")
    print(f"✓ 处理后图片: {output_image_path}")
    
    # 保存掩码用于调试
    mask_path = output_image_path.replace('.JPG', '_contour_mask.png').replace('.jpg', '_contour_mask.png')
    cv2.imwrite(mask_path, mask)
    print(f"✓ 轮廓掩码: {mask_path}")
    
    # 创建对比图:原图+掩码叠加
    overlay = img.copy()
    overlay[mask > 0] = [0, 0, 255]  # 红色标记掩码区域
    comparison = cv2.addWeighted(img, 0.7, overlay, 0.3, 0)
    comparison_path = output_image_path.replace('.JPG', '_comparison.png').replace('.jpg', '_comparison.png')
    cv2.imwrite(comparison_path, comparison)
    print(f"✓ 对比图: {comparison_path} (红色区域为检测到的水印)")
    
    return True


def remove_watermark_advanced(input_image_path, output_image_path, 
                               threshold_method='otsu', 
                               dilate_iterations=2,
                               inpaint_radius=7):
    """
    高级轮廓水印移除,支持参数调整
    
    参数:
        threshold_method: 'otsu', 'adaptive', 'manual'
        dilate_iterations: 膨胀迭代次数(1-5)
        inpaint_radius: 修复半径(3-15)
    """
    print("=== 高级轮廓水印移除 ===")
    print(f"参数: 阈值方法={threshold_method}, 膨胀次数={dilate_iterations}, 修复半径={inpaint_radius}")
    
    reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)
    result = reader.readtext(input_image_path)
    
    if not result:
        print("未检测到文字")
        return False
    
    img = cv2.imread(input_image_path)
    if img is None:
        return False
    
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    
    for detection in result:
        bbox, text, confidence = detection
        points = np.array(bbox, dtype=np.int32)
        
        x_min = max(0, int(np.min(points[:, 0])) - 15)
        y_min = max(0, int(np.min(points[:, 1])) - 15)
        x_max = min(img.shape[1], int(np.max(points[:, 0])) + 15)
        y_max = min(img.shape[0], int(np.max(points[:, 1])) + 15)
        
        roi = img[y_min:y_max, x_min:x_max]
        if roi.size == 0:
            continue
        
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # 根据选择的方法进行阈值处理
        if threshold_method == 'otsu':
            _, binary = cv2.threshold(gray_roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif threshold_method == 'adaptive':
            binary = cv2.adaptiveThreshold(gray_roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)
        else:  # manual
            _, binary = cv2.threshold(gray_roi, 200, 255, cv2.THRESH_BINARY)
        
        # 智能判断是否需要反转
        if np.mean(binary) > 127:
            binary = cv2.bitwise_not(binary)
        
        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # 查找轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        roi_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
        for contour in contours:
            if cv2.contourArea(contour) > 10:
                cv2.drawContours(roi_mask, [contour], -1, 255, thickness=cv2.FILLED)
        
        # 使用可调整的膨胀参数
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        roi_mask = cv2.dilate(roi_mask, kernel_dilate, iterations=dilate_iterations)
        
        mask[y_min:y_max, x_min:x_max] = cv2.bitwise_or(
            mask[y_min:y_max, x_min:x_max], roi_mask
        )
    
    # 使用可调整的修复半径
    result_img = cv2.inpaint(img, mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)
    
    cv2.imwrite(output_image_path, result_img)
    mask_path = output_image_path.replace('.JPG', '_mask.png').replace('.jpg', '_mask.png')
    cv2.imwrite(mask_path, mask)
    
    print(f"✓ 完成! 输出: {output_image_path}")
    return True


if __name__ == "__main__":
    input_file = "TMSHE (3).JPG"
    
    print("选择处理模式:")
    print("1. 标准轮廓检测(推荐)")
    print("2. 高级模式(可调参数)")
    
    choice = input("\n请选择 (1/2, 默认1): ").strip() or "1"
    
    if choice == "1":
        output_file = "TMSHE (3)_contour_cleaned.JPG"
        remove_watermark_with_contours(input_file, output_file)
    else:
        output_file = "TMSHE (3)_advanced_cleaned.JPG"
        print("\n参数设置:")
        print("阈值方法: 1=Otsu(自动), 2=自适应, 3=手动")
        threshold_choice = input("选择 (默认1): ").strip() or "1"
        threshold_map = {"1": "otsu", "2": "adaptive", "3": "manual"}
        threshold_method = threshold_map.get(threshold_choice, "otsu")
        
        dilate = int(input("膨胀迭代次数 (1-5, 默认2): ").strip() or "2")
        radius = int(input("修复半径 (3-15, 默认7): ").strip() or "7")
        
        remove_watermark_advanced(input_file, output_file, threshold_method, dilate, radius)
