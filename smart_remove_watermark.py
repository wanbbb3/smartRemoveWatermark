import cv2
import numpy as np
import easyocr

def remove_watermark_smart(input_image_path, output_image_path):
    """
    智能水印移除:
    1. 使用OCR检测水印位置
    2. 根据检测到的坐标自动移除水印
    """
    print("=== 智能水印移除工具 ===")
    print(f"输入文件: {input_image_path}")
    
    # 步骤1: 使用OCR检测水印位置
    print("\n[1/3] 正在检测水印位置...")
    reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)
    result = reader.readtext(input_image_path)
    
    if not result:
        print("未检测到文字,无法自动定位水印")
        return False
    
    print(f"检测到 {len(result)} 个文字区域:")
    for i, detection in enumerate(result):
        bbox, text, confidence = detection
        print(f"  {i+1}. '{text}' (置信度: {confidence:.2f})")
    
    # 步骤2: 读取图片并创建掩码
    print("\n[2/3] 正在创建水印掩码...")
    img = cv2.imread(input_image_path)
    if img is None:
        print(f"无法读取图片: {input_image_path}")
        return False
    
    # 创建掩码
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    
    # 为每个检测到的文字区域创建掩码
    for detection in result:
        bbox, text, confidence = detection
        
        # 获取边界框的四个点
        points = np.array(bbox, dtype=np.int32)
        
        # 扩展边界框以确保完全覆盖水印
        # 计算中心点
        center_x = int(np.mean(points[:, 0]))
        center_y = int(np.mean(points[:, 1]))
        
        # 扩展边界框 (增加20%的边距)
        expanded_points = []
        for point in points:
            dx = point[0] - center_x
            dy = point[1] - center_y
            new_x = int(center_x + dx * 1.2)
            new_y = int(center_y + dy * 1.2)
            expanded_points.append([new_x, new_y])
        
        expanded_points = np.array(expanded_points, dtype=np.int32)
        
        # 在掩码上填充这个区域
        cv2.fillPoly(mask, [expanded_points], 255)
    
    # 步骤3: 使用图像修复技术移除水印
    print("\n[3/3] 正在修复图像...")
    result_img = cv2.inpaint(img, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    
    # 保存结果
    cv2.imwrite(output_image_path, result_img)
    print(f"\n✓ 水印移除完成!")
    print(f"✓ 原始图片: {input_image_path}")
    print(f"✓ 处理后图片: {output_image_path}")
    
    # 保存掩码用于调试(可选)
    mask_path = output_image_path.replace('.JPG', '_mask.png').replace('.jpg', '_mask.png')
    cv2.imwrite(mask_path, mask)
    print(f"✓ 掩码文件: {mask_path} (用于查看检测区域)")
    
    return True


if __name__ == "__main__":
    input_file = "TMSHE (3).JPG"
    output_file = "TMSHE (3)_cleaned.JPG"
    
    remove_watermark_smart(input_file, output_file)
