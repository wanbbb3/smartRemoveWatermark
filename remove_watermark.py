import cv2
import numpy as np
from PIL import Image

def remove_watermark(input_image_path, output_image_path):
    """
    移除图片水印的函数
    使用图像修复技术(inpainting)来移除水印
    """
    # 读取图片
    img = cv2.imread(input_image_path)
    if img is None:
        print(f"无法读取图片: {input_image_path}")
        return False
    
    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 使用阈值处理来检测水印区域(通常水印颜色较浅或较深)
    # 这里使用自适应阈值,可以根据实际情况调整
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    
    # 创建掩码(mask) - 白色区域将被修复
    mask = thresh
    
    # 使用形态学操作来扩展掩码区域,确保完全覆盖水印
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=2)
    
    # 使用OpenCV的inpainting算法移除水印
    # INPAINT_TELEA 或 INPAINT_NS 两种算法可选
    result = cv2.inpaint(img, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    
    # 保存结果
    cv2.imwrite(output_image_path, result)
    print(f"水印移除完成! 保存至: {output_image_path}")
    
    return True


def remove_watermark_by_coordinates(input_image_path, output_image_path, x, y, width, height):
    """
    通过指定坐标区域来移除水印
    参数:
        x, y: 水印区域左上角坐标
        width, height: 水印区域的宽度和高度
    """
    img = cv2.imread(input_image_path)
    if img is None:
        print(f"无法读取图片: {input_image_path}")
        return False
    
    # 创建掩码
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    
    # 在指定区域标记为白色(需要修复的区域)
    mask[y:y+height, x:x+width] = 255
    
    # 使用inpainting修复
    result = cv2.inpaint(img, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    
    # 保存结果
    cv2.imwrite(output_image_path, result)
    print(f"水印移除完成! 保存至: {output_image_path}")
    
    return True


if __name__ == "__main__":
    input_file = "TMSHE (3).JPG"
    output_file = "TMSHE (3)_no_watermark.JPG"
    
    print("=== 水印移除工具 ===")
    print(f"输入文件: {input_file}")
    print(f"输出文件: {output_file}")
    print("\n选择移除方式:")
    print("1. 自动检测并移除水印(适合浅色或深色水印)")
    print("2. 手动指定水印区域坐标")
    
    choice = input("\n请选择 (1/2): ").strip()
    
    if choice == "1":
        print("\n正在自动检测并移除水印...")
        remove_watermark(input_file, output_file)
    elif choice == "2":
        print("\n请输入水印区域坐标:")
        print("提示: 根据OCR识别结果,水印大致位置在图片右下角")
        x = int(input("左上角X坐标: "))
        y = int(input("左上角Y坐标: "))
        width = int(input("宽度: "))
        height = int(input("高度: "))
        
        print(f"\n正在移除区域 ({x}, {y}) 宽{width} 高{height} 的水印...")
        remove_watermark_by_coordinates(input_file, output_file, x, y, width, height)
    else:
        print("无效选择!")
