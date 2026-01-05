import easyocr

# 1. 创建一个 Reader 对象
#    我们告诉它我们需要识别的语言是英文 ('en')
#    gpu=False 表示使用 CPU。如果你的电脑有 NVIDIA GPU 并正确配置了环境，可以设为 True 以加速。
reader = easyocr.Reader(['ch_sim', 'en'], gpu=False)

# 2. 使用 readtext 方法识别图片
#    它会返回一个包含识别结果的列表
result = reader.readtext('TMSHE (3).JPG')

# 3. 打印并解析结果
print("--- 原始识别结果 ---")
print(result)
print("\n--- 格式化输出 ---")
for detection in result:
    # detection 是一个元组，包含三个元素：
    # [0]: 检测框的四个角坐标
    # [1]: 识别出的文本
    # [2]: 置信度（0-1之间，越接近1越可靠）
    bbox, text, confidence = detection
    print(f"识别文本: '{text}', 置信度: {confidence:.2f}")
