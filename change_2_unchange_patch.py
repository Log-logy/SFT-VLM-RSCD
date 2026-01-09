#该脚本用于从SECOND 数据集已经生成的change数据中随机抽取生成不变样本对，包含恒等样本、光影扰动样本、几何微移样本及混合扰动样本，输出命名规则统一且存储在指定目录
import os
import random
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
from pathlib import Path
from tqdm import tqdm

# --- 配置参数 ---
SOURCE_DIR = r"D:\ltx2025\code\SECOND_to_patch\change\train\SECOND_cropped_regions" # 原始图像路径
OUTPUT_DIR = r"D:\ltx2025\code\SECOND_to_patch\unchange\second_unchange_patch"      # 输出路径
TOTAL_PAIRS = 20000 #抽取文件的数量，一定要小于等于SOURCE_DIR中_t1.png文件的数量

# 比例分配
RATIOS = {
    'identity': 0.1,
    'photometric': 0.3,
    'geometric': 0.3,
    'mixed': 0.3
}

# --- 图像处理函数 ---

def apply_photometric(img):
    """光影扰动：调整亮度、对比度、颜色和添加少量噪声"""
    # 随机亮度 (0.7 ~ 1.3)
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.3))
    # 随机对比度 (0.8 ~ 1.2)
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
    # 随机色彩饱和度 (0.8 ~ 1.2)
    img = ImageEnhance.Color(img).enhance(random.uniform(0.8, 1.2))
    
    # 添加极轻微的高斯噪声
    if random.random() > 0.5:
        img_array = np.array(img).astype(np.float32)
        noise = np.random.normal(0, 3, img_array.shape) # 标准差为3的噪声
        img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_array)
    return img

def apply_geometric(img):
    """几何微移：模拟配准误差"""
    w, h = img.size
    # 随机平移 (-5 到 5 像素)
    dx = random.randint(-5, 5)
    dy = random.randint(-5, 5)
    # 随机极小角度旋转 (-1.5 到 1.5 度)
    angle = random.uniform(-1.5, 1.5)
    
    # 应用变换
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
    img = img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.BICUBIC)
    return img

def process_and_save(base_img_path, pair_id, mode):
    """处理单张图并按规则命名保存"""
    try:
        # 1. 解析原始文件名获取类别
        # 规则: 00004_region1_Vegetation_to_Tree_t1.png
        filename = os.path.basename(base_img_path)
        parts = filename.replace('.png', '').split('_')
        img_id = parts[0]
        region_id = parts[1]
        t1_class = parts[2]
        # 因为是不变样本，我们取t1时刻的类别作为t1和t2的共同类别
        target_class = t1_class 
        
        # 2. 读取原始图作为T1
        t1_img = Image.open(base_img_path).convert('RGB')
        
        # 3. 根据模式生成T2
        if mode == 'identity':
            t2_img = t1_img.copy()
        elif mode == 'photometric':
            t2_img = apply_photometric(t1_img.copy())
        elif mode == 'geometric':
            t2_img = apply_geometric(t1_img.copy())
        elif mode == 'mixed':
            t2_img = apply_photometric(apply_geometric(t1_img.copy()))
        
        # 4. 构造新文件名 (保持命名规则：ID_Region_Class_to_Class_t1/t2.png)
        new_base_name = f"uc{pair_id:05d}_{region_id}_{target_class}_to_{target_class}"
        t1_name = f"{new_base_name}_t1.png"
        t2_name = f"{new_base_name}_t2.png"
        
        # 5. 保存
        t1_img.save(os.path.join(OUTPUT_DIR, t1_name))
        t2_img.save(os.path.join(OUTPUT_DIR, t2_name))
        
        return {
            "t1": os.path.join(OUTPUT_DIR, t1_name),
            "t2": os.path.join(OUTPUT_DIR, t2_name),
            "class": target_class
        }
    except Exception as e:
        print(f"Error processing {base_img_path}: {e}")
        return None

# --- 执行脚本 ---

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 获取所有可用的t1影像作为源
    all_files = [os.path.join(SOURCE_DIR, f) for f in os.listdir(SOURCE_DIR) if f.endswith('_t1.png')]
    if len(all_files) < 1:
        print("未找到符合命名规则的 _t1.png 文件，请检查路径。")
        exit()

    print(f"找到 {len(all_files)} 个源图像，准备生成 {TOTAL_PAIRS} 对不变样本...")
    
    # 随机打乱并抽取
    sampled_files = random.sample(all_files, k=TOTAL_PAIRS)
    
    # 准备分配模式
    modes = (['identity'] * int(TOTAL_PAIRS * RATIOS['identity']) +
             ['photometric'] * int(TOTAL_PAIRS * RATIOS['photometric']) +
             ['geometric'] * int(TOTAL_PAIRS * RATIOS['geometric']) +
             ['mixed'] * int(TOTAL_PAIRS * RATIOS['mixed']))
    random.shuffle(modes)

    results_for_jsonl = []
    
    for i in tqdm(range(TOTAL_PAIRS)):
        res = process_and_save(sampled_files[i], i, modes[i])
        if res:
            results_for_jsonl.append(res)

    print(f"处理完成！生成样本存储在: {OUTPUT_DIR}")
    
    # 打印示例用于验证
    print("\n生成的样本命名示例:")
    if results_for_jsonl:
        print(f"T1: {os.path.basename(results_for_jsonl[0]['t1'])}")
        print(f"T2: {os.path.basename(results_for_jsonl[0]['t2'])}")