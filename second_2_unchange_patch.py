#本脚本用于从SECOND数据集中的不变背景中随机裁剪出不变样本对，背景色设定为白色
import cv2
import os
import numpy as np
import random
from tqdm import tqdm

# ============================
# 参数配置
# ============================
TARGET_TOTAL_SAMPLES = 20000  
MIN_PATCH_SIZE = 128          
MAX_PATCH_SIZE = 512          
BG_THRESHOLD = 0.95           
OUTPUT_CLASS_NAME = "background" 

# 修改这里：定义背景颜色
BG_COLOR_RGB = [255, 255, 255] # 白色

def get_background_mask(label1, label2):
    """
    获取 T1 和 T2 同时为背景色的区域掩膜
    """
    # 匹配白色 [255, 255, 255]
    # 注意：cv2 读取的是 BGR，所以顺序是 [255, 255, 255] 不变
    mask1 = np.all(label1 >= 250, axis=-1) 
    mask2 = np.all(label2 >= 250, axis=-1)
    
    combined_mask = np.logical_and(mask1, mask2).astype(np.uint8) * 255
    return combined_mask

def sample_random_patches(t1, t2, bg_mask, img_id, out_dir, num_to_extract):
    h, w = bg_mask.shape
    count = 0
    attempts = 0
    max_attempts = num_to_extract * 50  # 增加尝试次数

    while count < num_to_extract and attempts < max_attempts:
        attempts += 1
        
        p_w = random.randint(MIN_PATCH_SIZE, min(MAX_PATCH_SIZE, w))
        p_h = random.randint(MIN_PATCH_SIZE, min(MAX_PATCH_SIZE, h))
        
        x1 = random.randint(0, w - p_w)
        y1 = random.randint(0, h - p_h)
        x2, y2 = x1 + p_w, y1 + p_h
        
        patch_mask = bg_mask[y1:y2, x1:x2]
        # 计算该区域内背景像素（白色）的占比
        bg_ratio = np.mean(patch_mask == 255)
        
        if bg_ratio >= BG_THRESHOLD:
            crop_t1 = t1[y1:y2, x1:x2]
            crop_t2 = t2[y1:y2, x1:x2]
            
            # 命名规则: 原本编号_region编号_类别_to_类别
            region_id = f"{count + 1}"
            basename = f"uc{img_id}_{region_id}_{OUTPUT_CLASS_NAME}_to_{OUTPUT_CLASS_NAME}"
            
            cv2.imwrite(os.path.join(out_dir, f"{basename}_t1.png"), crop_t1)
            cv2.imwrite(os.path.join(out_dir, f"{basename}_t2.png"), crop_t2)
            
            count += 1
            
    return count

def batch_process_background(img_t1_dir, img_t2_dir, label1_dir, label2_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    files = sorted([f for f in os.listdir(img_t1_dir) if f.endswith(('.png', '.jpg', '.tif'))])
    num_files = len(files)
    
    if num_files == 0:
        print("错误：未找到图像文件。")
        return

    samples_per_image = (TARGET_TOTAL_SAMPLES // num_files) + 1
    total_extracted = 0

    print(f"检测到背景色设定为: 白色 {BG_COLOR_RGB}")
    print(f"准备处理 {num_files} 幅大图...")

    for fname in tqdm(files):
        if total_extracted >= TARGET_TOTAL_SAMPLES:
            break

        img_id = os.path.splitext(fname)[0]
        t1 = cv2.imread(os.path.join(img_t1_dir, fname))
        t2 = cv2.imread(os.path.join(img_t2_dir, fname))
        l1 = cv2.imread(os.path.join(label1_dir, fname))
        l2 = cv2.imread(os.path.join(label2_dir, fname))

        if t1 is None or l1 is None: continue

        # 核心逻辑修改：获取白色区域
        bg_mask = get_background_mask(l1, l2)
        
        # 统计白色像素数量，如果太少则跳过该图
        bg_pixel_count = np.sum(bg_mask == 255)
        if bg_pixel_count < (MIN_PATCH_SIZE * MIN_PATCH_SIZE):
            continue

        needed = min(samples_per_image * 2, TARGET_TOTAL_SAMPLES - total_extracted)
        extracted_count = sample_random_patches(t1, t2, bg_mask, img_id, out_dir, needed)
        total_extracted += extracted_count

    print(f"\n处理完成！")
    print(f"成功生成不变样本对: {total_extracted}")

# ======================
# 执行抽取
# ======================
if __name__ == "__main__":
    batch_process_background(
        img_t1_dir=r"D:\ltx2025\dataset\SECOND\SECOND_train_set\im1",
        img_t2_dir=r"D:\ltx2025\dataset\SECOND\SECOND_train_set\im2",
        label1_dir=r"D:\ltx2025\dataset\SECOND\SECOND_train_set\label1",
        label2_dir=r"D:\ltx2025\dataset\SECOND\SECOND_train_set\label2",
        out_dir=r"D:\ltx2025\code\SECOND_to_patch\unchange\unchange2"
    )