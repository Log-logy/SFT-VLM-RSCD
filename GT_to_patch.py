import cv2
import os
import numpy as np
from shapely.geometry import Polygon
import json

# ============================
# 参数
# ============================

COLOR_TOLERANCE = 30

COLOR_CLASS_MAP = {
    (0,128,0): "Vegetation",
    (128,128,128): "N.v.g.surface",
    (0,255,0): "Tree",
    (0,0,255): "Water",
    (128,0,0): "Building",
    (255,0,0): "Playground"
}

def match_color(pixel):
    """根据像素值匹配类别"""
    for color, cname in COLOR_CLASS_MAP.items():
        if all(abs(int(pixel[i]) - color[i]) <= COLOR_TOLERANCE for i in range(3)):
            return cname
    return "unknown"


def extract_regions(label_img):
    """根据颜色分割所有区域"""
    h, w = label_img.shape[:2]
    region_mask = np.zeros((h, w), np.int32)
    region_id = 1

    # 按所有颜色分别走一遍
    for color, cname in COLOR_CLASS_MAP.items():

        diff = np.abs(label_img.astype(int) - np.array(color))
        mask = (np.all(diff <= COLOR_TOLERANCE, axis=2)).astype(np.uint8) * 255

        if np.sum(mask) == 0:
            continue

        # 找独立的区域
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 20:
                continue

            # 填充 region_mask
            cv2.drawContours(region_mask, [cnt], -1, region_id, -1)
            region_id += 1

    return region_mask, region_id - 1


def crop_region(img, mask):
    """根据区域 mask 裁剪 patch"""
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    # 加一点 padding
    pad = 5
    h, w = img.shape[:2]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    return img[y1:y2, x1:x2]


def process_pair(t1_path, t2_path, label_from_path, label_to_path, out_dir):

    img_id = os.path.splitext(os.path.basename(t1_path))[0]

    t1 = cv2.imread(t1_path)
    t2 = cv2.imread(t2_path)
    lf = cv2.imread(label_from_path)
    lt = cv2.imread(label_to_path)

    if t1 is None or lf is None:
        print("❌ 图像读取失败:", t1_path)
        return

    # 找出所有区域
    region_mask, region_count = extract_regions(lf)

    for region_id in range(1, region_count+1):

        mask = (region_mask == region_id).astype(np.uint8)

        # 区域内像素
        coords = np.where(mask == 1)
        pixels_from = lf[coords]
        pixels_to = lt[coords]

        # 多数表决类别
        from_votes = [match_color(p) for p in pixels_from]
        to_votes = [match_color(p) for p in pixels_to]

        from_class = max(set(from_votes), key=from_votes.count) if from_votes else "unknown"
        to_class   = max(set(to_votes), key=to_votes.count) if to_votes else "unknown"

        # 裁剪 patch
        patch_t1 = crop_region(t1, mask)
        patch_t2 = crop_region(t2, mask)

        if patch_t1 is None:
            continue

        # 创建输出目录
        os.makedirs(out_dir, exist_ok=True)

        # 文件名格式
        basename = f"{img_id}_region{region_id}_{from_class}_to_{to_class}"

        cv2.imwrite(os.path.join(out_dir, basename + "_t1.png"), patch_t1)
        cv2.imwrite(os.path.join(out_dir, basename + "_t2.png"), patch_t2)

    print(f"✔ {img_id} 处理完成，共生成 {region_count} 个区域 patch")


def batch_process(img_t1_dir, img_t2_dir, label1_dir, label2_dir, out_dir):

    os.makedirs(out_dir, exist_ok=True)

    files = sorted(os.listdir(img_t1_dir))
    
    for fname in files:
        t1_path = os.path.join(img_t1_dir, fname)
        t2_path = os.path.join(img_t2_dir, fname)
        lf_path = os.path.join(label1_dir, fname)
        lt_path = os.path.join(label2_dir, fname)

        if not os.path.exists(t2_path) or not os.path.exists(lf_path) or not os.path.exists(lt_path):
            continue

        process_pair(t1_path, t2_path, lf_path, lt_path, out_dir)


# ======================
# 使用示例
# ======================

batch_process(
    img_t1_dir=r"D:\ltx2025\dataset\SECOND\SECOND_test_set\im1",
    img_t2_dir=r"D:\ltx2025\dataset\SECOND\SECOND_test_set\im2",
    label1_dir=r"D:\ltx2025\dataset\SECOND\SECOND_test_set\label1",
    label2_dir=r"D:\ltx2025\dataset\SECOND\SECOND_test_set\label2",
    out_dir=r"D:\ltx2025\code\SECOND_to_patch\test\SECOND_cropped_regions"
)
