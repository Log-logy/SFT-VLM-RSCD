# 该脚本用于生成判断土地利用变化与否、类别并提供理由的 VLM 微调数据，输出 JSONL 格式文件
import os
import json
from collections import defaultdict
from tqdm import tqdm

# ===============================
# 1. 路径配置
# ===============================
# 配置：(本地文件夹路径, 映射到服务器的根路径)
DATA_FOLDERS = [
    (r"D:\ltx2025\code\SECOND_to_patch\change\SECOND_cropped_regions", "/datasets/SECOND_finetune/change"),
    (r"D:\ltx2025\code\SECOND_to_patch\unchange\second_unchange_patch", "/datasets/SECOND_finetune/unchange")
]

OUT_JSONL = r"D:\ltx2025\code\SECOND_to_patch\second_finetune_combined_v1.jsonl"

PROMPT_TEMPLATE = (
    "<image1><image2>"
    "请分析两张影像是否发生土地利用变化，并给出判断结果、变化类型及理由。"
)

# ===============================
# 2. 理由构建函数
# ===============================
def build_assistant_answer(cls_from, cls_to):
    # 修改后的判定逻辑：
    # 1. 类别字符串不一致 (A -> B)
    # 2. 或者类别是 unknown (即便 unknown -> unknown)
    # 以上两种情况均认定为变化
    if (cls_from != cls_to) or (cls_from.lower() == "unknown"):
        is_changed = True
    else:
        is_changed = False
    
    if is_changed:
        status = "发生变化"
        # 针对 unknown -> unknown 的特殊理由描述
        if cls_from.lower() == "unknown" and cls_to.lower() == "unknown":
            reason = (
                f"该区域前后时相的分类定义虽均为 {cls_from}，但影像光谱与纹理特征"
                f"显示该位置发生了明显的地表覆盖更替，属于土地利用变化。"
            )
        else:
            reason = (
                f"该区域由 {cls_from} 转变为 {cls_to}，"
                f"地物的语义属性发生了本质改变，属于明显的土地利用变化。"
            )
    else:
        status = "未发生变化"
        if cls_from.lower() == "background":
            reason = (
                "该区域在两时相影像中均表现为背景地类。"
                "在前后两个时相未发生土地利用变化。"
            )
        else:
            reason = (
                f"该区域在两时相影像中均属于 {cls_from}。尽管两张影像在光照、色调"
                f"或配准位移上存在细微的视觉差异，但其地物语义类别未发生改变。"
            )

    return f"{status}。\n变化类型：{cls_from} → {cls_to}。\n理由：{reason}"

# ===============================
# 3. 解析与配对
# ===============================
def process():
    all_samples = []
    
    for local_dir, server_root in DATA_FOLDERS:
        if not os.path.exists(local_dir):
            print(f"⚠ 路径不存在，跳过: {local_dir}")
            continue
        
        print(f"正在处理目录: {local_dir}")
        pairs = defaultdict(dict)
        
        for fname in os.listdir(local_dir):
            if not fname.endswith(".png"):
                continue
            
            name_part = fname.replace(".png", "")
            parts = name_part.split("_")
            
            if len(parts) < 6: continue 
            
            # 提取信息: 00004_region1_Vegetation_to_Tree_t1.png
            # parts[2] 是 from_class, parts[4] 是 to_class
            from_class = parts[2]
            to_class = parts[4]
            time_tag = parts[-1] # t1 或 t2
            
            key = "_".join(parts[:-1]) 
            
            pairs[key]['from'] = from_class
            pairs[key]['to'] = to_class
            pairs[key][time_tag] = fname

        for key, item in tqdm(pairs.items(), desc="生成样本"):
            if "t1" not in item or "t2" not in item:
                continue
            
            ans = build_assistant_answer(item['from'], item['to'])
            
            img1_path = os.path.join(server_root, item["t1"]).replace("\\", "/")
            img2_path = os.path.join(server_root, item["t2"]).replace("\\", "/")

            sample = {
                "messages": [
                    {"role": "user", "content": PROMPT_TEMPLATE},
                    {"role": "assistant", "content": ans}
                ],
                "images": [img1_path, img2_path]
            }
            all_samples.append(sample)

    # ===============================
    # 4. 写入 JSONL
    # ===============================
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\n✔ 成功合并所有样本！")
    print(f"✔ 总样本数: {len(all_samples)}")
    print(f"✔ 输出文件: {OUT_JSONL}")

if __name__ == "__main__":
    process()