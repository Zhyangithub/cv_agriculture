"""
FOD 数据集划分脚本
- 从 train 中按图片级别切出 val（不打乱 test）
- 按遮挡等级建立独立索引
- 比例：train:val = 75:25（与 test 合计约 7:1.5:1.5）
- 输出：3 个 JSON + 3 个遮挡等级子集 JSON
"""

import json
import random
import numpy as np
from pathlib import Path
from collections import defaultdict

# ============ 配置 ============
FOD_ROOT  = Path(r"D:\cv_agriculture\data\FOD\data")
ANN_TRAIN = FOD_ROOT / "annotations" / "instances_train.json"
ANN_TEST  = FOD_ROOT / "annotations" / "instances_test.json"
OUT_DIR   = FOD_ROOT / "annotations_split"
OUT_DIR.mkdir(exist_ok=True)

SEED      = 42
VAL_RATIO = 0.20   # 从 train 中切 20% 作为 val

# 遮挡等级映射（来自检查结果）
CAT_ID2NAME = {1: "part", 2: "whole", 3: "fragment"}
CAT_NAME2ID = {"part": 1, "whole": 2, "fragment": 3}

random.seed(SEED)
np.random.seed(SEED)

# ============ 工具函数 ============
def load_json(path):
    print(f"[加载] {path.name} ...")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    size_mb = path.stat().st_size / 1e6
    n_img = len(data["images"])
    n_ann = len(data["annotations"])
    print(f"  -> 保存 {path.name}  ({size_mb:.1f} MB)  {n_img} 张图  {n_ann} 条标注")

def build_coco_subset(full_data, image_ids_set):
    """从完整 COCO JSON 中提取指定 image_id 的子集"""
    images = [img for img in full_data["images"] if img["id"] in image_ids_set]
    annotations = [ann for ann in full_data["annotations"] if ann["image_id"] in image_ids_set]
    return {
        "info": full_data.get("info", {}),
        "license": full_data.get("license", []),
        "categories": full_data["categories"],
        "images": images,
        "annotations": annotations,
    }

# ============ 主逻辑 ============
print("=" * 60)
print("Step 1: 加载原始 train/test JSON")
print("=" * 60)

train_data = load_json(ANN_TRAIN)
test_data  = load_json(ANN_TEST)

all_train_image_ids = [img["id"] for img in train_data["images"]]
print(f"原始 train 图片数: {len(all_train_image_ids)}")
print(f"原始 test  图片数: {len(test_data['images'])}")

# ============ 切分 train / val ============
print("\n" + "=" * 60)
print("Step 2: 切分 train / val")
print("=" * 60)

random.shuffle(all_train_image_ids)
n_val   = int(len(all_train_image_ids) * VAL_RATIO)
n_train = len(all_train_image_ids) - n_val

val_ids   = set(all_train_image_ids[:n_val])
train_ids = set(all_train_image_ids[n_val:])

print(f"新 train: {len(train_ids)} 张  |  val: {len(val_ids)} 张  |  test: {len(test_data['images'])} 张")
total = len(train_ids) + len(val_ids) + len(test_data['images'])
print(f"比例: train {len(train_ids)/total*100:.1f}%  val {len(val_ids)/total*100:.1f}%  test {len(test_data['images'])/total*100:.1f}%")

new_train = build_coco_subset(train_data, train_ids)
new_val   = build_coco_subset(train_data, val_ids)

save_json(new_train, OUT_DIR / "instances_train.json")
save_json(new_val,   OUT_DIR / "instances_val.json")
save_json(test_data, OUT_DIR / "instances_test.json")  # 原样复制

# ============ 按遮挡等级建立索引 ============
print("\n" + "=" * 60)
print("Step 3: 按遮挡等级建立子集索引（仅基于新 train）")
print("=" * 60)

# 统计 train 中每个 image_id 的遮挡等级组成
# 一张图可能包含多个等级，按"最难等级"归类
#   fragment > part > whole
LEVEL_PRIORITY = {"whole": 0, "part": 1, "fragment": 2}

img2max_level = {}
img2anns = defaultdict(list)
for ann in new_train["annotations"]:
    img2anns[ann["image_id"]].append(ann)

for img_id, anns in img2anns.items():
    levels = [CAT_ID2NAME[ann["category_id"]] for ann in anns]
    max_level = max(levels, key=lambda l: LEVEL_PRIORITY[l])
    img2max_level[img_id] = max_level

# 按等级分组
level_groups = defaultdict(set)
for img_id, level in img2max_level.items():
    level_groups[level].add(img_id)

print(f"\n按最难遮挡等级归类（train 集）：")
print(f"{'等级':<12} {'图片数':>8} {'占比':>8}")
print("-" * 32)
for level in ["whole", "part", "fragment"]:
    n = len(level_groups[level])
    pct = n / len(new_train["images"]) * 100
    print(f"{level:<12} {n:>8} {pct:>7.1f}%")

# 保存各遮挡等级子集
for level in ["whole", "part", "fragment"]:
    subset = build_coco_subset(train_data, level_groups[level])
    save_json(subset, OUT_DIR / f"instances_train_{level}.json")

# ============ 输出汇总 ============
print("\n" + "=" * 60)
print("Step 4: 输出遮挡等级详细统计（用于论文表格）")
print("=" * 60)

for split_name, data in [("train(new)", new_train), ("val", new_val), ("test", test_data)]:
    ann_by_level = defaultdict(int)
    for ann in data["annotations"]:
        ann_by_level[CAT_ID2NAME[ann["category_id"]]] += 1
    total_ann = sum(ann_by_level.values())
    print(f"\n[{split_name}]  {len(data['images'])} 张图  {total_ann} 条标注")
    for level in ["whole", "part", "fragment"]:
        n = ann_by_level[level]
        print(f"  {level:<10}: {n:>6} ({n/total_ann*100:.1f}%)")

print(f"\n✅ 所有文件保存到: {OUT_DIR}")
print("\n生成的文件：")
for f in sorted(OUT_DIR.iterdir()):
    print(f"  {f.name}  ({f.stat().st_size/1e6:.1f} MB)")