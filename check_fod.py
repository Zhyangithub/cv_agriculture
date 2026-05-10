"""
FOD 数据集完整性检查脚本
运行: python check_fod.py
输出: 统计报告 + 可视化样例图
"""

import json
import os
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from collections import defaultdict
import pandas as pd

# ============ 配置路径 ============
FOD_ROOT = Path(r"D:\cv_agriculture\data\FOD\data")
ANN_TRAIN = FOD_ROOT / "annotations" / "instances_train.json"
ANN_TEST  = FOD_ROOT / "annotations" / "instances_test.json"
IMG_TRAIN = FOD_ROOT / "images" / "train"
IMG_TEST  = FOD_ROOT / "images" / "test"
OUT_DIR   = Path(r"D:\cv_agriculture\outputs\fod_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ============ 工具函数 ============
def load_json(path):
    print(f"[加载] {path.name}  ({path.stat().st_size / 1e6:.1f} MB) ...")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def poly_to_mask(segmentation, h, w):
    """COCO polygon -> binary mask"""
    mask = np.zeros((h, w), dtype=np.uint8)
    for poly in segmentation:
        pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
        cv2.fillPoly(mask, [pts], 1)
    return mask

# ============ 核心检查函数 ============
def check_split(ann_path, img_dir, split_name):
    print(f"\n{'='*60}")
    print(f"  检查 {split_name} 集")
    print(f"{'='*60}")

    data = load_json(ann_path)

    # ---- 1. 打印 JSON 顶层结构 ----
    print(f"\n[JSON 顶层 keys]: {list(data.keys())}")

    # ---- 2. 类别信息 ----
    categories = {c["id"]: c for c in data.get("categories", [])}
    print(f"\n[类别列表]:")
    for cid, cat in categories.items():
        print(f"  id={cid}  name={cat['name']}  {'supercategory='+cat.get('supercategory','') if 'supercategory' in cat else ''}")

    # ---- 3. 图片统计 ----
    images = {img["id"]: img for img in data["images"]}
    print(f"\n[图片总数]: {len(images)}")

    # 检查图片文件是否存在
    missing_imgs = []
    for img_id, img_info in images.items():
        img_path = img_dir / img_info["file_name"]
        if not img_path.exists():
            # 有些数据集 file_name 包含子目录，也试试只用文件名
            alt_path = img_dir / Path(img_info["file_name"]).name
            if not alt_path.exists():
                missing_imgs.append(img_info["file_name"])
    print(f"[缺失图片]: {len(missing_imgs)} 张" + (f"  (前5: {missing_imgs[:5]})" if missing_imgs else " ✓"))

    # ---- 4. 标注统计 ----
    annotations = data["annotations"]
    print(f"\n[标注总数]: {len(annotations)}")

    # 查看第一条标注的 keys，了解有没有 occlusion 字段
    if annotations:
        print(f"[标注字段样例]: {list(annotations[0].keys())}")
        # 打印第一条完整标注（排除大字段）
        sample_ann = {k: v for k, v in annotations[0].items() if k not in ("segmentation",)}
        print(f"[第一条标注]: {sample_ann}")

    # ---- 5. 遮挡等级统计 ----
    # FOD 可能把遮挡等级存在: category_id / attributes / image文件名 / 自定义字段
    # 先尝试几种方式

    # 方式A: 直接有 "occlusion" 或 "level" 字段
    occ_field = None
    for field in ["occlusion", "occlusion_level", "level", "occ_level"]:
        if field in annotations[0]:
            occ_field = field
            break

    if occ_field:
        print(f"\n[遮挡字段]: '{occ_field}' ✓")
        occ_counter = defaultdict(lambda: {"images": set(), "instances": 0})
        for ann in annotations:
            level = ann[occ_field]
            occ_counter[level]["images"].add(ann["image_id"])
            occ_counter[level]["instances"] += 1
        print(f"\n{'遮挡等级':<15} {'图片数':>10} {'实例数':>10}")
        print("-" * 38)
        for level in sorted(occ_counter.keys(), key=str):
            n_img = len(occ_counter[level]["images"])
            n_ins = occ_counter[level]["instances"]
            print(f"{str(level):<15} {n_img:>10} {n_ins:>10}")

    # 方式B: 通过 category 名称判断
    elif any(cat["name"] in ["whole", "part", "fragment"] for cat in categories.values()):
        print(f"\n[遮挡等级通过 category_name 编码] ✓")
        occ_counter = defaultdict(lambda: {"images": set(), "instances": 0})
        for ann in annotations:
            level = categories[ann["category_id"]]["name"]
            occ_counter[level]["images"].add(ann["image_id"])
            occ_counter[level]["instances"] += 1
        print(f"\n{'遮挡等级':<15} {'图片数':>10} {'实例数':>10}")
        print("-" * 38)
        for level in ["whole", "part", "fragment"]:
            if level in occ_counter:
                n_img = len(occ_counter[level]["images"])
                n_ins = occ_counter[level]["instances"]
                print(f"{level:<15} {n_img:>10} {n_ins:>10}")

    # 方式C: attributes 字段
    elif "attributes" in annotations[0]:
        print(f"\n[attributes 字段内容]: {annotations[0]['attributes']}")

    else:
        print(f"\n[⚠️ 未找到遮挡等级字段，需要手动确认 JSON 结构]")
        print(f"  所有标注字段: {list(annotations[0].keys())}")

    # ---- 6. 每张图平均实例数分布 ----
    img_inst_count = defaultdict(int)
    for ann in annotations:
        img_inst_count[ann["image_id"]] += 1
    counts = list(img_inst_count.values())
    print(f"\n[每图实例数统计]:")
    print(f"  最小={min(counts)}  最大={max(counts)}  "
          f"均值={np.mean(counts):.1f}  中位数={np.median(counts):.1f}")

    # ---- 7. mask 分辨率分布 ----
    widths  = [img["width"]  for img in images.values()]
    heights = [img["height"] for img in images.values()]
    print(f"\n[图片分辨率]:")
    print(f"  宽: min={min(widths)} max={max(widths)} 众数={max(set(widths), key=widths.count)}")
    print(f"  高: min={min(heights)} max={max(heights)} 众数={max(set(heights), key=heights.count)}")

    return data, images, annotations, categories, img_dir

# ============ 可视化函数 ============
def visualize_samples(data, images, annotations, categories, img_dir, split_name, n=12):
    print(f"\n[可视化] 随机抽取 {n} 张图 ...")

    # 建立 image_id -> annotations 的映射
    img2anns = defaultdict(list)
    for ann in annotations:
        img2anns[ann["image_id"]].append(ann)

    # 只选有标注的图
    valid_ids = [iid for iid in images if img2anns[iid]]
    sample_ids = random.sample(valid_ids, min(n, len(valid_ids)))

    # 颜色表
    colors = plt.cm.get_cmap("tab20", len(categories) + 3)

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    axes = axes.flatten()

    for idx, img_id in enumerate(sample_ids):
        img_info = images[img_id]

        # 尝试找图片路径
        img_path = img_dir / img_info["file_name"]
        if not img_path.exists():
            img_path = img_dir / Path(img_info["file_name"]).name
        if not img_path.exists():
            axes[idx].text(0.5, 0.5, "图片未找到", ha="center", va="center")
            continue

        img_bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # 叠加 mask
        overlay = img_rgb.copy()
        anns = img2anns[img_id]
        for ann in anns:
            cat_name = categories[ann["category_id"]]["name"]
            color_idx = ann["category_id"] % 20
            color = (np.array(colors(color_idx)[:3]) * 255).astype(np.uint8)

            if ann.get("segmentation"):
                mask = poly_to_mask(ann["segmentation"], h, w)
                overlay[mask == 1] = (overlay[mask == 1] * 0.5 + color * 0.5).astype(np.uint8)

            # 画 bbox
            x, y, bw, bh = [int(v) for v in ann["bbox"]]
            cv2.rectangle(overlay, (x, y), (x+bw, y+bh), color.tolist(), 2)
            cv2.putText(overlay, cat_name, (x, max(y-5, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color.tolist(), 1)

        axes[idx].imshow(overlay)
        axes[idx].set_title(f"id={img_id} | {len(anns)} 条标注", fontsize=9)
        axes[idx].axis("off")

    plt.suptitle(f"FOD {split_name} 样例可视化", fontsize=14, y=1.01)
    plt.tight_layout()
    out_path = OUT_DIR / f"viz_{split_name}.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    print(f"[保存] {out_path}")
    plt.show()

# ============ 主程序 ============
if __name__ == "__main__":
    random.seed(42)

    # 检查 train
    data_tr, imgs_tr, anns_tr, cats_tr, _ = check_split(ANN_TRAIN, IMG_TRAIN, "train")
    visualize_samples(data_tr, imgs_tr, anns_tr, cats_tr, IMG_TRAIN, "train", n=12)

    # 检查 test
    data_te, imgs_te, anns_te, cats_te, _ = check_split(ANN_TEST, IMG_TEST, "test", )
    visualize_samples(data_te, imgs_te, anns_te, cats_te, IMG_TEST, "test", n=12)

    print(f"\n✅ 检查完成！输出保存在: {OUT_DIR}")