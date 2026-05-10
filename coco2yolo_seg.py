"""
coco2yolo_seg.py
将 COCO 格式的实例分割标注转换为 YOLO-seg txt 格式

YOLO-seg 格式（每行一个实例）：
    class_id x1 y1 x2 y2 ... xn yn   (坐标已归一化到 0-1)

运行后生成：
    data/FOD/data/labels/train/  ← 对应 images/train/
    data/FOD/data/labels/val/    ← 对应 images/val/
    data/FOD/data/labels/test/   ← 对应 images/test/
"""
import json
from pathlib import Path
from tqdm import tqdm

ROOT = Path("D:/cv_agriculture/data/FOD/data")

SPLITS = {
    "train": ROOT / "annotations_split" / "instances_train.json",
    "val":   ROOT / "annotations_split" / "instances_val.json",
    "test":  ROOT / "annotations_split" / "instances_test.json",
}

CLASS_ID = 0   # 只有 fish 一类


def coco2yolo_seg(json_path: Path, label_dir: Path):
    label_dir.mkdir(parents=True, exist_ok=True)

    with open(json_path) as f:
        data = json.load(f)

    # 建立 image_id -> (file_name, width, height) 映射
    img_info = {
        img["id"]: {
            "file_name": Path(img["file_name"]).stem,   # 去掉路径前缀
            "width":  img["width"],
            "height": img["height"],
        }
        for img in data["images"]
    }

    # 建立 image_id -> [annotations] 映射
    from collections import defaultdict
    ann_by_img = defaultdict(list)
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        ann_by_img[ann["image_id"]].append(ann)

    skipped_no_seg = 0
    for img_id, info in tqdm(img_info.items(), desc=f"  {label_dir.parent.name}/{label_dir.name}"):
        anns = ann_by_img[img_id]
        W, H = info["width"], info["height"]
        lines = []
        for ann in anns:
            seg = ann.get("segmentation")
            if not seg or not isinstance(seg, list):
                skipped_no_seg += 1
                continue
            # 取第一个多边形（RLE 格式跳过）
            poly = seg[0]
            if len(poly) < 6:   # 至少 3 个点
                continue
            # 归一化
            coords = []
            for i in range(0, len(poly), 2):
                x = min(max(poly[i]   / W, 0.0), 1.0)
                y = min(max(poly[i+1] / H, 0.0), 1.0)
                coords.extend([f"{x:.6f}", f"{y:.6f}"])
            lines.append(f"{CLASS_ID} " + " ".join(coords))

        label_file = label_dir / f"{info['file_name']}.txt"
        with open(label_file, "w") as f:
            f.write("\n".join(lines))

    print(f"    Done: {len(img_info)} images, skipped {skipped_no_seg} anns without segmentation")


if __name__ == "__main__":
    for split, json_path in SPLITS.items():
        print(f"[{split}]")
        label_dir = ROOT / "labels" / split
        coco2yolo_seg(json_path, label_dir)
    print("\n✅ All splits converted.")
    print("   Next: update fod.yaml to point at images/ and labels/")
