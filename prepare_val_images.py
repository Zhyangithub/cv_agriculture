"""
prepare_val_images.py
将 instances_val.json 中的图像从 images/train/ 复制到 images/val/
（Windows 不支持软链，直接复制；如果磁盘紧张可改为 hardlink）

运行一次即可，约 2188 张，很快。
"""
import json
import shutil
from pathlib import Path

ROOT = Path("D:/cv_agriculture/data/FOD/data")
TRAIN_IMG = ROOT / "images" / "train"
VAL_IMG   = ROOT / "images" / "val"
VAL_JSON  = ROOT / "annotations_split" / "instances_val.json"

VAL_IMG.mkdir(parents=True, exist_ok=True)

with open(VAL_JSON) as f:
    val_data = json.load(f)

file_names = [img["file_name"] for img in val_data["images"]]
print(f"Val set: {len(file_names)} images")

missing = 0
for fname in file_names:
    # file_name 可能是 "train/xxx.jpg" 或直接 "xxx.jpg"，做兼容
    stem = Path(fname).name
    src = TRAIN_IMG / stem
    dst = VAL_IMG / stem
    if dst.exists():
        continue
    if src.exists():
        shutil.copy2(src, dst)
    else:
        print(f"  [MISSING] {src}")
        missing += 1

print(f"Done. Copied to {VAL_IMG}. Missing: {missing}")
