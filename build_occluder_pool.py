"""
build_occluder_pool.py
======================
Plan C / Day 1: build offline occluder pool from FOD train set.

The pool is used by Occluder-Based Copy-Paste Augmentation: at training time we
randomly sample an occluder Y, paste it on top of an existing whole/part fish X,
and re-label X as part/fragment based on its new visible ratio.

This script ONLY builds the pool. The augmenter itself is Day 2-3 work.

Filters applied here:
    - category_id in {1=part, 2=whole}  (we exclude fragment as occluder source)
    - bbox short side >= 32 px
    - bbox area <= 50% of source image area
    - mask fill ratio (mask_pixels / bbox_pixels) >= 0.3

Output:
    occluder_pool.pkl: list[dict], each dict has
        jpeg          bytes   RGB cutout, JPEG quality=90 (BGR-encoded, cv2-native)
        png           bytes   binary mask, PNG, same H/W as cutout (uint8 0/255)
        cat_id        int     1 (part) or 2 (whole)
        cat_name      str     'part' or 'whole'
        h, w          int     cutout height / width
        mask_area     int     mask pixel count
        src_image_id  int
        src_ann_id    int

    occluder_sanity/   : 20 random side-by-side visualizations for eyeball check

Run on Windows where the data lives:
    python build_occluder_pool.py
"""

import json
import os
import pickle
from collections import Counter, defaultdict

import cv2
import numpy as np
from tqdm import tqdm

# =====================================================================
# Paths -- adjust if your layout differs from PROJECT_STATUS.md
# =====================================================================
ANN_PATH = r"D:\cv_agriculture\data\FOD\data\annotations_split\instances_train.json"
IMG_DIR  = r"D:\cv_agriculture\data\FOD\data\images\train"
OUT_PATH = r"D:\cv_agriculture\data\FOD\occluder_pool.pkl"
SANITY_DIR = r"D:\cv_agriculture\data\FOD\occluder_sanity"
N_SANITY = 20  # set to 0 to skip sanity-check images

# =====================================================================
# Filters
# =====================================================================
ALLOWED_CAT_IDS       = {1, 2}   # 1=part, 2=whole; exclude 3=fragment
MIN_BBOX_SHORT        = 32
MAX_BBOX_AREA_RATIO   = 0.5
MIN_MASK_FILL_RATIO   = 0.3

# Encoding
JPEG_QUALITY = 90


def build_cropped_mask(segmentation, x0, y0, crop_h, crop_w):
    """Rasterize COCO polygon segmentation directly into the bbox crop.

    Polygons are in absolute image coordinates; we shift them by (x0, y0)
    so we only build a (crop_h, crop_w) mask instead of the full-image mask.
    """
    mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    for poly in segmentation:
        if len(poly) < 6:        # need >= 3 points
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] -= x0
        pts[:, 1] -= y0
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def main():
    print(f"Loading {ANN_PATH} ...")
    with open(ANN_PATH, "r", encoding="utf-8") as f:
        coco = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in coco["categories"]}
    img_id_to_info = {im["id"]: im for im in coco["images"]}

    # group anns by image -> load each image only once
    anns_by_img = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] in ALLOWED_CAT_IDS:
            anns_by_img[ann["image_id"]].append(ann)

    n_candidates = sum(len(v) for v in anns_by_img.values())
    print(f"Candidate annotations (cat in {sorted(ALLOWED_CAT_IDS)}): {n_candidates}")
    print(f"Across {len(anns_by_img)} images")

    pool = []
    rejected = Counter()

    for img_id, anns in tqdm(anns_by_img.items(), desc="Processing images"):
        info = img_id_to_info[img_id]
        H, W = info["height"], info["width"]
        img_area = H * W

        img_path = os.path.join(IMG_DIR, info["file_name"])
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)   # BGR
        if img is None:
            rejected["image_load_fail"] += len(anns)
            continue

        for ann in anns:
            x, y, w, h = (float(v) for v in ann["bbox"])

            # --- bbox shape filters ---
            if min(w, h) < MIN_BBOX_SHORT:
                rejected["bbox_too_small"] += 1
                continue
            if (w * h) > MAX_BBOX_AREA_RATIO * img_area:
                rejected["bbox_too_large"] += 1
                continue

            # integer bbox, clipped to image
            x0 = max(0, int(np.floor(x)))
            y0 = max(0, int(np.floor(y)))
            x1 = min(W, int(np.ceil(x + w)))
            y1 = min(H, int(np.ceil(y + h)))
            ch, cw = y1 - y0, x1 - x0
            if min(ch, cw) < MIN_BBOX_SHORT:
                rejected["bbox_clip_too_small"] += 1
                continue

            # --- mask + fill-ratio filter ---
            mask_crop = build_cropped_mask(ann["segmentation"], x0, y0, ch, cw)
            mask_area = int((mask_crop > 0).sum())
            fill_ratio = mask_area / float(ch * cw)
            if fill_ratio < MIN_MASK_FILL_RATIO:
                rejected["mask_too_sparse"] += 1
                continue

            # --- encode ---
            cutout = img[y0:y1, x0:x1]                  # BGR view
            ok_jpg, jpg_buf = cv2.imencode(
                ".jpg", cutout, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
            )
            ok_png, png_buf = cv2.imencode(".png", mask_crop)
            if not (ok_jpg and ok_png):
                rejected["encode_fail"] += 1
                continue

            pool.append({
                "jpeg":         jpg_buf.tobytes(),
                "png":          png_buf.tobytes(),
                "cat_id":       ann["category_id"],
                "cat_name":     cat_id_to_name[ann["category_id"]],
                "h":            ch,
                "w":            cw,
                "mask_area":    mask_area,
                "src_image_id": img_id,
                "src_ann_id":   ann["id"],
            })

    # =====================================================================
    # Report
    # =====================================================================
    print()
    print("=" * 60)
    print(f"Pool size: {len(pool)}  (from {n_candidates} candidates)")
    print("Rejected breakdown:")
    for k, v in rejected.most_common():
        print(f"  {k:25s} {v}")

    cat_dist = Counter(o["cat_name"] for o in pool)
    print(f"Final pool by level: {dict(cat_dist)}")

    short_sides = [min(o["h"], o["w"]) for o in pool]
    long_sides  = [max(o["h"], o["w"]) for o in pool]
    if pool:
        print(f"Cutout short side: min={min(short_sides)} "
              f"med={int(np.median(short_sides))} max={max(short_sides)}")
        print(f"Cutout long  side: min={min(long_sides)} "
              f"med={int(np.median(long_sides))} max={max(long_sides)}")

    # =====================================================================
    # Save pool
    # =====================================================================
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    print(f"\nSaving {len(pool)} occluders to {OUT_PATH} ...")
    with open(OUT_PATH, "wb") as f:
        pickle.dump(pool, f, protocol=pickle.HIGHEST_PROTOCOL)
    size_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"File size: {size_mb:.1f} MB")

    # =====================================================================
    # Sanity-check visualizations
    # =====================================================================
    if N_SANITY > 0 and pool:
        os.makedirs(SANITY_DIR, exist_ok=True)
        rng = np.random.default_rng(42)
        idxs = rng.choice(len(pool), size=min(N_SANITY, len(pool)), replace=False)
        for i, idx in enumerate(idxs):
            item = pool[int(idx)]
            cutout = cv2.imdecode(
                np.frombuffer(item["jpeg"], np.uint8), cv2.IMREAD_COLOR)
            mask = cv2.imdecode(
                np.frombuffer(item["png"], np.uint8), cv2.IMREAD_GRAYSCALE)

            # panel 1: cutout
            # panel 2: mask in 3-channel
            # panel 3: cutout with non-mask region grayed out -> shows what
            #          will actually be pasted as the occluder
            mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            occluder_view = cutout.copy()
            occluder_view[mask == 0] = 128

            combined = np.hstack([cutout, mask_3, occluder_view])
            fname = f"{i:02d}_{item['cat_name']}_ann{item['src_ann_id']}.jpg"
            cv2.imwrite(os.path.join(SANITY_DIR, fname), combined)
        print(f"\nSanity images: {SANITY_DIR}  ({len(idxs)} files)")
        print("  Layout per image:  [cutout | mask | mask-applied cutout]")
        print("  -> Open a few and check the mask follows the fish silhouette.")


if __name__ == "__main__":
    main()