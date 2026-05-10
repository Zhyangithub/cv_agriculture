"""
error_analysis.py  (v2 - fast box IoU)
三类错误分析：FN / FP / low-quality match
用 box IoU 替代 mask IoU，速度提升 100x

用法：
    python error_analysis.py --model n
    python error_analysis.py --model s
"""
import argparse
import json
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
from tqdm import tqdm

ROOT      = Path("D:/cv_agriculture")
DATA_ROOT = ROOT / "data" / "FOD" / "data"
EVAL_DIR  = ROOT / "outputs" / "eval"

CONF_THR    = 0.25
BOX_IOU_THR = 0.50

LEVELS = {
    "all":      DATA_ROOT / "annotations_split" / "instances_test_eval_all.json",
    "whole":    DATA_ROOT / "annotations_split" / "instances_test_eval_whole.json",
    "part":     DATA_ROOT / "annotations_split" / "instances_test_eval_part.json",
    "fragment": DATA_ROOT / "annotations_split" / "instances_test_eval_fragment.json",
}


def box_iou(b1, b2):
    """b = [x1, y1, w, h]"""
    ax1, ay1 = b1[0], b1[1]
    ax2, ay2 = ax1 + b1[2], ay1 + b1[3]
    bx1, by1 = b2[0], b2[1]
    bx2, by2 = bx1 + b2[2], by1 + b2[3]
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = b1[2]*b1[3] + b2[2]*b2[3] - inter
    return inter / union if union > 0 else 0.0


def analyse_level(gt_json, pred_json):
    with open(gt_json) as f:  gt_data   = json.load(f)
    with open(pred_json) as f: pred_list = json.load(f)

    img_info  = {img["id"]: img for img in gt_data["images"]}
    valid_ids = set(img_info.keys())

    gt_by_img = defaultdict(list)
    for a in gt_data["annotations"]:
        if a.get("iscrowd", 0) == 0:   # 只统计目标实例
            gt_by_img[a["image_id"]].append(a)

    pred_by_img = defaultdict(list)
    for p in pred_list:
        if p["image_id"] in valid_ids and p["score"] >= CONF_THR:
            pred_by_img[p["image_id"]].append(p)

    total_gt = total_fn = total_fp = total_matched = total_low_conf = 0

    for img_id in tqdm(img_info, desc="  images", leave=False):
        gts   = gt_by_img[img_id]
        preds = pred_by_img[img_id]

        matched_gt   = set()
        matched_pred = set()
        pairs = []
        for pi, p in enumerate(preds):
            for gi, g in enumerate(gts):
                iou = box_iou(p["bbox"], g["bbox"])
                if iou >= BOX_IOU_THR:
                    pairs.append((iou, pi, gi))
        pairs.sort(key=lambda x: -x[0])
        for _, pi, gi in pairs:
            if pi in matched_pred or gi in matched_gt:
                continue
            matched_pred.add(pi)
            matched_gt.add(gi)

        # 低置信度匹配（0.25 < score < 0.5）
        low_conf = sum(1 for pi in matched_pred
                       if preds[pi]["score"] < 0.5)

        total_gt      += len(gts)
        total_fn      += len(gts)   - len(matched_gt)
        total_fp      += len(preds) - len(matched_pred)
        total_matched += len(matched_gt)
        total_low_conf += low_conf

    denom = max(total_gt, 1)
    return {
        "total_gt":       total_gt,
        "total_matched":  total_matched,
        "FN":             total_fn,
        "FP":             total_fp,
        "low_conf_match": total_low_conf,
        "FN_pct":         round(100 * total_fn / denom, 2),
        "FP_pct":         round(100 * total_fp / denom, 2),
        "low_conf_pct":   round(100 * total_low_conf / max(total_matched, 1), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="n", choices=["n", "s"])
    args = parser.parse_args()
    m = args.model

    pred_json = EVAL_DIR / f"predictions_yolov8{m}seg.json"
    assert pred_json.exists(), f"Run evaluate_baseline.py first: {pred_json}"

    print(f"\nError analysis: YOLOv8{m}-seg")
    print("=" * 65)

    results = {}
    for lvl, gt_json in LEVELS.items():
        if not gt_json.exists():
            print(f"  [skip] {gt_json.name}")
            continue
        print(f"\n  [{lvl}]")
        stats = analyse_level(gt_json, pred_json)
        stats["level"] = lvl
        results[lvl] = stats
        print(f"    GT instances : {stats['total_gt']}")
        print(f"    FN (missed)  : {stats['FN']}  ({stats['FN_pct']}% of GT)")
        print(f"    FP (false)   : {stats['FP']}  ({stats['FP_pct']}% of GT)")
        print(f"    Low-conf (<0.5): {stats['low_conf_match']}  "
              f"({stats['low_conf_pct']}% of matched)")

    # 保存 CSV
    csv_path = EVAL_DIR / f"error_analysis_yolov8{m}seg.csv"
    fields = ["level", "total_gt", "total_matched",
              "FN", "FN_pct", "FP", "FP_pct",
              "low_conf_match", "low_conf_pct"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(results.values())

    print(f"\n✅ Saved → {csv_path}")
    print("\n  论文 Motivation 用法（fragment 行的数据）：")
    if "fragment" in results:
        r = results["fragment"]
        print(f"  FN rate: {r['FN_pct']}%  |  FP rate: {r['FP_pct']}%")


if __name__ == "__main__":
    main()