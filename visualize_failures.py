"""
visualize_failures.py  (v2 - fast box-IoU scoring)
用 box IoU 做失败评分（快），只在最终画图时解码 mask
"""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from tqdm import tqdm
from pycocotools import mask as maskUtils

ROOT         = Path("D:/cv_agriculture")
DATA_ROOT    = ROOT / "data" / "FOD" / "data"
TEST_IMG_DIR = DATA_ROOT / "images" / "test"
EVAL_DIR     = ROOT / "outputs" / "eval"

EVAL_JSON = {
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


def score_failure_fast(gt_anns, pred_anns, conf_thr=0.25, iou_thr=0.5):
    """box IoU 快速评分，返回 (score, fn, fp)"""
    gts   = [a for a in gt_anns if a.get("iscrowd", 0) == 0]
    preds = [p for p in pred_anns if p["score"] >= conf_thr]

    matched_gt   = set()
    matched_pred = set()
    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            iou = box_iou(p["bbox"], g["bbox"])
            if iou >= iou_thr:
                pairs.append((iou, pi, gi))
    pairs.sort(key=lambda x: -x[0])
    for _, pi, gi in pairs:
        if pi in matched_pred or gi in matched_gt:
            continue
        matched_pred.add(pi)
        matched_gt.add(gi)

    fn = len(gts)   - len(matched_gt)
    fp = len(preds) - len(matched_pred)
    return fn + fp, fn, fp


def decode_mask(seg, h, w):
    if seg is None: return None
    if isinstance(seg, dict):
        if isinstance(seg.get("counts"), str):
            seg = {**seg, "counts": seg["counts"].encode("utf-8")}
        return maskUtils.decode(seg).astype(bool)
    if isinstance(seg, list) and seg:
        rle = maskUtils.frPyObjects(seg, h, w)
        return maskUtils.decode(rle)[:, :, 0].astype(bool)
    return None


def overlay_mask(img, mask, color, alpha=0.45):
    colored = np.zeros_like(img)
    colored[mask] = color
    return cv2.addWeighted(img, 1.0, colored, alpha, 0)


def draw_image(img_path, gt_anns, pred_anns, h, w, conf_thr=0.25):
    img = cv2.imread(str(img_path))
    if img is None: return None

    for ann in gt_anns:
        if ann.get("iscrowd", 0) != 0: continue
        m = decode_mask(ann["segmentation"], h, w)
        if m is not None:
            img = overlay_mask(img, m, (0, 180, 0))

    for p in pred_anns:
        if p["score"] < conf_thr: continue
        m = decode_mask(p.get("segmentation"), h, w)
        if m is not None:
            img = overlay_mask(img, m, (0, 0, 200))
        x1, y1 = p["bbox"][0], p["bbox"][1]
        cv2.putText(img, f"{p['score']:.2f}", (int(x1), int(y1)-4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 220), 1)

    gt_n   = sum(1 for a in gt_anns if a.get("iscrowd", 0) == 0)
    pred_n = sum(1 for p in pred_anns if p["score"] >= conf_thr)
    cv2.putText(img, f"GT={gt_n}  Pred={pred_n}", (6, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 0), 2)
    return img


def process_level(model, lvl, n_save):
    print(f"\n── {lvl} ──")
    gt_json   = EVAL_JSON[lvl]
    pred_json = EVAL_DIR / f"predictions_yolov8{model}seg.json"
    out_dir   = ROOT / "outputs" / "failures" / f"yolov8{model}seg" / lvl
    out_dir.mkdir(parents=True, exist_ok=True)

    assert gt_json.exists(),   f"GT json not found: {gt_json}"
    assert pred_json.exists(), f"Pred json not found: {pred_json}"

    print("  Loading GT ...")
    with open(gt_json) as f: gt_data = json.load(f)
    print("  Loading predictions ...")
    with open(pred_json) as f: pred_list = json.load(f)

    img_info  = {img["id"]: img for img in gt_data["images"]}
    gt_by_img = defaultdict(list)
    for ann in gt_data["annotations"]:
        gt_by_img[ann["image_id"]].append(ann)

    valid_ids = set(img_info.keys())
    pred_by_img = defaultdict(list)
    for p in pred_list:
        if p["image_id"] in valid_ids:
            pred_by_img[p["image_id"]].append(p)

    print("  Scoring failures (box IoU) ...")
    scored = []
    for img_id, info in tqdm(img_info.items()):
        score, fn, fp = score_failure_fast(
            gt_by_img[img_id], pred_by_img[img_id])
        if score > 0:
            scored.append((score, fn, fp, img_id, info))

    scored.sort(key=lambda x: -x[0])
    top = scored[:n_save]
    print(f"  {len(scored)} failure images, drawing top {len(top)} ...")

    saved = 0
    for rank, (score, fn, fp, img_id, info) in enumerate(tqdm(top)):
        fname    = Path(info["file_name"]).name
        img_path = TEST_IMG_DIR / fname
        if not img_path.exists(): continue
        drawn = draw_image(img_path, gt_by_img[img_id],
                           pred_by_img[img_id], info["height"], info["width"])
        if drawn is None: continue
        save_name = f"rank{rank+1:03d}_fn{fn}_fp{fp}_{fname}"
        cv2.imwrite(str(out_dir / save_name), drawn)
        saved += 1

    print(f"  Saved {saved} → {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="n", choices=["n", "s"])
    parser.add_argument("--level", default="both",
                        choices=["part", "fragment", "both"])
    parser.add_argument("--n", default=50, type=int)
    args = parser.parse_args()

    levels = ["part", "fragment"] if args.level == "both" else [args.level]
    for lvl in levels:
        process_level(args.model, lvl, args.n)

    print("\n✅ Done. Next: python error_analysis.py --model n")


if __name__ == "__main__":
    main()