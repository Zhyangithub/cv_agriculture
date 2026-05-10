"""
post_nms_mask_iou.py — 对已有 predictions JSON 做 Mask-IoU NMS 后处理

用法：
  python post_nms_mask_iou.py \
    --pred "D:/cv_agriculture/outputs/eval/predictions_B_sep_lowconf.json" \
    --out  "D:/cv_agriculture/outputs/eval/predictions_B_sep_MaskNMS.json" \
    --iou_thr 0.5 \
    --conf_thr 0.10
"""
import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from pycocotools import mask as M


def mask_iou(rle_a: dict, rle_b: dict) -> float:
    inter = float(M.area(M.merge([rle_a, rle_b], intersect=True)))
    union = float(M.area(M.merge([rle_a, rle_b], intersect=False)))
    return inter / (union + 1e-6)


def bbox_iou(b1, b2) -> float:
    """b1, b2: [x, y, w, h]"""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0]+b1[2], b2[0]+b2[2])
    y2 = min(b1[1]+b1[3], b2[1]+b2[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    union = b1[2]*b1[3] + b2[2]*b2[3] - inter
    return inter / (union + 1e-6)


def nms_single_image(preds: list, iou_thr: float) -> list:
    """preds 已按 score 降序，返回保留的预测列表。"""
    suppressed = [False] * len(preds)
    keep = []
    for i in range(len(preds)):
        if suppressed[i]:
            continue
        keep.append(preds[i])
        seg_i = preds[i].get("segmentation")
        for j in range(i + 1, len(preds)):
            if suppressed[j]:
                continue
            seg_j = preds[j].get("segmentation")
            # 优先用 mask IoU；没有 mask 时 fallback bbox IoU
            if seg_i and seg_j:
                iou = mask_iou(seg_i, seg_j)
            else:
                iou = bbox_iou(preds[i]["bbox"], preds[j]["bbox"])
            if iou > iou_thr:
                suppressed[j] = True
    return keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred",     required=True,        help="输入 predictions JSON")
    parser.add_argument("--out",      required=True,        help="输出 JSON 路径")
    parser.add_argument("--iou_thr",  type=float, default=0.5,  help="Mask-IoU NMS 阈值")
    parser.add_argument("--conf_thr", type=float, default=0.10, help="进入 NMS 的最低置信度")
    args = parser.parse_args()

    with open(args.pred) as f:
        all_preds = json.load(f)
    print(f"读取预测: {len(all_preds)} 条")

    # 按 image_id 分组 + 置信度过滤
    by_image = defaultdict(list)
    for p in all_preds:
        if p["score"] >= args.conf_thr:
            by_image[p["image_id"]].append(p)

    result = []
    for img_id, preds in by_image.items():
        preds_sorted = sorted(preds, key=lambda x: x["score"], reverse=True)
        kept = nms_single_image(preds_sorted, iou_thr=args.iou_thr)
        result.extend(kept)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f)

    print(f"NMS 后保留: {len(result)} 条  (保留率 {len(result)/len(all_preds)*100:.1f}%)")
    print(f"已保存 → {args.out}")


if __name__ == "__main__":
    main()