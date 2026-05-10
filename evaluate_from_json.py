"""
evaluate_from_json.py — 直接对已有 predictions JSON 做 COCOeval

用法：
  python evaluate_from_json.py \
    --pred "D:/cv_agriculture/outputs/eval/predictions_B_sep_MaskNMS.json" \
    --name B_sep_MaskNMS \
    --conf_thr 0.25
"""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT      = Path("D:/cv_agriculture")
DATA_ROOT = ROOT / "data" / "FOD" / "data"
OUTPUT_DIR = ROOT / "outputs" / "eval"

LEVELS = {
    "all":      DATA_ROOT / "annotations_split" / "instances_test_eval_all.json",
    "whole":    DATA_ROOT / "annotations_split" / "instances_test_eval_whole.json",
    "part":     DATA_ROOT / "annotations_split" / "instances_test_eval_part.json",
    "fragment": DATA_ROOT / "annotations_split" / "instances_test_eval_fragment.json",
}


def coco_eval(gt_json: Path, pred_json_filtered: Path, label: str) -> dict:
    with open(gt_json) as f:
        gt_data = json.load(f)
    valid_ids = {img["id"] for img in gt_data["images"]}

    with open(pred_json_filtered) as f:
        all_preds = json.load(f)
    lvl_preds = [p for p in all_preds if p["image_id"] in valid_ids]

    if not lvl_preds:
        print(f"  [{label}] 无预测，跳过")
        return {"level": label, "box_AP50": 0, "box_AP50_95": 0,
                "seg_AP50": 0, "seg_AP50_95": 0}

    tmp = OUTPUT_DIR / f"_tmp_{label}.json"
    with open(tmp, "w") as f:
        json.dump(lvl_preds, f)

    coco_gt = COCO(str(gt_json))
    coco_dt = coco_gt.loadRes(str(tmp))

    def run(iou_type):
        ev = COCOeval(coco_gt, coco_dt, iouType=iou_type)
        ev.evaluate(); ev.accumulate(); ev.summarize()
        return ev.stats[1], ev.stats[0]

    box50, box5095 = run("bbox")
    seg50, seg5095 = run("segm")
    tmp.unlink(missing_ok=True)
    print(f"  [{label}] Box AP50={box50:.4f} | Seg AP50={seg50:.4f}")
    return {"level": label,
            "box_AP50": round(box50, 4), "box_AP50_95": round(box5095, 4),
            "seg_AP50": round(seg50, 4), "seg_AP50_95": round(seg5095, 4)}


def compute_mae(gt_json: Path, preds: list, conf_thr: float) -> float:
    with open(gt_json) as f:
        gt = json.load(f)
    valid_ids = {img["id"] for img in gt["images"]}
    gt_cnt = defaultdict(int)
    for a in gt["annotations"]:
        if a.get("iscrowd", 0) == 0:
            gt_cnt[a["image_id"]] += 1
    pred_cnt = defaultdict(int)
    for p in preds:
        if p["image_id"] in valid_ids and p["score"] >= conf_thr:
            pred_cnt[p["image_id"]] += 1
    maes = [abs(gt_cnt[i] - pred_cnt[i]) for i in valid_ids]
    return round(float(np.mean(maes)), 4) if maes else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred",     required=True,         help="predictions JSON 路径")
    parser.add_argument("--name",     required=True,         help="输出 CSV 前缀")
    parser.add_argument("--conf_thr", type=float, default=0.25, help="评估时的置信度阈值")
    args = parser.parse_args()

    pred_json = Path(args.pred)
    with open(pred_json) as f:
        all_preds = json.load(f)

    # 按 conf_thr 过滤后写临时文件给 coco_eval 用
    all_path = OUTPUT_DIR / f"_all_{args.name}.json"
    with open(all_path, "w") as f:
        json.dump(all_preds, f)
    print(f"总预测数: {len(all_preds)} 条，评估 conf 阈值={args.conf_thr}（仅用于 MAE）")

    rows = []
    for lvl, gt_json in LEVELS.items():
        if not gt_json.exists():
            print(f"  [skip] {gt_json.name}")
            continue
        metrics = coco_eval(gt_json, all_path, lvl)
        # conf_thr 只影响 MAE 统计，不影响 AP
        metrics["count_MAE"] = compute_mae(gt_json, all_preds, args.conf_thr) if lvl == "all" else float("nan")
        rows.append(metrics)

    all_path.unlink(missing_ok=True)

    csv_path = OUTPUT_DIR / f"table_{args.name}.csv"
    fields = ["level", "box_AP50", "box_AP50_95", "seg_AP50", "seg_AP50_95", "count_MAE"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

    print(f"\n{'Level':<12}{'BoxAP50':>10}{'BoxAP5095':>12}{'SegAP50':>10}{'SegAP5095':>12}{'MAE':>8}")
    print("-" * 62)
    for r in rows:
        mae_s = f"{r['count_MAE']:>8.4f}" if not (isinstance(r['count_MAE'], float) and np.isnan(r['count_MAE'])) else "     N/A"
        print(f"{r['level']:<12}{r['box_AP50']:>10.4f}{r['box_AP50_95']:>12.4f}"
              f"{r['seg_AP50']:>10.4f}{r['seg_AP50_95']:>12.4f}{mae_s}")
    print(f"\n✅ 保存至 → {csv_path}")


if __name__ == "__main__":
    main()