"""
evaluate_softnms.py — Soft-NMS 完整评估脚本
============================================
把这个文件放在和 evaluate_baseline.py 同一个目录下运行。

运行命令示例：
  python evaluate_softnms.py --weights "D:/cv_agriculture/results/D_both/best.pt" --name D_both_SoftNMS

参数说明：
  --weights   模型权重路径 (.pt)
  --name      输出文件前缀，结果保存为 predictions_{name}.json 和 table_{name}.csv
  --sigma     Soft-NMS 高斯衰减系数，默认 0.5（越大越保守，密集遮挡场景可试 0.3）
  --force     强制重新生成评估 JSON（第一次运行不需要加，后续改了数据集再加）
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torchvision

# ──────────────────────────────────────────────────────────────────────────────
# 第一步：定义 Soft-NMS，并用 Monkey Patch 替换 torchvision.ops.nms
# 必须在 import ultralytics / YOLO 之前完成，否则替换无效
# ──────────────────────────────────────────────────────────────────────────────

def soft_nms(dets: torch.Tensor, scores: torch.Tensor,
             sigma: float = 0.5, score_thresh: float = 0.05) -> torch.Tensor:
    """
    Gaussian Soft-NMS (Bodla et al. ICCV 2017)

    Args:
        dets:         (N, 4) xyxy 格式边界框
        scores:       (N,)   置信度
        sigma:        高斯衰减系数
        score_thresh: 最终保留的分数下限

    Returns:
        保留框的原始索引 (1D LongTensor)
    """
    if dets.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=dets.device)

    # 工作副本，绝不修改传入的原始 tensor
    boxes   = dets.float().clone()
    sc      = scores.float().clone()
    N       = boxes.shape[0]
    indexes = torch.arange(N, dtype=torch.long, device=dets.device)

    for i in range(N):
        # 找当前及之后分数最大的框，换到位置 i
        max_score, max_pos = sc[i:].max(dim=0)
        if max_score < score_thresh:
            break
        max_pos = int(max_pos) + i

        # 交换 boxes / scores / indexes
        boxes[[i, max_pos]]   = boxes[[max_pos, i]].clone()
        sc[[i, max_pos]]      = sc[[max_pos, i]].clone()
        indexes[[i, max_pos]] = indexes[[max_pos, i]].clone()

        # 计算 anchor 与剩余框的 IoU，做高斯衰减
        if i + 1 < N:
            ious = torchvision.ops.box_iou(
                boxes[i:i+1], boxes[i+1:]
            ).squeeze(0)                              # (N-i-1,)
            sc[i+1:] *= torch.exp(-(ious ** 2) / sigma)

    return indexes[sc > score_thresh]


# ── Monkey Patch ──────────────────────────────────────────────────────────────
_SIGMA = 0.5          # 全局 sigma，main() 里会更新
_original_nms = torchvision.ops.nms

_patch_call_count = 0

def _hijacked_nms(boxes, scores, iou_threshold):
    global _patch_call_count
    _patch_call_count += 1
    if _patch_call_count == 1:          # 只在第一次打印，避免刷屏
        print(f"  ✅ [SOFT-NMS] Patch 生效，sigma={_SIGMA}，首次调用 n={len(boxes)}")
    return soft_nms(boxes, scores, sigma=_SIGMA, score_thresh=0.25)

# 替换必须在 import ultralytics 之前
torchvision.ops.nms = _hijacked_nms
print("🔧 [Monkey Patch] torchvision.ops.nms → Soft-NMS 替换完成")

# ──────────────────────────────────────────────────────────────────────────────
# 第二步：现在才导入 ultralytics（此时它看到的 nms 已经是我们的版本）
# ──────────────────────────────────────────────────────────────────────────────
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ──────────────────────────────────────────────────────────────────────────────
# 第三步：路径配置（和 evaluate_baseline.py 保持一致）
# ──────────────────────────────────────────────────────────────────────────────
ROOT           = Path("D:/cv_agriculture")
DATA_ROOT      = ROOT / "data" / "FOD" / "data"
ORIG_TEST_JSON = DATA_ROOT / "annotations_split" / "instances_test.json"
TEST_IMG_DIR   = DATA_ROOT / "images" / "test"
OUTPUT_DIR     = ROOT / "outputs" / "eval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_MAP = {1: "part", 2: "whole", 3: "fragment"}
UNIFIED_CATS = [{"id": 1, "name": "fish", "supercategory": "fish"}]


# ──────────────────────────────────────────────────────────────────────────────
# 第四步：工具函数（直接复制 evaluate_baseline v3，不依赖 import）
# ──────────────────────────────────────────────────────────────────────────────

def build_eval_jsons(force=False):
    """生成四个按遮挡等级划分的评估 JSON。"""
    with open(ORIG_TEST_JSON) as f:
        orig = json.load(f)
    img_by_id = {img["id"]: img for img in orig["images"]}

    # ALL
    all_path = DATA_ROOT / "annotations_split" / "instances_test_eval_all.json"
    if force or not all_path.exists():
        all_anns = [{**a, "category_id": 1, "iscrowd": 0} for a in orig["annotations"]]
        _save_json(all_path, orig["images"], all_anns)
        print(f"  Created {all_path.name}: {len(orig['images'])} imgs, {len(all_anns)} anns")
    else:
        print(f"  [skip] {all_path.name}")

    # per level
    for target_cat, lvl in CATEGORY_MAP.items():
        out_path = DATA_ROOT / "annotations_split" / f"instances_test_eval_{lvl}.json"
        if not force and out_path.exists():
            print(f"  [skip] {out_path.name}")
            continue

        target_img_ids = {a["image_id"] for a in orig["annotations"]
                          if a["category_id"] == target_cat}
        imgs = [img_by_id[i] for i in target_img_ids if i in img_by_id]
        anns = []
        for a in orig["annotations"]:
            if a["image_id"] not in target_img_ids:
                continue
            is_target = (a["category_id"] == target_cat)
            anns.append({**a, "category_id": 1, "iscrowd": 0 if is_target else 1})

        _save_json(out_path, imgs, anns)
        target_cnt = sum(1 for a in anns if a["iscrowd"] == 0)
        ignore_cnt = sum(1 for a in anns if a["iscrowd"] == 1)
        print(f"  Created {out_path.name}: {len(imgs)} imgs, "
              f"{target_cnt} target + {ignore_cnt} ignored anns")


def _save_json(path, images, annotations):
    with open(path, "w") as f:
        json.dump({
            "info": {}, "licenses": [],
            "categories": UNIFIED_CATS,
            "images": images,
            "annotations": annotations,
        }, f)


def run_inference(model_path: Path, out_json: Path, batch: int = 16):
    """运行推理并保存预测结果到 out_json。"""
    if out_json.exists():
        print(f"  [skip] {out_json.name} already exists，使用缓存")
        return

    import cv2
    from pycocotools import mask as M

    model = YOLO(str(model_path))
    img_paths = sorted(TEST_IMG_DIR.glob("*.jpg")) + sorted(TEST_IMG_DIR.glob("*.png"))
    print(f"  推理图片数: {len(img_paths)}")

    with open(ORIG_TEST_JSON) as f:
        coco_data = json.load(f)
    name2id = {Path(img["file_name"]).name: img["id"] for img in coco_data["images"]}

    results_list = []
    for i in range(0, len(img_paths), batch):
        batch_paths = img_paths[i:i+batch]
        preds = model.predict(
            source=[str(p) for p in batch_paths],
            conf=0.25, iou=0.45, imgsz=640,
            device=0, verbose=False, retina_masks=True,
        )
        for idx, pred in enumerate(preds):          # batch 时 pred.path 是 image0.jpg，用索引反查
            p = batch_paths[idx]
            img_id = name2id.get(p.name)
            if img_id is None or pred.boxes is None:
                continue
            orig_h, orig_w = pred.orig_shape
            for j in range(len(pred.boxes)):
                conf = float(pred.boxes.conf[j])
                x1, y1, x2, y2 = pred.boxes.xyxy[j].cpu().numpy()
                seg_entry = None
                if pred.masks is not None:
                    m = pred.masks.data[j].cpu().numpy().astype(np.uint8)
                    if m.shape != (orig_h, orig_w):
                        m = cv2.resize(m, (orig_w, orig_h),
                                       interpolation=cv2.INTER_NEAREST)
                    rle = M.encode(np.asfortranarray(m))
                    rle["counts"] = rle["counts"].decode("utf-8")
                    seg_entry = rle
                results_list.append({
                    "image_id":    img_id,
                    "category_id": 1,
                    "bbox":  [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                    "score": conf,
                    "segmentation": seg_entry,
                })

    with open(out_json, "w") as f:
        json.dump(results_list, f)
    print(f"  保存 {len(results_list)} 条预测 → {out_json}")


def coco_eval(gt_json: Path, pred_json: Path, label: str) -> dict:
    """对单个等级运行 COCOeval，返回 AP 指标字典。"""
    with open(gt_json) as f:
        gt_data = json.load(f)
    valid_ids = {img["id"] for img in gt_data["images"]}

    with open(pred_json) as f:
        all_preds = json.load(f)
    lvl_preds = [p for p in all_preds if p["image_id"] in valid_ids]

    if not lvl_preds:
        print(f"  [{label}] 无匹配预测，跳过")
        return {"level": label, "box_AP50": 0, "box_AP50_95": 0,
                "seg_AP50": 0, "seg_AP50_95": 0}

    tmp = OUTPUT_DIR / f"_tmp_pred_{label}.json"
    with open(tmp, "w") as f:
        json.dump(lvl_preds, f)

    coco_gt = COCO(str(gt_json))
    coco_dt = coco_gt.loadRes(str(tmp))

    def run(iou_type):
        ev = COCOeval(coco_gt, coco_dt, iouType=iou_type)
        ev.evaluate(); ev.accumulate(); ev.summarize()
        return ev.stats[1], ev.stats[0]   # AP50, AP50:95

    box50, box5095 = run("bbox")
    seg50, seg5095 = run("segm")
    print(f"  [{label}] Box AP50={box50:.4f} | Seg AP50={seg50:.4f}")
    tmp.unlink(missing_ok=True)
    return {
        "level":       label,
        "box_AP50":    round(box50,   4),
        "box_AP50_95": round(box5095, 4),
        "seg_AP50":    round(seg50,   4),
        "seg_AP50_95": round(seg5095, 4),
    }


def compute_mae(gt_json: Path, pred_json: Path, conf_thr: float = 0.25) -> float:
    """计算计数 MAE（只有 all 等级有意义）。"""
    with open(gt_json) as f:  gt    = json.load(f)
    with open(pred_json) as f: preds = json.load(f)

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


# ──────────────────────────────────────────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────────────────────────────────────────

def main():
    global _SIGMA

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True,
                        help="模型权重路径 (.pt)")
    parser.add_argument("--name", type=str, required=True,
                        help="输出文件前缀，如 D_both_SoftNMS")
    parser.add_argument("--sigma", type=float, default=0.5,
                        help="Soft-NMS 高斯衰减系数，默认 0.5")
    parser.add_argument("--force", action="store_true",
                        help="强制重新生成评估 JSON")
    args = parser.parse_args()

    _SIGMA = args.sigma   # 更新全局 sigma
    print(f"\n配置: weights={args.weights}, name={args.name}, sigma={_SIGMA}")

    model_path = Path(args.weights)
    assert model_path.exists(), f"❌ 找不到权重文件: {model_path}"

    print("\n[1/4] Building eval JSONs ...")
    build_eval_jsons(force=args.force)

    pred_json = OUTPUT_DIR / f"predictions_{args.name}.json"
    print(f"\n[2/4] Running inference ...")
    run_inference(model_path, pred_json)

    # 验证 patch 是否生效
    if _patch_call_count == 0:
        print("\n⚠️  警告：Soft-NMS patch 从未被调用！")
        print("   说明 ultralytics 使用了 'from torchvision.ops import nms' 的导入方式，")
        print("   Monkey Patch 对它无效。请把这个情况发给我，我提供直接改源码的方案。")
    else:
        print(f"\n✅ Soft-NMS patch 共被调用 {_patch_call_count} 次，sigma={_SIGMA}")

    print("\n[3/4] Evaluating ...")
    levels = {
        "all":      DATA_ROOT / "annotations_split" / "instances_test_eval_all.json",
        "whole":    DATA_ROOT / "annotations_split" / "instances_test_eval_whole.json",
        "part":     DATA_ROOT / "annotations_split" / "instances_test_eval_part.json",
        "fragment": DATA_ROOT / "annotations_split" / "instances_test_eval_fragment.json",
    }

    rows = []
    for lvl, gt_json in levels.items():
        if not gt_json.exists():
            print(f"  [skip] {gt_json.name} not found")
            continue
        metrics = coco_eval(gt_json, pred_json, lvl)
        # 只有 all 等级的 MAE 有意义；sub-level 标为 NaN
        metrics["count_MAE"] = compute_mae(gt_json, pred_json) if lvl == "all" else float("nan")
        rows.append(metrics)

    print("\n[4/4] Saving Table ...")
    csv_path = OUTPUT_DIR / f"table_{args.name}.csv"
    fields = ["level", "box_AP50", "box_AP50_95", "seg_AP50", "seg_AP50_95", "count_MAE"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"\n✅ 结果保存至 → {csv_path}\n")
    print(f"{'Level':<12}{'BoxAP50':>10}{'BoxAP5095':>12}"
          f"{'SegAP50':>10}{'SegAP5095':>12}{'MAE':>8}")
    print("-" * 62)
    for r in rows:
        mae_str = f"{r['count_MAE']:>8.4f}" if not (isinstance(r['count_MAE'], float) and np.isnan(r['count_MAE'])) else "     N/A"
        print(f"{r['level']:<12}{r['box_AP50']:>10.4f}"
              f"{r['box_AP50_95']:>12.4f}{r['seg_AP50']:>10.4f}"
              f"{r['seg_AP50_95']:>12.4f}{mae_str}")

    print(f"\nSoft-NMS patch 调用总次数: {_patch_call_count}")


if __name__ == "__main__":
    main()