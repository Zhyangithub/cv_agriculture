"""
evaluate.py  (v4)

相比 v3 的改动:
  1. 新增 --iou / --conf CLI 参数(原来写死了)
  2. per-level count_MAE 只在 all 级别计算(单类别检测器分级 MAE 无意义)
  3. 推理前打印当前 conf/iou,避免缓存命中时拿到旧参数的数据

评估协议:
  评估某遮挡等级时,同图中其他等级的标注设为 iscrowd=1
  → 模型检测到这些鱼不算 FP,只考核目标等级的 TP/FN
  这是 COCO 评估协议的标准做法,结果可直接写入论文

FOD category_id: 1=part, 2=whole, 3=fragment

命名建议:
  把 iou 写进 --name,避免缓存撞车。例如:
    --name A_baseline_iou045 --iou 0.45
    --name A_baseline_iou035 --iou 0.35
  这样产生的 predictions_A_baseline_iou045.json 和 ..._iou035.json 不会冲突。
"""
import argparse
import json
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
from ultralytics import YOLO
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT           = Path("D:/cv_agriculture")
DATA_ROOT      = ROOT / "data" / "FOD" / "data"
ORIG_TEST_JSON = DATA_ROOT / "annotations_split" / "instances_test.json"
TEST_IMG_DIR   = DATA_ROOT / "images" / "test"
OUTPUT_DIR     = ROOT / "outputs" / "eval"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORY_MAP  = {1: "part", 2: "whole", 3: "fragment"}
UNIFIED_CATS  = [{"id": 1, "name": "fish", "supercategory": "fish"}]


# ── 1. 生成评估 JSON ───────────────────────────────────────────

def build_eval_jsons(force=False):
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

        target_cnt = sum(1 for a in anns if a["iscrowd"] == 0)
        ignore_cnt = sum(1 for a in anns if a["iscrowd"] == 1)
        _save_json(out_path, imgs, anns)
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


# ── 2. 推理 ────────────────────────────────────────────────────

def run_inference(model_path, out_json, conf, iou, batch=16):
    if out_json.exists():
        print(f"  [skip] {out_json.name} 已存在")
        print(f"  ⚠️  如果想用不同的 conf/iou 重跑,请改 --name 或先删除该文件")
        return

    model = YOLO(str(model_path))
    img_paths = (sorted(TEST_IMG_DIR.glob("*.jpg")) +
                 sorted(TEST_IMG_DIR.glob("*.png")))
    print(f"  推理: {len(img_paths)} 张图, conf={conf}, iou={iou}")

    with open(ORIG_TEST_JSON) as f:
        coco_data = json.load(f)
    name2id = {Path(img["file_name"]).name: img["id"]
               for img in coco_data["images"]}

    results_list = []
    for i in range(0, len(img_paths), batch):
        batch_paths = img_paths[i:i+batch]
        preds = model.predict(
            source=[str(p) for p in batch_paths],
            conf=conf, iou=iou, imgsz=640,
            device=0, verbose=False, retina_masks=True,
        )
        for p, pred in zip(batch_paths, preds):
            img_id = name2id.get(p.name)
            if img_id is None or pred.boxes is None:
                continue
            orig_h, orig_w = pred.orig_shape
            for j in range(len(pred.boxes)):
                conf_j = float(pred.boxes.conf[j])
                x1, y1, x2, y2 = pred.boxes.xyxy[j].cpu().numpy()
                seg_entry = None
                if pred.masks is not None:
                    from pycocotools import mask as M
                    import cv2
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
                    "score": conf_j,
                    "segmentation": seg_entry,
                })

    with open(out_json, "w") as f:
        json.dump(results_list, f)
    print(f"  保存 {len(results_list)} 条预测 → {out_json}")


# ── 3. COCOeval ────────────────────────────────────────────────

def coco_eval(gt_json, pred_json, label):
    with open(gt_json) as f:
        gt_data = json.load(f)
    valid_ids = {img["id"] for img in gt_data["images"]}

    with open(pred_json) as f:
        all_preds = json.load(f)
    lvl_preds = [p for p in all_preds if p["image_id"] in valid_ids]

    if not lvl_preds:
        print(f"  [{label}] 无匹配预测,跳过")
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


def compute_mae(gt_json, pred_json, conf_thr=0.25):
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
    return round(float(np.mean(maes)), 4)


# ── 主函数 ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights",  type=str, required=True,
                        help="模型权重 .pt 的绝对路径")
    parser.add_argument("--name",     type=str, required=True,
                        help="输出文件前缀,建议带 iou,如 A_baseline_iou045")
    parser.add_argument("--iou",      type=float, default=0.45,
                        help="NMS IoU 阈值 (默认 0.45)")
    parser.add_argument("--conf",     type=float, default=0.001,
                        help="推理 confidence 阈值 (默认 0.001,让完整 PR 曲线进入 COCOeval)")
    parser.add_argument("--mae_conf", type=float, default=0.25,
                        help="MAE 统计的 confidence 阈值 (默认 0.25,代表实际部署门槛)")
    parser.add_argument("--force",    action="store_true",
                        help="强制重新生成评估 JSON")
    args = parser.parse_args()

    model_path = Path(args.weights)
    assert model_path.exists(), f"❌ 找不到模型权重: {model_path}"

    print(f"\n=== Run: {args.name} ===")
    print(f"  weights  = {model_path}")
    print(f"  conf={args.conf} (推理/COCOeval), iou={args.iou} (NMS)")
    print(f"  mae_conf={args.mae_conf} (MAE 统计门槛)")

    print("\n[1/4] 生成评估 JSON ...")
    build_eval_jsons(force=args.force)

    pred_json = OUTPUT_DIR / f"predictions_{args.name}.json"
    print(f"\n[2/4] 推理 ...")
    run_inference(model_path, pred_json, args.conf, args.iou)

    print("\n[3/4] 评估 ...")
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
        # 只在 all 级别计算 MAE,分级 MAE 对单类别检测器无意义
        metrics["count_MAE"] = compute_mae(gt_json, pred_json, args.mae_conf) if lvl == "all" else None
        rows.append(metrics)

    print("\n[4/4] 保存 CSV ...")
    csv_path = OUTPUT_DIR / f"table_{args.name}.csv"
    fields = ["level", "box_AP50", "box_AP50_95", "seg_AP50", "seg_AP50_95", "count_MAE"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            r_out = {k: (v if v is not None else "") for k, v in r.items()}
            w.writerow(r_out)

    print(f"\n✅ 结果保存至 → {csv_path}\n")
    print(f"{'Level':<12}{'BoxAP50':>10}{'BoxAP5095':>12}"
          f"{'SegAP50':>10}{'SegAP5095':>12}{'MAE':>10}")
    print("-" * 64)
    for r in rows:
        mae_s = f"{r['count_MAE']:>10.4f}" if r['count_MAE'] is not None else f"{'N/A':>10}"
        print(f"{r['level']:<12}{r['box_AP50']:>10.4f}"
              f"{r['box_AP50_95']:>12.4f}{r['seg_AP50']:>10.4f}"
              f"{r['seg_AP50_95']:>12.4f}{mae_s}")

if __name__ == "__main__":
    main()