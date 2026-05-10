"""
occluder_aug.py
===============
Plan C augmentation. Two layers in one file:

  * Standalone (Day 2): occluder_paste(img, instances, pool, config, rng)
                        run_demo() at the bottom for offline visual sanity check.
  * Ultralytics adapter (Day 3): UltralyticsOccContext.apply(label)
                        used by the dataset.py monkey-patch.

The standalone layer has no torch / ultralytics deps. The ultralytics adapter
imports torch only inside _get_rng (so this file still imports cleanly on
machines without torch).
"""

import json
import os
import pickle
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# =====================================================================
# Config
# =====================================================================
@dataclass
class OccluderAugConfig:
    p_aug: float = 0.3
    level_filter: str = "whole"               # 'whole' | 'part' | 'both'

    target_levels: tuple = (1, 2)             # cat_id 1=part, 2=whole
    min_target_mask_pixels: int = 32 * 32

    size_ratio_range: tuple = (0.7, 1.3)

    max_position_attempts: int = 20
    overlap_ratio_range: tuple = (0.6, 0.9)
    center_jitter_frac: float = 0.3

    min_x_remaining_pixels: int = 200
    max_new_vis_ratio: float = 0.6

    feather_radius_px: int = 5
    min_polygon_pixels: int = 50


# =====================================================================
# Polygon / mask helpers
# =====================================================================
def polys_to_mask(segmentation: List[List[float]], H: int, W: int) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for poly in segmentation:
        if len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts], 255)
    return mask


def mask_to_polys(mask: np.ndarray, min_pixels: int = 50) -> List[List[float]]:
    bin_mask = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if cv2.contourArea(c) < min_pixels:
            continue
        if len(c) < 3:
            continue
        flat = c.reshape(-1).astype(np.float32).tolist()
        out.append(flat)
    return out


def mask_to_bbox(mask: np.ndarray) -> Optional[List[float]]:
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]


# =====================================================================
# Pool wrapper -- lazy decode at sample time
# =====================================================================
class OccluderPool:
    def __init__(self, pool_path: str, level_filter: str = "whole"):
        with open(pool_path, "rb") as f:
            items = pickle.load(f)
        if level_filter == "whole":
            items = [o for o in items if o["cat_name"] == "whole"]
        elif level_filter == "part":
            items = [o for o in items if o["cat_name"] == "part"]
        elif level_filter != "both":
            raise ValueError(f"Unknown level_filter: {level_filter!r}")
        if not items:
            raise ValueError(f"Empty pool after level_filter={level_filter!r}")
        self._items = items
        self.level_filter = level_filter

    def __len__(self):
        return len(self._items)

    def sample(self, rng: np.random.Generator) -> Dict:
        idx = int(rng.integers(0, len(self._items)))
        o = self._items[idx]
        img = cv2.imdecode(np.frombuffer(o["jpeg"], np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(np.frombuffer(o["png"], np.uint8), cv2.IMREAD_GRAYSCALE)
        return {
            "img": img,
            "mask": mask,
            "cat_id": o["cat_id"],
            "cat_name": o["cat_name"],
            "src_image_id": o["src_image_id"],
            "src_ann_id": o["src_ann_id"],
        }


# =====================================================================
# Core augmenter
# =====================================================================
LEVEL_NAME = {1: "part", 2: "whole", 3: "fragment"}


def _new_info():
    return {
        "applied": False,
        "reason": "",
        "target_idx": None,
        "occluder_cat_name": None,
        "overlap_ratio": None,
        "new_x_vis_ratio": None,
        "new_x_level": None,
        "x_dropped": False,
    }


def occluder_paste(
    img: np.ndarray,
    instances: List[Dict],
    pool: OccluderPool,
    config: OccluderAugConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[Dict], Dict]:
    H, W = img.shape[:2]
    info = _new_info()

    if rng.random() > config.p_aug:
        info["reason"] = "skipped_by_p_aug"
        return img, instances, info

    candidates = []
    for i, inst in enumerate(instances):
        if inst["cat_id"] not in config.target_levels:
            continue
        x, y, w, h = inst["bbox"]
        if w * h < config.min_target_mask_pixels:
            continue
        candidates.append(i)
    if not candidates:
        info["reason"] = "no_target_candidates"
        return img, instances, info

    target_idx = int(rng.choice(candidates))
    target = instances[target_idx]
    target_mask = polys_to_mask(target["segmentation"], H, W)
    target_mask_area = int((target_mask > 127).sum())
    if target_mask_area < config.min_target_mask_pixels:
        info["reason"] = "target_mask_too_small"
        return img, instances, info

    occ = pool.sample(rng)
    occ_img, occ_mask = occ["img"], occ["mask"]
    occ_area = int((occ_mask > 127).sum())
    if occ_area == 0:
        info["reason"] = "occ_mask_empty"
        return img, instances, info
    info["occluder_cat_name"] = occ["cat_name"]

    size_ratio = float(rng.uniform(*config.size_ratio_range))
    scale = float(np.sqrt((target_mask_area * size_ratio) / occ_area))
    new_oh = max(8, int(round(occ_img.shape[0] * scale)))
    new_ow = max(8, int(round(occ_img.shape[1] * scale)))
    if new_oh >= H or new_ow >= W:
        info["reason"] = "occluder_too_large_after_scale"
        return img, instances, info

    occ_img_r = cv2.resize(occ_img, (new_ow, new_oh), interpolation=cv2.INTER_AREA)
    occ_mask_r = cv2.resize(occ_mask, (new_ow, new_oh), interpolation=cv2.INTER_NEAREST)

    ys, xs = np.where(target_mask > 127)
    if len(xs) == 0:
        info["reason"] = "target_mask_zero"
        return img, instances, info
    cx, cy = float(xs.mean()), float(ys.mean())

    tx, ty, tw, th = target["bbox"]
    jit_x = tw * config.center_jitter_frac
    jit_y = th * config.center_jitter_frac

    accepted = None
    for _ in range(config.max_position_attempts):
        dx = float(rng.uniform(-jit_x, jit_x))
        dy = float(rng.uniform(-jit_y, jit_y))
        px = int(round(cx + dx - new_ow / 2))
        py = int(round(cy + dy - new_oh / 2))
        px = max(0, min(W - new_ow, px))
        py = max(0, min(H - new_oh, py))

        roi_x = target_mask[py:py + new_oh, px:px + new_ow]
        overlap_pixels = int(((roi_x > 127) & (occ_mask_r > 127)).sum())
        overlap_ratio = overlap_pixels / max(1, target_mask_area)

        if config.overlap_ratio_range[0] <= overlap_ratio <= config.overlap_ratio_range[1]:
            accepted = (px, py, overlap_ratio)
            break

    if accepted is None:
        info["reason"] = "no_valid_position"
        return img, instances, info

    px, py, overlap_ratio = accepted
    info["overlap_ratio"] = overlap_ratio
    info["target_idx"] = target_idx

    occ_mask_full = np.zeros((H, W), dtype=np.uint8)
    occ_mask_full[py:py + new_oh, px:px + new_ow] = occ_mask_r
    occ_binary_full = occ_mask_full > 127

    new_target_mask = (((target_mask > 127) & ~occ_binary_full).astype(np.uint8) * 255)
    new_x_pixels = int((new_target_mask > 127).sum())

    new_x_inst: Optional[Dict] = None
    x_dropped = False

    if new_x_pixels < config.min_x_remaining_pixels:
        x_dropped = True
        info["new_x_level"] = "dropped_too_small"
    else:
        new_bbox = mask_to_bbox(new_target_mask)
        new_segs = mask_to_polys(new_target_mask, min_pixels=config.min_polygon_pixels)
        if new_bbox is None or not new_segs:
            x_dropped = True
            info["new_x_level"] = "dropped_no_polygon"
        else:
            new_bbox_area = new_bbox[2] * new_bbox[3]
            new_vis_ratio = new_x_pixels / max(1, new_bbox_area)
            info["new_x_vis_ratio"] = new_vis_ratio

            if new_vis_ratio > config.max_new_vis_ratio:
                info["reason"] = "x_still_too_whole"
                return img, instances, info

            if new_vis_ratio > 0.6:
                new_cat = 2
            elif new_vis_ratio > 0.25:
                new_cat = 1
            else:
                new_cat = 3
            info["new_x_level"] = LEVEL_NAME[new_cat]

            new_x_inst = dict(target)
            new_x_inst["bbox"] = new_bbox
            new_x_inst["segmentation"] = new_segs
            new_x_inst["cat_id"] = new_cat
            new_x_inst["aug_modified"] = True
            new_x_inst["aug_old_cat_id"] = target["cat_id"]

    info["x_dropped"] = x_dropped

    y_bbox = mask_to_bbox(occ_mask_full)
    y_segs = mask_to_polys(occ_mask_full, min_pixels=config.min_polygon_pixels)
    if y_bbox is None or not y_segs:
        info["reason"] = "y_polygon_invalid"
        return img, instances, info

    y_inst = {
        "bbox": y_bbox,
        "segmentation": y_segs,
        "cat_id": occ["cat_id"],
        "aug_added": True,
    }

    alpha = (occ_mask_r > 127).astype(np.float32)
    if config.feather_radius_px > 0:
        ksize = 2 * config.feather_radius_px + 1
        alpha = cv2.GaussianBlur(alpha, (ksize, ksize), 0)
    alpha = np.clip(alpha, 0.0, 1.0)

    img_out = img.copy()
    roi = img_out[py:py + new_oh, px:px + new_ow].astype(np.float32)
    occ_f = occ_img_r.astype(np.float32)
    blended = roi * (1.0 - alpha[..., None]) + occ_f * alpha[..., None]
    img_out[py:py + new_oh, px:px + new_ow] = np.clip(blended, 0, 255).astype(np.uint8)

    instances_out = list(instances)
    if x_dropped:
        instances_out.pop(target_idx)
    else:
        instances_out[target_idx] = new_x_inst
    instances_out.append(y_inst)

    info["applied"] = True
    return img_out, instances_out, info


# =====================================================================
# Day 3: Ultralytics adapter
# =====================================================================
class UltralyticsOccContext:
    """Adapter between ultralytics SegmentDataset labels and our augmenter.

    Lifecycle:
      - Constructed once in main process (typically when dataset.py is imported).
      - Pool is loaded eagerly so workers inherit it via Linux fork+COW.
      - Per-worker numpy RNG keyed by torch worker id for reproducibility.
    """

    def __init__(self, pool_path: str, p_aug: float = 0.3,
                 level_filter: str = "whole", base_seed: int = 42):
        self.pool = OccluderPool(pool_path, level_filter=level_filter)
        self.config = OccluderAugConfig(p_aug=p_aug, level_filter=level_filter)
        self.base_seed = int(base_seed)
        self._rng_per_worker: Dict[int, np.random.Generator] = {}

    def _get_rng(self) -> np.random.Generator:
        try:
            import torch
            wi = torch.utils.data.get_worker_info()
            wid = wi.id if wi is not None else -1
        except Exception:
            wid = -1
        if wid not in self._rng_per_worker:
            self._rng_per_worker[wid] = np.random.default_rng(
                self.base_seed + wid * 7919 + 1
            )
        return self._rng_per_worker[wid]

    def apply(self, label: Dict) -> Dict:
        """Apply paste augmentation to one ultralytics label dict.

        Expected fields BEFORE update_labels_info:
            img:      H x W x 3 BGR uint8
            cls:      (N, 1) ndarray
            bboxes:   (N, 4) ndarray, normalized xywh (cx, cy, w, h)
            segments: list of (m_i, 2) ndarrays, normalized 0..1
            normalized: True
            bbox_format: "xywh"

        Any failure or skip path returns label unmodified.
        """
        img = label.get("img")
        if img is None:
            return label
        bboxes_n = label.get("bboxes")
        segments_n = label.get("segments")
        cls = label.get("cls")
        if bboxes_n is None or segments_n is None or cls is None:
            return label
        if len(bboxes_n) == 0 or len(segments_n) == 0:
            return label
        # ultralytics may pass mismatched lengths in pathological caches
        if len(bboxes_n) != len(segments_n):
            return label

        H, W = img.shape[:2]

        # ---- ultralytics -> our format (recover level via vis_ratio) ----
        instances = []
        for i in range(len(bboxes_n)):
            cx_n, cy_n, w_n, h_n = (float(v) for v in bboxes_n[i])
            cx, cy, w, h = cx_n * W, cy_n * H, w_n * W, h_n * H
            bx, by = cx - w / 2.0, cy - h / 2.0

            seg_arr = segments_n[i]
            if seg_arr is None or seg_arr.size < 6:
                instances.append({
                    "bbox": [bx, by, w, h],
                    "segmentation": [],
                    "cat_id": 0,  # excluded as target
                })
                continue

            seg_abs = seg_arr.astype(np.float32).copy()
            seg_abs[:, 0] *= W
            seg_abs[:, 1] *= H

            try:
                poly_area = float(cv2.contourArea(seg_abs.reshape(-1, 1, 2)))
            except Exception:
                poly_area = 0.0
            bbox_area = max(1.0, w * h)
            vis_ratio = poly_area / bbox_area
            if vis_ratio > 0.6:
                cat_id = 2
            elif vis_ratio > 0.25:
                cat_id = 1
            else:
                cat_id = 3

            instances.append({
                "bbox": [bx, by, w, h],
                "segmentation": [seg_abs.flatten().tolist()],
                "cat_id": cat_id,
            })

        # ---- run paste ----
        rng = self._get_rng()
        try:
            img_aug, instances_aug, info = occluder_paste(
                img, instances, self.pool, self.config, rng
            )
        except Exception as e:
            print(f"[occluder_aug] paste raised: {e!r}", flush=True)
            return label

        if not info["applied"]:
            return label

        # ---- our format -> ultralytics ----
        new_bboxes = []
        new_segments = []
        new_cls = []
        cls_value = float(cls[0, 0]) if cls.size > 0 else 0.0

        for inst in instances_aug:
            bx, by, w, h = inst["bbox"]
            cx, cy = bx + w / 2.0, by + h / 2.0

            polys = inst["segmentation"]
            if not polys:
                continue
            if len(polys) == 1:
                arr = np.array(polys[0], dtype=np.float32).reshape(-1, 2)
            else:
                # multi-region: keep largest (FOD single-polygon convention)
                arr = max(
                    (np.array(p, dtype=np.float32).reshape(-1, 2) for p in polys),
                    key=lambda a: cv2.contourArea(a.reshape(-1, 1, 2)),
                )
            if arr.shape[0] < 3:
                continue
            arr = arr.copy()
            arr[:, 0] /= W
            arr[:, 1] /= H

            new_bboxes.append([cx / W, cy / H, w / W, h / H])
            new_segments.append(arr)
            new_cls.append([cls_value])

        if not new_bboxes:
            return label

        label["img"] = img_aug
        label["bboxes"] = np.asarray(new_bboxes, dtype=np.float32)
        label["segments"] = new_segments
        label["cls"] = np.asarray(new_cls, dtype=np.float32)
        return label


# =====================================================================
# Day 2 demo helpers
# =====================================================================
_LEVEL_COLOR = {
    2: (90, 200, 90),
    1: (90, 200, 230),
    3: (90, 90, 230),
}


def draw_overlay(img: np.ndarray, instances: List[Dict], alpha: float = 0.4) -> np.ndarray:
    H, W = img.shape[:2]
    out = img.copy()
    overlay = np.zeros_like(out)
    for inst in instances:
        mask = polys_to_mask(inst["segmentation"], H, W)
        if (mask > 127).sum() == 0:
            continue
        color = _LEVEL_COLOR.get(inst["cat_id"], (200, 200, 200))
        overlay[mask > 127] = color
    out = cv2.addWeighted(out, 1.0, overlay, alpha, 0)
    for inst in instances:
        x, y, w, h = inst["bbox"]
        x, y, w, h = int(x), int(y), int(w), int(h)
        color = _LEVEL_COLOR.get(inst["cat_id"], (200, 200, 200))
        thickness = 3 if (inst.get("aug_added") or inst.get("aug_modified")) else 1
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        tag = LEVEL_NAME.get(inst["cat_id"], "?")[0].upper()
        if inst.get("aug_added"):
            tag = f"NEW-{tag}"
        elif inst.get("aug_modified"):
            old = LEVEL_NAME.get(inst.get("aug_old_cat_id"), "?")[0].upper()
            tag = f"MOD-{old}->{tag}"
        cv2.putText(out, tag, (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def _shrink(img: np.ndarray, max_w: int = 960) -> np.ndarray:
    if img.shape[1] <= max_w:
        return img
    scale = max_w / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def save_demo_panel(img_orig, img_aug, instances_orig, instances_aug, info, out_path: str):
    left = draw_overlay(img_orig, instances_orig)
    right = draw_overlay(img_aug, instances_aug)
    left, right = _shrink(left), _shrink(right)
    H = max(left.shape[0], right.shape[0])
    W = left.shape[1] + right.shape[1]
    cap_h = 36
    canvas = np.full((H + cap_h, W, 3), 30, dtype=np.uint8)
    canvas[cap_h:cap_h + left.shape[0], :left.shape[1]] = left
    canvas[cap_h:cap_h + right.shape[0], left.shape[1]:] = right
    if info["applied"]:
        cap = (f"OK | overlap={info['overlap_ratio']:.2f}"
               f" | new_X_vis={info['new_x_vis_ratio']:.2f}" if info["new_x_vis_ratio"] is not None
               else f"OK | overlap={info['overlap_ratio']:.2f}")
        cap += f" | new_X={info['new_x_level']} | occ_src={info['occluder_cat_name']}"
        cap_color = (200, 255, 200)
    else:
        cap = f"SKIP | reason={info['reason']}"
        cap_color = (180, 180, 220)
    cv2.putText(canvas, cap, (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, cap_color, 1, cv2.LINE_AA)
    cv2.imwrite(out_path, canvas)


def run_demo(coco_json_path, img_dir, pool_path, out_dir,
             n_images=50, p_force=1.0, level_filter="whole", seed=42):
    print(f"Loading {coco_json_path}")
    with open(coco_json_path) as f:
        coco = json.load(f)
    img_id_to_info = {im["id"]: im for im in coco["images"]}
    anns_by_img: Dict[int, list] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    print(f"Loading pool from {pool_path}  (level_filter={level_filter})")
    pool = OccluderPool(pool_path, level_filter=level_filter)
    print(f"Pool size: {len(pool)}")
    cfg = OccluderAugConfig(p_aug=p_force, level_filter=level_filter)
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    eligible = [
        img_id for img_id, anns in anns_by_img.items()
        if any(a["category_id"] in cfg.target_levels for a in anns)
    ]
    sample_ids = rng.choice(eligible, size=min(n_images, len(eligible)), replace=False)
    n_applied = 0
    skip_reasons = Counter()
    new_levels = Counter()
    occluder_srcs = Counter()
    t0 = time.time()
    for i, img_id in enumerate(sample_ids):
        info_im = img_id_to_info[int(img_id)]
        path = os.path.join(img_dir, info_im["file_name"])
        img = cv2.imread(path)
        if img is None:
            continue
        instances = []
        for ann in anns_by_img[int(img_id)]:
            instances.append({
                "bbox": list(ann["bbox"]),
                "segmentation": ann["segmentation"],
                "cat_id": ann["category_id"],
                "ann_id": ann["id"],
            })
        img_aug, instances_aug, info = occluder_paste(img, instances, pool, cfg, rng)
        save_demo_panel(img, img_aug, instances, instances_aug, info,
                        os.path.join(out_dir, f"{i:03d}_img{int(img_id)}.jpg"))
        if info["applied"]:
            n_applied += 1
            new_levels[info["new_x_level"]] += 1
            occluder_srcs[info["occluder_cat_name"]] += 1
        else:
            skip_reasons[info["reason"]] += 1
    dt = time.time() - t0
    print(f"\nApplied: {n_applied}/{len(sample_ids)} ({n_applied/len(sample_ids):.0%})")
    if skip_reasons:
        print("Skip reasons:")
        for k, v in skip_reasons.most_common():
            print(f"  {k:30s} {v}")
    if new_levels:
        print("New X level distribution:")
        for k, v in new_levels.most_common():
            print(f"  {k:30s} {v}")
    print(f"Wall time: {dt:.1f}s ({dt/len(sample_ids)*1000:.0f} ms/sample)")


if __name__ == "__main__":
    COCO_JSON = r"D:\cv_agriculture\data\FOD\data\annotations_split\instances_train.json"
    IMG_DIR   = r"D:\cv_agriculture\data\FOD\data\images\train"
    POOL_PATH = r"D:\cv_agriculture\data\FOD\occluder_pool.pkl"
    OUT_DIR   = r"D:\cv_agriculture\data\FOD\aug_sanity"
    run_demo(COCO_JSON, IMG_DIR, POOL_PATH, OUT_DIR,
             n_images=50, p_force=1.0, level_filter="whole", seed=42)