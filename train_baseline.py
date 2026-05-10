"""
train_baseline.py
在 FOD 数据集上训练 YOLOv8n-seg 和 YOLOv8s-seg baseline

用法:
    python train_baseline.py --model n   # 训练 yolov8n-seg
    python train_baseline.py --model s   # 训练 yolov8s-seg
    python train_baseline.py --model all # 顺序训练两个（n 先跑，s 后跑）
"""
import argparse
import time
from pathlib import Path
from ultralytics import YOLO

# ── 路径配置 ────────────────────────────────────────────────
DATA_YAML  = "D:/cv_agriculture/fod.yaml"
OUTPUT_DIR = Path("D:/cv_agriculture/outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── 超参数 ──────────────────────────────────────────────────
TRAIN_CFG = dict(
    data    = DATA_YAML,
    epochs  = 100,
    batch   = 16,
    imgsz   = 640,
    device  = 0,          # RTX 4090
    workers = 8,
    # 复现性
    seed    = 42,
    deterministic = True,
    # 日志
    plots   = True,
    save    = True,
    save_period = 10,     # 每 10 epoch 存一次 checkpoint
    # 不改动网络结构，所有改动在 loss.py / ops.py
    # 这里是干净 baseline，不加任何自定义 loss
)


def train_one(model_size: str):
    """训练单个 model_size ('n' or 's')"""
    weights   = f"yolov8{model_size}-seg.pt"
    proj_name = f"baseline_yolov8{model_size}seg"
    print(f"\n{'='*60}")
    print(f"  Training: YOLOv8{model_size}-seg  |  epochs={TRAIN_CFG['epochs']}")
    print(f"{'='*60}\n")

    model = YOLO(weights)   # 自动下载预训练权重

    t0 = time.time()
    results = model.train(
        **TRAIN_CFG,
        name    = proj_name,
        project = str(OUTPUT_DIR / "runs"),
    )
    elapsed = (time.time() - t0) / 3600
    print(f"\n⏱  Training time: {elapsed:.2f} h")

    # 保存最终 mAP 到 txt（方便后续汇总）
    log_path = OUTPUT_DIR / f"train_summary_{proj_name}.txt"
    with open(log_path, "w") as f:
        f.write(f"model: yolov8{model_size}-seg\n")
        f.write(f"epochs: {TRAIN_CFG['epochs']}\n")
        f.write(f"training_time_h: {elapsed:.2f}\n")
        # results.results_dict 含最终 epoch 指标
        if hasattr(results, "results_dict"):
            for k, v in results.results_dict.items():
                f.write(f"{k}: {v}\n")
    print(f"  Summary saved → {log_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="n", choices=["n", "s", "all"],
                        help="which model size to train")
    args = parser.parse_args()

    sizes = ["n", "s"] if args.model == "all" else [args.model]
    for size in sizes:
        train_one(size)

    print("\n✅ Baseline training complete.")
    print("   Next: run evaluate_baseline.py to get per-occlusion-level results")


if __name__ == "__main__":
    main()
