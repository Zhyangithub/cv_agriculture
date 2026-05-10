"""
诊断并修复 sep_loss 不显示的问题
用法: python fix_sep_loss.py

自动完成：
1. 定位 ultralytics 安装路径
2. 检查 loss.py 和 train.py 的当前内容
3. 清除 __pycache__
4. 替换文件（如果需要）
5. 验证修复结果
"""

import os
import sys
import shutil
import importlib


def main():
    # === 第 1 步：定位 ultralytics ===
    try:
        import ultralytics
        ultra_root = os.path.dirname(ultralytics.__file__)
    except ImportError:
        print("❌ ultralytics 未安装！先运行: pip install ultralytics")
        return

    loss_path = os.path.join(ultra_root, "utils", "loss.py")
    train_path = os.path.join(ultra_root, "models", "yolo", "segment", "train.py")

    print(f"ultralytics 路径: {ultra_root}")
    print(f"ultralytics 版本: {ultralytics.__version__}")
    print(f"loss.py 路径:  {loss_path}")
    print(f"train.py 路径: {train_path}")

    # === 第 2 步：诊断当前状态 ===
    print("\n" + "=" * 60)
    print("诊断当前文件内容")
    print("=" * 60)

    # 检查 loss.py
    with open(loss_path, "r", encoding="utf-8") as f:
        loss_content = f.read()

    checks = {
        "sep_lambda":               "self.sep_lambda" in loss_content,
        "sep_tau":                   "self.sep_tau" in loss_content,
        "instance_separation_loss":  "def instance_separation_loss" in loss_content,
        "occ_weighting_enabled":     "self.occ_weighting_enabled" in loss_content,
        "loss tensor 6维":           "torch.zeros(6" in loss_content,
        "loss[5] (sep)":             "loss[5]" in loss_content,
        "pred_masks_collector":      "pred_masks_collector" in loss_content,
    }

    print("\nloss.py 检查:")
    all_ok = True
    for name, ok in checks.items():
        status = "✅" if ok else "❌ 缺失"
        print(f"  {status}  {name}")
        if not ok:
            all_ok = False

    # 检查 train.py
    with open(train_path, "r", encoding="utf-8") as f:
        train_content = f.read()

    has_sep_loss_name = "sep_loss" in train_content
    print(f"\ntrain.py 检查:")
    print(f"  {'✅' if has_sep_loss_name else '❌ 缺失'}  loss_names 包含 sep_loss")

    # 显示当前 loss_names 行
    for line in train_content.split("\n"):
        if "loss_names" in line and "=" in line:
            print(f"  当前 loss_names: {line.strip()}")

    if all_ok and has_sep_loss_name:
        print("\n文件内容正确！问题可能是 __pycache__。")
    else:
        print("\n❌ 文件内容不正确，需要替换！")
        print("   请确保 loss.py 和 train.py 在当前目录下，然后重新运行此脚本。")

    # === 第 3 步：清除 __pycache__ ===
    print("\n" + "=" * 60)
    print("清除 __pycache__")
    print("=" * 60)

    cleared = 0
    for root, dirs, files in os.walk(ultra_root):
        for d in dirs:
            if d == "__pycache__":
                cache_path = os.path.join(root, d)
                shutil.rmtree(cache_path)
                cleared += 1
                print(f"  已删除: {cache_path}")

    if cleared == 0:
        print("  没有找到 __pycache__ 目录")
    else:
        print(f"  共清除 {cleared} 个 __pycache__ 目录")

    # === 第 4 步：替换文件（如果当前目录有新版本）===
    print("\n" + "=" * 60)
    print("替换文件")
    print("=" * 60)

    script_dir = os.path.dirname(os.path.abspath(__file__))

    local_loss = os.path.join(script_dir, "loss.py")
    local_train = os.path.join(script_dir, "train.py")

    if os.path.exists(local_loss):
        # 备份
        bak = loss_path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(loss_path, bak)
            print(f"  备份: {bak}")
        shutil.copy2(local_loss, loss_path)
        print(f"  ✅ 已替换 loss.py")
    else:
        print(f"  ⚠️  当前目录没有 loss.py，跳过替换")
        print(f"     (请把 loss.py 放到 {script_dir})")

    if os.path.exists(local_train):
        bak = train_path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(train_path, bak)
            print(f"  备份: {bak}")
        shutil.copy2(local_train, train_path)
        print(f"  ✅ 已替换 train.py")
    else:
        print(f"  ⚠️  当前目录没有 train.py，跳过替换")
        print(f"     (请把 train.py 放到 {script_dir})")

    # === 第 5 步：验证 ===
    print("\n" + "=" * 60)
    print("最终验证")
    print("=" * 60)

    # 重新读取文件
    with open(loss_path, "r", encoding="utf-8") as f:
        loss_content = f.read()
    with open(train_path, "r", encoding="utf-8") as f:
        train_content = f.read()

    final_checks = [
        ("loss.py: sep_lambda",            "self.sep_lambda" in loss_content),
        ("loss.py: loss tensor 6维",       "torch.zeros(6" in loss_content),
        ("loss.py: loss[5]",               "loss[5]" in loss_content),
        ("loss.py: instance_separation_loss", "def instance_separation_loss" in loss_content),
        ("loss.py: occ_weighting_enabled", "self.occ_weighting_enabled" in loss_content),
        ("train.py: sep_loss in names",    "sep_loss" in train_content),
    ]

    all_pass = True
    for name, ok in final_checks:
        status = "✅" if ok else "❌"
        print(f"  {status}  {name}")
        if not ok:
            all_pass = False

    # 统计 loss_names 数量
    for line in train_content.split("\n"):
        if "loss_names" in line and "=" in line:
            count = line.count(",") + 1
            print(f"\n  loss_names 数量: {count} 个")
            print(f"  内容: {line.strip()}")

    if all_pass:
        print("\n✅ 所有检查通过！现在重新跑训练，sep_loss 应该会出现。")
        print("\n运行命令:")
        print("  yolo segment train model=yolov8n-seg.pt data=fod.yaml epochs=5 imgsz=640 batch=16 device=0 project=FOD_sep name=verify_sep_loss seed=42")
    else:
        print("\n❌ 仍有问题，请检查上面的错误项。")


if __name__ == "__main__":
    main()
