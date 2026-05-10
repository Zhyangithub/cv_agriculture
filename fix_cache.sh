#!/bin/bash
# === 修复 sep_loss 不显示的问题 ===

# 第 1 步：找到 ultralytics 包路径
ULTRA_ROOT=$(python -c "import ultralytics, os; print(os.path.dirname(ultralytics.__file__))")
echo "ultralytics 路径: $ULTRA_ROOT"

# 第 2 步：清除所有 __pycache__（这是最可能的原因）
echo ""
echo "清除 __pycache__ ..."
find "$ULTRA_ROOT" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
echo "清除完成"

# 第 3 步：重新替换文件（确保用你下载的最新版本）
echo ""
echo "替换 loss.py ..."
cp loss.py "$ULTRA_ROOT/utils/loss.py"
echo "替换 train.py ..."
cp train.py "$ULTRA_ROOT/models/yolo/segment/train.py"

# 第 4 步：验证替换成功
echo ""
echo "=== 验证 loss.py 中的 sep_loss ==="
grep -n "sep_lambda\|sep_tau\|loss\[5\]\|instance_separation_loss\|occ_weight" "$ULTRA_ROOT/utils/loss.py" | head -10
echo ""
echo "=== 验证 train.py 中的 loss_names ==="
grep "loss_names" "$ULTRA_ROOT/models/yolo/segment/train.py"

echo ""
echo "如果上面显示了 sep_lambda、loss[5]、sep_loss，说明替换成功。"
echo "现在重新运行 sanity check 即可看到 sep_loss 列。"
