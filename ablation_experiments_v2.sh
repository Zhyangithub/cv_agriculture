#!/bin/bash
# ablation_experiments_v2.sh
# 消融实验完整命令 — loss.py v2
# 实验 A 已有 baseline 结果，直接跑 B_v2 / C_v2 / D_v2
#
# 用法：
#   chmod +x ablation_experiments_v2.sh
#   ./ablation_experiments_v2.sh B_v2    # 单独跑某组
#   ./ablation_experiments_v2.sh all     # 顺序跑全部（一台机器）
#
# AutoDL 并行推荐：
#   服务器 1 → B_v2 (sep_only)
#   服务器 2 → C_v2 (occ_only)
#   等 B/C 完成后 → 服务器任意 → D_v2 (both)

set -e

# ─── 公共配置 ─────────────────────────────────────────────────────────────
DATA="FOD.yaml"          # 修改为你的数据集 yaml 路径
MODEL="yolov8n-seg.yaml"  # 或 yolov8s-seg.yaml
EPOCHS=100
IMGSZ=640
BATCH=16
WORKERS=8
DEVICE=0
PROJECT="runs/ablation_v2"

LOSS_PY="/root/miniconda3/lib/python3.8/site-packages/ultralytics/utils/loss.py"
TRAIN_PY="/root/miniconda3/lib/python3.8/site-packages/ultralytics/utils/train.py"
SET_CFG="python3 set_loss_config.py --loss-py $LOSS_PY"

echo "=========================================="
echo "  loss.py   : $LOSS_PY"
echo "  train.py  : $TRAIN_PY"
echo "=========================================="

# ─── 实验函数 ──────────────────────────────────────────────────────────────

run_B_v2() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  实验 B_v2: sep_only (Repulsion-style v2)"
    echo "  sep_lambda=0.5, IoG+GT-gating+SmoothLn"
    echo "  occ_weighting=False"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    $SET_CFG --preset B_sep_only
    nohup yolo segment train \
        data=$DATA model=$MODEL \
        epochs=$EPOCHS imgsz=$IMGSZ batch=$BATCH \
        workers=$WORKERS device=$DEVICE \
        project=$PROJECT name=B_sep_only_v2 \
        > logs/B_sep_only_v2.log 2>&1 &
    echo "✅ B_v2 已后台启动，PID=$!, 日志: logs/B_sep_only_v2.log"
}

run_C_v2() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  实验 C_v2: occ_only (连续权重 v2)"
    echo "  w(r)=1+3*(1-r)^2, 上限 4.0×"
    echo "  sep_lambda=0"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    $SET_CFG --preset C_occ_only
    nohup yolo segment train \
        data=$DATA model=$MODEL \
        epochs=$EPOCHS imgsz=$IMGSZ batch=$BATCH \
        workers=$WORKERS device=$DEVICE \
        project=$PROJECT name=C_occ_only_v2 \
        > logs/C_occ_only_v2.log 2>&1 &
    echo "✅ C_v2 已后台启动，PID=$!, 日志: logs/C_occ_only_v2.log"
}

run_D_v2() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  实验 D_v2: both (sep_v2 + occ_v2)"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    $SET_CFG --preset D_both
    nohup yolo segment train \
        data=$DATA model=$MODEL \
        epochs=$EPOCHS imgsz=$IMGSZ batch=$BATCH \
        workers=$WORKERS device=$DEVICE \
        project=$PROJECT name=D_both_v2 \
        > logs/D_both_v2.log 2>&1 &
    echo "✅ D_v2 已后台启动，PID=$!, 日志: logs/D_both_v2.log"
}

run_hyperparams() {
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  超参数搜索（D 最优配置确认后运行）"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    # sep_sigma sweep
    for sigma in 0.3 0.5 0.7; do
        $SET_CFG --preset D_both --set sep_sigma=$sigma
        yolo segment train \
            data=$DATA model=$MODEL epochs=50 imgsz=$IMGSZ batch=$BATCH \
            workers=$WORKERS device=$DEVICE \
            project=$PROJECT name=hp_sigma_${sigma} \
            > logs/hp_sigma_${sigma}.log 2>&1
        echo "  sigma=$sigma 完成"
    done

    # occ_alpha sweep
    for alpha in 2.0 3.0 5.0; do
        $SET_CFG --preset D_both --set occ_alpha=$alpha
        yolo segment train \
            data=$DATA model=$MODEL epochs=50 imgsz=$IMGSZ batch=$BATCH \
            workers=$WORKERS device=$DEVICE \
            project=$PROJECT name=hp_alpha_${alpha} \
            > logs/hp_alpha_${alpha}.log 2>&1
        echo "  occ_alpha=$alpha 完成"
    done
}

# ─── 入口 ─────────────────────────────────────────────────────────────────

mkdir -p logs

case "${1:-help}" in
    B_v2)   run_B_v2 ;;
    C_v2)   run_C_v2 ;;
    D_v2)   run_D_v2 ;;
    hp)     run_hyperparams ;;
    all)
        run_B_v2
        run_C_v2
        echo ""
        echo "⏳ 等待 B_v2 和 C_v2 完成后手动运行 D_v2..."
        echo "   命令: ./ablation_experiments_v2.sh D_v2"
        ;;
    *)
        echo ""
        echo "用法: $0 {B_v2|C_v2|D_v2|all|hp}"
        echo ""
        echo "  B_v2  — Separation Loss v2 独立实验（服务器1）"
        echo "  C_v2  — 连续遮挡加权 v2 独立实验（服务器2）"
        echo "  D_v2  — 两者联合（B/C 完成后）"
        echo "  all   — 并行启动 B_v2 + C_v2"
        echo "  hp    — 超参数搜索（D 确认有效后）"
        ;;
esac
