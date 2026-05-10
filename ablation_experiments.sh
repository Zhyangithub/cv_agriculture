#!/bin/bash
# =============================================================================
#  Loss 消融实验 + 超参数搜索 — 完整脚本
#  按你计划中的步骤 ⑤ 和 ⑥ 执行
# =============================================================================
#
#  实验逻辑：
#    - 消融实验 4 组：baseline → +sep → +occ_weight → +both
#    - 每组确认贡献后，对最优配置做超参数搜索
#    - 所有实验均 100 epochs，与 baseline 设置完全一致
#
#  如何控制开关：
#    在 loss.py 的 v8SegmentationLoss.__init__ 中修改：
#      self.sep_lambda = 0.1        # 设为 0 → 关闭 sep_loss
#      self.occ_weighting_enabled = True  # 设为 False → 关闭遮挡加权
#
# =============================================================================


# =============================================
#  第一阶段：消融实验（4 组）
# =============================================

# --- 实验 A: Baseline（原始 YOLOv8，两个改进都关闭）---
# 修改 loss.py:
#   self.sep_lambda = 0        ← 关闭 sep loss
#   self.occ_weighting_enabled = False   ← 关闭遮挡加权
#
# 注意：如果你已有 baseline 结果（100 epochs），可以直接用，不需要重跑
#
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_ablation \
    name=A_baseline \
    seed=42 \
    deterministic=True


# --- 实验 B: Baseline + Instance Separation Loss（只开 sep）---
# 修改 loss.py:
#   self.sep_lambda = 0.1      ← 开启 sep loss
#   self.occ_weighting_enabled = False   ← 关闭遮挡加权
#
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_ablation \
    name=B_sep_only \
    seed=42 \
    deterministic=True


# --- 实验 C: Baseline + 遮挡动态加权（只开 occ_weight）---
# 修改 loss.py:
#   self.sep_lambda = 0        ← 关闭 sep loss
#   self.occ_weighting_enabled = True   ← 开启遮挡加权
#
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_ablation \
    name=C_occ_weight_only \
    seed=42 \
    deterministic=True


# --- 实验 D: Baseline + Sep Loss + 遮挡加权（两个都开）---
# 修改 loss.py:
#   self.sep_lambda = 0.1      ← 开启 sep loss
#   self.occ_weighting_enabled = True   ← 开启遮挡加权
#
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_ablation \
    name=D_sep_and_occ \
    seed=42 \
    deterministic=True


# =============================================
#  第二阶段：超参数搜索（在最优组合上微调）
# =============================================
#
#  用小规模搜索（不需要 grid search，手动跑 3-5 组就够）
#  确定最优的 λ1(sep_lambda)、τ(sep_tau)、遮挡权重比
#  记录所有实验结果，选最好的一组作为最终配置
#
#  注意：下面每组实验都需要手动修改 loss.py 中的对应参数后再运行
#

# --- 搜索 1: sep_lambda ---
# 固定 occ_weighting_enabled=True, sep_tau=0.3
# 分别跑 sep_lambda = 0.05, 0.1, 0.2

# sep_lambda=0.05
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_hypersearch \
    name=sep_lambda_005 \
    seed=42 \
    deterministic=True

# sep_lambda=0.1  (就是实验 D，可以直接用)

# sep_lambda=0.2
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_hypersearch \
    name=sep_lambda_02 \
    seed=42 \
    deterministic=True


# --- 搜索 2: sep_tau ---
# 固定最优 sep_lambda, occ_weighting_enabled=True
# 分别跑 sep_tau = 0.2, 0.3, 0.4

# sep_tau=0.2
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_hypersearch \
    name=sep_tau_02 \
    seed=42 \
    deterministic=True

# sep_tau=0.3  (已有结果)

# sep_tau=0.4
yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_hypersearch \
    name=sep_tau_04 \
    seed=42 \
    deterministic=True


# --- 搜索 3: 遮挡权重比 ---
# 固定最优 sep_lambda 和 sep_tau
# 分别跑不同的 whole/part/fragment 权重组合

# 组合 1: 1.0 / 1.5 / 2.0（默认）→ 已有结果
# 组合 2: 1.0 / 2.0 / 3.0（更激进）
# 组合 3: 1.0 / 1.0 / 2.0（只加重 fragment）

yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_hypersearch \
    name=occ_weight_1_2_3 \
    seed=42 \
    deterministic=True

yolo segment train \
    model=yolov8n-seg.pt \
    data=fod.yaml \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    device=0 \
    lr0=0.01 \
    lrf=0.01 \
    close_mosaic=10 \
    overlap_mask=True \
    project=FOD_hypersearch \
    name=occ_weight_1_1_2 \
    seed=42 \
    deterministic=True


# =============================================
#  评估：每个实验都用相同的评估脚本
# =============================================
#
#  每个实验跑完后：
#
#  yolo segment val \
#      model=FOD_ablation/<实验名>/weights/best.pt \
#      data=fod.yaml \
#      split=test \
#      imgsz=640 \
#      device=0
#
#  然后用你 baseline 阶段的分遮挡等级评估脚本（pycocotools）
#  分别评估 whole / part / fragment 的 AP
#


# =============================================
#  预期消融实验结果表格（论文 Table X）
# =============================================
#
#  | Config         | Sep Loss | Occ Weight | All AP@0.5 | Whole AP@0.5 | Part AP@0.5 | Fragment AP@0.5 | Count MAE |
#  |----------------|----------|------------|------------|--------------|-------------|-----------------|-----------|
#  | A: Baseline    |    ✗     |     ✗      |   0.8268   |    0.9575    |   0.9281    |     0.3499      |   0.943   |
#  | B: +Sep        |    ✓     |     ✗      |     ?      |      ?       |     ?       |       ?         |     ?     |
#  | C: +OccW       |    ✗     |     ✓      |     ?      |      ?       |     ?       |       ?         |     ?     |
#  | D: +Sep+OccW   |    ✓     |     ✓      |     ?      |      ?       |     ?       |       ?         |     ?     |
#
#  预期趋势：
#    - B 应该在 fragment AP 和 count MAE 上改善（减少 mask 粘连）
#    - C 应该在 fragment AP 上有最大改善（加权学习困难样本）
#    - D 应该是整体最优（两个改进互补）
#    - 如果 B 或 C 反而降低了 whole/part，说明权重需要调整
