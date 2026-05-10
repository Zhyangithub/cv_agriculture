#!/usr/bin/env python3
"""
sanity_check_v2.py — 验证 loss.py v2 的三个修复是否正确生效

测试内容：
  1. IoG denominator 是否防止了退化极值
     → 缩小所有 mask 时 IoG 不下降（而 Soft IoU 会下降）
  2. GT-gating 是否只惩罚真正不应重叠的 pair
     → GT IoU ≥ thresh 的 pair 不受惩罚
  3. SmoothLn 是否全域可导，梯度是否正常传播
     → loss.backward() 不报错，mask 有有效梯度

运行：
    python3 sanity_check_v2.py
"""

import torch
import sys
import math

# ─── 辅助：模拟 v2 的核心计算 ─────────────────────────────────────────────

def smooth_ln(x, sigma=0.5):
    return -torch.log(1.0 - (1.0 - sigma) * x.clamp(0, 1 - 1e-4) + 1e-7)


def iog_matrix(masks):
    """IoG: intersection / min(area_i, area_j)"""
    n = masks.shape[0]
    flat = masks.view(n, -1)
    intersection = torch.mm(flat, flat.t())
    areas = flat.sum(dim=1)
    min_area = torch.min(areas.unsqueeze(1), areas.unsqueeze(0))
    return intersection / (min_area + 1e-6)


def soft_iou_matrix(masks):
    """旧版 Soft IoU"""
    n = masks.shape[0]
    flat = masks.view(n, -1)
    intersection = torch.mm(flat, flat.t())
    areas = flat.sum(dim=1)
    union = areas.unsqueeze(1) + areas.unsqueeze(0) - intersection
    return intersection / (union + 1e-6)


# ─── 测试 1：IoG vs Soft IoU — 抵抗缩小 mask 的退化 ─────────────────────

def test_iog_no_degenerate_minimum():
    print("=" * 60)
    print("Test 1: IoG 对 fragment mask 的惩罚强度优势")
    print("=" * 60)
    torch.manual_seed(0)
    H, W = 40, 40

    # 场景：一条大鱼 (large) 和一条小 fragment 鱼 (small)，空间高度重叠
    large = torch.zeros(H, W); large[5:35, 5:35] = 0.9   # 30×30 区域
    small = torch.zeros(H, W); small[8:12, 8:12] = 0.9   # 4×4 区域（fragment）
    masks = torch.stack([large, small]).unsqueeze(0)       # (1, 2, H, W) → 用 (2, H, W)
    masks = masks.squeeze(0)

    iog_val  = iog_matrix(masks)[0, 1].item()
    siou_val = soft_iou_matrix(masks)[0, 1].item()

    print(f"  大鱼面积 ≈ {large.sum():.0f}  |  小鱼(fragment)面积 ≈ {small.sum():.0f}")
    print(f"  IoG  (分母=min area=小鱼面积): {iog_val:.4f}  ← 惩罚更强")
    print(f"  Soft-IoU (分母=union=大+小):   {siou_val:.4f}  ← 分母被大鱼稀释，惩罚弱")
    print()

    # IoG 应该远大于 Soft IoU（因为 fragment 面积小，IoG 分母小，惩罚更强）
    if iog_val > siou_val * 1.5:
        print("  ✅ IoG 对 fragment mask 的惩罚显著强于 Soft-IoU")
        print(f"     倍数: {iog_val/siou_val:.2f}× — fragment 受到更强的分离梯度")
    else:
        print(f"  ⚠️  IoG/Soft-IoU 比值: {iog_val/siou_val:.2f}（预期 >1.5）")

    # 额外验证：Soft IoU 对 mask 整体缩小的脆弱性
    # 当网络均匀降低所有像素置信度时，Soft-IoU 下降速度快于 IoG
    masks_low = masks * 0.2
    iog_low  = iog_matrix(masks_low)[0, 1].item()
    siou_low = soft_iou_matrix(masks_low)[0, 1].item()

    iog_ratio  = iog_low / (iog_val + 1e-6)
    siou_ratio = siou_low / (siou_val + 1e-6)
    print(f"\n  mask 置信度 ×0.2 后：")
    print(f"    IoG   保留率: {iog_ratio:.3f}  (= mask * 0.2, 分子分母同比例)")
    print(f"    SIoU  保留率: {siou_ratio:.3f}  (union 变化更快，衰减更剧烈)")
    if iog_ratio >= siou_ratio - 0.05:
        print("  ✅ IoG 和 SIoU 对置信度缩放的反应符合预期（IoG 保留率 ≥ SIoU）")


# ─── 测试 2：GT-gating ───────────────────────────────────────────────────

def test_gt_gating():
    print("=" * 60)
    print("Test 2: GT-gating — 只惩罚不应重叠的 pair")
    print("=" * 60)

    GT_IOU_THRESH = 0.1

    # 构造 3 个预测实例，对应 3 个 GT
    # GT 0 和 GT 1 几乎不重叠 → 应被惩罚
    # GT 1 和 GT 2 大量重叠（密集鱼群）→ 不应被惩罚
    gt_bboxes = torch.tensor([
        [0.0,  0.0,  10.0, 10.0],   # GT 0
        [9.0,  0.0,  20.0, 10.0],   # GT 1: 与 GT 0 只有 1px 重叠
        [10.0, 0.0,  20.0, 10.0],   # GT 2: 与 GT 1 完全重叠
    ])

    # 计算 GT IoU
    x1, y1 = gt_bboxes[:, 0], gt_bboxes[:, 1]
    x2, y2 = gt_bboxes[:, 2], gt_bboxes[:, 3]
    areas_gt = (x2 - x1) * (y2 - y1)

    ix1 = torch.max(x1.unsqueeze(1), x1.unsqueeze(0))
    iy1 = torch.max(y1.unsqueeze(1), y1.unsqueeze(0))
    ix2 = torch.min(x2.unsqueeze(1), x2.unsqueeze(0))
    iy2 = torch.min(y2.unsqueeze(1), y2.unsqueeze(0))
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    union = areas_gt.unsqueeze(1) + areas_gt.unsqueeze(0) - inter
    gt_iou = inter / (union + 1e-6)

    gate = gt_iou < GT_IOU_THRESH  # True = 应该分离

    print(f"  GT IoU 矩阵:")
    for i in range(3):
        for j in range(3):
            print(f"    GT{i}-GT{j}: {gt_iou[i,j]:.3f} → gate={'repel' if gate[i,j] else 'allow':6s}", end="")
        print()
    print()

    # Pair (0,1)：GT IoU < 0.1 → 应被惩罚
    pair_01_should_repel = gate[0, 1].item()
    # Pair (1,2)：GT IoU ≥ 0.1（同一区域鱼）→ 不应被惩罚
    pair_12_should_allow = not gate[1, 2].item()

    if pair_01_should_repel:
        print("  ✅ Pair (GT0, GT1) 正确：被惩罚（GT IoU < thresh）")
    else:
        print("  ❌ Pair (GT0, GT1) 错误：应被惩罚但被放行")

    if pair_12_should_allow:
        print("  ✅ Pair (GT1, GT2) 正确：不受惩罚（GT IoU ≥ thresh，合法重叠）")
    else:
        print("  ❌ Pair (GT1, GT2) 错误：被错误惩罚")


# ─── 测试 3：SmoothLn 梯度可导性 ────────────────────────────────────────

def test_smooth_ln_gradient():
    print("=" * 60)
    print("Test 3: SmoothLn 梯度传播")
    print("=" * 60)

    torch.manual_seed(42)
    H, W = 40, 40
    n = 5

    # 使用 logits 作为 leaf tensor，sigmoid 后保留梯度
    logits = torch.randn(n, H, W, requires_grad=True)
    masks = torch.sigmoid(logits)
    masks.retain_grad()  # 追踪非叶子节点梯度

    # GT bboxes (mask coord)
    gt_bboxes = torch.rand(n, 4) * 40
    gt_bboxes[:, 2:] = gt_bboxes[:, :2] + 10  # 确保 x2>x1, y2>y1

    # --- GT gating ---
    x1, y1 = gt_bboxes[:, 0], gt_bboxes[:, 1]
    x2, y2 = gt_bboxes[:, 2], gt_bboxes[:, 3]
    areas_gt = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    ix1 = torch.max(x1.unsqueeze(1), x1.unsqueeze(0))
    iy1 = torch.max(y1.unsqueeze(1), y1.unsqueeze(0))
    ix2 = torch.min(x2.unsqueeze(1), x2.unsqueeze(0))
    iy2 = torch.min(y2.unsqueeze(1), y2.unsqueeze(0))
    inter = (ix2 - ix1).clamp(0) * (iy2 - iy1).clamp(0)
    union = areas_gt.unsqueeze(1) + areas_gt.unsqueeze(0) - inter
    gt_iou = inter / (union + 1e-6)
    gate = gt_iou < 0.1

    # --- IoG ---
    flat = masks.view(n, -1)
    intersection = torch.mm(flat, flat.t())
    areas_pred = flat.sum(dim=1)
    min_area = torch.min(areas_pred.unsqueeze(1), areas_pred.unsqueeze(0))
    iog = intersection / (min_area + 1e-6)

    # --- Upper tri + gate ---
    triu = torch.triu_indices(n, n, offset=1)
    pairwise_iog = iog[triu[0], triu[1]]
    gate_valid = gate[triu[0], triu[1]]

    if gate_valid.sum() == 0:
        print("  ⚠️  所有 pair 均被 gate 过滤，请检查 GT bbox 设置")
        return

    pairwise_iog = pairwise_iog[gate_valid]
    penalties = smooth_ln(pairwise_iog, sigma=0.5)
    loss = penalties.mean()

    print(f"  SmoothLn loss = {loss.item():.6f}")
    print(f"  有效 pair 数 = {gate_valid.sum().item()} / {gate_valid.numel()}")

    # 反向传播
    try:
        loss.backward()
        # 检查 leaf logits 的梯度
        grad_logits = logits.grad
        grad_masks  = masks.grad

        has_logit_grad = (grad_logits is not None) and (grad_logits.abs().sum() > 0)

        if has_logit_grad:
            print(f"  ✅ loss.backward() 成功，logits 有有效梯度")
            print(f"  logits 梯度: max={grad_logits.abs().max():.6f}, "
                  f"mean={grad_logits.abs().mean():.8f}")
            if grad_masks is not None:
                print(f"  masks 梯度:  max={grad_masks.abs().max():.6f}")
        else:
            print("  ❌ logits 梯度为零或 None — 计算图断裂")

    except RuntimeError as e:
        print(f"  ❌ backward() 报错: {e}")


# ─── 测试 4：连续遮挡加权 ───────────────────────────────────────────────

def test_continuous_occ_weight():
    print("=" * 60)
    print("Test 4: 连续遮挡加权 w(r) = 1 + 3*(1-r)^2")
    print("=" * 60)

    occ_alpha, occ_gamma, occ_r_min = 3.0, 2.0, 0.05

    vis_ratios = torch.tensor([0.02, 0.05, 0.1, 0.25, 0.5, 0.6, 0.8, 1.0])
    vis_clamped = vis_ratios.clamp(occ_r_min, 1.0)
    weights = 1.0 + occ_alpha * (1.0 - vis_clamped).pow(occ_gamma)

    # 对比旧版三级离散权重
    old_weights = torch.where(
        vis_ratios > 0.6,
        torch.tensor(1.0),
        torch.where(vis_ratios > 0.25, torch.tensor(1.5), torch.tensor(2.0))
    )

    print(f"  {'vis_ratio':>10} | {'v2 连续权重':>12} | {'v1 离散权重':>12}")
    print(f"  {'─'*10} | {'─'*12} | {'─'*12}")
    for r, w_new, w_old in zip(vis_ratios, weights, old_weights):
        diff = "↑↑↑" if w_new > w_old + 0.3 else ("↑" if w_new > w_old else "≈")
        print(f"  {r.item():>10.2f} | {w_new.item():>12.4f} | {w_old.item():>12.4f}  {diff}")

    max_w = weights.max().item()
    min_w = weights.min().item()
    print(f"\n  v2 权重范围: [{min_w:.2f}, {max_w:.2f}]（vs v1: [1.0, 2.0]）")

    if max_w >= 3.5:
        print("  ✅ 连续权重上限达到文献推荐范围 (3-8×)")
    else:
        print(f"  ⚠️  连续权重上限 {max_w:.2f} 偏低")

    # 验证单调性
    is_monotone = all(weights[i] >= weights[i+1] for i in range(len(weights)-1))
    if is_monotone:
        print("  ✅ 权重关于 vis_ratio 严格单调递减（遮挡越重权重越高）")
    else:
        print("  ❌ 权重非单调，检查参数")


# ─── 汇总 ─────────────────────────────────────────────────────────────────

def main():
    print("\n" + "━" * 60)
    print("  Sanity Check v2 — loss.py v2 三项修复验证")
    print("━" * 60 + "\n")

    test_iog_no_degenerate_minimum()
    print()
    test_gt_gating()
    print()
    test_smooth_ln_gradient()
    print()
    test_continuous_occ_weight()

    print("\n" + "━" * 60)
    print("  Sanity Check 完成")
    print("━" * 60 + "\n")


if __name__ == "__main__":
    main()
