#!/usr/bin/env python3
"""
set_loss_config.py — 消融实验配置切换脚本 v2
适配 loss.py v2（IoG + GT-gating + SmoothLn + 连续遮挡加权）

用法：
    python set_loss_config.py --preset B_sep_only
    python set_loss_config.py --preset C_occ_only
    python set_loss_config.py --preset D_both
    python set_loss_config.py --preset A_baseline
    python set_loss_config.py --set sep_lambda=0.3 --set occ_alpha=2.0

v2 参数变更说明：
    废弃：sep_tau, occ_weight_whole, occ_weight_part, occ_weight_fragment,
          occ_thresh_whole, occ_thresh_part
    新增：sep_sigma, sep_gt_iou_thresh, occ_alpha, occ_gamma, occ_r_min
"""

import argparse
import re
import sys
from pathlib import Path


# ─── 预设配置 ────────────────────────────────────────────────────────────────

PRESETS = {
    "A_baseline": {
        "sep_lambda": 0,
        "occ_weighting_enabled": False,
        "_desc": "对照组：所有 loss 修改关闭，等价于原始 YOLOv8-seg",
    },
    "B_sep_only": {
        "sep_lambda": 0.5,       # v2: 从 0.1 提高到 0.5
        "sep_sigma": 0.5,         # SmoothLn σ
        "sep_gt_iou_thresh": 0.1, # GT-gating 阈值
        "occ_weighting_enabled": False,
        "_desc": "验证 Separation Loss v2 (IoG + GT-gating + SmoothLn) 的独立贡献",
    },
    "C_occ_only": {
        "sep_lambda": 0,
        "occ_weighting_enabled": True,
        "occ_alpha": 3.0,         # w(r) = 1 + 3*(1-r)^2，上限 4.0×
        "occ_gamma": 2.0,
        "occ_r_min": 0.05,
        "_desc": "验证连续遮挡动态加权 v2 的独立贡献",
    },
    "D_both": {
        "sep_lambda": 0.5,
        "sep_sigma": 0.5,
        "sep_gt_iou_thresh": 0.1,
        "occ_weighting_enabled": True,
        "occ_normalize": True,            # ← 新增,Fix 1 关键开关
        "occ_alpha": 3.0,
        "occ_gamma": 2.0,
        "occ_r_min": 0.05,
        "_desc": "v2 + Fix 1: Occ 权重归一化,避免梯度量级压制 Sep",
    },
}

# v2 中已废弃的旧参数名，防止意外写入
DEPRECATED_PARAMS = {
    "sep_tau", "occ_weight_whole", "occ_weight_part", "occ_weight_fragment",
    "occ_thresh_whole", "occ_thresh_part",
}

# ─── 核心修改函数 ──────────────────────────────────────────────────────────

def find_loss_py(loss_py_path: str | None = None) -> Path:
    """自动定位 ultralytics/utils/loss.py"""
    if loss_py_path:
        p = Path(loss_py_path)
        if not p.exists():
            print(f"❌ 指定路径不存在: {p}")
            sys.exit(1)
        return p

    # 尝试从 ultralytics 安装路径自动定位
    try:
        import ultralytics
        p = Path(ultralytics.__file__).parent / "utils" / "loss.py"
        if p.exists():
            return p
    except ImportError:
        pass

    print("❌ 无法自动定位 loss.py，请用 --loss-py 指定路径")
    sys.exit(1)


def set_param(content: str, param_name: str, value) -> tuple[str, bool]:
    """
    在 v8SegmentationLoss.__init__ 中修改 self.{param_name} = ... 的值。

    使用负向前瞻 (?!=) 确保只匹配赋值 =，不匹配比较 ==。
    """
    if param_name in DEPRECATED_PARAMS:
        print(f"  ⚠️  跳过废弃参数: {param_name}（v2 已移除）")
        return content, False

    # 将布尔值转换为 Python 源码字符串
    if isinstance(value, bool):
        val_str = "True" if value else "False"
    else:
        val_str = str(value)

    # 负向前瞻 (?!=)：匹配 = 但不匹配 ==
    pattern = rf"(self\.{re.escape(param_name)}\s*=)(?!=)(\s*)([^\s#\n]+)"
    replacement = rf"\g<1>\g<2>{val_str}"
    new_content, n = re.subn(pattern, replacement, content)

    if n == 0:
        print(f"  ❌ 未找到参数: self.{param_name} = ...")
        return content, False
    elif n > 1:
        print(f"  ⚠️  找到 {n} 处匹配，全部已修改: {param_name}")

    return new_content, True


def apply_config(loss_py: Path, params: dict, dry_run: bool = False) -> None:
    """将参数字典写入 loss.py"""
    content = loss_py.read_text(encoding="utf-8")
    changed = []

    for k, v in params.items():
        if k.startswith("_"):   # 跳过内部元数据（如 _desc）
            continue
        new_content, ok = set_param(content, k, v)
        if ok:
            old_val = _extract_current(content, k)
            print(f"  ✅ {k}: {old_val} → {v}")
            content = new_content
            changed.append(k)

    if dry_run:
        print("\n[dry-run] 未写入文件。")
        return

    if changed:
        # 备份原文件
        backup = loss_py.with_suffix(".py.bak")
        backup.write_text(loss_py.read_text(encoding="utf-8"), encoding="utf-8")
        loss_py.write_text(content, encoding="utf-8")
        print(f"\n✅ 已写入 {loss_py}（备份: {backup}）")
        _clear_pycache(loss_py)
    else:
        print("\n⚠️  没有参数被修改。")


def _extract_current(content: str, param_name: str) -> str:
    """提取当前参数值（用于显示变更对比）"""
    m = re.search(
        rf"self\.{re.escape(param_name)}\s*=(?!=)\s*([^\s#\n]+)", content
    )
    return m.group(1) if m else "?"


def _clear_pycache(loss_py: Path) -> None:
    """清除 __pycache__ 中的 .pyc 文件，防止旧缓存干扰"""
    import shutil
    cache_dir = loss_py.parent / "__pycache__"
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        print(f"🗑️  已清除 {cache_dir}")


# ─── 验证函数 ─────────────────────────────────────────────────────────────

def verify_config(loss_py: Path) -> None:
    """读取并打印当前 v8SegmentationLoss 中的 loss 参数"""
    content = loss_py.read_text(encoding="utf-8")
    v2_params = [
        "sep_lambda", "sep_sigma", "sep_gt_iou_thresh", "sep_max_inst",
        "occ_weighting_enabled", "occ_normalize",   # ← 新增
        "occ_alpha", "occ_gamma", "occ_r_min",
    ]
    print(f"\n{'─'*50}")
    print(f"当前配置  [{loss_py}]")
    print(f"{'─'*50}")
    for p in v2_params:
        val = _extract_current(content, p)
        print(f"  self.{p:<25} = {val}")

    # 检查是否还残留废弃参数
    print(f"\n废弃参数检查（应全部不存在）:")
    for p in DEPRECATED_PARAMS:
        m = re.search(rf"self\.{re.escape(p)}\s*=(?!=)", content)
        if m:
            print(f"  ⚠️  仍存在: self.{p}  （请手动清理）")
        else:
            print(f"  ✅ 已移除: {p}")
    print(f"{'─'*50}\n")


# ─── CLI ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="消融实验配置切换脚本 v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
预设说明:
  A_baseline  — 关闭所有改动，对照组
  B_sep_only  — 仅开启 Separation Loss v2
  C_occ_only  — 仅开启连续遮挡加权 v2
  D_both      — 两者全开（主实验）

示例:
  python set_loss_config.py --preset D_both
  python set_loss_config.py --preset C_occ_only --set occ_alpha=4.0
  python set_loss_config.py --verify
        """,
    )
    parser.add_argument("--preset", choices=PRESETS.keys(), help="选择预设配置")
    parser.add_argument(
        "--set",
        action="append",
        metavar="PARAM=VALUE",
        help="手动覆盖单个参数，可多次使用，例如 --set sep_lambda=0.3",
    )
    parser.add_argument("--loss-py", help="loss.py 路径（默认自动定位）")
    parser.add_argument("--dry-run", action="store_true", help="只显示变更，不写入文件")
    parser.add_argument("--verify", action="store_true", help="只显示当前配置，不做修改")
    parser.add_argument(
        "--list-presets", action="store_true", help="列出所有预设"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_presets:
        print("\n可用预设：")
        for name, cfg in PRESETS.items():
            print(f"  {name:<15}  {cfg.get('_desc', '')}")
        return

    loss_py = find_loss_py(args.loss_py)

    if args.verify:
        verify_config(loss_py)
        return

    if not args.preset and not args.set:
        print("❌ 请指定 --preset 或 --set，或使用 --verify 查看当前配置")
        sys.exit(1)

    # 构建最终参数字典：先从预设，再用 --set 覆盖
    final_params: dict = {}
    if args.preset:
        cfg = PRESETS[args.preset].copy()
        print(f"\n预设: {args.preset}")
        print(f"说明: {cfg.get('_desc', '')}\n")
        final_params.update(cfg)

    if args.set:
        for kv in args.set:
            if "=" not in kv:
                print(f"❌ 格式错误（应为 PARAM=VALUE）: {kv}")
                sys.exit(1)
            k, v = kv.split("=", 1)
            k = k.strip()
            # 自动类型推断
            if v.lower() == "true":
                final_params[k] = True
            elif v.lower() == "false":
                final_params[k] = False
            else:
                try:
                    final_params[k] = int(v)
                except ValueError:
                    try:
                        final_params[k] = float(v)
                    except ValueError:
                        final_params[k] = v

    print(f"目标文件: {loss_py}")
    print(f"将修改以下参数:")
    apply_config(loss_py, final_params, dry_run=args.dry_run)

    if not args.dry_run:
        print("\n修改后的配置验证:")
        verify_config(loss_py)


if __name__ == "__main__":
    main()
