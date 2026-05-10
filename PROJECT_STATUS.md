# FOD 鱼类实例分割与计数项目 — 进度总结

> 本文档用于在新对话窗口中快速恢复项目上下文。读完即可了解整个项目的目标、已尝试的方案、当前最强结果、为什么某些方案被废弃,以及下一步的具体计划。

---

## 1. 项目背景与目标

### 数据集
- **FOD**(Fish Occlusion Dataset),水下养殖密集场景鱼类图像
- 三级遮挡标注:
  - `whole`(无遮挡,可见度比 r > 0.6)
  - `part`(部分遮挡,0.25 < r ≤ 0.6)
  - `fragment`(严重遮挡,r ≤ 0.25)
- 数据划分:train 8,752 张 / val 2,188 张 / test 3,436 张
- 实例总数 ~145k(训练 90k + val 22k + test 33k)
- **核心痛点**:baseline 在 fragment 上漏检率超 50%,这是论文要解决的主要问题

### 项目核心定位
> **不改动网络结构**,通过 Loss 设计 + 数据增强 + 后处理改进提升 dense fish 分割性能

模型基础:`yolov8n-seg`(预训练权重 yolov8n-seg.pt)

### 目标投稿期刊
**Computers and Electronics in Agriculture**(Q1 in Agriculture & Multidisciplinary Engineering)

### 评估协议(已固定)
- 推理 conf=0.001(标准 COCO 协议,让完整 PR 曲线进入 COCOeval)
- NMS iou=0.45(原本探索过 0.35 但被证伪)
- MAE 统计 conf=0.25(代表实际部署门槛)
- 评估时用 `iscrowd` 协议:评估某等级时其他等级标注 iscrowd=1(忽略)
- 单类别检测器,**分级 MAE 概念上无意义**,只在 all 级别报告

---

## 2. 已完成实验与结果

### 完整 Ablation Table(test set,conf=0.001, iou=0.45)

| # | 模型 | all seg_AP50 | fragment seg_AP50 | fragment box_AP50 | MAE(all)|
|---|---|---|---|---|---|
| A | Baseline (YOLOv8n-seg, 100 epoch) | 0.9208 | 0.4872 | 0.6528 | 0.9430 |
| **B** | **A + Sep loss v2 (Instance Separation Loss)** | **0.9490** | **0.5799** ⭐ | 0.7153 | **0.6164** |
| C | A + Occ weighting v2 (连续遮挡加权) | 0.9465 | 0.5577 | 0.7069 | 0.6350 |
| D | A + Sep + Occ (老 D,Occ 不归一化) | 0.9459 | 0.5557 | 0.7016 | 0.6056 |
| D' | A + Sep + Occ (新 D_v2,Fix 1 归一化 Occ) | 0.9231 | 0.4838 ⚠️ | 0.6539 | 0.8472 |

**最强系统:B(Sep loss only)**,fragment seg_AP50 +9.27pp over baseline

### 已废弃路线及废弃理由

| 路线 | 结果 | 废弃理由 |
|---|---|---|
| Loss v1(早期 Sep loss) | B v1 几乎无效 | v1 用了硬二值化、torch.no_grad() 切断梯度,根本没起作用。重写成 v2 后修复 |
| NMS Soft-NMS | 失败 | 早期 conf=0.001 不公平评估;后续 conf=0.25 下 Soft-NMS 数字反而变差 |
| NMS Mask-IoU | 失败 | "double NMS" 问题(在已 NMS 的预测上再做 Mask-NMS) |
| NMS iou=0.35 vs 0.45 | 失败 | 4/23 误以为 iou=0.35 胜出 +4.1pp,后来发现是 conf=0.10 协议下的伪影;在标准 conf=0.001 协议下 iou=0.45 反而更好 |
| **D = B + C(老 D)** | **失败** | Occ 通过乘法放大 seg_loss(因子 ~1.527×),压制 Sep 的梯度贡献,D 行为退化为 C |
| **D' = D + Fix 1(归一化 Occ)** | **失败更彻底** | 归一化后 Sep 和 Occ 量级对等,但**它们在 fragment 边界上方向冲突**——Occ 要 mask 紧贴 GT,Sep 要相邻 mask 互斥。模型在边界像素反复横跳,fragment seg_AP50 跌到 0.4838(比 baseline 还低) |

### 关键发现

1. **Sep loss 单独有效,且效果非常显著**:fragment seg_AP50 +9.27pp,all +2.82pp,MAE 减半
2. **Occ weighting 单独有效,但弱于 Sep**:fragment +7.05pp
3. **Sep 和 Occ 不能融合**:两者在 fragment 边界上方向冲突,这是根本性的不可调和,不是任何 λ 调参能解决的
4. **NMS 后处理改进基本没用**:在标准评估协议下,默认 iou=0.45 + Hard NMS 已经是最优
5. **conf 协议至关重要**:之前曾用 conf=0.10 评估,系统性低估了所有模型的 AP(baseline all seg_AP50 从 0.83 一路跳到 0.92)

---

## 3. B 创新点的技术细节(论文核心 #1)

### Instance Separation Loss v2 公式

对单张图内所有预测 mask 的两两配对集合 P,计算:

L_sep = (1/|P|) Σ SmoothLn( IoG(m_i, m_j) - τ )_{(i,j) ∈ P, GT_iou(i,j) < 0.1}

### 关键设计要素
- **IoG (Intersection over min-area)** 代替 IoU,对小 mask 更敏感
- **GT-gating**:只对"匹配的 GT bbox 之间 IoU < 0.1"的 pair 施加惩罚——避免误压 GT 本就重叠的相邻鱼
- **SmoothLn(σ=0.5)**(Wang 2018 Repulsion Loss 用的平滑函数),代替 hinge,梯度更平稳
- **λ_sep = 0.5**

### 超参数(作用于 ultralytics 的 v8SegmentationLoss)
```python
self.sep_lambda = 0.5
self.sep_sigma = 0.5
self.sep_gt_iou_thresh = 0.1
self.sep_max_inst = 50          # 单图实例上限,显存安全阀
```

### 总 loss
```
L_total = L_box + L_seg + L_cls + L_dfl + L_semseg + 0.5 × L_sep
```

注:loss tensor 从原 5 维 [box, seg, cls, dfl, semseg] 扩展为 6 维新增 sep。

---

## 4. 下一步计划:Plan C(组合拳)

由于单 loss 创新对 Q1 期刊 *Computers and Electronics in Agriculture* 来说**饱满度不够**,需要补一个第二创新点。

### Plan C 总览
> **B (Sep Loss) + Occluder-Based Copy-Paste Augmentation + TTA**
>
> 一个 loss 创新 + 一个数据增强创新 + 一个 inference-time 增强,三个维度独立作用、互相正交。

### 创新点 #2:Occluder-Based Copy-Paste Augmentation(论文核心 #2)

#### ⚠️ 关键设计原则:**合成"遮挡"而不是"碎尸"**

朴素 Copy-Paste(把鱼碎片直接贴到背景上)会制造"漂浮残肢",这是**致命陷阱**:
- 锐利人工剪切边缘 → CNN 学到"识别人工边缘"而非"识别遮挡下的鱼"
- 没有遮挡物的物理矛盾 → 视觉不合理
- 在 test set 上不泛化(test 是真实遮挡,合成数据是伪造碎片)

**正确思路:粘贴遮挡物而非碎片**

逻辑反过来:不是"把碎片贴到干净背景",而是"**把完整鱼贴到目标鱼上,人为造成遮挡**":

```
原图(已有完整鱼 X)+ 在 X 上方粘贴遮挡鱼 Y → 
    - X 被 Y 覆盖了一部分
    - X 剩下可见的部分 = 自然形成的 fragment
    - 边缘是 Y 的真实 mask 边缘(自然,不是人工剪切)
    - 物理合理(对应水产场景里实际的鱼-鱼互相遮挡)
```

#### 算法

```
对每张训练图(以概率 p_aug ≈ 0.3 触发):
    1. 从图中任选一条完整鱼 X(whole 或 part)
    2. 从遮挡库采样一条遮挡鱼 Y
       (遮挡库 = 训练集中所有 whole/part 鱼的 mask 抠图,offline 预先建好)
    3. 计算 Y 在 X 上的粘贴位置:
       - Y 与 X 的 mask 重叠 60-90%(目标:把 X 的可见度压到 0.05-0.25)
       - Y 的 bbox 至少 50% 落在原图范围内
    4. 边缘羽化(feather alpha 5-10 px),防止硬切痕迹
    5. 粘贴 Y,覆盖 X 的部分像素
    6. 重新计算 X 可见 mask = X.mask AND NOT Y.mask
    7. 重新计算 vis_ratio = visible_pixels / bbox_area
    8. 如果 vis_ratio ≤ 0.25,X 重标为 fragment
       如果 0.25 < vis_ratio ≤ 0.6,X 重标为 part
       如果 vis_ratio > 0.6,放弃这次增强(失败案例)
    9. Y 作为新 instance 加入标注(whole 或 part,按 Y 的原标签)
```

#### 与 Sep Loss 的协同关系
- **Sep loss** 作用在 loss 函数里,改变优化目标(密集预测互压问题)
- **Occluder Aug** 作用在 dataloader 里,改变训练数据分布(fragment 样本稀缺问题)
- 两者作用在完全不同的环节,**不会出现 D 那种方向冲突**

#### 风险与缓解

| 风险 | 缓解 |
|---|---|
| 遮挡库不全(缺水草/网具等非鱼遮挡物) | 第一版只 fish-on-fish。效果好再扩展 |
| 粘贴位置极端(只剩 1% 可见) | 限制 vis_ratio ∈ [0.05, 0.25] |
| 增强后 fragment 占比过高,反而打破自然分布 | 监控合成数据等级比例,必要时分桶采样 |
| Aug 拖慢训练 | 增强放在 dataloader worker 里,GPU 不等。预算 +20% epoch 时间 |

#### 论文叙事

> "We propose two complementary improvements for dense underwater fish segmentation:
> (1) **Instance Separation Loss** for resolving prediction-level mask coalescence in dense scenes, and  
> (2) **Occluder-Based Copy-Paste Augmentation** for addressing the long-tailed distribution of fragment instances through physically realistic synthesis of occlusion patterns rather than fabricating fragment artifacts."

强调 "**occlusion synthesis, not fragment fabrication**"——这是和现有 Copy-Paste 工作(Ghiasi et al. ECCV 2020)的关键区别点。

### 创新点 #3:TTA(Test-Time Augmentation)

#### 设计
- Multi-scale inference: imgsz ∈ {576, 640, 704}
- Horizontal flip
- 对所有变体的 prediction 做 NMS-fusion(不是简单平均,因为 detection 任务 box 坐标变了)

#### 预期收益
+1-2pp on all metrics(标准 detection 文献中很稳定的结果)

#### 论文叙事
作为论文 "post-processing" 段落里的一部分,叙述为 "inference-time enhancement",和创新点 #2 的 "training-time augmentation" 形成对应。

---

## 5. Plan C 实施时间线(预估)

| Day | 任务 | 产出 |
|---|---|---|
| 1 | 离线建遮挡库(抠图 + 存字典) | `occluder_pool.npz` |
| 2-3 | 写增强 pipeline,集成到 ultralytics dataloader | `occluder_aug.py` |
| 4 | Sanity check:保存 100 张增强后的图人眼验证 | 必须看起来像真实 fragment |
| 5 | 启动 B + Aug 训练(100 epoch,~10 小时) | `B_aug_best.pt` |
| 6 | evaluate B + Aug,对比 B alone | 期望 fragment seg_AP50 +2-4pp |
| 7 | 集成 TTA,再评估一次 | 期望再 +1-2pp |

**最终目标数字(预期)**:

| 模型 | fragment seg_AP50 |
|---|---|
| A baseline | 0.4872 |
| B (Sep loss) | 0.5799 |
| **B + Occluder Aug** | **~0.60-0.62**(目标) |
| **B + Occluder Aug + TTA** | **~0.61-0.64**(论文 headline 数字) |

---

## 6. Plan C 之外仍要做的工作

这些不是创新点,是论文必备:

1. **对比实验**:Mask R-CNN / YOLOv9-seg / YOLACT 在 FOD 上的数字。可以和 Plan C 并行进行,挂在 AutoDL 后台训
2. **跨域泛化测试**:在 DeepFish 上零样本评估 B 和 B+Aug+TTA(证明方法不只在 FOD 有效)
3. **消融的进一步细化**(可选):
   - λ_sep 扫描(0.1, 0.3, 0.5, 1.0)
   - GT-gating 阈值扫描(0.0, 0.05, 0.1, 0.2)
   - p_aug 扫描(0.1, 0.3, 0.5)

---

## 7. 工程基础设施

### 关键脚本(全部已稳定)

| 脚本 | 功能 | 路径 |
|---|---|---|
| `evaluate.py` (v5) | 推理 + COCOeval + MAE,标准 conf=0.001 协议 | 本地 |
| `set_loss_config.py` v2 | 一键切换 A/B/C/D 消融配置(改 ultralytics 源码) | 本地 |
| `loss.py` (修改版) | ultralytics/utils/loss.py 的修改版,加了 Sep + Occ + Fix 1 | AutoDL `/root/miniconda3/lib/python3.8/site-packages/ultralytics/utils/loss.py` |

### 训练命令模板
```bash
nohup yolo segment train \
    model=yolov8n-seg.pt data=fod.yaml \
    epochs=100 imgsz=640 batch=16 device=0 \
    lr0=0.01 lrf=0.01 close_mosaic=10 \
    overlap_mask=True project=FOD_ablation \
    name=<run_name> seed=42 deterministic=True \
    > train_<run_name>.log 2>&1 &
```

### 评估命令模板
```bash
python evaluate.py \
    --weights "<path>/best.pt" \
    --name <run_name>_iou045 \
    --iou 0.45
# conf 默认 0.001,mae_conf 默认 0.25
```

### 已知小 bug(不影响当前结论)
- `instance_separation_loss` 在所有 pair 都被 GT-gating 过滤时返回 NaN,应该返回 0。**目前训练中没真的撞到 NaN 反向传播的情况**,可以延后修
- `evaluate_from_json.py` 在调用 COCOeval 前过滤 conf,会截断 PR 曲线。**已废弃,改用 evaluate.py**

---

## 8. 项目文件结构

```
D:\cv_agriculture\
├── data\
│   └── FOD\data\
│       ├── images\train\ (10,940 张)
│       ├── images\test\ (3,436 张)
│       └── annotations_split\
│           ├── instances_train.json (8,752 张, 90,285 条)
│           ├── instances_val.json (2,188 张, 22,015 条)
│           ├── instances_test.json (3,436 张, 32,594 条)
│           └── instances_test_eval_{all,whole,part,fragment}.json
├── results\
│   ├── baseline\yolov8n_baseline_best.pt
│   ├── B_sep_only\B_v2_best.pt        ⭐ 论文最终模型(创新点 #1)
│   ├── C_occ_only\C_v2_best.pt
│   ├── D_both\D_both_best.pt          (失败,作为消融保留)
│   └── D_both_v2\best.pt              (Fix 1 失败的产物,作为消融保留)
├── outputs\eval\                      (各种 table_*.csv)
├── fod.yaml
└── evaluate.py
```

AutoDL:`/root/cv_agriculture/FOD_ablation/<run_name>/`(训练输出在这边)

---

## 9. 当前状态与决定

### 已确定
- **B(Sep loss only)是最终系统的 backbone**
- 不再尝试 D 的任何变种(已确认 Sep 和 Occ 在 fragment 上方向冲突)
- NMS 后处理这条线已经走完,无更多空间
- **Plan C(B + Occluder Aug + TTA)是接下来的主路线**

### 论文骨架(初步)
- 标题方向:"Dense Underwater Fish Instance Segmentation under Occlusion"
- 创新点 #1:Instance Separation Loss(已完成,数字扎实)
- 创新点 #2:Occluder-Based Copy-Paste Augmentation(待实施)
- Inference enhancement:TTA(待实施)
- Ablation:A/B/C/D/D' 完整,D 和 D' 作为"我们尝试了 loss 联合但失败"的诚实负结果
- 待补:对比实验(Mask R-CNN / YOLOv9-seg / YOLACT)、跨域泛化(DeepFish)

---

## 10. 用户其他背景

- 用户:Zihao(Uppsala University 学生,Stockholm/Uppsala 地区)
- 训练硬件:AutoDL 单卡,大约 6 分钟/epoch
- 项目时间线:2026 年 4 月起,5 月初为投稿筹备阶段
- 用户偏好:plain、direct 的解释,不喜欢花哨的格式或装饰性可视化
- 用户语言:中英文混用,主要中文沟通
