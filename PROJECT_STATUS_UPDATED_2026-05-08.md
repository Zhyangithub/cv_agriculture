# FOD 鱼类实例分割与计数项目 — 更新版进度总结

> 更新时间：2026-05-08  
> 目的：用于在新对话或后续实验中快速恢复上下文。本文档整合了原始项目总结、今天在 AutoDL 上部署 Occluder Aug 的全过程、遇到的问题、修复记录、最终实验结果与下一步决策。

---

## 0. 当前一句话结论

当前最可靠的主模型仍然是：

> **B = YOLOv8n-seg + Instance Separation Loss v2**

今天新增验证的：

> **B + Occluder-Based Copy-Paste Augmentation，p_aug=0.3，level_filter=whole**

在标准 `evaluate.py` 测试协议下 **明显低于 B sep only**，尤其 fragment 指标大幅下降。因此当前这版 Aug 判定为失败，不能作为最终主模型。

---

## 1. 项目背景与目标

### 数据集

- 数据集：**FOD，Fish Occlusion Dataset**
- 场景：水下养殖密集鱼类图像
- 标注等级：
  - `whole`：无遮挡，可见度比 `r > 0.6`
  - `part`：部分遮挡，`0.25 < r <= 0.6`
  - `fragment`：严重遮挡，`r <= 0.25`
- 数据划分：
  - train：8,752 张
  - val：2,188 张
  - test：3,436 张
- 实例数量：
  - train：约 90k
  - val：约 22k
  - test：约 33k
  - total：约 145k

### 核心问题

Baseline 在 `fragment` 上漏检严重，fragment AP 明显低，是论文主要要解决的问题。

### 项目定位

不改 YOLOv8 网络结构，主要通过：

1. Loss 设计
2. 数据增强
3. 推理增强 / 后处理

来提升密集遮挡鱼类实例分割与计数性能。

基础模型：

```text
yolov8n-seg
pretrained weight: yolov8n-seg.pt
```

训练不是从头开始，而是加载 COCO 预训练权重。日志中会出现：

```text
Transferred 381/417 items from pretrained weights
Overriding model.yaml nc=80 with nc=1
```

这表示 backbone / neck / 大部分 head 使用预训练权重，类别相关部分因 `nc=1` 重新初始化。

---

## 2. 固定评估协议

正式论文结果以 `evaluate.py` 为准，而不是 Ultralytics 训练中的 `results.csv`。

固定协议：

```text
conf = 0.001        # 推理/COCOeval，用于完整 PR 曲线
NMS iou = 0.45
MAE conf = 0.25     # 实际部署计数门槛
```

分级评估：

- `all`
- `whole`
- `part`
- `fragment`

评估某一级别时，其他等级标注用 `iscrowd=1` 忽略。

注意：

- 单类别检测器没有真正的分级类别输出。
- 分级 MAE 概念上不可靠，因此 MAE 只在 `all` 上报告。
- Ultralytics `results.csv` 只用于观察训练趋势，不作为论文最终数值。

---

## 3. 已完成核心消融实验

### 标准 test set 结果，conf=0.001，NMS iou=0.45

| 模型 | all seg_AP50 | fragment seg_AP50 | fragment box_AP50 | MAE(all) | 结论 |
|---|---:|---:|---:|---:|---|
| A Baseline | 0.9208 | 0.4872 | 0.6528 | 0.9430 | 原始 YOLOv8n-seg |
| B Sep loss v2 | 0.9490 | 0.5799 | 0.7153 | 0.6065 | 当前最强主模型 |
| C Occ weighting v2 | 0.9465 | 0.5577 | 0.7069 | 0.6350 | 有效但弱于 B |
| D Sep + Occ old | 0.9459 | 0.5557 | 0.7016 | 0.6056 | 组合后退化 |
| D' Sep + Occ normalized | 0.9231 | 0.4838 | 0.6539 | 0.8472 | 明显失败 |
| B + Aug p=0.3 whole | 0.9154 | 0.4761 | 0.6563 | 1.0716 | 今天验证，失败 |

---

## 4. 当前主模型 B：Instance Separation Loss v2

### 设计目的

解决 dense fish 场景中相邻鱼 mask 粘连、预测 mask coalescence 的问题。

### 核心公式

对同一张图内预测 mask 两两配对：

```text
L_sep = mean SmoothLn(IoG(m_i, m_j) - tau)
```

只对满足：

```text
GT IoU(i, j) < 0.1
```

的预测 pair 施加分离惩罚。

### 关键设计

- 使用 **IoG = Intersection / min(area_i, area_j)**，比 IoU 对小 mask 更敏感。
- 使用 **GT-gating**，避免惩罚真实相互重叠的鱼。
- 使用 **SmoothLn**，梯度比硬 hinge 更平滑。
- `lambda_sep = 0.5`
- `sep_sigma = 0.5`
- `sep_gt_iou_thresh = 0.1`
- `sep_max_inst = 50`

### 当前结论

B 的提升非常稳定：

```text
fragment seg_AP50: 0.4872 -> 0.5799
提升 +9.27 pp
```

因此 B 仍然是论文主线。

---

## 5. 已废弃路线

### 5.1 Loss v1

废弃原因：

- 早期 Sep loss 使用硬二值化。
- 使用 `torch.no_grad()` 切断梯度。
- 实际几乎没有优化效果。

v2 已经修复。

### 5.2 Soft-NMS

废弃原因：

- 早期结果受 `conf=0.10` 非标准协议影响。
- 标准协议下收益消失，甚至变差。

### 5.3 Mask-IoU NMS

废弃原因：

- 在已经 NMS 后的预测上再次 Mask-NMS，形成 double NMS。
- 结果不可靠。

### 5.4 NMS iou=0.35

废弃原因：

- 早期误以为 `iou=0.35` 更好。
- 后续发现是 `conf=0.10` 下的伪影。
- 标准 `conf=0.001` 下仍然是 `iou=0.45` 更稳。

### 5.5 D / D'：Sep + Occ weighting

废弃原因：

- Occ weighting 单独有效，但和 Sep loss 组合会冲突。
- Occ 要求 mask 紧贴 GT。
- Sep 要求相邻预测 mask 互斥。
- 两者在 fragment 边界上方向冲突。
- D' 加入归一化后仍然失败，fragment 甚至低于 baseline。

当前决定：

> 不再继续尝试 Sep + Occ weighting 组合。

---

## 6. 今天新增路线：Occluder-Based Copy-Paste Augmentation

### 设计初衷

为了解决 fragment 样本稀缺与遮挡长尾问题，设计一种“合成遮挡”而不是“制造碎片”的增强。

核心思想：

```text
不是把鱼碎片贴到背景上，
而是把一条完整/部分鱼 Y 贴到另一条目标鱼 X 上，
让 X 被遮挡后自然形成 fragment。
```

论文叙事：

> Occlusion synthesis, not fragment fabrication.

### 实现脚本

今天使用两个脚本：

```text
/root/occluder_aug.py
/root/set_aug_config.py
```

其中：

- `occluder_aug.py`：负责增强逻辑、pool 读取、Ultralytics adapter。
- `set_aug_config.py`：负责 monkey-patch Ultralytics 数据读取流程，开关增强。

### 使用的 pool

```text
/root/occluder_pool.pkl
pool size = 19000
level_filter = whole
```

### 当前增强配置

```text
p_aug = 0.3
level_filter = whole
overlap_ratio_range = (0.6, 0.9)
size_ratio_range = (0.7, 1.3)
feather_radius_px = 5
```

解释：

- `p_aug=0.3` 不是替换 30% 像素。
- 它表示每读取一张训练图，有 30% 概率尝试进行一次 occluder paste。
- 每次成功通常只对一条目标鱼 X 做遮挡，并新增一条遮挡鱼 Y。
- `overlap_ratio_range=(0.6,0.9)` 才是控制遮挡强度的参数，表示 Y 与 X 的 mask 重叠比例目标为 60% 到 90%。

---

## 7. AutoDL 部署过程记录

### 7.1 路径问题

最初出现：

```text
[occluder_aug] import failed: No module named 'occluder_aug'
```

原因：

- `occluder_aug.py` 实际放在 `/root/occluder_aug.py`
- 但 patch 默认把 `/root/cv_agriculture` 加入 `sys.path`
- 因此 Python 找不到 `occluder_aug`

修复方式：

```bash
python set_aug_config.py uninstall

python set_aug_config.py install \
  --p-aug 0.3 \
  --level-filter whole \
  --pool /root/occluder_pool.pkl \
  --user-dir /root \
  --base-seed 42

python set_aug_config.py on
```

成功标志：

```text
[occluder_aug] loaded pool: 19000 occluders, p_aug=0.3, level=whole
```

### 7.2 Ultralytics patch 位置

当前版本 Ultralytics 的数据入口在：

```text
/root/miniconda3/lib/python3.8/site-packages/ultralytics/data/base.py
```

不是旧版本的 `dataset.py`。

确认方式：

```bash
grep -n "OCCLUDER\|_occ_aug_hook\|update_labels_info" \
/root/miniconda3/lib/python3.8/site-packages/ultralytics/data/base.py
```

### 7.3 cache 清理

建议在 patch 后清理 `.cache`：

```bash
find /root -path "*FOD*" -name "*.cache" -type f -delete
```

原因：

- 虽然在线增强理论上不依赖 cache；
- 但清理可以避免旧 label cache 格式或路径造成干扰。

---

## 8. loss.py / lossV2.py 检查与 NaN 修复

### 8.1 使用的是 lossV2 系列

AutoDL 当前 loss 文件中有：

```text
occ_normalize
```

说明当前基于 `lossV2.py` 系列，而不是最早的 `loss.py`。

检查命令：

```bash
grep -n "occ_normalize" \
/root/miniconda3/lib/python3.8/site-packages/ultralytics/utils/loss.py
```

### 8.2 关闭 Occ weighting

为确保当前实验是：

```text
B + Occluder Aug
```

而不是：

```text
D = Sep + Occ weighting + Aug
```

已将：

```python
self.occ_weighting_enabled = False
```

当前日志成功显示：

```text
occ_weighting: False（关闭）
```

### 8.3 sep_loss NaN 问题

smoke test 中 validation 阶段出现：

```text
loss[5] sep: nan
```

原因：

`instance_separation_loss()` 中，当所有 pair 被 GT-gating 过滤，或 penalties 为空 / 非有限时，直接 `mean()` 会产生 NaN。

修复方式：

替换整个 `instance_separation_loss()`，加入 robust guards：

- `n < 2` 返回可微分 0
- `n > sep_max_inst` 返回可微分 0
- `torch.isfinite(masks)` 检查
- `torch.isfinite(gt_bboxes)` 检查
- `gate_valid.sum()==0` 返回 0
- `pairwise_iog_gated` 过滤 NaN / inf
- `penalties` 过滤 NaN / inf
- `batch_losses` 为空时返回可微分 0

修复成功标志：

```bash
grep -n "robust NaN/empty-pair guards\|torch.isfinite(pairwise_iog_gated)\|torch.isfinite(penalties)" \
/root/miniconda3/lib/python3.8/site-packages/ultralytics/utils/loss.py
```

输出包含：

```text
Instance Separation Loss v2 with robust NaN/empty-pair guards
pairwise_iog_gated = pairwise_iog_gated[torch.isfinite(pairwise_iog_gated)]
penalties = penalties[torch.isfinite(penalties)]
```

修复后 smoke test 中 validation 阶段：

```text
loss[5] sep: 0.058624
```

不再是 NaN。

---

## 9. Smoke test 结果

运行 1 epoch smoke test 后，确认：

```text
Aug loaded: yes
Sep loss on: yes
Occ weighting off: yes
NaN guard installed: yes
```

关键日志：

```text
[occluder_aug] loaded pool: 19000 occluders, p_aug=0.3, level=whole
sep_lambda: 0.5（开启）
occ_weighting: False（关闭）
sep_loss v2 正在生效（值 > 0）
```

因此正式启动 100 epoch：

```bash
nohup yolo segment train \
    model=yolov8n-seg.pt data=/root/fod.yaml \
    epochs=100 imgsz=640 batch=16 device=0 \
    lr0=0.01 lrf=0.01 close_mosaic=10 \
    overlap_mask=True project=/root/runs/segment/FOD_ablation \
    name=B_v2_aug_p03_whole_nanfix seed=42 deterministic=True \
    > /root/train_B_v2_aug_p03_whole_nanfix.log 2>&1 &
```

---

## 10. train_batch 人眼检查

用户查看了 `train_batch0.jpg`、`train_batch1.jpg`、`train_batch2.jpg`。

判断：

### 正常点

- mask 能正常绘制。
- bbox 没有整体错位。
- 类别均为 0，符合单类别训练。
- Occluder Aug 已进入训练 pipeline。

### 问题点

1. 一些 batch 非常拥挤，框和 mask 密度过高。
2. 一些合成鱼边界有贴图感。
3. 一些区域看起来像“新增了很多鱼”，可能干扰计数。
4. 当前增强整体偏 aggressive。

当时判断：

> 工程上合格，可以训练；但增强质量偏激进，存在高风险。

今天最终 test 结果证明该担忧成立。

---

## 11. B + Aug p=0.3 whole 训练曲线

### Ultralytics val 结果

新 Aug 模型训练到 100 epoch 时仍在上升：

```text
epoch 100:
Mask mAP50(M)     = 0.91296
Mask mAP50-95(M)  = 0.83115
Box  mAP50(B)     = 0.91396
Box  mAP50-95(B)  = 0.85328
```

旧 B_v2 sep only 的 Ultralytics best：

```text
Mask mAP50(M)     = 0.94016 at epoch 43
Mask mAP50-95(M)  = 0.84847 at epoch 40
Box  mAP50(B)     = 0.94030 at epoch 43
Box  mAP50-95(B)  = 0.86821 at epoch 48
```

观察：

- Aug 版本训练更平稳，100 epoch 仍在涨。
- 但它的内置 val peak 没超过旧 B_v2。
- 旧 B_v2 后期出现明显退化，epoch 100 的内置 val 很低。
- 因此内置 val 只能说明趋势，不能代替标准 test 评估。

---

## 12. 继续训练尝试与结论

### 12.1 `resume=True` 尝试失败

命令：

```bash
nohup yolo segment train \
    resume=True \
    model=/root/runs/segment/FOD_ablation/B_v2_aug_p03_whole_nanfix/weights/last.pt \
    > /root/train_B_v2_aug_p03_whole_nanfix_resume.log 2>&1 &
```

结果：

日志出现：

```text
person
dog
horse
elephant
umbrella
potted plant
Results saved to /root/runs/segment/train-2
```

说明它没有正确 resume FOD，而是跑到了默认示例/COCO 类别上。

结论：

> 这次 resume 无效，结果不要用。

删除建议：

```bash
rm -rf /root/runs/segment/train-2
```

### 12.2 重新用 last.pt 开新 run 继续训练

这种方式不是严格 resume，只加载权重，不继承 optimizer 状态、lr schedule、warmup 状态、mosaic 关闭状态。

因此第一个 epoch 指标明显下降：

```text
Mask mAP50 约从 0.913 掉到 0.813
```

原因：

- optimizer 状态丢失
- 学习率 schedule 重置
- warmup 重新开始
- mosaic 重新开启

建议：

> 不建议继续这种普通 continue 训练。

如果以后还要 fine-tune，应使用：

```bash
model=best.pt
optimizer=AdamW
lr0=0.0002
warmup_epochs=0
mosaic=0.0
close_mosaic=0
epochs=30
```

但鉴于 p=0.3 Aug 最终 test 明显失败，目前不建议再对这个模型继续投入。

---

## 13. AutoDL evaluate.py 路径修复

在 AutoDL 跑 `evaluate.py` 时最初报错：

```text
FileNotFoundError:
D:/cv_agriculture/data/FOD/data/annotations_split/instances_test.json
```

原因：

- `evaluate.py` 里仍然是 Windows 路径。
- AutoDL/Linux 上没有 `D:/...`。

AutoDL 实际路径：

```text
/root/data/FOD/data/annotations_split/instances_test.json
/root/data/FOD/data/images/test
```

查找命令：

```bash
find /root -name "instances_test.json"
find /root -type d -path "*images/test"
```

修复方式：

```bash
cp /root/evaluate.py /root/evaluate.py.bak_pathfix

sed -i 's#D:/cv_agriculture/data/FOD#/root/data/FOD#g' /root/evaluate.py
sed -i 's#D:\\cv_agriculture\\data\\FOD#/root/data/FOD#g' /root/evaluate.py
sed -i 's#D:/cv_agriculture#/root#g' /root/evaluate.py
sed -i 's#D:\\cv_agriculture#/root#g' /root/evaluate.py
```

然后重新评估成功。

---

## 14. 今日最终标准 test 结果：B sep only vs B + Aug

### 14.1 B sep only

| level | box_AP50 | box_AP50_95 | seg_AP50 | seg_AP50_95 | count_MAE |
|---|---:|---:|---:|---:|---:|
| all | 0.9202 | 0.8212 | 0.9490 | 0.8456 | 0.6065 |
| whole | 0.9893 | 0.9637 | 0.9891 | 0.9151 | - |
| part | 0.9879 | 0.9272 | 0.9872 | 0.9027 | - |
| fragment | 0.7153 | 0.3278 | 0.5799 | 0.4011 | - |

### 14.2 B + Aug p=0.3 whole

| level | box_AP50 | box_AP50_95 | seg_AP50 | seg_AP50_95 | count_MAE |
|---|---:|---:|---:|---:|---:|
| all | 0.8855 | 0.7861 | 0.9154 | 0.8110 | 1.0716 |
| whole | 0.9874 | 0.9535 | 0.9831 | 0.8801 | - |
| part | 0.9817 | 0.9215 | 0.9764 | 0.8851 | - |
| fragment | 0.6563 | 0.2904 | 0.4761 | 0.3221 | - |

### 14.3 差值：Aug - Sep only

| level | box_AP50 | box_AP50_95 | seg_AP50 | seg_AP50_95 | MAE |
|---|---:|---:|---:|---:|---:|
| all | -0.0347 | -0.0351 | -0.0336 | -0.0346 | +0.4651 |
| whole | -0.0019 | -0.0102 | -0.0060 | -0.0350 | - |
| part | -0.0062 | -0.0057 | -0.0108 | -0.0176 | - |
| fragment | -0.0590 | -0.0374 | -0.1038 | -0.0790 | - |

最关键退化：

```text
fragment seg_AP50:
B sep only = 0.5799
B + Aug    = 0.4761
下降       = -10.38 pp
```

MAE 也明显变差：

```text
MAE(all):
B sep only = 0.6065
B + Aug    = 1.0716
变差       = +0.4651
```

---

## 15. 对 B + Aug p=0.3 失败的判断

### 结论

当前版本：

```text
B + Occluder Aug
p_aug = 0.3
level_filter = whole
overlap_ratio_range = (0.6, 0.9)
```

判定为失败。

不能作为最终方法。

### 可能原因

#### 1. `p_aug=0.3` 太高

FOD 本身已经高度密集，30% 图片尝试增强会显著改变训练分布。

#### 2. 遮挡比例过重

`overlap_ratio_range=(0.6, 0.9)` 意味着一旦增强成功，目标鱼 X 会被遮住 60% 到 90%。

这可能制造了：

- 过难 fragment
- 不自然 fragment
- 边界形态和真实 test fragment 不匹配

#### 3. 新增 Y instance 改变计数分布

每次增强成功不仅修改 X，还新增遮挡鱼 Y。

这可能造成：

- 训练图实例数量偏高
- 模型更容易过检
- MAE 明显变差

#### 4. 合成遮挡存在 domain gap

train_batch 中已经观察到部分贴图感和过密现象。最终 test 结果说明这种合成分布没有泛化到真实 test fragment。

---

## 16. 当前最终决策

### 16.1 当前论文主模型

确定为：

```text
B = YOLOv8n-seg + Instance Separation Loss v2
```

暂时不加入 Occluder Aug。

### 16.2 当前最佳 headline 数字

| 模型 | all seg_AP50 | fragment seg_AP50 | fragment box_AP50 | MAE(all) |
|---|---:|---:|---:|---:|
| Baseline | 0.9208 | 0.4872 | 0.6528 | 0.9430 |
| B Sep loss v2 | 0.9490 | 0.5799 | 0.7153 | 0.6065 |

核心提升：

```text
fragment seg_AP50 +9.27 pp
MAE 从 0.9430 降到 0.6065
```

### 16.3 Aug 的处理方式

当前 p=0.3 Aug 不写成正向贡献。

可以作为内部探索或负结果记录：

> A naive aggressive occluder copy-paste strategy can degrade fragment performance due to distribution shift and over-densification.

但论文正文中是否写负结果要谨慎。除非需要解释为什么最终没有使用数据增强，否则不建议占太大篇幅。

---

## 17. 下一步推荐路线

### 优先级 1：保住 B sep only 主线

不要因为 Aug 失败而推翻项目。

B 的结果仍然很强，是目前最可靠的论文贡献。

### 优先级 2：如果还想救 Aug，只做轻量版本

不要再继续 p=0.3。

建议只试一个低风险版本：

```text
p_aug = 0.1
level_filter = whole
overlap_ratio_range = (0.4, 0.7)
```

或者最小改动版本：

```text
p_aug = 0.1
overlap_ratio_range = (0.6, 0.9)
```

但更推荐同时降低遮挡强度。

如果 `p_aug=0.1` 仍低于 B，就彻底放弃 Aug 作为贡献点。

### 优先级 3：补对比实验

论文必须补：

- Mask R-CNN
- YOLOv9-seg
- YOLACT 或其他轻量实例分割方法

重点证明 B 在 FOD dense occlusion 场景下比常规方法更稳。

### 优先级 4：补跨域泛化

在 DeepFish 或其他鱼类数据上做 zero-shot / transfer 测试，证明 Sep loss 不是只对 FOD 有效。

### 优先级 5：TTA

可以尝试：

```text
imgsz = 576, 640, 704
horizontal flip
prediction fusion / NMS fusion
```

但 TTA 不应包装成核心创新，只能作为 inference-time enhancement。

---

## 18. 当前 AutoDL 状态建议

### 保留

```text
/root/runs/segment/FOD_ablation/B_v2_aug_p03_whole_nanfix
/root/runs/segment/FOD_ablation/smoke_aug_nanfix3
/root/miniconda3/lib/python3.8/site-packages/ultralytics/utils/loss.py
/root/occluder_aug.py
/root/set_aug_config.py
/root/occluder_pool.pkl
```

### 可删除

```text
/root/runs/segment/train-2
```

因为这是错误 resume 跑出的 COCO/示例数据结果。

### 重要提醒

如果后续要跑 B sep only 或 baseline，必须关闭 Aug：

```bash
python /root/set_aug_config.py off
```

确认：

```bash
python /root/set_aug_config.py status
```

应该看到：

```text
_OCC_AUG_ENABLED = False
```

否则 baseline / B sep only 会被 Aug 污染。

---

## 19. 当前最终可复现命令记录

### 19.1 开启 Aug

```bash
cd /root

python set_aug_config.py install \
  --p-aug 0.3 \
  --level-filter whole \
  --pool /root/occluder_pool.pkl \
  --user-dir /root \
  --base-seed 42

python set_aug_config.py on
python set_aug_config.py status
```

### 19.2 训练 B + Aug p=0.3

```bash
cd /root

nohup yolo segment train \
    model=yolov8n-seg.pt data=/root/fod.yaml \
    epochs=100 imgsz=640 batch=16 device=0 \
    lr0=0.01 lrf=0.01 close_mosaic=10 \
    overlap_mask=True project=/root/runs/segment/FOD_ablation \
    name=B_v2_aug_p03_whole_nanfix seed=42 deterministic=True \
    > /root/train_B_v2_aug_p03_whole_nanfix.log 2>&1 &
```

### 19.3 标准评估

```bash
cd /root

python evaluate.py \
    --weights "/root/runs/segment/FOD_ablation/B_v2_aug_p03_whole_nanfix/weights/best.pt" \
    --name B_v2_aug_p03_whole_nanfix_iou045 \
    --iou 0.45
```

### 19.4 关闭 Aug

```bash
python /root/set_aug_config.py off
python /root/set_aug_config.py status
```

---

## 20. 给后续新对话的简短恢复版

如果只需要快速恢复上下文，读这一段即可：

> 当前 FOD 项目最强模型是 **B = YOLOv8n-seg + Instance Separation Loss v2**。  
> 标准 test 协议为 `conf=0.001, NMS iou=0.45, MAE conf=0.25`。  
> B 相比 baseline 将 fragment seg_AP50 从 0.4872 提升到 0.5799，MAE 从 0.9430 降到 0.6065，是目前论文主线。  
> 今天尝试了 **B + Occluder-Based Copy-Paste Augmentation**，配置为 `p_aug=0.3, level_filter=whole, overlap_ratio=(0.6,0.9)`，并在 AutoDL 上修复了 `occluder_aug` 导入路径、Ultralytics patch、Sep loss NaN guard、evaluate.py Linux 路径等问题。  
> 该 Aug 版本工程上跑通，但标准 test 结果明显退化：all seg_AP50 从 0.9490 降到 0.9154，fragment seg_AP50 从 0.5799 降到 0.4761，MAE 从 0.6065 变成 1.0716。因此当前 p=0.3 Aug 判定失败，不能作为最终模型。  
> 后续应保留 B sep only 为主模型；如果继续探索 Aug，只尝试更弱版本 `p_aug=0.1` 和更温和遮挡 `overlap=(0.4,0.7)`。同时优先补对比实验、跨域泛化和可选 TTA。

