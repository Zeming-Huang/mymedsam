# PRISM 双模态 MedSAM 特权蒸馏 — 训练复盘总记录

日期: 2026-06-24
分支: `dual`
主模型: `fixed-prior-r2`(PRISM 双模态 MedSAM + 特权蒸馏)
关联文档: `PRISM_DISTILL_CHANGES_2026-06-24.md`(代码级改动明细)

---

## 1. 训练思路(Why)

### 1.1 任务设定
前列腺病灶分割。数据为配对的 **TRUS(经直肠超声)+ MRI**:
- **训练期**: TRUS 与 MRI 同时可用。
- **推理期**: 仅有 TRUS(MRI 在临床推理场景不可得)。

这是典型的 **LUPI(Learning Under Privileged Information,Vapnik & Vashist)** 设定:
MRI 是"特权信息",只在训练时存在。

### 1.2 原方案的根本缺陷
原 `fixed-prior-r2` 直接把 SSCA(Soft Slice Correspondence Attention)跨模态融合
搬到训练路径:`decoder( fusion(TRUS, MRI引导特征) )`。但推理时 MRI 不存在,
这条路径无法复现,只能退化成 `cross_modal_extractor(trus, trus)` 的自注意力凑数。

**后果**: 整套 SSCA 机制(位置先验 / beta 切片选择 / transition / depth)
在推理时被完全旁路,训练得到的特权知识推理时几乎用不上 —— train/test 路径不匹配。

### 1.3 解决思路:特权蒸馏(Privileged Distillation)
不再让推理依赖 MRI,而是把 MRI 知识**蒸馏**进一条 TRUS-only 的学生路径:

- **Teacher(训练专用)**: `TRUS + 5切片MRI → SSCA → fusion → decoder`,质量高但需 MRI。
- **Student(训练+推理共用)**: `TRUS → student_adapter(残差) → decoder`,只吃 TRUS。
- 训练时用 **特征级 + 响应级蒸馏** 让 Student 逼近 Teacher;推理时**只跑 Student**。

这样推理路径在训练中被真正优化,彻底消除 mismatch;论文叙事也自洽
(generalized distillation,Lopez-Paz et al.)。

---

## 2. 模型设置(What)

### 2.1 架构
| 组件 | 说明 |
|---|---|
| 编码器 | TinyViT(TRUS / MRI 各一,均加载单模态预训练权重) |
| Teacher 融合 | SSCA 跨模态注意力 + AdaptiveFusion,radius=2(5 切片 MRI 窗) |
| Student | `F_student = trus_feat + adapter(trus_feat)`,Conv(256→256→256)+GN+GELU |
| 解码器 | MedSAM-Lite mask decoder(prompt = bbox) |
| 对齐 | MMD(TRUS ↔ 原始 center MRI 特征) |

### 2.2 已修复的 5 个 SSCA 逻辑/数值问题
(详见 `PRISM_DISTILL_CHANGES_2026-06-24.md`,此处仅列要点)
1. **位置先验量级过弱** → 新增可学习 `content_logit_scale`,把内容项缩放到与先验同量级。
2. **边界切片先验归一化错误** → `_position_logits` 增 `valid_mask`,先 mask 无效切片再归一化。
3. **transition 无监督却参与门控** → 无监督时 `neighbor_trust = reliability`(不乘 transition)。
4. **辅助损失二次加权** → forward 返回 `(fused, mmd, aux_weighted_extra)`,训练循环不再二次乘权。
5. **MMD 自指** → 改为对齐原始 center MRI 特征 `mri_feat[:, S//2]`,而非自生成的增强特征。

### 2.3 损失函数
```
L = L_seg(Student) + iou + ce                                  # 主损失(推理路径)
  + teacher_loss_weight · [L_seg(Teacher)+iou+ce]              # Teacher 监督
  + distill_feat_weight · MSE(F_student, F_teacher.detach())   # 特征级蒸馏
  + distill_kd_weight · T² · BCE(logits_S/T, σ(logits_T.detach()/T))  # 响应级 KD
  + mmd_loss_weight · mmd + aux_extra                          # 辅助
```
Teacher 输出全部 `detach`,防止 Student 通过拉低 Teacher 来缩小蒸馏距离(防塌缩)。

### 2.4 关键超参(主配置 / 基线 E1)
| 类别 | 设置 |
|---|---|
| 蒸馏权重 | feat=1.0, kd=1.0, kd_temp=2.0, teacher=1.0 |
| SSCA | position_prior_weight=0.3, sigma=0.75, radius=2, max_window=7, transition_loss=0.0 |
| 优化 | lr=5.49e-4, weight_decay=8.09e-5, cosine 调度 |
| 损失权重 | seg=0.654, ce=1.214, iou=1.038, mmd=0.0504 |
| 训练 | batch=2, samples/epoch=512, num_epochs=100, early_stop patience=10, bbox_shift=3 |
| 加速 | 冻结编码器 + 特征缓存(`--cache_encoder_features`),mixed_precision |
| student_adapter_hidden | 256 |

### 2.5 推理设置(`inference_3D.py`)
`--prism_infer_mode student`(默认):`image_embedding = model._student_feature(trus_feat)`,
与训练 Student 路径完全一致。保留 `train_consistent / self_attn / zero_teacher_attn` 作消融。

---

## 3. 训练过程(How)

1. **代码改造与修复**: 先修 5 个 SSCA 问题,再加 student_adapter + 双路径 forward +
   蒸馏损失 + CLI 参数。
2. **最小验证(B=1,S=3,GPU)**: 确认双路径形状正确、各损失有梯度回流、
   **推理路径 == student 路径且 SSCA 未被调用**(mismatch 消除的直接证据)。
3. **特征缓存预热**: TRUS=3507 / MRI=3593 特征编码并缓存到
   `D:/ProstateCancerFeatureCache/ssca_experiments/radius_2`,后续实验复用、无需重编码。
4. **基线训练 E1**: 主配置训练,best epoch 11,early stopping 触发。
5. **OFAT 蒸馏权重快扫**: 围绕基线逐参数各扫 2 值,共 8 个实验,各 100 epoch + early stop,
   串行约 2 小时(单实验约 14 min,复用缓存)。

环境: conda `medsam`,解释器 `D:/anaconda/envs/medsam/python.exe`,
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

---

## 4. 结果(Results)

### 4.1 基线 E1(主模型,最终采用)
- **Best Val 2D Dice: 0.9328**(原 fixed-prior-r2: 0.9080,+0.0248)
- **Best Val 3D Dice: 0.9457**(原: 0.9354,+0.0103)
- best epoch=11,early stopping 触发。

### 4.2 OFAT 蒸馏权重扫描(Δ 相对基线 E1)
| 实验 | 改动 | 2D Dice | Δ2D | 3D Dice | Δ3D | best_ep |
|---|---|---|---|---|---|---|
| **E1_baseline** | feat/kd/temp/teacher=1/1/2/1 | **0.9328** | — | **0.9457** | — | 11 |
| scan_feat_0p5 | feat=0.5 | 0.9267 | -0.0061 | 0.9397 | -0.0060 | 12 |
| scan_feat_2p0 | feat=2.0 | 0.9330 | +0.0002 | 0.9409 | -0.0047 | 20 |
| scan_kd_0p5 | kd=0.5 | 0.9297 | -0.0031 | 0.9418 | -0.0039 | 12 |
| scan_kd_2p0 | kd=2.0 | 0.9287 | -0.0041 | 0.9458 | +0.0002 | 12 |
| scan_kd_temp_1p0 | temp=1.0 | 0.9314 | -0.0014 | 0.9444 | -0.0012 | 16 |
| scan_kd_temp_4p0 | temp=4.0 | 0.9354 | +0.0027 | 0.9410 | -0.0046 | 14 |
| scan_teacher_0p5 | teacher=0.5 | 0.9262 | -0.0066 | 0.9382 | -0.0075 | 12 |
| scan_teacher_2p0 | teacher=2.0 | 0.9279 | -0.0049 | 0.9420 | -0.0037 | 13 |

### 4.3 结论
- **基线接近 OFAT 局部最优**: 无任何扰动能同时提升 2D 和 3D;绝大多数两项皆降。
- 仅有两个单项小幅改进且均在噪声量级(temp=4.0 的 2D +0.0027 但 3D -0.0046;
  kd=2.0 的 3D +0.0002 但 2D -0.0041),不构成可靠提升。
- `teacher_loss_weight` 偏离 1.0 两侧均明显变差 → 1.0 是敏感甜点,不宜改动。
- `feat` / `kd` 降权一致掉点 → 两级蒸馏均起正作用。
- **决策: 保留基线配置 (1/1/2/1) 为最终主模型。**
- 遗留观察: best epoch 普遍偏早(11~20),提示后续可探查 LR/正则,但收益预期有限。

---

## 5. 关键文件清单(归档)

### 代码
| 文件 | 作用 |
|---|---|
| `tiny_vit_sam.py` | SSCA 实现 + 5 项逻辑修复 |
| `enhanced_dual_modal.py` | 双路径模型(Teacher/Student)、student_adapter、`_student_feature/_decode` |
| `train_dual_modal.py` | 蒸馏损失 `compute_distillation_losses` + 蒸馏 CLI 参数 |
| `inference_3D.py` | `student` 推理模式(默认) |
| `tools/run_ssca_experiments.py` | 主/消融实验命令构造器(group=main 为基线) |
| `tools/run_distill_weight_scan.py` | 本次 OFAT 蒸馏权重扫描脚本(8 实验 + 自动汇总) |

### 结果与权重
| 路径 | 内容 |
|---|---|
| `work_dir/prism_distill_main_20260624/E1_fixed_prior_r2_main/` | **基线主模型**(`dual_modal_best.pth` / `dual_modal_best_3d.pth`) |
| `work_dir/prism_distill_scan_20260624/` | 8 个扫描实验各自 work_dir + train.log |
| `work_dir/prism_distill_scan_20260624/scan_summary.csv` | 扫描汇总表(含 Δ 与 best_epoch) |
| `D:/ProstateCancerFeatureCache/ssca_experiments/radius_2/` | 冻结编码器特征缓存(TRUS/MRI) |
| 预训练权重 | `work_dir/channel_0_trus_single/`、`channel_0_mri_single/medsam_lite_best.pth` |

### 复现命令
```bash
# 基线主模型
D:/anaconda/envs/medsam/python.exe tools/run_ssca_experiments.py --group main --execute

# 蒸馏权重 OFAT 扫描(复用缓存)
D:/anaconda/envs/medsam/python.exe tools/run_distill_weight_scan.py --execute

# 仅重新汇总已有结果(不重训)
D:/anaconda/envs/medsam/python.exe tools/run_distill_weight_scan.py --summarize_only
```

---

## 6. 论文叙事建议
> 采用 LUPI 框架(Vapnik & Vashist),MRI 作为训练期特权信息。通过 SSCA 构建强 Teacher,
> 以特征级 + 响应级蒸馏(generalized distillation,Lopez-Paz et al.)将跨模态知识迁移到
> TRUS-only Student;推理仅需 TRUS。相比直接跨模态融合,本方案消除了 train/test 路径不匹配,
> 2D/3D Dice 分别从 0.9080/0.9354 提升至 0.9328/0.9457。
