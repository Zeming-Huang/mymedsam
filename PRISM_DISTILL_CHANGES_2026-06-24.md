# PRISM 特权蒸馏改造与 SSCA 逻辑修复记录

日期: 2026-06-24
分支: dual
涉及文件: `tiny_vit_sam.py`、`enhanced_dual_modal.py`、`train_dual_modal.py`、`inference_3D.py`

---

## 0. 背景与动机

原 `fixed-prior-r2` 模型(PRISM 双模态 MedSAM,LUPI 设计:多模态训练、单模态推理)
存在两类问题:

1. **核心架构缺陷**: 训练与推理走完全不同的计算路径。训练时 decoder 吃的是
   `fusion(TRUS, MRI 引导特征)`,推理时该路径不存在,只能用
   `cross_modal_extractor(trus_feat, trus_feat)` 的自注意力凑数。结果整套 SSCA
   机制(位置先验、beta 切片选择、transition、candidate、depth)在推理时**完全被旁路**,
   特权信息(MRI)训练出来的东西推理时几乎用不上。

2. **SSCA 内部若干逻辑/数值问题**: 位置先验量级过弱、边界切片先验归一化错误、
   辅助损失二次加权、transition 无监督却参与门控、MMD 自指。

本次改动: 先修复 5 个 SSCA 内部问题,再用**特权蒸馏(Privileged Distillation / LUPI)**
重构训练-推理路径,使推理路径在训练时被真正优化,彻底消除 train/test mismatch。

---

## 1. SSCA 内部逻辑修复(`tiny_vit_sam.py`)

### 问题2: 位置先验量级过弱(已修)
- 现象: `content_logits = <desc,desc>/temperature`, temperature=0.1, 描述子已 L2 归一化,
  内容项量级达 ±10; 而固定高斯先验 `0.3*log(prior)` 中心-边缘差仅 ~1, 先验被淹没。
  且可学习 `relative_position_bias` 可抵消先验, 不可辨识。
- 修复: 新增可学习标量 `content_logit_scale`(log 参数化保证为正),
  把内容项缩放到与先验同量级: `scaled_content_logits = content_logits * content_logit_scale`。
- 位置: `SoftSliceCorrespondenceAttention.__init__` 新增 `content_logit_log_scale` 参数 +
  `content_logit_scale` property; forward 中用 `scaled_content_logits` 组装 logits。
- 新构造参数: `content_logit_scale_init=1.0`。

### 问题3: 边界切片先验归一化错误(已修)
- 现象: 固定先验在【整窗】归一化后再 mask 无效切片, 导致 apex/base 处概率质量被分给
  随后被 mask 的 padding 位置, 扭曲有效切片上的先验分布。
- 修复: `_position_logits` 新增 `valid_mask` 参数, 先按 `mri_valid_mask` 置零无效位置再归一化。
- 位置: `_position_logits(window_size, device, dtype, valid_mask=None)`;
  forward 调用处传入 `valid_mask=mri_valid_mask`。

### 问题5: transition 无监督却参与门控(已修)
- 现象: fixed-prior-r2 不传 transition_target、transition_loss_weight=0, transition_head
  无任何监督, 却仍通过 `neighbor_trust = reliability*(1-transition_score)` 影响融合门控,
  等于往门控塞无约束自由标量。
- 修复: 新增开关 `disable_transition_gate_without_supervision=True`(默认)。当
  `transition_target is None` 时, `neighbor_trust = reliability`(不乘 transition_score)。
- 位置: forward 中 `use_transition_in_gate` 判断。

### 问题6: MMD 对齐目标自指(已修)
- 现象: `mmd = mmd_loss(trus_feat, privileged_feat)`, 而 privileged_feat 是 trus_feat 经
  cross_modal_attn 生成的, 等于让 TRUS 对齐"自己生成的增强特征", 削弱跨模态域对齐含义;
  原始 MRI 特征 `mri_feat` 反而没进 MMD。
- 修复: 新增开关 `mmd_use_raw_mri_target=True`(默认), 改为对齐【原始 center MRI 特征】
  `mri_feat[:, S//2]`(未经 trus-attention)。
- 位置: `CrossModalFeatureExtractor.forward` 的 MMD 计算分支。

### 问题4: 辅助损失二次加权(已修)
- 现象: forward 返回 `total_aux = mmd + 已加权的(utility/transition/depth)`, 训练循环又对
  整体乘 `mmd_loss_weight(~0.1)`, 导致后三项被二次缩水 10 倍(对 D 系列/utility/transition
  消融是真 bug; 对 fixed-prior-r2 本身因后三项为 0 不暴雷)。
- 修复: 5D+return_loss 路径改为返回 **3 个值** `(fused_trus, mmd, aux_weighted_extra)`:
  - `mmd`: 纯 MMD, 由训练循环乘 `mmd_loss_weight`;
  - `aux_weighted_extra`: utility/transition/depth 的已加权和, 训练循环直接相加(不再二次乘)。
- 位置: `CrossModalFeatureExtractor.forward` 末尾 `total_aux` 重构。

---

## 2. 特权蒸馏重构(核心)

### 2.1 模型结构(`enhanced_dual_modal.py`)
- 新增 `student_adapter`: 残差式轻量模块 `F_student = trus_feat + adapter(trus_feat)`,
  两层 Conv(256→hidden→256)+GroupNorm+GELU。承担"模仿被 MRI 增强后特征"的容量,
  使 trus_feat 保持原始语义供 Teacher 的 SSCA 使用, 避免编码器被两个目标拉扯。
- 新增辅助方法 `_student_feature(trus_feat)`、`_decode(image_embedding, boxes)`。
- 新构造参数: `use_privileged_distillation=True`、`student_adapter_hidden=256`。

### 2.2 双路径 forward
- **训练**(training=True 且有 MRI): 同时计算
  - Teacher: `TRUS + 5切片MRI → SSCA → fusion → F_teacher → decoder → logits_T`
  - Student: `TRUS → student_adapter → F_student → decoder → logits_S`
  - 返回 dict: `{logits_student, iou_student, logits_teacher, iou_teacher,
    feat_student, feat_teacher, mmd_loss, aux_extra}`
- **推理/验证**(training=False): 只走 Student 路径 `F_student → decoder`,
  返回 `(low_res_masks, iou)`。**彻底删除原 `cross_modal_extractor(trus,trus)` 自注意力 hack**。

### 2.3 蒸馏损失(`train_dual_modal.py: compute_distillation_losses`)
```
L = L_seg(Student) + iou + ce                       # 主损失,作用在推理路径(修mismatch核心)
  + teacher_loss_weight * [L_seg(Teacher)+iou+ce]    # Teacher监督,保证蒸馏目标质量
  + distill_feat_weight * MSE(F_student, F_teacher.detach())     # 特征级蒸馏
  + distill_kd_weight * T^2 * BCE(logits_S/T, sigmoid(logits_T.detach()/T))  # logits KD
  + mmd_loss_weight * mmd + aux_extra                # 辅助(问题4修复后正确加权)
  + slice_corr_loss_weight * slice_corr_loss
```
- `F_teacher`/`logits_T` 均 detach, 防止 Student 通过拉低 Teacher 减小距离(防塌缩)。

### 2.4 新增 CLI 参数(`train_dual_modal.py`)
- `-use_privileged_distillation`(默认 True) / `-no_privileged_distillation`
- `-student_adapter_hidden`(默认 256)
- `-distill_feat_weight`(默认 1.0)
- `-distill_kd_weight`(默认 1.0)
- `-distill_kd_temp`(默认 2.0)
- `-teacher_loss_weight`(默认 1.0)

### 2.5 优化器
- `student_adapter` 参数已加入两个 optimizer 分支(freeze 分支用 lr; 非 freeze 分支单独 group, lr)。

---

## 3. 推理脚本对齐(`inference_3D.py`)
- `--prism_infer_mode` 新增 `student` 选项并设为**默认**:
  `image_embedding = model._student_feature(trus_feat)`, 与训练 Student 完全一致。
- 保留 `train_consistent`/`self_attn`/`zero_teacher_attn` 作为消融对比。

---

## 4. 验证结果
最小验证脚本(B=1,S=3, GPU)确认:
- 双路径 forward 返回结构正确, logits_student/teacher 形状 (1,1,256,256) 一致;
- 各损失有值: seg_s/seg_t/feat/kd/mmd 均正常;
- 梯度回流: student_adapter、cross_modal、decoder、content_logit_log_scale 都 >0;
- **推理路径 == student_adapter 路径, SSCA 未被调用**(mismatch 已消除的直接证据)。

---

## 5. 向后兼容性
- forward 返回值: 训练返回 dict(旧代码若解包 3-tuple 需走 `compute_distillation_losses`,
  已统一处理); 推理仍返回 `(logits, iou)` 2-tuple, validate_model 等无需改。
- `cross_modal_extractor` 5D+return_loss 返回 3 值, 已在 `enhanced_dual_modal` 兼容(len==3 判断)。
- 旧 checkpoint 无 `student_adapter`/`content_logit_log_scale`, 加载需 strict=False;
  student 推理模式必须用新训练的 checkpoint(adapter 需训练)。

---

## 6. 叙事建议(论文)
> 采用 LUPI 框架(Vapnik & Vashist), MRI 作为训练期特权信息。通过 SSCA 构建强 Teacher,
> 以特征+响应蒸馏(generalized distillation, Lopez-Paz et al.)将跨模态知识迁移到
> TRUS-only Student; 推理仅需 TRUS。
