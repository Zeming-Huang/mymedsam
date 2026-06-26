# 模型框架完整结构概览

## 一、数据预处理模块

### 1.1 数据格式转换

#### NIfTI → NPY 转换
```python
# nii to npy.py
# 功能：将3D NIfTI文件转换为2D切片的NPY格式
# 输入：TRUS/MRI的NIfTI文件
# 输出：每个病例的2D切片NPY文件
```

#### NPY → NPZ 转换
```python
# convert_npy_to_npz_for_inference.py
# 功能：将NPY切片转换为推理所需的NPZ格式
# 输出：包含imgs、gts、bboxes的NPZ文件
```

### 1.2 多模态数据预处理

#### 按通道处理MRI
```python
# pre_MR_by_channel.py
# 功能：将多通道MRI数据按通道分离处理
# 支持：病灶通道(channel_1/channel_2)单独处理
```

#### TRUS灰度转RGB
```python
# pre_grey_rgb.py
# 功能：将单通道灰度TRUS图像转换为3通道RGB
```

#### CT/MRI预处理
```python
# pre_CT_MR.py
# 功能：CT和MRI数据的标准化预处理
```

### 1.3 配对数据处理

```python
# utils/paired_dataset.py
# utils/efficient_paired_dataset.py
# 功能：TRUS和MRI配对数据加载器
# 特性：
# - 同时加载TRUS和MRI数据
# - 应用相同的数据增强(flip/rotate)
# - 自动提取bounding box
```

## 二、模型架构

### 2.1 基础模型：TinyViT-SAM

```python
# tiny_vit_sam.py
# 轻量级视觉Transformer
# 结构：
# - Patch Embedding
# - 4个Stage (embed_dims: 64, 128, 160, 320)
# - Window Attention
# - Local Conv
```

### 2.2 增强双模态模型

```python
# enhanced_dual_modal.py
# EnhancedDualModalMedSAM_Lite
# 核心组件：
# 1. TRUS Encoder (TinyViT)
# 2. MRI Encoder (TinyViT，可选共享权重)
# 3. Cross-Modal Attention Module
# 4. Adaptive Feature Fusion
# 5. Mask Decoder
# 6. Prompt Encoder
```

**跨模态注意力机制：**
- Query: TRUS特征
- Key/Value: MRI特征
- 实现：MRI特征引导TRUS特征学习

**特征融合策略：**
- 动态权重调节
- 自适应融合TRUS原始特征和增强特征

### 2.3 损失函数

```python
loss = seg_loss + ce_loss + iou_loss + 0.1 * mmd_loss

# seg_loss: 分割损失
# ce_loss: 交叉熵损失
# iou_loss: IoU损失
# mmd_loss: 最大均值差异损失(域对齐)
```

## 三、训练模块

### 3.1 单模态训练

```python
# train_one_gpu.py
# 功能：单GPU训练单模态模型
# 支持：原始MedSAM-Lite训练
```

### 3.2 双模态训练

```python
# train_dual_modal.py
# 功能：双模态模型训练
# 训练策略：
# 阶段1 (Epoch 1-5): 冻结encoder，训练跨模态模块
# 阶段2 (Epoch 6-20): 解冻TRUS encoder，联合训练

# 关键参数：
# - batch_size: 4 (双模态显存占用大)
# - lr: 0.0001 (双编码器需要更小学习率)
# - val_interval: 2
```

### 3.3 多GPU训练

```python
# train_multi_gpus.py
# 功能：多GPU分布式训练
```

### 3.4 交叉验证

```python
# cross_validation_10fold.py
# 功能：10折交叉验证
# 特性：自动划分数据、训练、评估

# split_10fold_cv.py
# 功能：数据划分
```

### 3.5 消融实验

```python
# run_all_ablation_experiments.py
# 功能：批量运行消融实验

# create_quality_based_5fold_ablation.py
# 功能：基于数据质量的5折消融实验
```

## 四、推理模块

### 4.1 2D推理

```python
# inference_2D.py
# 功能：单张切片推理
```

### 4.2 3D推理

```python
# inference_3D.py
# 功能：完整3D体积推理
# 流程：
# 1. 加载NPZ数据
# 2. 逐切片推理
# 3. 重建3D体积
# 4. 导出NIfTI文件

# 关键特性：
# - 支持双模态模型(推理时仅需TRUS)
# - 自动处理bounding box
# - 3D后处理(可选)
```

### 4.3 基线推理

```python
# inference_medsam_base_baseline.py
# 功能：MedSAM-Base基线推理
```

## 五、评估模块

### 5.1 基础评估

```python
# evaluate_models.py
# 功能：模型基础评估
# 指标：Dice, IoU, HD95

# simple_evaluate.py
# 功能：简化版评估

# flexible_evaluate.py
# 功能：灵活评估(支持自定义指标)
```

### 5.2 双模态评估

```python
# evaluate_dual_modal.py
# evaluate_dual_modal_efficient.py
# evaluate_all_dual_modal.py
# evaluate_all_dual_modal_versions.py
# 功能：双模态模型的全面评估
```

### 5.3 多基线比较

```python
# evaluate_baselines_5fold.py
# 功能：5折基线评估

# evaluate_nnunet_5fold.py
# 功能：nnUNet 5折评估
```

### 5.4 消融实验重评估

```python
# reevaluate_ablation_experiments.py
# 功能：重新评估消融实验结果

# reevaluate_dual_modal_for_table.py
# 功能：为表格重新评估双模态模型
```

## 六、高级分析模块

### 6.1 统计分析

```python
# statistical_analysis.py
# 功能：统计显著性检验
# 方法：Wilcoxon符号秩检验、Mann-Whitney U检验

# extract_evaluation_data_for_boxplot.py
# 功能：提取箱线图数据

# plot_comparison_boxplot.py
# 功能：绘制对比箱线图
# 特性：
# - 绝对性能对比
# - 差值分析(PRISM - nnUNet)
# - P值显示
# - 自定义字体和样式
```

### 6.2 切片深度分析

```python
# analyze_slice_depth_performance.py
# 功能：分析不同切片深度的性能
# 特性：
# - 相对深度计算(0-100%)
# - 解剖区域划分(Base, Mid-gland, Apex)
# - 深度相关性能曲线
```

### 6.3 鲁棒性分析

```python
# robustness_test_bbox_shift.py
# 功能：测试模型对bbox偏移的鲁棒性

# analyze_robustness_comparison.py
# 功能：鲁棒性对比分析
```

### 6.4 模型复杂度分析

```python
# analyze_model_complexity.py
# 功能：分析模型参数量和计算量
```

### 6.5 预测相似性分析

```python
# analyze_prediction_similarity.py
# 功能：分析不同模型预测的相似性
```

## 七、可视化模块

### 7.1 结果可视化

```python
# visualize_comparison.py
# 功能：对比可视化

# visualize_attention_maps.py
# 功能：注意力图可视化

# visualize_decision_boundary.py
# 功能：决策边界可视化

# viz-advanced.py
# 功能：高级3D可视化(全息堆叠)
```

### 7.2 箱线图可视化

```python
# plot_comparison_boxplot.py
# 功能：生成对比箱线图
# 输出：
# - 绝对性能对比图
# - 差值分析图
# - 统计报告
```

### 7.3 3D前列腺可视化

```python
# visualize_prostate_3D.py (新建)
# 功能：3D前列腺可视化
# 特性：
# - 3D表面渲染
# - 三个正交平面切片
# - 坐标平面贴合展示
```

## 八、工具模块

### 8.1 数据工具

```python
# utils/format_convert.py
# 功能：数据格式转换

# utils/pre_grey_rgb.py
# 功能：灰度转RGB

# utils/auto_bbox_detection.py
# 功能：自动检测bounding box
```

### 8.2 评估工具

```python
# utils/SurfaceDice.py
# 功能：表面Dice计算

# dice.py
# 功能：Dice系数计算
```

### 8.3 模型工具

```python
# utils/extract_weights.py
# 功能：提取模型权重

# utils/ckpt_convert.py
# 功能：检查点转换
```

## 九、工作流程

### 完整训练流程

```
1. 数据预处理
   ├─ NIfTI → NPY (nii to npy.py)
   ├─ 按通道处理 (pre_MR_by_channel.py)
   └─ NPY → NPZ (convert_npy_to_npz_for_inference.py)

2. 数据划分
   ├─ 10折划分 (split_10fold_cv.py)
   └─ 训练/验证划分 (split_train_val_65cases.py)

3. 模型训练
   ├─ 单模态 (train_one_gpu.py)
   ├─ 双模态 (train_dual_modal.py)
   └─ 交叉验证 (cross_validation_10fold.py)

4. 模型推理
   ├─ 3D推理 (inference_3D.py)
   └─ 导出NIfTI

5. 模型评估
   ├─ 基础评估 (evaluate_models.py)
   ├─ 双模态评估 (evaluate_dual_modal.py)
   └─ 基线比较 (evaluate_baselines_5fold.py)

6. 结果分析
   ├─ 统计分析 (statistical_analysis.py)
   ├─ 深度分析 (analyze_slice_depth_performance.py)
   ├─ 鲁棒性分析 (analyze_robustness_comparison.py)
   └─ 可视化 (plot_comparison_boxplot.py)
```

### 典型命令示例

**数据预处理：**
```bash
python "nii to npy.py" --input_dir ./data --output_dir ./data/npy
```

**双模态训练：**
```bash
python train_dual_modal.py \
  --trus_data_root ./data/npy/TRUS/train \
  --mri_data_root ./data/npy/MRI/train \
  --val_trus_data_root ./data/npy/TRUS/val \
  --val_mri_data_root ./data/npy/MRI/val \
  --pretrained_checkpoint lite_medsam.pth \
  --work_dir ./workdir/dual_modal \
  --num_epochs 20 \
  --batch_size 4 \
  --lr 0.0001
```

**3D推理：**
```bash
python inference_3D.py \
  --checkpoint ./workdir/dual_modal/best_model.pth \
  --data_root ./data/npy/TRUS/test \
  --pred_save_dir ./results/pred \
  --save_nii
```

**模型评估：**
```bash
python evaluate_dual_modal.py \
  --pred_dir ./results/pred \
  --gt_dir ./data/npy/TRUS/test/gts \
  --output_file ./results/evaluation.csv
```

**绘制箱线图：**
```bash
python plot_comparison_boxplot.py \
  --input_csv ./results/evaluation.csv \
  --output_dir ./results/plots \
  --figsize "12,6"
```

## 十、关键设计特点

### 10.1 跨模态知识蒸馏
- 训练时：MRI特征引导TRUS特征学习
- 推理时：仅需TRUS输入(与单模态速度相同)

### 10.2 自适应特征融合
- 动态调节MRI对TRUS的引导权重
- 根据任务难度自动调整

### 10.3 域对齐机制
- MMD损失缩小模态间特征分布差异
- 提高模型泛化能力

### 10.4 灵活的评估体系
- 支持多种指标(Dice, IoU, HD95, Sensitivity, Precision)
- 统计显著性检验
- 深度相关性能分析

### 10.5 完善的可视化
- 箱线图对比
- 3D前列腺可视化
- 注意力图分析
- 决策边界可视化

## 十一、文件结构总结

```
tinyMedSAM/
├── 数据预处理/ (nii to npy.py, pre_*.py, convert_*.py)
├── 模型定义/ (tiny_vit_sam.py, enhanced_dual_modal.py)
├── 训练脚本/ (train_*.py, cross_validation_*.py)
├── 推理脚本/ (inference_*.py)
├── 评估脚本/ (evaluate_*.py, reevaluate_*.py)
├── 分析脚本/ (analyze_*.py, statistical_analysis.py)
├── 可视化脚本/ (plot_*.py, visualize_*.py, viz-*.py)
├── 工具模块/ (utils/)
├── 配置文件/ (config/)
├── 工作目录/ (work_dir/, workdir/)
└── 结果目录/ (results/, ablation_*, baseline_*)
```

## 十二、技术亮点

1. **轻量级架构**：TinyViT基础，参数量小，推理速度快
2. **跨模态学习**：MRI引导TRUS特征学习，无需额外推理成本
3. **域对齐**：MMD损失缩小模态差异
4. **自适应融合**：动态权重调节
5. **全面评估**：多种指标+统计检验+深度分析
6. **完善可视化**：从2D箱线图到3D前列腺展示
7. **鲁棒性测试**：系统的鲁棒性分析框架
8. **可复现性**：完整的交叉验证和消融实验流程

---

**总结**：这是一个从数据预处理、模型训练、推理、评估到可视化的完整医学影像分割框架，特别针对前列腺TRUS图像分割，融合了跨模态学习、域对齐、自适应融合等先进技术，并配备了完善的分析和可视化工具。
