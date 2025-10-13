# 快速评估指南

## 🚀 快速开始

### 1. 单模型评估

```bash
python quick_evaluate.py -pred_dir <预测结果目录> -output_csv <输出CSV文件>
```

**示例：**
```bash
# 评估现有预测结果
python quick_evaluate.py \
    -pred_dir ../data/predictions/npy \
    -output_csv results/evaluation_results.csv
```

### 2. 多模型比较

```bash
python quick_evaluate.py --compare -output_csv results/comparison.csv
```

## 📊 使用步骤

### 步骤1: 准备预测结果

确保你的预测结果目录包含NPZ文件，每个文件包含：
- `segs`: 3D分割结果 (Z, H, W)
- `gts`: 3D真实标签 (Z, H, W) 
- `spacing`: 体素间距

### 步骤2: 运行评估

```bash
# 单模型评估
python quick_evaluate.py \
    -pred_dir ../data/predictions/npy \
    -gt_dir ../data/npy/MR_Prostate/gts \
    -output_csv results/my_model_results.csv

# 多模型比较
python quick_evaluate.py --compare -output_csv results/model_comparison.csv
```

## 📈 评估指标

- **3D Dice系数**: 整体3D体积分割准确度
- **2D平均Dice**: 每个切片的平均分割准确度  
- **PZ Dice系数**: 外周带分割准确度
- **TZ Dice系数**: 移行带分割准确度

## 📁 输出文件

```
results/
├── my_model_results.csv          # 单模型详细结果
├── model_comparison.csv          # 多模型比较结果
└── Original_LiteMedSAM_results.csv  # 各模型单独结果
```

## 🔧 参数说明

| 参数 | 必需 | 默认值 | 说明 |
|------|------|--------|------|
| `-pred_dir` | ✓ | - | 预测结果目录 |
| `-gt_dir` | ✗ | `../data/npy/MR_Prostate/gts` | 真实标签目录 |
| `-output_csv` | ✓ | - | 输出CSV文件路径 |
| `--compare` | ✗ | False | 多模型比较模式 |

## 🎯 典型使用场景

### 场景1: 评估单个模型
```bash
python quick_evaluate.py \
    -pred_dir ../data/predictions/npy \
    -output_csv results/single_model.csv
```

### 场景2: 比较多个模型
```bash
python quick_evaluate.py --compare -output_csv results/comparison.csv
```

### 场景3: 评估特定目录
```bash
python quick_evaluate.py \
    -pred_dir /path/to/predictions \
    -gt_dir /path/to/ground_truth \
    -output_csv /path/to/results.csv
```

## 📊 结果解读

### 输出示例
```
模型: Fine_tuned_LiteMedSAM
描述: 微调后的Lite-MedSAM模型
病例数: 32
3D Dice: 0.9803 ± 0.0061
2D Dice: 0.9744 ± 0.0111
PZ Dice: 0.9481 ± 0.0182
TZ Dice: 0.9129 ± 0.2399
```

### Dice系数含义
- **0.9-1.0**: 优秀 (临床可用)
- **0.8-0.9**: 良好
- **0.7-0.8**: 一般
- **<0.7**: 需要改进

## 🛠️ 故障排除

### 常见问题

1. **找不到预测文件**
   ```
   警告: 预测目录不存在: /path/to/predictions
   ```
   - 检查预测目录路径是否正确
   - 确认目录中包含NPZ文件

2. **找不到真实标签文件**
   ```
   警告: 未找到 case_name 的真实标签文件，跳过。
   ```
   - 检查GT目录路径
   - 确认文件名格式匹配

3. **形状不匹配**
   ```
   警告: 预测和真实标签形状不匹配
   ```
   - 检查数据预处理是否一致
   - 确认NPZ文件格式正确

## 📝 注意事项

1. **数据格式**: 确保NPZ文件包含正确的键值
2. **文件命名**: GT文件命名格式为 `case_name-*.npy`
3. **内存使用**: 大文件可能需要较多内存
4. **结果保存**: 定期备份评估结果

## 🎉 快速测试

```bash
# 测试评估脚本
python quick_evaluate.py \
    -pred_dir ../data/predictions/npy \
    -output_csv test_results.csv

# 查看结果
cat test_results.csv
```

---

**开始评估吧！** 🚀
