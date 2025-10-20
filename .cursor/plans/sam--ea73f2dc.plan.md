<!-- ea73f2dc-2c3a-4399-854b-80e3c67344fc 295377ac-e9e3-459f-98d9-6521c9781ad3 -->
# MRI引导TRUS分割增强方案

## 核心思路

利用跨模态注意力机制和特征域对齐，让MRI的高质量特征引导TRUS的特征学习。通过MMD损失实现特征分布对齐，确保领域不变性。训练时双模态输入，推理时只需TRUS。

## 技术方案

### 1. 数据预处理

**创建配对数据加载器** (`paired_dataset.py`)

- 加载MRI和TRUS的.nii文件对
- 简单配准：将两者resize到相同尺寸 (256x256)
- 转换为.npz格式，包含：`trus_img`, `mri_img`, `gt_label`
- 数据增强时同时处理两个模态（保持一致的翻转/旋转）

**预处理脚本** (`preprocess_paired_data.py`)

```python
# 遍历MRI和TRUS的nii文件
# 通过文件名配对（如：patient001_mri.nii + patient001_trus.nii）
# 简单resize配准到256x256
# 保存为npz: {'trus': ..., 'mri': ..., 'gt': ...}
```

### 2. 跨模态注意力模块

**创建注意力融合模块** (`cross_modal_attention.py`)

```python
class CrossModalAttention(nn.Module):
    """
    MRI特征引导TRUS特征的跨模态注意力
    
    输入：
        trus_feat: TRUS特征 (B, C, H, W)
        mri_feat: MRI特征 (B, C, H, W)
    
    输出：
        enhanced_trus_feat: MRI引导增强后的TRUS特征
    """
    
    # Query: TRUS特征
    # Key, Value: MRI特征
    # 计算TRUS对MRI的注意力，提取有用信息
    
    def forward(self, trus_feat, mri_feat):
        # 1. 生成Q, K, V
        Q = self.query_conv(trus_feat)  # TRUS作为query
        K = self.key_conv(mri_feat)     # MRI作为key
        V = self.value_conv(mri_feat)   # MRI作为value
        
        # 2. 计算注意力权重
        attention = softmax(Q @ K^T / sqrt(d))
        
        # 3. 加权聚合MRI特征
        mri_guided_feat = attention @ V
        
        # 4. 融合到TRUS特征
        enhanced_feat = trus_feat + alpha * mri_guided_feat
        
        return enhanced_feat
```

### 3. 双模态MedSAM模型

**修改MedSAM_Lite** (`train_one_gpu.py`)

```python
class DualModalMedSAM_Lite(nn.Module):
    def __init__(self, ...):
        # 原有的SAM组件
        self.trus_encoder = image_encoder  # TRUS图像编码器
        self.mri_encoder = copy.deepcopy(image_encoder)  # MRI图像编码器
        
        # 跨模态注意力模块（多层）
        self.cross_attn_64 = CrossModalAttention(256)  # 64x64特征层
        self.cross_attn_32 = CrossModalAttention(512)  # 32x32特征层（如果有）
        
        # 原有组件
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        self.refine_net = SimpleRefineNet(...)
        
    def forward(self, trus_img, mri_img, boxes, training=True):
        # 1. 双模态编码
        trus_feat = self.trus_encoder(trus_img)  # (B, 256, 64, 64)
        
        if training or mri_img is not None:
            mri_feat = self.mri_encoder(mri_img)   # (B, 256, 64, 64)
        else:
            # 推理时无MRI：使用零向量或TRUS特征
            mri_feat = torch.zeros_like(trus_feat)
        
        # 2. 跨模态注意力增强
        enhanced_trus_feat = self.cross_attn_64(trus_feat, mri_feat)
        
        # 3. SAM解码（使用增强后的TRUS特征）
        sparse_emb, dense_emb = self.prompt_encoder(boxes=boxes)
        low_res_masks, iou_pred = self.mask_decoder(
            image_embeddings=enhanced_trus_feat,
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb
        )
        
        # 4. 精细分割（提取增强特征）
        src_feat = self.feature_extractor.features['src']
        refined_masks = self.refine_net(src_feat, ...)
        
        return low_res_masks, iou_pred, refined_masks
```

### 4. 训练策略

**修改数据加载** (`train_one_gpu.py`)

```python
# 新的配对数据集
paired_dataset = PairedNpyDataset(
    trus_root="path/to/trus",
    mri_root="path/to/mri",
    data_aug=True
)

# 训练循环
for batch in train_loader:
    trus_img = batch['trus']      # (B, 3, 256, 256)
    mri_img = batch['mri']        # (B, 3, 256, 256)
    gt = batch['gt']
    boxes = batch['boxes']
    
    # 双模态前向传播
    _, _, refined_pred = model(trus_img, mri_img, boxes, training=True)
    
    # 损失计算（与现有相同）
    loss = dice_loss + ce_loss + ...
```

**渐进训练方案**：

1. 阶段1（10 epochs）：冻结SAM，训练跨模态注意力 + refine_net
2. 阶段2（20 epochs）：解冻TRUS encoder，联合训练
3. 阶段3（20 epochs）：全模型微调

### 5. 推理适配

**推理时处理** (`inference_3D.py`)

```python
# 推理时只有TRUS数据
trus_img = load_trus_image(...)
mri_img = None  # 或 torch.zeros_like(trus_img)

# 模型自动处理（forward函数中判断training=False）
refined_masks = model(trus_img, mri_img, boxes, training=False)
```

### 6. 简单配准工具

**创建配准脚本** (`simple_registration.py`)

```python
def simple_affine_registration(mri_img, trus_img):
    """
    简单的仿射配准
    1. Resize到相同尺寸
    2. 归一化强度
    3. （可选）基于质心的平移对齐
    """
    # 使用scipy或SimpleITK实现简单配准
    # 或直接resize + 归一化
```

## 实现文件

1. `paired_dataset.py` - 配对数据加载器
2. `cross_modal_attention.py` - 跨模态注意力模块
3. `preprocess_paired_data.py` - 数据预处理脚本
4. `simple_registration.py` - 简单配准工具
5. 修改 `train_one_gpu.py` - 双模态训练逻辑
6. 修改 `inference_3D.py` - 推理时处理单模态

## 预期效果

- MRI的高质量特征引导TRUS特征学习
- 训练时双模态协同，推理时单模态独立
- Dice从0.61提升到0.75+（预期）
- 病灶边界更精确，小病灶检测更准确

## 关键优势

1. **训练时增强**：充分利用MRI的高质量信息
2. **推理时独立**：不依赖MRI数据
3. **渐进学习**：从MRI引导逐步过渡到TRUS自主
4. **模块化设计**：可以单独测试每个组件

### To-dos

- [ ] 创建数据预处理脚本，将MRI和TRUS的.nii文件转换为配对的.npz格式
- [ ] 实现CrossModalAttention模块，让MRI特征引导TRUS特征
- [ ] 创建PairedNpyDataset类，加载配对的MRI-TRUS数据
- [ ] 修改MedSAM_Lite为DualModalMedSAM_Lite，集成双编码器和跨模态注意力
- [ ] 更新训练循环，支持双模态输入和渐进训练策略
- [ ] 修改推理代码，在无MRI时使用零向量替代
- [ ] 测试双模态训练，评估Dice提升效果