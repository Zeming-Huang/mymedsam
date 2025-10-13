#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
灵活的前列腺分割评估脚本 - 支持不同模型checkpoint
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm
import argparse
from utils.SurfaceDice import compute_dice_coefficient
from segment_anything import sam_model_registry
from tiny_vit_sam import TinyViT
import cv2
from skimage import transform

def resize_longest_side(image, target_length):
    """Resize image to target length while maintaining aspect ratio"""
    h, w = image.shape[:2]
    if h > w:
        new_h, new_w = target_length, int(w * target_length / h)
    else:
        new_h, new_w = int(h * target_length / w), target_length
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

def pad_image(image, target_size):
    """Pad image to target size"""
    h, w = image.shape[:2]
    pad_h = max(0, target_size - h)
    pad_w = max(0, target_size - w)
    padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
    return padded

def get_bbox(mask, bbox_shift=5):
    """Get bounding box from mask"""
    y_indices, x_indices = np.where(mask > 0)
    if len(x_indices) == 0 or len(y_indices) == 0:
        return np.array([0, 0, 1, 1])
    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)
    x_min = max(0, x_min - bbox_shift)
    y_min = max(0, y_min - bbox_shift)
    x_max = min(mask.shape[1], x_max + bbox_shift)
    y_max = min(mask.shape[0], y_max + bbox_shift)
    return np.array([x_min, y_min, x_max, y_max])

def medsam_inference(medsam_model, image_embedding, box, newh, neww, H, W):
    """MedSAM inference function"""
    box_torch = torch.as_tensor(box, dtype=torch.float, device=medsam_model.device)
    if len(box_torch.shape) == 0:
        box_torch = box_torch[None, ...]
    
    box_torch = box_torch[None, ...]  # (B, 4)
    
    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    
    low_res_masks, iou_predictions = medsam_model.mask_decoder(
        image_embeddings=image_embedding,
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )
    
    low_res_masks = low_res_masks.squeeze(1)
    medsam_seg = torch.sigmoid(low_res_masks)
    
    # Resize to original size
    medsam_seg = torch.nn.functional.interpolate(
        medsam_seg,
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    )
    
    medsam_seg = medsam_seg.squeeze(1).cpu().numpy()
    medsam_seg = (medsam_seg > 0.5).astype(np.uint8)
    
    return medsam_seg[0]

def load_model(checkpoint_path, device):
    """Load MedSAM model from checkpoint"""
    print(f"加载模型: {checkpoint_path}")
    
    # 检查checkpoint类型
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'model' in checkpoint:
        # 训练后的checkpoint，包含优化器状态等
        print("检测到训练后的checkpoint，提取模型权重...")
        model_state = checkpoint['model']
    else:
        # 纯模型权重
        print("检测到纯模型权重checkpoint...")
        model_state = checkpoint
    
    # 创建MedSAM模型
    medsam_model = sam_model_registry["medsam_lite"](checkpoint=None)
    
    # 加载权重
    try:
        medsam_model.load_state_dict(model_state)
        print("成功加载模型权重")
    except Exception as e:
        print(f"加载模型权重失败: {e}")
        print("尝试加载TinyViT权重...")
        
        # 尝试作为TinyViT权重加载
        tiny_vit = TinyViT(
            img_size=1024,
            in_chans=3,
            num_classes=1000,
            embed_dims=[64, 128, 160, 320],
            depths=[2, 2, 6, 2],
            num_heads=[2, 4, 5, 10],
            window_sizes=[7, 7, 14, 7],
            mlp_ratio=4.,
            drop_rate=0.,
            drop_path_rate=0.1,
            use_checkpoint=False,
            mbconv_expand_ratio=4.0,
            local_conv_size=3,
        )
        tiny_vit.load_state_dict(model_state)
        medsam_model.image_encoder = tiny_vit
    
    medsam_model.to(device)
    medsam_model.eval()
    
    return medsam_model

def inference_and_evaluate(data_root, checkpoint_path, output_dir, device='cuda:0'):
    """使用指定模型进行推理和评估"""
    
    device = torch.device(device)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    pred_dir = os.path.join(output_dir, "predictions")
    os.makedirs(pred_dir, exist_ok=True)
    
    # 加载模型
    medsam_model = load_model(checkpoint_path, device)
    
    # 获取所有NPZ文件
    npz_files = sorted(glob.glob(os.path.join(data_root, "*.npz")))
    print(f"找到 {len(npz_files)} 个NPZ文件")
    
    results = []
    
    for npz_file in tqdm(npz_files, desc="推理和评估中"):
        filename = os.path.basename(npz_file)
        case_name = filename.replace('.npz', '')
        
        try:
            # 加载数据
            data = np.load(npz_file)
            img_3d = data['imgs']  # (Z, H, W)
            gts_3d = data['gts']   # (Z, H, W)
            spacing = data.get('spacing', [1.0, 1.0, 1.0])
            
            print(f"处理 {case_name}: img shape={img_3d.shape}, gts shape={gts_3d.shape}")
            
            # 初始化分割结果
            segs_3d = np.zeros_like(gts_3d, dtype=np.uint8)
            
            # 对每个切片进行推理
            dice_scores = []
            for slice_idx in range(img_3d.shape[0]):
                img_slice = img_3d[slice_idx, :, :]  # (H, W)
                gt_slice = gts_3d[slice_idx, :, :]   # (H, W)
                
                # 将单通道图像转换为3通道
                img_3c = np.repeat(img_slice[:, :, None], 3, axis=-1)  # (H, W, 3)
                H, W = img_3c.shape[:2]
                
                # 预处理
                img_256 = resize_longest_side(img_3c, 256)
                newh, neww = img_256.shape[:2]
                img_256_norm = (img_256 - img_256.min()) / np.clip(
                    img_256.max() - img_256.min(), a_min=1e-8, a_max=None
                )
                img_256_padded = pad_image(img_256_norm, 256)
                img_256_tensor = torch.tensor(img_256_padded).float().permute(2, 0, 1).unsqueeze(0).to(device)
                
                # 获取图像嵌入
                with torch.no_grad():
                    image_embedding = medsam_model.image_encoder(img_256_tensor)
                
                # 获取边界框
                gt_2d = gt_slice > 0
                if np.any(gt_2d):
                    box = get_bbox(gt_2d, bbox_shift=5)
                    box = box[None, ...]  # (1, 4)
                    
                    # 推理
                    sam_mask = medsam_inference(medsam_model, image_embedding, box, (newh, neww), (H, W))
                    segs_3d[slice_idx, :, :] = sam_mask
                    
                    # 计算Dice
                    dice = compute_dice_coefficient(gt_2d, sam_mask > 0)
                    if not np.isnan(dice):
                        dice_scores.append(dice)
                else:
                    # 如果没有真实标签，跳过
                    continue
            
            # 保存预测结果
            pred_file = os.path.join(pred_dir, f"{case_name}.npz")
            np.savez_compressed(pred_file, segs=segs_3d, gts=gts_3d, spacing=spacing)
            
            # 计算整体3D Dice
            dice_3d = compute_dice_coefficient(gts_3d > 0, segs_3d > 0)
            
            # 计算切片平均Dice
            avg_dice_2d = np.mean(dice_scores) if dice_scores else 0.0
            
            # 计算PZ和TZ的Dice
            dice_pz = 0.0
            dice_tz = 0.0
            
            if np.any(gts_3d == 1):
                dice_pz = compute_dice_coefficient(gts_3d == 1, segs_3d == 1)
                if np.isnan(dice_pz):
                    dice_pz = 0.0
            
            if np.any(gts_3d == 2):
                dice_tz = compute_dice_coefficient(gts_3d == 2, segs_3d == 2)
                if np.isnan(dice_tz):
                    dice_tz = 0.0
            
            results.append({
                'case': case_name,
                'dice_3d': round(dice_3d, 4) if not np.isnan(dice_3d) else 0.0,
                'dice_2d_avg': round(avg_dice_2d, 4),
                'dice_pz': round(dice_pz, 4),
                'dice_tz': round(dice_tz, 4),
                'num_slices': len(dice_scores)
            })
            
            print(f"{case_name}: 3D Dice={dice_3d:.4f}, 2D Avg Dice={avg_dice_2d:.4f}, PZ Dice={dice_pz:.4f}, TZ Dice={dice_tz:.4f}")
            
        except Exception as e:
            print(f"处理 {case_name} 时出错: {e}")
            continue
    
    # 保存结果
    if results:
        df = pd.DataFrame(results)
        df = df.sort_values('case')
        
        # 保存CSV结果
        csv_file = os.path.join(output_dir, "evaluation_results.csv")
        df.to_csv(csv_file, index=False)
        
        # 打印统计信息
        print(f"\n评估完成！结果保存到: {csv_file}")
        print(f"预测结果保存到: {pred_dir}")
        print(f"总病例数: {len(results)}")
        print(f"3D Dice系数: {df['dice_3d'].mean():.4f} ± {df['dice_3d'].std():.4f}")
        print(f"2D平均Dice系数: {df['dice_2d_avg'].mean():.4f} ± {df['dice_2d_avg'].std():.4f}")
        print(f"PZ Dice系数: {df['dice_pz'].mean():.4f} ± {df['dice_pz'].std():.4f}")
        print(f"TZ Dice系数: {df['dice_tz'].mean():.4f} ± {df['dice_tz'].std():.4f}")
        
        return df
    else:
        print("没有成功处理的病例！")
        return None

def main():
    parser = argparse.ArgumentParser(description='灵活的前列腺分割评估脚本')
    parser.add_argument('-data_root', type=str, default='../data/npy/MR_Prostate',
                        help='数据根目录')
    parser.add_argument('-checkpoint', type=str, required=True,
                        help='模型checkpoint路径')
    parser.add_argument('-output_dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('-device', type=str, default='cuda:0',
                        help='设备 (cuda:0, cpu等)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("前列腺分割模型评估")
    print("=" * 60)
    print(f"数据目录: {args.data_root}")
    print(f"模型checkpoint: {args.checkpoint}")
    print(f"输出目录: {args.output_dir}")
    print(f"设备: {args.device}")
    print("=" * 60)
    
    # 运行评估
    results = inference_and_evaluate(
        data_root=args.data_root,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        device=args.device
    )

if __name__ == "__main__":
    main()
