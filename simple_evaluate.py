#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单的前列腺分割评估脚本 - 只计算Dice系数
"""

import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils.SurfaceDice import compute_dice_coefficient

def evaluate_prostate_dice(pred_dir, output_csv):
    """
    评估前列腺分割结果 - 只计算Dice系数
    
    Args:
        pred_dir: 预测结果目录 (包含.npz文件)
        output_csv: 输出CSV文件路径
    """
    
    # 获取所有预测文件
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.npz")))
    print(f"找到 {len(pred_files)} 个预测文件")
    
    results = []
    
    for pred_file in tqdm(pred_files, desc="评估中"):
        # 获取文件名
        filename = os.path.basename(pred_file)
        case_name = filename.replace('.npz', '')
        
        try:
            # 加载预测结果
            pred_data = np.load(pred_file)
            segs_3d = pred_data['segs']  # 3D分割结果 (Z, H, W)
            gts_3d = pred_data['gts']    # 3D真实标签 (Z, H, W)
            
            print(f"处理 {case_name}: segs shape={segs_3d.shape}, gts shape={gts_3d.shape}")
            
            # 计算整体3D Dice系数
            dice_3d = compute_dice_coefficient(gts_3d > 0, segs_3d > 0)
            
            # 计算每个切片的Dice系数
            dice_scores = []
            for slice_idx in range(segs_3d.shape[0]):
                seg_slice = segs_3d[slice_idx, :, :]
                gt_slice = gts_3d[slice_idx, :, :]
                
                dice = compute_dice_coefficient(gt_slice > 0, seg_slice > 0)
                if not np.isnan(dice):
                    dice_scores.append(dice)
            
            # 计算切片级别的平均Dice
            avg_dice_2d = np.mean(dice_scores) if dice_scores else 0.0
            
            # 计算每个标签类别的Dice
            dice_pz = 0.0
            dice_tz = 0.0
            
            # PZ (标签1)
            if np.any(gts_3d == 1):
                dice_pz = compute_dice_coefficient(gts_3d == 1, segs_3d == 1)
                if np.isnan(dice_pz):
                    dice_pz = 0.0
            
            # TZ (标签2)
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
        df.to_csv(output_csv, index=False)
        
        # 打印统计信息
        print(f"\n评估完成！结果保存到: {output_csv}")
        print(f"总病例数: {len(results)}")
        print(f"3D Dice系数: {df['dice_3d'].mean():.4f} ± {df['dice_3d'].std():.4f}")
        print(f"2D平均Dice系数: {df['dice_2d_avg'].mean():.4f} ± {df['dice_2d_avg'].std():.4f}")
        print(f"PZ Dice系数: {df['dice_pz'].mean():.4f} ± {df['dice_pz'].std():.4f}")
        print(f"TZ Dice系数: {df['dice_tz'].mean():.4f} ± {df['dice_tz'].std():.4f}")
        
        return df
    else:
        print("没有成功处理的病例！")
        return None

if __name__ == "__main__":
    # 设置路径
    pred_dir = "../data/predictions/npy"  # NPZ预测结果目录
    output_csv = "results/prostate_dice_evaluation.csv"
    
    # 创建输出目录
    os.makedirs("results", exist_ok=True)
    
    # 运行评估
    print("开始评估NPZ格式的预测结果...")
    results = evaluate_prostate_dice(pred_dir, output_csv)
