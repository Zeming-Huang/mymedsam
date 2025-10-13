#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速评估脚本 - 基于现有的简单评估脚本
"""

import os
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm
import argparse
from utils.SurfaceDice import compute_dice_coefficient

def evaluate_predictions(pred_dir, gt_dir, output_csv):
    """评估预测结果"""
    
    print("开始评估预测结果...")
    
    # 获取预测文件
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.npz")))
    print(f"找到 {len(pred_files)} 个预测文件")
    
    results = []
    
    for pred_file in tqdm(pred_files, desc="评估中"):
        case_name = os.path.basename(pred_file).replace('.npz', '')
        
        try:
            # 加载预测结果
            pred_data = np.load(pred_file, allow_pickle=True)
            segs_3d = pred_data['segs']
            
            # 构造对应的真实标签路径
            # GT文件命名格式为 MR_Prostate_prostate_XX-YYY.npy
            # 查找所有对应的GT切片文件
            gt_npy_files = sorted(glob.glob(os.path.join(gt_dir, f'{case_name}-*.npy')))
            
            if not gt_npy_files:
                print(f"警告: 未找到 {case_name} 的真实标签文件，跳过。")
                continue
            
            # 加载所有GT切片并堆叠
            gt_slices = [np.load(f, allow_pickle=True) for f in gt_npy_files]
            gts_3d = np.stack(gt_slices, axis=0)  # (Z, H, W)
            
            # 处理形状不匹配的情况 - 将预测结果resize到真实标签的尺寸
            if segs_3d.shape != gts_3d.shape:
                print(f"调整 {case_name} 的预测结果尺寸: {segs_3d.shape} -> {gts_3d.shape}")
                # 使用skimage的resize函数来调整预测结果
                from skimage.transform import resize
                segs_3d_resized = np.zeros_like(gts_3d, dtype=np.uint8)
                for i in range(segs_3d.shape[0]):
                    # 对每个切片进行resize
                    segs_3d_resized[i] = resize(segs_3d[i], gts_3d[i].shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.uint8)
                segs_3d = segs_3d_resized
            
            print(f"处理 {case_name}: segs shape={segs_3d.shape}, gts shape={gts_3d.shape}")
            
            # 计算3D Dice
            dice_3d = compute_dice_coefficient(gts_3d > 0, segs_3d > 0)
            
            # 计算2D平均Dice
            dice_2d_scores = [compute_dice_coefficient(gts_3d[i] > 0, segs_3d[i] > 0) for i in range(gts_3d.shape[0])]
            dice_2d_avg = np.nanmean(dice_2d_scores)
            
            # 计算PZ和TZ的Dice
            dice_pz = compute_dice_coefficient(gts_3d == 1, segs_3d == 1)
            dice_tz = compute_dice_coefficient(gts_3d == 2, segs_3d == 2)
            
            results.append({
                'case': case_name,
                'dice_3d': np.round(dice_3d, 4) if not np.isnan(dice_3d) else 0.0,
                'dice_2d_avg': np.round(dice_2d_avg, 4) if not np.isnan(dice_2d_avg) else 0.0,
                'dice_pz': np.round(dice_pz, 4) if not np.isnan(dice_pz) else 0.0,
                'dice_tz': np.round(dice_tz, 4) if not np.isnan(dice_tz) else 0.0,
                'num_slices': segs_3d.shape[0]
            })
            
            print(f"{case_name}: 3D Dice={dice_3d:.4f}, 2D Avg Dice={dice_2d_avg:.4f}, PZ Dice={dice_pz:.4f}, TZ Dice={dice_tz:.4f}")
            
        except Exception as e:
            print(f"处理 {case_name} 时出错: {e}")
            continue
    
    if not results:
        print("没有成功评估的病例。")
        return None
    
    # 保存结果
    df = pd.DataFrame(results)
    df = df.sort_values('case')
    
    # 保存CSV
    output_dir = os.path.dirname(output_csv)
    os.makedirs(output_dir, exist_ok=True)
    df.to_csv(output_csv, index=False)
    
    # 打印统计信息
    print(f"\n评估完成！结果保存到: {output_csv}")
    print(f"总病例数: {len(df)}")
    print(f"3D Dice系数: {df['dice_3d'].mean():.4f} ± {df['dice_3d'].std():.4f}")
    print(f"2D平均Dice系数: {df['dice_2d_avg'].mean():.4f} ± {df['dice_2d_avg'].std():.4f}")
    print(f"PZ Dice系数: {df['dice_pz'].mean():.4f} ± {df['dice_pz'].std():.4f}")
    print(f"TZ Dice系数: {df['dice_tz'].mean():.4f} ± {df['dice_tz'].std():.4f}")
    
    return df

def compare_models(model_configs, gt_dir, output_dir):
    """比较多个模型"""
    
    print("=" * 80)
    print("多模型比较评估")
    print("=" * 80)
    
    comparison_results = []
    
    for i, config in enumerate(model_configs, 1):
        model_name = config['name']
        pred_dir = config['pred_dir']
        
        print(f"\n[{i}/{len(model_configs)}] 评估模型: {model_name}")
        print(f"预测目录: {pred_dir}")
        
        if not os.path.exists(pred_dir):
            print(f"警告: 预测目录不存在: {pred_dir}")
            continue
        
        # 评估当前模型
        output_csv = os.path.join(output_dir, f"{model_name}_results.csv")
        results = evaluate_predictions(pred_dir, gt_dir, output_csv)
        
        if results is not None:
            # 添加到比较结果
            comparison_results.append({
                'model': model_name,
                'description': config.get('description', ''),
                'dice_3d_mean': results['dice_3d'].mean(),
                'dice_3d_std': results['dice_3d'].std(),
                'dice_2d_mean': results['dice_2d_avg'].mean(),
                'dice_2d_std': results['dice_2d_avg'].std(),
                'dice_pz_mean': results['dice_pz'].mean(),
                'dice_pz_std': results['dice_pz'].std(),
                'dice_tz_mean': results['dice_tz'].mean(),
                'dice_tz_std': results['dice_tz'].std(),
                'num_cases': len(results),
                'results_file': output_csv
            })
    
    # 保存比较结果
    if comparison_results:
        comparison_df = pd.DataFrame(comparison_results)
        comparison_csv = os.path.join(output_dir, "model_comparison.csv")
        comparison_df.to_csv(comparison_csv, index=False)
        
        # 打印比较结果
        print(f"\n{'='*80}")
        print("模型比较结果")
        print(f"{'='*80}")
        
        for result in comparison_results:
            print(f"\n模型: {result['model']}")
            print(f"描述: {result['description']}")
            print(f"病例数: {result['num_cases']}")
            print(f"3D Dice: {result['dice_3d_mean']:.4f} ± {result['dice_3d_std']:.4f}")
            print(f"2D Dice: {result['dice_2d_mean']:.4f} ± {result['dice_2d_std']:.4f}")
            print(f"PZ Dice: {result['dice_pz_mean']:.4f} ± {result['dice_pz_std']:.4f}")
            print(f"TZ Dice: {result['dice_tz_mean']:.4f} ± {result['dice_tz_std']:.4f}")
            print("-" * 80)
        
        print(f"\n比较结果已保存到: {comparison_csv}")
        return comparison_df
    else:
        print("没有成功评估的模型！")
        return None

def main():
    parser = argparse.ArgumentParser(description='快速前列腺分割评估工具')
    parser.add_argument('-pred_dir', type=str, required=True,
                        help='预测结果目录')
    parser.add_argument('-gt_dir', type=str, default='../data/npy/MR_Prostate/gts',
                        help='真实标签目录')
    parser.add_argument('-output_csv', type=str, required=True,
                        help='输出CSV文件路径')
    parser.add_argument('--compare', action='store_true',
                        help='比较多个模型')
    
    args = parser.parse_args()
    
    if args.compare:
        # 多模型比较模式
        model_configs = [
            {
                'name': 'Original_LiteMedSAM',
                'pred_dir': '../data/predictions/npy',  # 原始模型的预测结果
                'description': '原始Lite-MedSAM模型（未微调）'
            },
            {
                'name': 'Fine_tuned_LiteMedSAM',
                'pred_dir': '../data/predictions/npy',  # 微调后模型的预测结果
                'description': '微调后的Lite-MedSAM模型'
            }
        ]
        
        output_dir = os.path.dirname(args.output_csv)
        os.makedirs(output_dir, exist_ok=True)
        
        compare_models(model_configs, args.gt_dir, output_dir)
    else:
        # 单模型评估模式
        print("=" * 60)
        print("前列腺分割模型评估")
        print("=" * 60)
        print(f"预测目录: {args.pred_dir}")
        print(f"真实标签目录: {args.gt_dir}")
        print(f"输出文件: {args.output_csv}")
        print("=" * 60)
        
        results = evaluate_predictions(args.pred_dir, args.gt_dir, args.output_csv)
        
        if results is not None:
            print(f"\n评估完成！详细结果保存在: {args.output_csv}")

if __name__ == "__main__":
    main()
