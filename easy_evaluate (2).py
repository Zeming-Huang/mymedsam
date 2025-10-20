#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于现有推理脚本的简化评估工具
"""

import os
import glob
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import argparse
from utils.SurfaceDice import compute_dice_coefficient
import subprocess
import sys

def run_inference_with_model(data_root, checkpoint_path, output_dir, device='cuda:0'):
    """使用指定模型运行推理"""
    
    print(f"使用模型 {checkpoint_path} 进行推理...")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 使用现有的inference_2D.py脚本
    cmd = [
        sys.executable, "inference_2D.py",
        "-data_root", data_root,
        "-checkpoint", checkpoint_path,
        "-output_dir", output_dir,
        "-device", device
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("推理完成！")
        return True
    except subprocess.CalledProcessError as e:
        print(f"推理失败: {e}")
        print(f"错误输出: {e.stderr}")
        return False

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
            # 假设GT文件在gt_dir中，文件名格式为 case_name-*.npy
            gt_base_name = case_name.replace('MR_Prostate_', '')  # 例如: prostate_00
            
            # 查找所有对应的GT切片文件
            gt_npy_files = sorted(glob.glob(os.path.join(gt_dir, f'{gt_base_name}-*.npy')))
            
            if not gt_npy_files:
                print(f"警告: 未找到 {case_name} 的真实标签文件，跳过。")
                continue
            
            # 加载所有GT切片并堆叠
            gt_slices = [np.load(f, allow_pickle=True) for f in gt_npy_files]
            gts_3d = np.stack(gt_slices, axis=0)  # (Z, H, W)
            
            # 确保形状匹配
            if segs_3d.shape != gts_3d.shape:
                print(f"警告: {case_name} 的预测和真实标签形状不匹配。预测: {segs_3d.shape}, 真实标签: {gts_3d.shape}。跳过。")
                continue
            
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

def main():
    parser = argparse.ArgumentParser(description='简化的前列腺分割评估工具')
    parser.add_argument('-data_root', type=str, default='../data/npy/MR_Prostate',
                        help='数据根目录')
    parser.add_argument('-checkpoint', type=str, required=True,
                        help='模型checkpoint路径')
    parser.add_argument('-output_dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('-gt_dir', type=str, default='../data/npy/MR_Prostate/gts',
                        help='真实标签目录')
    parser.add_argument('-device', type=str, default='cuda:0',
                        help='设备 (cuda:0, cpu等)')
    parser.add_argument('--skip_inference', action='store_true',
                        help='跳过推理，直接评估现有预测结果')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("前列腺分割模型评估工具")
    print("=" * 60)
    print(f"数据目录: {args.data_root}")
    print(f"模型checkpoint: {args.checkpoint}")
    print(f"输出目录: {args.output_dir}")
    print(f"真实标签目录: {args.gt_dir}")
    print(f"设备: {args.device}")
    print("=" * 60)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 推理阶段
    if not args.skip_inference:
        print("\n步骤1: 运行推理...")
        success = run_inference_with_model(
            data_root=args.data_root,
            checkpoint_path=args.checkpoint,
            output_dir=args.output_dir,
            device=args.device
        )
        
        if not success:
            print("推理失败，退出评估")
            return
    else:
        print("\n跳过推理步骤，直接评估现有预测结果...")
    
    # 评估阶段
    print("\n步骤2: 评估预测结果...")
    pred_dir = os.path.join(args.output_dir, "predictions")
    output_csv = os.path.join(args.output_dir, "evaluation_results.csv")
    
    results = evaluate_predictions(pred_dir, args.gt_dir, output_csv)
    
    if results is not None:
        print(f"\n评估完成！详细结果保存在: {output_csv}")

if __name__ == "__main__":
    main()
