#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化对比脚本
对比单模态和双模态的分割结果
"""

import numpy as np
import matplotlib.pyplot as plt
from os.path import join, basename
from glob import glob
import argparse
import cv2

def load_prediction_results(pred_dir):
    """加载预测结果"""
    results = {}
    pred_files = sorted(glob(join(pred_dir, '**', '*.npz'), recursive=True))
    
    for pred_file in pred_files:
        case_name = basename(pred_file).split('.')[0]
        data = np.load(pred_file)
        results[case_name] = {
            'segs': data['segs'],
            'gts': data['gts']
        }
    
    return results

def visualize_case_comparison(single_modal_results, dual_modal_results, case_name, save_dir):
    """可视化单个病例的对比"""
    if case_name not in single_modal_results or case_name not in dual_modal_results:
        print(f"警告: 病例 {case_name} 在某个结果中不存在")
        return
    
    single_data = single_modal_results[case_name]
    dual_data = dual_modal_results[case_name]
    
    # 选择中间切片进行可视化
    mid_slice = single_data['segs'].shape[0] // 2
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 原始图像 (使用双模态的GT作为参考)
    img_slice = dual_data['gts'][mid_slice]
    
    # 第一行: 单模态结果
    axes[0, 0].imshow(img_slice, cmap='gray')
    axes[0, 0].set_title(f'原始图像 - {case_name}')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(img_slice, cmap='gray')
    axes[0, 1].imshow(single_data['gts'][mid_slice], alpha=0.5, cmap='Reds')
    axes[0, 1].set_title('单模态 - 真实标签')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(img_slice, cmap='gray')
    axes[0, 2].imshow(single_data['segs'][mid_slice], alpha=0.5, cmap='Blues')
    axes[0, 2].set_title('单模态 - 预测结果')
    axes[0, 2].axis('off')
    
    # 第二行: 双模态结果
    axes[1, 0].imshow(img_slice, cmap='gray')
    axes[1, 0].set_title('原始图像')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(img_slice, cmap='gray')
    axes[1, 1].imshow(dual_data['gts'][mid_slice], alpha=0.5, cmap='Reds')
    axes[1, 1].set_title('双模态 - 真实标签')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(img_slice, cmap='gray')
    axes[1, 2].imshow(dual_data['segs'][mid_slice], alpha=0.5, cmap='Greens')
    axes[1, 2].set_title('双模态 - 预测结果')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(join(save_dir, f'{case_name}_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='可视化对比单模态和双模态结果')
    parser.add_argument('-single_modal_dir', type=str, required=True, help='单模态预测结果目录')
    parser.add_argument('-dual_modal_dir', type=str, required=True, help='双模态预测结果目录')
    parser.add_argument('-save_dir', type=str, default='./comparison_visualizations', help='保存目录')
    parser.add_argument('-num_cases', type=int, default=5, help='可视化的病例数量')
    
    args = parser.parse_args()
    
    # 创建保存目录
    import os
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 加载结果
    print("加载单模态结果...")
    single_modal_results = load_prediction_results(args.single_modal_dir)
    
    print("加载双模态结果...")
    dual_modal_results = load_prediction_results(args.dual_modal_dir)
    
    # 获取共同病例
    common_cases = set(single_modal_results.keys()) & set(dual_modal_results.keys())
    print(f"找到 {len(common_cases)} 个共同病例")
    
    # 可视化前几个病例
    cases_to_visualize = list(common_cases)[:args.num_cases]
    
    for case_name in cases_to_visualize:
        print(f"可视化病例: {case_name}")
        visualize_case_comparison(single_modal_results, dual_modal_results, case_name, args.save_dir)
    
    print(f"对比可视化已保存到: {args.save_dir}")

if __name__ == '__main__':
    main()
