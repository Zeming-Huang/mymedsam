#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评估示例脚本 - 展示如何使用模型评估器
"""

import os
import subprocess
import sys
from datetime import datetime

def run_evaluation_example():
    """运行评估示例"""
    
    print("=" * 80)
    print("模型评估示例")
    print("=" * 80)
    
    # 创建结果目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = f"results/evaluation_{timestamp}"
    os.makedirs(results_dir, exist_ok=True)
    
    print(f"结果将保存到: {results_dir}")
    
    # 示例1: 单模型评估
    print("\n示例1: 单模型评估")
    print("-" * 40)
    
    cmd1 = [
        sys.executable, "model_evaluator.py",
        "-pred_dir", "../data/predictions/npy",
        "-gt_dir", "../data/npy/MR_Prostate/gts",
        "-output_csv", os.path.join(results_dir, "single_model_results.csv"),
        "--model_name", "My_Model"
    ]
    
    print(f"运行命令: {' '.join(cmd1)}")
    try:
        result1 = subprocess.run(cmd1, capture_output=True, text=True, check=True)
        print("单模型评估完成！")
        print(result1.stdout)
    except subprocess.CalledProcessError as e:
        print(f"单模型评估失败: {e}")
        print(f"错误输出: {e.stderr}")
    
    # 示例2: 多模型比较
    print("\n示例2: 多模型比较")
    print("-" * 40)
    
    cmd2 = [
        sys.executable, "model_evaluator.py",
        "--compare",
        "-output_csv", os.path.join(results_dir, "model_comparison.csv")
    ]
    
    print(f"运行命令: {' '.join(cmd2)}")
    try:
        result2 = subprocess.run(cmd2, capture_output=True, text=True, check=True)
        print("多模型比较完成！")
        print(result2.stdout)
    except subprocess.CalledProcessError as e:
        print(f"多模型比较失败: {e}")
        print(f"错误输出: {e.stderr}")
    
    print(f"\n所有结果已保存到: {results_dir}")
    print("=" * 80)

def show_usage_examples():
    """显示使用示例"""
    
    print("=" * 80)
    print("模型评估器使用示例")
    print("=" * 80)
    
    print("\n1. 单模型评估:")
    print("   python model_evaluator.py \\")
    print("       -pred_dir ../data/predictions/npy \\")
    print("       -output_csv results/my_model.csv \\")
    print("       --model_name 'My_Model'")
    
    print("\n2. 多模型比较:")
    print("   python model_evaluator.py \\")
    print("       --compare \\")
    print("       -output_csv results/comparison.csv")
    
    print("\n3. 自定义GT目录:")
    print("   python model_evaluator.py \\")
    print("       -pred_dir /path/to/predictions \\")
    print("       -gt_dir /path/to/ground_truth \\")
    print("       -output_csv results/custom.csv")
    
    print("\n4. 快速评估现有预测:")
    print("   python quick_evaluate.py \\")
    print("       -pred_dir ../data/predictions/npy \\")
    print("       -output_csv results/quick.csv")
    
    print("\n5. 评估特定模型:")
    print("   # 首先运行推理生成预测结果")
    print("   python inference_2D.py -checkpoint work_dir/MedSAM/lite_medsam.pth -output_dir results/original")
    print("   # 然后评估预测结果")
    print("   python model_evaluator.py \\")
    print("       -pred_dir results/original/predictions \\")
    print("       -output_csv results/original_evaluation.csv \\")
    print("       --model_name 'Original_Model'")
    
    print("\n" + "=" * 80)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--examples":
        show_usage_examples()
    else:
        run_evaluation_example()
