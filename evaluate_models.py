#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量评估不同模型的脚本
"""

import os
import subprocess
import sys
from datetime import datetime

def run_evaluation(checkpoint_path, model_name, data_root="../data/npy/MR_Prostate", device="cuda:0", dual_modal=False):
    """运行单个模型的评估"""
    
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/{model_name}_{timestamp}"
    
    # 构建命令
    cmd = [
        sys.executable, "inference_3D.py",
        "-data_root", data_root,
        "-pred_save_dir", output_dir,
        "-medsam_lite_checkpoint_path", checkpoint_path,
        "-device", device
    ]
    
    # 如果是双模态模型，添加双模态参数
    if dual_modal:
        cmd.append("--dual_modal")
    
    print(f"\n{'='*60}")
    print(f"评估模型: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"输出目录: {output_dir}")
    print(f"{'='*60}")
    
    try:
        # 运行评估
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print("评估成功完成！")
        print(result.stdout)
        return True, output_dir
    except subprocess.CalledProcessError as e:
        print(f"评估失败: {e}")
        print(f"错误输出: {e.stderr}")
        return False, None

def main():
    """主函数 - 定义要评估的模型列表"""
    
    # 定义要评估的模型
    models_to_evaluate = [
        {
            "name": "Dual_Modal_MedSAM",
            "checkpoint": "workdir/dual_modal_lesion_pretrained/dual_modal_best.pth",
            "description": "双模态MedSAM模型（MRI引导TRUS）",
            "dual_modal": True
        },
        {
            "name": "Single_Modal_TRUS",
            "checkpoint": "work_dir/MR_TRUS_MedSAM_Lite/medsam_lite_best_inference217.pth",
            "description": "单模态TRUS模型",
            "dual_modal": False
        }
    ]
    
    # 检查模型文件是否存在
    print("检查模型文件...")
    for model in models_to_evaluate:
        if not os.path.exists(model["checkpoint"]):
            print(f"警告: 模型文件不存在: {model['checkpoint']}")
        else:
            print(f"✓ 找到模型: {model['name']} - {model['checkpoint']}")
    
    print(f"\n准备评估 {len(models_to_evaluate)} 个模型...")
    
    # 创建结果汇总
    summary_results = []
    
    # 逐个评估模型
    for i, model in enumerate(models_to_evaluate, 1):
        print(f"\n[{i}/{len(models_to_evaluate)}] 开始评估: {model['name']}")
        print(f"描述: {model['description']}")
        
        success, output_dir = run_evaluation(
            checkpoint_path=model["checkpoint"],
            model_name=model["name"],
            data_root="E:\\ProstateCancer\\data\\npy\\TRUS_MRI_paired_val_lesion\\trus\\channel_1",
            device="cuda:0",
            dual_modal=model.get("dual_modal", False)
        )
        
        if success:
            # 读取结果
            csv_file = os.path.join(output_dir, "evaluation_results.csv")
            if os.path.exists(csv_file):
                import pandas as pd
                df = pd.read_csv(csv_file)
                
                summary_results.append({
                    "model": model["name"],
                    "description": model["description"],
                    "dice_3d_mean": df["dice_3d"].mean(),
                    "dice_3d_std": df["dice_3d"].std(),
                    "dice_2d_mean": df["dice_2d_avg"].mean(),
                    "dice_2d_std": df["dice_2d_avg"].std(),
                    "dice_pz_mean": df["dice_pz"].mean(),
                    "dice_pz_std": df["dice_pz"].std(),
                    "dice_tz_mean": df["dice_tz"].mean(),
                    "dice_tz_std": df["dice_tz"].std(),
                    "num_cases": len(df),
                    "output_dir": output_dir
                })
                
                print(f"✓ {model['name']} 评估完成")
            else:
                print(f"✗ {model['name']} 结果文件未找到")
        else:
            print(f"✗ {model['name']} 评估失败")
    
    # 打印汇总结果
    if summary_results:
        print(f"\n{'='*80}")
        print("评估结果汇总")
        print(f"{'='*80}")
        
        for result in summary_results:
            print(f"\n模型: {result['model']}")
            print(f"描述: {result['description']}")
            print(f"病例数: {result['num_cases']}")
            print(f"3D Dice: {result['dice_3d_mean']:.4f} ± {result['dice_3d_std']:.4f}")
            print(f"2D Dice: {result['dice_2d_mean']:.4f} ± {result['dice_2d_std']:.4f}")
            print(f"PZ Dice: {result['dice_pz_mean']:.4f} ± {result['dice_pz_std']:.4f}")
            print(f"TZ Dice: {result['dice_tz_mean']:.4f} ± {result['dice_tz_std']:.4f}")
            print(f"结果目录: {result['output_dir']}")
            print("-" * 80)
        
        # 保存汇总结果
        import pandas as pd
        summary_df = pd.DataFrame(summary_results)
        summary_file = f"results/model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        summary_df.to_csv(summary_file, index=False)
        print(f"\n汇总结果已保存到: {summary_file}")
    
    print(f"\n所有评估完成！")

if __name__ == "__main__":
    main()
