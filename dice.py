import numpy as np
import matplotlib.pyplot as plt
from medpy.metric.binary import dc, hd
import os
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.patches as patches

def create_3d_subplots(fig, pred_3d, gt_3d, slice_data, avg_dice):
    """在现有图中添加3D可视化子图 (第三行)"""
    # 第三行: 3D可视化
    # 3D体积渲染
    ax1 = fig.add_subplot(3, 3, 7, projection='3d')
    
    # 创建3D网格 - 添加调试信息
    z, y, x = np.where(pred_3d > 0)
    print(f"预测数据点数: {len(z)}")
    if len(z) > 0:
        ax1.scatter(x, y, z, c='red', alpha=0.6, s=2, label='Prediction')
    
    z, y, x = np.where(gt_3d > 0)
    print(f"真实数据点数: {len(z)}")
    if len(z) > 0:
        ax1.scatter(x, y, z, c='blue', alpha=0.6, s=2, label='Ground Truth')
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z (Slices)')
    ax1.set_title('3D Volume Comparison')
    ax1.legend()
    
    # Dice变化曲线
    ax2 = fig.add_subplot(3, 3, 8)
    num_slices = len(slice_data)
    dice_values = [slice_data[i]['dice'] for i in range(num_slices)]
    
    ax2.plot(range(num_slices), dice_values, 'o-', linewidth=2, markersize=6, color='blue')
    ax2.axhline(y=avg_dice, color='red', linestyle='--', linewidth=2, label=f'Avg: {avg_dice:.4f}')
    ax2.fill_between(range(num_slices), dice_values, alpha=0.3, color='lightblue')
    
    ax2.set_xlabel('Slice Index')
    ax2.set_ylabel('Dice Score')
    ax2.set_title('Dice Score by Slice')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # 3D Dice热图
    ax3 = fig.add_subplot(3, 3, 9)
    dice_matrix = np.array(dice_values).reshape(1, -1)
    im = ax3.imshow(dice_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
    cbar.set_label('Dice Score')
    
    # 设置刻度
    ax3.set_xticks(range(0, num_slices, max(1, num_slices//8)))
    ax3.set_xticklabels([f'{i}' for i in range(0, num_slices, max(1, num_slices//8))])
    ax3.set_yticks([])
    ax3.set_xlabel('Slice Index')
    ax3.set_title('3D Dice Heatmap')
    
    # 在热图上标注数值
    for i, dice in enumerate(dice_values):
        ax3.text(i, 0, f'{dice:.3f}', ha='center', va='center', 
                color='white' if dice < 0.5 else 'black', fontsize=8)
    
    print(f"3D子图创建完成: 位置7,8,9")

def create_3d_visualization(pred_3d, gt_3d, slice_data, avg_dice):
    """创建3D可视化"""
    fig = plt.figure(figsize=(15, 5))
    
    # 1. 3D体积渲染
    ax1 = fig.add_subplot(131, projection='3d')
    
    # 创建3D网格
    z, y, x = np.where(pred_3d > 0)
    if len(z) > 0:
        ax1.scatter(x, y, z, c='red', alpha=0.6, s=1, label='预测')
    
    z, y, x = np.where(gt_3d > 0)
    if len(z) > 0:
        ax1.scatter(x, y, z, c='blue', alpha=0.6, s=1, label='真实')
    
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z (切片)')
    ax1.set_title('3D体积对比')
    ax1.legend()
    
    # 2. 切片序列展示
    ax2 = fig.add_subplot(132)
    
    # 创建所有切片的Dice热图
    num_slices = len(slice_data)
    dice_values = [slice_data[i]['dice'] for i in range(num_slices)]
    
    # 绘制Dice分数随切片变化
    ax2.plot(range(num_slices), dice_values, 'o-', linewidth=2, markersize=6, color='blue')
    ax2.axhline(y=avg_dice, color='red', linestyle='--', linewidth=2, label=f'平均: {avg_dice:.4f}')
    ax2.fill_between(range(num_slices), dice_values, alpha=0.3, color='lightblue')
    
    ax2.set_xlabel('切片索引')
    ax2.set_ylabel('Dice分数')
    ax2.set_title('Dice分数随切片变化')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)
    
    # 3. 3D Dice热图
    ax3 = fig.add_subplot(133)
    
    # 创建3D Dice热图 (每个切片的Dice分数)
    dice_matrix = np.array(dice_values).reshape(1, -1)
    im = ax3.imshow(dice_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    
    # 添加颜色条
    cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
    cbar.set_label('Dice分数')
    
    # 设置刻度
    ax3.set_xticks(range(0, num_slices, max(1, num_slices//8)))
    ax3.set_xticklabels([f'{i}' for i in range(0, num_slices, max(1, num_slices//8))])
    ax3.set_yticks([])
    ax3.set_xlabel('切片索引')
    ax3.set_title('3D Dice热图')
    
    # 在热图上标注数值
    for i, dice in enumerate(dice_values):
        ax3.text(i, 0, f'{dice:.3f}', ha='center', va='center', 
                color='white' if dice < 0.5 else 'black', fontsize=8)
    
    plt.tight_layout()
    plt.suptitle(f'3D分割效果可视化 - 平均Dice: {avg_dice:.4f}', fontsize=14, y=0.98)

def compare_and_visualize(pred_path, gt_path, pred_key='segs', gt_key='gts'):
    """
    加载预测和真实的分割掩码，计算Dice和HD，并进行可视化。

    参数:
    pred_path (str): 预测结果 .npz 文件的路径。
    gt_path (str): 真实标签 .npz 文件的路径。
    pred_key (str): 预测 .npz 文件中存储掩码数组的键名。
    gt_key (str): 真实 .npz 文件中存储掩码数组的键名。
    """
    # --- 1. 检查文件是否存在 ---
    if not os.path.exists(pred_path):
        print(f"错误：预测文件路径不存在 -> {pred_path}")
        return
    if not os.path.exists(gt_path):
        print(f"错误：真实文件路径不存在 -> {gt_path}")
        return

    try:
        # --- 2. 加载 NPZ 文件 ---
        print("正在加载文件...")
        pred_npz = np.load(pred_path)
        gt_npz = np.load(gt_path)

        # 检查预测文件中的键是否存在
        if pred_key not in pred_npz.files:
            print(f"错误：在预测文件 '{pred_path}' 中找不到键 '{pred_key}'。")
            print(f"文件中可用的键为: {pred_npz.files}")
            return
        # 检查真实文件中的键是否存在
        if gt_key not in gt_npz.files:
            print(f"错误：在真实文件 '{gt_path}' 中找不到键 '{gt_key}'。")
            print(f"文件中可用的键为: {gt_npz.files}")
            return
            
        pred_mask = pred_npz[pred_key]
        gt_mask = gt_npz[gt_key]

        print(f"掩码加载成功，形状为: Pred{pred_mask.shape}, GT{gt_mask.shape}")

        # --- 3. 计算所有切片的指标 ---
        if pred_mask.ndim > 2:
            # 3D数据，计算所有切片
            slice_dices = []
            slice_hds = []
            slice_data = []  # 存储每个切片的数据
            
            for i in range(pred_mask.shape[0]):
                pred_slice = pred_mask[i].astype(bool)
                gt_slice = gt_mask[i].astype(bool)
                
                if np.sum(pred_slice) == 0 or np.sum(gt_slice) == 0:
                    dice_score = dc(pred_slice, gt_slice)
                    hausdorff_dist = float('inf')
                else:
                    dice_score = dc(pred_slice, gt_slice)
                    hausdorff_dist = hd(pred_slice, gt_slice)
                
                slice_dices.append(dice_score)
                slice_hds.append(hausdorff_dist)
                slice_data.append({
                    'index': i,
                    'dice': dice_score,
                    'hd': hausdorff_dist,
                    'pred': pred_slice,
                    'gt': gt_slice
                })
                print(f"切片 {i}: Dice={dice_score:.4f}, HD={hausdorff_dist:.4f}")
            
            # 计算平均指标
            dice_score = np.mean(slice_dices)
            hausdorff_dist = np.mean([h for h in slice_hds if h != float('inf')])
            print(f"\n所有切片平均:")
            print(f"Dice Similarity Coefficient (DSC): {dice_score:.4f}")
            print(f"Hausdorff Distance (HD): {hausdorff_dist:.4f}")
            
            # 找到最佳切片
            best_slice_idx = np.argmax(slice_dices)
            best_slice = slice_data[best_slice_idx]
            print(f"\n最佳切片: 第{best_slice_idx}层, Dice={best_slice['dice']:.4f}")
            
            # 保存原始3D数据用于后续判断
            original_pred_mask = pred_mask.copy()
            original_gt_mask = gt_mask.copy()
        else:
            # 2D数据，直接计算
            pred_mask = pred_mask.astype(bool)
            gt_mask = gt_mask.astype(bool)
            
            if np.sum(pred_mask) == 0 or np.sum(gt_mask) == 0:
                dice_score = dc(pred_mask, gt_mask)
                hausdorff_dist = float('inf')
            else:
                dice_score = dc(pred_mask, gt_mask)
                hausdorff_dist = hd(pred_mask, gt_mask)
            
            print(f"计算完成:")
            print(f"Dice Similarity Coefficient (DSC): {dice_score:.4f}")
            print(f"Hausdorff Distance (HD): {hausdorff_dist:.4f}")

        # --- 5. 创建可视化 ---
        if 'slice_data' in locals() and len(slice_data) > 0:
            # 3D数据: 显示最佳切片和平均结果
            fig, axes = plt.subplots(3, 3, figsize=(18, 15))
            
            # 第一行: 最佳切片
            best_slice = slice_data[best_slice_idx]
            best_pred = best_slice['pred']
            best_gt = best_slice['gt']
            
            # 创建最佳切片的叠加图
            best_overlay = np.zeros((*best_pred.shape, 3), dtype=np.uint8)
            tp = np.logical_and(best_pred, best_gt)
            fn = np.logical_and(~best_pred, best_gt)
            fp = np.logical_and(best_pred, ~best_gt)
            best_overlay[tp] = [255, 255, 0]  # 黄色
            best_overlay[fn] = [0, 255, 0]    # 绿色
            best_overlay[fp] = [255, 0, 0]    # 红色
            
            axes[0, 0].imshow(best_gt, cmap='gray')
            axes[0, 0].set_title(f'最佳切片 GT (第{best_slice_idx}层)', fontsize=14)
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(best_pred, cmap='gray')
            axes[0, 1].set_title(f'最佳切片 预测 (Dice={best_slice["dice"]:.4f})', fontsize=14)
            axes[0, 1].axis('off')
            
            axes[0, 2].imshow(best_overlay)
            axes[0, 2].set_title('最佳切片 叠加 (TP:黄, FN:绿, FP:红)', fontsize=14)
            axes[0, 2].axis('off')
            
            # 第二行: 平均结果统计
            axes[1, 0].bar(range(len(slice_dices)), slice_dices, color='skyblue', alpha=0.7)
            axes[1, 0].axhline(y=dice_score, color='red', linestyle='--', linewidth=2, label=f'平均: {dice_score:.4f}')
            axes[1, 0].set_title('各切片Dice分数', fontsize=14)
            axes[1, 0].set_xlabel('切片索引')
            axes[1, 0].set_ylabel('Dice分数')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # 显示统计信息
            stats_text = f"""统计信息:
平均Dice: {dice_score:.4f}
最高Dice: {max(slice_dices):.4f}
最低Dice: {min(slice_dices):.4f}
标准差: {np.std(slice_dices):.4f}
最佳切片: 第{best_slice_idx}层"""
            
            axes[1, 1].text(0.1, 0.5, stats_text, transform=axes[1, 1].transAxes, 
                          fontsize=12, verticalalignment='center',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.5))
            axes[1, 1].set_title('统计摘要', fontsize=14)
            axes[1, 1].axis('off')
            
            # 显示所有切片的Dice分数列表
            slice_info = "\n".join([f"切片{i}: {d:.4f}" for i, d in enumerate(slice_dices)])
            axes[1, 2].text(0.05, 0.95, slice_info, transform=axes[1, 2].transAxes, 
                          fontsize=10, verticalalignment='top',
                          bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.5))
            axes[1, 2].set_title('各切片详情', fontsize=14)
            axes[1, 2].axis('off')
            
            # 设置总标题
            fig.suptitle(f'3D分割结果分析 - 平均Dice: {dice_score:.4f} | 最佳切片: 第{best_slice_idx}层', fontsize=16)
            
            # 在现有图中添加3D可视化 (第三行)
            # 重新构建3D数据用于3D可视化
            pred_3d = np.array([slice_data[i]['pred'] for i in range(len(slice_data))])
            gt_3d = np.array([slice_data[i]['gt'] for i in range(len(slice_data))])
            
            print(f"3D数据构建: pred_3d形状={pred_3d.shape}, gt_3d形状={gt_3d.shape}")
            print(f"预测数据非零点数: {np.sum(pred_3d > 0)}")
            print(f"真实数据非零点数: {np.sum(gt_3d > 0)}")
            
            # 创建3D可视化子图 (第三行)
            create_3d_subplots(fig, pred_3d, gt_3d, slice_data, dice_score)
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.show()
            
        else:
            # 2D数据: 原有可视化
            overlay = np.zeros((*pred_mask.shape, 3), dtype=np.uint8)
            tp = np.logical_and(pred_mask, gt_mask)
            fn = np.logical_and(~pred_mask, gt_mask)
            fp = np.logical_and(pred_mask, ~gt_mask)
            overlay[tp] = [255, 255, 0]
            overlay[fn] = [0, 255, 0]
            overlay[fp] = [255, 0, 0]

            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            axes[0].imshow(gt_mask, cmap='gray')
            axes[0].set_title('Ground Truth Mask', fontsize=16)
            axes[0].axis('off')
            axes[1].imshow(pred_mask, cmap='gray')
            axes[1].set_title('Prediction Mask', fontsize=16)
            axes[1].axis('off')
            axes[2].imshow(overlay)
            axes[2].set_title('Overlay (TP: Yellow, FN: Green, FP: Red)', fontsize=16)
            axes[2].axis('off')
            fig.suptitle(f'Dice: {dice_score:.4f} | HD: {hausdorff_dist:.4f}', fontsize=20)
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.show()

    except FileNotFoundError as e:
        print(f"文件未找到错误: {e}")
    except Exception as e:
        print(f"发生未知错误: {e}")


# --- 主程序入口 ---
if __name__ == '__main__':
    # 请在这里替换为您的实际文件路径
    # 注意：Windows路径中的反斜杠 `\` 最好写成 `\\` 或者在字符串前加 `r`
    prediction_file_path = r"E:\ProstateCancer\MedSam\tinyMedSAM\results\channel_0_dual_modal_extended\channel_0\TRUS_Prostate_case000068.npz"
    ground_truth_file_path = r"E:\ProstateCancer\data\npy\TRUS_MRI_paired_val_lesion\trus\channel_0\TRUS_Prostate_case000068.npz"

    # 调用函数进行比较和可视化
    # 根据您的文件，预测键是 'segs'，真实标签键是 'gts'
    compare_and_visualize(prediction_file_path, ground_truth_file_path, pred_key='segs', gt_key='gts')