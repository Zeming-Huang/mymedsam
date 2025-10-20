# -*- coding: utf-8 -*-
# %% import packages
# pip install connected-components-3d
import numpy as np
import SimpleITK as sitk
import os
from skimage import transform
from tqdm import tqdm
import cc3d
from collections import defaultdict

join = os.path.join

# convert nii image to npz files, including original image and corresponding masks
modality = "TRUS"  # MRI模态
anatomy = "Prostate"  # 前列腺
img_name_suffix = ".nii.gz"  # 图像文件后缀
gt_name_suffix = ".nii.gz"  # 标签文件后缀
prefix = modality + "_" + anatomy + "_"

# 修改为您的实际数据路径 - MRI训练数据
nii_path = r'E:\ProstateCancer\dataset\TRUS-MRI\val\us_images'
gt_path = r'E:\ProstateCancer\dataset\TRUS-MRI\val\us_labels'
base_npy_path = r'E:\ProstateCancer\data\npy\TRUS_MRI_paired_val_lesion\trus'

image_size = 256
voxel_num_thre2d = 10  # 进一步降低阈值，避免移除有效标签
voxel_num_thre3d = 50  # 进一步降低阈值，避免移除有效标签

names = sorted(os.listdir(gt_path))
# 过滤掉非.nii.gz的文件（尤其是.bak备份文件）
names = [
    name for name in names 
    if name.endswith(gt_name_suffix)  # 只保留标签文件后缀的文件
    and os.path.exists(join(nii_path, name))  # 确保对应的图像文件存在
]
print(f"after sanity check # files {len(names)=}")

# 根据JSON文件设置标签ID
# 0: background, 1: PZ (外周带), 2: TZ (移行带)
remove_label_ids = []  # 不移除任何标签，保留PZ和TZ
tumor_id = None  # 这个数据集没有肿瘤标签，只有PZ和TZ

# set window level and width (仅用于CT图像)
WINDOW_LEVEL = 40
WINDOW_WIDTH = 400

# 用于统计每个通道的数据
channel_stats = defaultdict(list)

# %% save preprocessed images and masks as npz files
for name in tqdm(names, desc="处理文件"):  # 处理所有文件
    image_name = name  # 图像和标签文件名相同
    gt_name = name
    gt_sitk = sitk.ReadImage(join(gt_path, gt_name))
    gt_data_ori = np.uint8(sitk.GetArrayFromImage(gt_sitk))
    
    print(f"处理文件: {name}, 原始标签形状: {gt_data_ori.shape}")
    
    # 处理标签维度（4维数据）
    if gt_data_ori.ndim == 4:
        num_channels = gt_data_ori.shape[0]  # 获取通道数
        print(f"发现 {num_channels} 个标签通道")
        
        # 先检查哪些通道有有效标签
        valid_channels = []
        for channel_idx in range(num_channels):
            gt_data_3d = gt_data_ori[channel_idx, :, :, :]  # (Z, H, W)
            if np.any(gt_data_3d > 0):  # 检查是否有非零标签
                valid_channels.append(channel_idx)
                print(f"通道 {channel_idx} 有有效标签")
            else:
                print(f"通道 {channel_idx} 无有效标签，跳过")
        
        print(f"有效通道: {valid_channels}")
        
        # 为每个有效通道创建独立的数据集目录
        for channel_idx in valid_channels:
            print(f"处理第 {channel_idx} 个通道...")
            
            # 为当前通道创建独立的数据集目录
            channel_npy_path = join(base_npy_path, f"channel_{channel_idx}")
            os.makedirs(join(channel_npy_path, "gts"), exist_ok=True)
            os.makedirs(join(channel_npy_path, "imgs"), exist_ok=True)
            
            # 检查是否已经处理过这个文件
            base_name = gt_name.split(gt_name_suffix)[0]
            npz_file = join(channel_npy_path, f"{prefix}{base_name}.npz")
            if os.path.exists(npz_file):
                print(f"文件 {base_name} 通道 {channel_idx} 已存在，跳过处理")
                continue
            
            # 提取当前通道的3D数据
            gt_data_3d = gt_data_ori[channel_idx, :, :, :]  # (Z, H, W)
            
            # 移除指定标签
            for remove_label_id in remove_label_ids:
                gt_data_3d[gt_data_3d == remove_label_id] = 0
            
            # 处理肿瘤标签（当前数据集无肿瘤标签，此部分不执行）
            if tumor_id is not None:
                tumor_bw = np.uint8(gt_data_3d == tumor_id)
                gt_data_3d[tumor_bw > 0] = 0
                tumor_inst, tumor_n = cc3d.connected_components(tumor_bw, connectivity=26, return_N=True)
                gt_data_3d[tumor_inst > 0] = tumor_inst[tumor_inst > 0] + np.max(gt_data_3d) + 1

            # 3D层面移除小目标
            gt_data_3d = cc3d.dust(
                gt_data_3d, threshold=voxel_num_thre3d, connectivity=26, in_place=True
            )
            
            # 2D层面逐切片移除小目标
            for slice_i in range(gt_data_3d.shape[0]):
                gt_i = gt_data_3d[slice_i, :, :]
                gt_data_3d[slice_i, :, :] = cc3d.dust(
                    gt_i, threshold=voxel_num_thre2d, connectivity=8, in_place=True
                )
            
            # 找到非零切片（有效切片）
            z_index, _, _ = np.where(gt_data_3d > 0)
            z_index = np.unique(z_index)

            if len(z_index) > 0:
                print(f"通道 {channel_idx} 处理后有 {len(z_index)} 个有效切片")
                # 读取图像数据
                img_sitk = sitk.ReadImage(join(nii_path, image_name))
                image_data = sitk.GetArrayFromImage(img_sitk)
                
                # 关键修复：动态处理图像维度
                print(f"原始图像数据形状: {image_data.shape}")  # 用于调试查看实际维度
                if image_data.ndim == 4:
                    # 如果是4维数据，提取第一个通道
                    image_data = image_data[0, :, :, :]
                # 如果是3维数据，直接使用（无需额外处理）
                
                # 提取有效切片区域
                img_roi = image_data[z_index, :, :]
                gt_roi = gt_data_3d[z_index, :, :]  # 修复gt_roi未定义问题
                
                # 图像预处理
                if modality == "CT":
                    lower_bound = WINDOW_LEVEL - WINDOW_WIDTH / 2
                    upper_bound = WINDOW_LEVEL + WINDOW_WIDTH / 2
                    image_data_pre = np.clip(img_roi, lower_bound, upper_bound)
                else:
                    # MRI图像预处理
                    non_zero = img_roi[img_roi > 0]
                    if len(non_zero) == 0:
                        print(f"警告: {name} 通道 {channel_idx} 图像无有效信号区域，跳过处理")
                        continue
                    lower_bound, upper_bound = np.percentile(non_zero, 0.5), np.percentile(non_zero, 99.5)
                    image_data_pre = np.clip(img_roi, lower_bound, upper_bound)
                    image_data_pre[img_roi == 0] = 0  # 保持背景为0
                
                # 归一化到[0, 255]
                data_min, data_max = np.min(image_data_pre), np.max(image_data_pre)
                if data_max > data_min:
                    image_data_pre = (image_data_pre - data_min) / (data_max - data_min) * 255.0
                image_data_pre = np.uint8(image_data_pre)

                # 保存为npz文件（不添加通道后缀，因为已经在独立目录中）
                base_name = gt_name.split(gt_name_suffix)[0]
                np.savez_compressed(
                    join(channel_npy_path, f"{prefix}{base_name}.npz"),
                    imgs=image_data_pre,
                    gts=gt_roi,
                    spacing=img_sitk.GetSpacing()
                )
                
                # 保存为nii文件用于校验
                img_roi_sitk = sitk.GetImageFromArray(image_data_pre)
                img_roi_sitk.SetSpacing(img_sitk.GetSpacing())
                gt_roi_sitk = sitk.GetImageFromArray(gt_roi)
                gt_roi_sitk.SetSpacing(gt_sitk.GetSpacing())
                
                sitk.WriteImage(
                    img_roi_sitk,
                    join(channel_npy_path, f"{prefix}{base_name}_img.nii.gz")
                )
                sitk.WriteImage(
                    gt_roi_sitk,
                    join(channel_npy_path, f"{prefix}{base_name}_gt.nii.gz")
                )
                
                # 保存为单个切片的npy文件 - 优化版本
                print(f"开始处理 {len(z_index)} 个切片...")
                for i in tqdm(range(image_data_pre.shape[0]), desc=f"处理通道{channel_idx}切片"):
                    # 处理图像 - 使用更快的resize方法
                    img_i = image_data_pre[i, :, :]
                    img_3c = np.repeat(img_i[:, :, None], 3, axis=-1)  # 转为3通道
                    
                    # 使用OpenCV进行更快的resize
                    import cv2
                    resize_img = cv2.resize(
                        img_3c, 
                        (image_size, image_size), 
                        interpolation=cv2.INTER_LINEAR
                    )
                    
                    # 归一化到[0, 1]
                    img_min, img_max = resize_img.min(), resize_img.max()
                    if img_max > img_min:
                        resize_img = (resize_img - img_min) / (img_max - img_min)
                    else:
                        resize_img = np.zeros_like(resize_img)
                    
                    # 处理标签 - 使用OpenCV进行更快的resize
                    gt_i = gt_roi[i, :, :]
                    resize_gt = cv2.resize(
                        gt_i.astype(np.uint8),
                        (image_size, image_size),
                        interpolation=cv2.INTER_NEAREST  # 最近邻插值保持标签值
                    )
                    resize_gt = np.uint8(resize_gt)
                    
                    # 保存（不添加通道后缀，因为已经在独立目录中）
                    slice_save_name = f"{prefix}{base_name}-{str(i).zfill(3)}.npy"
                    np.save(join(channel_npy_path, "imgs", slice_save_name), resize_img)
                    np.save(join(channel_npy_path, "gts", slice_save_name), resize_gt)
                
                # 记录统计信息
                channel_stats[channel_idx].append({
                    'case': base_name,
                    'slices': len(z_index),
                    'valid_slices': len(z_index)
                })
                
                print(f"完成通道 {channel_idx} 的处理，有效切片数: {len(z_index)}")
            else:
                print(f"通道 {channel_idx} 无有效标签，跳过")
    else:
        print(f"警告: {name} 不是4维数据，跳过处理")

print("按通道组织的数据预处理完成！")
print(f"输出根目录: {base_npy_path}")

# 打印统计信息
print("\n=== 通道统计信息 ===")
for channel_idx in sorted(channel_stats.keys()):
    cases = channel_stats[channel_idx]
    total_slices = sum(case['slices'] for case in cases)
    print(f"通道 {channel_idx}:")
    print(f"  - 病例数: {len(cases)}")
    print(f"  - 总切片数: {total_slices}")
    print(f"  - 数据目录: {join(base_npy_path, f'channel_{channel_idx}')}")
    print(f"  - 病例列表: {[case['case'] for case in cases]}")

print(f"\n建议的训练命令:")
for channel_idx in sorted(channel_stats.keys()):
    print(f"python train_one_gpu.py -data_root {join(base_npy_path, f'channel_{channel_idx}')} -work_dir ./workdir/channel_{channel_idx} ...")
