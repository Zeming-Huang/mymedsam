# -*- coding: utf-8 -*-
"""
配对MRI-TRUS数据加载器
用于双模态训练,确保MRI和TRUS的切片能够一一对应加载
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from glob import glob
from os.path import join, basename, isfile

class PairedNpyDataset(Dataset):
    """
    配对MRI-TRUS数据集
    确保MRI和TRUS的切片能够同步加载,用于跨模态训练
    """
    
    def __init__(self, trus_root, mri_root, image_size=256, bbox_shift=5, data_aug=False):
        """
        Args:
            trus_root: TRUS数据根目录 (包含imgs和gts子目录)
            mri_root: MRI数据根目录 (包含imgs和gts子目录)
            image_size: 图像尺寸
            bbox_shift: bounding box扰动范围
            data_aug: 是否使用数据增强
        """
        self.trus_root = trus_root
        self.mri_root = mri_root
        self.image_size = image_size
        self.target_length = image_size
        self.bbox_shift = bbox_shift
        self.data_aug = data_aug
        
        # 获取TRUS的标签文件列表 (分通道存储)
        trus_gt_path = join(trus_root, 'channel_1', 'gts')  # 使用通道1(病灶通道)
        trus_img_path = join(trus_root, 'channel_1', 'imgs')
        
        if not os.path.exists(trus_gt_path) or not os.path.exists(trus_img_path):
            raise ValueError(f"TRUS数据路径不存在: {trus_gt_path} 或 {trus_img_path}")
            
        mri_gt_path = join(mri_root, 'channel_1', 'gts')
        mri_img_path = join(mri_root, 'channel_1', 'imgs')
        if not os.path.exists(mri_gt_path) or not os.path.exists(mri_img_path):
            raise ValueError(f"MRI数据路径不存在: {mri_gt_path} 或 {mri_img_path}")
        
        # 获取所有TRUS标签文件
        self.trus_gt_files = sorted(glob(join(trus_gt_path, '*.npy'), recursive=True))
        self.trus_gt_files = [
            file for file in self.trus_gt_files
            if isfile(join(trus_img_path, basename(file)))
        ]
        
        # 验证配对关系
        self.valid_pairs = []
        for trus_gt_file in self.trus_gt_files:
            trus_img_file = join(trus_img_path, basename(trus_gt_file))
            
            # 通过去除前缀来匹配MRI文件
            # TRUS_Prostate_case000000-000.npy -> case000000-000.npy
            trus_basename = basename(trus_gt_file)
            if trus_basename.startswith('TRUS_Prostate_'):
                mri_basename = trus_basename.replace('TRUS_Prostate_', 'MRI_Prostate_')
            else:
                # 如果格式不同,尝试其他匹配方式
                mri_basename = trus_basename
            
            mri_gt_file = join(mri_gt_path, mri_basename)
            mri_img_file = join(mri_img_path, mri_basename)
            
            # 检查所有对应文件是否存在
            if (isfile(trus_img_file) and isfile(mri_gt_file) and isfile(mri_img_file)):
                self.valid_pairs.append({
                    'trus_img': trus_img_file,
                    'trus_gt': trus_gt_file,
                    'mri_img': mri_img_file,
                    'mri_gt': mri_gt_file
                })
            else:
                print(f"警告: 找不到配对文件 {trus_basename} -> {mri_basename}")
        
        print(f"找到 {len(self.valid_pairs)} 个有效的MRI-TRUS配对")
        if len(self.valid_pairs) == 0:
            raise ValueError("没有找到有效的配对数据!")
    
    def __len__(self):
        return len(self.valid_pairs)
    
    def __getitem__(self, index):
        pair = self.valid_pairs[index]
        
        # 加载TRUS数据
        trus_img_3c = np.load(pair['trus_img'], 'r', allow_pickle=True)  # (H, W, 3)
        trus_gt = np.load(pair['trus_gt'], 'r', allow_pickle=True)  # (H, W)
        
        # 加载MRI数据
        mri_img_3c = np.load(pair['mri_img'], 'r', allow_pickle=True)  # (H, W, 3)
        mri_gt = np.load(pair['mri_gt'], 'r', allow_pickle=True)  # (H, W)
        
        # 验证数据形状
        assert trus_img_3c.shape[:2] == trus_gt.shape, f"TRUS图像和标签形状不匹配: {trus_img_3c.shape} vs {trus_gt.shape}"
        assert mri_img_3c.shape[:2] == mri_gt.shape, f"MRI图像和标签形状不匹配: {mri_img_3c.shape} vs {mri_gt.shape}"
        
        # 确保标签是二值的
        trus_gt = np.uint8(trus_gt > 0)
        mri_gt = np.uint8(mri_gt > 0)
        
        # 数据增强 - 同时对MRI和TRUS应用相同的变换 (关闭数据增强)
        if self.data_aug:
            # 随机水平翻转
            if random.random() > 0.5:
                trus_img_3c = np.ascontiguousarray(np.flip(trus_img_3c, axis=1))
                trus_gt = np.ascontiguousarray(np.flip(trus_gt, axis=1))
                mri_img_3c = np.ascontiguousarray(np.flip(mri_img_3c, axis=1))
                mri_gt = np.ascontiguousarray(np.flip(mri_gt, axis=1))
            
            # 随机垂直翻转
            if random.random() > 0.5:
                trus_img_3c = np.ascontiguousarray(np.flip(trus_img_3c, axis=0))
                trus_gt = np.ascontiguousarray(np.flip(trus_gt, axis=0))
                mri_img_3c = np.ascontiguousarray(np.flip(mri_img_3c, axis=0))
                mri_gt = np.ascontiguousarray(np.flip(mri_gt, axis=0))
        
        # 转换为tensor格式 (C, H, W) - 与原始NpyDataset保持一致
        trus_img_tensor = torch.tensor(trus_img_3c).permute(2, 0, 1).float()
        mri_img_tensor = torch.tensor(mri_img_3c).permute(2, 0, 1).float()
        
        # 验证图像归一化 - 与原始NpyDataset保持一致
        assert torch.max(trus_img_tensor) <= 1.0 and torch.min(trus_img_tensor) >= 0.0, \
            f"TRUS图像未正确归一化: [{torch.min(trus_img_tensor):.3f}, {torch.max(trus_img_tensor):.3f}]"
        assert torch.max(mri_img_tensor) <= 1.0 and torch.min(mri_img_tensor) >= 0.0, \
            f"MRI图像未正确归一化: [{torch.min(mri_img_tensor):.3f}, {torch.max(mri_img_tensor):.3f}]"
        
        # 生成bounding box (MedSAM需要的提示信息)
        trus_gt_tensor = torch.tensor(trus_gt[None, :, :]).long()  # (1, H, W)
        y_indices, x_indices = np.where(trus_gt > 0)
        
        if len(y_indices) > 0:
            x_min, x_max = np.min(x_indices), np.max(x_indices)
            y_min, y_max = np.min(y_indices), np.max(y_indices)
            
            # 添加扰动 (训练时增加鲁棒性)
            H, W = trus_gt.shape
            x_min = max(0, x_min - random.randint(0, self.bbox_shift))
            x_max = min(W-1, x_max + random.randint(0, self.bbox_shift))
            y_min = max(0, y_min - random.randint(0, self.bbox_shift))
            y_max = min(H-1, y_max + random.randint(0, self.bbox_shift))
            
            bboxes = np.array([x_min, y_min, x_max, y_max])
        else:
            # 如果没有前景,使用整个图像作为bbox
            H, W = trus_gt.shape
            bboxes = np.array([0, 0, W-1, H-1])
        
        bboxes_tensor = torch.tensor(bboxes[None, None, ...]).float()  # (1, 1, 4)
        
        return {
            "trus_image": trus_img_tensor,
            "mri_image": mri_img_tensor,
            "gt2D": trus_gt_tensor,  # 使用TRUS的标签作为ground truth
            "bboxes": bboxes_tensor,
            "image_name": basename(pair['trus_gt']),
            "new_size": torch.tensor(np.array([self.image_size, self.image_size])).long(),
            "original_size": torch.tensor(np.array([self.image_size, self.image_size])).long()
        }
    
    def get_sample_info(self, index):
        """获取样本信息,用于调试"""
        pair = self.valid_pairs[index]
        return {
            'trus_img': pair['trus_img'],
            'mri_img': pair['mri_img'],
            'trus_gt': pair['trus_gt'],
            'mri_gt': pair['mri_gt']
        }

def test_paired_dataset():
    """测试配对数据集"""
    # 测试路径 - 请根据实际路径修改
    trus_root = r"E:\ProstateCancer\data\npy\TRUS_MRI_paired_train_lesion\trus"
    mri_root = r"E:\ProstateCancer\data\npy\TRUS_MRI_paired_train_lesion\mri"
    
    try:
        dataset = PairedNpyDataset(trus_root, mri_root, data_aug=False)
        print(f"数据集大小: {len(dataset)}")
        
        # 测试第一个样本
        sample = dataset[0]
        print(f"TRUS图像形状: {sample['trus_image'].shape}")
        print(f"MRI图像形状: {sample['mri_image'].shape}")
        print(f"标签形状: {sample['gt2D'].shape}")
        print(f"Bbox形状: {sample['bboxes'].shape}")
        print(f"图像名称: {sample['image_name']}")
        
        # 检查数据范围
        print(f"TRUS图像范围: [{sample['trus_image'].min():.3f}, {sample['trus_image'].max():.3f}]")
        print(f"MRI图像范围: [{sample['mri_image'].min():.3f}, {sample['mri_image'].max():.3f}]")
        print(f"标签唯一值: {torch.unique(sample['gt2D'])}")
        
        print("配对数据集测试成功!")
        return True
        
    except Exception as e:
        print(f"配对数据集测试失败: {str(e)}")
        return False

if __name__ == "__main__":
    test_paired_dataset()
