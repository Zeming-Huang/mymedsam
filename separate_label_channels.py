import nibabel as nib
import numpy as np
import os
import argparse

def separate_label_channels(lab_path, output_dir=None, prefix="channel"):
    """
    将多通道标注文件分离成多个单通道文件
    """
    print(f"读取标注文件: {lab_path}")
    
    # 读取标注文件
    lab_nii = nib.load(lab_path)
    lab_data = lab_nii.get_fdata()
    
    print(f"标注形状: {lab_data.shape}")
    print(f"数据类型: {lab_data.dtype}")
    
    if len(lab_data.shape) != 4:
        print("错误: 标注文件不是4D，无法分离通道")
        return False
    
    num_channels = lab_data.shape[3]
    print(f"通道数量: {num_channels}")
    
    # 设置输出目录
    if output_dir is None:
        output_dir = os.path.dirname(lab_path)
    
    # 创建备份
    backup_path = lab_path.replace('.nii.gz', '_backup.nii.gz')
    if not os.path.exists(backup_path):
        nib.save(lab_nii, backup_path)
        print(f"原始文件备份到: {backup_path}")
    
    # 分离每个通道
    separated_files = []
    for channel_idx in range(num_channels):
        # 提取单个通道
        channel_data = lab_data[:, :, :, channel_idx]
        
        # 转换为二值掩码（阈值0.5）
        channel_mask = (channel_data > 0.5).astype(np.uint8)
        
        # 统计非零体素数量
        nonzero_count = np.count_nonzero(channel_mask)
        print(f"通道 {channel_idx}: 非零体素数 = {nonzero_count}")
        
        if nonzero_count > 0:  # 只保存非空通道
            # 创建新的NIfTI文件
            new_header = lab_nii.header.copy()
            new_header.set_data_shape(channel_mask.shape)
            new_header.set_data_dtype(np.uint8)
            
            channel_nii = nib.Nifti1Image(channel_mask, lab_nii.affine, new_header)
            
            # 保存文件
            channel_filename = f"{prefix}_{channel_idx:02d}.nii.gz"
            channel_path = os.path.join(output_dir, channel_filename)
            nib.save(channel_nii, channel_path)
            
            separated_files.append(channel_path)
            print(f"通道 {channel_idx} 保存到: {channel_path}")
        else:
            print(f"通道 {channel_idx} 为空，跳过")
    
    # 创建汇总的argmax文件
    print("\n创建argmax汇总文件...")
    argmax_data = np.argmax(lab_data, axis=3).astype(np.uint8)
    argmax_header = lab_nii.header.copy()
    argmax_header.set_data_shape(argmax_data.shape)
    argmax_header.set_data_dtype(np.uint8)
    argmax_nii = nib.Nifti1Image(argmax_data, lab_nii.affine, argmax_header)
    
    argmax_path = os.path.join(output_dir, f"{prefix}_argmax.nii.gz")
    nib.save(argmax_nii, argmax_path)
    separated_files.append(argmax_path)
    print(f"argmax汇总文件保存到: {argmax_path}")
    
    # 打印每个类别的体素统计
    print("\n类别统计:")
    unique_labels, counts = np.unique(argmax_data, return_counts=True)
    for label, count in zip(unique_labels, counts):
        print(f"类别 {label}: {count} 个体素")
    
    return separated_files

def main():
    parser = argparse.ArgumentParser(description="分离多通道标注文件的各个通道")
    parser.add_argument("--lab", type=str,
                       default=r"E:\ProstateCancer\dataset\8004388\val\us_labels\case000065.nii.gz",
                       help="标注文件路径")
    parser.add_argument("--output", type=str, default=None,
                       help="输出目录（默认为标注文件所在目录）")
    parser.add_argument("--prefix", type=str, default="channel",
                       help="输出文件前缀")
    
    args = parser.parse_args()
    
    separated_files = separate_label_channels(args.lab, args.output, args.prefix)
    
    if separated_files:
        print(f"\n成功分离出 {len(separated_files)} 个文件:")
        for file_path in separated_files:
            print(f"  - {file_path}")
        print("\n在ITK-SNAP中可以分别加载这些文件进行查看。")
    else:
        print("分离失败。")

if __name__ == "__main__":
    main()
