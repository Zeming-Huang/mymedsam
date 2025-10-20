# %%
import os
import random
import monai
from os import listdir, makedirs
from os.path import join, exists, isfile, isdir, basename
from glob import glob
from tqdm import tqdm, trange
from copy import deepcopy
from time import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from datetime import datetime

from segment_anything.modeling import MaskDecoder, PromptEncoder, TwoWayTransformer
from tiny_vit_sam import TinyViT, CrossModalFeatureExtractor
from utils.paired_dataset import PairedNpyDataset
import cv2
import torch.nn.functional as F

from matplotlib import pyplot as plt
import argparse

# %%
parser = argparse.ArgumentParser()
parser.add_argument(
    "-trus_data_root", type=str, default="./data/npy/TRUS_MRI_paired_train_lesion/trus",
    help="Path to the TRUS data root."
)
parser.add_argument(
    "-mri_data_root", type=str, default="./data/npy/TRUS_MRI_paired_train_lesion/mri",
    help="Path to the MRI data root."
)
parser.add_argument(
    "-val_trus_data_root", type=str, default="./data/npy/TRUS_MRI_paired_val_lesion/trus",
    help="Path to the validation TRUS data root."
)
parser.add_argument(
    "-val_mri_data_root", type=str, default="./data/npy/TRUS_MRI_paired_val_lesion/mri",
    help="Path to the validation MRI data root."
)
parser.add_argument(
    "-val_interval", type=int, default=1,
    help="Evaluate on validation set every N epochs."
)
parser.add_argument(
    "-pretrained_checkpoint", type=str, default="lite_medsam.pth",
    help="Path to the pretrained Lite-MedSAM checkpoint."
)
parser.add_argument(
    "-trus_pretrained_checkpoint", type=str, 
    default="E:\\ProstateCancer\\MedSam\\tinyMedSAM\\work_dir\\MR_TRUS_MedSAM_Lite\\medsam_lite_best_inference217.pth",
    help="Path to the TRUS pretrained checkpoint."
)
parser.add_argument(
    "-mri_pretrained_checkpoint", type=str,
    default="E:\\ProstateCancer\\MedSam\\tinyMedSAM\\work_dir\\MR_Prostate\\medsam_lite_best_inference.pth", 
    help="Path to the MRI pretrained checkpoint."
)
parser.add_argument(
    "-resume", type=str, default='workdir/dual_modal_latest.pth',
    help="Path to the checkpoint to continue training."
)
parser.add_argument(
    "-work_dir", type=str, default="./workdir/dual_modal_lesion",
    help="Path to the working directory where checkpoints and logs will be saved."
)
parser.add_argument(
    "-num_epochs", type=int, default=20,
    help="Number of epochs to train."
)
parser.add_argument(
    "-batch_size", type=int, default=4,
    help="Batch size."
)
parser.add_argument(
    "-num_workers", type=int, default=8,
    help="Number of workers for dataloader."
)
parser.add_argument(
    "-device", type=str, default="cuda:0",
    help="Device to train on."
)
parser.add_argument(
    "-bbox_shift", type=int, default=5,
    help="Perturbation to bounding box coordinates during training."
)
parser.add_argument(
    "-lr", type=float, default=0.0001,
    help="Learning rate."
)
parser.add_argument(
    "-weight_decay", type=float, default=0.01,
    help="Weight decay."
)
parser.add_argument(
    "-iou_loss_weight", type=float, default=1.0,
    help="Weight of IoU loss."
)
parser.add_argument(
    "-seg_loss_weight", type=float, default=1.0,
    help="Weight of segmentation loss."
)
parser.add_argument(
    "-ce_loss_weight", type=float, default=1.0,
    help="Weight of cross entropy loss."
)
parser.add_argument(
    "-mmd_loss_weight", type=float, default=0.1,
    help="Weight of MMD loss for cross-modal alignment."
)
parser.add_argument(
    "--sanity_check", action="store_true",
    help="Whether to do sanity check for dataloading."
)

args = parser.parse_args()

# %%
work_dir = args.work_dir
trus_data_root = args.trus_data_root
mri_data_root = args.mri_data_root
val_trus_data_root = args.val_trus_data_root
val_mri_data_root = args.val_mri_data_root
medsam_lite_checkpoint = args.pretrained_checkpoint
trus_pretrained_checkpoint = args.trus_pretrained_checkpoint
mri_pretrained_checkpoint = args.mri_pretrained_checkpoint
num_epochs = args.num_epochs
batch_size = args.batch_size
num_workers = args.num_workers
device = args.device
bbox_shift = args.bbox_shift
lr = args.lr
weight_decay = args.weight_decay
iou_loss_weight = args.iou_loss_weight
seg_loss_weight = args.seg_loss_weight
ce_loss_weight = args.ce_loss_weight
mmd_loss_weight = args.mmd_loss_weight
do_sancheck = args.sanity_check
checkpoint = args.resume
val_interval = args.val_interval

makedirs(work_dir, exist_ok=True)

# %%
torch.cuda.empty_cache()
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4" 
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "6"

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.45])], axis=0)
    else:
        color = np.array([251/255, 252/255, 30/255, 0.45])
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='blue', facecolor=(0,0,0,0), lw=2))

def cal_iou(result, reference):
    intersection = torch.count_nonzero(torch.logical_and(result, reference), dim=[i for i in range(1, result.ndim)])
    union = torch.count_nonzero(torch.logical_or(result, reference), dim=[i for i in range(1, result.ndim)])
    iou = intersection.float() / union.float()
    return iou.unsqueeze(1)

@torch.no_grad()
def compute_dice_score(pred_logits: torch.Tensor, gt: torch.Tensor) -> float:
    """Compute mean Dice score for a batch."""
    pred = torch.sigmoid(pred_logits)
    pred = (pred > 0.5).float()
    gt = gt.float()
    intersection = torch.sum(pred * gt, dim=[1, 2, 3])
    sums = torch.sum(pred, dim=[1, 2, 3]) + torch.sum(gt, dim=[1, 2, 3])
    dice = (2.0 * intersection + 1e-6) / (sums + 1e-6)
    return dice.mean().item()

@torch.no_grad()
def evaluate_on_val(model: nn.Module, trus_data_root: str, mri_data_root: str, batch_size_eval: int, num_workers_eval: int, device_eval: str) -> float:
    """Run validation on paired dataset and return mean Dice."""
    if trus_data_root is None or mri_data_root is None or not isdir(trus_data_root) or not isdir(mri_data_root):
        return float("nan")

    model.eval()
    val_dataset = PairedNpyDataset(trus_data_root, mri_data_root, data_aug=False)
    if len(val_dataset) == 0:
        return float("nan")
    val_loader = DataLoader(val_dataset, batch_size=batch_size_eval, shuffle=False, num_workers=num_workers_eval, pin_memory=True)

    dices: list[float] = []
    for batch in val_loader:
        trus_image = batch["trus_image"].to(device_eval)
        mri_image = batch["mri_image"].to(device_eval)
        gt2D = batch["gt2D"].to(device_eval)
        boxes = batch["bboxes"].to(device_eval)
        
        # 推理时只使用TRUS
        logits_pred, _ = model(trus_image, mri_image, boxes, training=False)
        dice = compute_dice_score(logits_pred, gt2D)
        dices.append(dice)

    model.train()
    if len(dices) == 0:
        return float("nan")
    return float(np.mean(dices))

# %%
class DualModalMedSAM_Lite(nn.Module):
    """
    双模态MedSAM模型
    训练时使用MRI和TRUS双模态,推理时仅需TRUS
    """
    def __init__(self, 
                image_encoder, 
                mask_decoder,
                prompt_encoder,
                use_cross_modal=True
                ):
        super().__init__()
        self.use_cross_modal = use_cross_modal
        
        # 双编码器
        self.trus_encoder = image_encoder
        self.mri_encoder = deepcopy(image_encoder) if use_cross_modal else None
        
        # 跨模态特征提取器
        if use_cross_modal:
            self.cross_modal_extractor = CrossModalFeatureExtractor(
                in_channels=256, 
                num_heads=8, 
                mmd_weight=mmd_loss_weight
            )
        
        # SAM组件
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        
    def forward(self, trus_image, mri_image, boxes, training=True):
        """
        Args:
            trus_image: TRUS图像 (B, 3, H, W)
            mri_image: MRI图像 (B, 3, H, W) - 训练时使用,推理时可为None
            boxes: 边界框 (B, 1, 4)
            training: 是否为训练模式
        """
        # TRUS特征编码
        trus_feat = self.trus_encoder(trus_image)  # (B, 256, 64, 64)
        
        if training and self.use_cross_modal and mri_image is not None:
            # 训练时: MRI引导TRUS特征学习
            mri_feat = self.mri_encoder(mri_image)  # (B, 256, 64, 64)
            enhanced_trus_feat, mmd_loss = self.cross_modal_extractor(trus_feat, mri_feat)
            image_embedding = enhanced_trus_feat
        else:
            # 推理时: 仅使用TRUS特征
            image_embedding = trus_feat
            mmd_loss = None
        
        # SAM解码
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=boxes,
            masks=None,
        )
        low_res_masks, iou_predictions = self.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        
        if training and mmd_loss is not None:
            return low_res_masks, iou_predictions, mmd_loss
        else:
            return low_res_masks, iou_predictions

    @torch.no_grad()
    def postprocess_masks(self, masks, new_size, original_size):
        """Do cropping and resizing"""
        masks = masks[:, :, :new_size[0], :new_size[1]]
        masks = F.interpolate(
            masks,
            size=(original_size[0], original_size[1]),
            mode="bilinear",
            align_corners=False,
        )
        return masks

# %%
# 构建模型组件
medsam_lite_image_encoder = TinyViT(
    img_size=256,
    in_chans=3,
    embed_dims=[64, 128, 160, 320],
    depths=[2, 2, 6, 2],
    num_heads=[2, 4, 5, 10],
    window_sizes=[7, 7, 14, 7],
    mlp_ratio=4.,
    drop_rate=0.,
    drop_path_rate=0.0,
    use_checkpoint=False,
    mbconv_expand_ratio=4.0,
    local_conv_size=3,
    layer_lr_decay=0.8
)

medsam_lite_prompt_encoder = PromptEncoder(
    embed_dim=256,
    image_embedding_size=(64, 64),
    input_image_size=(256, 256),
    mask_in_chans=16
)

medsam_lite_mask_decoder = MaskDecoder(
    num_multimask_outputs=3,
    transformer=TwoWayTransformer(
        depth=2,
        embedding_dim=256,
        mlp_dim=2048,
        num_heads=8,
    ),
    transformer_dim=256,
    iou_head_depth=3,
    iou_head_hidden_dim=256,
)

# 创建双模态模型
medsam_lite_model = DualModalMedSAM_Lite(
    image_encoder=medsam_lite_image_encoder,
    mask_decoder=medsam_lite_mask_decoder,
    prompt_encoder=medsam_lite_prompt_encoder,
    use_cross_modal=True
)

# 加载预训练权重
def load_pretrained_weights(model, checkpoint_path, component_name):
    """加载预训练权重到指定组件"""
    if isfile(checkpoint_path):
        print(f"Loading {component_name} pretrained weights from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        
        # 处理检查点格式
        if 'model' in ckpt:
            state_dict = ckpt['model']
        else:
            state_dict = ckpt
            
        # 加载权重
        if component_name == "TRUS":
            # 加载TRUS编码器权重
            trus_state_dict = {k.replace('image_encoder.', 'trus_encoder.'): v 
                              for k, v in state_dict.items() 
                              if k.startswith('image_encoder.')}
            model.load_state_dict(trus_state_dict, strict=False)
            print("Loaded TRUS encoder weights")
        elif component_name == "MRI":
            # 加载MRI编码器权重
            mri_state_dict = {k.replace('image_encoder.', 'mri_encoder.'): v 
                             for k, v in state_dict.items() 
                             if k.startswith('image_encoder.')}
            model.load_state_dict(mri_state_dict, strict=False)
            print("Loaded MRI encoder weights")
        elif component_name == "SAM":
            # 加载SAM组件权重
            sam_state_dict = {k: v for k, v in state_dict.items() 
                             if k.startswith(('mask_decoder.', 'prompt_encoder.'))}
            model.load_state_dict(sam_state_dict, strict=False)
            print("Loaded SAM components weights")
    else:
        print(f"Pretrained weights {checkpoint_path} not found for {component_name}")

# 加载TRUS预训练权重
load_pretrained_weights(medsam_lite_model, trus_pretrained_checkpoint, "TRUS")

# 加载MRI预训练权重  
load_pretrained_weights(medsam_lite_model, mri_pretrained_checkpoint, "MRI")

# 加载SAM组件预训练权重(使用TRUS权重作为基础)
load_pretrained_weights(medsam_lite_model, trus_pretrained_checkpoint, "SAM")

def main():
    global best_loss
    medsam_lite_model_local = medsam_lite_model.to(device)
    medsam_lite_model_local.train()

    print(f"Dual-Modal MedSAM size: {sum(p.numel() for p in medsam_lite_model_local.parameters())}")
    
    # 优化器 - 分阶段训练
    # 阶段1: 只训练跨模态模块
    cross_modal_params = list(medsam_lite_model_local.cross_modal_extractor.parameters())
    if medsam_lite_model_local.mri_encoder is not None:
        cross_modal_params += list(medsam_lite_model_local.mri_encoder.parameters())
    
    optimizer = optim.AdamW([
        {'params': cross_modal_params, 'lr': lr, 'name': 'cross_modal'},
        {'params': medsam_lite_model_local.trus_encoder.parameters(), 'lr': lr * 0.1, 'name': 'trus_encoder'},
        {'params': medsam_lite_model_local.mask_decoder.parameters(), 'lr': lr * 0.1, 'name': 'mask_decoder'},
        {'params': medsam_lite_model_local.prompt_encoder.parameters(), 'lr': lr * 0.1, 'name': 'prompt_encoder'},
    ], weight_decay=weight_decay)
    
    lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.9, patience=5, cooldown=0
    )
    
    # 损失函数
    seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction='mean')
    ce_loss = nn.BCEWithLogitsLoss(reduction='mean')
    iou_loss = nn.MSELoss(reduction='mean')
    
    # 数据加载器
    train_dataset = PairedNpyDataset(trus_data_root, mri_data_root, data_aug=False)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)

    # 恢复训练
    if checkpoint and isfile(checkpoint):
        print(f"Resuming from checkpoint {checkpoint}")
        ckpt = torch.load(checkpoint)
        medsam_lite_model_local.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"]
        best_loss = ckpt["loss"]
        print(f"Loaded checkpoint from epoch {start_epoch}")
    else:
        start_epoch = 0
        best_loss = 1e10

    # 训练循环
    train_losses = []
    best_val_dice = -1.0
    for epoch in range(start_epoch + 1, num_epochs):
        epoch_loss = [1e10 for _ in range(len(train_loader))]
        epoch_start_time = time()
        pbar = tqdm(train_loader)
        
        for step, batch in enumerate(pbar):
            trus_image = batch["trus_image"]
            mri_image = batch["mri_image"]
            gt2D = batch["gt2D"]
            boxes = batch["bboxes"]
            
            optimizer.zero_grad()
            trus_image = trus_image.to(device)
            mri_image = mri_image.to(device)
            gt2D = gt2D.to(device)
            boxes = boxes.to(device)
            
            # 前向传播
            logits_pred, iou_pred, mmd_loss = medsam_lite_model_local(trus_image, mri_image, boxes, training=True)
            
            # 计算损失
            l_seg = seg_loss(logits_pred, gt2D)
            l_ce = ce_loss(logits_pred, gt2D.float())
            mask_loss = seg_loss_weight * l_seg + ce_loss_weight * l_ce
            
            iou_gt = cal_iou(torch.sigmoid(logits_pred) > 0.5, gt2D.bool())
            l_iou = iou_loss(iou_pred, iou_gt)
            
            # 总损失
            loss = mask_loss + iou_loss_weight * l_iou + mmd_loss_weight * mmd_loss
            
            epoch_loss[step] = loss.item()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            pbar.set_description(f"Epoch {epoch} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}, loss: {loss.item():.4f}")

        epoch_end_time = time()
        epoch_loss_reduced = sum(epoch_loss) / len(epoch_loss)
        train_losses.append(epoch_loss_reduced)
        lr_scheduler.step(epoch_loss_reduced)
        
        # 保存检查点
        model_weights = medsam_lite_model_local.state_dict()
        save_obj = {
            "model": model_weights,
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "loss": epoch_loss_reduced,
            "best_loss": best_loss,
        }
        torch.save(save_obj, join(work_dir, "dual_modal_latest.pth"))
        
        if epoch_loss_reduced < best_loss:
            print(f"New best loss: {best_loss:.4f} -> {epoch_loss_reduced:.4f}")
            best_loss = epoch_loss_reduced
            save_obj["best_loss"] = best_loss
            torch.save(save_obj, join(work_dir, "dual_modal_best.pth"))

        # 验证
        do_val = (val_trus_data_root is not None) and (val_mri_data_root is not None) and (epoch % max(1, val_interval) == 0)
        if do_val:
            val_dice = evaluate_on_val(
                model=medsam_lite_model_local,
                trus_data_root=val_trus_data_root,
                mri_data_root=val_mri_data_root,
                batch_size_eval=max(1, batch_size),
                num_workers_eval=num_workers,
                device_eval=device,
            )
            print(f"Epoch {epoch}: validation Dice = {val_dice:.4f}")
            
            if not np.isnan(val_dice) and val_dice > best_val_dice:
                print(f"New best val Dice: {best_val_dice:.4f} -> {val_dice:.4f}")
                best_val_dice = val_dice
                save_obj_val = {
                    "model": medsam_lite_model_local.state_dict(),
                    "epoch": epoch,
                    "optimizer": optimizer.state_dict(),
                    "loss": epoch_loss_reduced,
                    "best_loss": best_loss,
                    "best_val_dice": best_val_dice,
                }
                torch.save(save_obj_val, join(work_dir, "dual_modal_best_on_val.pth"))

        # 绘制损失曲线
        plt.plot(train_losses)
        plt.title("Dual-Modal Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.savefig(join(work_dir, "train_loss.png"))
        plt.close()

if __name__ == '__main__':
    main()
