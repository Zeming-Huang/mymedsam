import argparse
import csv
import os
import subprocess
import sys
from glob import glob
from os.path import basename, join

import cv2
import monai
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage import transform as sktransform
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MEDSAM_ROOT = r"E:\ProstateCancer\MedSam\MedSAMmian"
TRAIN_ROOT = r"E:\ProstateCancer\data\npy\TRUS_MRI_paired_train_lesion\trus\channel_0"
VAL_ROOT = r"E:\ProstateCancer\data\npy\TRUS_MRI_paired_val_lesion\trus\channel_0"
LITE_PUBLIC_CKPT = os.path.join(ROOT, "work_dir", "MedSAM", "lite_medsam.pth")
BASE_PUBLIC_CKPT = os.path.join(MEDSAM_ROOT, "work_dir", "MedSAM", "medsam_vit_b.pth")


def run(cmd, cwd=ROOT, stdout_path=None, stderr_path=None):
    print(" ".join(str(x) for x in cmd), flush=True)
    stdout = open(stdout_path, "w", encoding="utf-8", errors="replace") if stdout_path else None
    stderr = open(stderr_path, "w", encoding="utf-8", errors="replace") if stderr_path else None
    try:
        completed = subprocess.run(cmd, cwd=cwd, stdout=stdout, stderr=stderr, text=True)
    finally:
        if stdout:
            stdout.close()
        if stderr:
            stderr.close()
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {completed.returncode}: {' '.join(cmd)}")


def evaluate_predictions(pred_dir, gt_dir, output_csv):
    sys.path.insert(0, ROOT)
    from evaluate_baselines_5fold import evaluate_predictions as eval_fn

    df = eval_fn(pred_dir, gt_dir)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return {
        "cases": int(len(df)),
        "dice_2d_mean": float(df["dice_2d_mean"].mean()),
        "dice_2d_std": float(df["dice_2d_mean"].std()),
        "iou_2d_mean": float(df["iou_2d_mean"].mean()),
        "iou_2d_std": float(df["iou_2d_mean"].std()),
        "hd95_mean": float(df["hd_95_mean"].mean()),
        "hd95_std": float(df["hd_95_mean"].std()),
        "dice_3d_mean": float(df["dice_3d"].mean()),
        "dice_3d_std": float(df["dice_3d"].std()),
    }


def train_tinymedsam(args):
    work_dir = join(args.results_root, "tinymedsam_public_ft")
    os.makedirs(work_dir, exist_ok=True)
    cmd = [
        args.python,
        "train_one_gpu.py",
        "-data_root", args.train_root,
        "-val_data_root", args.val_root,
        "-val_interval", str(args.val_interval),
        "-pretrained_checkpoint", args.lite_checkpoint,
        "-resume", "",
        "-work_dir", work_dir,
        "-num_epochs", str(args.num_epochs + 1),
        "-batch_size", str(args.tiny_batch_size),
        "-num_workers", "0",
        "-device", args.device,
        "-bbox_shift", str(args.bbox_shift),
        "-lr", str(args.tiny_lr),
        "-weight_decay", str(args.weight_decay),
        "-iou_loss_weight", str(args.iou_loss_weight),
        "-seg_loss_weight", str(args.seg_loss_weight),
        "-ce_loss_weight", str(args.ce_loss_weight),
    ]
    run(
        cmd,
        stdout_path=join(args.results_root, "tinymedsam_train_stdout.log"),
        stderr_path=join(args.results_root, "tinymedsam_train_stderr.log"),
    )
    best_val = join(work_dir, "medsam_lite_best_on_val.pth")
    best_loss = join(work_dir, "medsam_lite_best.pth")
    checkpoint = best_val if os.path.exists(best_val) else best_loss
    pred_dir = join(work_dir, "best_val_results", "predictions")
    run(
        [
            args.python,
            "inference_3D.py",
            "-data_root", args.val_root,
            "-pred_save_dir", pred_dir,
            "-medsam_lite_checkpoint_path", checkpoint,
            "-device", args.device,
            "-num_workers", "0",
            "--overwrite",
        ],
        stdout_path=join(args.results_root, "tinymedsam_infer_stdout.log"),
        stderr_path=join(args.results_root, "tinymedsam_infer_stderr.log"),
    )
    metrics = evaluate_predictions(pred_dir, args.val_root, join(work_dir, "best_val_results", "evaluation_results.csv"))
    metrics.update({"model": "tinymedsam", "checkpoint": checkpoint, "work_dir": work_dir})
    return metrics


class MedSAMBaseDataset(Dataset):
    def __init__(self, data_root, image_size=1024, bbox_shift=5, data_aug=True):
        self.data_root = data_root
        self.image_size = image_size
        self.bbox_shift = bbox_shift
        self.data_aug = data_aug
        self.gt_files = sorted(glob(join(data_root, "gts", "*.npy")))
        self.gt_files = [
            p for p in self.gt_files
            if os.path.isfile(join(data_root, "imgs", basename(p)))
        ]

    def __len__(self):
        return len(self.gt_files)

    def __getitem__(self, idx):
        name = basename(self.gt_files[idx])
        img = np.load(join(self.data_root, "imgs", name), allow_pickle=True)
        gt = np.load(self.gt_files[idx], allow_pickle=True)
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=-1)
        img = cv2.resize(img.astype(np.float32), (self.image_size, self.image_size), interpolation=cv2.INTER_CUBIC)
        img = np.clip(img, 0.0, 1.0)
        gt = cv2.resize(gt.astype(np.uint8), (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        gt2d = (gt > 0).astype(np.uint8)
        if self.data_aug:
            if np.random.rand() > 0.5:
                img = np.ascontiguousarray(np.flip(img, axis=1))
                gt2d = np.ascontiguousarray(np.flip(gt2d, axis=1))
            if np.random.rand() > 0.5:
                img = np.ascontiguousarray(np.flip(img, axis=0))
                gt2d = np.ascontiguousarray(np.flip(gt2d, axis=0))
        y, x = np.where(gt2d > 0)
        if len(x) == 0:
            box = np.array([0, 0, self.image_size - 1, self.image_size - 1], dtype=np.float32)
        else:
            x0, x1 = int(x.min()), int(x.max())
            y0, y1 = int(y.min()), int(y.max())
            if self.data_aug:
                x0 = max(0, x0 - np.random.randint(0, self.bbox_shift + 1))
                x1 = min(self.image_size - 1, x1 + np.random.randint(0, self.bbox_shift + 1))
                y0 = max(0, y0 - np.random.randint(0, self.bbox_shift + 1))
                y1 = min(self.image_size - 1, y1 + np.random.randint(0, self.bbox_shift + 1))
            else:
                x0 = max(0, x0 - self.bbox_shift)
                x1 = min(self.image_size - 1, x1 + self.bbox_shift)
                y0 = max(0, y0 - self.bbox_shift)
                y1 = min(self.image_size - 1, y1 + self.bbox_shift)
            box = np.array([x0, y0, x1, y1], dtype=np.float32)
        return (
            torch.from_numpy(np.transpose(img, (2, 0, 1))).float(),
            torch.from_numpy(gt2d[None]).float(),
            torch.from_numpy(box).float(),
            name,
        )


class MedSAMBase(nn.Module):
    def __init__(self, image_encoder, mask_decoder, prompt_encoder):
        super().__init__()
        self.image_encoder = image_encoder
        self.mask_decoder = mask_decoder
        self.prompt_encoder = prompt_encoder
        for p in self.prompt_encoder.parameters():
            p.requires_grad = False

    def forward(self, image, boxes):
        image_embedding = self.image_encoder(image)
        with torch.no_grad():
            if boxes.ndim == 2:
                boxes = boxes[:, None, :]
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=boxes,
                masks=None,
            )
        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embedding,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        return F.interpolate(low_res_masks, size=image.shape[-2:], mode="bilinear", align_corners=False)


def build_base_model(checkpoint, device):
    sys.path.insert(0, MEDSAM_ROOT)
    from segment_anything import sam_model_registry

    sam_model = sam_model_registry["vit_b"](checkpoint=checkpoint)
    model = MedSAMBase(sam_model.image_encoder, sam_model.mask_decoder, sam_model.prompt_encoder)
    return model.to(device)


@torch.no_grad()
def validate_base(model, loader, device):
    model.eval()
    dices = []
    for image, gt, boxes, _ in tqdm(loader, desc="base val", leave=False):
        image, gt, boxes = image.to(device), gt.to(device), boxes.to(device)
        pred = (torch.sigmoid(model(image, boxes)) > 0.5).float()
        inter = (pred * gt).sum(dim=(1, 2, 3))
        denom = pred.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3))
        dices.extend(((2 * inter + 1e-6) / (denom + 1e-6)).detach().cpu().tolist())
    model.train()
    return float(np.mean(dices)) if dices else float("nan")


def train_medsam_base(args):
    device = torch.device(args.device)
    work_dir = join(args.results_root, "medsam_vit_b_public_ft")
    os.makedirs(work_dir, exist_ok=True)
    model = build_base_model(args.base_checkpoint, device)
    train_ds = MedSAMBaseDataset(args.train_root, bbox_shift=args.bbox_shift, data_aug=True)
    val_ds = MedSAMBaseDataset(args.val_root, bbox_shift=args.bbox_shift, data_aug=False)
    train_loader = DataLoader(train_ds, batch_size=args.base_batch_size, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.base_batch_size, shuffle=False, num_workers=0, pin_memory=False)
    params = list(model.image_encoder.parameters()) + list(model.mask_decoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.base_lr, weight_decay=args.weight_decay)
    seg_loss = monai.losses.DiceLoss(sigmoid=True, squared_pred=True, reduction="mean")
    ce_loss = nn.BCEWithLogitsLoss(reduction="mean")
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    best_val = -1.0
    best_epoch = -1
    bad_epochs = 0
    log_path = join(work_dir, "training_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_dice", "best_val_dice"])
        writer.writeheader()
        for epoch in range(1, args.num_epochs + 1):
            losses = []
            pbar = tqdm(train_loader, desc=f"base epoch {epoch}")
            for image, gt, boxes, _ in pbar:
                image, gt, boxes = image.to(device), gt.to(device), boxes.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
                    logits = model(image, boxes)
                    loss = seg_loss(logits, gt) + ce_loss(logits, gt)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach().cpu()))
                pbar.set_postfix(loss=f"{losses[-1]:.4f}")
            train_loss = float(np.mean(losses))
            val_dice = validate_base(model, val_loader, device) if epoch % args.val_interval == 0 else float("nan")
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "train_loss": train_loss,
                "val_dice": val_dice,
                "public_checkpoint": args.base_checkpoint,
            }
            torch.save(ckpt, join(work_dir, "medsam_model_latest.pth"))
            if not np.isnan(val_dice) and val_dice > best_val:
                best_val = val_dice
                best_epoch = epoch
                bad_epochs = 0
                torch.save(ckpt, join(work_dir, "medsam_model_best_on_val.pth"))
            else:
                bad_epochs += 1
            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_dice": val_dice,
                "best_val_dice": best_val,
            })
            f.flush()
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_dice={val_dice:.4f}, best={best_val:.4f} at epoch {best_epoch}", flush=True)
            if args.early_stopping_patience > 0 and bad_epochs >= args.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}", flush=True)
                break
    checkpoint = join(work_dir, "medsam_model_best_on_val.pth")
    if not os.path.exists(checkpoint):
        checkpoint = join(work_dir, "medsam_model_latest.pth")
    pred_dir = join(work_dir, "best_val_results", "predictions")
    infer_medsam_base(args, checkpoint, pred_dir)
    metrics = evaluate_predictions(pred_dir, args.val_root, join(work_dir, "best_val_results", "evaluation_results.csv"))
    metrics.update({"model": "medsam_vit_b", "checkpoint": checkpoint, "work_dir": work_dir})
    return metrics


@torch.no_grad()
def infer_medsam_base(args, checkpoint, pred_dir):
    device = torch.device(args.device)
    os.makedirs(pred_dir, exist_ok=True)
    model = build_base_model(args.base_checkpoint, device)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    for npz_file in tqdm(sorted(glob(join(args.val_root, "*.npz"))), desc="base infer"):
        out_file = join(pred_dir, basename(npz_file))
        data = np.load(npz_file, allow_pickle=True)
        imgs = data["imgs"]
        gts = data["gts"]
        spacing = data["spacing"] if "spacing" in data.files else [1.0, 1.0, 1.0]
        segs = np.zeros_like(gts, dtype=np.uint8)
        for idx in range(imgs.shape[0]):
            img = imgs[idx]
            gt = gts[idx]
            if img.ndim == 2:
                img3 = np.repeat(img[:, :, None], 3, axis=-1)
            else:
                img3 = img
            img1024 = sktransform.resize(
                img3,
                (1024, 1024),
                order=3,
                preserve_range=True,
                anti_aliasing=True,
            ).astype(np.float32)
            img1024 = (img1024 - img1024.min()) / np.clip(img1024.max() - img1024.min(), 1e-8, None)
            gt1024 = sktransform.resize(
                (gt > 0).astype(np.uint8),
                (1024, 1024),
                order=0,
                preserve_range=True,
                anti_aliasing=False,
            ).astype(np.uint8)
            y, x = np.where(gt1024 > 0)
            if len(x) == 0:
                continue
            box = np.array([
                max(0, int(x.min()) - args.bbox_shift),
                max(0, int(y.min()) - args.bbox_shift),
                min(1023, int(x.max()) + args.bbox_shift),
                min(1023, int(y.max()) + args.bbox_shift),
            ], dtype=np.float32)
            image_t = torch.from_numpy(np.transpose(img1024, (2, 0, 1))).float()[None].to(device)
            box_t = torch.from_numpy(box)[None].to(device)
            mask = torch.sigmoid(model(image_t, box_t))
            mask = F.interpolate(mask, size=gt.shape, mode="bilinear", align_corners=False)
            segs[idx] = (mask.squeeze().cpu().numpy() > 0.5).astype(np.uint8) * 255
        np.savez_compressed(out_file, segs=segs, gts=gts, spacing=spacing)


def write_summary(rows, path):
    if not rows:
        return
    keys = [
        "model", "cases", "dice_2d_mean", "dice_2d_std", "iou_2d_mean", "iou_2d_std",
        "hd95_mean", "hd95_std", "dice_3d_mean", "dice_3d_std", "checkpoint", "work_dir",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="tinymedsam,medsam", help="Comma-separated: tinymedsam,medsam")
    parser.add_argument("--results_root", default=join(ROOT, "work_dir", "public_medsam_baselines_65_8_20260624"))
    parser.add_argument("--train_root", default=TRAIN_ROOT)
    parser.add_argument("--val_root", default=VAL_ROOT)
    parser.add_argument("--lite_checkpoint", default=LITE_PUBLIC_CKPT)
    parser.add_argument("--base_checkpoint", default=BASE_PUBLIC_CKPT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--val_interval", type=int, default=1)
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    parser.add_argument("--tiny_batch_size", type=int, default=16)
    parser.add_argument("--base_batch_size", type=int, default=1)
    parser.add_argument("--tiny_lr", type=float, default=5e-5)
    parser.add_argument("--base_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--bbox_shift", type=int, default=5)
    parser.add_argument("--iou_loss_weight", type=float, default=1.0)
    parser.add_argument("--seg_loss_weight", type=float, default=1.0)
    parser.add_argument("--ce_loss_weight", type=float, default=1.0)
    parser.add_argument("--amp", action="store_true", default=True)
    args = parser.parse_args()

    os.makedirs(args.results_root, exist_ok=True)
    selected = {m.strip().lower() for m in args.models.split(",") if m.strip()}
    rows = []
    if "tinymedsam" in selected:
        rows.append(train_tinymedsam(args))
        write_summary(rows, join(args.results_root, "summary_metrics.csv"))
    if "medsam" in selected:
        rows.append(train_medsam_base(args))
        write_summary(rows, join(args.results_root, "summary_metrics.csv"))
    print("Summary:")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
