#!/usr/bin/env python3
import argparse
import csv
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from enhanced_dual_modal import EnhancedDualModalMedSAM_Lite, EnhancedMaskDecoder
from segment_anything.modeling import PromptEncoder, TwoWayTransformer
from tiny_vit_sam import TinyViT
from utils.paired_dataset import PairedNpyDataset


def build_model(args):
    image_encoder = TinyViT(
        img_size=256,
        in_chans=3,
        embed_dims=[64, 128, 160, 320],
        depths=[2, 2, 6, 2],
        num_heads=[2, 4, 5, 10],
        window_sizes=[7, 7, 14, 7],
        mlp_ratio=4.0,
        drop_rate=0.0,
        drop_path_rate=0.0,
        use_checkpoint=False,
        mbconv_expand_ratio=4.0,
        local_conv_size=3,
        layer_lr_decay=0.8,
    )
    prompt_encoder = PromptEncoder(
        embed_dim=256,
        image_embedding_size=(64, 64),
        input_image_size=(256, 256),
        mask_in_chans=16,
    )
    mask_decoder = EnhancedMaskDecoder(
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
        use_src_enhancement=True,
    )
    model = EnhancedDualModalMedSAM_Lite(
        image_encoder=image_encoder,
        mask_decoder=mask_decoder,
        prompt_encoder=prompt_encoder,
        use_cross_modal=True,
        use_src_enhancement=True,
        use_adaptive_fusion=True,
        use_fusion=True,
        slice_attention_mode=args.ablation_mode,
        ssca_descriptor_dim=args.ssca_descriptor_dim,
        ssca_beta_temperature=args.ssca_beta_temperature,
        ssca_min_confidence=args.ssca_min_confidence,
        ssca_position_prior_weight=args.ssca_position_prior_weight,
        ssca_position_prior_sigma=args.ssca_position_prior_sigma,
        ssca_max_window_size=args.ssca_max_window_size,
        slice_corr_loss_weight=args.slice_corr_loss_weight,
        slice_corr_prior_sigma=args.slice_corr_prior_sigma,
        ssca_use_box_aware_pooling=args.ssca_use_box_aware_pooling,
        ssca_boundary_ring_width=args.ssca_boundary_ring_width,
        slice_utility_loss_weight=args.slice_utility_loss_weight,
        slice_utility_temperature=args.slice_utility_temperature,
        use_transition_aware_beta=args.use_transition_aware_beta,
        transition_loss_weight=args.transition_loss_weight,
        jump_logit_penalty=args.jump_logit_penalty,
        use_reliability_gate=args.use_reliability_gate,
        reliability_use_candidate_agreement=args.reliability_use_candidate_agreement,
        transition_cls_loss_weight=args.transition_cls_loss_weight,
        transition_reg_loss_weight=args.transition_reg_loss_weight,
        use_dynamic_bandwidth_beta=args.use_dynamic_bandwidth_beta,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        dynamic_bandwidth_use_gt_transition_prob=args.dynamic_bandwidth_use_gt_transition_prob,
        dynamic_bandwidth_warmup_epochs=args.dynamic_bandwidth_warmup_epochs,
        dynamic_beta_mode=args.dynamic_beta_mode,
        dynamic_prior_weight=args.dynamic_prior_weight,
        use_neighbor_residual_fusion=args.use_neighbor_residual_fusion,
        use_gt_transition_for_beta=args.use_gt_transition_for_beta,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    return model


def beta_column_names(radius):
    names = []
    labels = []
    for offset in range(-radius, radius + 1):
        if offset < 0:
            names.append(f"beta_minus_{abs(offset)}")
            labels.append(str(offset))
        elif offset == 0:
            names.append("beta_center")
            labels.append("0")
        else:
            names.append(f"beta_plus_{offset}")
            labels.append(f"+{offset}")
    return names, labels


def scalar_list(value):
    if value is None:
        return None
    value = value.detach().cpu()
    if value.ndim == 0:
        return [float(value.item())]
    return [float(x) for x in value.reshape(value.shape[0], -1).mean(dim=1).tolist()]


@torch.no_grad()
def export_dense_attention(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "dense_slice_attention.csv"

    trus_cache = None
    mri_cache = None
    if args.feature_cache_dir:
        trus_cache = str(Path(args.feature_cache_dir) / "trus")
        mri_cache = str(Path(args.feature_cache_dir) / "mri")

    dataset = PairedNpyDataset(
        args.trus_data_root,
        args.mri_data_root,
        data_aug=False,
        bbox_shift=args.bbox_shift,
        mri_window_radius=args.mri_window_radius,
        slice_attention_mode=args.ablation_mode,
        pairing_mode=args.pairing_mode,
        trus_feature_cache_dir=trus_cache,
        mri_feature_cache_dir=mri_cache,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(args).to(device)
    model.eval()

    beta_cols, _ = beta_column_names(args.mri_window_radius)
    fieldnames = [
        "case_id",
        "trus_slice_idx",
        "mri_center_idx",
        "mri_indices",
        "ablation_mode",
        "pairing_mode",
        "mri_window_radius",
        *beta_cols,
        "neighbor_mass",
        "near_neighbor_mass",
        "far_neighbor_mass",
        "entropy",
        "confidence",
        "fusion_gate",
        "transition_score",
        "transition_target",
        "transition_label",
        "neighbor_trust",
        "sigma",
        "mask_area",
    ]

    rows_written = 0
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for batch in loader:
            trus_feat = batch["trus_image"].to(device, non_blocking=True)
            mri_feat = batch["mri_image"].to(device, non_blocking=True)
            _ = model.cross_modal_extractor(
                trus_feat,
                mri_feat,
                return_loss=False,
                slice_attention_mode=args.ablation_mode,
                boxes=batch["bboxes"].to(device, non_blocking=True),
                image_hw=(256, 256),
                mask_gt=batch["gt2D"].to(device, non_blocking=True),
                mri_valid_mask=batch.get("mri_valid_mask"),
                transition_target=batch.get("transition_target"),
                transition_label=batch.get("transition_label"),
                transition_valid=batch.get("transition_valid"),
            )
            info = model.cross_modal_extractor.last_slice_attention or {}
            beta = info.get("beta")
            if beta is None:
                raise RuntimeError("No beta returned by cross-modal extractor.")
            beta_np = beta.detach().cpu().float().numpy()
            entropy = scalar_list(info.get("entropy"))
            confidence = scalar_list(info.get("confidence"))
            fusion_gate = scalar_list(info.get("fusion_gate"))
            transition_score = scalar_list(info.get("transition_score"))
            neighbor_trust = scalar_list(info.get("neighbor_trust"))
            sigma = scalar_list(info.get("sigma"))
            transition_target = scalar_list(batch.get("transition_target"))
            transition_label = scalar_list(batch.get("transition_label"))

            case_ids = batch["case_id"]
            trus_slice_idx = batch["trus_slice_index"].detach().cpu().numpy()
            mri_center_idx = batch["mri_center_index"].detach().cpu().numpy()
            mri_indices = batch["mri_window_indices"].detach().cpu().numpy()
            mask_area = batch["gt2D"].detach().cpu().float().sum(dim=(1, 2, 3)).numpy()

            center = args.mri_window_radius
            for i in range(beta_np.shape[0]):
                b = beta_np[i]
                row = {
                    "case_id": case_ids[i],
                    "trus_slice_idx": int(trus_slice_idx[i]),
                    "mri_center_idx": int(mri_center_idx[i]),
                    "mri_indices": "[" + ",".join(str(int(x)) for x in mri_indices[i].tolist()) + "]",
                    "ablation_mode": args.ablation_mode,
                    "pairing_mode": args.pairing_mode,
                    "mri_window_radius": args.mri_window_radius,
                    "neighbor_mass": float(1.0 - b[center]),
                    "near_neighbor_mass": float(
                        sum(b[j] for j in range(len(b)) if abs(j - center) == 1)
                    ),
                    "far_neighbor_mass": float(
                        sum(b[j] for j in range(len(b)) if abs(j - center) >= 2)
                    ),
                    "entropy": entropy[i] if entropy is not None else "",
                    "confidence": confidence[i] if confidence is not None else "",
                    "fusion_gate": fusion_gate[i] if fusion_gate is not None else "",
                    "transition_score": transition_score[i] if transition_score is not None else "",
                    "transition_target": transition_target[i] if transition_target is not None else "",
                    "transition_label": transition_label[i] if transition_label is not None else "",
                    "neighbor_trust": neighbor_trust[i] if neighbor_trust is not None else "",
                    "sigma": sigma[i] if sigma is not None else "",
                    "mask_area": float(mask_area[i]),
                }
                for col, value in zip(beta_cols, b):
                    row[col] = float(value)
                writer.writerow(row)
                rows_written += 1

    return csv_path, rows_written


def plot_dense_attention(csv_path, output_dir):
    output_dir = Path(output_dir)
    plot_dir = output_dir / "plots"
    heatmap_dir = plot_dir / "heatmaps"
    curve_dir = plot_dir / "curves"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    curve_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    radius = int(df["mri_window_radius"].dropna().iloc[0])
    beta_cols, y_labels = beta_column_names(radius)

    summary_rows = []
    for case_id, case_df in df.groupby("case_id"):
        case_df = case_df.sort_values("trus_slice_idx").copy()
        x = case_df["trus_slice_idx"].astype(int).to_numpy()
        beta = case_df[beta_cols].astype(float).to_numpy()
        center_beta = case_df["beta_center"].astype(float).to_numpy()
        neighbor_mass = case_df["neighbor_mass"].astype(float).to_numpy()
        near_mass = case_df["near_neighbor_mass"].astype(float).to_numpy()
        far_mass = case_df["far_neighbor_mass"].astype(float).to_numpy()
        entropy = case_df["entropy"].astype(float).to_numpy() if "entropy" in case_df else None
        confidence = case_df["confidence"].astype(float).to_numpy() if "confidence" in case_df else None
        mask_area = case_df["mask_area"].astype(float).to_numpy()
        area_delta = np.abs(np.diff(mask_area, prepend=mask_area[0]))
        area_delta_norm = area_delta / max(float(mask_area.max()), 1.0)

        fig, ax = plt.subplots(figsize=(max(9, len(x) * 0.16), 3.8))
        im = ax.imshow(beta.T, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_title(f"{case_id} beta heatmap | radius={radius}")
        ax.set_xlabel("TRUS slice index")
        ax.set_ylabel("MRI relative offset")
        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_yticklabels(y_labels)
        step = max(1, len(x) // 14)
        ax.set_xticks(np.arange(0, len(x), step))
        ax.set_xticklabels(x[::step], rotation=45, ha="right")
        fig.colorbar(im, ax=ax, label="beta")
        fig.tight_layout()
        fig.savefig(heatmap_dir / f"{case_id}_beta_heatmap.png", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(max(9, len(x) * 0.16), 7.2), sharex=True)
        axes[0].plot(x, center_beta, label="center beta", color="#1f77b4", linewidth=1.6)
        axes[0].plot(x, near_mass, label="near neighbor mass (+/-1)", color="#ff7f0e", linewidth=1.2)
        if radius >= 2:
            axes[0].plot(x, far_mass, label="far neighbor mass (|offset|>=2)", color="#2ca02c", linewidth=1.2)
        axes[0].plot(x, neighbor_mass, label="all neighbor mass", color="#9467bd", linewidth=1.0, alpha=0.8)
        axes[0].set_ylabel("beta mass")
        axes[0].set_ylim(-0.02, 1.02)
        axes[0].legend(loc="best", fontsize=8)
        axes[0].grid(True, alpha=0.25)

        if entropy is not None:
            axes[1].plot(x, entropy, label="entropy", color="#7f7f7f", linewidth=1.4)
        if confidence is not None:
            axes[1].plot(x, confidence, label="confidence", color="#d62728", linewidth=1.4)
        axes[1].set_ylabel("entropy/conf")
        axes[1].set_ylim(-0.02, 1.02)
        axes[1].legend(loc="best", fontsize=8)
        axes[1].grid(True, alpha=0.25)

        axes[2].plot(x, mask_area / max(float(mask_area.max()), 1.0), label="mask area normalized", color="#17becf")
        axes[2].plot(x, area_delta_norm, label="abs area change normalized", color="#bcbd22")
        axes[2].set_ylabel("mask change")
        axes[2].set_xlabel("TRUS slice index")
        axes[2].legend(loc="best", fontsize=8)
        axes[2].grid(True, alpha=0.25)
        fig.suptitle(f"{case_id} neighbor trust curves | radius={radius}", y=0.995)
        fig.tight_layout()
        fig.savefig(curve_dir / f"{case_id}_neighbor_trust_curves.png", dpi=180)
        plt.close(fig)

        summary_rows.append({
            "case_id": case_id,
            "num_slices": len(case_df),
            "center_beta_mean": float(np.mean(center_beta)),
            "center_beta_min": float(np.min(center_beta)),
            "neighbor_mass_mean": float(np.mean(neighbor_mass)),
            "near_neighbor_mass_mean": float(np.mean(near_mass)),
            "far_neighbor_mass_mean": float(np.mean(far_mass)),
            "entropy_mean": float(np.mean(entropy)) if entropy is not None else np.nan,
            "confidence_mean": float(np.mean(confidence)) if confidence is not None else np.nan,
            "max_area_delta_norm": float(np.max(area_delta_norm)),
        })

    summary = pd.DataFrame(summary_rows).sort_values("case_id")
    summary.to_csv(output_dir / "dense_attention_case_summary.csv", index=False)
    return plot_dir, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--trus_data_root", required=True)
    parser.add_argument("--mri_data_root", required=True)
    parser.add_argument("--feature_cache_dir", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--ablation_mode", default="ssca_entropy")
    parser.add_argument("--pairing_mode", default="normal")
    parser.add_argument("--mri_window_radius", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--bbox_shift", type=int, default=3)
    parser.add_argument("--device", default=None)
    parser.add_argument("--ssca_descriptor_dim", type=int, default=128)
    parser.add_argument("--ssca_beta_temperature", type=float, default=0.1)
    parser.add_argument("--ssca_min_confidence", type=float, default=0.2)
    parser.add_argument("--ssca_position_prior_weight", type=float, default=1.0)
    parser.add_argument("--ssca_position_prior_sigma", type=float, default=1.25)
    parser.add_argument("--ssca_max_window_size", type=int, default=7)
    parser.add_argument("--slice_corr_loss_weight", type=float, default=0.05)
    parser.add_argument("--slice_corr_prior_sigma", type=float, default=1.25)
    parser.add_argument("--ssca_use_box_aware_pooling", action="store_true")
    parser.add_argument("--ssca_boundary_ring_width", type=int, default=3)
    parser.add_argument("--slice_utility_loss_weight", type=float, default=0.0)
    parser.add_argument("--slice_utility_temperature", type=float, default=0.5)
    parser.add_argument("--use_transition_aware_beta", action="store_true")
    parser.add_argument("--transition_loss_weight", type=float, default=0.0)
    parser.add_argument("--transition_cls_loss_weight", type=float, default=0.05)
    parser.add_argument("--transition_reg_loss_weight", type=float, default=0.01)
    parser.add_argument("--jump_logit_penalty", type=float, default=1.0)
    parser.add_argument("--use_reliability_gate", action="store_true")
    parser.add_argument("--reliability_use_candidate_agreement", action="store_true")
    parser.add_argument("--use_dynamic_bandwidth_beta", action="store_true")
    parser.add_argument("--sigma_min", type=float, default=0.30)
    parser.add_argument("--sigma_max", type=float, default=1.25)
    parser.add_argument("--dynamic_bandwidth_use_gt_transition_prob", type=float, default=0.0)
    parser.add_argument("--dynamic_bandwidth_warmup_epochs", type=int, default=0)
    parser.add_argument("--dynamic_beta_mode", choices=["prior_only", "content_plus_prior"], default="content_plus_prior")
    parser.add_argument("--dynamic_prior_weight", type=float, default=1.0)
    parser.add_argument("--use_neighbor_residual_fusion", action="store_true")
    parser.add_argument("--use_gt_transition_for_beta", action="store_true")
    args = parser.parse_args()

    csv_path, rows = export_dense_attention(args)
    plot_dir, summary = plot_dense_attention(csv_path, args.output_dir)
    print(f"[OK] wrote {rows} dense attention rows: {csv_path}")
    print(f"[OK] wrote plots: {plot_dir}")
    print(summary.describe(include='all').to_string())


if __name__ == "__main__":
    main()
