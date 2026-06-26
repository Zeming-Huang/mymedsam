#!/usr/bin/env python3
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.export_ssca_dense_attention import build_model
from utils.paired_dataset import PairedNpyDataset


def dice_from_probs(probs, target):
    if target.dim() == 3:
        target = target.unsqueeze(1)
    if probs.shape[-2:] != target.shape[-2:]:
        target = torch.nn.functional.interpolate(target.float(), size=probs.shape[-2:], mode="nearest")
    target = target.float()
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (2.0 * inter + 1e-6) / (denom + 1e-6)


@torch.no_grad()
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
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--bbox_shift", type=int, default=3)
    parser.add_argument("--ssca_descriptor_dim", type=int, default=128)
    parser.add_argument("--ssca_beta_temperature", type=float, default=0.1)
    parser.add_argument("--ssca_min_confidence", type=float, default=0.2)
    parser.add_argument("--ssca_position_prior_weight", type=float, default=0.3)
    parser.add_argument("--ssca_position_prior_sigma", type=float, default=0.75)
    parser.add_argument("--ssca_max_window_size", type=int, default=7)
    parser.add_argument("--slice_corr_loss_weight", type=float, default=0.0)
    parser.add_argument("--slice_corr_prior_sigma", type=float, default=0.75)
    parser.add_argument("--ssca_use_box_aware_pooling", action="store_true")
    parser.add_argument("--ssca_boundary_ring_width", type=int, default=3)
    parser.add_argument("--slice_utility_loss_weight", type=float, default=0.0)
    parser.add_argument("--slice_utility_temperature", type=float, default=0.5)
    parser.add_argument("--use_transition_aware_beta", action="store_true")
    parser.add_argument("--transition_loss_weight", type=float, default=0.0)
    parser.add_argument("--jump_logit_penalty", type=float, default=1.0)
    parser.add_argument("--use_reliability_gate", action="store_true")
    parser.add_argument("--reliability_use_candidate_agreement", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(args).to(device)
    model.eval()

    rows = []
    for batch in loader:
        trus_feat = batch["trus_image"].to(device)
        mri_feat = batch["mri_image"].to(device)
        gt = batch["gt2D"].to(device).float()
        boxes = batch["bboxes"].to(device)

        _ = model.cross_modal_extractor(
            trus_feat,
            mri_feat,
            return_loss=False,
            slice_attention_mode=args.ablation_mode,
            boxes=boxes,
            image_hw=(256, 256),
            mask_gt=gt,
            mri_valid_mask=batch.get("mri_valid_mask"),
            transition_target=batch.get("transition_target"),
            transition_valid=batch.get("transition_valid"),
        )
        info = model.cross_modal_extractor.last_slice_attention or {}
        beta = info["beta"].detach().cpu()
        candidate_logits = info.get("candidate_logits")
        if candidate_logits is None:
            raise RuntimeError("candidate_logits missing; SSCA-v3 oracle eval requires candidate head outputs.")
        candidate_probs = torch.sigmoid(candidate_logits.detach().cpu())
        valid_mask = batch["mri_valid_mask"].detach().cpu().bool()
        B, S = beta.shape

        gt_cpu = gt.detach().cpu()
        candidate_dice = []
        for s in range(S):
            candidate_dice.append(dice_from_probs(candidate_probs[:, s], gt_cpu))
        candidate_dice = torch.stack(candidate_dice, dim=1)
        candidate_dice = candidate_dice.masked_fill(~valid_mask, torch.nan)

        center_idx = S // 2
        center_dice = candidate_dice[:, center_idx]
        avg_probs = []
        beta_probs = []
        oracle_dice = []
        for b in range(B):
            valid_idx = torch.nonzero(valid_mask[b], as_tuple=False).flatten()
            probs_valid = candidate_probs[b, valid_idx]
            avg_prob = probs_valid.mean(dim=0, keepdim=True)
            avg_probs.append(avg_prob)
            beta_valid = beta[b, valid_idx]
            beta_valid = beta_valid / beta_valid.sum().clamp_min(1e-8)
            beta_prob = (probs_valid * beta_valid.view(-1, 1, 1, 1)).sum(dim=0, keepdim=True)
            beta_probs.append(beta_prob)
            valid_dice = candidate_dice[b][valid_mask[b]]
            if valid_dice.numel() == 0:
                oracle_dice.append(torch.tensor([float("nan")]))
            else:
                oracle_dice.append(valid_dice.max().view(1))

        avg_dice = dice_from_probs(torch.cat(avg_probs, dim=0), gt_cpu)
        beta_weighted_dice = dice_from_probs(torch.cat(beta_probs, dim=0), gt_cpu)
        oracle_dice = torch.cat(oracle_dice, dim=0)

        for i in range(B):
            rows.append({
                "case_id": batch["case_id"][i],
                "slice_idx": int(batch["trus_slice_index"][i]),
                "center_candidate_dice": float(center_dice[i]),
                "average_candidate_fusion_dice": float(avg_dice[i]),
                "beta_weighted_fusion_dice": float(beta_weighted_dice[i]),
                "oracle_best_candidate_dice": float(oracle_dice[i]),
                "beta": beta[i].tolist(),
                "valid_mask": valid_mask[i].tolist(),
            })

    detail_csv = out_dir / "candidate_oracle_detail.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    summary_rows = []
    for col in [
        "center_candidate_dice",
        "average_candidate_fusion_dice",
        "beta_weighted_fusion_dice",
        "oracle_best_candidate_dice",
    ]:
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        summary_rows.append({
            "metric": col,
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1) if len(values) > 1 else 0.0),
            "count": int(len(values)),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "candidate_oracle_summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print(f"[OK] detail: {detail_csv}")


if __name__ == "__main__":
    main()
