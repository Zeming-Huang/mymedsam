#!/usr/bin/env python3
import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd


def safe_parse_list(value):
    if pd.isna(value):
        return None
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        parsed = ast.literal_eval(str(value))
    except Exception:
        return None
    return list(parsed) if isinstance(parsed, (list, tuple)) else None


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return np.nan
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slice_log", required=True)
    parser.add_argument("--utility_temperature", type=float, default=0.5)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.slice_log)
    rows = []
    for _, row in df.iterrows():
        beta = safe_parse_list(row.get("beta"))
        valid_mask = safe_parse_list(row.get("mri_valid_mask"))
        candidate_losses = safe_parse_list(row.get("candidate_losses"))
        if beta is None or valid_mask is None or candidate_losses is None:
            continue

        beta = np.asarray(beta, dtype=float)
        valid_mask = np.asarray(valid_mask, dtype=bool)
        candidate_losses = np.asarray(candidate_losses, dtype=float)
        valid_beta = beta[valid_mask]
        valid_losses = candidate_losses[valid_mask]
        if valid_beta.size == 0 or valid_losses.size == 0:
            continue

        utility_logits = -valid_losses / max(args.utility_temperature, 1e-6)
        utility_logits = utility_logits - utility_logits.max()
        q_valid = np.exp(utility_logits)
        q_valid = q_valid / np.clip(q_valid.sum(), 1e-8, None)

        q = np.zeros_like(beta)
        q[valid_mask] = q_valid
        center_idx = len(beta) // 2
        neighbor_mass = 1.0 - beta[center_idx]
        far_neighbor_mass = float(beta[np.abs(np.arange(len(beta)) - center_idx) >= 2].sum())

        num_valid = int(valid_mask.sum())
        if num_valid > 1:
            q_entropy = float(-(q_valid * np.log(np.clip(q_valid, 1e-8, None))).sum() / np.log(float(num_valid)))
        else:
            q_entropy = 0.0
        kl_q_beta = float((q_valid * (np.log(np.clip(q_valid, 1e-8, None)) - np.log(np.clip(valid_beta, 1e-8, None)))).sum())

        rows.append({
            "epoch": int(row["epoch"]),
            "step": int(row["step"]),
            "case_id": row.get("case_id", ""),
            "trus_slice_index": row.get("trus_slice_index", ""),
            "beta_center": float(beta[center_idx]),
            "neighbor_mass": float(neighbor_mass),
            "far_neighbor_mass": far_neighbor_mass,
            "q_center": float(q[center_idx]),
            "q_entropy": q_entropy,
            "candidate_loss_std": float(valid_losses.std(ddof=0)),
            "candidate_loss_range": float(valid_losses.max() - valid_losses.min()),
            "kl_q_beta": kl_q_beta,
            "transition_score": pd.to_numeric(row.get("transition_score"), errors="coerce"),
            "transition_target": pd.to_numeric(row.get("transition_target"), errors="coerce"),
            "confidence": pd.to_numeric(row.get("confidence"), errors="coerce"),
            "entropy": pd.to_numeric(row.get("entropy"), errors="coerce"),
            "mask_area": pd.to_numeric(row.get("mask_area"), errors="coerce"),
        })

    diag_df = pd.DataFrame(rows)
    diag_df.to_csv(out_dir / "ssca_v3_per_slice_diagnostics.csv", index=False)

    summary_rows = []
    for epoch, epoch_df in diag_df.groupby("epoch"):
        summary_rows.append({
            "epoch": int(epoch),
            "q_entropy_mean": float(epoch_df["q_entropy"].mean()),
            "q_entropy_std": float(epoch_df["q_entropy"].std(ddof=0)),
            "q_center_mean": float(epoch_df["q_center"].mean()),
            "q_center_std": float(epoch_df["q_center"].std(ddof=0)),
            "candidate_loss_std_mean": float(epoch_df["candidate_loss_std"].mean()),
            "candidate_loss_range_mean": float(epoch_df["candidate_loss_range"].mean()),
            "kl_q_beta_mean": float(epoch_df["kl_q_beta"].mean()),
            "corr_beta_center_q_center": safe_corr(epoch_df["beta_center"], epoch_df["q_center"]),
            "corr_beta_center_transition_target": safe_corr(epoch_df["beta_center"], epoch_df["transition_target"]),
            "corr_transition_score_transition_target": safe_corr(epoch_df["transition_score"], epoch_df["transition_target"]),
            "corr_transition_score_mask_area": safe_corr(epoch_df["transition_score"], epoch_df["mask_area"]),
            "corr_far_neighbor_mass_transition_score": safe_corr(epoch_df["far_neighbor_mass"], epoch_df["transition_score"]),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("epoch")
    summary_df.to_csv(out_dir / "ssca_v3_epoch_diagnostics.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
