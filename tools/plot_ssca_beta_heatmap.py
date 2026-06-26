#!/usr/bin/env python3
import argparse
import ast
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def beta_columns_for_radius(radius):
    cols = []
    labels = []
    for offset in range(-radius, radius + 1):
        if offset < 0:
            cols.append(f"beta_minus_{abs(offset)}")
            labels.append(str(offset))
        elif offset == 0:
            cols.append("beta_center")
            labels.append("0")
        else:
            cols.append(f"beta_plus_{offset}")
            labels.append(f"+{offset}")
    return cols, labels


def infer_radius(df):
    if "mri_window_radius" in df.columns and df["mri_window_radius"].notna().any():
        return int(df["mri_window_radius"].dropna().iloc[0])
    beta_cols = [c for c in df.columns if c.startswith("beta_")]
    offsets = []
    for col in beta_cols:
        if col == "beta_center":
            offsets.append(0)
        else:
            match = re.search(r"_(minus|plus)_(\d+)$", col)
            if match:
                sign = -1 if match.group(1) == "minus" else 1
                offsets.append(sign * int(match.group(2)))
    return max(abs(x) for x in offsets) if offsets else 0


def normalize_input(df):
    df = df.copy()
    if "trus_slice_idx" not in df.columns and "trus_slice_index" in df.columns:
        df["trus_slice_idx"] = df["trus_slice_index"]
    if "mri_center_idx" not in df.columns and "mri_center_index" in df.columns:
        df["mri_center_idx"] = df["mri_center_index"]
    if "mri_indices" not in df.columns and "mri_window_indices" in df.columns:
        df["mri_indices"] = df["mri_window_indices"]

    has_beta_columns = any(col.startswith("beta_") for col in df.columns)
    if not has_beta_columns and "beta" in df.columns:
        radius = infer_radius(df)
        beta_cols, _ = beta_columns_for_radius(radius)

        parsed_betas = []
        for value in df["beta"]:
            if pd.isna(value):
                parsed_betas.append([np.nan] * len(beta_cols))
                continue
            parsed = ast.literal_eval(str(value))
            if len(parsed) != len(beta_cols):
                raise ValueError(
                    f"Beta length {len(parsed)} does not match radius {radius} "
                    f"window size {len(beta_cols)}."
                )
            parsed_betas.append(parsed)

        beta_array = np.asarray(parsed_betas, dtype=float)
        for idx, col in enumerate(beta_cols):
            df[col] = beta_array[:, idx]

    return df


def plot_case(case_id, case_df, output_dir):
    case_df = case_df.sort_values("trus_slice_idx")
    radius = infer_radius(case_df)
    beta_cols, y_labels = beta_columns_for_radius(radius)
    present_cols = [c for c in beta_cols if c in case_df.columns]
    if not present_cols:
        return

    heatmap = case_df[present_cols].astype(float).to_numpy().T
    x = case_df["trus_slice_idx"].astype(int).to_numpy()
    ablation_mode = case_df.get("ablation_mode", pd.Series([""])).iloc[0]
    pairing_mode = case_df.get("pairing_mode", pd.Series([""])).iloc[0]

    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(8, len(x) * 0.18), 3.5))
    im = ax.imshow(heatmap, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title(f"{case_id} | {ablation_mode} | {pairing_mode} | radius={radius}")
    ax.set_xlabel("TRUS slice index")
    ax.set_ylabel("MRI relative offset")
    ax.set_yticks(np.arange(len(present_cols)))
    ax.set_yticklabels([y_labels[beta_cols.index(c)] for c in present_cols])
    tick_step = max(1, len(x) // 12)
    ax.set_xticks(np.arange(0, len(x), tick_step))
    ax.set_xticklabels(x[::tick_step], rotation=45, ha="right")
    fig.colorbar(im, ax=ax, label="beta")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{case_id}_beta_heatmap.png"), dpi=180)
    plt.close(fig)

    if "entropy" in case_df.columns and case_df["entropy"].notna().any():
        fig, ax = plt.subplots(figsize=(max(8, len(x) * 0.18), 3))
        ax.plot(x, case_df["entropy"].astype(float), marker="o", linewidth=1)
        ax.set_title(f"{case_id} entropy | {ablation_mode} | {pairing_mode} | radius={radius}")
        ax.set_xlabel("TRUS slice index")
        ax.set_ylabel("normalized entropy")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{case_id}_entropy_curve.png"), dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to validation_attention_log.csv")
    parser.add_argument("--output_dir", required=True, help="Output directory for plots")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df = normalize_input(df)
    if "case_id" not in df.columns:
        raise ValueError("CSV must contain a case_id column.")
    if "trus_slice_idx" not in df.columns:
        raise ValueError("CSV must contain trus_slice_idx or trus_slice_index.")
    for case_id, case_df in df.groupby("case_id"):
        plot_case(str(case_id), case_df, args.output_dir)


if __name__ == "__main__":
    main()
