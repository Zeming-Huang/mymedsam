#!/usr/bin/env python3
import argparse
import os

import pandas as pd


SUMMARY_COLUMNS = [
    "experiment name",
    "ablation mode",
    "pairing mode",
    "radius",
    "2D DSC mean",
    "2D DSC std",
    "3D DSC mean",
    "3D DSC std",
    "3D IoU mean",
    "3D IoU std",
    "HD95 mean",
    "HD95 std",
    "ASD mean",
    "ASD std",
    "RVD mean",
    "RVD std",
    "mean beta entropy",
    "mean confidence",
]


def mean_std(df, candidates):
    for col in candidates:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(values) > 0:
                return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0
    return "", ""


def dice_to_iou_mean_std(df, candidates):
    for col in candidates:
        if col in df.columns:
            dice = pd.to_numeric(df[col], errors="coerce").dropna()
            dice = dice[(dice >= 0) & (dice <= 1)]
            if len(dice) > 0:
                iou = dice / (2.0 - dice)
                return float(iou.mean()), float(iou.std(ddof=1)) if len(iou) > 1 else 0.0
    return "", ""


def first_nonempty(df, candidates, default=""):
    for col in candidates:
        if col in df.columns:
            values = df[col].dropna()
            if len(values) > 0:
                return values.iloc[0]
    return default


def summarize_run(run_dir):
    metrics_path = os.path.join(run_dir, "best_dice_results", "validation_results_latest.csv")
    attention_path = os.path.join(run_dir, "validation_attention_log.csv")
    train_attention_path = os.path.join(run_dir, "slice_attention_log.csv")
    if not os.path.isfile(metrics_path):
        return None

    metrics = pd.read_csv(metrics_path)
    if os.path.isfile(attention_path):
        attention = pd.read_csv(attention_path)
    elif os.path.isfile(train_attention_path):
        attention = pd.read_csv(train_attention_path)
    else:
        attention = pd.DataFrame()

    d2_mean, d2_std = mean_std(metrics, ["dice_2d_mean", "dice_2d", "2d_dice"])
    d3_mean, d3_std = mean_std(metrics, ["dice_3d", "Dice_3D_Overall", "3d_dice"])
    iou3_mean, iou3_std = mean_std(metrics, ["iou_3d", "IoU_3D_Overall", "3d_iou"])
    if iou3_mean == "":
        iou3_mean, iou3_std = dice_to_iou_mean_std(metrics, ["dice_3d", "Dice_3D_Overall", "3d_dice"])
    hd_mean, hd_std = mean_std(metrics, ["hd_95_mean", "hd95_2d", "hd95", "HD95"])
    asd_mean, asd_std = mean_std(metrics, ["asd", "ASD"])
    rvd_mean, rvd_std = mean_std(metrics, ["rvd", "RVD"])
    entropy_mean, _ = mean_std(attention, ["entropy"])
    confidence_mean, _ = mean_std(attention, ["confidence"])

    return {
        "experiment name": os.path.basename(run_dir),
        "ablation mode": first_nonempty(attention, ["ablation_mode"], ""),
        "pairing mode": first_nonempty(attention, ["pairing_mode"], ""),
        "radius": first_nonempty(attention, ["mri_window_radius"], ""),
        "2D DSC mean": d2_mean,
        "2D DSC std": d2_std,
        "3D DSC mean": d3_mean,
        "3D DSC std": d3_std,
        "3D IoU mean": iou3_mean,
        "3D IoU std": iou3_std,
        "HD95 mean": hd_mean,
        "HD95 std": hd_std,
        "ASD mean": asd_mean,
        "ASD std": asd_std,
        "RVD mean": rvd_mean,
        "RVD std": rvd_std,
        "mean beta entropy": entropy_mean,
        "mean confidence": confidence_mean,
    }


def find_run_dirs(results_root):
    for root, dirs, files in os.walk(results_root):
        if os.path.isfile(os.path.join(root, "best_dice_results", "validation_results_latest.csv")):
            yield root


def dataframe_to_markdown(df):
    headers = list(df.columns)
    rows = [[("" if pd.isna(value) else str(value)) for value in row] for row in df.to_numpy()]
    table = []
    table.append("| " + " | ".join(headers) + " |")
    table.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        table.append("| " + " | ".join(row) + " |")
    return "\n".join(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", required=True)
    args = parser.parse_args()

    rows = []
    for run_dir in sorted(find_run_dirs(args.results_root)):
        row = summarize_run(run_dir)
        if row is not None:
            rows.append(row)

    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    csv_path = os.path.join(args.results_root, "summary_metrics.csv")
    md_path = os.path.join(args.results_root, "summary_metrics.md")
    summary.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(dataframe_to_markdown(summary))
        f.write("\n")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
