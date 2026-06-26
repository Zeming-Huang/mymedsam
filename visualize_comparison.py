#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualize side-by-side comparisons between LiteMedSAM and PRISM predictions.
"""

import argparse
from glob import glob
from os.path import basename, join

import matplotlib.pyplot as plt
import numpy as np


def load_prediction_results(pred_dir):
    results = {}
    pred_files = sorted(glob(join(pred_dir, "**", "*.npz"), recursive=True))

    for pred_file in pred_files:
        case_name = basename(pred_file).split(".")[0]
        data = np.load(pred_file)
        results[case_name] = {"segs": data["segs"], "gts": data["gts"]}

    return results


def visualize_case_comparison(single_modal_results, dual_modal_results, case_name, save_dir):
    if case_name not in single_modal_results or case_name not in dual_modal_results:
        print(f"Warning: case {case_name} is missing in one result set")
        return

    single_data = single_modal_results[case_name]
    dual_data = dual_modal_results[case_name]

    mid_slice = single_data["segs"].shape[0] // 2
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    img_slice = dual_data["gts"][mid_slice]

    axes[0, 0].imshow(img_slice, cmap="gray")
    axes[0, 0].set_title(f"Input Image - {case_name}")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(img_slice, cmap="gray")
    axes[0, 1].imshow(single_data["gts"][mid_slice], alpha=0.5, cmap="Reds")
    axes[0, 1].set_title("LiteMedSAM - Ground Truth")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(img_slice, cmap="gray")
    axes[0, 2].imshow(single_data["segs"][mid_slice], alpha=0.5, cmap="Blues")
    axes[0, 2].set_title("LiteMedSAM - Prediction")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(img_slice, cmap="gray")
    axes[1, 0].set_title("Input Image")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(img_slice, cmap="gray")
    axes[1, 1].imshow(dual_data["gts"][mid_slice], alpha=0.5, cmap="Reds")
    axes[1, 1].set_title("PRISM - Ground Truth")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(img_slice, cmap="gray")
    axes[1, 2].imshow(dual_data["segs"][mid_slice], alpha=0.5, cmap="Greens")
    axes[1, 2].set_title("PRISM - Prediction")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(join(save_dir, f"{case_name}_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize LiteMedSAM vs PRISM predictions")
    parser.add_argument("-single_modal_dir", type=str, required=True, help="LiteMedSAM prediction directory")
    parser.add_argument("-dual_modal_dir", type=str, required=True, help="PRISM prediction directory")
    parser.add_argument("-save_dir", type=str, default="./comparison_visualizations", help="Output directory")
    parser.add_argument("-num_cases", type=int, default=5, help="Number of cases to visualize")

    args = parser.parse_args()

    import os

    os.makedirs(args.save_dir, exist_ok=True)

    print("Loading LiteMedSAM results...")
    single_modal_results = load_prediction_results(args.single_modal_dir)

    print("Loading PRISM results...")
    dual_modal_results = load_prediction_results(args.dual_modal_dir)

    common_cases = set(single_modal_results.keys()) & set(dual_modal_results.keys())
    print(f"Found {len(common_cases)} common cases")

    cases_to_visualize = list(common_cases)[: args.num_cases]
    for case_name in cases_to_visualize:
        print(f"Visualizing case: {case_name}")
        visualize_case_comparison(single_modal_results, dual_modal_results, case_name, args.save_dir)

    print(f"Saved comparison figures to: {args.save_dir}")


if __name__ == "__main__":
    main()
