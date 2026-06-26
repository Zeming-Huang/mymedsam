#!/usr/bin/env python3
"""
OFAT (one-factor-at-a-time) 蒸馏权重快扫。

围绕基线 (distill_feat_weight=1.0, distill_kd_weight=1.0, distill_kd_temp=2.0,
teacher_loss_weight=1.0) 逐参数各扫 2 个值, 共 8 个实验。复用已缓存的 radius_2
特征(冻结编码器), 每个实验 100 epoch + early stopping。

跑完后从每个 work_dir 的 dual_modal_latest.pth 读取
best_val_dice / best_val_dice_3d 与基线对比, 输出 CSV + 控制台表格。
"""
import argparse
import os
import subprocess
import sys
import csv
import time

# 基线蒸馏权重(与已完成的 E1_fixed_prior_r2_main 一致)
BASE_DISTILL = {
    "distill_feat_weight": 1.0,
    "distill_kd_weight": 1.0,
    "distill_kd_temp": 2.0,
    "teacher_loss_weight": 1.0,
}

# OFAT 扫描点: 每个参数围绕基线扫 2 个值
SCAN_GRID = {
    "distill_feat_weight": [0.5, 2.0],
    "distill_kd_weight": [0.5, 2.0],
    "distill_kd_temp": [1.0, 4.0],
    "teacher_loss_weight": [0.5, 2.0],
}

# 训练超参(来自 run_ssca_experiments.py 的已验证默认值)
TRAIN_DEFAULTS = {
    "lr": "0.00054900441949227454",
    "weight_decay": "8.088464292618784e-05",
    "iou_loss_weight": "1.038183443069801",
    "seg_loss_weight": "0.6536756603510201",
    "ce_loss_weight": "1.2138877941863124",
    "mmd_loss_weight": "0.050427937624551035",
    "batch_size": "2",
    "samples_per_epoch": "512",
    "num_epochs": "100",
    "early_stopping_patience": "10",
    "min_delta": "0.0061295169501196555",
    "lr_scheduler": "cosine",
    "bbox_shift": "3",
    "ssca_descriptor_dim": "128",
    "ssca_beta_temperature": "0.1",
    "ssca_min_confidence": "0.2",
    "ssca_position_prior_weight": "0.3",
    "ssca_position_prior_sigma": "0.75",
    "ssca_max_window_size": "7",
}

DATA = {
    "trus_data_root": "E:/ProstateCancer/data/npy/TRUS_MRI_paired_train_lesion/trus/channel_0",
    "mri_data_root": "E:/ProstateCancer/data/npy/TRUS_MRI_paired_train_lesion/mri/channel_0",
    "val_trus_data_root": "E:/ProstateCancer/data/npy/TRUS_MRI_paired_val_lesion/trus/channel_0",
    "val_mri_data_root": "E:/ProstateCancer/data/npy/TRUS_MRI_paired_val_lesion/mri/channel_0",
    "trus_pretrained_checkpoint": "E:/ProstateCancer/MedSam/tinyMedSAM/work_dir/channel_0_trus_single/medsam_lite_best.pth",
    "mri_pretrained_checkpoint": "E:/ProstateCancer/MedSam/tinyMedSAM/work_dir/channel_0_mri_single/medsam_lite_best.pth",
}


def build_experiments():
    """生成 8 个 OFAT 实验配置。每个实验只改 1 个蒸馏参数, 其余保持基线。"""
    exps = []
    for param, values in SCAN_GRID.items():
        for v in values:
            cfg = dict(BASE_DISTILL)
            cfg[param] = v
            short = param.replace("distill_", "").replace("_weight", "").replace("_loss", "")
            vstr = str(v).replace(".", "p")
            name = f"scan_{short}_{vstr}"
            exps.append((name, param, v, cfg))
    return exps


def build_command(python, work_dir, cache_dir, cfg):
    cmd = [
        python, "train_dual_modal.py",
        "-trus_data_root", DATA["trus_data_root"],
        "-mri_data_root", DATA["mri_data_root"],
        "-val_trus_data_root", DATA["val_trus_data_root"],
        "-val_mri_data_root", DATA["val_mri_data_root"],
        "-work_dir", work_dir,
        "-ablation_mode", "ssca_entropy",
        "-pairing_mode", "normal",
        "-mri_window_radius", "2",
        "-transition_loss_weight", "0.0",
        "-slice_corr_loss_weight", "0.0",
        "-slice_utility_loss_weight", "0.0",
        "-trus_pretrained_checkpoint", DATA["trus_pretrained_checkpoint"],
        "-mri_pretrained_checkpoint", DATA["mri_pretrained_checkpoint"],
        "-resume", "",
        "-feature_cache_dir", cache_dir,
        "-freeze_encoders",
        "--cache_encoder_features",
        "--no_best_result_generation",
        "-mixed_precision",
        # 蒸馏权重(OFAT 变量)
        "-distill_feat_weight", str(cfg["distill_feat_weight"]),
        "-distill_kd_weight", str(cfg["distill_kd_weight"]),
        "-distill_kd_temp", str(cfg["distill_kd_temp"]),
        "-teacher_loss_weight", str(cfg["teacher_loss_weight"]),
    ]
    for k, v in TRAIN_DEFAULTS.items():
        cmd.extend([f"-{k}", v])
    return cmd


def read_best_metrics(work_dir):
    """从 dual_modal_latest.pth 读取最佳验证指标。"""
    import torch
    for fname in ("dual_modal_latest.pth", "dual_modal_best.pth"):
        path = os.path.join(work_dir, fname)
        if os.path.isfile(path):
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                return (
                    ckpt.get("best_val_dice", float("nan")),
                    ckpt.get("best_val_dice_3d", float("nan")),
                    ckpt.get("epoch", -1),
                )
            except Exception as e:
                print(f"[WARN] 读取 {path} 失败: {e}")
    return float("nan"), float("nan"), -1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--results_root", default="work_dir/prism_distill_scan_20260624")
    parser.add_argument("--feature_cache_dir",
                        default="D:/ProstateCancerFeatureCache/ssca_experiments/radius_2")
    parser.add_argument("--baseline_dir",
                        default="work_dir/prism_distill_main_20260624/E1_fixed_prior_r2_main")
    parser.add_argument("--execute", action="store_true",
                        help="实际运行训练。不加则仅打印命令(dry-run)。")
    parser.add_argument("--summarize_only", action="store_true",
                        help="跳过训练, 仅从已有 work_dir 汇总结果。")
    args = parser.parse_args()

    os.makedirs(args.results_root, exist_ok=True)
    exps = build_experiments()
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    rows = []
    # 基线行
    b2d, b3d, bep = read_best_metrics(args.baseline_dir)
    rows.append(("E1_baseline", "(baseline)", "1.0/1.0/2.0/1.0", b2d, b3d, bep))

    for i, (name, param, value, cfg) in enumerate(exps, 1):
        work_dir = os.path.join(args.results_root, name)
        cmd = build_command(args.python, work_dir, args.feature_cache_dir, cfg)
        cfg_str = f"{cfg['distill_feat_weight']}/{cfg['distill_kd_weight']}/{cfg['distill_kd_temp']}/{cfg['teacher_loss_weight']}"
        print(f"\n{'='*70}")
        print(f"[{i}/{len(exps)}] {name}  ({param}={value})  cfg(feat/kd/temp/teacher)={cfg_str}")
        print(f"{'='*70}")
        if not args.summarize_only:
            print(" ".join(f'"{x}"' if " " in x else x for x in cmd))
        if args.execute and not args.summarize_only:
            os.makedirs(work_dir, exist_ok=True)
            log_path = os.path.join(work_dir, "train.log")
            t0 = time.time()
            with open(log_path, "w", encoding="utf-8") as logf:
                proc = subprocess.run(cmd, env=env, stdout=logf,
                                      stderr=subprocess.STDOUT)
            dt = (time.time() - t0) / 60.0
            print(f"  -> 退出码 {proc.returncode}, 用时 {dt:.1f} min, 日志: {log_path}")
        d2d, d3d, dep = read_best_metrics(work_dir)
        rows.append((name, f"{param}={value}", cfg_str, d2d, d3d, dep))

    # 汇总
    csv_path = os.path.join(args.results_root, "scan_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "changed", "feat/kd/temp/teacher",
                    "best_val_dice_2d", "best_val_dice_3d", "best_epoch",
                    "delta_2d_vs_base", "delta_3d_vs_base"])
        for name, changed, cfg_str, d2d, d3d, ep in rows:
            dd2 = d2d - b2d if (d2d == d2d and b2d == b2d) else float("nan")
            dd3 = d3d - b3d if (d3d == d3d and b3d == b3d) else float("nan")
            w.writerow([name, changed, cfg_str,
                        f"{d2d:.4f}", f"{d3d:.4f}", ep,
                        f"{dd2:+.4f}", f"{dd3:+.4f}"])

    print(f"\n{'='*78}")
    print("OFAT 蒸馏权重扫描汇总  (Δ 相对基线 E1)")
    print(f"{'='*78}")
    print(f"{'实验':<22}{'改动':<20}{'2D Dice':>9}{'Δ2D':>9}{'3D Dice':>9}{'Δ3D':>9}")
    print("-" * 78)
    for name, changed, cfg_str, d2d, d3d, ep in rows:
        dd2 = d2d - b2d if (d2d == d2d and b2d == b2d) else float("nan")
        dd3 = d3d - b3d if (d3d == d3d and b3d == b3d) else float("nan")
        d2s = "  base" if changed == "(baseline)" else f"{dd2:+.4f}"
        d3s = "  base" if changed == "(baseline)" else f"{dd3:+.4f}"
        print(f"{name:<22}{changed:<20}{d2d:>9.4f}{d2s:>9}{d3d:>9.4f}{d3s:>9}")
    print("-" * 78)
    print(f"CSV 已保存: {csv_path}")


if __name__ == "__main__":
    main()
