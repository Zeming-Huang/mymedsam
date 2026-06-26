#!/usr/bin/env python3
import argparse
import os
import subprocess
import sys


CORE_ABLATIONS = [
    ("core_original_index_r0", "original_index", 0, "normal"),
    ("core_random_neighbor_sampling_r1", "random_neighbor_sampling", 1, "normal"),
    ("core_average_neighbor_fusion_r1", "average_neighbor_fusion", 1, "normal"),
    ("core_ssca_no_entropy_r1", "ssca_no_entropy", 1, "normal"),
    ("core_ssca_entropy_r1", "ssca_entropy", 1, "normal"),
    ("core_center_only_same_params_r0", "center_only_with_same_params", 0, "normal"),
]

WINDOW_ABLATIONS = [
    (f"window_ssca_entropy_r{radius}", "ssca_entropy", radius, "normal")
    for radius in (0, 1, 2, 3)
]

PAIRING_ROBUSTNESS = [
    ("pair_original_normal", "original_index", 0, "normal"),
    ("pair_original_shift_plus_1", "original_index", 0, "shift_plus_1"),
    ("pair_original_shift_plus_3", "original_index", 0, "shift_plus_3"),
    ("pair_ssca_normal", "ssca_entropy", 1, "normal"),
    ("pair_ssca_shift_plus_1", "ssca_entropy", 1, "shift_plus_1"),
    ("pair_ssca_shift_plus_3", "ssca_entropy", 1, "shift_plus_3"),
    ("pair_ssca_same_patient_random", "ssca_entropy", 1, "same_patient_random"),
    ("pair_ssca_different_patient_random", "ssca_entropy", 1, "different_patient_random"),
]

MAIN_METHOD_EXPERIMENTS = [
    {
        "name": "E1_fixed_prior_r2_main",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-ssca_position_prior_weight", "0.3",
            "-ssca_position_prior_sigma", "0.75",
            "-transition_loss_weight", "0.0",
        ],
    },
]

FIXED_PRIOR_R2_EXTRA = [
    "-ssca_position_prior_weight", "0.3",
    "-ssca_position_prior_sigma", "0.75",
    "-slice_utility_loss_weight", "0.0",
    "-slice_corr_loss_weight", "0.0",
    "-transition_loss_weight", "0.0",
]

DGMMD_EXPERIMENTS = [
    {
        "name": "D0_fixed_prior_r2",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": FIXED_PRIOR_R2_EXTRA,
    },
    {
        "name": "D1_fixed_prior_r2_depth_gate",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": FIXED_PRIOR_R2_EXTRA + [
            "-depth_prior_enabled",
            "-depth_gate_enabled",
            "-lambda_depth_prior", "0.01",
            "-depth_gate_alpha_min", "0.05",
            "-depth_gate_alpha_max", "0.60",
        ],
    },
    {
        "name": "D2_fixed_prior_r2_dg_mmd",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": FIXED_PRIOR_R2_EXTRA + [
            "-depth_prior_enabled",
            "-use_depth_gated_mmd",
            "-mmd_loss_weight", "1.0",
            "-lambda_depth_prior", "0.01",
            "-dg_mmd_lambda_center", "0.005",
            "-dg_mmd_lambda_priv", "0.005",
            "-dg_mmd_min_priv_weight", "0.2",
        ],
    },
    {
        "name": "D3_fixed_prior_r2_depth_gate_dg_mmd",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": FIXED_PRIOR_R2_EXTRA + [
            "-depth_prior_enabled",
            "-depth_gate_enabled",
            "-use_depth_gated_mmd",
            "-mmd_loss_weight", "1.0",
            "-lambda_depth_prior", "0.01",
            "-depth_gate_alpha_min", "0.05",
            "-depth_gate_alpha_max", "0.60",
            "-dg_mmd_lambda_center", "0.005",
            "-dg_mmd_lambda_priv", "0.005",
            "-dg_mmd_min_priv_weight", "0.2",
        ],
    },
    {
        "name": "D4_fixed_prior_r2_depth_gate_dg_mmd_beta_mod",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": FIXED_PRIOR_R2_EXTRA + [
            "-depth_prior_enabled",
            "-depth_gate_enabled",
            "-use_depth_gated_mmd",
            "-beta_modulation_enabled",
            "-beta_modulation_mix_max", "0.2",
            "-mmd_loss_weight", "1.0",
            "-lambda_depth_prior", "0.01",
            "-depth_gate_alpha_min", "0.05",
            "-depth_gate_alpha_max", "0.60",
            "-dg_mmd_lambda_center", "0.005",
            "-dg_mmd_lambda_priv", "0.005",
            "-dg_mmd_min_priv_weight", "0.2",
        ],
    },
]

LOCALITY_R0_R1_EXPERIMENTS = [
    {
        "name": "R0_fixed_prior_r2_locality_0",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-ssca_position_prior_weight", "0.3",
            "-ssca_position_prior_sigma", "0.75",
            "-slice_utility_loss_weight", "0.0",
            "-slice_corr_loss_weight", "0.0",
            "-transition_loss_weight", "0.0",
        ],
    },
    {
        "name": "R1_fixed_prior_r2_locality_005",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-ssca_position_prior_weight", "0.3",
            "-ssca_position_prior_sigma", "0.75",
            "-slice_utility_loss_weight", "0.0",
            "-slice_corr_loss_weight", "0.05",
            "-transition_loss_weight", "0.0",
        ],
    },
]

LOCALITY_R2_EXPERIMENT = {
    "name": "R2_fixed_prior_r2_locality_005_dg_mmd",
    "ablation_mode": "ssca_entropy",
    "radius": 2,
    "pairing_mode": "normal",
    "extra": [
        "-ssca_position_prior_weight", "0.3",
        "-ssca_position_prior_sigma", "0.75",
        "-slice_utility_loss_weight", "0.0",
        "-slice_corr_loss_weight", "0.05",
        "-transition_loss_weight", "0.0",
        "-depth_prior_enabled",
        "-use_depth_gated_mmd",
        "-mmd_loss_weight", "1.0",
        "-lambda_depth_prior", "0.01",
        "-dg_mmd_lambda_center", "0.005",
        "-dg_mmd_lambda_priv", "0.005",
        "-dg_mmd_min_priv_weight", "0.2",
    ],
}

LOCALITY_EXPERIMENTS = LOCALITY_R0_R1_EXPERIMENTS + [LOCALITY_R2_EXPERIMENT]

SSCA_V4_EXPERIMENTS = [
    {
        "name": "E1_fixed_prior_r2_baseline",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-ssca_position_prior_weight", "0.3",
            "-ssca_position_prior_sigma", "0.75",
            "-transition_loss_weight", "0.0",
        ],
    },
    {
        "name": "E3_dynamic_prior_only_gt_transition_residual",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-use_dynamic_bandwidth_beta",
            "-dynamic_beta_mode", "prior_only",
            "-use_neighbor_residual_fusion",
            "-use_gt_transition_for_beta",
            "-use_gt_transition_for_neighbor_trust",
            "-transition_loss_weight", "1.0",
        ],
    },
    {
        "name": "E2_dynamic_prior_only_pred_transition_residual",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-use_dynamic_bandwidth_beta",
            "-dynamic_beta_mode", "prior_only",
            "-use_neighbor_residual_fusion",
            "-transition_loss_weight", "1.0",
        ],
    },
    {
        "name": "E4_dynamic_prior_only_pred_transition_weighted_sum",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-use_dynamic_bandwidth_beta",
            "-dynamic_beta_mode", "prior_only",
            "-transition_loss_weight", "1.0",
        ],
    },
    {
        "name": "E5_dynamic_prior_only_gt_transition_weighted_sum",
        "ablation_mode": "ssca_entropy",
        "radius": 2,
        "pairing_mode": "normal",
        "extra": [
            "-use_dynamic_bandwidth_beta",
            "-dynamic_beta_mode", "prior_only",
            "-use_gt_transition_for_beta",
            "-use_gt_transition_for_neighbor_trust",
            "-transition_loss_weight", "1.0",
        ],
    },
]


def selected_experiments(group):
    groups = {
        "main": MAIN_METHOD_EXPERIMENTS,
        "fixed_prior_r2": MAIN_METHOD_EXPERIMENTS,
        "dgmmd": DGMMD_EXPERIMENTS,
        "r_locality_r01": LOCALITY_R0_R1_EXPERIMENTS,
        "r_locality": LOCALITY_EXPERIMENTS,
        "core": CORE_ABLATIONS,
        "window": WINDOW_ABLATIONS,
        "pairing": PAIRING_ROBUSTNESS,
        "v4": SSCA_V4_EXPERIMENTS,
        "all": CORE_ABLATIONS + WINDOW_ABLATIONS + PAIRING_ROBUSTNESS,
    }
    return groups[group]


def normalize_experiment(exp):
    if isinstance(exp, dict):
        return (
            exp["name"],
            exp["ablation_mode"],
            exp["radius"],
            exp["pairing_mode"],
            list(exp.get("extra", [])),
        )
    name, ablation_mode, radius, pairing_mode = exp
    return name, ablation_mode, radius, pairing_mode, []


def build_command(args, name, ablation_mode, radius, pairing_mode, extra=None):
    work_dir = os.path.join(args.results_root, name)
    cache_dir = os.path.join(args.feature_cache_root, f"radius_{radius}")
    cmd = [
        args.python,
        "train_dual_modal.py",
        "-trus_data_root", args.trus_data_root,
        "-mri_data_root", args.mri_data_root,
        "-val_trus_data_root", args.val_trus_data_root,
        "-val_mri_data_root", args.val_mri_data_root,
        "-work_dir", work_dir,
        "-ablation_mode", ablation_mode,
        "-pairing_mode", pairing_mode,
        "-mri_window_radius", str(radius),
        "-ssca_descriptor_dim", str(args.ssca_descriptor_dim),
        "-ssca_beta_temperature", str(args.ssca_beta_temperature),
        "-ssca_min_confidence", str(args.ssca_min_confidence),
        "-ssca_position_prior_weight", str(args.ssca_position_prior_weight),
        "-ssca_position_prior_sigma", str(args.ssca_position_prior_sigma),
        "-ssca_max_window_size", str(args.ssca_max_window_size),
        "-slice_corr_loss_weight", str(args.slice_corr_loss_weight),
        "-slice_corr_prior_sigma", str(args.slice_corr_prior_sigma),
        "-slice_utility_loss_weight", "0.0",
        "-transition_cls_loss_weight", str(args.transition_cls_loss_weight),
        "-transition_reg_loss_weight", str(args.transition_reg_loss_weight),
        "-sigma_min", str(args.sigma_min),
        "-sigma_max", str(args.sigma_max),
        "-dynamic_bandwidth_use_gt_transition_prob", str(args.dynamic_bandwidth_use_gt_transition_prob),
        "-dynamic_bandwidth_warmup_epochs", str(args.dynamic_bandwidth_warmup_epochs),
        "-diagnostic_checkpoint_epochs", args.diagnostic_checkpoint_epochs,
        "-batch_size", str(args.batch_size),
        "-samples_per_epoch", str(args.samples_per_epoch),
        "-num_epochs", str(args.num_epochs),
        "-lr", str(args.lr),
        "-weight_decay", str(args.weight_decay),
        "-iou_loss_weight", str(args.iou_loss_weight),
        "-seg_loss_weight", str(args.seg_loss_weight),
        "-ce_loss_weight", str(args.ce_loss_weight),
        "-mmd_loss_weight", str(args.mmd_loss_weight),
        "-depth_embed_dim", str(args.depth_embed_dim),
        "-depth_prior_hidden_dim", str(args.depth_prior_hidden_dim),
        "-lambda_depth_prior", str(args.lambda_depth_prior),
        "-depth_gate_alpha_min", str(args.depth_gate_alpha_min),
        "-depth_gate_alpha_max", str(args.depth_gate_alpha_max),
        "-dg_mmd_project_dim", str(args.dg_mmd_project_dim),
        "-dg_mmd_lambda_center", str(args.dg_mmd_lambda_center),
        "-dg_mmd_lambda_priv", str(args.dg_mmd_lambda_priv),
        "-dg_mmd_min_priv_weight", str(args.dg_mmd_min_priv_weight),
        "-beta_modulation_mix_max", str(args.beta_modulation_mix_max),
        "-bbox_shift", str(args.bbox_shift),
        "-early_stopping_patience", str(args.early_stopping_patience),
        "-min_delta", str(args.min_delta),
        "-lr_scheduler", args.lr_scheduler,
        "-trus_pretrained_checkpoint", args.trus_pretrained_checkpoint,
        "-mri_pretrained_checkpoint", args.mri_pretrained_checkpoint,
        "-resume", "",
        "-slice_attention_log_interval", str(args.slice_attention_log_interval),
        "-final_results_checkpoint", args.final_results_checkpoint,
        "-feature_cache_dir", cache_dir,
        "-freeze_encoders",
        "--cache_encoder_features",
        "--no_best_result_generation",
        "--generate_final_results",
    ]
    if args.mixed_precision:
        cmd.append("-mixed_precision")
    if args.depth_prior_no_u_shape_regularization:
        cmd.append("-depth_prior_no_u_shape_regularization")
    if extra:
        cmd.extend(extra)
    return cmd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        choices=["main", "fixed_prior_r2", "dgmmd", "r_locality_r01", "r_locality", "core", "window", "pairing", "v4", "all"],
        default="main",
        help="Experiment group. Default is the fixed-prior r2 main method.",
    )
    parser.add_argument("--execute", action="store_true", help="Run commands instead of printing them.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--results_root", default="work_dir/ssca_experiments")
    parser.add_argument("--feature_cache_root", default="D:/ProstateCancerFeatureCache/ssca_experiments")
    parser.add_argument("--trus_data_root", default="E:/ProstateCancer/data/npy/TRUS_MRI_paired_train_lesion/trus/channel_0")
    parser.add_argument("--mri_data_root", default="E:/ProstateCancer/data/npy/TRUS_MRI_paired_train_lesion/mri/channel_0")
    parser.add_argument("--val_trus_data_root", default="E:/ProstateCancer/data/npy/TRUS_MRI_paired_val_lesion/trus/channel_0")
    parser.add_argument("--val_mri_data_root", default="E:/ProstateCancer/data/npy/TRUS_MRI_paired_val_lesion/mri/channel_0")
    parser.add_argument("--trus_pretrained_checkpoint", default="E:/ProstateCancer/MedSam/tinyMedSAM/work_dir/channel_0_trus_single/medsam_lite_best.pth")
    parser.add_argument("--mri_pretrained_checkpoint", default="E:/ProstateCancer/MedSam/tinyMedSAM/work_dir/channel_0_mri_single/medsam_lite_best.pth")
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--samples_per_epoch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.00054900441949227454)
    parser.add_argument("--weight_decay", type=float, default=8.088464292618784e-05)
    parser.add_argument("--iou_loss_weight", type=float, default=1.038183443069801)
    parser.add_argument("--seg_loss_weight", type=float, default=0.6536756603510201)
    parser.add_argument("--ce_loss_weight", type=float, default=1.2138877941863124)
    parser.add_argument("--mmd_loss_weight", type=float, default=0.050427937624551035)
    parser.add_argument("--depth_embed_dim", type=int, default=32)
    parser.add_argument("--depth_prior_hidden_dim", type=int, default=64)
    parser.add_argument("--lambda_depth_prior", type=float, default=0.01)
    parser.add_argument("--depth_prior_no_u_shape_regularization", action="store_true")
    parser.add_argument("--depth_gate_alpha_min", type=float, default=0.05)
    parser.add_argument("--depth_gate_alpha_max", type=float, default=0.60)
    parser.add_argument("--dg_mmd_project_dim", type=int, default=128)
    parser.add_argument("--dg_mmd_lambda_center", type=float, default=0.005)
    parser.add_argument("--dg_mmd_lambda_priv", type=float, default=0.005)
    parser.add_argument("--dg_mmd_min_priv_weight", type=float, default=0.2)
    parser.add_argument("--beta_modulation_mix_max", type=float, default=0.0)
    parser.add_argument("--ssca_descriptor_dim", type=int, default=128)
    parser.add_argument("--ssca_beta_temperature", type=float, default=0.1)
    parser.add_argument("--ssca_min_confidence", type=float, default=0.2)
    parser.add_argument("--ssca_position_prior_weight", type=float, default=0.0)
    parser.add_argument("--ssca_position_prior_sigma", type=float, default=0.75)
    parser.add_argument("--ssca_max_window_size", type=int, default=7)
    parser.add_argument("--slice_corr_loss_weight", type=float, default=0.0)
    parser.add_argument("--slice_corr_prior_sigma", type=float, default=0.75)
    parser.add_argument("--transition_cls_loss_weight", type=float, default=0.05)
    parser.add_argument("--transition_reg_loss_weight", type=float, default=0.01)
    parser.add_argument("--sigma_min", type=float, default=0.30)
    parser.add_argument("--sigma_max", type=float, default=1.25)
    parser.add_argument("--dynamic_bandwidth_use_gt_transition_prob", type=float, default=0.0)
    parser.add_argument("--dynamic_bandwidth_warmup_epochs", type=int, default=0)
    parser.add_argument("--diagnostic_checkpoint_epochs", default="1,3,6,8,12")
    parser.add_argument("--bbox_shift", type=int, default=3)
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=0.0061295169501196555)
    parser.add_argument("--lr_scheduler", default="cosine")
    parser.add_argument("--slice_attention_log_interval", type=int, default=20)
    parser.add_argument("--final_results_checkpoint", choices=["best_2d", "best_3d", "latest"], default="best_2d")
    parser.add_argument("--mixed_precision", action="store_true", default=True)
    args = parser.parse_args()

    os.makedirs(args.results_root, exist_ok=True)
    for exp in selected_experiments(args.group):
        cmd = build_command(args, *normalize_experiment(exp))
        print(" ".join(f'"{x}"' if " " in x else x for x in cmd))
        if args.execute:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
