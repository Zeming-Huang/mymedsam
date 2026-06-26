import argparse
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd


METRIC_COLUMNS = {
    "dsc": "Dice_3D_Overall",
    "iou": "IoU_3D_Overall",
    "recall": "Sensitivity_2D_Mean",
    "precision": "Precision_2D_Mean",
    "hd95": "HD95_3D_mm",
    "asd": "ASD_3D_mm",
    "rvd": "Relative_Volume_Diff_%",
}


def case_group(case_name: str) -> str:
    return re.sub(r"__frame_.*$", "", str(case_name))


def stable_group_split(groups, calib_fraction: float, seed: int):
    rows = []
    for group in sorted(set(groups)):
        digest = hashlib.md5(f"{seed}:{group}".encode("utf-8")).hexdigest()
        score = int(digest[:8], 16) / float(0xFFFFFFFF)
        rows.append((group, score))
    rows = sorted(rows, key=lambda x: x[1])
    n_calib = max(1, min(len(rows) - 1, round(len(rows) * calib_fraction)))
    calib = {group for group, _ in rows[:n_calib]}
    holdout = {group for group, _ in rows[n_calib:]}
    return calib, holdout


def load_sweep(sweep_dir: Path, model_name: str):
    rows = []
    for csv_path in sorted(sweep_dir.glob("*/evaluation_results_comprehensive.csv")):
        setting = csv_path.parent.name
        df = pd.read_csv(csv_path)
        if "case" not in df.columns:
            raise ValueError(f"{csv_path} does not contain a case column")
        df = df.copy()
        df["model"] = model_name
        df["setting"] = setting
        df["group"] = df["case"].map(case_group)
        rows.append(df)
    if not rows:
        raise FileNotFoundError(f"No evaluation_results_comprehensive.csv found under {sweep_dir}")
    return pd.concat(rows, ignore_index=True)


def summarize(df):
    row = {"n": len(df), "n_groups": df["group"].nunique()}
    for name, col in METRIC_COLUMNS.items():
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            row[f"{name}_mean"] = values.mean()
            row[f"{name}_std"] = values.std(ddof=0)
    return row


def select_setting(df, calib_groups, optimize_metric):
    metric_col = METRIC_COLUMNS[optimize_metric]
    calib = df[df["group"].isin(calib_groups)]
    scores = (
        calib.groupby("setting")[metric_col]
        .mean()
        .sort_values(ascending=False)
    )
    if scores.empty:
        raise ValueError("Calibration split is empty")
    return scores.index[0], scores.iloc[0], scores


def paired_delta(df_a, df_b, setting_a, setting_b, holdout_groups):
    metric_col = METRIC_COLUMNS["dsc"]
    a = df_a[(df_a["setting"] == setting_a) & (df_a["group"].isin(holdout_groups))]
    b = df_b[(df_b["setting"] == setting_b) & (df_b["group"].isin(holdout_groups))]
    a = a.set_index("case")[metric_col]
    b = b.set_index("case")[metric_col]
    common = a.index.intersection(b.index)
    diff = a.loc[common] - b.loc[common]
    return {
        "n": len(common),
        "mean_dsc_delta": diff.mean(),
        "median_dsc_delta": diff.median(),
        "win_rate": float((diff > 0).mean()) if len(diff) else np.nan,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Select deployment threshold on grouped calibration cases and report holdout metrics."
    )
    parser.add_argument("--sweep", action="append", nargs=2, metavar=("MODEL", "DIR"), required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--calib_fraction", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=20260625)
    parser.add_argument("--optimize_metric", choices=sorted(METRIC_COLUMNS), default="dsc")
    args = parser.parse_args()

    if not 0.0 < args.calib_fraction < 1.0:
        raise ValueError("--calib_fraction must be in (0, 1)")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sweeps = {
        model: load_sweep(Path(path), model)
        for model, path in args.sweep
    }
    all_groups = sorted(set().union(*(set(df["group"]) for df in sweeps.values())))
    calib_groups, holdout_groups = stable_group_split(all_groups, args.calib_fraction, args.seed)

    split_df = pd.DataFrame(
        [{"group": g, "split": "calib" if g in calib_groups else "holdout"} for g in all_groups]
    )
    split_df.to_csv(output_dir / "group_split.csv", index=False)

    summary_rows = []
    selected = {}
    for model, df in sweeps.items():
        setting, calib_score, scores = select_setting(df, calib_groups, args.optimize_metric)
        selected[model] = setting
        scores.rename("calib_score").reset_index().to_csv(
            output_dir / f"{model}_calib_scores.csv", index=False
        )
        for split_name, groups in [("calib", calib_groups), ("holdout", holdout_groups), ("all", all_groups)]:
            subset = df[(df["setting"] == setting) & (df["group"].isin(groups))]
            row = {
                "model": model,
                "selected_setting": setting,
                "selected_calib_score": calib_score,
                "split": split_name,
            }
            row.update(summarize(subset))
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "calibrated_holdout_summary.csv", index=False)

    comparison_rows = []
    models = list(sweeps)
    for i, model_a in enumerate(models):
        for model_b in models[i + 1:]:
            row = {
                "comparison": f"{model_a} - {model_b}",
                "setting_a": selected[model_a],
                "setting_b": selected[model_b],
            }
            row.update(
                paired_delta(
                    sweeps[model_a],
                    sweeps[model_b],
                    selected[model_a],
                    selected[model_b],
                    holdout_groups,
                )
            )
            comparison_rows.append(row)
    comparisons = pd.DataFrame(comparison_rows)
    comparisons.to_csv(output_dir / "holdout_pairwise_dsc_delta.csv", index=False)

    md_lines = [
        f"Calibration groups: {len(calib_groups)}",
        f"Holdout groups: {len(holdout_groups)}",
        "",
        "| model | selected | split | n | groups | DSC | IoU | Recall | Precision | HD95 | ASD | RVD |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in summary.iterrows():
        md_lines.append(
            "| "
            + " | ".join(
                [
                    str(row["model"]),
                    str(row["selected_setting"]),
                    str(row["split"]),
                    str(int(row["n"])),
                    str(int(row["n_groups"])),
                    f"{row['dsc_mean']:.4f}",
                    f"{row['iou_mean']:.4f}",
                    f"{row['recall_mean']:.4f}",
                    f"{row['precision_mean']:.4f}",
                    f"{row['hd95_mean']:.4f}",
                    f"{row['asd_mean']:.4f}",
                    f"{row['rvd_mean']:.4f}",
                ]
            )
            + " |"
        )
    if len(comparisons):
        md_lines.extend(
            [
                "",
                "| comparison | setting A | setting B | n | mean DSC delta | median DSC delta | win rate |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for _, row in comparisons.iterrows():
            md_lines.append(
                "| "
                + " | ".join(
                    [
                        str(row["comparison"]),
                        str(row["setting_a"]),
                        str(row["setting_b"]),
                        str(int(row["n"])),
                        f"{row['mean_dsc_delta']:.5f}",
                        f"{row['median_dsc_delta']:.5f}",
                        f"{row['win_rate']:.3f}",
                    ]
                )
                + " |"
            )
    (output_dir / "calibrated_holdout_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
