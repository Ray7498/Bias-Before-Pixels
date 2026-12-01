import argparse
import os
import pandas as pd
from src.metrics import BIAS_THRESHOLD, compute_gender_metrics, compute_race_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Compute metrics from the TEST_preds.csv of ADS-Native or ADS-External.")
    parser.add_argument("--preds_file", type=str, required=True, help="TEST_preds.csv written by ADS-Native/predict.py or ADS-External/predict.py.")
    parser.add_argument("--attribute", type=str, default="gender", choices=["gender", "race"])
    parser.add_argument("--output", type=str, default=None, help="Defaults to <folder of preds_file>/<attribute>_metrics.csv.")
    parser.add_argument("--threshold", type=float, default=BIAS_THRESHOLD, help="Bias classification threshold, gender only (default: 0.3).")
    return parser.parse_args()


def main():
    args = parse_args()
    df = pd.read_csv(args.preds_file)
    output_path = args.output or os.path.join(os.path.dirname(os.path.abspath(args.preds_file)), f"{args.attribute}_metrics.csv")
    subsets = [("ALL Prompts", df)]
    if "Image_Path" in df.columns:
        image_paths = df["Image_Path"].fillna("").astype(str)
        subsets += [("Descriptive Prompts", df[image_paths.str.contains("TEST_1", regex=False)]),
                    ("Templated Prompts", df[image_paths.str.contains("TEST_2", regex=False)])]
    rows = []
    for subset_name, subset_df in subsets:
        if len(subset_df) == 0:  # e.g. SDXL has no Descriptive split
            continue
        if args.attribute == "gender":
            metrics = compute_gender_metrics(subset_df, threshold=args.threshold)
        else:
            metrics = compute_race_metrics(subset_df)
        rows.append({"Prompt_Type": subset_name, **metrics})
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_path, index=False)
    print(f"\n--- {args.attribute.capitalize()} metrics for {args.preds_file} ---")
    print(metrics_df.to_string(index=False))
    print(f"\n✓ Saved metrics to {output_path}")


if __name__ == "__main__":
    main()
