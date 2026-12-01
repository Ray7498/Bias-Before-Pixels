#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.config import Config
from src.constants import ATTRIBUTES, MODEL_DIR_MAP, safe_name
from src.paths import MODELS_DIR, ground_truth_csv, native_features_path, native_output_dir
from model import l2_normalize, load_probe, scale


def main():
    parser = argparse.ArgumentParser(description="Predictions on Test Set")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "config.yaml"), help="Path to YAML config file.")
    parser.add_argument("--model_name", type=str, default=None, choices=list(MODEL_DIR_MAP), help="Defaults to data.Model_Name of the config.")
    parser.add_argument("--data_root", type=str, default=str(MODELS_DIR),
                        help=f"Root directory containing the model folders")
    parser.add_argument("--attribute", type=str, default=None, choices=list(ATTRIBUTES), help="Defaults to data.attribute of the config.")
    args = parser.parse_args()
    config = Config(args.config)
    args.model_name = args.model_name or config.data["Model_Name"]
    args.attribute = args.attribute or config.data["attribute"]
    out_dir = native_output_dir(args.model_name, args.attribute)
    probe, scaler, use_l2 = load_probe(out_dir)
    test = pd.read_csv(ground_truth_csv(args.data_root, args.model_name, args.attribute, "TEST"),
                       dtype={"prompt": str, "Image_Path": str}, keep_default_na=False)
    X = np.load(native_features_path(out_dir, "TEST"))
    if use_l2:
        X = l2_normalize(X)
    with torch.no_grad():
        preds = probe(torch.from_numpy(scale(X, scaler))).numpy() 
    classes = ATTRIBUTES[args.attribute]["classes"]
    for i, name in enumerate(classes):
        test[f"Pred_{safe_name(name)}"] = preds[:, i]
    out_path = os.path.join(out_dir, "TEST_preds.csv")
    test.to_csv(out_path, index=False)
    print(f"Predicted {len(test)} test prompts | saved to: {out_path}")


if __name__ == "__main__":
    main()