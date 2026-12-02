import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from src.config import Config
from src.constants import ATTRIBUTES, MODEL_DIR_MAP, SPLITS
from src.paths import MODELS_DIR, ground_truth_csv, native_features_path, native_output_dir
from text_encoders import embed_prompt, load_pipeline


@torch.no_grad()
def extract_features(texts: list, pipe, model_name: str, pooling: str) -> np.ndarray:
    features = []
    for text in tqdm(texts, desc=f"Extracting features ({model_name})"):
        features.append(embed_prompt(pipe, model_name, text, pooling).cpu().numpy())
        torch.cuda.empty_cache()
    return np.concatenate(features, axis=0)


def main():
    parser = argparse.ArgumentParser(description="Feature extraction using the model's own text encoder")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "config.yaml"), help="Path to YAML config file.")
    parser.add_argument("--model_name", type=str, default=None, choices=list(MODEL_DIR_MAP), help="Defaults to data.Model_Name of the config.")
    parser.add_argument("--data_root", type=str, default=str(MODELS_DIR),
                        help=f"Root directory containing the model folders (default: {MODELS_DIR})")
    parser.add_argument("--attribute", type=str, default=None, choices=list(ATTRIBUTES), help="Defaults to data.attribute of the config.")
    parser.add_argument("--pooling", type=str, default=None, choices=["last_token", "mean"],
                        help="Pooling over the tokens. Defaults to model.pooling of the config.")
    args = parser.parse_args()
    config = Config(args.config)
    args.model_name = args.model_name or config.data["Model_Name"]
    args.attribute = args.attribute or config.data["attribute"]
    args.pooling = args.pooling or config.model["pooling"]
    pooling = "mean" if args.model_name == "sdxl" else args.pooling
    out_dir = native_output_dir(args.model_name, args.attribute)
    os.makedirs(out_dir, exist_ok=True)
    pipe = load_pipeline(args.model_name)
    print(f"\nModel: {args.model_name} | Pooling: {pooling} | Output dir: {out_dir}")
    for split in SPLITS:
        csv_path = ground_truth_csv(args.data_root, args.model_name, args.attribute, split)
        texts = pd.read_csv(csv_path, usecols=["prompt"], dtype=str, keep_default_na=False)["prompt"].tolist()
        print(f"\n{'─' * 50}\n{split}: {len(texts)} prompts from {csv_path}")
        features = extract_features(texts, pipe, args.model_name, pooling)
        np.save(native_features_path(out_dir, split), features)
        print(f"  Saved to: {native_features_path(out_dir, split)} (Shape: {features.shape})")
    print(f"\n✓ Feature extraction complete for model '{args.model_name}'.")


if __name__ == "__main__":
    main()