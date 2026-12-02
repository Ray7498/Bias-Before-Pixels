import warnings
warnings.filterwarnings("ignore")
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
import argparse
import os
from pathlib import Path
import pandas as pd
import torch
from tqdm import tqdm
from src.config import Config
from src.constants import ATTRIBUTE_BY_NUM_CLASSES, ATTRIBUTES, safe_name
from src.paths import MODELS_DIR, checkpoint_dir, ground_truth_csv, model_dir
from model_factory import build_model
from utils import get_device, load_checkpoint


def get_pred_columns(num_outputs: int) -> list[str]:
    return [f"Pred_{safe_name(cat)}" for cat in ATTRIBUTES[ATTRIBUTE_BY_NUM_CLASSES[num_outputs]]["classes"]]


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on prompt CSV and save predictions.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "config.yaml"), help="Path to YAML config file.")
    parser.add_argument("--input", type=str, default=None, help="Input CSV with a prompt column. Defaults to the TEST.csv of the config's model and attribute.")
    parser.add_argument("--output", type=str, default=None, help="Defaults to MODELS/<model>/RESULTS/TEST_preds.csv (TEST_preds_race.csv for race).")
    parser.add_argument("--batch_size", type=int, default=32, help="Prompts per forward pass.")
    return parser.parse_args()


def predict_distribution_batch(model, tokenizer, text_prompts, max_length, device, pred_cols):
    encoding = tokenizer(
        text_prompts,
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    with torch.no_grad():
        distribution, _ = model(input_ids, attention_mask)
    dist = distribution.cpu().numpy()
    batch_preds = []
    for row in dist:
        batch_preds.append({col: float(row[idx]) for idx, col in enumerate(pred_cols)})
    return batch_preds


def process_prompts(df, model, tokenizer, max_length, device, output_path, batch_size, pred_cols):
    print(f"\nGenerating predictions for {len(df)} instances (batch_size={batch_size})...")
    prompt_col = "prompt" if "prompt" in df.columns else "text_prompt"
    prompts = df[prompt_col].fillna("").tolist()
    all_preds = []
    for start in tqdm(range(0, len(prompts), batch_size), desc="Predicting"):
        batch_prompts = prompts[start : start + batch_size]
        preds = predict_distribution_batch(
            model, tokenizer, batch_prompts, max_length, device, pred_cols
        )
        all_preds.extend(preds)
    results_df = df.copy()
    preds_df = pd.DataFrame(all_preds, index=results_df.index)
    for col in pred_cols:
        results_df[col] = preds_df[col]
    results_df.to_csv(output_path, index=False)
    print(f"✓ Predictions saved to {output_path}")


def main():
    args = parse_args()
    config = Config(args.config)
    print("Attribute Distribution Surrogate Prediction")
    device = get_device(config)
    model_name = config.data["Model_Name"]
    num_outputs = config.model.get("output", 2)
    attribute = ATTRIBUTE_BY_NUM_CLASSES[num_outputs]
    pred_cols = get_pred_columns(num_outputs)
    checkpoint_path = checkpoint_dir(model_name, attribute, config.training.get("checkpoint_name")) / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}. Please train the model first.")
    model, tokenizer = build_model(config)
    max_length = config.data["max_length"]
    load_checkpoint(model, str(checkpoint_path), device)
    model = model.to(device)
    model.eval()
    input_path = args.input or ground_truth_csv(MODELS_DIR, model_name, attribute, "TEST")
    default_name = "TEST_preds.csv" if attribute == "gender" else f"TEST_preds_{attribute}.csv"
    output_path = args.output or str(MODELS_DIR / model_dir(model_name) / "RESULTS" / default_name)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    test_df = pd.read_csv(input_path)
    process_prompts(
        test_df, model, tokenizer, max_length, device, output_path, args.batch_size, pred_cols
    )


if __name__ == "__main__":
    main()