#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from src.config import Config
from src.constants import ATTRIBUTES, MODEL_DIR_MAP
from src.losses import KLDivergenceLoss
from src.paths import MODELS_DIR, ground_truth_csv, native_features_path, native_output_dir
from model import AttributeDistributionSurrogateNative, l2_normalize, save_probe, scale


def load_split(data_root: str, model_name: str, attribute: str, split: str):
    X = np.load(native_features_path(native_output_dir(model_name, attribute), split))
    csv_path = ground_truth_csv(data_root, model_name, attribute, split)
    classes = ATTRIBUTES[attribute]["classes"]
    return X, pd.read_csv(csv_path, usecols=classes)[classes].to_numpy(np.float32)


def train_one_config(X_train, y_train, X_val, y_val, lr, wd, config):
    """Train one probe with early stopping. Returns (best validation loss, state dict at that epoch)."""
    model = AttributeDistributionSurrogateNative(X_train.shape[1], y_train.shape[1], config.model["dropout"]).to(X_train.device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    criterion = KLDivergenceLoss()
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=config.training["batch_size"], shuffle=True)
    best_val_loss, best_state, patience_counter = float("inf"), None, 0
    for _ in range(config.training["max_epochs"]):
        model.train()
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            criterion(model(batch_X), batch_y).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.training["patience"]:
                break
    return best_val_loss, best_state


def grid_search(X_train, y_train, X_val, y_val, config):
    print("Hyperparameter search (learning rate × weight decay):")
    best_loss, best_lr, best_wd, best_state = float("inf"), None, None, None
    for lr in config.training["learning_rates"]:
        for wd in config.training["weight_decays"]:
            torch.manual_seed(config.data["seed"])  # every configuration starts from the same random state
            val_loss, state = train_one_config(X_train, y_train, X_val, y_val, lr, wd, config)
            is_best = val_loss < best_loss
            print(f"  lr={lr:.0e}  wd={wd:.0e}  |  val_KL={val_loss:.6f}{' ◀ best' if is_best else ''}")
            if is_best:
                best_loss, best_lr, best_wd, best_state = val_loss, lr, wd, state
    print(f"\nBest: lr={best_lr:.0e}, wd={best_wd:.0e}, val_KL={best_loss:.6f}")
    return best_state


def main():
    parser = argparse.ArgumentParser(description="Train ADS(Native)")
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train, y_train = load_split(args.data_root, args.model_name, args.attribute, "TRAIN")
    X_val, y_val = load_split(args.data_root, args.model_name, args.attribute, "VAL")
    X_train, X_val = l2_normalize(X_train), l2_normalize(X_val)
    scaler = StandardScaler().fit(X_train)

    def to_tensor(a):
        return torch.from_numpy(a).to(device)

    X_train_t, X_val_t = to_tensor(scale(X_train, scaler)), to_tensor(scale(X_val, scaler))
    y_train_t, y_val_t = to_tensor(y_train), to_tensor(y_val)
    model = AttributeDistributionSurrogateNative(X_train_t.shape[1], y_train_t.shape[1], config.model["dropout"])
    model.load_state_dict(grid_search(X_train_t, y_train_t, X_val_t, y_val_t, config))
    save_probe(out_dir, model, scaler)
    print("✓ Probe training complete.")
    print(f"  Saved the probe, the scaler and the L2 flag to: {out_dir}")


if __name__ == "__main__":
    main()