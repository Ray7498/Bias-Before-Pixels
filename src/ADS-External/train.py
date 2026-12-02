import argparse
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.config import Config
from src.constants import ATTRIBUTE_BY_NUM_CLASSES
from src.losses import KLDivergenceLoss
from src.paths import checkpoint_dir, ground_truth_csv, MODELS_DIR
from data import AttributeDistributionDataset, load_and_preprocess_data
from model_factory import build_model
from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train the attribute distribution surrogate.")
    parser.add_argument("--config", type=str, default=str(Path(__file__).resolve().parent / "config.yaml"), help="Path to YAML config file.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(model_name: str, num_classes):
    attribute = ATTRIBUTE_BY_NUM_CLASSES[num_classes]
    train_df = load_and_preprocess_data(pd.read_csv(ground_truth_csv(MODELS_DIR, model_name, attribute, "TRAIN")), num_classes)
    val_df = load_and_preprocess_data(pd.read_csv(ground_truth_csv(MODELS_DIR, model_name, attribute, "VAL")), num_classes)
    return train_df, val_df


def main():
    args = parse_args()
    config = Config(args.config)
    seed = args.seed if args.seed is not None else config.data.get("seed", 42)
    config.data["seed"] = seed
    config.training["save_path"] = str(checkpoint_dir(config.data["Model_Name"], ATTRIBUTE_BY_NUM_CLASSES[config.model["output"]],
                                                      config.training.get("checkpoint_name")))
    print("Attribute Distribution Surrogate Training")
    set_seed(seed)
    model, tokenizer = build_model(config)
    num_classes = config.model["output"]
    max_length = config.data["max_length"]
    model_name = config.data.get("Model_Name")
    train_df, val_df = load_data(model_name, num_classes)
    loader_rng = torch.Generator()
    loader_rng.manual_seed(seed)
    train_loader = DataLoader(
        AttributeDistributionDataset(train_df, tokenizer, max_length, num_classes),
        batch_size=config.training["batch_size"],
        shuffle=True,
        generator=loader_rng,
    )
    print("TRAIN LOADED")
    val_loader = DataLoader(
        AttributeDistributionDataset(val_df, tokenizer, max_length, num_classes),
        batch_size=config.training["eval_batch_size"],
        shuffle=False,
    )
    print("VAL_LOADED")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training["lr"],
        weight_decay=config.training["weight_decay"],
    )
    loss_fn = KLDivergenceLoss()
    trainer = Trainer(model, train_loader, val_loader, optimizer, loss_fn, config)
    trainer.train(config.training["epochs"])


if __name__ == "__main__":
    main()