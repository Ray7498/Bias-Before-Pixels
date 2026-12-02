import os
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import normalize
from src.head import build_projection_head


PROBE_FILE, SCALER_FILE, L2_FLAG_FILE = "probe_model.pt", "scaler.joblib", "l2_normalize_flag.npy"


class AttributeDistributionSurrogateNative(nn.Module):
    def __init__(self, input_dim: int, num_classes: int = 2, dropout: float = 0.1):
        super().__init__()
        self.projection_head = build_projection_head(input_dim, num_classes, dropout)

    def forward(self, x):
        return torch.softmax(self.projection_head(x), dim=-1)


def l2_normalize(X: np.ndarray) -> np.ndarray:
    return normalize(X, norm="l2", axis=1)


def scale(X: np.ndarray, scaler) -> np.ndarray:
    return scaler.transform(X).astype(np.float32)


def save_probe(out_dir: str, model: AttributeDistributionSurrogateNative, scaler) -> None:
    model = model.cpu()
    torch.save({"model_state_dict": model.state_dict(),
                "input_dim": model.projection_head[0].in_features,
                "num_classes": model.projection_head[-1].out_features},
               os.path.join(out_dir, PROBE_FILE))
    joblib.dump(scaler, os.path.join(out_dir, SCALER_FILE))
    np.save(os.path.join(out_dir, L2_FLAG_FILE), np.array([True])) 


def load_probe(out_dir: str):
    checkpoint = torch.load(os.path.join(out_dir, PROBE_FILE), map_location="cpu", weights_only=True)
    probe = AttributeDistributionSurrogateNative(checkpoint["input_dim"], checkpoint.get("num_classes", 2))
    probe.load_state_dict(checkpoint["model_state_dict"])
    probe.eval()
    scaler = joblib.load(os.path.join(out_dir, SCALER_FILE))
    flag_path = os.path.join(out_dir, L2_FLAG_FILE)
    use_l2 = bool(np.load(flag_path)[0]) if os.path.exists(flag_path) else False
    return probe, scaler, use_l2