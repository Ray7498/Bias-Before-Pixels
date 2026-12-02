import os
from pathlib import Path
from .constants import ATTRIBUTES, MODEL_DIR_MAP

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "MODELS"
NATIVE_DIR = REPO_ROOT / "src" / "ADS-Native"


def model_dir(model_name: str) -> str:
    """Accepts the short name ('flux') or the folder name ('FLUX_2_KLEIN')."""
    return MODEL_DIR_MAP.get(model_name, model_name)


def ground_truth_csv(data_root, model_name: str, attribute: str, split: str) -> str:
    return str(Path(data_root) / model_dir(model_name) / ATTRIBUTES[attribute]["folder"] / "COMBINED" / f"{split}.csv")


def checkpoint_dir(model_name: str, attribute: str = "gender", name: str = None) -> Path:
    """ADS-External checkpoints always live inside MODELS/<model folder>/ (sub-folders of it are fine)."""
    model = model_dir(model_name)
    base = (MODELS_DIR / model).resolve()
    default = f"checkpoints_{model.lower()}" + ("" if attribute == "gender" else f"_{attribute}")
    path = (base / (name or default)).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"checkpoint folder must be inside {base}, got {path}")
    return path


def native_output_dir(model_name: str, attribute: str) -> str:
    """ADS-Native keeps its features, probe and predictions in src/ADS-Native/outputs_<model>_<attribute>/."""
    return str(NATIVE_DIR / f"outputs_{model_name}_{attribute}")


def native_features_path(out_dir: str, split: str) -> str:
    return os.path.join(out_dir, f"X_{split.lower()}_features.npy")
