import os
import torch

def get_device(config=None) -> str:
    """Return the device string ('cuda' or 'cpu') and print hardware info."""
    preferred = config.training.get("device", "cuda") if config else "cuda"
    device = preferred if preferred == "cuda" and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        print(f"  DEVICE : cuda — {torch.cuda.get_device_name(0)}")
    else:
        print("  DEVICE : cpu")
    return device


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, device: str) -> None:
    """Load model weights from a checkpoint file."""
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at '{checkpoint_path}'. Using un-initialised weights.")
        return
    checkpoint = torch.load(checkpoint_path, map_location=device,  weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    print(f" Checkpoint loaded from '{checkpoint_path}'.")
