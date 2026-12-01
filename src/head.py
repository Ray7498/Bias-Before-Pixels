import torch.nn as nn


def build_projection_head(input_dim: int, num_classes: int, dropout: float = 0.1) -> nn.Sequential:
    """input -> 512 -> 256 -> num_classes. Assign it to `self.projection_head`: the layer names are the keys in saved checkpoints."""
    return nn.Sequential(
        nn.Linear(input_dim, 512),
        nn.LayerNorm(512),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(512, 256),
        nn.LayerNorm(256),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(256, num_classes),
    )
