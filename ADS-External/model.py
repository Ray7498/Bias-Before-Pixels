import torch
import torch.nn as nn
from src.head import build_projection_head

class AttributeDistributionSurrogate(nn.Module):
    """T5-encoder with head predicting the distribution."""
    def __init__(
        self,
        encoder_model: nn.Module,
        hidden_dim: int = 4096,
        dropout: float = 0.1,
        output_dim: int = 2,
    ):
        super().__init__()
        self.encoder = encoder_model
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.projection_head = build_projection_head(hidden_dim, output_dim, dropout)


    def _pool(self, embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(embeddings.size()).float()
        return torch.sum(embeddings * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)


    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        embeddings = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = self._pool(embeddings, attention_mask)
        logits = self.projection_head(pooled)
        distribution = torch.softmax(logits, dim=-1)
        return distribution, logits 