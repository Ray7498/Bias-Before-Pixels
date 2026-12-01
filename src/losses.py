import torch
import torch.nn as nn


class KLDivergenceLoss(nn.Module):
    """Forward KL divergence, D_KL(target || pred), for distribution matching."""
    def __init__(self):
        super().__init__()
        self.kl_div = nn.KLDivLoss(reduction='none')

    def forward(self, pred_dist, target_dist):
        log_pred = torch.log(pred_dist + 1e-10)
        loss = self.kl_div(log_pred, target_dist).sum(dim=-1)
        return loss.mean()
