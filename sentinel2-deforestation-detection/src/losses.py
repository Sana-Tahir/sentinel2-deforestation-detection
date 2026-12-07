import torch
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """Binary cross-entropy (pixel by pixel) plus Dice loss (shape overlap)."""
    def __init__(self, eps=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = eps

    def forward(self, logits, targets):
        bce = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        inter = (probs * targets).sum(dim=(1, 2, 3))
        total = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice = 1 - ((2 * inter + self.eps) / (total + self.eps)).mean()
        return bce + dice