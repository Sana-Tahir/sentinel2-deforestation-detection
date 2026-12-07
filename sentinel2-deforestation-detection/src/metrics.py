import torch


def iou_score(logits, targets, threshold=0.5, eps=1e-6):
    """Intersection over Union: overlap divided by combined area."""
    preds = (torch.sigmoid(logits) > threshold).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) - inter
    return ((inter + eps) / (union + eps)).mean().item()


def dice_score(logits, targets, threshold=0.5, eps=1e-6):
    """Dice score: twice the overlap divided by the total size of both masks."""
    preds = (torch.sigmoid(logits) > threshold).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    total = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return ((2 * inter + eps) / (total + eps)).mean().item()