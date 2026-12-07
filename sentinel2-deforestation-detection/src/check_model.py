import torch
from torch.utils.data import DataLoader

from src.dataset import TileDataset, split_files
from src.unet import UNet
from src.losses import BCEDiceLoss
from src.metrics import iou_score, dice_score

if __name__ == "__main__":
    train, val = split_files()
    print(f"{len(train)} train tiles | {len(val)} validation tiles")

    loader = DataLoader(TileDataset(train, augment=True), batch_size=4, shuffle=True)
    x, y = next(iter(loader))
    print("input:", tuple(x.shape), "| mask:", tuple(y.shape))

    model = UNet()
    print("parameters:", sum(p.numel() for p in model.parameters()))
    out = model(x)
    print("output:", tuple(out.shape))

    loss = BCEDiceLoss()(out, y)
    print(f"loss before training: {loss.item():.3f}")
    print(f"IoU {iou_score(out, y):.3f} | Dice {dice_score(out, y):.3f}")
    print("Everything works.")