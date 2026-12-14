import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.dataset import TileDataset, split_files
from src.unet import UNet
from src.losses import BCEDiceLoss
from src.metrics import iou_score, dice_score


def run_epoch(model, loader, device, criterion, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only measures."""
    training = optimizer is not None
    model.train(training)
    total, ious, dices = 0.0, [], []
    with torch.set_grad_enabled(training):
        for x, y in tqdm(loader, leave=False):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
            ious.append(iou_score(out.detach(), y))
            dices.append(dice_score(out.detach(), y))
    n = len(loader)
    return total / n, sum(ious) / n, sum(dices) / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--out", default="models/unet_best.pth")
    parser.add_argument("--resume", action="store_true",
                        help="continue from the last saved checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on:", device)

    train_files, val_files = split_files()
    print(f"{len(train_files)} train tiles | {len(val_files)} validation tiles")

    train_dl = DataLoader(TileDataset(train_files, augment=True), batch_size=args.batch,
                          shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    val_dl = DataLoader(TileDataset(val_files), batch_size=args.batch, num_workers=2)

    model = UNet().to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    ckpt_path = args.out.replace(".pth", "_last.pth")

    start_epoch, best_iou, bad_epochs = 1, 0.0, 0
    hist = {"train_loss": [], "val_loss": [], "val_iou": [], "val_dice": []}

    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch, best_iou = ck["epoch"] + 1, ck["best_iou"]
        bad_epochs, hist = ck["bad_epochs"], ck["hist"]
        print(f"Resumed from epoch {ck['epoch']} (best IoU so far {best_iou:.3f})")

    for epoch in range(start_epoch, args.epochs + 1):
        tr_loss, _, _ = run_epoch(model, train_dl, device, criterion, optimizer)
        va_loss, va_iou, va_dice = run_epoch(model, val_dl, device, criterion)
        scheduler.step(va_loss)

        for k, v in zip(hist, (tr_loss, va_loss, va_iou, va_dice)):
            hist[k].append(v)
        print(f"Epoch {epoch:2d} | train loss {tr_loss:.3f} | val loss {va_loss:.3f} "
              f"| val IoU {va_iou:.3f} | val Dice {va_dice:.3f}")

        if va_iou > best_iou:
            best_iou, bad_epochs = va_iou, 0
            torch.save(model.state_dict(), args.out)
            print("   saved best model")
        else:
            bad_epochs += 1

        # Save progress after every epoch, so a disconnect loses almost nothing
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "epoch": epoch,
                    "best_iou": best_iou, "bad_epochs": bad_epochs, "hist": hist}, ckpt_path)

        if bad_epochs >= args.patience:
            print("No improvement for a while, stopping early.")
            break

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["train_loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].legend()
    ax[1].plot(hist["val_iou"], label="IoU"); ax[1].plot(hist["val_dice"], label="Dice")
    ax[1].set_title("Validation scores"); ax[1].legend()
    plt.tight_layout()
    plt.savefig("outputs/training_curves.png", dpi=110)
    print(f"Best validation IoU: {best_iou:.3f}")


if __name__ == "__main__":
    main()
