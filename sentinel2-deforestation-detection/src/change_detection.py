import argparse
import csv
import os
import numpy as np
import rasterio
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.preprocess import load_bands, normalize
from src.predict import load_model, predict_proba, get_device

RAW = "data/raw"
OUT = "outputs"
FOREST_HI = 0.6        # must be at least this sure it WAS forest
FOREST_LO = 0.4        # and at most this sure it is not forest in the later year
STAY_CLEARED = 0.5     # in every year after that it must still not be forest
MIN_PIXELS = 100       # drop patches smaller than 1 ha (100 pixels of 10 m x 10 m)
RAW_MIN_PIXELS = 10    # the old setting, used only for the "raw" comparison


def find_loss(p_a, p_b, later, valid, min_pixels):
    """Forest in year A, not forest in year B, and still not forest in every year in `later`."""
    loss = (p_a > FOREST_HI) & (p_b < FOREST_LO) & valid
    for p in later:
        loss &= (p < STAY_CLEARED)
    loss = ndimage.binary_opening(loss, structure=np.ones((3, 3)))
    labels, n = ndimage.label(loss)
    if n:
        sizes = ndimage.sum(loss, labels, range(1, n + 1))
        loss = np.isin(labels, np.where(sizes >= min_pixels)[0] + 1)
    return loss


def rgb_thumb(image, step=4):
    rgb = np.stack([image[2], image[1], image[0]], axis=-1)[::step, ::step].astype(np.float32)
    lo, hi = np.percentile(rgb, (2, 98))
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--area", default="para_novo_progresso")
    parser.add_argument("--model", default="models/unet_best.pth")
    args = parser.parse_args()

    os.makedirs(OUT, exist_ok=True)
    device = get_device()
    model = load_model(args.model, device)

    area_dir = os.path.join(RAW, args.area)
    years = sorted(y for y in os.listdir(area_dir) if y.isdigit())
    print("Area:", args.area, "| years:", years)

    # All years are cropped to the same size so pixels line up
    shapes = []
    for y in years:
        with rasterio.open(os.path.join(area_dir, y, "B04.tif")) as s:
            shapes.append(s.shape)
    h, w = min(s[0] for s in shapes), min(s[1] for s in shapes)

    with rasterio.open(os.path.join(area_dir, years[0], "B04.tif")) as s:
        transform, crs = s.transform, s.crs
        pixel_m2 = abs(s.transform.a * s.transform.e)

    probs, valids, thumbs = {}, {}, {}
    for y in years:
        dn = load_bands(os.path.join(area_dir, y))[:, :h, :w]
        image, valid, offset = normalize(dn)
        probs[y] = predict_proba(model, image, device)
        valids[y], thumbs[y] = valid, rgb_thumb(image)
        forest_ha = ((probs[y] > 0.5) & valid).sum() * pixel_m2 / 10000
        print(f"{y}: offset removed {offset} | forest {forest_ha:.0f} ha "
              f"({100 * ((probs[y] > 0.5) & valid).sum() / valid.sum():.1f}% of the area)")

    all_valid = np.logical_and.reduce([valids[y] for y in years])

    # (from, to, years that must stay cleared)
    pairs = []
    for i in range(len(years) - 1):
        pairs.append((years[i], years[i + 1], years[i + 2:]))
    if len(years) > 2:
        pairs.append((years[0], years[-1], []))        # whole period, compared directly

    rows, losses = [], {}
    print("\nForest loss (raw = old rule, confirmed = new rule):")
    for a, b, later_years in pairs:
        later = [probs[y] for y in later_years]
        raw = find_loss(probs[a], probs[b], [], all_valid, RAW_MIN_PIXELS)
        loss = find_loss(probs[a], probs[b], later, all_valid, MIN_PIXELS)
        raw_ha = raw.sum() * pixel_m2 / 10000
        ha = loss.sum() * pixel_m2 / 10000
        losses[(a, b)] = loss

        if a == years[0] and b == years[-1]:
            status = "direct comparison"
        elif later_years:
            status = "confirmed"
        else:
            status = "unconfirmed (no later year)"
        rows.append((a, b, round(float(raw_ha), 1), round(float(ha), 1), status))
        print(f"  {a} -> {b}: raw {raw_ha:7.1f} ha | now {ha:7.1f} ha | {status}")

        path = os.path.join(OUT, f"loss_{args.area}_{a}_{b}.tif")
        with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=1,
                           dtype="uint8", crs=crs, transform=transform, compress="lzw") as dst:
            dst.write(loss.astype(np.uint8), 1)

    with open(os.path.join(OUT, f"summary_{args.area}.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["from", "to", "raw_ha", "loss_ha", "status"])
        wr.writerows(rows)

    # Overview picture: row 1 = satellite, row 2 = forest, row 3 = loss
    n = len(years)
    fig, ax = plt.subplots(3, n, figsize=(3 * n, 9), squeeze=False)
    for i, y in enumerate(years):
        ax[0][i].imshow(thumbs[y]); ax[0][i].set_title(y)
        ax[1][i].imshow((probs[y] > 0.5)[::4, ::4], cmap="gray", vmin=0, vmax=1)
        if i > 0:
            ax[2][i].imshow(losses[(years[i - 1], y)][::4, ::4], cmap="Reds", vmin=0, vmax=1)
            ax[2][i].set_title(f"loss {years[i - 1]}-{y}", fontsize=8)
    for a_ in ax.ravel():
        a_.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"overview_{args.area}.png"), dpi=100)
    print(f"\nSaved outputs/overview_{args.area}.png, the loss maps and summary_{args.area}.csv")


if __name__ == "__main__":
    main()