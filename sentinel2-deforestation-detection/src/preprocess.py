import os
import random
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = "data/raw"
MASK_DIR = "data/masks"
IMG_OUT = "data/tiles/images"
MSK_OUT = "data/tiles/masks"

YEAR = 2021              # the year the masks belong to
TILE = 256               # tile size in pixels
STRIDE = 128             # step between tiles (smaller than TILE = overlapping tiles)
MAX_EMPTY = 0.02         # skip tiles with more than 2% "no data" pixels
MAX_REFLECTANCE = 0.4    # reflectance mapped to 255; brighter values are clipped

BANDS = ["B02", "B03", "B04", "B08"]   # blue, green, red, near-infrared


def load_bands(folder):
    """Read the 4 band files into one array of shape (4, H, W)."""
    arrays = []
    for b in BANDS:
        with rasterio.open(os.path.join(folder, f"{b}.tif")) as src:
            arrays.append(src.read(1))
    h = min(a.shape[0] for a in arrays)
    w = min(a.shape[1] for a in arrays)
    return np.stack([a[:h, :w] for a in arrays]).astype(np.float32)


def normalize(dn):
    """Raw numbers -> uint8 0-255. Returns the image, a valid-pixel map, and the offset used."""
    valid = (dn > 0).all(axis=0)

    # Newer Sentinel-2 processing adds +1000 to every number. Detect it from the red band.
    red = dn[2][valid]
    offset = 1000 if red.size and np.percentile(red, 1) > 1000 else 0

    reflectance = (dn - offset) / 10000.0
    scaled = np.clip(reflectance / MAX_REFLECTANCE, 0, 1)
    image = (scaled * 255).astype(np.uint8)
    image[:, ~valid] = 0
    return image, valid, offset


def make_tiles():
    os.makedirs(IMG_OUT, exist_ok=True)
    os.makedirs(MSK_OUT, exist_ok=True)

    areas = sorted(a for a in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, a)))
    total, forest_sum = 0, 0.0

    for area in areas:
        mask_path = os.path.join(MASK_DIR, f"{area}_{YEAR}.tif")
        if not os.path.exists(mask_path):
            print(f"{area}: no mask found, skipping")
            continue

        image, valid, offset = normalize(load_bands(os.path.join(RAW, area, str(YEAR))))
        with rasterio.open(mask_path) as m:
            mask = m.read(1).astype(np.uint8)

        h = min(image.shape[1], mask.shape[0])
        w = min(image.shape[2], mask.shape[1])
        count, skipped = 0, 0

        for y in range(0, h - TILE + 1, STRIDE):
            for x in range(0, w - TILE + 1, STRIDE):
                v = valid[y:y + TILE, x:x + TILE]
                if 1 - v.mean() > MAX_EMPTY:
                    skipped += 1
                    continue
                name = f"{area}_{y:04d}_{x:04d}.npy"
                msk = mask[y:y + TILE, x:x + TILE]
                np.save(os.path.join(IMG_OUT, name), image[:, y:y + TILE, x:x + TILE])
                np.save(os.path.join(MSK_OUT, name), msk)
                count += 1
                forest_sum += float(msk.mean())

        total += count
        print(f"{area}: {count} tiles saved, {skipped} skipped | offset removed: {offset}")

    print(f"\nTotal tiles: {total}")
    if total:
        print(f"Average forest share in the tiles: {100 * forest_sum / total:.1f}%")


def preview(n=6):
    """Save a picture of a few random tiles with their masks."""
    files = sorted(os.listdir(IMG_OUT))
    if not files:
        return
    random.seed(1)
    picks = random.sample(files, min(n, len(files)))

    fig, axes = plt.subplots(2, len(picks), figsize=(2.5 * len(picks), 5), squeeze=False)
    for i, name in enumerate(picks):
        img = np.load(os.path.join(IMG_OUT, name)).astype(np.float32)
        msk = np.load(os.path.join(MSK_OUT, name))
        rgb = np.stack([img[2], img[1], img[0]], axis=-1)
        lo, hi = np.percentile(rgb, (2, 98))
        rgb = np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)
        axes[0][i].imshow(rgb)
        axes[0][i].set_title(name.replace(".npy", ""), fontsize=6)
        axes[1][i].imshow(msk, cmap="gray", vmin=0, vmax=1)
        axes[0][i].axis("off")
        axes[1][i].axis("off")

    os.makedirs("outputs", exist_ok=True)
    plt.tight_layout()
    plt.savefig("outputs/tile_preview.png", dpi=110)
    print("Saved outputs/tile_preview.png")


if __name__ == "__main__":
    make_tiles()
    preview()