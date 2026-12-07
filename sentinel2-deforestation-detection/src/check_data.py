import os
import numpy as np
import rasterio
import matplotlib
matplotlib.use("Agg")      # save the picture to a file, no window
import matplotlib.pyplot as plt

RAW = "data/raw"


def load_rgb(folder, step=4):
    """Make a normal-looking colour picture from the red, green and blue bands."""
    rgb = []
    for b in ["B04", "B03", "B02"]:
        with rasterio.open(os.path.join(folder, f"{b}.tif")) as src:
            rgb.append(src.read(1)[::step, ::step].astype(np.float32))
    rgb = np.stack(rgb, axis=-1)
    lo, hi = np.percentile(rgb, (2, 98))      # stretch brightness so it is not too dark
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    areas = sorted(a for a in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, a)))
    years = sorted({y for a in areas for y in os.listdir(os.path.join(RAW, a)) if y.isdigit()})
    print("Areas:", areas)
    print("Years:", years)

    fig, axes = plt.subplots(len(areas), len(years),
                             figsize=(3 * len(years), 3 * len(areas)), squeeze=False)
    for r, area in enumerate(areas):
        for c, year in enumerate(years):
            ax = axes[r][c]
            ax.axis("off")
            folder = os.path.join(RAW, area, year)
            if not os.path.exists(os.path.join(folder, "B04.tif")):
                ax.set_title(f"{area} {year}: missing", fontsize=7)
                continue
            ax.imshow(load_rgb(folder))
            ax.set_title(f"{area} {year}", fontsize=7)

    plt.tight_layout()
    plt.savefig("outputs/data_preview.png", dpi=110)
    print("Saved outputs/data_preview.png")