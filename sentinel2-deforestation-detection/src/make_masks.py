import os
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_bounds
import planetary_computer as pc
from pystac_client import Client
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = "data/raw"
MASK_DIR = "data/masks"
YEAR = 2021            # WorldCover year, matched to the 2021 images
TREE_COVER = 10        # WorldCover class number for trees
CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def build_mask(catalog, ref_path):
    """Make a forest mask on exactly the same pixel grid as the reference image."""
    with rasterio.open(ref_path) as ref:
        h, w = ref.height, ref.width
        transform, crs = ref.transform, ref.crs
        bbox = transform_bounds(crs, "EPSG:4326", *ref.bounds)
        profile = ref.profile.copy()

    search = catalog.search(collections=["esa-worldcover"], bbox=bbox,
                            datetime=f"{YEAR}-01-01/{YEAR}-12-31")
    items = list(search.items())
    if not items:
        return None, None, None
    print("   WorldCover items:", [i.id for i in items])

    landcover = np.zeros((h, w), dtype=np.uint8)
    for item in items:                        # an area can touch 2 WorldCover tiles
        tmp = np.zeros((h, w), dtype=np.uint8)
        with rasterio.open(item.assets["map"].href) as src:
            reproject(source=rasterio.band(src, 1), destination=tmp,
                      src_transform=src.transform, src_crs=src.crs,
                      src_nodata=0, dst_nodata=0,
                      dst_transform=transform, dst_crs=crs,
                      resampling=Resampling.nearest)
        landcover = np.where(landcover == 0, tmp, landcover)

    forest = (landcover == TREE_COVER).astype(np.uint8)
    covered = float((landcover > 0).mean())
    return forest, covered, profile


def load_rgb(folder, step=4):
    rgb = []
    for b in ["B04", "B03", "B02"]:
        with rasterio.open(os.path.join(folder, f"{b}.tif")) as src:
            rgb.append(src.read(1)[::step, ::step].astype(np.float32))
    rgb = np.stack(rgb, axis=-1)
    lo, hi = np.percentile(rgb, (2, 98))
    return np.clip((rgb - lo) / (hi - lo + 1e-6), 0, 1)


if __name__ == "__main__":
    os.makedirs(MASK_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    catalog = Client.open(CATALOG_URL, modifier=pc.sign_inplace)

    areas = sorted(a for a in os.listdir(RAW) if os.path.isdir(os.path.join(RAW, a)))
    fig, axes = plt.subplots(len(areas), 2, figsize=(7, 3.5 * len(areas)), squeeze=False)

    for r, area in enumerate(areas):
        folder = os.path.join(RAW, area, str(YEAR))
        print(f"{area}:")
        forest, covered, profile = build_mask(catalog, os.path.join(folder, "B04.tif"))
        if forest is None:
            print("   no WorldCover data found, skipping")
            continue

        profile.update(dtype="uint8", count=1, nodata=None, compress="lzw")
        out_path = os.path.join(MASK_DIR, f"{area}_{YEAR}.tif")
        with rasterio.open(out_path, "w", **profile) as dst:
            dst.write(forest, 1)
        print(f"   saved {out_path} | forest {100 * forest.mean():.1f}% | "
              f"area covered by WorldCover {100 * covered:.1f}%")

        axes[r][0].imshow(load_rgb(folder)); axes[r][0].set_title(f"{area} {YEAR}", fontsize=8)
        axes[r][1].imshow(forest[::4, ::4], cmap="gray"); axes[r][1].set_title("forest mask (white = forest)", fontsize=8)
        axes[r][0].axis("off"); axes[r][1].axis("off")

    plt.tight_layout()
    plt.savefig("outputs/mask_preview.png", dpi=110)
    print("Saved outputs/mask_preview.png")