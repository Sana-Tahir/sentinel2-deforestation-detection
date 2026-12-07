import os
import numpy as np
import rasterio
from rasterio.windows import Window, from_bounds
from rasterio.warp import transform_bounds
import planetary_computer as pc
from pystac_client import Client

# ---------------- CHANGE THESE ----------------
# Each area is [west, south, east, north] in degrees (longitude first), about 20 km wide.
AREAS = {
    "rondonia_1":          [-63.5, -10.0, -63.3, -9.8],
    "rondonia_2":          [-63.0, -10.2, -62.8, -10.0],
    "para_novo_progresso": [-55.6, -7.3, -55.4, -7.1],
    "mato_grosso_colniza": [-59.2, -9.6, -59.0, -9.4],
}

YEARS = [2021, 2022, 2023, 2024, 2025]

# Same months every year, so seasons don't fake forest loss.
SEASON_START = "07-01"
SEASON_END = "08-31"

MAX_CLOUD = 20        # maximum cloud cover in percent
MAX_EMPTY = 0.02      # reject images where more than 2% of the area has no data
# -----------------------------------------------

BANDS = ["B02", "B03", "B04", "B08"]   # blue, green, red, near-infrared
CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"


def tile_of(item):
    return item.id.split("_")[4]       # for example T20LMQ


def window_for(src, bbox):
    bounds = transform_bounds("EPSG:4326", src.crs, *bbox)
    win = from_bounds(*bounds, transform=src.transform)
    return Window(round(win.col_off), round(win.row_off),
                  round(win.width), round(win.height))


def is_usable(item, bbox):
    """True if the area is inside the image AND is filled with real data."""
    with rasterio.open(item.assets["B04"].href) as src:
        win = window_for(src, bbox)
        inside = (win.col_off >= 0 and win.row_off >= 0
                  and win.col_off + win.width <= src.width
                  and win.row_off + win.height <= src.height)
        if not inside:
            return False
        # Quick look at a shrunken copy to count empty pixels
        small = src.read(1, window=win,
                         out_shape=(max(1, int(win.height) // 8), max(1, int(win.width) // 8)))
    empty = float((small == 0).mean())
    return empty <= MAX_EMPTY


def already_downloaded(out_dir):
    return all(os.path.exists(os.path.join(out_dir, f"{b}.tif")) for b in BANDS)


def download_year(area, bbox, year, catalog, tile):
    out_dir = f"data/raw/{area}/{year}"
    if already_downloaded(out_dir):
        print(f"{area} {year}: already downloaded, skipping")
        return tile
    os.makedirs(out_dir, exist_ok=True)

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{year}-{SEASON_START}/{year}-{SEASON_END}",
        query={"eo:cloud_cover": {"lt": MAX_CLOUD}},
    )
    items = list(search.items())
    if tile:
        items = [i for i in items if tile_of(i) == tile]
    items.sort(key=lambda i: i.properties["eo:cloud_cover"])

    # Take the clearest image that covers the area completely
    chosen = None
    for item in items:
        if is_usable(item, bbox):
            chosen = item
            break
    if chosen is None:
        print(f"{area} {year}: no usable image. Try a higher MAX_CLOUD or a wider season.")
        return tile

    print(f"{area} {year}: {chosen.id} | cloud {chosen.properties['eo:cloud_cover']:.1f}%")

    for band in BANDS:
        with rasterio.open(chosen.assets[band].href) as src:
            win = window_for(src, bbox)
            data = src.read(1, window=win)
            profile = src.profile.copy()
            profile.update(height=data.shape[0], width=data.shape[1],
                           transform=src.window_transform(win))
        with rasterio.open(os.path.join(out_dir, f"{band}.tif"), "w", **profile) as dst:
            dst.write(data, 1)
    print(f"{area} {year}: saved 4 bands, shape {data.shape}")
    return tile_of(chosen)


def main():
    print("Starting download...")
    catalog = Client.open(CATALOG_URL, modifier=pc.sign_inplace)

    for area, bbox in AREAS.items():
        os.makedirs(f"data/raw/{area}", exist_ok=True)
        tile_file = f"data/raw/{area}/tile.txt"
        tile = open(tile_file).read().strip() if os.path.exists(tile_file) else None

        for year in YEARS:
            tile = download_year(area, bbox, year, catalog, tile)
            if tile and not os.path.exists(tile_file):
                with open(tile_file, "w") as f:
                    f.write(tile)
    print("Done.")


if __name__ == "__main__":
    main()