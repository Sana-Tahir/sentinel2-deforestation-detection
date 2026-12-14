import argparse
import glob
import re
import folium
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_bounds, transform_geom

COLORS = ["#ff0000", "#ff8800", "#ffd400", "#ff00aa", "#aa00ff", "#00ccff"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--area", default="para_novo_progresso")
    args = parser.parse_args()

    files = sorted(glob.glob(f"outputs/loss_{args.area}_*.tif"))
    if not files:
        print("No loss files found. Run change_detection first.")
        return

    with rasterio.open(files[0]) as src:
        w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)

    m = folium.Map(location=[(s + n) / 2, (w + e) / 2], zoom_start=12, tiles=None)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery", name="Satellite").add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street map", show=False).add_to(m)

    for i, path in enumerate(files):
        years = re.search(r"_(\d{4})_(\d{4})\.tif$", path)
        label = f"Loss {years.group(1)} to {years.group(2)}"
        with rasterio.open(path) as src:
            arr, transform, crs = src.read(1), src.transform, src.crs

        features = [{"type": "Feature",
                     "geometry": transform_geom(crs, "EPSG:4326", geom, precision=6),
                     "properties": {}}
                    for geom, _ in shapes(arr, mask=(arr == 1), transform=transform)]
        print(f"{label}: {len(features)} patches")

        color = COLORS[i % len(COLORS)]
        group = folium.FeatureGroup(name=label,
                                    show=(i == len(files) - 1 and len(files) > 1) or len(files) == 1)
        folium.GeoJson({"type": "FeatureCollection", "features": features},
                       style_function=lambda f, c=color: {"color": c, "fillColor": c,
                                                          "fillOpacity": 0.6, "weight": 1},
                       tooltip=label).add_to(group)
        group.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    out = f"outputs/map_{args.area}.html"
    m.save(out)
    print("Saved", out, "- open it in your browser")


if __name__ == "__main__":
    main()