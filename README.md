# Sentinel-2 Deforestation Detection

Detects forest loss between years from free Sentinel-2 satellite images. A U-Net labels every pixel as forest or not forest, the years are compared, and the cleared areas are measured in hectares and drawn on an interactive map.

<img width="500" height="400" alt="map_loss_by_period" src="https://github.com/user-attachments/assets/7ac402b0-1815-4144-aafb-697b11cf51eb" />



**[Open the interactive map](https://sana-tahir.github.io/sentinel2-deforestation-detection/sentinel2-deforestation-detection/docs/map_para_novo_progresso.html)** (zoom, switch to the satellite layer, turn each period on or off)

## Result

About **4,150 ha** of forest were cleared between 2021 and 2025 in a 49,000 ha study area in Para, Brazil. That is roughly 8% of the area and 11% of its 2021 forest.

| Period | Cleared (ha) | Status |
|---|---|---|
| 2021 to 2022 | 712 | confirmed |
| 2022 to 2023 | 1,383 | confirmed |
| 2023 to 2024 | 669 | confirmed |
| 2024 to 2025 | 887 | unconfirmed, no later year |
| **2021 to 2025** | **4,146** | direct comparison, most reliable |
<img width="900" height="700" alt="overview_para_novo_progresso" src="https://github.com/user-attachments/assets/54fdb3e6-18cf-42dc-a090-2ae649827dc5" />

*Top row: satellite image. Middle row: predicted forest (white). Bottom row: detected loss.*

## How it works

### 1. Satellite images
One clear July to August image per year (2021 to 2025) for four areas in the Brazilian Amazon, with blue, green, red and near-infrared bands. The images come from Sentinel-2. The same season is used every year, so dry leaves are not mistaken for forest loss.
<img width="1000" height="900" alt="data_preview" src="https://github.com/user-attachments/assets/d34c6b8a-3e90-4bbd-9257-8f6047b7b0b5" />

### 2. Forest labels
The 2021 images are paired with forest masks made from the ESA WorldCover land-cover map (white is forest). Images and masks are cut into 1,024 tiles of 256 x 256 pixels.


<img width="500" height="1000" alt="mask_preview" src="https://github.com/user-attachments/assets/67f894a1-0997-47da-9633-85d82fac9edf" />


### 3. U-Net
A U-Net with 7.8 million parameters learns to label each pixel. It was trained on 768 tiles from three areas and tested on 256 tiles from a fourth area it never saw: **IoU 0.86, Dice 0.92**.

### 4. Compare years
The model predicts forest for every year. A pixel counts as cleared only if it was forest before and **stays** non-forest in every later year, and patches under 1 ha are dropped. This removes haze and one-off errors. In the noisiest period (2022 to 2023), the share of detected loss still cleared in 2025 rose from 63% to 77%.

### 5. Area and map
Each 10 m pixel is 100 m2. Cleared pixels are counted, converted to hectares, and drawn as patches on the interactive map.

## Limits

- Forest labels come from a 2021 land-cover map, so they are imperfect.
- There is no official ground truth for the forest loss. Large patches were checked by eye against satellite imagery and with a persistence test, but there is no accuracy score for the loss itself.
- The study area was one of the three training areas, so its 2021 image was seen during training. The IoU of 0.86 comes from a separate area that was held out.
- The 2024 to 2025 value is unconfirmed, and the yearly values are conservative. The direct 2021 to 2025 comparison is the most reliable figure.
- Clouds and haze can still create false alarms.

## Project layout

Everything is inside the folder `sentinel2-deforestation-detection/`.

```
src/
  download_data.py      download Sentinel-2 bands (Microsoft Planetary Computer)
  check_data.py         preview picture of all areas and years
  make_masks.py         forest masks from ESA WorldCover
  preprocess.py         scaling and 256 x 256 tiles
  dataset.py, unet.py, losses.py, metrics.py     model code
  train.py              training with checkpoints
  predict.py            forest probability for a whole image
  change_detection.py   compare years and measure hectares
  map_view.py           interactive map
notebooks/train_and_detect.ipynb     training and detection on Google Colab
docs/                                result table and the map
```

## Run it

Data preparation runs on a normal PC:

```bash
pip install -r sentinel2-deforestation-detection/requirements.txt
python sentinel2-deforestation-detection/src/download_data.py
python sentinel2-deforestation-detection/src/make_masks.py
python sentinel2-deforestation-detection/src/preprocess.py
```

Training and change detection run in Google Colab with a GPU: open `sentinel2-deforestation-detection/notebooks/train_and_detect.ipynb` and run the cells in order.

## Tech

Python, PyTorch, rasterio, Folium, SciPy, Microsoft Planetary Computer

## Credits

Contains modified Copernicus Sentinel-2 data (2021 to 2025), accessed through Microsoft Planetary Computer. Forest labels: ESA WorldCover 2021 (CC BY 4.0). Map background: Esri World Imagery." 
