# IGNIS — Wildfire Intelligence System

IGNIS is an end-to-end wildfire detection and analysis platform that combines Google Earth Engine satellite imagery, deep learning models trained on multi-region Sentinel-2 data, and a browser-based interface for operational fire monitoring. The system covers the full pipeline from raw satellite patch extraction through to a downloadable fire analysis report.

---

## What the system does

IGNIS provides two analysis modes from a single interface. The first mode accepts an uploaded photograph and runs a hazard classifier with Grad-CAM activation heatmaps and U-Net segmentation. The second mode, the Google Earth Sentinel feature, accepts a place name and date, fetches bi-temporal Sentinel-2 patches through NASA GIBS, computes an 11-channel spectral feature stack, and runs the satellite-trained classifier and segmentation models to produce a full burn-scar analysis with nine distinct outputs.

The nine outputs produced by the satellite pipeline are fire detection probability with a calibrated threshold, a binary fire mask, burned area in square kilometres, burn severity classification (unburned through high), fire intensity, vegetation loss quantified as NDVI drop, vegetation recovery projected at +30, +60, and +90 days post-fire, fire spread direction and speed derived from NASA FIRMS centroid tracking, and a structured JSON fire analysis report that mirrors the training notebook's output format exactly.

---

## Repository structure

```
ignis/
|-- wildfire_detection_v3.ipynb   Training notebook (Google Colab / GEE)
|-- app.py                        Flask backend — model serving and analysis engine
|-- wildfire_v3.html              Single-file frontend (no build step required)
```

---

## Training notebook

The notebook runs in Google Colab with a Google Earth Engine project attached. It is organized into 22 sections and covers the complete model development lifecycle.

**Data collection.** Bi-temporal Sentinel-2 patches (128 x 128 pixels at 20 m GSD, covering a 2.56 km side) are extracted from 11 fire regions across four continents: California Dixie 2021, California Camp 2018, Greece Attica 2021, Turkey Antalya 2021, Portugal 2017, Oregon Bootleg 2021, British Columbia 2021, Siberia 2021, New South Wales 2020, Chile 2017, and Kalimantan 2019. Ground truth fire labels come from the NASA FIRMS MODIS archive filtered to confidence >= 60. Negative (no-fire) samples are placed at least 10 km from any known fire point. The dataset is split 70 / 15 / 15 (train / validation / test).

**Feature engineering.** Seven raw Sentinel-2 bands (B2, B3, B4, B8, B8A, B11, B12) are extracted per patch for both the pre-fire and post-fire acquisition windows. Four spectral indices are computed from these bands to produce an 11-channel feature stack per sample: dNBR (differential Normalized Burn Ratio), NDVI (Normalized Difference Vegetation Index), BAI (Burned Area Index), and NDWI (Normalized Difference Water Index). The dNBR channel is the primary signal — it encodes burn severity directly from spectral physics and is the single most predictive feature in the stack.

**Classification.** Three architectures are trained from scratch and compared on AUC, F1, precision, and recall. No ImageNet pretrained weights are used because satellite spectral features have zero overlap with natural image statistics.

| Model | Parameters | Design |
|---|---|---|
| Lightweight CNN | 474 K | Proven baseline, right-sized for the dataset |
| ResNet | 5 M | Tests whether skip connections improve gradient flow |
| MobileNet-style | 319 K | Depthwise separable convolutions, most efficient |

The best-performing classifier is saved to disk and its Youden-J optimal threshold is stored for inference. Both the lightweight CNN and MobileNet-style model reach AUC 0.875 on the test set.

**Segmentation.** Three U-Net variant architectures are trained and compared on IoU and Dice coefficient. Standard binary cross-entropy is not used because fire pixels represent only 8-20% of patch area. Instead, a combined loss of 50% focal loss (gamma=2, alpha=0.75) plus 50% Dice loss is used throughout.

| Model | Parameters | Design |
|---|---|---|
| Compact UNet | 1.8 M | Bottleneck 256, sized for the dataset scale |
| ResUNet | 2.4 M | Residual encoder for stable gradient flow |
| DeepLabV3+ | 2.1 M | ASPP module for multi-scale burn pattern capture |

The segmentation mask threshold is set at 0.15 rather than the commonly cited 0.27. At 128-pixel patch size, 0.27 yields fewer than 5% fire pixels per sample, which causes model collapse to all-zero predictions.

**Analysis engine.** After both models are selected, Section 17 implements the nine-output fire analysis engine. Sections 18 and 19 add vegetation recovery tracking and NASA FIRMS-based fire spread analysis respectively. Section 21 wraps everything into a single `run_full_analysis()` function that produces the structured JSON report.

---

## Backend

The Flask backend (`app.py`) serves three primary routes and handles all model inference, spectral computation, and fire analysis logic.

**`POST /satellite-fetch`** is the main endpoint called by the frontend. It accepts a place name and date string, geocodes the location, fetches true-colour and false-colour GIBS tiles for both the pre-fire and post-fire windows, extracts spectral channels, computes all spectral indices, runs classification and segmentation, then calls the full fire analysis engine including FIRMS-based spread analysis and NDVI recovery projection. The response contains all nine analysis outputs plus base64-encoded imagery for every visualization panel.

**`POST /satellite-v3`** accepts a pre-extracted 11-channel feature array (128 x 128 x 11 floats) directly, for use when the caller has already retrieved Sentinel-2 patches from GEE and only needs model inference.

**`POST /predict`** accepts an uploaded image (JPEG or PNG) and runs the RGB-mode classifier and U-Net segmentation pipeline used by the wildfire photograph analysis mode.

**Fire spread analysis.** The backend implements a two-tier fire spread system. If a NASA FIRMS API key is set via `FIRMS_MAP_KEY`, the system queries the FIRMS CSV endpoint for real active fire detections within 0.5 degrees and 7 days of the event, deduplicates points to at least 0.5 km separation, and computes spread direction and speed from centroid tracking. Without a key, a physics-based fallback uses dNBR spatial gradients to simulate the spread timeline — high-severity core pixels are assigned as the fire origin and low-severity perimeter pixels as the terminal position, with direction and speed derived from centroid displacement.

**NDVI recovery projection.** A logarithmic regrowth model calibrated against GEE-derived recovery observations for the Dixie Fire (California 2021) projects NDVI at +30, +60, and +90 days post-fire. The decay constant is scaled by fire severity, producing slow early recovery consistent with observed wildfire regrowth patterns (approximately +0.066 at 30 days, +0.160 at 60 days for a high-severity event with pre-fire NDVI baseline of 0.51).

---

## Frontend

The frontend is a self-contained HTML file with no build step or package manager. It communicates with the Flask backend via fetch calls. All analysis results render inline in the browser.

**Dashboard.** An overview panel showing current system status, recent analysis history, and quick-access navigation between the two analysis modes.

**Wildfire photograph mode.** Upload any fire photograph to receive hazard classification (confidence score and risk level), Grad-CAM heatmap overlay showing which regions activated the classifier, and pixel-level U-Net segmentation of the fire area.

**Google Earth Sentinel mode.** Enter a place name and date (Sentinel-2 archive covers June 2015 to present). The interface runs through the full satellite pipeline and renders the following panels on completion: pre-fire versus post-fire true-colour RGB comparison, pre-fire versus post-fire NDVI maps, pre-fire versus post-fire NBR maps, dNBR burn severity classification with dominant severity category, Burned Area Index heatmap, fire detection confidence with probability readout, fire segmentation mask overlay with burned area in square kilometres, probability map, vegetation recovery chart plotting NDVI against days post-fire with baseline reference, and fire spread scatter plot with direction arrow and speed.

**Export options.** Three export actions are available from the satellite results panel. Generate Fire Report produces a two-page PDF — page one contains the full pipeline output with detection result, NDVI recovery section with chart, fire spread section with scatter plot, and spectral metrics table; page two contains the complete JSON fire analysis report with syntax highlighting. Export JSON Data downloads the raw analysis result as a JSON file. Save Analysis PNG captures the results panel as a PNG image. All PDF output uses the IGNIS dark theme throughout both pages for visual consistency.

---

## Setup

**Requirements.** Python 3.9 or later. The backend has been tested on Windows with a local model path. For Linux deployment, update `BEST_CLF_PATH` and `BEST_SEG_PATH` in `app.py` to point to your saved `.keras` model files.

```
pip install flask flask-cors tensorflow pillow numpy scipy opencv-python requests
```

**Running the backend.**

```bash
python app.py
```

The server starts on `http://0.0.0.0:5000`. Set `debug=False` for production.

**Running the frontend.** Open `wildfire_v3.html` directly in a browser, or serve it from any static file server. The backend URL is hardcoded to `localhost:5000` — update the `API_BASE` constant near the top of the script block if deploying to a remote server.

**Demo credentials.** The login screen accepts username `admin` and password `wildfire123` for a quick demonstration without setting up a real auth backend.

**FIRMS API key (optional).** Register for a free key at `https://firms.modaps.eosdis.nasa.gov/api/` and set `FIRMS_MAP_KEY` in `app.py`. Without a key the physics-based fire spread fallback is used automatically.

**Training the models.** Open `wildfire_detection_v3.ipynb` in Google Colab with a GEE project authenticated. Run all cells in order. Trained models are saved to Google Drive under `wildfire_system_v3/`. Copy the `.keras` files to the paths configured in `app.py`.

---

## Key configuration values

| Parameter | Value | Reason |
|---|---|---|
| `PATCH_SIZE` | 128 | 128 x 20 m = 2.56 km side, captures fire context without exceeding GPU memory |
| `RESOLUTION_M` | 20 | Native resolution of Sentinel-2 SWIR bands; resampling B8 down avoids artifacts |
| `MAX_CLOUD_PCT` | 15 | Stricter than default — clouds corrupt dNBR and NBR calculations |
| `MASK_DNBR_THR` | 0.15 | At 128 px patch size, 0.27 yields under 5% fire pixels and causes model collapse |
| `BEST_CLF_THRESHOLD` | 0.5 | Youden-J optimal threshold from training |
| `N_CHANNELS` | 11 | 7 raw Sentinel-2 bands plus dNBR, NDVI, BAI, NDWI |
| `FIRMS_CONFIDENCE` | 60 | Minimum MODIS confidence for fire point inclusion |
| `POST_WINDOW_DAYS` | 8 | Days after fire date for post-fire imagery acquisition window |
| `PRE_WINDOW_DAYS` | 20 to 50 | Days before fire date for pre-fire imagery acquisition window |

---

## Technical notes

All three classification models are trained from scratch. The decision against pretrained ImageNet weights is intentional — the 11-channel spectral input including SWIR bands and computed indices has no meaningful similarity to the 3-channel natural image distribution that ImageNet weights encode. Empirically, the lightweight CNN trained from scratch matched EfficientNetV2S at AUC 0.875 on the test set with far fewer parameters.

The combined focal plus Dice segmentation loss addresses the class imbalance problem that causes standard binary cross-entropy to collapse on fire segmentation tasks. Focal loss suppresses the large number of easy negative (unburned) pixels while Dice loss directly optimizes the spatial overlap metric that matters for burned area estimation.

The multi-region training strategy across 11 regions and four continents forces the models to learn the spectral physics of combustion rather than surface appearance characteristics of any particular biome. A model trained only on California chaparral will fail on Siberian boreal forest or Indonesian peatland because surface reflectance and vegetation type differ substantially, but the dNBR signal from pre-to-post-fire spectral change is consistent across all environments.

---

## License

For research and non-commercial use. Satellite imagery is sourced from NASA GIBS (public domain) and Google Earth Engine. FIRMS fire detection data is provided by NASA LANCE.
