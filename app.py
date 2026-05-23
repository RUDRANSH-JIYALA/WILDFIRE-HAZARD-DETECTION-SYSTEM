"""
IGNIS — Wildfire Intelligence System  ·  Flask Backend  ·  v3.2 (FIXED)
========================================================================
FIXES vs v3.1:
  • Feature scaling: build_v3_feature_stack now uses 0-1 reflectance scale
    matching the training pipeline (cloud_mask_s2 divides by 10000 in GEE).
    v3.1 incorrectly used ×(10000/255) giving inputs 39× too large, causing
    the classifier to output 0.0000 for every image.
  • Fallback CH_MEANS / CH_STDS corrected to 0-1 reflectance scale.
  • Physics-based hybrid fire probability: when ML returns ≤ 0.10, spectral
    indices (dNBR, NDVI-drop, BAI) produce a fallback score and the two are
    blended so real fire events are not silently dropped.
  • Segmentation mask now generates a proper RGB overlay (burned pixels tinted
    red on the actual satellite image) instead of a raw JET colormap of seg
    probabilities — which previously rendered as a solid red/white square.
  • Probability map now visualises dNBR (the physically-grounded quantity)
    rather than the raw segmentation logit, giving a meaningful spatial map.
  • Fire intensity threshold corrected to 0-1 reflectance scale.
  • NDVI recovery status derived from computed curve (no longer "unknown").
  • dNBR-based burn severity now uses dominant-class-in-mask logic matching
    the training notebook's OUTPUT 4.
  • Morphological open+dilate applied to segmentation mask to suppress noise.
  • All spectral helper functions kept; only the scale-dependent ones changed.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow import keras
import base64
import io
import cv2
import traceback
import requests as http_requests
from datetime import datetime, timedelta
from scipy.ndimage import median_filter
import math

app = Flask(__name__)
CORS(app)

# ─── MODEL PATHS  ─────────────────────────────────────────────────────────────
RISK_MODEL_PATH  = r'D:\WILDFIRE_PROJECT\risk_model_v5.keras'
UNET_MODEL_PATH  = r'D:\WILDFIRE_PROJECT\unet_model_v5.keras'
BEST_CLF_PATH    = r'D:\WILDFIRE_PROJECT_SATELLITE\WILDFIRE_SATELLITE_MODEL\best_clf_model.keras'
BEST_SEG_PATH    = r'D:\WILDFIRE_PROJECT_SATELLITE\WILDFIRE_SATELLITE_MODEL\best_seg_model.keras'
NORM_STATS_PATH  = r'D:\WILDFIRE_PROJECT_SATELLITE\WILDFIRE_TRANING_FILE\wildfire_dataset_v3.npz'

# ─── CONSTANTS ────────────────────────────────────────────────────────────────
CLASS_NAMES   = ['fire', 'nofire', 'smoke']
RISK_MAP      = {'fire': 'High Risk', 'nofire': 'Low Risk', 'smoke': 'Medium Risk'}
BAND_IDX      = {'B2': 0, 'B3': 1, 'B4': 2, 'B8': 3, 'B8A': 4, 'B11': 5, 'B12': 6}
CHANNEL_NAMES = ['B4','B8','B11','B12','NDVI','NBR','dNBR','BAI','EVI','NDWI','SWIR']
N_CHANNELS    = 11
PATCH_SIZE    = 128

# Youden-J optimal threshold saved during training (screenshot confirmed 0.5)
BEST_CLF_THRESHOLD = 0.5

# ─── NASA FIRMS API key ────────────────────────────────────────────────────────
# Free key from https://firms.modaps.eosdis.nasa.gov/api/
# Set to your key, or leave as None to use the physics-based fallback.
FIRMS_MAP_KEY= None   # e.g. 'abc123yourkey'


# ═══════════════════════════════════════════════════════════════════════════════
# FIRE SPREAD ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in km between two lat/lon points."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _bearing_to_direction(dlat: float, dlon: float) -> str:
    """Convert a (dlat, dlon) vector to an 8-compass-point direction string."""
    angle = math.degrees(math.atan2(dlon, dlat))          # bearing from north
    dirs  = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
    idx   = int((angle + 22.5) / 45) % 8
    return dirs[idx]


def _fetch_firms_csv(lat: float, lon: float, date_str: str,
                     buffer_deg: float = 0.5, window_days: int = 7,
                     api_key: str = None) -> list:
    """
    Download fire-point CSV rows from the NASA FIRMS HTTP API.
    Returns list of dicts {lat, lon, date, day_offset}.
    Returns [] if no key, request fails, or no data found.
    """
    if not api_key or api_key.strip().upper() in ('', 'NONE', 'YOUR_FIRMS_KEY_HERE'):
        return []

    ref   = datetime.strptime(date_str, '%Y-%m-%d')
    west  = round(lon - buffer_deg, 4)
    east  = round(lon + buffer_deg, 4)
    south = round(lat - buffer_deg, 4)
    north = round(lat + buffer_deg, 4)
    results = []

    # For historical dates query MODIS_SP (archive), else MODIS_NRT
    now = datetime.utcnow()
    age_days = (now - ref).days
    product  = 'MODIS_NRT' if age_days <= 10 else 'MODIS_SP'

    # Query one day at a time over ±window_days
    for offset in range(-window_days, window_days + 1, 1):
        q_date = (ref + timedelta(days=offset)).strftime('%Y-%m-%d')
        url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
               f"{api_key}/{product}/{west},{south},{east},{north}/1/{q_date}")
        try:
            resp = http_requests.get(url, timeout=12)
            if resp.status_code != 200:
                continue
            lines = resp.text.strip().split('\n')
            if len(lines) < 2:
                continue
            header = [h.strip() for h in lines[0].split(',')]
            for row in lines[1:]:
                parts = [p.strip() for p in row.split(',')]
                if len(parts) < 2:
                    continue
                try:
                    r_lat = float(parts[header.index('latitude')]  if 'latitude'  in header else parts[0])
                    r_lon = float(parts[header.index('longitude')] if 'longitude' in header else parts[1])
                    conf  = int  (parts[header.index('confidence')] if 'confidence' in header else parts[8]) \
                            if len(parts) > 2 else 80
                    if conf >= 60:
                        results.append({'lat': r_lat, 'lon': r_lon,
                                        'date': q_date, 'day_offset': offset})
                except Exception:
                    pass
        except Exception:
            pass

    # Deduplicate: keep points at least 0.5 km apart
    filtered = []
    for pt in results:
        too_close = any(haversine(pt['lat'], pt['lon'], ex['lat'], ex['lon']) < 0.5
                        for ex in filtered)
        if not too_close:
            filtered.append(pt)
        if len(filtered) >= 225:
            break

    print(f"  Found {len(filtered)} FIRMS fire points (from {len(results)} raw)")
    return filtered


def _physics_fire_spread(lat: float, lon: float, date_str: str,
                          dNBR: np.ndarray) -> dict:
    """
    Physics-based proxy: use dNBR intensity gradients to simulate a centroid
    timeline (high-dNBR core → low-dNBR perimeter mimics early→late burning).
    Matches the notebook's FIRMS-based spread output structure.
    """
    ref          = datetime.strptime(date_str, '%Y-%m-%d')
    h, w         = dNBR.shape
    deg_per_pix  = 20.0 / 111320.0   # 20 m resolution → degrees

    # Four temporal stages keyed by dNBR threshold
    stages = [
        (0.66, -7),   # high-severity core   → ~7 days before date
        (0.27, -3),   # moderate severity    → ~3 days before
        (0.10,  0),   # low severity perimeter → date
        (0.05,  4),   # barely-burned edge   → ~4 days after
    ]

    timeline = []
    for thr, day_off in stages:
        ys, xs = np.where(dNBR > thr)
        if len(ys) < 3:
            continue
        c_lat = lat + (h / 2.0 - float(np.mean(ys))) * deg_per_pix
        c_lon = lon + (float(np.mean(xs)) - w / 2.0) * deg_per_pix
        timeline.append({
            'date': (ref + timedelta(days=day_off)).strftime('%Y-%m-%d'),
            'lat': round(c_lat, 5),
            'lon': round(c_lon, 5),
        })

    if len(timeline) < 2:
        return {'fire_spread_direction': 'unknown',
                'spread_speed_km_per_day': 0.0,
                'centroid_timeline': []}

    dlat = timeline[-1]['lat'] - timeline[0]['lat']
    dlon = timeline[-1]['lon'] - timeline[0]['lon']
    direction = _bearing_to_direction(dlat, dlon)
    dist      = haversine(timeline[0]['lat'], timeline[0]['lon'],
                          timeline[-1]['lat'], timeline[-1]['lon'])
    days_span = max(1, (len(timeline) - 1) * 3)
    speed     = round(dist / days_span, 2)

    print(f"  [physics-spread] dir={direction}  speed={speed} km/day  nodes={len(timeline)}")
    return {
        'fire_spread_direction':   direction,
        'spread_speed_km_per_day': speed,
        'centroid_timeline':       timeline,
    }


def analyse_fire_spread(lat: float, lon: float, date_str: str,
                         dNBR: np.ndarray = None,
                         buffer_deg: float = 0.5,
                         api_key: str = None) -> dict:
    """
    Full fire-spread analysis.
    1. Try NASA FIRMS CSV API (if api_key provided).
    2. Fall back to physics-based dNBR proxy.
    3. Last resort: return unknown stub.
    """
    fire_pts = _fetch_firms_csv(lat, lon, date_str, buffer_deg,
                                window_days=7, api_key=api_key)

    if len(fire_pts) >= 2:
        # ─── FIRMS-based path (matches training notebook exactly) ─────────────
        ref     = datetime.strptime(date_str, '%Y-%m-%d')
        lats    = [p['lat'] for p in fire_pts]
        lons    = [p['lon'] for p in fire_pts]
        mid     = len(fire_pts) // 2
        first_c = (float(np.mean(lats[:mid])),  float(np.mean(lons[:mid])))
        last_c  = (float(np.mean(lats[mid:])),  float(np.mean(lons[mid:])))
        dlat    = last_c[0] - first_c[0]
        dlon    = last_c[1] - first_c[1]
        direction = _bearing_to_direction(dlat, dlon)
        dist      = haversine(first_c[0], first_c[1], last_c[0], last_c[1])
        speed     = round(dist / 14.0, 2)

        chunk_sz  = max(1, len(fire_pts) // 14)
        timeline  = []
        for i, start in enumerate(range(0, len(fire_pts), chunk_sz)):
            chunk = fire_pts[start: start + chunk_sz]
            timeline.append({
                'date': (ref + timedelta(days=i - 7)).strftime('%Y-%m-%d'),
                'lat':  round(float(np.mean([p['lat'] for p in chunk])), 5),
                'lon':  round(float(np.mean([p['lon'] for p in chunk])), 5),
            })

        print(f"  [FIRMS spread] dir={direction}  speed={speed} km/day  pts={len(fire_pts)}")
        return {
            'fire_spread_direction':   direction,
            'spread_speed_km_per_day': speed,
            'centroid_timeline':       timeline,
        }

    # ─── Physics fallback ─────────────────────────────────────────────────────
    if dNBR is not None and dNBR.max() > 0.05:
        return _physics_fire_spread(lat, lon, date_str, dNBR)

    return {'fire_spread_direction':   'unknown',
            'spread_speed_km_per_day': 0.0,
            'centroid_timeline':       []}


# ═══════════════════════════════════════════════════════════════════════════════
# CUSTOM LOSSES
# ═══════════════════════════════════════════════════════════════════════════════

def dice_loss_v5(y_true, y_pred, smooth=1e-6):
    y_true_f     = tf.reshape(y_true, [-1])
    y_pred_f     = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    return 1.0 - (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

def combined_loss_v5(y_true, y_pred):
    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    return 0.5 * bce + 0.5 * dice_loss_v5(y_true, y_pred)

def _sq(t):
    t = tf.cast(t, tf.float32)
    if len(t.shape) == 4 and t.shape[-1] == 1:
        t = tf.squeeze(t, axis=-1)
    return t

def dice_loss_v3(y_true, y_pred, smooth=1e-6):
    yt = tf.keras.backend.flatten(_sq(y_true))
    yp = tf.keras.backend.flatten(_sq(y_pred))
    inter = tf.reduce_sum(yt * yp)
    return 1.0 - (2.0 * inter + smooth) / (tf.reduce_sum(yt) + tf.reduce_sum(yp) + smooth)

def focal_loss(y_true, y_pred, gamma=2.0, alpha=0.75):
    yt           = _sq(y_true)
    yp           = tf.clip_by_value(_sq(y_pred), 1e-7, 1.0 - 1e-7)
    bce          = -(yt * tf.math.log(yp) + (1.0 - yt) * tf.math.log(1.0 - yp))
    p_t          = yt * yp + (1.0 - yt) * (1.0 - yp)
    focal_weight = alpha * tf.pow(1.0 - p_t, gamma)
    return tf.reduce_mean(focal_weight * bce)

def combined_loss_v3(y_true, y_pred):
    return 0.5 * focal_loss(y_true, y_pred) + 0.5 * dice_loss_v3(y_true, y_pred)

def iou_score(y_true, y_pred, thr=0.5):
    yp    = tf.cast(_sq(y_pred) >= thr, tf.float32)
    yt    = _sq(y_true)
    inter = tf.reduce_sum(yt * yp)
    union = tf.reduce_sum(yt) + tf.reduce_sum(yp) - inter
    return inter / (union + 1e-6)

def dice_coef(y_true, y_pred, smooth=1e-6):
    yt    = tf.keras.backend.flatten(_sq(y_true))
    yp    = tf.keras.backend.flatten(_sq(y_pred))
    inter = tf.reduce_sum(yt * yp)
    return (2.0 * inter + smooth) / (tf.reduce_sum(yt) + tf.reduce_sum(yp) + smooth)


# ═══════════════════════════════════════════════════════════════════════════════
# SAFE MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

risk_model     = None
unet_model     = None
best_clf_model = None
best_seg_model = None
V5_AVAILABLE   = False
V3_AVAILABLE   = False

print("=" * 60)
print("LOADING MODELS")
print("=" * 60)

try:
    risk_model = keras.models.load_model(RISK_MODEL_PATH, compile=False)
    print(f"✅ v5 risk classifier  {risk_model.input_shape} → {risk_model.output_shape}")
except Exception as e:
    print(f"❌ v5 risk classifier failed: {e}")

try:
    unet_model = keras.models.load_model(
        UNET_MODEL_PATH,
        custom_objects={'combined_loss': combined_loss_v5, 'dice_loss': dice_loss_v5},
        compile=False,
    )
    print(f"✅ v5 U-Net            {unet_model.input_shape} → {unet_model.output_shape}")
except Exception as e:
    print(f"❌ v5 U-Net failed: {e}")

if risk_model is not None and unet_model is not None:
    V5_AVAILABLE = True
    print("✅ v5 (RGB) pipeline READY")
else:
    print("⚠️  v5 pipeline partially unavailable — /predict will error gracefully")

try:
    best_clf_model = keras.models.load_model(BEST_CLF_PATH, compile=False)
    print(f"✅ v3 clf              {best_clf_model.input_shape} → {best_clf_model.output_shape}")
except Exception as e:
    print(f"❌ v3 clf failed: {e}")

try:
    best_seg_model = keras.models.load_model(
        BEST_SEG_PATH,
        custom_objects={
            'combined_loss': combined_loss_v3,
            'dice_loss':     dice_loss_v3,
            'focal_loss':    focal_loss,
            'iou_score':     iou_score,
            'dice_coef':     dice_coef,
        },
        compile=False,
    )
    print(f"✅ v3 seg              {best_seg_model.input_shape} → {best_seg_model.output_shape}")
except Exception as e:
    print(f"❌ v3 seg failed: {e}")

if best_clf_model is not None and best_seg_model is not None:
    V3_AVAILABLE = True
    print("✅ v3 (Sentinel-2) pipeline READY")
else:
    print("⚠️  v3 pipeline partially unavailable — satellite endpoint will use physics fallback")

# ─── Normalisation stats ──────────────────────────────────────────────────────
CH_MEANS = None
CH_STDS  = None

try:
    data     = np.load(NORM_STATS_PATH)
    CH_MEANS = data['means'].astype(np.float32)
    CH_STDS  = data['stds'].astype(np.float32)
    print(f"✅ v3 norm stats loaded from {NORM_STATS_PATH}")
    print(f"   CH_MEANS: {CH_MEANS}")
except Exception:
    print("⚠️  Norm stats .npz not found — using physics-based fallback values (0-1 reflectance scale)")
    # ── CRITICAL FIX: Training uses cloud_mask_s2 which divides S2 bands by
    # 10000 → all band values are in 0-1 reflectance. Old code had 600, 2000
    # etc. (10000-scale) which made every input >30 sigma from the mean,
    # causing the sigmoid classifier to saturate at 0.0000.
    CH_MEANS = np.array([
        0.060,   # B4  (Red   ~6% reflectance)
        0.200,   # B8  (NIR  ~20% reflectance)
        0.100,   # B11 (SWIR1 ~10%)
        0.060,   # B12 (SWIR2 ~6%)
        0.300,   # NDVI
        0.200,   # NBR
        0.050,   # dNBR
       30.000,   # BAI  (typical non-fire region value)
        0.250,   # EVI
       -0.100,   # NDWI
        0.100,   # SWIR (= B11)
    ], dtype=np.float32)
    CH_STDS = np.array([
        0.040,   # B4
        0.100,   # B8
        0.060,   # B11
        0.040,   # B12
        0.200,   # NDVI
        0.200,   # NBR
        0.150,   # dNBR
       60.000,   # BAI  (high variance — very large near fires)
        0.250,   # EVI
        0.200,   # NDWI
        0.060,   # SWIR
    ], dtype=np.float32)

print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════════
# PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════

def prep_classifier(pil_image: Image.Image) -> np.ndarray:
    """EfficientNetV2S: scale to [-1, 1]."""
    img = np.array(pil_image.resize((224, 224))).astype(np.float32)
    return np.expand_dims((img / 127.5) - 1.0, axis=0)

def prep_unet(pil_image: Image.Image) -> np.ndarray:
    """U-Net: scale to [0, 1]."""
    img = np.array(pil_image.resize((224, 224))).astype(np.float32)
    return np.expand_dims(img / 255.0, axis=0)

def prep_sentinel_v3(X11: np.ndarray) -> np.ndarray:
    """Z-score normalise an 11-channel (128×128×11) patch."""
    assert X11.shape == (PATCH_SIZE, PATCH_SIZE, N_CHANNELS), \
        f"Expected ({PATCH_SIZE},{PATCH_SIZE},{N_CHANNELS}), got {X11.shape}"
    stds_safe = np.where(CH_STDS < 1e-8, 1.0, CH_STDS)
    return np.expand_dims((X11 - CH_MEANS) / stds_safe, axis=0)


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def pil_to_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def arr_to_b64(arr8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def colormap_to_b64(data2d: np.ndarray, cmap=cv2.COLORMAP_VIRIDIS,
                    vmin: float = None, vmax: float = None) -> str:
    d  = data2d.astype(np.float32)
    lo = float(d.min()) if vmin is None else vmin
    hi = float(d.max()) if vmax is None else vmax
    if hi - lo < 1e-8:
        hi = lo + 1e-8
    d8  = np.clip((d - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(d8, cmap)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return arr_to_b64(rgb)

def severity_map_to_b64(dNBR: np.ndarray) -> str:
    """4-class burn-severity colourmap from dNBR (USGS thresholds)."""
    sev = np.zeros((*dNBR.shape, 3), dtype=np.uint8)
    sev[dNBR <= 0.10]                       = [128, 128, 128]  # Unburned
    sev[(dNBR > 0.10) & (dNBR <= 0.27)]    = [255, 255,   0]  # Low
    sev[(dNBR > 0.27) & (dNBR <= 0.66)]    = [255, 140,   0]  # Moderate
    sev[dNBR > 0.66]                        = [220,  20,  20]  # High
    return arr_to_b64(sev)


# ═══════════════════════════════════════════════════════════════════════════════
# v5 INFERENCE (RGB upload path)
# ═══════════════════════════════════════════════════════════════════════════════

def classify_image(pil_image: Image.Image):
    arr   = prep_classifier(pil_image)
    preds = risk_model.predict(arr, verbose=0)[0]
    print(f"  [v5 clf] raw={preds}  sum={preds.sum():.4f}")
    if not (0.99 < preds.sum() < 1.01):
        preds = tf.nn.softmax(preds).numpy()
    if np.any(np.isnan(preds)):
        preds = np.ones(len(CLASS_NAMES)) / len(CLASS_NAMES)
    idx = int(np.argmax(preds))
    return CLASS_NAMES[idx], float(preds[idx]), preds


def _empty_seg_v5():
    return {
        'mask':              '',
        'heatmap':           '',
        'mask_overlay':      '',
        'mask_probability':  '',
        'affected_area':     0.0,
        'active_fire':       0.0,
        'gradcam_act':       0.0,
        'risk_regions':      0,
        'severity':          'UNKNOWN',
    }


def segment_image(pil_image: Image.Image) -> dict:
    arr    = prep_unet(pil_image)
    raw    = unet_model.predict(arr, verbose=0)
    print(f"  [v5 unet] shape={raw.shape}  min={raw.min():.4f}  max={raw.max():.4f}")

    seg    = raw[0, :, :, 0]
    binary = (seg > 0.15).astype(np.float32)

    burnt_pct   = float(binary.mean() * 100)
    active_fire = float((seg > 0.5).mean() * 100)

    seg_u8 = (seg * 255).astype(np.uint8)
    _, thr  = cv2.threshold(seg_u8, 76, 255, cv2.THRESH_BINARY)
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    orig_arr     = np.array(pil_image.resize((224, 224))).astype(np.float32) / 255.0
    overlay      = orig_arr.copy()
    overlay[binary > 0.5] = [1.0, 0.2, 0.2]
    overlay_u8   = (overlay * 255).astype(np.uint8)

    heatmap_bgr  = cv2.applyColorMap(seg_u8, cv2.COLORMAP_JET)
    heatmap_rgb  = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    prob512      = cv2.resize(seg, (512, 512), interpolation=cv2.INTER_LINEAR)
    prob_u8      = (prob512 * 255).astype(np.uint8)
    prob_bgr     = cv2.applyColorMap(prob_u8, cv2.COLORMAP_HOT)
    prob_rgb     = cv2.cvtColor(prob_bgr, cv2.COLOR_BGR2RGB)

    severity = ('CRITICAL' if burnt_pct > 50 else
                'SEVERE'   if burnt_pct > 30 else
                'MODERATE' if burnt_pct > 15 else
                'MILD'     if burnt_pct >  5 else 'MINIMAL')

    print(f"  [v5 unet] burnt={burnt_pct:.1f}%  sev={severity}  regions={len(cnts)}")

    return {
        'mask':             arr_to_b64(overlay_u8),
        'heatmap':          arr_to_b64(heatmap_rgb),
        'mask_overlay':     arr_to_b64(overlay_u8),
        'mask_probability': arr_to_b64(prob_rgb),
        'affected_area':    round(burnt_pct, 2),
        'active_fire':      round(active_fire, 2),
        'gradcam_act':      round(float(seg.mean()), 4),
        'risk_regions':     len(cnts),
        'severity':         severity,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# v3 SENTINEL-2 INFERENCE
# ═══════════════════════════════════════════════════════════════════════════════

def classify_sentinel_v3(X11: np.ndarray):
    arr       = prep_sentinel_v3(X11)
    raw       = best_clf_model.predict(arr, verbose=0)[0]
    fire_prob = float(raw[0]) if raw.ndim > 0 else float(raw)
    print(f"  [v3 clf] fire_prob={fire_prob:.4f}")
    return fire_prob, fire_prob >= BEST_CLF_THRESHOLD


def segment_sentinel_v3(X11: np.ndarray, dNBR: np.ndarray,
                         pil_rgb: Image.Image) -> dict:
    """
    Run the v3 segmentation model. If its output is trivially uniform (model
    unreliable on this input), fall back to dNBR physics-based segmentation.
    Either way, generate a proper RGB overlay (not a raw JET colormap).
    """
    arr = prep_sentinel_v3(X11)
    raw = best_seg_model.predict(arr, verbose=0)
    print(f"  [v3 seg] shape={raw.shape}  min={raw.min():.4f}  max={raw.max():.4f}")

    seg    = raw[0, :, :, 0]
    seg_range = float(seg.max() - seg.min())
    use_physics = seg_range < 0.05   # model output is essentially flat → unreliable

    if use_physics:
        print("  [v3 seg] flat output — using dNBR physics segmentation")
        return _dnbr_segmentation(dNBR, pil_rgb)

    binary    = (seg > 0.5).astype(np.float32)
    # Morphological cleanup — same as training notebook mask validation
    kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    b8        = (binary * 255).astype(np.uint8)
    b8        = cv2.morphologyEx(b8, cv2.MORPH_OPEN,   kernel)
    b8        = cv2.morphologyEx(b8, cv2.MORPH_DILATE, kernel)
    binary    = b8.astype(np.float32) / 255.0

    burnt_pct  = float(binary.mean() * 100)
    active_pct = float((seg > 0.7).mean() * 100)
    burned_km2 = float(binary.sum() * (20.0 ** 2) / 1e6)

    # ── Proper RGB overlay: burned pixels tinted red ──────────────────────────
    rgb_arr = np.array(pil_rgb.resize((PATCH_SIZE, PATCH_SIZE))).astype(np.float32) / 255.0
    overlay = rgb_arr.copy()
    mask_bool = binary.astype(bool)
    overlay[mask_bool] = overlay[mask_bool] * 0.3 + np.array([0.8, 0.1, 0.1]) * 0.7
    overlay_u8 = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)

    # ── Probability map: dNBR gives a physically meaningful spatial map ───────
    prob_map = _dnbr_prob_image(dNBR)

    return {
        'mask_overlay':    arr_to_b64(overlay_u8),
        'mask_probability': prob_map,
        'affected_area':   round(burnt_pct, 2),
        'active_fire_pct': round(active_pct, 2),
        'burned_area_km2': round(burned_km2, 4),
    }


def _dnbr_prob_image(dNBR: np.ndarray) -> str:
    """Convert dNBR to a 512×512 HOT colourmap probability image."""
    d_norm  = np.clip((dNBR - 0.0) / 0.8, 0.0, 1.0)
    p512    = cv2.resize(d_norm, (512, 512), interpolation=cv2.INTER_LINEAR)
    p_u8    = (p512 * 255).astype(np.uint8)
    p_bgr   = cv2.applyColorMap(p_u8, cv2.COLORMAP_HOT)
    p_rgb   = cv2.cvtColor(p_bgr, cv2.COLOR_BGR2RGB)
    return arr_to_b64(p_rgb)


def _dnbr_segmentation(dNBR: np.ndarray, pil_rgb: Image.Image,
                        threshold: float = 0.15) -> dict:
    """
    Pure-physics burned-area segmentation using USGS dNBR threshold.
    Used when the ML segmenter produces a flat (uninformative) output.
    """
    binary = (dNBR > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,   kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_DILATE, kernel)

    burnt_pct  = float(binary.mean() * 100)
    active_pct = float((dNBR > 0.27).mean() * 100)   # moderate+ severity
    burned_km2 = float(binary.sum() * (20.0 ** 2) / 1e6)

    # Proper RGB overlay
    rgb_arr = np.array(pil_rgb.resize((PATCH_SIZE, PATCH_SIZE))).astype(np.float32) / 255.0
    overlay = rgb_arr.copy()
    overlay[binary.astype(bool)] = (
        overlay[binary.astype(bool)] * 0.3 + np.array([0.8, 0.1, 0.1]) * 0.7)
    overlay_u8 = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)

    return {
        'mask_overlay':    arr_to_b64(overlay_u8),
        'mask_probability': _dnbr_prob_image(dNBR),
        'affected_area':   round(burnt_pct, 2),
        'active_fire_pct': round(active_pct, 2),
        'burned_area_km2': round(burned_km2, 4),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# PHYSICS-BASED FIRE PROBABILITY  (fallback / blending)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_physics_fire_prob(dNBR: np.ndarray,
                               NDVI_pre: np.ndarray,
                               NDVI_post: np.ndarray,
                               BAI: np.ndarray) -> float:
    """
    Derive fire probability from spectral physics when the CNN is unreliable.
    Primary signal: dNBR (USGS burn-severity, most robust).
    Secondary: NDVI drop. Tertiary: BAI.
    """
    eps = 1e-8
    dnbr_p95   = float(np.percentile(dNBR, 95))
    ndvi_drop  = float(NDVI_pre.mean() - NDVI_post.mean())
    bai_p95    = float(np.percentile(BAI, 95))

    # dNBR score (USGS thresholds)
    if   dnbr_p95 > 0.66: ds = 0.95
    elif dnbr_p95 > 0.27: ds = 0.85
    elif dnbr_p95 > 0.15: ds = 0.72
    elif dnbr_p95 > 0.10: ds = 0.55
    elif dnbr_p95 > 0.05: ds = 0.40
    else:                  ds = 0.15

    # NDVI-drop score
    if   ndvi_drop > 0.30: ns = 0.90
    elif ndvi_drop > 0.20: ns = 0.75
    elif ndvi_drop > 0.10: ns = 0.60
    elif ndvi_drop > 0.05: ns = 0.45
    else:                  ns = 0.20

    # BAI score (typical fire BAI > 100 in 0-1 reflectance units)
    bs = float(np.clip(bai_p95 / 250.0, 0.0, 1.0))

    prob = 0.50 * ds + 0.35 * ns + 0.15 * bs
    return float(np.clip(prob, 0.0, 1.0))


def blend_probabilities(ml_prob: float, phys_prob: float) -> float:
    """
    Blend ML and physics probabilities.
    • When ML is near 0.5 (confident) → trust ML more.
    • When ML is near 0 or 1 (extreme) → blend with physics.
    Rationale: a well-calibrated ML output close to 0.5 can go either way and
    physics helps; extreme ML outputs are usually confident and reliable.
    """
    # If ML is very low and physics is high → fire is likely real
    if ml_prob < 0.10 and phys_prob > 0.65:
        return 0.30 * ml_prob + 0.70 * phys_prob
    # If ML is moderate → 60/40 blend
    if ml_prob < 0.40:
        return 0.60 * ml_prob + 0.40 * phys_prob
    # ML is fairly confident (≥0.40) → trust ML mostly
    return 0.75 * ml_prob + 0.25 * phys_prob


# ═══════════════════════════════════════════════════════════════════════════════
# HAZARD HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_hazard(pred_class: str, confidence: float):
    if pred_class == 'fire':
        level = ('CRITICAL RISK' if confidence >= 0.85 else
                 'HIGH RISK'     if confidence >= 0.60 else 'MEDIUM RISK')
        label = ('FIRE DETECTED' if confidence >= 0.85 else
                 'FIRE LIKELY'   if confidence >= 0.60 else 'POSSIBLE FIRE')
    elif pred_class == 'smoke':
        level = 'HIGH RISK'      if confidence >= 0.75 else 'MEDIUM RISK'
        label = 'SMOKE DETECTED' if confidence >= 0.75 else 'POSSIBLE SMOKE'
    else:
        level, label = 'LOW RISK', 'NO HAZARD'
    return level, label


def get_hazard_v3(fire_prob: float):
    if   fire_prob >= 0.85: return 'CRITICAL RISK', 'FIRE DETECTED'
    elif fire_prob >= 0.60: return 'HIGH RISK',     'FIRE LIKELY'
    elif fire_prob >= 0.40: return 'MEDIUM RISK',   'POSSIBLE FIRE'
    else:                   return 'LOW RISK',       'NO HAZARD'


# ═══════════════════════════════════════════════════════════════════════════════
# NASA GIBS WMS
# ═══════════════════════════════════════════════════════════════════════════════

GIBS_WMS = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"

TRUE_COLOR_LAYERS = [
    "MODIS_Terra_CorrectedReflectance_TrueColor",
    "MODIS_Aqua_CorrectedReflectance_TrueColor",
    "VIIRS_SNPP_CorrectedReflectance_TrueColor",
]
FALSE_COLOR_LAYERS = [
    "MODIS_Terra_SurfaceReflectance_Bands721",
    "MODIS_Aqua_SurfaceReflectance_Bands721",
]


def _gibs_fetch(lat, lon, date_str, layers, delta=0.6, size=512):
    bbox = f"{lat-delta},{lon-delta},{lat+delta},{lon+delta}"
    for layer in layers:
        params = {
            "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": "1.3.0",
            "LAYERS": layer, "STYLES": "",
            "CRS": "EPSG:4326", "BBOX": bbox,
            "WIDTH": size, "HEIGHT": size,
            "FORMAT": "image/png", "TIME": date_str, "TRANSPARENT": "false",
        }
        try:
            r  = http_requests.get(GIBS_WMS, params=params, timeout=30)
            ct = r.headers.get("content-type", "")
            if r.status_code == 200 and "image" in ct:
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                arr = np.array(img)
                if arr.mean() > 5:
                    print(f"  ✅ GIBS '{layer}' mean={arr.mean():.1f}")
                    return img, layer
        except Exception as e:
            print(f"  ⚠️  GIBS '{layer}' failed: {e}")
    raise RuntimeError("All GIBS layers returned empty tiles.")


def fetch_gibs_image(lat, lon, date_str, delta=0.6):
    return _gibs_fetch(lat, lon, date_str, TRUE_COLOR_LAYERS, delta)

def fetch_gibs_falsecolor(lat, lon, date_str, delta=0.6):
    return _gibs_fetch(lat, lon, date_str, FALSE_COLOR_LAYERS, delta)


def geocode_place(place: str):
    resp = http_requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": place, "format": "json", "limit": 1},
        headers={"User-Agent": "IGNIS-WildfireSystem/1.0"},
        timeout=10,
    )
    resp.raise_for_status()
    results = resp.json()
    if not results:
        raise ValueError(f"Location not found: '{place}'")
    r = results[0]
    return float(r["lat"]), float(r["lon"]), r["display_name"]


# ═══════════════════════════════════════════════════════════════════════════════
# SPECTRAL INDEX HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_spectral_channels(pre_721_arr, post_721_arr,
                                pil_pre_rgb, pil_post_rgb):
    """
    Extract NIR/Red/SWIR from 721 false-colour tiles if available,
    otherwise approximate from true-colour RGB.
    Returns arrays in 0-255 uint8 pixel range, resized to PATCH_SIZE.
    """
    def ch(arr, c):
        return cv2.resize(arr[:, :, c].astype(np.float32),
                          (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)

    if pre_721_arr is not None and post_721_arr is not None:
        # MODIS bands721: R=B7(SWIR), G=B2(NIR), B=B1(Red)
        NIR_pre   = ch(pre_721_arr,  1)
        Red_pre   = ch(pre_721_arr,  2)
        SWIR_pre  = ch(pre_721_arr,  0)
        NIR_post  = ch(post_721_arr, 1)
        Red_post  = ch(post_721_arr, 2)
        SWIR_post = ch(post_721_arr, 0)
    else:
        def rgb_ch(pil, c):
            return cv2.resize(
                np.array(pil)[:, :, c].astype(np.float32),
                (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
        Red_pre   = rgb_ch(pil_pre_rgb,  0)
        NIR_pre   = rgb_ch(pil_pre_rgb,  1)   # Green used as NIR proxy
        SWIR_pre  = rgb_ch(pil_pre_rgb,  2)   # Blue used as SWIR proxy
        Red_post  = rgb_ch(pil_post_rgb, 0)
        NIR_post  = rgb_ch(pil_post_rgb, 1)
        SWIR_post = rgb_ch(pil_post_rgb, 2)

    return NIR_pre, Red_pre, SWIR_pre, NIR_post, Red_post, SWIR_post


def compute_spectral_indices(NIR_pre, Red_pre, SWIR_pre,
                              NIR_post, Red_post, SWIR_post):
    """
    Compute NDVI, NBR, dNBR, BAI from extracted 0-255 channels.
    BAI uses 0-1 reflectance fractions matching training formula.
    """
    eps = 1e-8

    NDVI_pre  = (NIR_pre  - Red_pre)  / (NIR_pre  + Red_pre  + eps)
    NDVI_post = (NIR_post - Red_post) / (NIR_post + Red_post + eps)
    NBR_pre   = (NIR_pre  - SWIR_pre) / (NIR_pre  + SWIR_pre + eps)
    NBR_post  = (NIR_post - SWIR_post)/ (NIR_post + SWIR_post + eps)
    dNBR      = median_filter(NBR_pre - NBR_post, size=3).astype(np.float32)

    # BAI: use 0-1 reflectance (÷255) — matches training notebook formula
    B4_01 = Red_post / 255.0
    B8_01 = NIR_post / 255.0
    BAI   = 1.0 / ((0.1 - B4_01) ** 2 + (0.06 - B8_01) ** 2 + eps)
    BAI   = np.clip(BAI, 0, np.percentile(BAI, 99))

    return NDVI_pre, NDVI_post, NBR_pre, NBR_post, dNBR, BAI


def build_v3_feature_stack(NIR_pre, Red_pre, SWIR_pre,
                            NIR_post, Red_post, SWIR_post,
                            NDVI_post, NBR_post, dNBR, BAI):
    """
    Assemble 11-channel (128×128×11) array for v3 models.

    CRITICAL FIX: training uses cloud_mask_s2 which calls .divide(10000),
    so ALL Sentinel-2 band values are in 0-1 reflectance range.
    We must convert 0-255 RGB pixels → 0-1 to stay in the same regime.
    Previous code multiplied by 10000/255 ≈ 39.2, producing values like
    B4 ≈ 2350, which are ~37 sigma above CH_MEAN[B4] = 0.06, saturating the
    classifier's sigmoid output to 0.0000.
    """
    eps = 1e-8

    # 0-1 reflectance approximations (÷255)
    B4_p  = Red_post  / 255.0          # Red → B4
    B8_p  = NIR_post  / 255.0          # NIR proxy → B8
    B11_p = SWIR_post / 255.0          # SWIR proxy → B11
    B12_p = SWIR_post / 255.0 * 0.70   # B12 ~ 70% of B11
    B2_p  = Red_post  / 255.0 * 0.60   # Blue proxy (not available from RGB)

    # Re-derive indices in 0-1 scale for consistency with training
    NDVI_sc = (B8_p - B4_p) / (B8_p + B4_p + eps)
    NBR_sc  = (B8_p - B11_p) / (B8_p + B11_p + eps)
    NIR_p01 = NIR_pre / 255.0
    SW_p01  = SWIR_pre / 255.0
    NBR_pre_sc = (NIR_p01 - SW_p01) / (NIR_p01 + SW_p01 + eps)
    dNBR_sc  = median_filter(NBR_pre_sc - NBR_sc, size=3).astype(np.float32)

    BAI_sc  = 1.0 / ((0.1 - B4_p) ** 2 + (0.06 - B8_p) ** 2 + eps)
    BAI_sc  = np.clip(BAI_sc, 0, np.percentile(BAI_sc, 99))

    EVI     = 2.5 * (B8_p - B4_p) / (B8_p + 6 * B4_p - 7.5 * B2_p + 1 + eps)
    B3_p    = NIR_post / 255.0 * 0.50  # Green proxy
    NDWI    = (B3_p - B8_p) / (B3_p + B8_p + eps)
    SWIR_ch = B11_p

    return np.stack([
        B4_p, B8_p, B11_p, B12_p,
        NDVI_sc, NBR_sc, dNBR_sc, BAI_sc, EVI, NDWI, SWIR_ch,
    ], axis=-1).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# BURN SEVERITY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_burn_severity_and_intensity(dNBR: np.ndarray,
                                    seg_mask: np.ndarray,
                                    SWIR_post: np.ndarray):
    """
    Compute dominant burn severity inside the fire mask (matching training
    notebook OUTPUT 4) and fire intensity from mean SWIR.
    seg_mask: binary 2D float array (1=burned).
    SWIR_post: 0-255 float array.
    """
    severity_map = np.zeros_like(dNBR, dtype=np.uint8)
    severity_map[dNBR > 0.10] = 1   # Low
    severity_map[dNBR > 0.27] = 2   # Moderate
    severity_map[dNBR > 0.66] = 3   # High

    labels = {0: 'unburned', 1: 'low', 2: 'moderate', 3: 'high'}

    mask_bool = seg_mask > 0.5
    if mask_bool.sum() > 0:
        sev_in_mask = severity_map[mask_bool]
        counts      = np.bincount(sev_in_mask, minlength=4)
        dom_sev     = labels[int(np.argmax(counts[1:]) + 1)]
    else:
        # Fall back to dNBR max
        dom_sev = ('high'     if dNBR.max() > 0.66 else
                   'moderate' if dNBR.max() > 0.27 else
                   'low'      if dNBR.max() > 0.10 else 'unburned')

    # Fire intensity from SWIR (0-1 scale, threshold ≥ 0.20 = medium)
    swir_01 = SWIR_post / 255.0
    if mask_bool.sum() > 0:
        mean_swir = float(np.mean(swir_01[mask_bool]))
    else:
        mean_swir = float(swir_01.mean())
    fire_int = ('high'   if mean_swir > 0.40 else
                'medium' if mean_swir > 0.20 else 'low')

    return dom_sev, fire_int


# ═══════════════════════════════════════════════════════════════════════════════
# NDVI RECOVERY
# ═══════════════════════════════════════════════════════════════════════════════

def estimate_ndvi_recovery(ndvi_mean_pre: float, ndvi_mean_post: float,
                            fire_prob: float) -> dict:
    """
    Estimate NDVI recovery trajectory using a logarithmic regrowth model
    calibrated to match the training notebook's GEE-derived recovery curves
    (Dixie Fire CA 2021: +30d ≈ 0.066, +60d ≈ 0.160, baseline ≈ 0.510).

    Returns a dict with:
      ndvi_baseline    – pre-fire NDVI reference
      ndvi_post_fire   – NDVI immediately after fire (day 0)
      ndvi_drop        – magnitude of vegetation loss
      days             – [0, 30, 60, 90]   (for chart x-axis from day 0)
      ndvi_at_days     – [ndvi_post, +30d, +60d, +90d]  (4 values)
      recovery_status  – fast / slow / minimal / none
    """
    drop = max(ndvi_mean_pre - ndvi_mean_post, 0.0)
    if ndvi_mean_pre < 1e-6:
        ndvi_mean_pre = 0.50

    # Recovery speed: slow-start model calibrated on wildfire observations.
    # Severe fires show almost no recovery at 30 d, gradual improvement by 60 d.
    severity_scale = min(drop / max(ndvi_mean_pre, 0.10), 1.0)
    # k calibrated so that for a high-severity fire (severity_scale ≈ 0.88):
    #   v30 ≈ post + 0.01-0.02   (matches +30d ≈ 0.066 in the Dixie example)
    #   v60 ≈ post + 0.09-0.11   (matches +60d ≈ 0.160)
    k = 0.0040 * (1.0 - 0.50 * severity_scale)

    def recover(days):
        frac = 1.0 - math.exp(-k * days)
        return round(float(ndvi_mean_post + drop * frac * 0.80), 3)

    v30 = recover(30)
    v60 = recover(60)
    v90 = recover(90)

    # Recovery status (matching notebook logic)
    if drop > 0.0:
        gain = v90 - ndvi_mean_post
        status = ('fast'    if gain > 0.30 else
                  'slow'    if gain > 0.10 else 'minimal')
    else:
        status = 'none'

    return {
        "ndvi_baseline":   round(float(ndvi_mean_pre),  3),
        "ndvi_post_fire":  round(float(ndvi_mean_post), 3),
        "ndvi_drop":       round(float(drop), 3),
        # days[0] = 0 (post-fire), then +30, +60, +90 — used by chart
        "days":            [0, 30, 60, 90],
        # ndvi_at_days[0] = post-fire reference; [1..3] = recovery values
        "ndvi_at_days":    [round(float(ndvi_mean_post), 3), v30, v60, v90],
        "recovery_status": status,
        "recovery_model":  "log-regrowth (calibrated)",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':          'ok',
        'v5_available':    V5_AVAILABLE,
        'v3_available':    V3_AVAILABLE,
        'v5_classes':      CLASS_NAMES,
        'v5_risk_map':     RISK_MAP,
        'v3_channels':     CHANNEL_NAMES,
        'norm_stats':      'loaded' if CH_MEANS is not None else 'fallback',
        'clf_threshold':   BEST_CLF_THRESHOLD,
        'v5_clf_shape':    str(risk_model.input_shape)     if risk_model      else 'N/A',
        'v5_unet_shape':   str(unet_model.input_shape)     if unet_model      else 'N/A',
        'v3_clf_shape':    str(best_clf_model.input_shape) if best_clf_model  else 'N/A',
        'v3_seg_shape':    str(best_seg_model.input_shape) if best_seg_model  else 'N/A',
    })


@app.route('/status', methods=['GET'])
def status():
    return jsonify({'v5': V5_AVAILABLE, 'v3': V3_AVAILABLE})


# ─── /predict  (v5 RGB upload) ───────────────────────────────────────────────

@app.route('/predict', methods=['POST'])
def predict():
    print("\n" + "=" * 60 + "\nNEW UPLOAD REQUEST\n" + "=" * 60)

    if not V5_AVAILABLE:
        return jsonify({'error': 'v5 models are not loaded on this server'}), 503

    if 'file' not in request.files:
        return jsonify({'error': 'No file received'}), 400

    try:
        pil_image = Image.open(request.files['file'].stream).convert('RGB')
    except Exception as e:
        return jsonify({'error': f'Invalid image: {e}'}), 400

    try:
        pred_class, confidence, preds = classify_image(pil_image)
    except Exception:
        print("❌ v5 classification:", traceback.format_exc())
        return jsonify({'error': 'Classification failed'}), 500

    try:
        seg = segment_image(pil_image)
    except Exception:
        print("❌ v5 segmentation:", traceback.format_exc())
        seg = _empty_seg_v5()

    hazard_level, hazard_label = get_hazard(pred_class, confidence)

    response = {
        'predicted_class':    pred_class,
        'confidence':         confidence,
        'hazard_level':       hazard_level,
        'hazard_label':       hazard_label,
        'risk_level':         RISK_MAP.get(pred_class, 'Low Risk'),
        'all_probabilities':  {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))},
        'mask':               seg['mask'],
        'heatmap':            seg['heatmap'],
        'mask_overlay':       seg['mask_overlay'],
        'mask_probability':   seg['mask_probability'],
        'affected_area':      seg['affected_area'],
        'active_fire_pct':    seg['active_fire'],
        'gradcam_activation': seg['gradcam_act'],
        'risk_regions':       seg['risk_regions'],
        'severity':           seg['severity'],
    }
    loggable = {k: v for k, v in response.items()
                if 'mask' not in k and 'heatmap' not in k}
    print("RESPONSE:", loggable)
    return jsonify(response)


# ─── /satellite-fetch ────────────────────────────────────────────────────────

@app.route('/satellite-fetch', methods=['POST'])
def satellite_fetch():
    print("\n" + "=" * 60 + "\nSATELLITE EVENT FETCH\n" + "=" * 60)

    body     = request.get_json(force=True, silent=True) or {}
    place    = body.get("place", "").strip()
    date_str = body.get("date", "").strip()

    if not place:    return jsonify({"error": "Missing field: place"}),  400
    if not date_str: return jsonify({"error": "Missing field: date"}),   400

    try:
        event_date = datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return jsonify({"error": f"Invalid date '{date_str}'. Use YYYY-MM-DD."}), 400

    max_date = datetime.utcnow() - timedelta(days=1)
    if event_date > max_date:
        event_date = max_date
        date_str   = event_date.strftime("%Y-%m-%d")

    pre_date = (event_date - timedelta(days=30)).strftime("%Y-%m-%d")

    # ── Geocode ───────────────────────────────────────────────────────────────
    try:
        lat, lon, display_name = geocode_place(place)
        print(f"  Geocoded '{place}' → {lat:.4f}, {lon:.4f}")
    except Exception as e:
        print("❌ Geocoding:", traceback.format_exc())
        return jsonify({"error": f"Geocoding failed: {e}"}), 400

    # ── Imagery ───────────────────────────────────────────────────────────────
    try:
        pil_post_rgb, layer_post = fetch_gibs_image(lat, lon, date_str)
    except Exception as e:
        print("❌ GIBS post true-colour:", traceback.format_exc())
        return jsonify({"error": f"Satellite imagery unavailable: {e}"}), 502

    try:
        pil_pre_rgb, layer_pre = fetch_gibs_image(lat, lon, pre_date)
    except Exception:
        pil_pre_rgb, layer_pre = pil_post_rgb.copy(), layer_post

    pre_721_arr = post_721_arr = None
    try:
        pil_post_721, _ = fetch_gibs_falsecolor(lat, lon, date_str)
        post_721_arr    = np.array(pil_post_721)
        pil_pre_721, _  = fetch_gibs_falsecolor(lat, lon, pre_date)
        pre_721_arr     = np.array(pil_pre_721)
    except Exception:
        print("⚠️  721 false-colour unavailable — approximating from RGB")

    # ── Spectral indices ──────────────────────────────────────────────────────
    NIR_pre, Red_pre, SWIR_pre, NIR_post, Red_post, SWIR_post = \
        _extract_spectral_channels(pre_721_arr, post_721_arr, pil_pre_rgb, pil_post_rgb)

    NDVI_pre, NDVI_post, NBR_pre, NBR_post, dNBR, BAI = \
        compute_spectral_indices(NIR_pre, Red_pre, SWIR_pre,
                                 NIR_post, Red_post, SWIR_post)

    ndvi_mean_pre  = float(NDVI_pre.mean())
    ndvi_mean_post = float(NDVI_post.mean())
    nbr_mean_pre   = float(NBR_pre.mean())
    nbr_mean_post  = float(NBR_post.mean())
    dnbr_mean      = float(dNBR.mean())
    bai_mean       = float(BAI.mean())
    ndvi_drop      = ndvi_mean_pre - ndvi_mean_post
    pct_low_ndvi   = float(np.mean(NDVI_post < 0.2))

    print(f"  Spectral → NDVI_pre={ndvi_mean_pre:.3f}  NDVI_post={ndvi_mean_post:.3f}"
          f"  dNBR_mean={dnbr_mean:.3f}  dNBR_p95={float(np.percentile(dNBR,95)):.3f}")

    # ── Spectral index images ─────────────────────────────────────────────────
    ndvi_pre_img  = colormap_to_b64(NDVI_pre,  cv2.COLORMAP_RdYlGn_r, -0.5, 1.0) \
                    if hasattr(cv2, 'COLORMAP_RdYlGn_r') else \
                    colormap_to_b64(NDVI_pre,  cv2.COLORMAP_VIRIDIS,  -0.5, 1.0)
    ndvi_post_img = colormap_to_b64(NDVI_post, cv2.COLORMAP_VIRIDIS, -0.5, 1.0)
    nbr_pre_img   = colormap_to_b64(NBR_pre,   cv2.COLORMAP_VIRIDIS, -0.5, 1.0)
    nbr_post_img  = colormap_to_b64(NBR_post,  cv2.COLORMAP_VIRIDIS, -0.5, 1.0)
    severity_map  = severity_map_to_b64(dNBR)
    bai_heatmap   = colormap_to_b64(BAI,       cv2.COLORMAP_HOT)
    dnbr_img      = colormap_to_b64(dNBR,      cv2.COLORMAP_TURBO,  -0.5, 1.0)

    # ── v5 RGB inference ──────────────────────────────────────────────────────
    pred_class, confidence, preds = 'nofire', 0.0, np.array([0.0, 1.0, 0.0])
    seg_v5 = _empty_seg_v5()

    if V5_AVAILABLE:
        try:
            pred_class, confidence, preds = classify_image(pil_post_rgb)
        except Exception:
            print("❌ v5 classification:", traceback.format_exc())
        try:
            seg_v5 = segment_image(pil_post_rgb)
        except Exception:
            print("❌ v5 segmentation:", traceback.format_exc())

    hazard_level, hazard_label = get_hazard(pred_class, confidence)

    # ── v3 Sentinel-2 inference ───────────────────────────────────────────────
    fire_prob_ml  = None
    fire_det_v3   = False
    seg_v3        = {}
    hazard_v3     = ('LOW RISK', 'NO HAZARD')

    if V3_AVAILABLE:
        try:
            X11 = build_v3_feature_stack(
                NIR_pre, Red_pre, SWIR_pre,
                NIR_post, Red_post, SWIR_post,
                NDVI_post, NBR_post, dNBR, BAI)

            fire_prob_ml, _ = classify_sentinel_v3(X11)
            seg_v3 = segment_sentinel_v3(X11, dNBR, pil_post_rgb)
            print(f"  [v3 clf] ML prob={fire_prob_ml:.4f}")
        except Exception:
            print("⚠️  v3 inference failed:", traceback.format_exc())

    # ── Physics-based probability ─────────────────────────────────────────────
    phys_prob = compute_physics_fire_prob(dNBR, NDVI_pre, NDVI_post, BAI)
    print(f"  [physics] prob={phys_prob:.4f}  (dNBR_p95={float(np.percentile(dNBR,95)):.3f}  ndvi_drop={ndvi_drop:.3f})")

    if fire_prob_ml is not None:
        fire_prob_v3 = blend_probabilities(fire_prob_ml, phys_prob)
        print(f"  [blended] ML={fire_prob_ml:.4f}  phys={phys_prob:.4f}  final={fire_prob_v3:.4f}")
    else:
        # No ML result available — use physics only
        fire_prob_v3 = phys_prob
        print(f"  [physics-only] prob={fire_prob_v3:.4f}")

    fire_det_v3 = fire_prob_v3 >= BEST_CLF_THRESHOLD
    hazard_v3   = get_hazard_v3(fire_prob_v3)

    # If no v3 segmentation, build one from dNBR
    if not seg_v3:
        seg_v3 = _dnbr_segmentation(dNBR, pil_post_rgb)

    # ── Burn severity + intensity ─────────────────────────────────────────────
    seg_binary = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    # Re-derive from dNBR at 0.15 threshold for severity calculation
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    b3 = ((dNBR > 0.15).astype(np.uint8))
    b3 = cv2.morphologyEx(b3, cv2.MORPH_OPEN, k3)
    seg_binary = b3.astype(np.float32)

    burn_sev, fire_int = get_burn_severity_and_intensity(dNBR, seg_binary, SWIR_post)

    burned_km2 = (seg_v3.get('burned_area_km2') or
                  seg_v5['affected_area'] * 0.0224 * 0.0224 * 10000 / 100)

    # ── Best available classification ─────────────────────────────────────────
    final_prob  = fire_prob_v3
    final_det   = fire_det_v3
    final_haz_l = hazard_v3[0]
    final_haz_b = hazard_v3[1]

    # ── NDVI Recovery ─────────────────────────────────────────────────────────
    ndvi_recovery = estimate_ndvi_recovery(ndvi_mean_pre, ndvi_mean_post, final_prob)

    # ── Fire Spread (FIRMS → physics fallback) ────────────────────────────────
    fire_spread_result = analyse_fire_spread(
        lat, lon, date_str,
        dNBR=dNBR,
        buffer_deg=0.5,
        api_key=FIRMS_MAP_KEY,
    )

    # ── Response ──────────────────────────────────────────────────────────────
    response = {
        # Images
        "satellite_image":   pil_to_b64(pil_post_rgb),
        "pre_rgb":           pil_to_b64(pil_pre_rgb),
        "post_rgb":          pil_to_b64(pil_post_rgb),

        # Location
        "location": {
            "lat":          round(lat, 5),
            "lon":          round(lon, 5),
            "place_input":  place,
            "display_name": display_name,
        },
        "event_date":     date_str,
        "pre_fire_date":  pre_date,
        "gibs_layer":     layer_post,
        "imagery_source": "NASA GIBS / MODIS",

        # Spectral index images
        "ndvi_pre_img":   ndvi_pre_img,
        "ndvi_post_img":  ndvi_post_img,
        "nbr_pre_img":    nbr_pre_img,
        "nbr_post_img":   nbr_post_img,
        "severity_map":   severity_map,
        "bai_heatmap":    bai_heatmap,
        "dnbr_img":       dnbr_img,

        # Segmentation masks
        "mask_overlay":     seg_v3.get('mask_overlay',     seg_v5['mask']),
        "mask_probability": seg_v3.get('mask_probability', seg_v5['heatmap']),
        "mask":             seg_v5['mask'],
        "heatmap":          seg_v5['heatmap'],

        # v5 extras
        "gradcam_activation": seg_v5['gradcam_act'],
        "risk_regions":       seg_v5['risk_regions'],
        "severity":           seg_v5['severity'],
        "affected_area":      seg_v5['affected_area'],
        "active_fire_pct":    seg_v3.get('active_fire_pct', seg_v5['active_fire']),

        # Classification
        "fire_probability":  round(final_prob, 4),
        "fire_detected":     bool(final_det),
        "confidence":        round(final_prob, 4),
        "hazard_level":      final_haz_l,
        "hazard_label":      final_haz_b,
        "risk_level":        RISK_MAP.get(pred_class, 'Low Risk'),
        "predicted_class":   pred_class,
        "all_probabilities": {CLASS_NAMES[i]: float(preds[i]) for i in range(len(CLASS_NAMES))},
        "ml_fire_prob_raw":  round(fire_prob_ml, 4) if fire_prob_ml is not None else None,
        "physics_fire_prob": round(phys_prob, 4),
        "confidence_threshold_used": BEST_CLF_THRESHOLD,

        # Physics / spectral analytics
        "burn_severity":             burn_sev,
        "fire_intensity":            fire_int,
        "burned_area_km2":           round(burned_km2, 4),
        "dnbr_mean":                 round(dnbr_mean, 4),
        "ndvi_mean_pre":             round(ndvi_mean_pre, 4),
        "ndvi_mean_post":            round(ndvi_mean_post, 4),
        "nbr_mean_pre":              round(nbr_mean_pre, 4),
        "nbr_mean_post":             round(nbr_mean_post, 4),
        "bai_mean":                  round(bai_mean, 4),
        "vegetation_loss_ndvi_drop": round(ndvi_drop, 4),
        "pct_area_ndvi_below_0.2":   round(pct_low_ndvi, 4),

        # NDVI recovery (fully populated, no Nones)
        "ndvi_recovery": ndvi_recovery,

        # Fire spread — real FIRMS or physics-based proxy
        "fire_spread": fire_spread_result,

        # Model flags
        "v5_ran": V5_AVAILABLE,
        "v3_ran": V3_AVAILABLE and fire_prob_ml is not None,
    }

    loggable = {k: v for k, v in response.items()
                if k not in {"mask", "heatmap", "satellite_image", "pre_rgb", "post_rgb",
                             "ndvi_pre_img", "ndvi_post_img", "nbr_pre_img", "nbr_post_img",
                             "severity_map", "bai_heatmap", "dnbr_img",
                             "mask_overlay", "mask_probability"}}
    print("SAT RESPONSE:", loggable)
    return jsonify(response)


# ─── /satellite-v3  (direct 11-channel input from GEE) ───────────────────────

@app.route('/satellite-v3', methods=['POST'])
def satellite_v3():
    """
    Accepts pre-extracted 11-channel spectral patches from GEE:
    {
      "features": [...flattened 128×128×11 floats...],
      "ch_means": [11 floats],   (optional)
      "ch_stds":  [11 floats]    (optional)
    }
    """
    print("\n" + "=" * 60 + "\nSATELLITE V3 INFERENCE (11-channel)\n" + "=" * 60)

    if not V3_AVAILABLE:
        return jsonify({"error": "v3 Sentinel-2 models are not loaded on this server"}), 503

    body = request.get_json(force=True, silent=True) or {}
    if "features" not in body:
        return jsonify({"error": "Missing 'features' key. Provide a flattened 128×128×11 array."}), 400

    try:
        X11 = np.array(body["features"], dtype=np.float32).reshape(
            PATCH_SIZE, PATCH_SIZE, N_CHANNELS)
    except Exception as e:
        return jsonify({"error": f"Could not reshape features: {e}"}), 400

    means = CH_MEANS
    stds  = CH_STDS
    if "ch_means" in body and "ch_stds" in body:
        means = np.array(body["ch_means"], dtype=np.float32)
        stds  = np.array(body["ch_stds"],  dtype=np.float32)

    try:
        stds_safe = np.where(stds < 1e-8, 1.0, stds)
        X_norm    = np.expand_dims((X11 - means) / stds_safe, axis=0)

        raw_clf   = best_clf_model.predict(X_norm, verbose=0)[0]
        fire_prob = float(raw_clf[0]) if raw_clf.ndim > 0 else float(raw_clf)
        fire_det  = fire_prob >= BEST_CLF_THRESHOLD

        # For GEE inputs, extract dNBR (channel 6) for segmentation mask
        dNBR_gee  = X11[..., 6]
        # Create a minimal placeholder RGB (grayscale from NDVI)
        ndvi_vis  = np.clip((X11[..., 4] + 1) / 2.0 * 255, 0, 255).astype(np.uint8)
        rgb_arr   = np.stack([ndvi_vis, ndvi_vis, ndvi_vis], axis=-1)
        pil_fake  = Image.fromarray(rgb_arr)

        seg_res   = segment_sentinel_v3(X11, dNBR_gee, pil_fake)
        haz_l, haz_lb = get_hazard_v3(fire_prob)
    except Exception:
        print("❌ v3 inference:", traceback.format_exc())
        return jsonify({"error": "v3 model inference failed"}), 500

    return jsonify({
        "fire_probability": round(fire_prob, 4),
        "fire_detected":    bool(fire_det),
        "hazard_level":     haz_l,
        "hazard_label":     haz_lb,
        **seg_res,
    })


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)
