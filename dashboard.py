# ============================================================
#  HOME INSPECTOR - YOLO26 Dashboard (Bokeh)
#
#  Pages:
#    1. Training Config  - configure and launch training, live log
#    2. Results          - loss/mAP curves, per-class metrics, confusion
#                          matrix, PR/F1 curves, test-set evaluation
#    3. Model Test       - upload an image, optionally preprocess it (CLAHE,
#                          gamma, denoise, sharpen, ...), run inference, compare
#                          raw vs preprocessed results and get dataset hints
#    4. History & Compare- browse past runs, compare 25/50/100-epoch runs,
#                          per-class dataset table with percentages
#    5. Roadmap          - documentation checklist with saved progress and a
#                          live project snapshot
#
#  Install (once):
#    pip install ultralytics bokeh pandas
#
#  Run:
#    python -m bokeh serve dashboard.py --show
# ============================================================

import base64
import html
import json
import platform
import threading
import time
from collections import deque
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (AutocompleteInput, Button, Checkbox, CheckboxGroup,
                          ColumnDataSource, DataTable, Div, FactorRange, FileInput,
                          LinearColorMapper, MultiSelect, Select, Slider, Spacer,
                          Spinner, TableColumn, TextInput)
from bokeh.palettes import Category10, Viridis256
from bokeh.plotting import figure
from bokeh.transform import dodge

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
BASE_DIR    = Path(__file__).resolve().parent
DATA_YAML   = BASE_DIR / "dataset" / "data.yaml"
ACTIVE_DATA_YAML = DATA_YAML          # dataset selected in the Training tab
RUNS_DIR    = BASE_DIR / "runs" / "detect"
UPLOAD_DIR  = BASE_DIR / "temp_uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

DOCS_DIR        = BASE_DIR / "docs"
ROADMAP_FILE    = BASE_DIR / "roadmap_progress.json"

DEFAULT_RUN = "home-inspector-yolo26"
TOOLS       = "pan,wheel_zoom,box_zoom,reset,save"

# ------------------------------------------------------------
# Shared state (written by worker threads, read by UI refresh)
# ------------------------------------------------------------
STATE = {"running": False, "inferring": False, "job": "",
         "train_name": "", "train_started": 0.0, "train_elapsed": 0.0,
         "train_error": "", "train_done_v": 0}

LIVE = {"epochs": [], "box": [], "cls": [], "l1": [],
        "map50": [], "map5095": [], "precision": [], "recall": [],
        "best_map50": 0.0}

LOGS = deque(maxlen=400)

VAL = {"labels": [], "precision": [], "recall": [], "map50": [], "map5095": [],
       "summary": "", "cm": None, "cm_labels": [], "split": "val",
       "images": {}, "version": 0}

INFER = {"image": "", "rows": [], "stats": {}, "suggestions": [],
         "classes": [], "ds_counts": {}, "det_counts": {}, "avg_conf": {},
         "version": 0}

HIST = {"dirty": True, "summary": [], "selected": []}
_UI = {"val_v": -1, "infer_v": -1, "train_v": 0, "cfg_key": None,
       "ov_key": None, "page": "overview"}

_DATASET = {"key": None, "counts": {}, "areas": {}, "names": [],
            "splits": {}, "sizes": {}, "images": {}}


# ============================================================
# HELPERS
# ============================================================
def log(msg: str):
    LOGS.append(msg)


def render_log() -> str:
    return "<pre style='font-size:12px;line-height:1.45;'>" + \
        "\n".join(LOGS).replace("<", "&lt;") + "</pre>"


def find_metric(metrics, *needles, exclude=None):
    """Fuzzy-match an Ultralytics metric key."""
    for k in metrics:
        kl = k.lower().replace(" ", "")
        if all(n in kl for n in needles):
            if exclude and exclude in kl:
                continue
            try:
                return float(metrics[k])
            except (TypeError, ValueError):
                pass
    return None


def class_names():
    try:
        data = yaml.safe_load(ACTIVE_DATA_YAML.read_text(encoding="utf-8"))
        names = data.get("names", [])
        if isinstance(names, dict):
            names = [names[i] for i in sorted(names)]
        return list(names)
    except Exception:
        return []


def resolve_dataset_yaml(value) -> Path:
    """Accept a dataset folder or a data.yaml path; return the YAML path."""
    raw = str(value or "").strip().strip('"').strip("'")
    if not raw:
        return DATA_YAML
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    if path.is_dir():
        for name in ("data.yaml", "data.yml"):
            candidate = path / name
            if candidate.exists():
                return candidate
        return path / "data.yaml"
    return path


def discover_datasets() -> list[str]:
    """Folders that contain a data.yaml, including balanced child folders."""
    found: set[str] = set()

    def add(folder: Path) -> None:
        folder = folder.resolve()
        if (folder / "data.yaml").exists() or (folder / "data.yml").exists():
            found.add(str(folder))

    add(BASE_DIR / "dataset")
    for pattern in ("*/data.yaml", "*/data.yml",
                    "temp_uploads/balanced_datasets/*/data.yaml",
                    "temp_uploads/balanced_datasets/*/data.yml",
                    "temp_uploads/*/data.yaml", "temp_uploads/*/data.yml"):
        for match in BASE_DIR.glob(pattern):
            add(match.parent)
    return sorted(found)


def _labels_dir_for(image_dir: Path) -> Path:
    """Map an image folder to its labels folder (train/images -> train/labels)."""
    parts = list(image_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].lower() == "images":
            parts[i] = "labels"
            return Path(*parts)
    return image_dir.parent / "labels"


def _split_paths(base: Path, value) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out: list[Path] = []
        for item in value:
            out.extend(_split_paths(base, item))
        return out
    path = Path(str(value))
    if not path.is_absolute():
        path = base / path
    return [path]


def dataset_dirs(data_yaml: Path | None = None) -> dict:
    """Resolve image/label folders for train/valid/test from a data.yaml."""
    data_yaml = Path(data_yaml or ACTIVE_DATA_YAML)
    splits = ("train", "valid", "test")
    empty = {s: {"images": [], "labels": []} for s in splits}
    try:
        data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    except Exception:
        return empty

    base = data.get("path")
    if base:
        base = Path(str(base))
        if not base.is_absolute():
            base = data_yaml.parent / base
        if not base.exists():
            base = data_yaml.parent
    else:
        base = data_yaml.parent

    keys = {"train": ("train",), "valid": ("val", "valid"),
            "test": ("test",)}
    result = {s: {"images": [], "labels": []} for s in splits}
    for split, yaml_keys in keys.items():
        raw = None
        for key in yaml_keys:
            if key in data:
                raw = data[key]
                break
        for image_dir in _split_paths(base, raw):
            result[split]["images"].append(image_dir)
            result[split]["labels"].append(_labels_dir_for(image_dir))
    return result


def set_active_dataset(value) -> Path:
    global ACTIVE_DATA_YAML
    ACTIVE_DATA_YAML = resolve_dataset_yaml(value)
    return ACTIVE_DATA_YAML


def img_data_uri(path) -> str:
    path = Path(path)
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def show_image(uri: str, max_width: int = 520) -> str:
    if not uri:
        return "<i style='color:#888;'>No image yet.</i>"
    return (f"<img src='{uri}' style='width:100%;max-width:{max_width}px;"
            f"border:1px solid #dcdcdc;border-radius:8px;'>")


def list_runs():
    if not RUNS_DIR.exists():
        return []
    return sorted(d.name for d in RUNS_DIR.iterdir()
                  if d.is_dir() and (d / "results.csv").exists())


def read_results(run):
    path = RUNS_DIR / run / "results.csv"
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    df.columns = [c.strip().lower().replace(" ", "") for c in df.columns]
    return df


def series(df, *needles, exclude=None):
    if df is None:
        return []
    for c in df.columns:
        if all(n in c for n in needles) and (exclude is None or exclude not in c):
            return df[c].tolist()
    return []


def run_row(run):
    df = read_results(run)
    if df is None or df.empty:
        return None
    m50 = series(df, "map50", exclude="95")
    m5095 = series(df, "map50", "95")
    prec = series(df, "precision")
    rec = series(df, "recall")
    times = series(df, "time")
    return {
        "run": run,
        "epochs": len(df),
        "best_map50": max(m50) if m50 else 0.0,
        "best_map5095": max(m5095) if m5095 else 0.0,
        "precision": prec[-1] if prec else 0.0,
        "recall": rec[-1] if rec else 0.0,
        "train_min": (max(times) - min(times)) / 60 if len(times) > 1 else 0.0,
    }


def dataset_stats(force: bool = False):
    """Per-class counts, split counts, box sizes and area stats from the labels."""
    names = class_names()
    splits = ("train", "valid", "test")
    dirs = dataset_dirs(ACTIVE_DATA_YAML)
    try:
        yaml_mtime = ACTIVE_DATA_YAML.stat().st_mtime
    except OSError:
        yaml_mtime = 0.0
    key_parts = [str(ACTIVE_DATA_YAML), yaml_mtime]
    for split in splits:
        for folder in dirs[split]["labels"]:
            try:
                key_parts.append((str(folder), folder.stat().st_mtime))
            except OSError:
                key_parts.append((str(folder), 0.0))
    key = tuple(key_parts)
    if not force and _DATASET["key"] == key and _DATASET["counts"]:
        return _DATASET

    counts = {n: 0 for n in names}
    areas = {n: [] for n in names}
    size_counts = {n: {"small": 0, "medium": 0, "large": 0} for n in names}
    split_counts = {s: {n: 0 for n in names} for s in splits}

    for split in splits:
        for label_dir in dirs[split]["labels"]:
            if not label_dir.exists():
                continue
            for txt in label_dir.glob("*.txt"):
                try:
                    lines = txt.read_text(encoding="utf-8", errors="ignore").splitlines()
                except Exception:
                    continue
                for line in lines:
                    p = line.split()
                    if len(p) != 5:
                        continue
                    try:
                        cid = int(float(p[0]))
                        w, h = float(p[3]), float(p[4])
                    except ValueError:
                        continue
                    if 0 <= cid < len(names):
                        name = names[cid]
                        counts[name] += 1
                        split_counts[split][name] += 1
                        areas[name].append(w * h)
                        bucket = "small" if w * h < 0.02 else ("medium" if w * h < 0.10 else "large")
                        size_counts[name][bucket] += 1

    image_counts = {}
    for split in splits:
        total = 0
        for folder in dirs[split]["images"]:
            if folder.exists():
                total += sum(1 for p in folder.iterdir() if p.is_file())
        image_counts[split] = total

    _DATASET.update(key=key, counts=counts, areas=areas, names=names,
                    splits=split_counts, sizes=size_counts, images=image_counts)
    return _DATASET


def dataset_balance_status(counts: dict[str, int]) -> dict:
    """Return simple imbalance stats for a per-class instance-count dict."""
    vals = [int(v) for v in counts.values()]
    if not vals or sum(vals) == 0:
        return {"balanced": False, "min": 0, "max": 0, "ratio": 0.0, "total": 0, "label": "no data"}
    total = sum(vals)
    mn, mx = min(vals), max(vals)
    ratio = (mn / mx) if mx else 0.0
    balanced = mn == mx
    label = "BALANCED" if balanced else "IMBALANCED"
    return {"balanced": balanced, "min": mn, "max": mx, "ratio": ratio, "total": total, "label": label}


def dataset_info_html(ds: dict) -> str:
    names = ds.get("names", [])
    counts = ds.get("counts", {})
    images = ds.get("images", {})
    total_inst = sum(counts.values())
    st = dataset_balance_status(counts)
    color = "#1a7f37" if st["balanced"] else "#b54708"
    badge = (
        f"<span style='color:{color};font-weight:700;'>{st['label']}</span>"
    )
    ratio_txt = f"{st['ratio']:.2f}" if st["max"] else "-"
    # per-class compact summary
    per_class = ", ".join(f"{n}: {counts.get(n, 0)}" for n in names) if names else "-"
    return (
        f"<b>Source:</b> <code>{html.escape(str(ACTIVE_DATA_YAML.parent))}</code>"
        f"<br><b>Images:</b> train {images.get('train', 0)} &nbsp;|&nbsp; "
        f"valid {images.get('valid', 0)} &nbsp;|&nbsp; test {images.get('test', 0)} "
        f"&nbsp;&nbsp; <b>Instances:</b> {total_inst} across {len(names)} classes"
        f"<br><b>Status:</b> {badge}"
        f" &nbsp;|&nbsp; <b>Min/Max:</b> {st['min']}/{st['max']}"
        f" &nbsp;|&nbsp; <b>Balance ratio:</b> {ratio_txt} (1.00 = seimbang)"
        f"<br><b>Per class:</b> {html.escape(per_class)}"
    )


# ============================================================
# PREPROCESSING (applied before inference in the Model Test tab)
# ============================================================
PREPROCESS_OPTIONS = [
    ("grayscale", "Grayscale (luma)"),
    ("clahe", "CLAHE (adaptive contrast)"),
    ("hist_eq", "Histogram equalization"),
    ("gamma", "Gamma correction"),
    ("brightness", "Brightness / contrast"),
    ("gaussian", "Gaussian blur (denoise)"),
    ("median", "Median blur (salt & pepper)"),
    ("bilateral", "Bilateral filter (edge-preserving)"),
    ("nlm", "Non-local means denoise"),
    ("sharpen", "Unsharp mask (sharpen)"),
]

PREPROCESS_PRESETS = {
    "none": ([], dict(gamma=1.0, brightness=0, contrast=1.0, kernel=5, amount=1.0)),
    "low_light": (["gamma", "clahe"],
                  dict(gamma=1.8, brightness=25, contrast=1.05, kernel=5, amount=1.0)),
    "low_contrast": (["clahe", "hist_eq"],
                     dict(gamma=1.0, brightness=0, contrast=1.15, kernel=5, amount=1.0)),
    "noisy": (["median", "bilateral"],
              dict(gamma=1.0, brightness=0, contrast=1.0, kernel=5, amount=1.0)),
    "blurred": (["sharpen"],
                dict(gamma=1.0, brightness=0, contrast=1.0, kernel=5, amount=1.2)),
    "shadow": (["gamma", "brightness"],
               dict(gamma=1.5, brightness=18, contrast=1.1, kernel=5, amount=1.0)),
}

PREPROCESS_PRESET_OPTIONS = [
    ("none", "None (raw image)"),
    ("low_light", "Low light / dark photo"),
    ("low_contrast", "Low contrast / hazy"),
    ("noisy", "Noisy / grainy"),
    ("blurred", "Blurred / soft focus"),
    ("shadow", "Strong shadows"),
    ("custom", "Custom (pick steps below)"),
]


def pct(value, digits: int = 1) -> str:
    """Format a 0..1 ratio as a percentage string."""
    if value is None:
        return "-"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "-"


def b64_image(bgr) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def apply_preprocessing(img, options, gamma: float = 1.0, brightness: float = 0,
                        contrast: float = 1.0, kernel: int = 5,
                        amount: float = 1.0):
    """Apply the selected preprocessing steps in a fixed, readable order.

    Returns (processed_bgr, elapsed_ms).
    """
    started = time.perf_counter()
    out = img.copy()
    options = set(options or [])
    kernel = max(3, int(kernel))
    if kernel % 2 == 0:
        kernel += 1

    if "grayscale" in options:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if "clahe" in options:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_chan)
        out = cv2.cvtColor(cv2.merge([l_chan, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    if "hist_eq" in options:
        ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        y_chan, cr, cb = cv2.split(ycrcb)
        y_chan = cv2.equalizeHist(y_chan)
        out = cv2.cvtColor(cv2.merge([y_chan, cr, cb]), cv2.COLOR_YCrCb2BGR)

    if "gamma" in options and gamma > 0:
        inv = 1.0 / float(gamma)
        lut = np.array([((i / 255.0) ** inv) * 255 for i in range(256)],
                       dtype=np.uint8)
        out = cv2.LUT(out, lut)

    if "brightness" in options:
        out = cv2.convertScaleAbs(out, alpha=float(contrast), beta=float(brightness))

    if "gaussian" in options:
        out = cv2.GaussianBlur(out, (kernel, kernel), 0)

    if "median" in options:
        out = cv2.medianBlur(out, kernel)

    if "bilateral" in options:
        out = cv2.bilateralFilter(out, 7, 60, 60)

    if "nlm" in options:
        out = cv2.fastNlMeansDenoisingColored(out, None, 5, 5, 7, 21)

    if "sharpen" in options and amount > 0:
        blurred = cv2.GaussianBlur(out, (0, 0), 1.2)
        out = cv2.addWeighted(out, 1.0 + float(amount), blurred, -float(amount), 0)

    return out, (time.perf_counter() - started) * 1000.0


def selected_prep_options() -> list[str]:
    return [PREPROCESS_OPTIONS[i][0] for i in prep_opts.active
            if 0 <= i < len(PREPROCESS_OPTIONS)]


def prep_params() -> dict:
    return dict(gamma=float(prep_gamma.value), brightness=float(prep_bright.value),
                contrast=float(prep_contrast.value), kernel=int(prep_kernel.value),
                amount=float(prep_sharpen.value))


def latest_upload():
    files = list(UPLOAD_DIR.glob("upload_*"))
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def extract_result(result, names_map):
    """Turn one Ultralytics result into table rows, stats and per-class confs."""
    h, w = result.orig_shape
    rows = []
    counts = {}
    confs = {}
    sizes = {"small": 0, "medium": 0, "large": 0}
    for b in result.boxes:
        cid = int(b.cls[0])
        name = names_map[cid]
        c = float(b.conf[0])
        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
        area = (x2 - x1) * (y2 - y1) / (w * h)
        size = "small" if area < 0.02 else ("medium" if area < 0.10 else "large")
        sizes[size] += 1
        counts[name] = counts.get(name, 0) + 1
        confs.setdefault(name, []).append(c)
        rows.append({"class": name, "conf": c, "size": size, "area": area * 100,
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2})
    rows.sort(key=lambda r_: r_["conf"], reverse=True)
    stats = {
        "total": len(rows),
        "avg_conf": float(np.mean([r_["conf"] for r_ in rows])) if rows else 0.0,
        "counts": counts,
        "width": w,
        "height": h,
        **sizes,
    }
    return rows, stats, confs


# ============================================================
# TRAINING CALLBACKS
# ============================================================
def on_epoch_end(trainer):
    m = trainer.metrics or {}
    epoch = int(trainer.epoch) + 1

    LIVE["epochs"].append(epoch)
    LIVE["box"].append(find_metric(m, "box_loss"))
    LIVE["cls"].append(find_metric(m, "cls_loss"))
    l1 = find_metric(m, "l1_loss")
    if l1 is None:
        l1 = find_metric(m, "dfl_loss")
    LIVE["l1"].append(l1)
    LIVE["map50"].append(find_metric(m, "map50", exclude="95"))
    LIVE["map5095"].append(find_metric(m, "map50", "95"))
    LIVE["precision"].append(find_metric(m, "precision"))
    LIVE["recall"].append(find_metric(m, "recall"))

    maps = [v for v in LIVE["map50"] if v is not None]
    if maps:
        LIVE["best_map50"] = max(LIVE["best_map50"], maps[-1])

    parts = [f"Epoch {epoch:4d}"]
    if LIVE["map50"][-1] is not None:
        parts.append(f"mAP50 {LIVE['map50'][-1]:.3f}")
    if LIVE["map5095"][-1] is not None:
        parts.append(f"mAP50-95 {LIVE['map5095'][-1]:.3f}")
    log(" | ".join(parts))


def train_worker(cfg: dict):
    try:
        from ultralytics import YOLO
        model = YOLO(cfg["model"])
        model.add_callback("on_fit_epoch_end", on_epoch_end)

        log(f"Starting training: {cfg['model']} | {cfg['epochs']} epochs | "
            f"imgsz {cfg['imgsz']} | batch {cfg['batch']} | "
            f"cache {cfg['cache']} | amp {cfg['amp']}")
        log(f"Dataset: {cfg['data_yaml']}")

        model.train(
            data=str(cfg["data_yaml"]),
            task="detect",
            epochs=cfg["epochs"],
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            device=cfg["device"],
            workers=cfg["workers"],
            project=str(RUNS_DIR),
            name=cfg["name"],
            exist_ok=True,

            optimizer=cfg["optimizer"],
            lr0=cfg["lr0"],
            cos_lr=True,
            patience=cfg["patience"],
            seed=cfg["seed"],

            # GPU-oriented runtime: AMP on, no RAM caching, few workers
            amp=cfg["amp"],
            cache=cfg["cache"],

            degrees=cfg["degrees"],
            scale=cfg["scale"],
            fliplr=cfg["fliplr"],
            flipud=0.0,
            mosaic=cfg["mosaic"],
            mixup=cfg["mixup"],
            erasing=0.0,
            hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,

            save=True, save_period=10, plots=True, verbose=True,
        )
        log("Training completed. Best weights:")
        log(str(RUNS_DIR / cfg["name"] / "weights" / "best.pt"))
        HIST["dirty"] = True
        STATE["train_error"] = ""
    except Exception as exc:  # noqa: BLE001
        STATE["train_error"] = str(exc)
        log(f"ERROR during training: {exc}")
    finally:
        STATE["train_elapsed"] = (time.time() - STATE["train_started"]
                                  if STATE["train_started"] else 0.0)
        STATE["running"] = False
        STATE["job"] = ""
        STATE["train_done_v"] += 1


# ============================================================
# VALIDATION / TEST CALLBACKS
# ============================================================
def val_worker(run: str, split: str, imgsz: int, device: str,
               data_yaml: str | None = None):
    try:
        from ultralytics import YOLO
        weights = RUNS_DIR / run / "weights" / "best.pt"
        if not weights.exists():
            weights = RUNS_DIR / run / "weights" / "last.pt"
        if not weights.exists():
            log(f"No weights found for run '{run}'. Train first.")
            return

        data_path = Path(data_yaml) if data_yaml else ACTIVE_DATA_YAML
        log(f"Evaluating {weights.name} on split '{split}' ...")
        log(f"Dataset: {data_path}")
        model = YOLO(str(weights))
        metrics = model.val(
            data=str(data_path), split=split, imgsz=imgsz, device=device,
            project=str(RUNS_DIR / run), name=f"eval-{split}", exist_ok=True,
            plots=True, verbose=False,
        )

        box = metrics.box
        names = [model.names[i] for i in range(len(model.names))]
        ap = getattr(box, "all_ap", None)
        ap = np.asarray(ap) if ap is not None else None

        VAL["labels"]    = names
        VAL["precision"] = [float(v) for v in np.atleast_1d(box.p)]
        VAL["recall"]    = [float(v) for v in np.atleast_1d(box.r)]
        VAL["map50"]     = ap[:, 0].tolist() if ap is not None and ap.ndim == 2 else []
        VAL["map5095"]   = ap.mean(1).tolist() if ap is not None and ap.ndim == 2 else []
        VAL["split"]     = split

        cm = getattr(metrics.confusion_matrix, "matrix", None)
        if cm is not None:
            VAL["cm"] = np.asarray(cm).tolist()
            VAL["cm_labels"] = names + ["background"]

        VAL["summary"] = (
            f"<b>Overall ({split}):</b> Precision {pct(box.mp)} &nbsp;|&nbsp; "
            f"Recall {pct(box.mr)} &nbsp;|&nbsp; mAP@0.5 {pct(box.map50)} "
            f"&nbsp;|&nbsp; mAP@0.5:0.95 {pct(box.map)}")

        save_dir = Path(getattr(metrics, "save_dir", ""))
        images = {}
        for fname, key in [("confusion_matrix.png", "cm_png"),
                           ("confusion_matrix_normalized.png", "cm_norm_png"),
                           ("BoxPR_curve.png", "pr"),
                           ("BoxF1_curve.png", "f1"),
                           ("BoxP_curve.png", "p"),
                           ("BoxR_curve.png", "r"),
                           ("results.png", "results_png")]:
            uri = img_data_uri(save_dir / fname)
            if uri:
                images[key] = uri
        VAL["images"] = images
        VAL["version"] += 1

        log(f"Evaluation done: P {pct(box.mp)} | R {pct(box.mr)} | "
            f"mAP50 {pct(box.map50)} | mAP50-95 {pct(box.map)}")
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR during validation: {exc}")
        VAL["summary"] = f"<b style='color:#c0392b;'>Evaluation failed: {exc}</b>"
        VAL["version"] += 1
    finally:
        STATE["running"] = False
        STATE["job"] = ""


def training_result_rows(name: str):
    """Metrics and artifacts of a finished run, ready for a table."""
    info = run_row(name)
    run_dir = RUNS_DIR / name
    weights = run_dir / "weights" / "best.pt"
    elapsed = STATE.get("train_elapsed") or 0.0
    if elapsed >= 60:
        duration = f"{int(elapsed // 60)} min {int(elapsed % 60)} s"
    elif elapsed:
        duration = f"{elapsed:.0f} s"
    else:
        duration = "-"
    weights_size = f"{weights.stat().st_size / 1e6:.1f} MB" if weights.exists() else "-"

    if info:
        rows = [
            ("Status", "Completed"),
            ("Run name", name),
            ("Epochs finished", str(info["epochs"])),
            ("Best mAP@0.5", pct(info["best_map50"])),
            ("Best mAP@0.5:0.95", pct(info["best_map5095"])),
            ("Precision (last epoch)", pct(info["precision"])),
            ("Recall (last epoch)", pct(info["recall"])),
            ("Training duration", duration),
            ("Best weights", str(weights) if weights.exists() else "not found"),
            ("Weights size", weights_size),
        ]
    else:
        rows = [
            ("Status", "Completed (results.csv not found)"),
            ("Run name", name),
            ("Training duration", duration),
            ("Best weights", str(weights) if weights.exists() else "not found"),
            ("Weights size", weights_size),
        ]
    return rows


# ============================================================
# INFERENCE CALLBACKS
# ============================================================
def decode_upload(value: str, filename: str) -> Path:
    raw = value.split(",", 1)[1] if "," in value else value
    data = base64.b64decode(raw)
    suffix = Path(filename or "upload.jpg").suffix or ".jpg"
    path = UPLOAD_DIR / f"upload_{int(time.time() * 1000)}{suffix}"
    path.write_bytes(data)
    return path


def build_suggestions(stats, det_rows):
    """Compare detections with the dataset composition and suggest fixes."""
    ds = dataset_stats()
    names, ds_counts = ds["names"], ds["counts"]
    total_ds = sum(ds_counts.values()) or 1
    det_counts = stats.get("counts", {})
    total_det = sum(det_counts.values())
    tips = []

    if stats.get("total", 0) == 0:
        tips.append("No objects detected. Try a lower confidence threshold, or add images "
                    "similar to this one to the dataset.")
        return tips

    avg_conf = stats.get("avg_conf", 0.0)
    if avg_conf < 0.5:
        tips.append(f"Average confidence is low ({avg_conf:.2f}). The model is unsure; add "
                    "more variation (lighting, angle, background) for the detected classes.")
    low_conf = sum(1 for r in det_rows if r["conf"] < 0.4)
    if low_conf / max(1, len(det_rows)) > 0.4:
        tips.append(f"{low_conf} of {len(det_rows)} detections have confidence < 0.40; "
                    "consider more training data or stronger augmentation.")

    small = stats.get("small", 0)
    if small / max(1, stats["total"]) > 0.35:
        tips.append(f"{small} detections are small (<2% of the image area). Use a larger "
                    "imgsz (960/1280) or add images of small/distant objects.")

    # classes missing from detections
    missing = [n for n in names if n not in det_counts]
    if missing:
        tips.append("Classes not detected in this image: " + ", ".join(missing) +
                    ". If they should be present, check dataset balance and the confidence threshold.")

    # dataset imbalance / sparse classes
    for n in names:
        c = ds_counts.get(n, 0)
        if c < 150:
            tips.append(f"Class '{n}' has only {c} instances in the dataset (total {total_ds}). "
                        "Add more data or class-specific augmentation.")
        share_ds = c / total_ds
        share_det = det_counts.get(n, 0) / total_det if total_det else 0
        if total_det >= 5 and abs(share_det - share_ds) > 0.30:
            tips.append(f"Detected share of '{n}' ({share_det:.0%}) differs a lot from its "
                        f"dataset share ({share_ds:.0%}); possible class bias or look-alike objects.")

    # small-object share in dataset per class
    for n in names:
        areas = ds["areas"].get(n, [])
        if areas:
            small_share = sum(1 for a in areas if a < 0.02) / len(areas)
            if small_share > 0.4:
                tips.append(f"{small_share:.0%} of '{n}' boxes in the dataset are small; "
                            "enable STAL or raise imgsz during training.")

    if stats.get("width", 0) and min(stats["width"], stats["height"]) < 480:
        tips.append("Uploaded image resolution is low; small details may be lost. "
                    "Use images of at least 640 px.")

    if not tips:
        tips.append("Detections look reasonable compared with the dataset composition. "
                    "No specific recommendation.")
    return tips


def compare_rows(classes, baseline, stats, rows):
    """Per-class table comparing raw vs preprocessed detections (percentages)."""
    base_counts = baseline["stats"].get("counts", {})
    base_confs, proc_confs = {}, {}
    for r in baseline["rows"]:
        base_confs.setdefault(r["class"], []).append(r["conf"])
    for r in rows:
        proc_confs.setdefault(r["class"], []).append(r["conf"])

    out = {k: [] for k in ("cls", "base_n", "base_conf", "proc_n",
                           "proc_conf", "d_conf", "d_n")}

    def add(name, base_n, base_conf, proc_n, proc_conf):
        out["cls"].append(name)
        out["base_n"].append(base_n)
        out["proc_n"].append(proc_n)
        out["base_conf"].append(pct(base_conf) if base_conf is not None else "-")
        out["proc_conf"].append(pct(proc_conf) if proc_conf is not None else "-")
        if base_conf is not None and proc_conf is not None:
            out["d_conf"].append(f"{(proc_conf - base_conf) * 100:+.1f} pp")
        else:
            out["d_conf"].append("-")
        out["d_n"].append(f"{proc_n - base_n:+d}")

    for c in classes:
        add(c, base_counts.get(c, 0),
            float(np.mean(base_confs[c])) if c in base_confs else None,
            stats["counts"].get(c, 0),
            float(np.mean(proc_confs[c])) if c in proc_confs else None)

    all_base = [v for vals in base_confs.values() for v in vals]
    all_proc = [v for vals in proc_confs.values() for v in vals]
    add("TOTAL", sum(base_counts.values()),
        float(np.mean(all_base)) if all_base else None,
        sum(stats["counts"].values()),
        float(np.mean(all_proc)) if all_proc else None)
    return out


def infer_worker(image_path: Path, run: str, device: str, imgsz: int,
                 conf: float, iou: float, prep_options=None, prep_args=None):
    try:
        from ultralytics import YOLO
        weights = RUNS_DIR / run / "weights" / "best.pt"
        if not weights.exists():
            weights = RUNS_DIR / run / "weights" / "last.pt"
        if not weights.exists():
            log(f"No weights found for run '{run}'.")
            return

        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Could not read image {image_path.name}")

        model = YOLO(str(weights))
        prep_options = list(prep_options or [])
        prep_args = dict(prep_args or {})
        if prep_options:
            processed, prep_ms = apply_preprocessing(frame, prep_options, **prep_args)
        else:
            processed, prep_ms = frame, 0.0

        def predict(img):
            return model.predict(source=img, imgsz=imgsz, conf=conf, iou=iou,
                                 device=device, verbose=False)[0]

        baseline = None
        if prep_options:
            base_rows, base_stats, _ = extract_result(predict(frame), model.names)
            baseline = {"rows": base_rows, "stats": base_stats}

        started = time.perf_counter()
        r = predict(processed)
        infer_ms = (time.perf_counter() - started) * 1000.0

        rows, stats, confs = extract_result(r, model.names)
        classes = sorted(set(model.names.values()))

        INFER.update(
            image=b64_image(r.plot()),
            preview={"orig": b64_image(frame), "proc": b64_image(processed),
                     "prep_ms": prep_ms, "options": prep_options},
            rows=rows,
            stats=stats,
            baseline=baseline,
            det_counts=stats["counts"],
            avg_conf={k: float(np.mean(v)) for k, v in confs.items()},
            ds_counts=dataset_stats()["counts"],
            classes=classes,
            time_ms=infer_ms,
            prep_ms=prep_ms,
            preprocessed=bool(prep_options),
            suggestions=build_suggestions(stats, rows),
        )
        INFER["version"] += 1
        extra = f" (preprocessing: {prep_ms:.0f} ms)" if prep_options else ""
        log(f"Inference on {image_path.name}: {len(rows)} object(s) detected"
            f" in {infer_ms:.0f} ms{extra}.")
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR during inference: {exc}")
        INFER["suggestions"] = [f"Inference failed: {exc}"]
        INFER["version"] += 1
    finally:
        STATE["inferring"] = False


# ============================================================
# FIGURES
# ============================================================
ds_loss    = ColumnDataSource(dict(epoch=[], box=[], cls=[], l1=[]))
ds_metrics = ColumnDataSource(dict(epoch=[], map50=[], map5095=[], precision=[], recall=[]))
ds_values  = ColumnDataSource(dict(labels=[], map50=[], map5095=[]))

loss_fig = figure(title="Training Losses", x_axis_label="Epoch", y_axis_label="Loss",
                  height=320, tools=TOOLS, sizing_mode="stretch_width")
for field, label, color in [("box", "box_loss", "#1f77b4"),
                            ("cls", "cls_loss", "#ff7f0e"),
                            ("l1", "l1_loss (box reg.)", "#2ca02c")]:
    loss_fig.line(x="epoch", y=field, source=ds_loss, legend_label=label,
                  color=color, line_width=2)
loss_fig.legend.location = "top_right"
loss_fig.legend.click_policy = "hide"

metrics_fig = figure(title="Detection Metrics", x_axis_label="Epoch", y_axis_label="Score",
                     height=320, y_range=(-0.05, 1.05), tools=TOOLS,
                     sizing_mode="stretch_width")
for field, label, color in [("map50", "mAP@0.5", "#e74c3c"),
                            ("map5095", "mAP@0.5:0.95", "#9b59b6"),
                            ("precision", "Precision", "#2980b9"),
                            ("recall", "Recall", "#27ae60")]:
    metrics_fig.line(x="epoch", y=field, source=ds_metrics, legend_label=label,
                     color=color, line_width=2)
metrics_fig.legend.location = "bottom_right"
metrics_fig.legend.click_policy = "hide"

_CLASSES = class_names()
_PLACEHOLDER = ["(no data)"]

bar_fig = figure(title="Per-class mAP (evaluation)", x_axis_label="Class",
                 y_axis_label="Score", height=320, y_range=(-0.05, 1.15),
                 tools=TOOLS, x_range=FactorRange(factors=_CLASSES or _PLACEHOLDER),
                 sizing_mode="stretch_width")
bar_fig.vbar(x=dodge("labels", -0.15, range=bar_fig.x_range), top="map50",
             width=0.28, source=ds_values, color="#e74c3c", legend_label="mAP@0.5")
bar_fig.vbar(x=dodge("labels", 0.15, range=bar_fig.x_range), top="map5095",
             width=0.28, source=ds_values, color="#9b59b6", legend_label="mAP@0.5:0.95")
bar_fig.legend.location = "top_right"

# confusion matrix heatmap
cm_mapper = LinearColorMapper(palette=Viridis256, low=0, high=1)
ds_cm = ColumnDataSource(dict(x=[], y=[], count=[], pred=[], actual=[]))
_CM_LABELS = (_CLASSES + ["background"]) if _CLASSES else _PLACEHOLDER
cm_fig = figure(title="Confusion Matrix (counts)", x_axis_label="Predicted",
                y_axis_label="Actual", height=360, tools=TOOLS,
                x_range=FactorRange(factors=_CM_LABELS),
                y_range=FactorRange(factors=list(reversed(_CM_LABELS))),
                tooltips=[("actual", "@actual"), ("predicted", "@pred"),
                          ("count", "@count")],
                sizing_mode="stretch_width")
cm_fig.rect(x="x", y="y", width=1, height=1, source=ds_cm, line_color="white",
            fill_color={"field": "count", "transform": cm_mapper})

# history comparison figures
cmp_map50 = figure(title="mAP@0.5 comparison", x_axis_label="Epoch", y_axis_label="mAP@0.5",
                   height=300, tools=TOOLS, sizing_mode="stretch_width")
cmp_map5095 = figure(title="mAP@0.5:0.95 comparison", x_axis_label="Epoch",
                     y_axis_label="mAP@0.5:0.95", height=300, tools=TOOLS,
                     sizing_mode="stretch_width")
cmp_bar_src = ColumnDataSource(dict(run=[], best=[]))
cmp_bar = figure(title="Best mAP@0.5 per run", x_axis_label="Run", y_axis_label="Best mAP@0.5",
                 height=300, tools=TOOLS,
                 x_range=FactorRange(factors=list_runs() or _PLACEHOLDER),
                 sizing_mode="stretch_width")
cmp_bar.vbar(x="run", top="best", width=0.6, source=cmp_bar_src, color="#2980b9")

# invisible seed points so empty comparison figures still have valid ranges
_ds_seed = ColumnDataSource(dict(x=[0, 1], y=[0, 1]))
for _fig in (cmp_map50, cmp_map5095):
    _fig.scatter(x="x", y="y", source=_ds_seed, size=1, alpha=0)

# ============================================================
# TRAINING TAB WIDGETS
# ============================================================
def header(text: str) -> Div:
    return Div(text=f"<h3 style='margin:4px 0;color:#2c3e50;'>{text}</h3>")


model_select = Select(title="Model size (YOLO26)", value="yolo26n.pt",
                      sizing_mode="stretch_width",
                      options=[("yolo26n.pt", "yolo26n - nano (fastest)"),
                               ("yolo26s.pt", "yolo26s - small"),
                               ("yolo26m.pt", "yolo26m - medium"),
                               ("yolo26l.pt", "yolo26l - large"),
                               ("yolo26x.pt", "yolo26x - xlarge (most accurate)")])
auto_name    = Checkbox(label="Auto-name run as <model>-<epochs>ep", active=True,
                        sizing_mode="stretch_width")
run_name     = TextInput(title="Run name", value=DEFAULT_RUN,
                         sizing_mode="stretch_width")
device_sel   = Select(title="Device", value="0", sizing_mode="stretch_width",
                      options=[("0", "GPU 0"), ("cpu", "CPU")])
workers_sp   = Spinner(title="Data loader workers", low=0, high=16, step=1, value=2,
                       sizing_mode="stretch_width")
seed_sp      = Spinner(title="Seed", low=0, step=1, value=42,
                       sizing_mode="stretch_width")
cache_sel    = Select(title="Dataset cache", value="none", sizing_mode="stretch_width",
                      options=[("none", "None (lowest RAM, GPU-bound)"),
                               ("disk", "Disk cache"),
                               ("ram", "RAM cache (fast, high RAM)")])
amp_cb       = Checkbox(label="AMP (mixed precision, recommended)", active=True,
                        sizing_mode="stretch_width")

epochs_sl    = Slider(title="Epochs", start=10, end=500, step=5, value=100,
                      sizing_mode="stretch_width")
imgsz_sl     = Slider(title="Image size (px)", start=320, end=1280, step=32, value=640,
                      sizing_mode="stretch_width")
batch_sl     = Slider(title="Batch size", start=1, end=64, step=1, value=16,
                      sizing_mode="stretch_width")
patience_sl  = Slider(title="Early stopping patience", start=0, end=100, step=1, value=30,
                      sizing_mode="stretch_width")

optimizer_sel = Select(title="Optimizer", value="auto", sizing_mode="stretch_width",
                       options=["auto", "SGD", "Adam", "AdamW", "Adamax", "NAdam",
                                "RAdam", "RMSProp"])
lr0_sp       = Spinner(title="Initial learning rate (lr0)", low=0.0, high=0.1,
                       step=0.001, value=0.01, sizing_mode="stretch_width")

degrees_sl   = Slider(title="Augmentation: rotation (deg)", start=0, end=45, step=1,
                      value=10, sizing_mode="stretch_width")
scale_sl     = Slider(title="Augmentation: scale +-", start=0, end=1, step=0.05,
                      value=0.5, sizing_mode="stretch_width")
fliplr_sl    = Slider(title="Augmentation: horizontal flip (prob.)", start=0, end=1,
                      step=0.05, value=0.5, sizing_mode="stretch_width")
mosaic_sl    = Slider(title="Mosaic (prob.)", start=0, end=1, step=0.05, value=1.0,
                      sizing_mode="stretch_width")
mixup_sl     = Slider(title="MixUp (prob.)", start=0, end=1, step=0.05, value=0.0,
                      sizing_mode="stretch_width")

dataset_input = AutocompleteInput(
    title="Dataset folder (berisi data.yaml)",
    value=str(DATA_YAML.parent),
    completions=discover_datasets(),
    restrict=False,
    min_characters=0,
    placeholder="pilih folder atau ketik path, mis. dataset_balanced",
    sizing_mode="stretch_width")
dataset_scan_btn = Button(label="Scan & cek dataset", button_type="default",
                          sizing_mode="stretch_width")
dataset_note = Div(text="", sizing_mode="stretch_width")
try:
    dataset_note.text = dataset_info_html(dataset_stats())
except Exception:
    dataset_note.text = ""

start_btn    = Button(label="Start training", button_type="danger",
                      sizing_mode="stretch_width")
gpu_preset   = Button(label="Apply GPU-bound preset", button_type="default",
                      sizing_mode="stretch_width")
status_div   = Div(text="", sizing_mode="stretch_width")
log_div      = Div(text=render_log(), height=430, sizing_mode="stretch_width",
                   styles={"overflow-y": "auto", "background": "#0b1220",
                           "color": "#bbf7d0", "padding": "12px",
                           "border-radius": "12px", "font-family": "Consolas, monospace"})

TRAIN_CONTROLS = [model_select, auto_name, run_name, device_sel, workers_sp,
                  seed_sp, cache_sel, amp_cb, epochs_sl, imgsz_sl, batch_sl,
                  patience_sl, optimizer_sel, lr0_sp, degrees_sl, scale_sl,
                  fliplr_sl, mosaic_sl, mixup_sl, dataset_input, dataset_scan_btn,
                  start_btn, gpu_preset]


# ============================================================
# RESULTS TAB WIDGETS
# ============================================================
run_select    = Select(title="Run", value=DEFAULT_RUN, sizing_mode="stretch_width",
                       options=[DEFAULT_RUN])
split_sel     = Select(title="Split", value="val", sizing_mode="stretch_width",
                       options=[("val", "valid"), ("test", "test")])
eval_btn      = Button(label="Run evaluation", button_type="success",
                       sizing_mode="stretch_width")
load_btn      = Button(label="Load results.csv", button_type="primary",
                       sizing_mode="stretch_width")
kpi_src = ColumnDataSource(dict(metric=[], value=[]))
kpi_table = DataTable(source=kpi_src, height=250, reorderable=False, index_position=None,
                      sizing_mode="stretch_width",
                      columns=[TableColumn(field="metric", title="Metric", width=170),
                               TableColumn(field="value", title="Value", width=190)])
val_summary   = Div(text="", sizing_mode="stretch_width")

cls_src = ColumnDataSource(dict(cls=[], precision=[], recall=[], map50=[], map5095=[]))
cls_table = DataTable(source=cls_src, height=260, reorderable=False, index_position=None,
                      sizing_mode="stretch_width",
                      columns=[TableColumn(field="cls", title="Class", width=80),
                               TableColumn(field="precision", title="Prec.", width=70),
                               TableColumn(field="recall", title="Recall", width=70),
                               TableColumn(field="map50", title="mAP50", width=70),
                               TableColumn(field="map5095", title="mAP50-95", width=85)])

img_cm      = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")
img_cm_norm = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")
img_pr      = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")
img_f1      = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")


# ============================================================
# MODEL TEST TAB WIDGETS
# ============================================================
infer_run   = Select(title="Model / run", value=DEFAULT_RUN, sizing_mode="stretch_width",
                     options=[DEFAULT_RUN])
infer_dev   = Select(title="Device", value="0", sizing_mode="stretch_width",
                     options=[("0", "GPU 0"), ("cpu", "CPU")])
infer_imgsz = Slider(title="Image size", start=320, end=1280, step=32, value=640,
                     sizing_mode="stretch_width")
infer_conf  = Slider(title="Confidence threshold", start=0.05, end=0.9, step=0.05,
                     value=0.25, sizing_mode="stretch_width")
infer_iou   = Slider(title="NMS IoU threshold", start=0.1, end=0.9, step=0.05,
                     value=0.45, sizing_mode="stretch_width")
upload      = FileInput(accept="image/*", sizing_mode="stretch_width")
infer_btn   = Button(label="Run detection", button_type="success",
                     sizing_mode="stretch_width")
preview_btn = Button(label="Preview preprocessing", button_type="default",
                     sizing_mode="stretch_width")

infer_img   = Div(text="<i>Upload an image, then click Run detection.</i>",
                  sizing_mode="stretch_width")
infer_note  = Div(text="", sizing_mode="stretch_width")
infer_tips  = Div(text="", sizing_mode="stretch_width")

# Run summary as a table (not free text), values converted to percentages.
sum_src = ColumnDataSource(dict(metric=[], value=[]))
sum_table = DataTable(source=sum_src, height=300, reorderable=False, index_position=None,
                      sizing_mode="stretch_width",
                      columns=[TableColumn(field="metric", title="Metric", width=170),
                               TableColumn(field="value", title="Value", width=190)])

# Preprocessing controls: a visible list of every step that can be selected.
prep_preset   = Select(title="Preset", value="none", sizing_mode="stretch_width",
                       options=PREPROCESS_PRESET_OPTIONS)
prep_opts     = CheckboxGroup(labels=[label for _, label in PREPROCESS_OPTIONS],
                              active=[], sizing_mode="stretch_width")
prep_gamma    = Slider(title="Gamma (for gamma step)", start=0.4, end=2.5, step=0.1,
                       value=1.0, sizing_mode="stretch_width")
prep_bright   = Slider(title="Brightness (for brightness step)", start=-60, end=60,
                       step=5, value=0, sizing_mode="stretch_width")
prep_contrast = Slider(title="Contrast (for brightness step)", start=0.5, end=2.0,
                       step=0.05, value=1.0, sizing_mode="stretch_width")
prep_kernel   = Spinner(title="Kernel (odd, blur/median)", low=3, high=15, step=2,
                        value=5, sizing_mode="stretch_width")
prep_sharpen  = Slider(title="Sharpen amount", start=0.0, end=2.0, step=0.1,
                       value=1.0, sizing_mode="stretch_width")
prep_preview  = Div(text="<i>Choose preprocessing steps and click "
                         "<b>Preview preprocessing</b>.</i>",
                    sizing_mode="stretch_width")

det_src = ColumnDataSource(dict(cls=[], conf=[], size=[], area=[], x1=[], y1=[], x2=[], y2=[]))
det_table = DataTable(source=det_src, height=260, sizing_mode="stretch_width", reorderable=False, index_position=None,
                      columns=[TableColumn(field="cls", title="Class"),
                               TableColumn(field="conf", title="Conf", width=80),
                               TableColumn(field="size", title="Size", width=80),
                               TableColumn(field="area", title="Area %", width=80),
                               TableColumn(field="x1", title="x1", width=70),
                               TableColumn(field="y1", title="y1", width=70),
                               TableColumn(field="x2", title="x2", width=70),
                               TableColumn(field="y2", title="y2", width=70)])

# Baseline (raw) vs preprocessed comparison
prep_src = ColumnDataSource(dict(cls=[], base_n=[], base_conf=[], proc_n=[],
                                 proc_conf=[], d_conf=[], d_n=[]))
prep_table = DataTable(source=prep_src, height=240, sizing_mode="stretch_width",
                       reorderable=False, index_position=None,
                       columns=[TableColumn(field="cls", title="Class", width=90),
                                TableColumn(field="base_n", title="Raw count", width=80),
                                TableColumn(field="base_conf", title="Raw conf", width=80),
                                TableColumn(field="proc_n", title="Prep count", width=80),
                                TableColumn(field="proc_conf", title="Prep conf", width=80),
                                TableColumn(field="d_conf", title="Δ conf", width=80),
                                TableColumn(field="d_n", title="Δ count", width=80)])

cmp_src = ColumnDataSource(dict(cls=[], dataset=[], ds_share=[], detected=[],
                                det_share=[], avg_conf=[]))
cmp_table = DataTable(source=cmp_src, height=240, reorderable=False, index_position=None,
                      sizing_mode="stretch_width",
                      columns=[TableColumn(field="cls", title="Class"),
                               TableColumn(field="dataset", title="Dataset", width=80),
                               TableColumn(field="ds_share", title="Share", width=80),
                               TableColumn(field="detected", title="Detected", width=80),
                               TableColumn(field="det_share", title="Share", width=80),
                               TableColumn(field="avg_conf", title="Avg conf", width=90)])


# ============================================================
# HISTORY TAB WIDGETS
# ============================================================
hist_select = MultiSelect(title="Runs to compare", size=8, sizing_mode="stretch_width",
                          options=list_runs() or [DEFAULT_RUN], value=[])
hist_refresh = Button(label="Refresh runs", button_type="default",
                      sizing_mode="stretch_width")
hist_compare = Button(label="Compare selected", button_type="primary",
                      sizing_mode="stretch_width")

hist_src = ColumnDataSource(dict(run=[], epochs=[], best_map50=[], best_map5095=[],
                                 precision=[], recall=[], train_min=[]))
hist_table = DataTable(source=hist_src, height=260, sizing_mode="stretch_width", reorderable=False, index_position=None,
                       columns=[TableColumn(field="run", title="Run", width=150),
                                TableColumn(field="epochs", title="Epochs", width=55),
                                TableColumn(field="best_map50", title="Best mAP@0.5", width=90),
                                TableColumn(field="best_map5095", title="Best mAP@0.5:0.95", width=105),
                                TableColumn(field="precision", title="Precision", width=75),
                                TableColumn(field="recall", title="Recall", width=65),
                                TableColumn(field="train_min", title="Train (min)", width=75)])

ds_src = ColumnDataSource(dict(cls=[], train=[], valid=[], test=[], total=[],
                               share=[], small_pct=[], avg_area=[]))


def _ds_columns():
    return [TableColumn(field="cls", title="Class", width=80),
            TableColumn(field="train", title="Train", width=60),
            TableColumn(field="valid", title="Valid", width=60),
            TableColumn(field="test", title="Test", width=60),
            TableColumn(field="total", title="Total", width=60),
            TableColumn(field="share", title="Share", width=65),
            TableColumn(field="small_pct", title="Small boxes", width=95),
            TableColumn(field="avg_area", title="Avg box area", width=100)]


ds_info = Div(text="<i>No dataset labels found.</i>", sizing_mode="stretch_width")
ds_info_mt = Div(text="<i>No dataset labels found.</i>", sizing_mode="stretch_width")
ds_info_results = Div(text="<i>No dataset labels found.</i>", sizing_mode="stretch_width")
ds_table = DataTable(source=ds_src, height=260, sizing_mode="stretch_width",
                     reorderable=False, index_position=None, columns=_ds_columns())
ds_table_mt = DataTable(source=ds_src, height=260, sizing_mode="stretch_width",
                        reorderable=False, index_position=None, columns=_ds_columns())
ds_table_results = DataTable(source=ds_src, height=260, sizing_mode="stretch_width",
                             reorderable=False, index_position=None, columns=_ds_columns())


# ============================================================
# ROADMAP TAB (documentation checklist)
# ============================================================
# Every item has an id (used for saved progress), a title (checkbox label)
# and a hint (what to write down or screenshot).
ROADMAP = [
    {
        "phase": "1. Environment & reproducibility",
        "goal": "Anyone must be able to rebuild the same working setup.",
        "items": [
            ("env_stack", "Toolchain versions",
             "Python, PyTorch + CUDA build, torchvision, Ultralytics, Bokeh, pandas, "
             "OpenCV. Note that PyTorch is installed globally, not in .venv."),
            ("env_gpu", "GPU and driver",
             "GPU model, VRAM, driver/CUDA version, and observed VRAM during training "
             "(about 1.3 GB for batch 8-16 on the RTX 4050)."),
            ("env_install", "Install commands",
             "Exact pip commands for the CUDA build of torch and the extras; keep "
             "requirements.txt aligned with the versions you actually used."),
            ("env_run", "How to run",
             "Commands for main.py and `python -m bokeh serve dashboard.py --show`, "
             "plus the dashboard URL and the port."),
        ],
    },
    {
        "phase": "2. Dataset",
        "goal": "The data section is what reviewers check first.",
        "items": [
            ("ds_classes", "Class definitions",
             "crack, hole, leak, mold: one line each on what counts as that defect and "
             "what is explicitly excluded."),
            ("ds_counts", "Composition per split",
             "Images and instances per class for train/valid/test; the History tab shows "
             "the current instance counts and shares."),
            ("ds_conversion", "Label conversion",
             "Why polygon labels were converted to boxes (fix_labels.py), how many files "
             "changed, and where the backups are kept."),
            ("ds_split", "Split policy",
             "How train/valid/test were chosen (random seed or grouped by house/room) and "
             "whether one location can appear in more than one split."),
            ("ds_balance", "Imbalance and small objects",
             "Sparse classes, box-area distribution and classes dominated by small boxes; "
             "use the dataset table in the History tab."),
            ("ds_path", "data.yaml path",
             "Ultralytics resolves `path:` against the process CWD, so the absolute path is "
             "required; moving the project means updating data.yaml."),
        ],
    },
    {
        "phase": "3. Training",
        "goal": "The setup must be repeatable and the GPU usage explained.",
        "items": [
            ("tr_model", "Model choice",
             "YOLO26n and the speed/accuracy trade-off; copy parameters and GFLOPs from "
             "the training log summary."),
            ("tr_hyper", "Hyperparameter table",
             "epochs, imgsz, batch, optimizer (auto -> AdamW), lr0, cosine LR, patience, "
             "seed, close_mosaic."),
            ("tr_aug", "Augmentation",
             "degrees, scale, fliplr, mosaic, mixup, HSV; state which augmentations were "
             "disabled and why (e.g. flipud for cracks)."),
            ("tr_gpu", "GPU-bound runtime",
             "AMP on, cache off, workers 2, batch 16: why this keeps RAM low while the GPU "
             "stays busy, with measured utilization/VRAM."),
            ("tr_runs", "Training runs",
             "One row per run: name, epochs, batch, imgsz, duration, best epoch, hardware, "
             "and any interruption or resume."),
            ("tr_artifacts", "Training artifacts",
             "results.csv, args.yaml, weights/best.pt, results.png and batch previews: where "
             "they live inside runs/detect/<run>."),
        ],
    },
    {
        "phase": "4. Evaluation",
        "goal": "Report quality from several angles, not a single number.",
        "items": [
            ("ev_overall", "Overall metrics",
             "mAP@0.5, mAP@0.5:0.95, precision and recall on the validation split; the "
             "Results tab loads the latest run automatically."),
            ("ev_perclass", "Per-class metrics",
             "mAP per class from the per-class table; call out the weakest class and the "
             "likely cause (few instances, small boxes, look-alike defects)."),
            ("ev_cm", "Confusion matrix",
             "Raw and normalized matrix, the most frequent confusions (e.g. crack vs leak) "
             "and background false positives."),
            ("ev_curves", "PR and F1 curves",
             "Where the operating point sits and which confidence threshold you would ship."),
            ("ev_test", "Test-set results",
             "Run evaluation with split=test and report it separately from validation; do "
             "not tune on test."),
            ("ev_errors", "Error analysis",
             "A few examples of missed detections, false positives and duplicates, each with "
             "a one-line explanation."),
        ],
    },
    {
        "phase": "5. Run comparison",
        "goal": "Show that the chosen epoch budget is justified.",
        "items": [
            ("cmp_table", "25 vs 50 vs 100 epochs",
             "Best mAP per run, epochs actually run (early stopping may stop sooner), "
             "wall-clock time and GPU memory."),
            ("cmp_curves", "Curve overlays",
             "Screenshot of the History & Compare overlays; state whether the gains are still "
             "meaningful or flattening."),
            ("cmp_decision", "Final model decision",
             "Which run you keep and why (accuracy vs compute), plus the exact weights path."),
        ],
    },
    {
        "phase": "6. Inference & packaging",
        "goal": "Prove the model works outside the training loop.",
        "items": [
            ("inf_protocol", "Inference protocol",
             "Upload flow, imgsz, default confidence/IoU, and what each detection table "
             "column means."),
            ("inf_feedback", "Dataset feedback loop",
             "How the Model Test tab derives suggestions (class share, small boxes, low "
             "confidence) with one worked example."),
            ("inf_limits", "Known limitations",
             "Failure cases seen in uploads: lighting, occlusion, distance, and defect types "
             "that are missing from the dataset."),
            ("inf_export", "Export and speed",
             "ONNX/TensorRT export command, model size and latency on this GPU (about "
             "12.6 ms per image for yolo26n at 640)."),
            ("inf_deliverables", "Deliverables",
             "best.pt, README, requirements.txt, dashboard.py and this checklist, packaged "
             "in one folder."),
        ],
    },
    {
        "phase": "7. Report & presentation",
        "goal": "Turn the results into a story with figures and tables.",
        "items": [
            ("rep_story", "Report structure",
             "Problem, dataset, method, experiments, results, comparison, limitations, "
             "conclusion."),
            ("rep_figures", "Figure list",
             "Dataset samples, label preview, loss/metric curves, confusion matrices, "
             "comparison charts, dashboard screenshots."),
            ("rep_tables", "Table list",
             "Dataset composition, hyperparameters, per-class metrics, 25/50/100 comparison."),
            ("rep_conclusion", "Conclusion and future work",
             "What works, what does not, and next steps (more data for sparse classes, larger "
             "imgsz, STAL for small objects)."),
        ],
    },
]


def load_roadmap_state() -> dict:
    try:
        data = json.loads(ROADMAP_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


ROADMAP_STATE = load_roadmap_state()
_roadmap_groups = {}   # phase title -> CheckboxGroup
_roadmap_ids = {}      # phase title -> [item id]

for _phase in ROADMAP:
    _ids = [item[0] for item in _phase["items"]]
    _labels = [item[1] for item in _phase["items"]]
    _active = [i for i, iid in enumerate(_ids) if ROADMAP_STATE.get(iid)]
    _cb = CheckboxGroup(labels=_labels, active=_active, sizing_mode="stretch_width")
    _roadmap_groups[_phase["phase"]] = _cb
    _roadmap_ids[_phase["phase"]] = _ids

roadmap_progress = Div(sizing_mode="stretch_width")
roadmap_snapshot = Div(sizing_mode="stretch_width")
roadmap_reset = Button(label="Reset checklist", button_type="warning",
                       sizing_mode="stretch_width")
roadmap_export = Button(label="Export checklist (.md)", button_type="primary",
                        sizing_mode="stretch_width")
roadmap_refresh = Button(label="Refresh snapshot", button_type="default",
                         sizing_mode="stretch_width")


def roadmap_done_ids() -> dict:
    done = {}
    for phase, group in _roadmap_groups.items():
        ids = _roadmap_ids[phase]
        for index in group.active:
            if 0 <= index < len(ids):
                done[ids[index]] = True
    return done


def save_roadmap_state():
    try:
        ROADMAP_FILE.write_text(json.dumps(roadmap_done_ids(), indent=2),
                                encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        log(f"WARNING: could not save roadmap progress: {exc}")
    refresh_roadmap_progress()


def refresh_roadmap_progress():
    total = sum(len(p["items"]) for p in ROADMAP)
    done_map = roadmap_done_ids()
    done = len(done_map)
    pct = (100.0 * done / total) if total else 0.0

    chips = []
    for phase in ROADMAP:
        ids = [i[0] for i in phase["items"]]
        got = sum(1 for i in ids if i in done_map)
        color = "#1e8449" if got == len(ids) else ("#b7950b" if got else "#7f8c8d")
        chips.append(f"<span style='display:inline-block;margin:2px 10px 2px 0;"
                     f"color:{color};'>&#9679; {phase['phase']}: {got}/{len(ids)}</span>")

    roadmap_progress.text = (
        f"<h3 style='margin:4px 0 6px 0;color:#2c3e50;'>Documentation progress: "
        f"{done}/{total} ({pct:.0f}%)</h3>"
        f"<div style='background:#ecf0f1;border-radius:6px;height:14px;width:100%;"
        f"max-width:760px;overflow:hidden;'>"
        f"<div style='background:#27ae60;height:14px;width:{pct:.1f}%;'></div></div>"
        f"<div style='font-size:12px;margin-top:6px;'>{''.join(chips)}</div>")


def snapshot_rows():
    """Live facts that are already available for the documentation."""
    rows = []
    try:
        import torch
        rows.append(("PyTorch", torch.__version__))
        rows.append(("CUDA build", str(torch.version.cuda)))
        if torch.cuda.is_available():
            rows.append(("GPU", torch.cuda.get_device_name(0)))
        else:
            rows.append(("GPU", "not available (CPU only)"))
    except Exception as exc:  # noqa: BLE001
        rows.append(("PyTorch", f"not importable ({exc})"))

    ds = dataset_stats()
    classes, counts = ds["names"], ds["counts"]
    total = sum(counts.values())
    rows.append(("Classes", ", ".join(classes) if classes else "unknown"))
    rows.append(("Instances", f"{total} total - " +
                 ", ".join(f"{n}: {counts.get(n, 0)}" for n in classes)))

    for split in ("train", "valid", "test"):
        folder = BASE_DIR / "dataset" / split / "images"
        n = len(list(folder.iterdir())) if folder.exists() else 0
        rows.append((f"{split} images", str(n)))

    corpus = dataset_stats()
    if corpus["names"]:
        small = {}
        for name in corpus["names"]:
            areas = corpus["areas"].get(name, [])
            if areas:
                small[name] = 100.0 * sum(1 for a in areas if a < 0.02) / len(areas)
        if small:
            rows.append(("Small boxes (<2% area)",
                         ", ".join(f"{k}: {v:.0f}%" for k, v in small.items())))

    runs = list_runs()
    if not runs:
        rows.append(("Runs", "none yet"))
    for run in runs:
        row_data = run_row(run)
        if row_data:
            rows.append((f"Run '{run}'",
                         f"{row_data['epochs']} epochs, best mAP@0.5 "
                         f"{pct(row_data['best_map50'])}, "
                         f"mAP@0.5:0.95 {pct(row_data['best_map5095'])}, "
                         f"{row_data['train_min']:.0f} min"))
        evals = [d.name for d in (RUNS_DIR / run).glob("eval-*") if d.is_dir()]
        rows.append((f"Evaluations '{run}'", ", ".join(evals) or "none"))

    return rows


def refresh_roadmap_snapshot():
    items = "".join(
        f"<li style='margin-bottom:3px;'><b>{html.escape(str(k))}:</b> "
        f"{html.escape(str(v))}</li>" for k, v in snapshot_rows())
    roadmap_snapshot.text = (
        "<h3 style='margin:4px 0 6px 0;color:#2c3e50;'>Current project snapshot</h3>"
        "<div style='font-size:12px;color:#555;margin-bottom:6px;'>Facts already in the "
        "project that you can paste into the report.</div>"
        f"<ul style='padding-left:18px;margin:0;font-size:13px;'>{items}</ul>")


def roadmap_changed(attr, old, new):
    save_roadmap_state()


def roadmap_reset_clicked(event):
    for group in _roadmap_groups.values():
        group.active = []
    save_roadmap_state()
    log("Roadmap checklist reset.")


def roadmap_refresh_clicked(event):
    refresh_roadmap_snapshot()
    refresh_roadmap_progress()
    log("Roadmap snapshot refreshed.")


def roadmap_export_clicked(event):
    DOCS_DIR.mkdir(exist_ok=True)
    path = DOCS_DIR / "documentation-checklist.md"
    done_map = roadmap_done_ids()
    total = sum(len(p["items"]) for p in ROADMAP)

    lines = ["# Home Inspector - Documentation Checklist", "",
             f"Progress: {len(done_map)}/{total} items.", ""]
    for phase in ROADMAP:
        lines.append(f"## {phase['phase']}")
        lines.append("")
        lines.append(f"_{phase['goal']}_")
        lines.append("")
        for item_id, title, hint in phase["items"]:
            mark = "x" if item_id in done_map else " "
            lines.append(f"- [{mark}] **{title}** - {hint}")
        lines.append("")

    lines.append("## Current project snapshot")
    lines.append("")
    for key, value in snapshot_rows():
        lines.append(f"- **{key}:** {value}")
    lines.append("")

    try:
        path.write_text("\n".join(lines), encoding="utf-8")
        log(f"Checklist exported to {path}")
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR exporting checklist: {exc}")


roadmap_reset.on_click(roadmap_reset_clicked)
roadmap_export.on_click(roadmap_export_clicked)
roadmap_refresh.on_click(roadmap_refresh_clicked)
for _group in _roadmap_groups.values():
    _group.on_change("active", roadmap_changed)

refresh_roadmap_progress()
refresh_roadmap_snapshot()


# ============================================================
# ACTIONS
# ============================================================
def refresh_run_options():
    runs = list_runs()
    options = runs or [DEFAULT_RUN]
    for widget in (run_select, infer_run):
        current = widget.value
        widget.options = options
        widget.value = current if current in options else options[0]
    hist_select.options = options
    hist_select.value = [r for r in hist_select.value if r in options]


def collect_config() -> dict:
    model = model_select.value
    epochs = int(epochs_sl.value)
    name = f"{model.replace('.pt', '')}-{epochs}ep" if auto_name.active else \
        (run_name.value.strip() or DEFAULT_RUN)
    return {
        "model": model, "name": name, "device": device_sel.value,
        "workers": int(workers_sp.value), "seed": int(seed_sp.value),
        "epochs": epochs, "imgsz": int(imgsz_sl.value), "batch": int(batch_sl.value),
        "patience": int(patience_sl.value), "optimizer": optimizer_sel.value,
        "lr0": float(lr0_sp.value), "degrees": int(degrees_sl.value),
        "scale": float(scale_sl.value), "fliplr": float(fliplr_sl.value),
        "mosaic": float(mosaic_sl.value), "mixup": float(mixup_sl.value),
        "cache": cache_sel.value if cache_sel.value != "none" else False,
        "amp": bool(amp_cb.active),
        "dataset": dataset_input.value,
    }


def scan_datasets(event):
    """Refresh dataset choices and inspect the selected folder."""
    dataset_input.completions = discover_datasets()
    data_yaml = resolve_dataset_yaml(dataset_input.value)
    if not data_yaml.exists():
        dataset_note.text = (
            f"<div style='color:#b91c1c;'><b>data.yaml tidak ditemukan.</b> "
            f"Cari di: <code>{html.escape(str(data_yaml))}</code></div>")
        log(f"ERROR: dataset config not found: {data_yaml}")
        return
    set_active_dataset(data_yaml)
    ds = dataset_stats(force=True)
    dataset_note.text = dataset_info_html(ds)
    refresh_history()
    refresh_overview()
    log(f"Dataset aktif: {data_yaml}")


def start_training(event):
    if STATE["running"] or STATE["inferring"]:
        log("A job is already running. Wait for it to finish.")
        return
    data_yaml = resolve_dataset_yaml(dataset_input.value)
    if not data_yaml.exists():
        dataset_note.text = (
            f"<div style='color:#b91c1c;'><b>data.yaml tidak ditemukan.</b> "
            f"Cari di: <code>{html.escape(str(data_yaml))}</code></div>")
        log(f"ERROR: dataset config not found: {data_yaml}")
        return

    set_active_dataset(data_yaml)
    cfg = collect_config()
    cfg["data_yaml"] = str(data_yaml)
    dataset_note.text = dataset_info_html(dataset_stats(force=True))
    refresh_history()
    refresh_overview()

    for key in ("epochs", "box", "cls", "l1", "map50", "map5095", "precision", "recall"):
        LIVE[key] = []
    LIVE["best_map50"] = 0.0

    STATE["train_name"] = cfg["name"]
    STATE["train_started"] = time.time()
    STATE["train_elapsed"] = 0.0
    STATE["train_error"] = ""
    STATE["job"] = "train"
    STATE["running"] = True
    train_banner.text = ("<div style='background:#eef2ff;border:1px solid #c7d2fe;"
                         "border-radius:12px;padding:12px 14px;color:#3730a3;'>"
                         "<b>Training dimulai.</b> Hasil lengkap akan tampil di sini "
                         "begitu proses selesai.</div>")
    train_result_src.data = dict(metric=[], value=[])
    for w in TRAIN_CONTROLS:
        w.disabled = True
    threading.Thread(target=train_worker, args=(cfg,), daemon=True).start()


def apply_gpu_preset(event):
    if STATE["running"] or STATE["inferring"]:
        return
    batch_sl.value = 16
    imgsz_sl.value = 640
    workers_sp.value = 2
    cache_sel.value = "none"
    amp_cb.active = True
    log("GPU-bound preset applied: batch 16, imgsz 640, workers 2, cache none, AMP on.")


def start_validation(event):
    if STATE["running"] or STATE["inferring"]:
        log("A job is already running. Wait for it to finish.")
        return
    data_yaml = resolve_dataset_yaml(dataset_input.value)
    if not data_yaml.exists():
        log(f"ERROR: dataset config not found: {data_yaml}")
        return
    set_active_dataset(data_yaml)
    STATE["job"] = "validation"
    STATE["running"] = True
    eval_btn.disabled = True
    threading.Thread(target=val_worker,
                     args=(run_select.value, split_sel.value,
                           int(imgsz_sl.value), device_sel.value,
                           str(data_yaml)),
                     daemon=True).start()


def load_run_results():
    """Populate the statistics charts from an existing run's results.csv."""
    df = read_results(run_select.value)
    if df is None:
        log(f"results.csv not found for run '{run_select.value}'.")
        kpi_src.data = dict(metric=["Status"],
                            value=[f"No results.csv for run '{run_select.value}'."])
        return

    epoch = series(df, "epoch")
    if not epoch:
        return

    def col(*needles, exclude=None):
        return series(df, *needles, exclude=exclude)

    LIVE["epochs"]    = epoch
    LIVE["box"]       = col("train/box_loss")
    LIVE["cls"]       = col("train/cls_loss")
    LIVE["l1"]        = col("train/l1_loss") or col("train/dfl_loss")
    LIVE["map50"]     = col("map50", exclude="95")
    LIVE["map5095"]   = col("map50", "95")
    LIVE["precision"] = col("precision")
    LIVE["recall"]    = col("recall")

    n = len(epoch)
    for key in ("box", "cls", "l1", "map50", "map5095", "precision", "recall"):
        if len(LIVE[key]) != n:
            LIVE[key] = (LIVE[key] + [None] * n)[:n]

    maps = [v for v in LIVE["map50"] if v is not None]
    LIVE["best_map50"] = max(maps) if maps else 0.0

    m50 = LIVE["map50"][-1] if LIVE["map50"] else None
    m5095 = LIVE["map5095"][-1] if LIVE["map5095"] else None
    prec = LIVE["precision"][-1] if LIVE["precision"] else None
    rec = LIVE["recall"][-1] if LIVE["recall"] else None
    kpi_src.data = dict(metric=[
        "Run", "Epochs", "Best mAP@0.5", "Last mAP@0.5",
        "Last mAP@0.5:0.95", "Precision", "Recall",
    ], value=[
        run_select.value, str(n), pct(LIVE["best_map50"]), pct(m50),
        pct(m5095), pct(prec), pct(rec),
    ])
    log(f"Loaded {n} epochs from {run_select.value}/results.csv.")


def load_results_clicked(event):
    if STATE["running"] or STATE["inferring"]:
        log("A job is running. Results stay locked until it finishes.")
        return
    load_run_results()


def upload_selected(attr, old, new):
    if not new:
        return
    if STATE["running"] or STATE["inferring"]:
        log("A job is running. Upload is locked until it finishes.")
        upload.value = None
        return
    # Bokeh raises UnsetValueError when filename has no value yet.
    try:
        name = upload.filename or "upload"
    except Exception:  # noqa: BLE001
        name = "upload"
    path = decode_upload(new, name)
    log(f"Uploaded image saved: {path.name} ({path.stat().st_size / 1024:.0f} KB)")
    INFER["image"] = ""
    INFER["suggestions"] = ["Image received. Click <b>Run detection</b> to process it."]
    INFER["version"] += 1


def run_inference(event):
    if STATE["running"]:
        log("Training/evaluation is running. Wait for it to finish.")
        return
    if STATE["inferring"]:
        log("Inference already running.")
        return
    path = latest_upload()
    if not path:
        infer_tips.text = "<b style='color:#c0392b;'>Upload an image first.</b>"
        return
    STATE["inferring"] = True
    infer_btn.disabled = True
    threading.Thread(target=infer_worker,
                     args=(path, infer_run.value, infer_dev.value,
                           int(infer_imgsz.value), float(infer_conf.value),
                           float(infer_iou.value),
                           selected_prep_options(), prep_params()),
                     daemon=True).start()


def preview_clicked(event):
    if STATE["running"] or STATE["inferring"]:
        return
    path = latest_upload()
    if not path:
        prep_preview.text = "<b style='color:#c0392b;'>Upload an image first.</b>"
        return
    frame = cv2.imread(str(path))
    if frame is None:
        prep_preview.text = ("<b style='color:#c0392b;'>Could not read the uploaded "
                             "image.</b>")
        return
    options = selected_prep_options()
    if options:
        processed, elapsed = apply_preprocessing(frame, options, **prep_params())
    else:
        processed, elapsed = frame, 0.0
    INFER["preview"] = {"orig": b64_image(frame), "proc": b64_image(processed),
                        "prep_ms": elapsed, "options": options}
    INFER["version"] += 1
    log(f"Preprocessing preview: {len(options)} step(s), {elapsed:.0f} ms.")


_PREP_GUARD = {"busy": False}


def prep_preset_changed(attr, old, new):
    if new == "custom":
        return
    active, params = PREPROCESS_PRESETS.get(new, ([], {}))
    keys = [key for key, _ in PREPROCESS_OPTIONS]
    _PREP_GUARD["busy"] = True
    try:
        prep_opts.active = sorted(keys.index(k) for k in active if k in keys)
        if params:
            prep_gamma.value = params["gamma"]
            prep_bright.value = params["brightness"]
            prep_contrast.value = params["contrast"]
            prep_kernel.value = params["kernel"]
            prep_sharpen.value = params["amount"]
    finally:
        _PREP_GUARD["busy"] = False


def prep_options_changed(attr, old, new):
    if _PREP_GUARD["busy"]:
        return
    if prep_preset.value not in ("none", "custom"):
        prep_preset.value = "custom"


def refresh_history():
    runs = list_runs()
    rows = [run_row(r) for r in runs]
    rows = [r for r in rows if r]
    rows.sort(key=lambda r: r["run"])
    HIST["summary"] = rows
    HIST["dirty"] = False

    if rows:
        hist_src.data = dict(
            run=[r["run"] for r in rows],
            epochs=[r["epochs"] for r in rows],
            best_map50=[pct(r["best_map50"]) for r in rows],
            best_map5095=[pct(r["best_map5095"]) for r in rows],
            precision=[pct(r["precision"]) for r in rows],
            recall=[pct(r["recall"]) for r in rows],
            train_min=[round(r["train_min"], 0) for r in rows],
        )
        # show every run's best score immediately in the comparison bar chart
        cmp_bar_src.data = dict(run=[r["run"] for r in rows],
                                best=[r["best_map50"] for r in rows])
        cmp_bar.x_range.factors = [r["run"] for r in rows]
    else:
        hist_src.data = dict(run=[], epochs=[], best_map50=[], best_map5095=[],
                             precision=[], recall=[], train_min=[])

    ds = dataset_stats()
    names, counts = ds["names"], ds["counts"]
    total = sum(counts.values()) or 1
    small_pct, avg_area = [], []
    for n in names:
        boxes = ds["sizes"].get(n, {})
        n_boxes = sum(boxes.values())
        small_pct.append(pct(boxes.get("small", 0) / n_boxes) if n_boxes else "-")
        areas = ds["areas"].get(n, [])
        avg_area.append(pct(float(np.mean(areas))) if areas else "-")
    ds_src.data = dict(
        cls=names,
        train=[ds["splits"]["train"].get(n, 0) for n in names],
        valid=[ds["splits"]["valid"].get(n, 0) for n in names],
        test=[ds["splits"]["test"].get(n, 0) for n in names],
        total=[counts.get(n, 0) for n in names],
        share=[pct(counts.get(n, 0) / total) for n in names],
        small_pct=small_pct,
        avg_area=avg_area,
    )
    info_html = dataset_info_html(ds)
    ds_info.text = info_html
    ds_info_mt.text = info_html
    ds_info_results.text = info_html


def refresh_clicked(event):
    if STATE["running"] or STATE["inferring"]:
        return
    refresh_run_options()
    refresh_history()
    log("Run list refreshed.")


def compare_clicked(event):
    if STATE["running"] or STATE["inferring"]:
        return
    selected = list(hist_select.value)
    if not selected:
        log("Select at least one run to compare.")
        return

    for fig, key in [(cmp_map50, "map50"), (cmp_map5095, "map5095")]:
        fig.renderers = []
        if fig.legend:
            fig.legend.items = []
        for i, run in enumerate(selected):
            df = read_results(run)
            vals = (series(df, "map50", exclude="95") if key == "map50"
                    else series(df, "map50", "95"))
            if not vals:
                continue
            fig.line(x=list(range(1, len(vals) + 1)), y=vals,
                     color=Category10[10][i % 10], line_width=2, legend_label=run)

    rows = {r["run"]: r for r in HIST["summary"]}
    names = [r for r in selected if r in rows]
    cmp_bar_src.data = dict(run=names, best=[rows[r]["best_map50"] for r in names])
    cmp_bar.x_range.factors = names
    log(f"Comparing: {', '.join(selected)}")


def run_selection_changed(attr, old, new):
    if new and not STATE["running"] and not STATE["inferring"]:
        load_run_results()


# Wire events
start_btn.on_click(start_training)
gpu_preset.on_click(apply_gpu_preset)
dataset_scan_btn.on_click(scan_datasets)
dataset_input.on_change("value", lambda attr, old, new: scan_datasets(None))
eval_btn.on_click(start_validation)
load_btn.on_click(load_results_clicked)
run_select.on_change("value", run_selection_changed)
hist_refresh.on_click(refresh_clicked)
hist_compare.on_click(compare_clicked)
upload.on_change("value", upload_selected)
infer_btn.on_click(run_inference)
preview_btn.on_click(preview_clicked)
prep_preset.on_change("value", prep_preset_changed)
prep_opts.on_change("active", prep_options_changed)

refresh_run_options()
refresh_history()


def push_live_data():
    """Copy the current LIVE series into the loss/metrics sources."""
    if not LIVE["epochs"]:
        return
    ds_loss.data = dict(epoch=LIVE["epochs"], box=LIVE["box"],
                        cls=LIVE["cls"], l1=LIVE["l1"])
    ds_metrics.data = dict(epoch=LIVE["epochs"], map50=LIVE["map50"],
                           map5095=LIVE["map5095"],
                           precision=LIVE["precision"], recall=LIVE["recall"])


load_run_results()
push_live_data()

# ============================================================
# PERIODIC UI REFRESH
# ============================================================
def refresh_ui():
    # Lock every feature that could collide with a running job.
    busy = STATE["running"] or STATE["inferring"]
    for w in ALL_LOCKABLE:
        w.disabled = busy

    if STATE["running"]:
        if STATE.get("job") == "train":
            side_status.text = status_card("&#9679; Training berjalan", "#f59e0b",
                                           "Fitur lain dikunci sampai training selesai.")
            status_div.text = "<span style='color:#b45309;font-weight:700;'>&#9679; Training berjalan...</span>"
        else:
            side_status.text = status_card("&#9679; Evaluasi berjalan", "#f59e0b",
                                           "Fitur lain dikunci sampai evaluasi selesai.")
            status_div.text = "<span style='color:#b45309;font-weight:700;'>&#9679; Evaluasi berjalan...</span>"
    elif STATE["inferring"]:
        side_status.text = status_card("&#9679; Inferensi berjalan", "#0ea5e9",
                                       "Model sedang memproses gambar.")
        status_div.text = "<span style='color:#0369a1;font-weight:700;'>&#9679; Ready</span>"
    else:
        side_status.text = status_card("&#9679; Ready", "#16a34a",
                                       "Semua fitur tersedia.")
        status_div.text = "<span style='color:#15803d;font-weight:700;'>&#9679; Ready</span>"

    push_live_data()
    if LIVE["epochs"]:
        last = LIVE["epochs"][-1]
        status_div.text += (f" &nbsp; <b>Epoch:</b> {last} "
                            f"&nbsp; <b>Best mAP@0.5:</b> {pct(LIVE['best_map50'])}")

    update_training_progress()
    log_div.text = render_log()

    if VAL["version"] != _UI["val_v"]:
        _UI["val_v"] = VAL["version"]
        val_summary.text = VAL["summary"]
        if VAL["labels"]:
            cls_src.data = dict(
                cls=VAL["labels"],
                precision=[pct(v) for v in VAL["precision"]],
                recall=[pct(v) for v in VAL["recall"]],
                map50=[pct(v) for v in (VAL["map50"] or [0] * len(VAL["labels"]))],
                map5095=[pct(v) for v in (VAL["map5095"] or [0] * len(VAL["labels"]))])
            ds_values.data = dict(labels=VAL["labels"],
                                  map50=VAL["map50"] or [0] * len(VAL["labels"]),
                                  map5095=VAL["map5095"] or [0] * len(VAL["labels"]))
            bar_fig.x_range.factors = VAL["labels"]

        if VAL["cm"]:
            labels = VAL["cm_labels"]
            xs, ys, counts, preds, acts = [], [], [], [], []
            for i, actual in enumerate(labels):
                for j, pred in enumerate(labels):
                    xs.append(pred)
                    ys.append(actual)
                    counts.append(float(VAL["cm"][i][j]))
                    preds.append(pred)
                    acts.append(actual)
            ds_cm.data = dict(x=xs, y=ys, count=counts, pred=preds, actual=acts)
            cm_fig.x_range.factors = labels
            cm_fig.y_range.factors = list(reversed(labels))
            cm_mapper.high = max(counts) if counts else 1

        images = VAL["images"]
        img_cm.text = show_image(images.get("cm_png", ""))
        img_cm_norm.text = show_image(images.get("cm_norm_png", ""))
        img_pr.text = show_image(images.get("pr", ""))
        img_f1.text = show_image(images.get("f1", ""))

    if INFER["version"] != _UI["infer_v"]:
        _UI["infer_v"] = INFER["version"]
        infer_img.text = (show_image(INFER["image"], 720) if INFER["image"]
                          else "<i>No image yet.</i>")

        rows = INFER["rows"]
        det_src.data = dict(
            cls=[r["class"] for r in rows],
            conf=[pct(r["conf"]) for r in rows],
            size=[r["size"] for r in rows],
            area=[f"{r['area']:.1f}%" for r in rows],
            x1=[round(r["x1"]) for r in rows],
            y1=[round(r["y1"]) for r in rows],
            x2=[round(r["x2"]) for r in rows],
            y2=[round(r["y2"]) for r in rows],
        )

        pv = INFER.get("preview") or {}
        if pv:
            prep_preview.text = (
                "<div style='display:flex;gap:12px;flex-wrap:wrap;'>"
                f"<div><b>Original</b><br>{show_image(pv['orig'], 380)}</div>"
                f"<div><b>Preprocessed</b><br>{show_image(pv['proc'], 380)}</div>"
                "</div>"
                "<div style='margin-top:6px;font-size:12px;color:#555;'>"
                f"Steps: {', '.join(pv['options']) or 'none'} &middot; "
                f"preprocessing time {pv['prep_ms']:.0f} ms</div>")

        s = INFER["stats"]
        if s:
            total_objs = s.get("total", 0)
            options = pv.get("options", []) if pv else []
            infer_note.text = (
                "<i>Detections computed on the <b>preprocessed</b> image"
                f" ({len(options)} step(s)).</i>" if INFER.get("preprocessed")
                else "<i>Detections computed on the <b>raw</b> image. "
                     "Select preprocessing steps for a comparison.</i>")
            sum_src.data = dict(metric=[
                "Preprocessing", "Objects detected", "Average confidence",
                "Small / medium / large", "Small-object share", "Image size",
                "Preprocessing time", "Inference time",
            ], value=[
                "on (" + ", ".join(options) + ")" if options else "off",
                str(total_objs),
                pct(s.get("avg_conf", 0)),
                f"{s.get('small', 0)} / {s.get('medium', 0)} / {s.get('large', 0)}",
                pct(s.get("small", 0) / total_objs) if total_objs else "-",
                f"{s.get('width', 0)} x {s.get('height', 0)}",
                f"{INFER.get('prep_ms', 0):.0f} ms",
                f"{INFER.get('time_ms', 0):.0f} ms",
            ])

        tips = INFER["suggestions"]
        if tips:
            items = "".join(f"<li style='margin-bottom:6px;'>{t}</li>" for t in tips)
            infer_tips.text = (f"<h3 style='margin:4px 0;color:#2c3e50;'>"
                               f"Dataset suggestions</h3><ul style='padding-left:20px;'>"
                               f"{items}</ul>")

        classes = INFER["classes"]
        det_counts = INFER["det_counts"]
        avg_conf = INFER["avg_conf"]
        ds_counts = INFER["ds_counts"]
        total_det = sum(det_counts.values())
        total_ds = sum(ds_counts.values()) or 1
        cmp_src.data = dict(
            cls=classes,
            dataset=[ds_counts.get(c, 0) for c in classes],
            ds_share=[pct(ds_counts.get(c, 0) / total_ds) for c in classes],
            detected=[det_counts.get(c, 0) for c in classes],
            det_share=[pct(det_counts.get(c, 0) / total_det) if total_det else "-"
                       for c in classes],
            avg_conf=[pct(avg_conf.get(c)) if c in det_counts else "-" for c in classes],
        )

        base = INFER.get("baseline")
        if base and s:
            prep_src.data = compare_rows(classes, base, s, rows)
        else:
            prep_src.data = {k: [] for k in prep_src.data}

    if HIST["dirty"]:
        refresh_history()
        refresh_run_options()

    key = overview_key()
    if _UI["ov_key"] != key:
        _UI["ov_key"] = key
        refresh_overview()
    refresh_config_summary()
    refresh_training_result()


def update_training_progress():
    """Progress bar + elapsed time while a training job is running."""
    if not (STATE["running"] and STATE.get("job") == "train"):
        return
    done = len(LIVE["epochs"])
    target = max(1, int(epochs_sl.value))
    percent = min(100.0, 100.0 * done / target)
    elapsed = time.time() - STATE["train_started"] if STATE["train_started"] else 0.0
    mins, secs = divmod(int(elapsed), 60)
    train_progress.text = (
        "<div style='display:flex;justify-content:space-between;font-size:12px;"
        "color:#475569;margin-bottom:6px;'>"
        f"<span>Epoch {done} / {target}</span>"
        f"<span>Best mAP@0.5: <b>{pct(LIVE['best_map50'])}</b></span>"
        f"<span>Elapsed: {mins:02d}:{secs:02d}</span></div>"
        "<div style='background:#e2e8f0;border-radius:999px;height:12px;overflow:hidden;'>"
        f"<div style='height:12px;width:{percent:.1f}%;border-radius:999px;"
        "background:linear-gradient(90deg,#6366f1,#22d3ee);'></div></div>")


curdoc().add_periodic_callback(refresh_ui, 1000)

# ============================================================
# MODERN UI LAYOUT (sidebar navigation + responsive pages)
# ============================================================
CARD_STYLES = {
    "background": "#ffffff",
    "border": "1px solid #e2e8f0",
    "border-radius": "16px",
    "padding": "16px 18px",
    "box-shadow": "0 8px 24px rgba(15, 23, 42, 0.05)",
    "min-width": "340px",
    "box-sizing": "border-box",
}
PAGE_STYLES = {
    "background": "#f1f5f9",
    "padding": "20px 22px 30px 22px",
    "min-height": "100vh",
    "box-sizing": "border-box",
}
SIDEBAR_STYLES = {
    "background": "linear-gradient(180deg, #0f172a 0%, #1e293b 100%)",
    "padding": "22px 16px",
    "height": "100vh",
    "position": "sticky",
    "top": "0",
    "box-sizing": "border-box",
    "border-right": "1px solid #1e293b",
}


def status_card(text: str, color: str, note: str) -> str:
    return (f"<div style='background:rgba(255,255,255,0.06);border:1px solid "
            f"rgba(148,163,184,0.25);border-radius:12px;padding:10px 12px;'>"
            f"<div style='color:{color};font-weight:700;font-size:13px;'>{text}</div>"
            f"<div style='color:#94a3b8;font-size:11px;margin-top:2px;'>{note}</div></div>")


def page_header(title: str, subtitle: str) -> Div:
    return Div(sizing_mode="stretch_width", text=(
        f"<div style='font-size:24px;font-weight:800;color:#0f172a;"
        f"letter-spacing:-0.5px;'>{title}</div>"
        f"<div style='font-size:13px;color:#64748b;margin-top:2px;'>{subtitle}</div>"))


def card(title: str, *children, note: str = ""):
    head = (f"<div style='font-size:14px;font-weight:700;color:#0f172a;'>{title}</div>"
            + (f"<div style='font-size:12px;color:#94a3b8;margin-top:2px;'>{note}</div>"
               if note else ""))
    return column(Div(text=head), *children, styles=CARD_STYLES,
                  sizing_mode="stretch_width")


def card_row(*children):
    """A row of cards that wraps to the next line on narrow screens."""
    return row(*children, sizing_mode="stretch_width",
               stylesheets=[":host { flex-wrap: wrap; align-items: flex-start;"
                            " min-width: 0; max-width: 100%; }"])


# ---- Overview page models ------------------------------------------
ov_cards = Div(sizing_mode="stretch_width")
# Bokeh wraps Div content in a shrink-to-fit inline-block; force it to fill the card row.
ov_cards.stylesheets = [":host .bk-clearfix { display: block; width: 100%; }"]

ov_split_src = ColumnDataSource(dict(split=[], images=[], instances=[], classes=[]))
ov_split_table = DataTable(source=ov_split_src, height=200, reorderable=False, index_position=None,
                           sizing_mode="stretch_width",
                           columns=[TableColumn(field="split", title="Split"),
                                    TableColumn(field="images", title="Images", width=90),
                                    TableColumn(field="instances", title="Instances", width=100),
                                    TableColumn(field="classes", title="Classes present", width=160)])

ov_env_src = ColumnDataSource(dict(setting=[], value=[]))
ov_env_table = DataTable(source=ov_env_src, height=200, reorderable=False, index_position=None,
                         sizing_mode="stretch_width",
                         columns=[TableColumn(field="setting", title="Setting", width=140),
                                  TableColumn(field="value", title="Value", width=180)])

ov_run_src = ColumnDataSource(dict(run=[], epochs=[], best_map50=[], best_map5095=[],
                                   precision=[], recall=[], train_min=[]))
ov_run_table = DataTable(source=ov_run_src, height=220, reorderable=False, index_position=None,
                         sizing_mode="stretch_width",
                         columns=[TableColumn(field="run", title="Run", width=150),
                                  TableColumn(field="epochs", title="Epochs", width=55),
                                  TableColumn(field="best_map50", title="Best mAP@0.5", width=90),
                                  TableColumn(field="best_map5095", title="Best mAP@0.5:0.95", width=105),
                                  TableColumn(field="precision", title="Precision", width=75),
                                  TableColumn(field="recall", title="Recall", width=65),
                                  TableColumn(field="train_min", title="Train (min)", width=75)])

ov_cls_src = ColumnDataSource(dict(cls=[], train=[], valid=[], test=[], total=[],
                                   share=[], small_pct=[], avg_area=[]))
ov_cls_table = DataTable(source=ov_cls_src, height=240, reorderable=False, index_position=None,
                         sizing_mode="stretch_width", columns=_ds_columns())
ov_ds_info = Div(text="<i>No dataset labels found.</i>", sizing_mode="stretch_width")

# ---- Training status / result models -------------------------------
train_progress = Div(text="", sizing_mode="stretch_width")
train_banner = Div(
    text=("<div style='background:#f8fafc;border:1px dashed #cbd5e1;border-radius:12px;"
          "padding:12px 14px;color:#64748b;'>Belum ada hasil training. Jalankan "
          "training lalu hasilnya otomatis tampil di sini.</div>"),
    sizing_mode="stretch_width")
train_result_src = ColumnDataSource(dict(metric=[], value=[]))
train_result_table = DataTable(source=train_result_src, height=320, reorderable=False, index_position=None,
                               sizing_mode="stretch_width",
                               columns=[TableColumn(field="metric", title="Metric", width=170),
                                        TableColumn(field="value", title="Value", width=190)])

cfg_src = ColumnDataSource(dict(setting=[], value=[]))
cfg_table = DataTable(source=cfg_src, height=420, reorderable=False, index_position=None,
                      sizing_mode="stretch_width",
                      columns=[TableColumn(field="setting", title="Setting", width=150),
                               TableColumn(field="value", title="Value", width=200)])

side_facts = Div(sizing_mode="stretch_width")
side_status = Div(sizing_mode="stretch_width",
                  text=status_card("&#9679; Ready", "#16a34a", "Semua fitur tersedia."))


def refresh_side_facts():
    rows = []
    try:
        import torch
        rows.append(f"PyTorch {torch.__version__}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            rows.append(f"{props.name} - {props.total_memory / 1e9:.0f} GB")
        else:
            rows.append("GPU tidak tersedia (CPU)")
    except Exception:  # noqa: BLE001
        rows.append("PyTorch tidak terdeteksi")
    rows.append(f"Python {platform.python_version()}")
    side_facts.text = (
        "<div style='font-size:10px;color:#64748b;margin:16px 2px 6px 2px;"
        "letter-spacing:1.5px;'>ENVIRONMENT</div>"
        + "".join(f"<div style='font-size:12px;color:#cbd5e1;margin:2px 2px;'>"
                  f"{html.escape(r)}</div>" for r in rows))


def _stat_card(label: str, value: str, sub: str, accent: str) -> str:
    return (
        "<div style='background:#ffffff;border:1px solid #e2e8f0;border-radius:16px;"
        "padding:14px 16px;box-shadow:0 8px 24px rgba(15,23,42,0.05);'>"
        f"<div style='font-size:11px;letter-spacing:1px;color:#94a3b8;"
        f"text-transform:uppercase;'>{label}</div>"
        f"<div style='font-size:26px;font-weight:800;color:{accent};line-height:1.2;"
        f"margin-top:4px;'>{value}</div>"
        f"<div style='font-size:12px;color:#64748b;margin-top:2px;'>{sub}</div></div>")


def refresh_overview():
    ds = dataset_stats()
    names, counts = ds["names"], ds["counts"]
    images = ds.get("images", {})
    total_img = sum(images.values())
    total_inst = sum(counts.values()) or 1
    runs = [r for r in (run_row(x) for x in list_runs()) if r]
    best = max((r["best_map50"] for r in runs), default=0.0)
    last = runs[-1]["run"] if runs else "-"

    ov_cards.text = (
        "<div style='display:grid;width:100%;min-width:100%;box-sizing:border-box;"
        "grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:14px;'>"
        + _stat_card("Images", str(total_img), "train + valid + test", "#4f46e5")
        + _stat_card("Instances", str(total_inst), f"{len(names)} defect classes", "#0ea5e9")
        + _stat_card("Classes", str(len(names)), ", ".join(names) or "-", "#14b8a6")
        + _stat_card("Runs", str(len(runs)), f"latest: {last}", "#f59e0b")
        + _stat_card("Best mAP@0.5", pct(best), "across all runs", "#e11d48")
        + "</div>")

    split_rows = []
    for split in ("train", "valid", "test"):
        present = sum(1 for n in names if ds["splits"][split].get(n, 0))
        split_rows.append((split, images.get(split, 0),
                           sum(ds["splits"][split].values()), present))
    ov_split_src.data = dict(
        split=[s.title() for s, _, _, _ in split_rows],
        images=[i for _, i, _, _ in split_rows],
        instances=[n for _, _, n, _ in split_rows],
        classes=[f"{c}/{len(names)}" for *_, c in split_rows])

    env = [("Python", platform.python_version())]
    try:
        import torch
        env.append(("PyTorch", torch.__version__))
        env.append(("CUDA build", str(torch.version.cuda)))
        env.append(("CUDA available", "yes" if torch.cuda.is_available() else "no"))
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env.append(("GPU", props.name))
            env.append(("VRAM", f"{props.total_memory / 1e9:.1f} GB"))
    except Exception as exc:  # noqa: BLE001
        env.append(("PyTorch", f"not importable ({exc})"))
    for module in ("ultralytics", "bokeh", "pandas", "opencv-python"):
        try:
            env.append((module, metadata.version(module)))
        except Exception:  # noqa: BLE001
            pass
    ov_env_src.data = dict(setting=[k for k, _ in env],
                           value=[str(v) for _, v in env])

    ov_run_src.data = dict(
        run=[r["run"] for r in runs],
        epochs=[r["epochs"] for r in runs],
        best_map50=[pct(r["best_map50"]) for r in runs],
        best_map5095=[pct(r["best_map5095"]) for r in runs],
        precision=[pct(r["precision"]) for r in runs],
        recall=[pct(r["recall"]) for r in runs],
        train_min=[round(r["train_min"]) for r in runs])

    small_pct, avg_area = [], []
    for name in names:
        boxes = ds["sizes"].get(name, {})
        n_boxes = sum(boxes.values())
        small_pct.append(pct(boxes.get("small", 0) / n_boxes) if n_boxes else "-")
        areas = ds["areas"].get(name, [])
        avg_area.append(pct(float(np.mean(areas))) if areas else "-")
    ov_cls_src.data = dict(
        cls=names,
        train=[ds["splits"]["train"].get(n, 0) for n in names],
        valid=[ds["splits"]["valid"].get(n, 0) for n in names],
        test=[ds["splits"]["test"].get(n, 0) for n in names],
        total=[counts.get(n, 0) for n in names],
        share=[pct(counts.get(n, 0) / total_inst) for n in names],
        small_pct=small_pct,
        avg_area=avg_area)
    st = dataset_balance_status(counts)
    color = "#1a7f37" if st["balanced"] else "#b54708"
    per_class = ", ".join(f"{n}: {counts.get(n, 0)}" for n in names) if names else "-"
    ov_ds_info.text = (
        f"<b>Dataset:</b> {total_img} images, {sum(counts.values())} instances. "
        f"Valid: {images.get('valid', 0)} images &middot; test: {images.get('test', 0)} images."
        f"<br><b>Status:</b> <span style='color:{color};font-weight:700;'>{st['label']}</span>"
        f" &nbsp;|&nbsp; <b>Min/Max:</b> {st['min']}/{st['max']}"
        f" &nbsp;|&nbsp; <b>Balance ratio:</b> {(f'{st['ratio']:.2f}' if st['max'] else '-')}"
        f"<br><b>Per class:</b> {html.escape(per_class)}"
    )
    info_html = dataset_info_html(ds)
    ds_info.text = info_html
    ds_info_mt.text = info_html
    ds_info_results.text = info_html


def overview_key():
    ds = dataset_stats()
    stamps = []
    for run in list_runs():
        path = RUNS_DIR / run / "results.csv"
        try:
            stamps.append((run, path.stat().st_mtime))
        except OSError:
            stamps.append((run, 0.0))
    return (ds["key"], tuple(stamps), STATE["running"], STATE["inferring"])


def config_rows():
    cfg = collect_config()
    device = "GPU 0" if cfg["device"] == "0" else "CPU"
    dataset_name = Path(cfg.get("dataset", "")).name or str(cfg.get("dataset", "-"))
    return [
        ("Model", cfg["model"]), ("Run name", cfg["name"]), ("Device", device),
        ("Dataset", dataset_name),
        ("Epochs", cfg["epochs"]), ("Image size", cfg["imgsz"]),
        ("Batch size", cfg["batch"]), ("Early stopping", cfg["patience"] or "off"),
        ("Optimizer", cfg["optimizer"]), ("Learning rate (lr0)", cfg["lr0"]),
        ("Data workers", cfg["workers"]), ("Seed", cfg["seed"]),
        ("Dataset cache", cfg["cache"] or "none"),
        ("AMP", "on" if cfg["amp"] else "off"),
        ("Rotation", f"{cfg['degrees']} deg"), ("Scale", f"+-{cfg['scale']}"),
        ("Horizontal flip", cfg["fliplr"]), ("Mosaic", cfg["mosaic"]),
        ("MixUp", cfg["mixup"]),
    ]


def refresh_config_summary():
    rows = config_rows()
    key = tuple(rows)
    if _UI["cfg_key"] == key:
        return
    _UI["cfg_key"] = key
    cfg_src.data = dict(setting=[k for k, _ in rows],
                        value=[str(v) for _, v in rows])


def refresh_training_result():
    if STATE["train_done_v"] == _UI["train_v"]:
        return
    _UI["train_v"] = STATE["train_done_v"]
    name = STATE.get("train_name") or run_select.value
    error = STATE.get("train_error") or ""

    if error:
        train_progress.text = (
            "<div style='background:#fef2f2;border-radius:999px;height:12px;"
            "overflow:hidden;'><div style='height:12px;width:100%;"
            "background:#ef4444;'></div></div>")
        train_banner.text = (
            "<div style='background:#fef2f2;border:1px solid #fecaca;border-radius:12px;"
            "padding:12px 14px;color:#b91c1c;'><b>Training gagal.</b> "
            f"{html.escape(error)}</div>")
        train_result_src.data = dict(metric=["Status", "Run name", "Error"],
                                     value=["Failed", name, error])
    else:
        train_progress.text = (
            "<div style='background:#e2e8f0;border-radius:999px;height:12px;"
            "overflow:hidden;'><div style='height:12px;width:100%;"
            "background:linear-gradient(90deg,#22c55e,#14b8a6);'></div></div>")
        rows = training_result_rows(name)
        train_result_src.data = dict(metric=[k for k, _ in rows],
                                     value=[str(v) for _, v in rows])
        best = next((v for k, v in rows if k == "Best mAP@0.5"), "-")
        train_banner.text = (
            "<div style='background:#ecfdf5;border:1px solid #a7f3d0;border-radius:12px;"
            "padding:12px 14px;color:#047857;'><b>Training selesai.</b> Run "
            f"<b>{html.escape(name)}</b> selesai dengan best mAP@0.5 <b>{best}</b>. "
            "Grafik hasil sudah dimuat otomatis di halaman Results.</div>")
        HIST["dirty"] = True
        refresh_run_options()
        if name in list_runs():
            run_select.value = name
            infer_run.value = name
            load_run_results()
    refresh_side_facts()


# ---- Sidebar + page switching --------------------------------------
def show_page(key: str):
    for name, page in PAGES.items():
        page.visible = name == key
    for name, btn in NAV_BUTTONS.items():
        btn.button_type = "primary" if name == key else "default"
    _UI["page"] = key


NAV_STYLESHEETS = ["""
:host .bk-btn {
  background: rgba(148, 163, 184, 0.08);
  color: #e2e8f0;
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 10px;
  justify-content: flex-start;
  padding: 8px 12px;
  font-weight: 600;
}
:host .bk-btn:hover { background: rgba(148, 163, 184, 0.2); }
:host .bk-btn-primary {
  background: linear-gradient(90deg, #4f46e5, #6366f1);
  border-color: #6366f1;
  color: #ffffff;
}
:host .bk-btn-primary:hover { background: linear-gradient(90deg, #4338ca, #4f46e5); }
"""]


def _nav_button(key: str, label: str) -> Button:
    btn = Button(label=label, button_type="default", sizing_mode="stretch_width",
                 styles={"border-radius": "10px", "font-weight": "600"},
                 stylesheets=NAV_STYLESHEETS)
    btn.on_click(lambda event, k=key: show_page(k))
    return btn


NAV_BUTTONS = {
    "overview": _nav_button("overview", "Overview"),
    "training": _nav_button("training", "Training"),
    "results": _nav_button("results", "Results"),
    "model_test": _nav_button("model_test", "Model Test"),
    "history": _nav_button("history", "History & Compare"),
    "roadmap": _nav_button("roadmap", "Roadmap"),
}

brand = Div(sizing_mode="stretch_width", text=(
    "<div style='font-size:11px;letter-spacing:2px;color:#818cf8;font-weight:700;'>"
    "HOME INSPECTOR</div>"
    "<div style='font-size:22px;font-weight:800;color:#f8fafc;line-height:1.2;"
    "margin-top:4px;'>YOLO26</div>"
    "<div style='font-size:11px;color:#94a3b8;margin-top:2px;'>"
    "Defect detection dashboard</div>"))

sidebar = column(
    brand,
    Div(text="<div style='font-size:10px;letter-spacing:1.5px;color:#64748b;"
             "margin:18px 2px 6px 2px;'>NAVIGATION</div>",
        sizing_mode="stretch_width"),
    *NAV_BUTTONS.values(),
    Spacer(height=16),
    side_status,
    side_facts,
    width=248, styles=SIDEBAR_STYLES)

# ---- Pages ---------------------------------------------------------
overview_page = column(
    page_header("Overview",
                "Ringkasan dataset, environment, dan hasil training terakhir."),
    ov_cards,
    card_row(card("Dataset per split", ov_split_table),
             card("Environment", ov_env_table)),
    card("Run history", ov_run_table,
         note="Semua run di runs/detect, nilai dalam persen."),
    card("Class dataset table", ov_ds_info, ov_cls_table,
         note="Sebaran instance per kelas dan split, plus porsi box kecil."),
    sizing_mode="stretch_width")

training_page = column(
    page_header("Training",
                "Konfigurasi training dan hasilnya. Fitur lain dikunci otomatis "
                "selama training berjalan."),
    card("Dataset", dataset_input, dataset_scan_btn, dataset_note,
         note="Pilih folder yang berisi data.yaml (bisa dari daftar atau ketik "
              "path custom, mis. dataset_balanced). Tombol scan memuat ulang "
              "daftar folder dan menampilkan status balance dataset."),
    card_row(card("Model", model_select, auto_name, run_name, device_sel,
                  row(workers_sp, seed_sp)),
             card("Schedule", epochs_sl, imgsz_sl, batch_sl, patience_sl)),
    card_row(card("Runtime (GPU-bound)", cache_sel, amp_cb, gpu_preset),
             card("Optimization", optimizer_sel, lr0_sp)),
    card_row(card("Augmentation", degrees_sl, scale_sl, fliplr_sl, mosaic_sl,
                  mixup_sl),
             card("Configuration summary", cfg_table)),
    card("Run", card_row(start_btn, status_div), train_progress,
         note="Tombol start dan konfigurasi dinonaktifkan selama training."),
    card("Training result", train_banner, train_result_table),
    card("Console log", log_div),
    sizing_mode="stretch_width")

results_page = column(
    page_header("Results", "Kurva training, metrik evaluasi, dan confusion matrix."),
    card("Model & evaluation",
         card_row(run_select, split_sel, eval_btn, load_btn)),
    card("Dataset used (cek balance)", ds_info_results, ds_table_results),
    card("Run metrics", kpi_table, val_summary),
    card_row(card("Training losses", loss_fig),
             card("Detection metrics", metrics_fig)),
    card("Confusion matrix",
         card_row(cm_fig,
                  column(header("Saved"), img_cm),
                  column(header("Normalized"), img_cm_norm))),
    card_row(card("Per-class metrics", cls_table),
             card("PR curve", img_pr)),
    card_row(card("F1 curve", img_f1), card("Per-class mAP", bar_fig)),
    sizing_mode="stretch_width")

model_test_page = column(
    page_header("Model Test",
                "Uji gambar dengan preprocessing opsional dan lihat saran dataset."),
    card_row(card("Model & input", infer_run, infer_dev, infer_imgsz, infer_conf,
                  infer_iou, upload, infer_btn),
             card("Detection", infer_img),
             card("Run summary", sum_table, infer_note)),
    card_row(card("Preprocessing steps (select any)", prep_preset, prep_opts,
                  row(prep_gamma, prep_bright), row(prep_contrast, prep_kernel),
                  prep_sharpen, preview_btn),
             card("Before / after preprocessing", prep_preview)),
    card("Detections (percentages)", det_table),
    card_row(card("Raw vs preprocessed (table)", prep_table),
             card("Dataset comparison (percentages)", cmp_table)),
    card("Class dataset table", ds_info_mt, ds_table_mt),
    card("Dataset suggestions", infer_tips),
    sizing_mode="stretch_width")

history_page = column(
    page_header("History & Compare",
                "Bandingkan run lama dan lihat komposisi dataset."),
    card_row(card("Runs", hist_select, card_row(hist_refresh, hist_compare)),
             card("Run summary (percentages)", hist_table)),
    card_row(card("mAP@0.5 comparison", cmp_map50),
             card("mAP@0.5:0.95 comparison", cmp_map5095)),
    card_row(card("Best mAP@0.5 per run", cmp_bar),
             card("Class dataset table", ds_info, ds_table)),
    sizing_mode="stretch_width")

_phase_columns = []
for _phase in ROADMAP:
    _hint_items = "".join(
        f"<li style='margin-bottom:4px;'><b>{html.escape(title)}:</b> "
        f"{html.escape(hint)}</li>" for _, title, hint in _phase["items"])
    _phase_columns.append(card(
        _phase["phase"],
        Div(text=f"<div style='font-size:12px;color:#7f8c8d;margin-bottom:4px;'>"
                 f"{html.escape(_phase['goal'])}</div>"),
        _roadmap_groups[_phase["phase"]],
        Div(text=f"<div style='font-size:12px;color:#555;'><b>What to document</b>"
                 f"<ul style='padding-left:18px;margin:4px 0;'>{_hint_items}</ul></div>")))

_roadmap_rows = []
for _i in range(0, len(_phase_columns), 2):
    _roadmap_rows.append(card_row(*_phase_columns[_i:_i + 2]))

roadmap_page = column(
    page_header("Roadmap",
                "Checklist dokumentasi dengan progres tersimpan dan snapshot proyek."),
    card("Progress", roadmap_progress,
         card_row(roadmap_export, roadmap_refresh, roadmap_reset)),
    card("Current project snapshot", roadmap_snapshot),
    *_roadmap_rows,
    sizing_mode="stretch_width")

PAGES = {
    "overview": overview_page,
    "training": training_page,
    "results": results_page,
    "model_test": model_test_page,
    "history": history_page,
    "roadmap": roadmap_page,
}

# Everything that must be disabled while a training/evaluation/inference job runs.
ALL_LOCKABLE = TRAIN_CONTROLS + [
    upload, infer_btn, preview_btn, eval_btn, load_btn, run_select, split_sel,
    infer_run, infer_dev, infer_imgsz, infer_conf, infer_iou, hist_refresh,
    hist_compare, hist_select, prep_preset, prep_opts, prep_gamma, prep_bright,
    prep_contrast, prep_kernel, prep_sharpen,
]

main_area = column(
    overview_page, training_page, results_page, model_test_page,
    history_page, roadmap_page,
    sizing_mode="stretch_width", styles=PAGE_STYLES)

show_page("overview")
refresh_side_facts()
refresh_overview()
refresh_config_summary()

curdoc().add_root(row(sidebar, main_area, sizing_mode="stretch_width"))
curdoc().title = "Home Inspector - YOLO26 Dashboard"
