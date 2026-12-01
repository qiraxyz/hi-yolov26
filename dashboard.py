# ============================================================
#  HOME INSPECTOR - YOLO26 Dashboard (Bokeh)
#
#  Pages:
#    1. Training Config  - configure and launch training, live log
#    2. Results          - loss/mAP curves, per-class metrics, confusion
#                          matrix, PR/F1 curves, test-set evaluation
#    3. Model Test       - upload an image, run inference, inspect
#                          detections and get dataset improvement hints
#    4. History & Compare- browse past runs, compare 25/50/100-epoch runs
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
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (Button, Checkbox, CheckboxGroup, ColumnDataSource, DataTable,
                          Div, FactorRange, FileInput, LinearColorMapper, MultiSelect,
                          Select, Slider, Spacer, Spinner, TabPanel, TableColumn,
                          Tabs, TextInput)
from bokeh.palettes import Category10, Viridis256
from bokeh.plotting import figure
from bokeh.transform import dodge

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
BASE_DIR    = Path(__file__).resolve().parent
DATA_YAML   = BASE_DIR / "dataset" / "data.yaml"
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
STATE = {"running": False, "inferring": False}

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
_UI = {"val_v": -1, "infer_v": -1}

_DATASET = {"key": None, "counts": {}, "areas": {}, "names": []}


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
        data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
        names = data.get("names", [])
        if isinstance(names, dict):
            names = [names[i] for i in sorted(names)]
        return list(names)
    except Exception:
        return []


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
    """Per-class instance counts and box-area distribution from the labels."""
    names = class_names()
    label_dirs = [BASE_DIR / "dataset" / s / "labels" for s in ("train", "valid", "test")]
    key = tuple((str(d), d.stat().st_mtime) for d in label_dirs if d.exists())
    if not force and _DATASET["key"] == key and _DATASET["counts"]:
        return _DATASET

    counts = {n: 0 for n in names}
    areas = {n: [] for n in names}
    for label_dir in label_dirs:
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
                    counts[names[cid]] += 1
                    areas[names[cid]].append(w * h)

    _DATASET.update(key=key, counts=counts, areas=areas, names=names)
    return _DATASET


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

        model.train(
            data=str(DATA_YAML),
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
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR during training: {exc}")
    finally:
        STATE["running"] = False


# ============================================================
# VALIDATION / TEST CALLBACKS
# ============================================================
def val_worker(run: str, split: str, imgsz: int, device: str):
    try:
        from ultralytics import YOLO
        weights = RUNS_DIR / run / "weights" / "best.pt"
        if not weights.exists():
            weights = RUNS_DIR / run / "weights" / "last.pt"
        if not weights.exists():
            log(f"No weights found for run '{run}'. Train first.")
            return

        log(f"Evaluating {weights.name} on split '{split}' ...")
        model = YOLO(str(weights))
        metrics = model.val(
            data=str(DATA_YAML), split=split, imgsz=imgsz, device=device,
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
            f"<b>Overall ({split}):</b> Precision {box.mp:.3f} &nbsp;|&nbsp; "
            f"Recall {box.mr:.3f} &nbsp;|&nbsp; mAP@0.5 {box.map50:.3f} "
            f"&nbsp;|&nbsp; mAP@0.5:0.95 {box.map:.3f}")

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

        log(f"Evaluation done: P {box.mp:.3f} | R {box.mr:.3f} | "
            f"mAP50 {box.map50:.3f} | mAP50-95 {box.map:.3f}")
    except Exception as exc:  # noqa: BLE001
        log(f"ERROR during validation: {exc}")
        VAL["summary"] = f"<b style='color:#c0392b;'>Evaluation failed: {exc}</b>"
        VAL["version"] += 1
    finally:
        STATE["running"] = False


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


def infer_worker(image_path: Path, run: str, device: str, imgsz: int,
                 conf: float, iou: float):
    try:
        from ultralytics import YOLO
        weights = RUNS_DIR / run / "weights" / "best.pt"
        if not weights.exists():
            weights = RUNS_DIR / run / "weights" / "last.pt"
        if not weights.exists():
            log(f"No weights found for run '{run}'.")
            return

        model = YOLO(str(weights))
        results = model.predict(source=str(image_path), imgsz=imgsz, conf=conf,
                                iou=iou, device=device, verbose=False)
        r = results[0]

        plotted = r.plot()                       # BGR ndarray
        ok, buf = cv2.imencode(".png", plotted)
        if ok:
            INFER["image"] = "data:image/png;base64," + base64.b64encode(buf).decode()

        h, w = r.orig_shape
        rows = []
        counts = {}
        confs = {}
        sizes = {"small": 0, "medium": 0, "large": 0}
        for b in r.boxes:
            cid = int(b.cls[0])
            name = model.names[cid]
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
        INFER["rows"] = rows
        INFER["stats"] = stats
        INFER["det_counts"] = counts
        INFER["avg_conf"] = {k: float(np.mean(v)) for k, v in confs.items()}
        INFER["ds_counts"] = dataset_stats()["counts"]
        INFER["classes"] = sorted(set(list(model.names.values())))
        INFER["suggestions"] = build_suggestions(stats, rows)
        INFER["version"] += 1
        log(f"Inference on {image_path.name}: {len(rows)} object(s) detected.")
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


model_select = Select(title="Model size (YOLO26)", value="yolo26n.pt", width=250,
                      options=[("yolo26n.pt", "yolo26n - nano (fastest)"),
                               ("yolo26s.pt", "yolo26s - small"),
                               ("yolo26m.pt", "yolo26m - medium"),
                               ("yolo26l.pt", "yolo26l - large"),
                               ("yolo26x.pt", "yolo26x - xlarge (most accurate)")])
auto_name    = Checkbox(label="Auto-name run as <model>-<epochs>ep", active=True, width=250)
run_name     = TextInput(title="Run name", value=DEFAULT_RUN, width=250)
device_sel   = Select(title="Device", value="0", width=250,
                      options=[("0", "GPU 0"), ("cpu", "CPU")])
workers_sp   = Spinner(title="Data loader workers", low=0, high=16, step=1, value=2, width=110)
seed_sp      = Spinner(title="Seed", low=0, step=1, value=42, width=110)
cache_sel    = Select(title="Dataset cache", value="none", width=250,
                      options=[("none", "None (lowest RAM, GPU-bound)"),
                               ("disk", "Disk cache"),
                               ("ram", "RAM cache (fast, high RAM)")])
amp_cb       = Checkbox(label="AMP (mixed precision, recommended)", active=True, width=250)

epochs_sl    = Slider(title="Epochs", start=10, end=500, step=5, value=100)
imgsz_sl     = Slider(title="Image size (px)", start=320, end=1280, step=32, value=640)
batch_sl     = Slider(title="Batch size", start=1, end=64, step=1, value=16)
patience_sl  = Slider(title="Early stopping patience", start=0, end=100, step=1, value=30)

optimizer_sel = Select(title="Optimizer", value="auto", width=250,
                       options=["auto", "SGD", "Adam", "AdamW", "Adamax", "NAdam", "RAdam", "RMSProp"])
lr0_sp       = Spinner(title="Initial learning rate (lr0)", low=0.0, high=0.1, step=0.001,
                       value=0.01, width=150)

degrees_sl   = Slider(title="Augmentation: rotation (deg)", start=0, end=45, step=1, value=10)
scale_sl     = Slider(title="Augmentation: scale +-", start=0, end=1, step=0.05, value=0.5)
fliplr_sl    = Slider(title="Augmentation: horizontal flip (prob.)", start=0, end=1,
                      step=0.05, value=0.5)
mosaic_sl    = Slider(title="Mosaic (prob.)", start=0, end=1, step=0.05, value=1.0)
mixup_sl     = Slider(title="MixUp (prob.)", start=0, end=1, step=0.05, value=0.0)

start_btn    = Button(label="Start training", button_type="danger", width=250)
gpu_preset   = Button(label="Apply GPU-bound preset", button_type="default", width=250)
status_div   = Div(text="", width=520)
log_div      = Div(text=render_log(), height=430, width=560,
                   styles={"overflow-y": "auto", "background": "#111",
                           "color": "#c8ffc8", "padding": "10px",
                           "border-radius": "6px"})

TRAIN_CONTROLS = [model_select, auto_name, run_name, device_sel, workers_sp,
                  seed_sp, cache_sel, amp_cb, epochs_sl, imgsz_sl, batch_sl,
                  patience_sl, optimizer_sel, lr0_sp, degrees_sl, scale_sl,
                  fliplr_sl, mosaic_sl, mixup_sl, start_btn, gpu_preset]


# ============================================================
# RESULTS TAB WIDGETS
# ============================================================
run_select    = Select(title="Run", value=DEFAULT_RUN, width=280, options=[DEFAULT_RUN])
split_sel     = Select(title="Split", value="val", width=110,
                       options=[("val", "valid"), ("test", "test")])
eval_btn      = Button(label="Run evaluation", button_type="success", width=140)
load_btn      = Button(label="Load results.csv", button_type="primary", width=150)
kpi_div       = Div(text="<i>No results loaded yet.</i>", sizing_mode="stretch_width")
val_summary   = Div(text="", sizing_mode="stretch_width")

cls_src = ColumnDataSource(dict(cls=[], precision=[], recall=[], map50=[], map5095=[]))
cls_table = DataTable(source=cls_src, width=520, height=260, reorderable=False,
                      columns=[TableColumn(field="cls", title="Class"),
                               TableColumn(field="precision", title="Precision", width=100),
                               TableColumn(field="recall", title="Recall", width=90),
                               TableColumn(field="map50", title="mAP@0.5", width=100),
                               TableColumn(field="map5095", title="mAP@0.5:0.95", width=120)])

img_cm      = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")
img_cm_norm = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")
img_pr      = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")
img_f1      = Div(text="<i>No image yet.</i>", sizing_mode="stretch_width")


# ============================================================
# MODEL TEST TAB WIDGETS
# ============================================================
infer_run   = Select(title="Model / run", value=DEFAULT_RUN, width=280, options=[DEFAULT_RUN])
infer_dev   = Select(title="Device", value="0", width=140, options=[("0", "GPU 0"), ("cpu", "CPU")])
infer_imgsz = Slider(title="Image size", start=320, end=1280, step=32, value=640, width=280)
infer_conf  = Slider(title="Confidence threshold", start=0.05, end=0.9, step=0.05, value=0.25, width=280)
infer_iou   = Slider(title="NMS IoU threshold", start=0.1, end=0.9, step=0.05, value=0.45, width=280)
upload      = FileInput(accept="image/*", width=280)
infer_btn   = Button(label="Run detection", button_type="success", width=280)

infer_img   = Div(text="<i>Upload an image, then click Run detection.</i>",
                  sizing_mode="stretch_width")
infer_stats = Div(text="", sizing_mode="stretch_width")
infer_tips  = Div(text="", sizing_mode="stretch_width")
det_src = ColumnDataSource(dict(cls=[], conf=[], size=[], area=[], x1=[], y1=[], x2=[], y2=[]))
det_table = DataTable(source=det_src, height=220, sizing_mode="stretch_width", reorderable=False,
                      columns=[TableColumn(field="cls", title="Class"),
                               TableColumn(field="conf", title="Conf", width=80),
                               TableColumn(field="size", title="Size", width=80),
                               TableColumn(field="area", title="Area %", width=80),
                               TableColumn(field="x1", title="x1", width=70),
                               TableColumn(field="y1", title="y1", width=70),
                               TableColumn(field="x2", title="x2", width=70),
                               TableColumn(field="y2", title="y2", width=70)])

cmp_src = ColumnDataSource(dict(cls=[], dataset=[], detected=[], avg_conf=[]))
cmp_table = DataTable(source=cmp_src, height=220, width=520, reorderable=False,
                      columns=[TableColumn(field="cls", title="Class"),
                               TableColumn(field="dataset", title="Dataset instances", width=140),
                               TableColumn(field="detected", title="Detected here", width=120),
                               TableColumn(field="avg_conf", title="Avg conf", width=90)])


# ============================================================
# HISTORY TAB WIDGETS
# ============================================================
hist_select = MultiSelect(title="Runs to compare", size=8, width=280,
                          options=list_runs() or [DEFAULT_RUN], value=[])
hist_refresh = Button(label="Refresh runs", button_type="default", width=140)
hist_compare = Button(label="Compare selected", button_type="primary", width=160)

hist_src = ColumnDataSource(dict(run=[], epochs=[], best_map50=[], best_map5095=[],
                                 precision=[], recall=[], train_min=[]))
hist_table = DataTable(source=hist_src, height=260, sizing_mode="stretch_width", reorderable=False,
                       columns=[TableColumn(field="run", title="Run", width=220),
                                TableColumn(field="epochs", title="Epochs", width=80),
                                TableColumn(field="best_map50", title="Best mAP@0.5", width=120),
                                TableColumn(field="best_map5095", title="Best mAP@0.5:0.95", width=140),
                                TableColumn(field="precision", title="Precision", width=100),
                                TableColumn(field="recall", title="Recall", width=90),
                                TableColumn(field="train_min", title="Train (min)", width=100)])

ds_src = ColumnDataSource(dict(cls=[], instances=[], share=[], avg_area=[]))
ds_table = DataTable(source=ds_src, height=200, width=520, reorderable=False,
                     columns=[TableColumn(field="cls", title="Class"),
                              TableColumn(field="instances", title="Instances", width=100),
                              TableColumn(field="share", title="Share", width=80),
                              TableColumn(field="avg_area", title="Avg box area %", width=130)])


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
    _cb = CheckboxGroup(labels=_labels, active=_active, width=470)
    _roadmap_groups[_phase["phase"]] = _cb
    _roadmap_ids[_phase["phase"]] = _ids

roadmap_progress = Div(sizing_mode="stretch_width")
roadmap_snapshot = Div(sizing_mode="stretch_width")
roadmap_reset = Button(label="Reset checklist", button_type="warning", width=150)
roadmap_export = Button(label="Export checklist (.md)", button_type="primary", width=190)
roadmap_refresh = Button(label="Refresh snapshot", button_type="default", width=160)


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
                         f"{row_data['best_map50']:.3f}, "
                         f"mAP@0.5:0.95 {row_data['best_map5095']:.3f}, "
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
    }


def start_training(event):
    if STATE["running"]:
        log("A job is already running.")
        return
    if not DATA_YAML.exists():
        log(f"ERROR: dataset config not found: {DATA_YAML}")
        return

    cfg = collect_config()
    for key in ("epochs", "box", "cls", "l1", "map50", "map5095", "precision", "recall"):
        LIVE[key] = []
    LIVE["best_map50"] = 0.0

    STATE["running"] = True
    for w in TRAIN_CONTROLS:
        w.disabled = True
    threading.Thread(target=train_worker, args=(cfg,), daemon=True).start()


def apply_gpu_preset(event):
    batch_sl.value = 16
    imgsz_sl.value = 640
    workers_sp.value = 2
    cache_sel.value = "none"
    amp_cb.active = True
    log("GPU-bound preset applied: batch 16, imgsz 640, workers 2, cache none, AMP on.")


def start_validation(event):
    if STATE["running"]:
        log("A job is already running.")
        return
    STATE["running"] = True
    eval_btn.disabled = True
    threading.Thread(target=val_worker,
                     args=(run_select.value, split_sel.value,
                           int(imgsz_sl.value), device_sel.value),
                     daemon=True).start()


def load_run_results():
    """Populate the statistics charts from an existing run's results.csv."""
    df = read_results(run_select.value)
    if df is None:
        log(f"results.csv not found for run '{run_select.value}'.")
        kpi_div.text = (f"<i style='color:#c0392b;'>No results.csv for run "
                        f"'{run_select.value}'. Train first or pick another run.</i>")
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
    kpi_div.text = (
        f"<div style='display:flex;gap:24px;flex-wrap:wrap;font-size:14px;'>"
        f"<div><b>Run</b><br>{run_select.value}</div>"
        f"<div><b>Epochs</b><br>{n}</div>"
        f"<div><b>Best mAP@0.5</b><br>{LIVE['best_map50']:.3f}</div>"
        f"<div><b>Last mAP@0.5</b><br>{'-' if m50 is None else f'{m50:.3f}'}</div>"
        f"<div><b>Last mAP@0.5:0.95</b><br>{'-' if m5095 is None else f'{m5095:.3f}'}</div>"
        f"<div><b>Precision</b><br>{'-' if prec is None else f'{prec:.3f}'}</div>"
        f"<div><b>Recall</b><br>{'-' if rec is None else f'{rec:.3f}'}</div>"
        f"</div>")
    log(f"Loaded {n} epochs from {run_select.value}/results.csv.")


def load_results_clicked(event):
    if not STATE["running"]:
        load_run_results()


def upload_selected(attr, old, new):
    if not new:
        return
    if STATE["inferring"]:
        log("Inference already running.")
        return
    if not upload.filename:
        return
    path = decode_upload(new, upload.filename)
    log(f"Uploaded image saved: {path.name} ({path.stat().st_size / 1024:.0f} KB)")
    INFER["image"] = ""
    INFER["suggestions"] = ["Image received. Click <b>Run detection</b> to process it."]
    INFER["version"] += 1


def run_inference(event):
    if STATE["inferring"]:
        log("Inference already running.")
        return
    files = list(UPLOAD_DIR.glob("upload_*"))
    if not files:
        infer_tips.text = "<b style='color:#c0392b;'>Upload an image first.</b>"
        return
    path = max(files, key=lambda p: p.stat().st_mtime)
    STATE["inferring"] = True
    infer_btn.disabled = True
    threading.Thread(target=infer_worker,
                     args=(path, infer_run.value, infer_dev.value,
                           int(infer_imgsz.value), float(infer_conf.value),
                           float(infer_iou.value)),
                     daemon=True).start()


def refresh_history():
    runs = list_runs()
    rows = [run_row(r) for r in runs]
    rows = [r for r in rows if r]
    rows.sort(key=lambda r: r["run"])
    HIST["summary"] = rows
    HIST["dirty"] = False

    if rows:
        hist_src.data = {k: [r[k] for r in rows] for k in rows[0]}
        # show every run's best score immediately in the comparison bar chart
        cmp_bar_src.data = dict(run=[r["run"] for r in rows],
                                best=[r["best_map50"] for r in rows])
        cmp_bar.x_range.factors = [r["run"] for r in rows]
    else:
        hist_src.data = dict(run=[], epochs=[], best_map50=[], best_map5095=[],
                             precision=[], recall=[], train_min=[])

    ds = dataset_stats()
    total = sum(ds["counts"].values()) or 1
    ds_src.data = dict(
        cls=ds["names"],
        instances=[ds["counts"].get(n, 0) for n in ds["names"]],
        share=[f"{ds['counts'].get(n, 0) / total:.1%}" for n in ds["names"]],
        avg_area=[f"{100 * float(np.mean(ds['areas'][n])):.2f}" if ds["areas"].get(n) else "-"
                  for n in ds["names"]])


def refresh_clicked(event):
    refresh_run_options()
    refresh_history()
    log("Run list refreshed.")


def compare_clicked(event):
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
    if new:
        load_run_results()


# Wire events
start_btn.on_click(start_training)
gpu_preset.on_click(apply_gpu_preset)
eval_btn.on_click(start_validation)
load_btn.on_click(load_results_clicked)
run_select.on_change("value", run_selection_changed)
hist_refresh.on_click(refresh_clicked)
hist_compare.on_click(compare_clicked)
upload.on_change("value", upload_selected)
infer_btn.on_click(run_inference)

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
    # status badge
    if STATE["running"]:
        status_div.text = "<span style='color:#b7950b;font-weight:bold;'>&#9679; Job running...</span>"
    else:
        for w in TRAIN_CONTROLS:
            w.disabled = False
        eval_btn.disabled = False
        status_div.text = "<span style='color:#1e8449;font-weight:bold;'>&#9679; Ready</span>"

    infer_btn.disabled = STATE["inferring"]

    push_live_data()
    if LIVE["epochs"]:
        last = LIVE["epochs"][-1]
        status_div.text += (f" &nbsp; <b>Epoch:</b> {last} "
                            f"&nbsp; <b>Best mAP@0.5:</b> {LIVE['best_map50']:.3f}")

    log_div.text = render_log()

    if VAL["version"] != _UI["val_v"]:
        _UI["val_v"] = VAL["version"]
        val_summary.text = VAL["summary"]
        if VAL["labels"]:
            cls_src.data = dict(cls=VAL["labels"], precision=VAL["precision"],
                                recall=VAL["recall"],
                                map50=VAL["map50"] or [0] * len(VAL["labels"]),
                                map5095=VAL["map5095"] or [0] * len(VAL["labels"]))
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
            conf=[round(r["conf"], 3) for r in rows],
            size=[r["size"] for r in rows],
            area=[round(r["area"], 2) for r in rows],
            x1=[round(r["x1"]) for r in rows],
            y1=[round(r["y1"]) for r in rows],
            x2=[round(r["x2"]) for r in rows],
            y2=[round(r["y2"]) for r in rows],
        )

        s = INFER["stats"]
        if s:
            infer_stats.text = (
                f"<b>Detected:</b> {s.get('total', 0)} object(s) &nbsp;|&nbsp; "
                f"<b>Avg confidence:</b> {s.get('avg_conf', 0):.2f} &nbsp;|&nbsp; "
                f"<b>Small/Medium/Large:</b> {s.get('small', 0)} / "
                f"{s.get('medium', 0)} / {s.get('large', 0)} &nbsp;|&nbsp; "
                f"<b>Image:</b> {s.get('width', 0)}x{s.get('height', 0)}")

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
        cmp_src.data = dict(
            cls=classes,
            dataset=[ds_counts.get(c, 0) for c in classes],
            detected=[det_counts.get(c, 0) for c in classes],
            avg_conf=[f"{avg_conf.get(c, 0):.2f}" if c in det_counts else "-" for c in classes],
        )

    if HIST["dirty"]:
        refresh_history()
        refresh_run_options()


curdoc().add_periodic_callback(refresh_ui, 1000)

# ============================================================
# LAYOUT
# ============================================================
config_tab = TabPanel(child=column(
    row(
        column(header("Model"), model_select, auto_name, run_name, device_sel,
               row(workers_sp, seed_sp), header("Runtime (GPU-bound)"),
               cache_sel, amp_cb, gpu_preset),
        column(header("Schedule"), epochs_sl, imgsz_sl, batch_sl, patience_sl,
               header("Optimization"), optimizer_sel, lr0_sp),
        Spacer(width=18),
        column(header("Augmentation"), degrees_sl, scale_sl, fliplr_sl,
               mosaic_sl, mixup_sl),
        Spacer(width=18),
        column(header("Run"), start_btn, status_div, header("Console log"), log_div),
    ),
), title="Training Config")

results_tab = TabPanel(child=column(
    row(run_select, split_sel, row(eval_btn, load_btn)),
    kpi_div,
    val_summary,
    row(loss_fig, metrics_fig, sizing_mode="stretch_width"),
    row(cm_fig, column(header("Confusion matrix (saved)"), img_cm,
                       header("Normalized"), img_cm_norm)),
    row(column(header("Per-class metrics"), cls_table),
        column(header("PR curve"), img_pr),
        column(header("F1 curve"), img_f1)),
    bar_fig,
    sizing_mode="stretch_width",
), title="Results")

inference_tab = TabPanel(child=column(
    row(
        column(header("Model & input"), infer_run, infer_dev, infer_imgsz,
               infer_conf, infer_iou, upload, infer_btn),
        Spacer(width=18),
        column(header("Detection"), infer_img, infer_stats),
    ),
    row(column(header("Detections"), det_table, sizing_mode="stretch_width"),
        column(header("Dataset comparison"), cmp_table)),
    infer_tips,
    sizing_mode="stretch_width",
), title="Model Test")

history_tab = TabPanel(child=column(
    row(column(header("Runs"), hist_select, row(hist_refresh, hist_compare)),
        column(header("Run summary"), hist_table, sizing_mode="stretch_width")),
    row(cmp_map50, cmp_map5095, sizing_mode="stretch_width"),
    row(cmp_bar, column(header("Dataset composition"), ds_table)),
    sizing_mode="stretch_width",
), title="History & Compare")

_phase_columns = []
for _phase in ROADMAP:
    _hint_items = "".join(
        f"<li style='margin-bottom:4px;'><b>{html.escape(title)}:</b> "
        f"{html.escape(hint)}</li>" for _, title, hint in _phase["items"])
    _phase_columns.append(column(
        Div(text=f"<h3 style='margin:4px 0 2px 0;color:#2c3e50;'>{_phase['phase']}</h3>"
                 f"<div style='font-size:12px;color:#7f8c8d;margin-bottom:4px;'>"
                 f"{html.escape(_phase['goal'])}</div>"),
        _roadmap_groups[_phase["phase"]],
        Div(text=f"<div style='font-size:12px;color:#555;'><b>What to document</b>"
                 f"<ul style='padding-left:18px;margin:4px 0;'>{_hint_items}</ul></div>"),
        width=500,
    ))

_roadmap_rows = []
for _i in range(0, len(_phase_columns), 2):
    _pair = _phase_columns[_i:_i + 2]
    _roadmap_rows.append(row(*_pair, sizing_mode="stretch_width"))

roadmap_tab = TabPanel(child=column(
    row(roadmap_progress, sizing_mode="stretch_width"),
    row(roadmap_export, roadmap_refresh, roadmap_reset),
    roadmap_snapshot,
    Div(text="<hr style='border:none;border-top:1px solid #ecf0f1;margin:10px 0;'>"),
    *_roadmap_rows,
    sizing_mode="stretch_width",
), title="Roadmap")

curdoc().add_root(Tabs(tabs=[config_tab, results_tab, inference_tab, history_tab,
                             roadmap_tab]))
curdoc().title = "Home Inspector - YOLO26 Dashboard"
