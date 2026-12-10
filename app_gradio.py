"""Gradio demo for the Home Inspector YOLO26 model.

Upload an image or a video and inspect the annotated result, detection table,
dataset comparison and dataset-improvement suggestions.

Run:
    python app_gradio.py                  # http://127.0.0.1:7860
    python app_gradio.py --port 8080 --open
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import threading
import time
import uuid
import webbrowser
from collections import Counter
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import yaml

from balance_dataset import balance_dataset, count_instances, format_report, load_yaml_names

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs" / "detect"
DATA_YAML = BASE_DIR / "dataset" / "data.yaml"
MEDIA_DIR = BASE_DIR / "temp_uploads" / "gradio"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

MAX_VIDEO_FRAMES = 900          # longer videos are sampled down to this many frames
FFMPEG = shutil.which("ffmpeg")  # used to encode a browser-friendly H.264 MP4

_models: dict[str, tuple[float, object]] = {}
_model_lock = threading.Lock()
_infer_lock = threading.Lock()          # serialize GPU work between image/video
_dataset_cache: dict = {"key": None, "counts": {}, "names": []}


# ------------------------------------------------------------
# Model / dataset helpers
# ------------------------------------------------------------
def class_names() -> list[str]:
    try:
        data = yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))
        names = data.get("names", [])
        if isinstance(names, dict):
            names = [names[i] for i in sorted(names)]
        return list(names)
    except Exception:
        return []


def dataset_counts() -> dict:
    """Instance count per class across train/valid/test labels (cached)."""
    names = class_names()
    dirs = [BASE_DIR / "dataset" / s / "labels" for s in ("train", "valid", "test")]
    key = tuple((str(d), d.stat().st_mtime) for d in dirs if d.exists())
    if key == _dataset_cache["key"] and _dataset_cache["counts"]:
        return _dataset_cache

    counts = {n: 0 for n in names}
    for folder in dirs:
        for txt in folder.glob("*.txt"):
            try:
                lines = txt.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    cid = int(float(parts[0]))
                except ValueError:
                    continue
                if 0 <= cid < len(names):
                    counts[names[cid]] += 1
    _dataset_cache.update(key=key, counts=counts, names=names)
    return _dataset_cache


def list_models() -> list[dict]:
    models = []
    if RUNS_DIR.exists():
        for run in sorted(RUNS_DIR.iterdir()):
            weights = run / "weights" / "best.pt"
            if weights.exists():
                models.append({
                    "name": run.name,
                    "size_mb": round(weights.stat().st_size / (1024 * 1024), 1),
                    "mtime": weights.stat().st_mtime,
                })
    models.sort(key=lambda m: -m["mtime"])
    return models


def weights_path(run: str | None) -> Path:
    models = list_models()
    name = run or (models[0]["name"] if models else None)
    if not name:
        raise gr.Error("Belum ada bobot model. Jalankan training dulu sampai "
                       "runs/detect/<run>/weights/best.pt tersedia.")
    path = RUNS_DIR / name / "weights" / "best.pt"
    if not path.exists():
        raise gr.Error(f"Bobot untuk run '{name}' tidak ditemukan.")
    return path


def get_model(run: str | None):
    path = weights_path(run)
    with _model_lock:
        cached = _models.get(str(path))
        mtime = path.stat().st_mtime
        if cached and cached[0] == mtime:
            return cached[1]
        from ultralytics import YOLO
        model = YOLO(str(path))
        _models[str(path)] = (mtime, model)
        return model


def device_label() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        return "CPU"
    except Exception:
        return "unknown"


def device_arg() -> str:
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def model_names(model) -> list[str]:
    return [model.names[i] for i in sorted(model.names)]


# ------------------------------------------------------------
# Image helpers
# ------------------------------------------------------------
def to_bgr(image) -> np.ndarray:
    """Convert a Gradio image (RGB numpy or PIL) into a contiguous BGR array."""
    if image is None:
        raise gr.Error("Upload gambar dulu sebelum menjalankan deteksi.")
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    else:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(arr)


def plot_rgb(result) -> np.ndarray:
    """Ultralytics returns BGR frames; Gradio expects RGB."""
    return cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)


def summarize(result, names: list[str]) -> tuple[list[list], dict]:
    h, w = result.orig_shape
    rows: list[list] = []
    counts: Counter = Counter()
    sizes = {"small": 0, "medium": 0, "large": 0}
    confs: list[float] = []
    for box in result.boxes:
        name = names[int(box.cls[0])]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        area = (x2 - x1) * (y2 - y1) / (w * h)
        size = "small" if area < 0.02 else ("medium" if area < 0.10 else "large")
        sizes[size] += 1
        counts[name] += 1
        confs.append(conf)
        rows.append([name, round(conf, 3), size, round(area * 100, 2),
                     round(x1), round(y1), round(x2), round(y2)])
    rows.sort(key=lambda r: r[1], reverse=True)
    stats = {
        "total": len(rows),
        "avg_conf": round(float(np.mean(confs)), 3) if confs else 0.0,
        "width": w, "height": h, **sizes,
    }
    stats["counts"] = counts
    return rows, stats


def build_suggestions(stats: dict, rows: list[list], names: list[str]) -> str:
    """Short dataset feedback based on detections vs dataset composition."""
    ds = dataset_counts()
    counts = ds["counts"]
    total_ds = sum(counts.values()) or 1
    det_counts = Counter(r[0] for r in rows)
    total_det = len(rows)
    tips: list[str] = []

    if stats["total"] == 0:
        return ("- Tidak ada objek terdeteksi. Coba turunkan confidence threshold, "
                "atau tambahkan gambar yang mirip ke dataset.")

    if stats["avg_conf"] < 0.5:
        tips.append(f"Rata-rata confidence rendah ({stats['avg_conf']:.2f}). Tambahkan "
                    "variasi pencahayaan, sudut, dan latar untuk kelas yang terdeteksi.")

    missing = [n for n in names if n not in det_counts]
    if missing:
        tips.append("Tidak terdeteksi pada gambar ini: " + ", ".join(missing) +
                    ". Jika seharusnya ada, cek keseimbangan kelas dan threshold.")

    if stats["total"] and stats["small"] / stats["total"] > 0.35:
        tips.append(f"{stats['small']} dari {stats['total']} deteksi berukuran kecil "
                    "(<2% area gambar). Gunakan imgsz lebih besar (960/1280) atau "
                    "tambahkan gambar objek berjarak jauh.")

    for name in names:
        count = counts.get(name, 0)
        if count < 150:
            tips.append(f"Kelas '{name}' hanya punya {count} instance di dataset "
                        f"(total {total_ds}); tambah data atau augmentasi terarah.")
        share_ds = count / total_ds
        share_det = det_counts.get(name, 0) / total_det if total_det else 0
        if total_det >= 5 and abs(share_det - share_ds) > 0.30:
            tips.append(f"Proporsi deteksi '{name}' ({share_det:.0%}) berbeda jauh dari "
                        f"proporsi dataset ({share_ds:.0%}); kemungkinan bias kelas.")

    if not tips:
        tips.append("Hasil deteksi konsisten dengan komposisi dataset.")
    return "\n".join(f"- {t}" for t in tips)


def chips_html(items: list[tuple[str, object]]) -> str:
    cells = "".join(
        f'<div class="hi-chip"><span>{label}</span><b>{value}</b></div>'
        for label, value in items
    )
    return f'<div class="hi-stats">{cells}</div>'


# ------------------------------------------------------------
# Image callback
# ------------------------------------------------------------
def detect_image(image, run, conf, iou, imgsz):
    frame = to_bgr(image)
    model = get_model(run)
    names = model_names(model)
    started = time.perf_counter()
    with _infer_lock:
        result = model.predict(source=frame, conf=float(conf), iou=float(iou),
                               imgsz=int(imgsz), device=device_arg(), verbose=False)[0]
    elapsed = (time.perf_counter() - started) * 1000

    rows, stats = summarize(result, names)
    ds = dataset_counts()
    comparison = []
    for name in names:
        det = [r for r in rows if r[0] == name]
        comparison.append([
            name,
            ds["counts"].get(name, 0),
            len(det),
            round(float(np.mean([r[1] for r in det])), 2) if det else None,
        ])

    stats_html = chips_html([
        ("Objek terdeteksi", stats["total"]),
        ("Rata-rata conf", f"{stats['avg_conf']:.2f}"),
        ("Kecil / sedang / besar", f"{stats['small']} / {stats['medium']} / {stats['large']}"),
        ("Resolusi", f"{stats['width']} x {stats['height']}"),
        ("Waktu inferensi", f"{elapsed:.0f} ms"),
    ])
    return (plot_rgb(result), stats_html, rows, comparison,
            build_suggestions(stats, rows, names))


# ------------------------------------------------------------
# Video callback
# ------------------------------------------------------------
def _start_ffmpeg(path: Path, width: int, height: int, fps: float):
    """Start ffmpeg reading raw BGR frames from stdin.

    Returns (process, (log_handle, log_path)) or (None, None) when ffmpeg is not
    available. Logs go to a file so a full stderr pipe can never block the writer.
    """
    if not FFMPEG:
        return None, None
    log_path = path.with_suffix(".ffmpeg.log")
    handle = open(log_path, "wb")
    command = [
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=handle)
    return process, (handle, log_path)


def _video_source(value) -> Path:
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not value:
        raise gr.Error("Upload video dulu sebelum memproses.")
    path = Path(value)
    if not path.exists():
        raise gr.Error("File video tidak ditemukan.")
    return path


def process_video(video, run, conf, iou, imgsz, progress=gr.Progress()):
    source = _video_source(video)
    model = get_model(run)
    names = model_names(model)
    out_path = MEDIA_DIR / f"{uuid.uuid4().hex[:12]}.mp4"

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise gr.Error("Video tidak bisa dibuka. Coba format MP4/H.264.")

    proc = None
    ff_log = None
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if not (1 <= fps <= 240):
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        rotation = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0)
        stride = max(1, math.ceil(total / MAX_VIDEO_FRAMES)) if total else 1
        out_fps = max(1.0, fps / stride)
        expected = math.ceil(total / stride) if total else 0

        counts: Counter = Counter()
        confs: list[float] = []
        times: list[float] = []
        done = 0
        frame_index = 0
        first = True
        started = time.perf_counter()
        progress(0.0, desc="Membaca video")

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % stride:
                frame_index += 1
                continue
            frame_index += 1

            if rotation == 90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif rotation == 180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif rotation == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

            t0 = time.perf_counter()
            with _infer_lock:
                result = model.predict(source=frame, conf=float(conf), iou=float(iou),
                                       imgsz=int(imgsz), device=device_arg(),
                                       verbose=False)[0]
            times.append((time.perf_counter() - t0) * 1000)

            for box in result.boxes:
                counts[names[int(box.cls[0])]] += 1
                confs.append(float(box.conf[0]))

            annotated = np.ascontiguousarray(result.plot())

            if first:
                height, width = annotated.shape[:2]
                proc, ff_log = _start_ffmpeg(out_path, width, height, out_fps)
                if proc is None:
                    writer = cv2.VideoWriter(str(out_path),
                                             cv2.VideoWriter_fourcc(*"mp4v"),
                                             out_fps, (width, height))
                    if not writer.isOpened():
                        raise gr.Error("Gagal memulai penulisan video.")
                first = False

            if proc is not None:
                proc.stdin.write(annotated.tobytes())
            else:
                writer.write(annotated)

            done += 1
            if expected:
                progress(min(0.99, done / expected),
                         desc=f"Memproses frame {done}/{expected}")
            else:
                progress(0.5, desc=f"Memproses frame {done}")

        if first:
            raise gr.Error("Tidak ada frame yang bisa dibaca dari video.")

        encode_error = None
        if proc is not None:
            try:
                proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
            code = proc.wait()
            handle, log_path = ff_log
            handle.close()
            if code != 0:
                encode_error = (log_path.read_text(encoding="utf-8", errors="ignore").strip()
                                or f"ffmpeg exited with code {code}")
            log_path.unlink(missing_ok=True)
            proc = None
        if writer is not None:
            writer.release()
        if encode_error:
            raise gr.Error(f"Encoding video gagal: {encode_error}")

        elapsed = time.perf_counter() - started
        stats_html = chips_html([
            ("Total objek", int(sum(counts.values()))),
            ("Frame diproses", done),
            ("Rata-rata conf", f"{np.mean(confs):.2f}" if confs else "-"),
            ("Inferensi / frame", f"{np.mean(times):.0f} ms" if times else "-"),
            ("Durasi hasil", f"{done / out_fps:.1f} s"),
            ("Ukuran file", f"{out_path.stat().st_size / (1024 * 1024):.2f} MB"),
            ("Waktu proses", f"{elapsed:.0f} s"),
        ])
        per_class = [[name, counts.get(name, 0)] for name in names]
        progress(1.0, desc="Selesai")
        return str(out_path), stats_html, per_class
    finally:
        cap.release()
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if ff_log is not None:
                try:
                    ff_log[0].close()
                except OSError:
                    pass
                ff_log[1].unlink(missing_ok=True)


# ------------------------------------------------------------
# Auto-balance dataset
# ------------------------------------------------------------
def _parse_target(mode: str, custom_value):
    if mode == "Auto (samakan ke max kelas)":
        return "auto"
    # custom number
    try:
        v = int(float(custom_value))
    except (TypeError, ValueError):
        return "auto"
    return max(0, v)


def run_auto_balance(source_dir, output_mode_label, output_name,
                     do_train, do_valid, do_test,
                     train_mode, train_custom,
                     valid_mode, valid_custom,
                     test_mode, test_custom,
                     seed, max_mult):
    src = Path(source_dir).expanduser()
    if not src.is_absolute():
        src = (BASE_DIR / src).resolve()
    if not src.exists():
        raise gr.Error(f"Folder dataset tidak ditemukan: {src}")

    splits = []
    if do_train:
        splits.append("train")
    if do_valid:
        splits.append("valid")
    if do_test:
        splits.append("test")
    if not splits:
        raise gr.Error("Pilih minimal satu split (train/valid/test).")

    output_mode = "temporary" if "Temporary" in str(output_mode_label) else "child"

    split_targets = {}
    if "train" in splits:
        split_targets["train"] = _parse_target(train_mode, train_custom)
    if "valid" in splits:
        split_targets["valid"] = _parse_target(valid_mode, valid_custom)
    if "test" in splits:
        split_targets["test"] = _parse_target(test_mode, test_custom)

    try:
        report = balance_dataset(
            source_dir=src,
            output_mode=output_mode,
            output_name=(output_name or "").strip() or None,
            splits=splits,
            split_targets=split_targets,
            seed=int(seed),
            max_multiplier=int(max_mult),
            base_dir=BASE_DIR,
        )
    except Exception as e:
        raise gr.Error(f"Gagal balance dataset: {e}") from e

    # Build summary table rows
    rows = []
    for split, res in report.get("splits", {}).items():
        status = res.get("status", "-")
        for n in report["names"]:
            b = res.get("before", {}).get(n, 0)
            t = res.get("target", {}).get(n, 0)
            a = res.get("after", {}).get(n, 0)
            g = res.get("generated_instances", {}).get(n, 0)
            rows.append([split, n, b, t, a, g, status])

    text = format_report(report)
    return text, rows, str(report["output"])


def preview_dataset_counts(source_dir):
    src = Path(source_dir).expanduser()
    if not src.is_absolute():
        src = (BASE_DIR / src).resolve()
    if not src.exists():
        raise gr.Error(f"Folder dataset tidak ditemukan: {src}")
    data_yaml = src / "data.yaml"
    names = load_yaml_names(data_yaml) if data_yaml.exists() else []
    if not names:
        # infer
        found = set()
        for split in ["train", "valid", "test"]:
            ld = src / split / "labels"
            if ld.exists():
                for t in ld.glob("*.txt"):
                    for line in t.read_text(encoding="utf-8", errors="ignore").splitlines():
                        parts = line.split()
                        if len(parts) == 5:
                            try:
                                found.add(int(float(parts[0])))
                            except ValueError:
                                pass
        names = [f"class_{i}" for i in range(max(found) + 1)] if found else []
    rows = []
    summary_lines = []
    for split in ["train", "valid", "test"]:
        ld = src / split / "labels"
        id_ = src / split / "images"
        if not ld.exists():
            continue
        counts = count_instances(ld, names) if names else {}
        img_count = len([p for p in id_.glob("*") if p.is_file()]) if id_.exists() else 0
        total = sum(counts.values())
        vals = list(counts.values())
        mn, mx = (min(vals), max(vals)) if vals else (0, 0)
        balanced = (mn == mx) and total > 0
        status = "BALANCED" if balanced else ("NO DATA" if total == 0 else "IMBALANCED")
        ratio = (mn / mx) if mx else 0
        summary_lines.append(
            f"**{split}**: images={img_count} | instances={total} | status={status} | min/max={mn}/{mx} | ratio={ratio:.2f} | per-class={counts}"
        )
        for n in names:
            rows.append([split, n, counts.get(n, 0), total, status])
    if not rows:
        return [["-", "(tidak ada data)", 0, 0, "NO DATA"]], "Tidak ada data ditemukan."
    return rows, "\n\n".join(summary_lines)


# ------------------------------------------------------------
# UI
# ------------------------------------------------------------
CSS = """
.hi-stats { display: flex; flex-wrap: wrap; gap: 10px; margin: 6px 0 2px; }
.hi-chip {
  background: #fff; border: 1px solid #e2e8f0; border-radius: 12px;
  padding: 10px 14px; min-width: 118px;
  box-shadow: 0 6px 18px rgba(15, 23, 42, .05);
}
.hi-chip span {
  display: block; font-size: 11px; color: #64748b;
  text-transform: uppercase; letter-spacing: .4px;
}
.hi-chip b { font-size: 17px; color: #0f172a; }
.hi-hero h1 { margin-bottom: 2px; }
.hi-hero p { color: #64748b; margin-top: 0; }
"""


def build_ui() -> gr.Blocks:
    models = list_models()
    names = class_names()
    choices = [m["name"] for m in models]
    default_model = choices[0] if choices else None
    device = device_label()

    with gr.Blocks(title="Home Inspector - YOLO26") as demo:
        gr.Markdown(
            f"""
            <div class="hi-hero">
              <h1>Home Inspector &mdash; YOLO26</h1>
              <p>Deteksi cacat bangunan: <b>{', '.join(names) or 'crack, hole, leak, mold'}</b></p>
              <p>Device: <b>{device}</b> &middot; Model: <b>{', '.join(choices) or 'belum ada'}</b></p>
            </div>
            """,
            sanitize_html=False,
        )

        run_dd = gr.Dropdown(
            choices=choices or ["(belum ada model)"],
            value=default_model or "(belum ada model)",
            label="Model / run",
            interactive=bool(choices),
        )

        with gr.Tabs():
            # ---------------- image ----------------
            with gr.Tab("Gambar"):
                with gr.Row():
                    with gr.Column(scale=1):
                        image_in = gr.Image(label="Upload gambar", type="numpy",
                                            sources=["upload"], height=320)
                        conf = gr.Slider(0.05, 0.90, value=0.25, step=0.05,
                                         label="Confidence threshold")
                        iou = gr.Slider(0.10, 0.90, value=0.45, step=0.05,
                                        label="IoU (NMS)")
                        imgsz = gr.Dropdown([416, 640, 960, 1280], value=640,
                                            label="Ukuran input (px)")
                        image_btn = gr.Button("Deteksi gambar", variant="primary")
                    with gr.Column(scale=1):
                        image_out = gr.Image(label="Hasil anotasi", type="numpy",
                                             interactive=False, height=360)
                        image_stats = gr.HTML()

                with gr.Row():
                    det_table = gr.Dataframe(
                        headers=["Kelas", "Conf", "Ukuran", "Area %", "x1", "y1", "x2", "y2"],
                        datatype=["str", "number", "str", "number", "number",
                                  "number", "number", "number"],
                        label="Daftar deteksi", interactive=False, wrap=True,
                    )
                    cmp_table = gr.Dataframe(
                        headers=["Kelas", "Instance dataset", "Terdeteksi", "Avg conf"],
                        datatype=["str", "number", "number", "number"],
                        label="Dataset vs deteksi", interactive=False, wrap=True,
                    )

                tips = gr.Markdown("Saran perbaikan dataset muncul di sini.")

                examples = [m for m in sorted((BASE_DIR / "dataset" / "test" / "images").glob("*.jpg"))][:4]
                if examples:
                    gr.Examples(examples=[[str(p)] for p in examples], inputs=[image_in])

                image_btn.click(
                    detect_image,
                    inputs=[image_in, run_dd, conf, iou, imgsz],
                    outputs=[image_out, image_stats, det_table, cmp_table, tips],
                )

            # ---------------- video ----------------
            with gr.Tab("Video"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video_in = gr.Video(label="Upload video", sources=["upload"],
                                            height=300)
                        v_conf = gr.Slider(0.05, 0.90, value=0.25, step=0.05,
                                           label="Confidence threshold")
                        v_iou = gr.Slider(0.10, 0.90, value=0.45, step=0.05,
                                          label="IoU (NMS)")
                        v_imgsz = gr.Dropdown([416, 640, 960, 1280], value=640,
                                              label="Ukuran input (px)")
                        video_btn = gr.Button("Proses video", variant="primary")
                        gr.Markdown(
                            "Video panjang di-sampling otomatis (maks "
                            f"{MAX_VIDEO_FRAMES} frame) agar tetap cepat. Hasil "
                            "dikodekan ke H.264 supaya bisa diputar di browser."
                        )
                    with gr.Column(scale=1):
                        video_out = gr.Video(label="Hasil anotasi", height=340)
                        video_stats = gr.HTML()

                class_table = gr.Dataframe(
                    headers=["Kelas", "Jumlah objek"],
                    datatype=["str", "number"],
                    label="Deteksi per kelas", interactive=False, wrap=True,
                )

                video_btn.click(
                    process_video,
                    inputs=[video_in, run_dd, v_conf, v_iou, v_imgsz],
                    outputs=[video_out, video_stats, class_table],
                )

            # ---------------- auto balance ----------------
            with gr.Tab("Auto Balance Dataset"):
                gr.Markdown(
                    "Buat dataset **balanced** (setara per kelas) dengan augmentasi otomatis. "
                    "Folder sumber **tidak ditimpa** — hasil disimpan ke folder baru (dataset-child) "
                    "atau folder temporary.\n\n"
                    "**Mode Auto:** setiap class minoritas di tiap split (train/valid/test) "
                    "digenerate ulang dengan augmentasi sampai jumlah instance-nya sama dengan "
                    "class terbanyak di split itu. Contoh: class A punya 400 instance, maka "
                    "class B/C/D yang lebih sedikit akan ditambah sampai semuanya 400."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        src_dir_in = gr.Textbox(
                            label="Folder dataset sumber",
                            value=str(BASE_DIR / "dataset"),
                            placeholder="contoh: dataset",
                        )
                        output_mode_in = gr.Radio(
                            choices=["Child folder (baru, tidak timpa sumber)", "Temporary (temp_uploads)"],
                            value="Child folder (baru, tidak timpa sumber)",
                            label="Mode output",
                        )
                        output_name_in = gr.Textbox(
                            label="Nama folder output (opsional)",
                            value="dataset_balanced",
                            placeholder="kosong = otomatis (<sumber>_balanced)",
                        )
                        gr.Markdown("**Split yang di-balance:**")
                        do_train = gr.Checkbox(value=True, label="Train")
                        do_valid = gr.Checkbox(value=True, label="Valid")
                        do_test = gr.Checkbox(value=True, label="Test")

                        gr.Markdown("**Target per split** (Auto = class minoritas disamakan ke jumlah class terbesar di split itu):")
                        with gr.Row():
                            train_mode = gr.Dropdown(
                                ["Auto (samakan ke max kelas)", "Custom (jumlah target)"],
                                value="Auto (samakan ke max kelas)", label="Train target")
                            train_custom = gr.Number(value=0, label="Train custom", precision=0)
                        with gr.Row():
                            valid_mode = gr.Dropdown(
                                ["Auto (samakan ke max kelas)", "Custom (jumlah target)"],
                                value="Auto (samakan ke max kelas)", label="Valid target")
                            valid_custom = gr.Number(value=0, label="Valid custom", precision=0)
                        with gr.Row():
                            test_mode = gr.Dropdown(
                                ["Auto (samakan ke max kelas)", "Custom (jumlah target)"],
                                value="Auto (samakan ke max kelas)", label="Test target")
                            test_custom = gr.Number(value=0, label="Test custom", precision=0)

                        with gr.Row():
                            seed_in = gr.Number(value=42, label="Seed", precision=0)
                            max_mult_in = gr.Number(value=0, label="Max multiplier (0 = tanpa batas)", precision=0)

                        with gr.Row():
                            preview_btn = gr.Button("Lihat distribusi data")
                            balance_btn = gr.Button("Jalankan Auto Balance", variant="primary")

                    with gr.Column(scale=1):
                        out_path_tb = gr.Textbox(label="Folder output hasil", interactive=False)
                        report_out = gr.Textbox(label="Laporan", lines=18, interactive=False)

                preview_summary = gr.Markdown("Klik **Lihat distribusi data** untuk melihat total per class dan status balance.")
                preview_table = gr.Dataframe(
                    headers=["Split", "Kelas", "Jumlah instance", "Total split", "Status"],
                    datatype=["str", "str", "number", "number", "str"],
                    label="Distribusi saat ini (preview)",
                    interactive=False, wrap=True,
                )
                result_table = gr.Dataframe(
                    headers=["Split", "Kelas", "Before", "Target", "After", "Added (instances)", "Status"],
                    datatype=["str", "str", "number", "number", "number", "number", "str"],
                    label="Hasil balancing",
                    interactive=False, wrap=True,
                )

                preview_btn.click(
                    preview_dataset_counts,
                    inputs=[src_dir_in],
                    outputs=[preview_table, preview_summary],
                )
                balance_btn.click(
                    run_auto_balance,
                    inputs=[src_dir_in, output_mode_in, output_name_in,
                            do_train, do_valid, do_test,
                            train_mode, train_custom,
                            valid_mode, valid_custom,
                            test_mode, test_custom,
                            seed_in, max_mult_in],
                    outputs=[report_out, result_table, out_path_tb],
                )

        gr.Markdown("Home Inspector &middot; YOLO26 + Ultralytics &middot; demo lokal",
                    elem_classes=["hi-hero"], sanitize_html=False)

    return demo


def _clean_media(max_age_hours: float = 12.0) -> None:
    cutoff = time.time() - max_age_hours * 3600
    for path in MEDIA_DIR.glob("*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="Home Inspector YOLO26 Gradio demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--open", action="store_true", help="open the browser automatically")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    args = parser.parse_args()

    _clean_media()
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(
            f"http://{args.host}:{args.port}")).start()
    demo.launch(server_name=args.host, server_port=args.port,
                share=args.share, show_error=True, inbrowser=False,
                theme=gr.themes.Soft(), css=CSS)


if __name__ == "__main__":
    main()
