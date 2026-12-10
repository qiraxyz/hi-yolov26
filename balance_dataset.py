"""Auto-balance a YOLO detection dataset by augmenting underrepresented classes.

Creates a NEW dataset folder (never overwrites the source). For each split the
target count per class can be the split maximum ("auto") or a custom number.
Images that contain an underrepresented class are augmented (with bbox-aware
transforms) until the class reaches its target.
"""

from __future__ import annotations

import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def load_yaml_names(data_yaml: Path) -> list[str]:
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = data.get("names", [])
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    return list(names)


def read_yolo_labels(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    rows: list[tuple[int, float, float, float, float]] = []
    if not label_path.exists():
        return rows
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(float(parts[0]))
            x, y, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        rows.append((cid, x, y, w, h))
    return rows


def write_yolo_labels(label_path: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for cid, x, y, w, h in rows]
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def find_image_for_label(label_path: Path, images_dir: Path) -> Path | None:
    stem = label_path.stem
    for ext in IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    # case-insensitive fallback
    lower = {p.stem.lower(): p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    return lower.get(stem.lower())


# ---------------------------------------------------------------------------
# Bbox-aware augmentations (YOLO format: cx, cy, w, h normalized)
# ---------------------------------------------------------------------------

def _clip01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _clean_rows(rows: list[tuple[int, float, float, float, float]]) -> list[tuple[int, float, float, float, float]]:
    cleaned = []
    for cid, x, y, w, h in rows:
        w = _clip01(w)
        h = _clip01(h)
        x = _clip01(x)
        y = _clip01(y)
        # keep boxes that are still valid
        if w <= 0.001 or h <= 0.001:
            continue
        # clamp to image bounds
        x1 = max(0.0, x - w / 2)
        y1 = max(0.0, y - h / 2)
        x2 = min(1.0, x + w / 2)
        y2 = min(1.0, y + h / 2)
        nw = x2 - x1
        nh = y2 - y1
        if nw <= 0.001 or nh <= 0.001:
            continue
        ncx = x1 + nw / 2
        ncy = y1 + nh / 2
        cleaned.append((cid, ncx, ncy, nw, nh))
    return cleaned


def aug_hflip(img: np.ndarray, rows):
    return cv2.flip(img, 1), [(cid, 1.0 - x, y, w, h) for cid, x, y, w, h in rows]


def aug_vflip(img: np.ndarray, rows):
    return cv2.flip(img, 0), [(cid, x, 1.0 - y, w, h) for cid, x, y, w, h in rows]


def aug_rot90(img: np.ndarray, rows):
    # clockwise 90: (x,y) -> (1-y, x) in normalized coords, w/h swapped
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), [(cid, 1.0 - y, x, h, w) for cid, x, y, w, h in rows]


def aug_rot180(img: np.ndarray, rows):
    return cv2.rotate(img, cv2.ROTATE_180), [(cid, 1.0 - x, 1.0 - y, w, h) for cid, x, y, w, h in rows]


def aug_rot270(img: np.ndarray, rows):
    # counter-clockwise 90: (x,y) -> (y, 1-x)
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), [(cid, y, 1.0 - x, h, w) for cid, x, y, w, h in rows]


def aug_brightness_contrast(img: np.ndarray, rows, rng: random.Random):
    alpha = rng.uniform(0.75, 1.25)  # contrast
    beta = rng.uniform(-25, 25)       # brightness
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    return out, list(rows)


def aug_hsv(img: np.ndarray, rows, rng: random.Random):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-10, 10)) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.6, 1.4), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * rng.uniform(0.7, 1.3), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out, list(rows)


def aug_blur(img: np.ndarray, rows, rng: random.Random):
    k = rng.choice([3, 5])
    return cv2.GaussianBlur(img, (k, k), 0), list(rows)


def aug_noise(img: np.ndarray, rows, rng: random.Random):
    sigma = rng.uniform(5, 18)
    noise = rng.normalvariate(0, 1)  # just to touch rng; use numpy for speed
    # use numpy random via seed from rng
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    gauss = np_rng.normal(0, sigma, img.shape).astype(np.float32)
    out = np.clip(img.astype(np.float32) + gauss, 0, 255).astype(np.uint8)
    return out, list(rows)


def aug_gamma(img: np.ndarray, rows, rng: random.Random):
    gamma = rng.uniform(0.7, 1.5)
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table), list(rows)


def build_augmentations(rng: random.Random) -> list[Callable[[np.ndarray, list], tuple[np.ndarray, list]]]:
    # Each entry is a function (img, rows) -> (img, rows)
    def wrap(fn):
        return lambda img, rows: fn(img, rows, rng)

    photometric = [wrap(aug_brightness_contrast), wrap(aug_hsv), wrap(aug_blur), wrap(aug_noise), wrap(aug_gamma)]
    geometric = [aug_hflip, aug_vflip, aug_rot90, aug_rot180, aug_rot270]

    ops: list[Callable[[np.ndarray, list], tuple[np.ndarray, list]]] = []
    # pure geometric
    for g in geometric:
        ops.append(g)
    # pure photometric
    for p in photometric:
        ops.append(p)
    # combined: geometric + photometric (good variety)
    for g in geometric:
        for p in photometric:
            def make(g=g, p=p):
                def op(img, rows):
                    img2, rows2 = g(img, rows)
                    img3, rows3 = p(img2, rows2)
                    return img3, rows3
                return op
            ops.append(make())
    return ops

# ---------------------------------------------------------------------------
# Balancing logic
# ---------------------------------------------------------------------------

def count_instances(labels_dir: Path, names: list[str]) -> dict[str, int]:
    counts = {n: 0 for n in names}
    if not labels_dir.exists():
        return counts
    for txt in labels_dir.glob("*.txt"):
        for cid, *_ in read_yolo_labels(txt):
            if 0 <= cid < len(names):
                counts[names[cid]] += 1
    return counts


def _class_ids_in_rows(rows, names: list[str]) -> set[int]:
    ids = set()
    for cid, *_ in rows:
        if 0 <= cid < len(names):
            ids.add(cid)
    return ids


def balance_split(
    src_images: Path,
    src_labels: Path,
    dst_images: Path,
    dst_labels: Path,
    names: list[str],
    target_per_class: dict[str, int],
    seed: int = 42,
    max_multiplier: int = 0,
) -> dict:
    """Copy src split into dst, then augment until per-class targets are met.

    target_per_class: mapping class name -> desired instance count. Classes not
    present or with target <= current count are left as-is.
    """
    rng = random.Random(seed)
    ops = build_augmentations(rng)

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    # Index source samples
    label_files = sorted(src_labels.glob("*.txt")) if src_labels.exists() else []
    samples = []  # (img_path, label_path, rows)
    for lp in label_files:
        rows = read_yolo_labels(lp)
        img = find_image_for_label(lp, src_images)
        if img is None:
            continue
        samples.append({"img": img, "label": lp, "rows": rows})

    # Copy originals
    for s in samples:
        shutil.copy2(s["img"], dst_images / s["img"].name)
        write_yolo_labels(dst_labels / s["label"].name, s["rows"])

    # Current counts (from originals)
    counts = {n: 0 for n in names}
    for s in samples:
        for cid, *_ in s["rows"]:
            if 0 <= cid < len(names):
                counts[names[cid]] += 1

    # Source pools per class, ordered by how "clean" the source is:
    #  - exact_pools : image contains only this class, with exactly ONE box
    #                  -> an augmentation adds exactly 1 instance, so other
    #                     classes never change and the result is exact.
    #  - single_pools: image contains only this class (may add >1 box).
    #  - pools       : any image containing this class (may add other classes too).
    pools: dict[int, list[int]] = {i: [] for i in range(len(names))}
    single_pools: dict[int, list[int]] = {i: [] for i in range(len(names))}
    exact_pools: dict[int, list[int]] = {i: [] for i in range(len(names))}
    for idx, s in enumerate(samples):
        cids = _class_ids_in_rows(s["rows"], names)
        for c in cids:
            pools[c].append(idx)
        if len(cids) == 1:
            c = next(iter(cids))
            single_pools[c].append(idx)
            if sum(1 for r in s["rows"] if r[0] == c) == 1:
                exact_pools[c].append(idx)

    before = dict(counts)
    generated = {n: 0 for n in names}
    generated_images = 0
    skipped = []

    for cid, name in enumerate(names):
        target = int(target_per_class.get(name, counts.get(name, 0)))
        if target <= counts.get(name, 0):
            continue

        # Preferred source order: exact (adds 1 instance only) -> same-class
        # only -> any image containing the class.
        pool: list[int] = []
        for candidate in (exact_pools.get(cid, []),
                          single_pools.get(cid, []),
                          pools.get(cid, [])):
            if candidate:
                pool = candidate
                break
        if not pool:
            skipped.append(f"{name} (tidak ada sampel sumber)")
            continue

        # Cap to avoid runaway when a class is extremely rare.
        target_eff = min(target, max(counts.get(name, 0), 1) * max_multiplier) if max_multiplier else target
        target_eff = max(target_eff, counts.get(name, 0))
        need = target_eff - counts.get(name, 0)
        if need <= 0:
            continue

        attempts = 0
        made = 0
        max_attempts = max(need * 20, 200)
        while counts[name] < target_eff and attempts < max_attempts:
            attempts += 1
            sidx = pool[made % len(pool)]
            s = samples[sidx]
            img = cv2.imread(str(s["img"]))
            if img is None:
                continue
            rows = list(s["rows"])
            op = ops[rng.randrange(len(ops))]
            try:
                aug_img, aug_rows = op(img, rows)
            except Exception:
                continue
            aug_rows = _clean_rows(aug_rows)
            if not aug_rows:
                continue
            # Make sure this augmentation still contains the target class
            if cid not in _class_ids_in_rows(aug_rows, names):
                continue

            made += 1
            base = s["img"].stem
            suffix = s["img"].suffix.lower() or ".jpg"
            out_stem = f"{base}__bal_{name}_{made}"
            out_img = dst_images / f"{out_stem}{suffix}"
            out_lbl = dst_labels / f"{out_stem}.txt"
            k = 1
            while out_img.exists() or out_lbl.exists():
                out_stem = f"{base}__bal_{name}_{made}_{k}"
                out_img = dst_images / f"{out_stem}{suffix}"
                out_lbl = dst_labels / f"{out_stem}.txt"
                k += 1

            if not cv2.imwrite(str(out_img), aug_img):
                continue
            write_yolo_labels(out_lbl, aug_rows)

            # Augmented samples are intentionally NOT reused as sources: a
            # single-class/single-box source keeps every class count exact and
            # avoids stacking augmentations on top of each other.
            for rcid, *_ in aug_rows:
                if 0 <= rcid < len(names):
                    counts[names[rcid]] += 1

            generated[name] += sum(1 for r in aug_rows if r[0] == cid)
            generated_images += 1

    after = dict(counts)
    values = [after[n] for n in names]
    balanced = bool(values) and len(set(values)) == 1 and (sum(values) > 0)
    return {
        "before": before,
        "after": after,
        "target": {n: int(target_per_class.get(n, before.get(n, 0))) for n in names},
        "generated_instances": generated,
        "generated_images": generated_images,
        "skipped": skipped,
        "source_images": len(label_files),
        "balanced": balanced,
        "status": "BALANCED" if balanced else "IMBALANCED",
        "min": min(values) if values else 0,
        "max": max(values) if values else 0,
    }

def _resolve_output_dir(
    source_dir: Path,
    output_mode: str,          # "child" or "temporary"
    output_name: str | None,
    base_dir: Path,
) -> Path:
    if output_mode == "temporary":
        root = base_dir / "temp_uploads" / "balanced_datasets"
        root.mkdir(parents=True, exist_ok=True)
        name = output_name.strip() if output_name and output_name.strip() else f"{source_dir.name}_balanced_tmp"
        out = root / name
    else:
        # child folder next to source dataset (sibling) by default
        name = output_name.strip() if output_name and output_name.strip() else f"{source_dir.name}_balanced"
        out = source_dir.parent / name
    return out


def balance_dataset(
    source_dir: str | Path,
    output_mode: str = "child",      # "child" | "temporary"
    output_name: str | None = None,
    splits: list[str] | None = None,  # e.g. ["train","valid","test"]
    split_targets: dict[str, str | int] | None = None,
    # split_targets value: "auto" or an int target (per class target count)
    seed: int = 42,
    max_multiplier: int = 0,
    base_dir: str | Path | None = None,
) -> dict:
    """Balance a YOLO dataset into a NEW folder.

    Returns a report dict with per-split results and output path.
    """
    source_dir = Path(source_dir).resolve()
    if base_dir is None:
        base_dir = source_dir.parent
    base_dir = Path(base_dir).resolve()

    if not source_dir.exists():
        raise FileNotFoundError(f"Folder dataset sumber tidak ditemukan: {source_dir}")

    # Detect names from data.yaml in source or parent
    names: list[str] = []
    data_yaml = source_dir / "data.yaml"
    if data_yaml.exists():
        names = load_yaml_names(data_yaml)
    if not names:
        # try to infer from labels
        found = set()
        for split in ["train", "valid", "test"]:
            ld = source_dir / split / "labels"
            if ld.exists():
                for t in ld.glob("*.txt"):
                    for cid, *_ in read_yolo_labels(t):
                        found.add(cid)
        if found:
            names = [f"class_{i}" for i in range(max(found) + 1)]

    if not names:
        raise ValueError("Tidak bisa menentukan nama kelas. Pastikan data.yaml ada atau label berisi class id.")

    all_splits = ["train", "valid", "test"]
    if splits is None:
        # auto-detect splits that exist
        splits = [s for s in all_splits if (source_dir / s / "images").exists() or (source_dir / s / "labels").exists()]
    if not splits:
        raise ValueError("Tidak ada split (train/valid/test) yang ditemukan di folder sumber.")

    split_targets = split_targets or {}

    out_dir = _resolve_output_dir(source_dir, output_mode, output_name, base_dir)
    if out_dir.resolve() == source_dir.resolve():
        raise ValueError("Output folder tidak boleh sama dengan folder sumber.")
    if out_dir.exists():
        # make unique to avoid accidental overwrite of a previous balanced set
        i = 2
        candidate = out_dir
        while candidate.exists():
            candidate = Path(str(out_dir) + f"_{i}")
            i += 1
        out_dir = candidate

    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "source": str(source_dir),
        "output": str(out_dir),
        "names": names,
        "splits": {},
        "warnings": [],
    }

    for split in splits:
        src_images = source_dir / split / "images"
        src_labels = source_dir / split / "labels"
        if not src_images.exists() and not src_labels.exists():
            report["warnings"].append(f"Split '{split}' dilewati (folder tidak ditemukan).")
            continue

        # make sure dirs exist (some datasets may miss one)
        src_images.mkdir(parents=True, exist_ok=True)
        src_labels.mkdir(parents=True, exist_ok=True)

        counts = count_instances(src_labels, names)
        if sum(counts.values()) == 0:
            # still copy structure
            (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
            (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)
            for p in src_images.glob("*"):
                if p.is_file():
                    shutil.copy2(p, out_dir / split / "images" / p.name)
            for p in src_labels.glob("*.txt"):
                shutil.copy2(p, out_dir / split / "labels" / p.name)
            report["splits"][split] = {
                "before": counts, "after": counts, "target": counts,
                "generated_instances": {n: 0 for n in names}, "generated_images": 0,
                "skipped": ["Tidak ada instance label."], "source_images": 0,
                "balanced": False, "status": "NO DATA", "min": 0, "max": 0,
            }
            continue

        tgt_setting = split_targets.get(split, "auto")
        if isinstance(tgt_setting, str):
            tgt_setting = tgt_setting.strip().lower()
        if tgt_setting == "auto" or tgt_setting == "" or tgt_setting is None:
            target_val = max(counts.values()) if counts else 0
            targets = {n: target_val for n in names}
        else:
            try:
                target_val = int(tgt_setting)
            except (TypeError, ValueError):
                target_val = max(counts.values()) if counts else 0
                report["warnings"].append(f"Target split '{split}' tidak valid ('{tgt_setting}'), pakai auto.")
            if target_val < 0:
                target_val = 0
            # custom number means "at least this many" per class? 
            # We'll treat as the target for every class (so all classes become target_val)
            targets = {n: target_val for n in names}

        res = balance_split(
            src_images=src_images,
            src_labels=src_labels,
            dst_images=out_dir / split / "images",
            dst_labels=out_dir / split / "labels",
            names=names,
            target_per_class=targets,
            seed=seed + (sum(ord(ch) for ch in split) % 10000),
            max_multiplier=max_multiplier,
        )
        res["target_mode"] = tgt_setting
        report["splits"][split] = res

    # Write data.yaml for the balanced dataset
    out_yaml = {
        "path": str(out_dir).replace("\\", "/"),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
        "balanced_from": str(source_dir).replace("\\", "/"),
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(out_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # Small summary file
    summary_lines = [
        "# Auto Balance Report",
        f"Source: {source_dir}",
        f"Output: {out_dir}",
        f"Classes: {names}",
        "",
    ]
    for split, res in report["splits"].items():
        summary_lines.append(f"## {split}")
        summary_lines.append(f"- target_mode: {res.get('target_mode')}")
        summary_lines.append(f"- status: {res.get('status', '-')}")
        summary_lines.append(f"- generated_images: {res.get('generated_images')}")
        summary_lines.append(f"- before: {res.get('before')}")
        summary_lines.append(f"- after:  {res.get('after')}")
        summary_lines.append(f"- target: {res.get('target')}")
        if res.get("skipped"):
            summary_lines.append(f"- skipped: {res.get('skipped')}")
        summary_lines.append("")
    (out_dir / "balance_report.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    return report


def format_report(report: dict) -> str:
    lines = []
    lines.append("[OK] Dataset balanced selesai.")
    lines.append(f"Source : {report['source']}")
    lines.append(f"Output : {report['output']}")
    lines.append(f"Classes: {', '.join(report['names'])}")
    lines.append("")
    for split, res in report.get("splits", {}).items():
        lines.append(
            f"[{split.upper()}] mode={res.get('target_mode')} | status={res.get('status', '-')} "
            f"| gambar baru={res.get('generated_images')} | sumber={res.get('source_images')} label "
            f"| min/max={res.get('min', '-')}/{res.get('max', '-')}")
        lines.append(f"{'class':<15} {'before':>8} {'target':>8} {'after':>8} {'added(inst)':>12}")
        for n in report["names"]:
            b = res.get("before", {}).get(n, 0)
            t = res.get("target", {}).get(n, 0)
            a = res.get("after", {}).get(n, 0)
            g = res.get("generated_instances", {}).get(n, 0)
            mark = " *" if b != a else ""
            lines.append(f"{n:<15} {b:>8} {t:>8} {a:>8} {g:>12}{mark}")
        if res.get("skipped"):
            lines.append(f"  skipped: {', '.join(res['skipped'])}")
        lines.append("")
    if report.get("warnings"):
        lines.append("Warnings:")
        for w in report["warnings"]:
            lines.append(f"- {w}")
    lines.append("Catatan: folder sumber TIDAK diubah. data.yaml baru dibuat di folder output.")
    return "\n".join(lines)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Auto-balance a YOLO dataset (creates a new folder, does not overwrite source).")
    parser.add_argument("--source", default="dataset", help="Source dataset folder (contains train/valid/test)")
    parser.add_argument("--out", default="", help="Output folder name (default: <source>_balanced)")
    parser.add_argument("--mode", choices=["child", "temporary"], default="child", help="Output mode")
    parser.add_argument("--splits", default="train,valid,test", help="Comma-separated splits to balance")
    parser.add_argument("--target", default="auto", help="Target per class: 'auto' or an integer (applies to all selected splits)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-multiplier", type=int, default=0,
                        help="Batas pengali augmentasi per class (0 = tanpa batas)")
    args = parser.parse_args()

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    target = args.target.strip().lower()
    target_val = "auto" if target == "auto" else int(target)
    split_targets = {s: target_val for s in splits}

    base = Path(__file__).resolve().parent
    report = balance_dataset(
        source_dir=args.source,
        output_mode=args.mode,
        output_name=args.out or None,
        splits=splits,
        split_targets=split_targets,
        seed=args.seed,
        max_multiplier=args.max_multiplier,
        base_dir=base,
    )
    print(format_report(report))
