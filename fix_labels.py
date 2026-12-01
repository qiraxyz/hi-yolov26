"""
Fix YOLO label files that mix segmentation polygons and detection boxes.

For a detection project, every label row must be:
    class cx cy w h        (5 values, normalized)

Polygon rows (class + 2*n points) are converted to their bounding box:
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    w  = max_x - min_x
    h  = max_y - min_y

Originals are backed up to dataset/labels_backup/<split>/ before any change.
Stale Ultralytics label caches are removed so the dataset is re-scanned.

Usage:
    python fix_labels.py            # dry run (report only)
    python fix_labels.py --apply    # actually rewrite labels
"""

import argparse
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
SPLITS = ("train", "valid", "test")
BACKUP_DIR = DATASET_DIR / "labels_backup"


def convert_line(parts: list[str]):
    """Return a detection line for a box/polygon row, or None if unusable."""
    if len(parts) == 5:
        return None                      # already a detection box

    if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
        return None                      # malformed

    try:
        cls = parts[0]
        xs = [float(v) for v in parts[1::2]]
        ys = [float(v) for v in parts[2::2]]
    except ValueError:
        return None

    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    # clamp to the image bounds
    x_min, x_max = max(0.0, x_min), min(1.0, x_max)
    y_min, y_max = max(0.0, y_min), min(1.0, y_max)

    w, h = x_max - x_min, y_max - y_min
    if w <= 0 or h <= 0:
        return None

    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert mixed YOLO labels to detection boxes")
    parser.add_argument("--apply", action="store_true", help="write changes (default is dry run)")
    args = parser.parse_args()

    total_files = total_rows = 0
    for split in SPLITS:
        label_dir = DATASET_DIR / split / "labels"
        if not label_dir.exists():
            continue

        for txt in sorted(label_dir.glob("*.txt")):
            lines = txt.read_text(encoding="utf-8", errors="ignore").splitlines()
            new_lines, converted = [], 0

            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split()
                fixed = convert_line(parts)
                if fixed is None and len(parts) == 5:
                    new_lines.append(stripped)
                elif fixed is not None:
                    new_lines.append(fixed)
                    converted += 1
                else:
                    print(f"  [skip] malformed row in {split}/{txt.name}: {stripped[:60]}")

            if converted:
                total_files += 1
                total_rows += converted
                print(f"  {split}/{txt.name}: {converted} polygon row(s) -> box")

                if args.apply:
                    dest = BACKUP_DIR / split / txt.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(txt, dest)
                    txt.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    print(f"\nFiles affected: {total_files} | rows converted: {total_rows}")
    if not args.apply:
        print("Dry run only. Re-run with --apply to write changes.")
        return

    # remove stale label caches so Ultralytics rescans the dataset
    for cache in DATASET_DIR.rglob("*.cache"):
        cache.unlink()
        print(f"removed cache: {cache.relative_to(BASE_DIR)}")
    print("Done. Originals are in dataset/labels_backup/")


if __name__ == "__main__":
    main()
