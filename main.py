# ============================================================
#  HOME INSPECTOR - YOLO26 Training Template
#  (built on the Ultralytics library)
#
#  Note: the model family is officially named "YOLO26" (no "v").
#  Model weights: yolo26n.pt / yolo26s.pt / yolo26m.pt / yolo26l.pt / yolo26x.pt
#
#  Dataset structure:
#    dataset/
#      data.yaml          -> nc: 4 (crack, hole, leak, mold)
#      train/images, train/labels
#      valid/images, valid/labels
#      test/images,  test/labels
#
#  Installation (run once):
#    pip install ultralytics
#
#  Usage:
#    python main.py train     -> train the model
#    python main.py val       -> evaluate on the validation set
#    python main.py test      -> evaluate on the test set
#    python main.py predict   -> detect on one image/folder/video
#    python main.py export    -> export model to ONNX format
#  ============================================================

import argparse
from pathlib import Path

from ultralytics import YOLO

# ------------------------------------------------------------
# Main configuration (only edit this section)
# ------------------------------------------------------------
BASE_DIR      = Path(__file__).resolve().parent          # project folder
DATA_YAML     = BASE_DIR / "dataset" / "data.yaml"       # dataset config file
RUNS_DIR      = BASE_DIR / "runs"                        # training outputs go here

# YOLO26 sizes: n (smallest/fastest), s, m, l, x (largest/most accurate)
MODEL_SIZE    = "yolo26n.pt"      # pretrained weights, downloaded automatically (name has no "v")
IMG_SIZE      = 640                # input image size (pixels)
BATCH_SIZE    = 16                 # lower to 8 (or 4) if running out of VRAM
EPOCHS        = 100
DEVICE        = 0                  # 0 = first GPU, "cpu" = use CPU
WORKERS       = 2                  # low worker count keeps RAM usage down (GPU-bound)
CACHE         = False              # False = no dataset caching (lowest RAM); "disk" / "ram"
AMP           = True               # automatic mixed precision (faster, less VRAM)

EXP_NAME      = "home-inspector-yolo26"
BEST_WEIGHT   = RUNS_DIR / "detect" / EXP_NAME / "weights" / "best.pt"


# ------------------------------------------------------------
# 1. TRAINING
# ------------------------------------------------------------
def train():
    # Load a YOLO26 model pretrained on COCO, then fine-tune on our dataset
    model = YOLO(MODEL_SIZE)

    model.train(
        data=str(DATA_YAML),
        task="detect",                    # YOLO26 supports object detection
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,                  # GPU-bound preset: few workers, no RAM caching
        cache=CACHE,
        amp=AMP,
        project=str(RUNS_DIR / "detect"),
        name=EXP_NAME,
        exist_ok=True,                    # allow overwriting runs with the same name

        # --- Optimizer & learning rate ---
        optimizer="auto",
        lr0=0.01,                         # initial learning rate
        lrf=0.01,                         # final learning rate (fraction of lr0)
        cos_lr=True,                      # cosine LR scheduler

        # --- Regularization / augmentation ---
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,  # color augmentation
        degrees=10, translate=0.1, scale=0.5, shear=0,
        fliplr=0.5, flipud=0.0,
        mosaic=1.0, mixup=0.0,
        erasing=0.0,                      # disable random erasing (better for static scenes)

        # --- Misc ---
        patience=30,                      # early stopping: stop if no improvement for 30 epochs
        save=True, save_period=10,        # save a checkpoint every 10 epochs
        plots=True,                       # save loss/mAP charts in the run folder
        seed=42,                          # reproducible results
        verbose=True,
    )

    print("\nTraining finished!")
    print(f"Best weights : {BEST_WEIGHT}")
    print(f"Results      : {RUNS_DIR / 'detect' / EXP_NAME}")


# ------------------------------------------------------------
# 2. VALIDATION
# ------------------------------------------------------------
def val():
    model = YOLO(str(BEST_WEIGHT))       # use the best weights from training
    metrics = model.val(data=str(DATA_YAML), split="val", imgsz=IMG_SIZE, device=DEVICE)

    print("\n--- Validation Results ---")
    print(f"mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")


# ------------------------------------------------------------
# 3. TEST SET EVALUATION
# ------------------------------------------------------------
def test():
    model = YOLO(str(BEST_WEIGHT))
    metrics = model.val(data=str(DATA_YAML), split="test", imgsz=IMG_SIZE, device=DEVICE)

    print("\n--- Test Results ---")
    print(f"mAP@0.5      : {metrics.box.map50:.4f}")
    print(f"mAP@0.5:0.95 : {metrics.box.map:.4f}")


# ------------------------------------------------------------
# 4. PREDICTION (inference)
# ------------------------------------------------------------
def predict(source: str):
    """
    source : path to one image, folder of images, or a video file.
             example: python main.py predict dataset/test/images
    """
    model = YOLO(str(BEST_WEIGHT))
    results = model.predict(
        source=source,
        imgsz=IMG_SIZE,
        conf=0.25,           # confidence threshold
        iou=0.45,            # NMS threshold
        save=True,           # save images with drawn bounding boxes
        project=str(RUNS_DIR / "predict"),
        name=EXP_NAME,
        exist_ok=True,
        device=DEVICE,
    )

    print("\n--- Prediction Results ---")
    for r in results:
        print(f"{Path(r.path).name}: {len(r.boxes)} objects detected")


# ------------------------------------------------------------
# 5. MODEL EXPORT
# ------------------------------------------------------------
def export():
    model = YOLO(str(BEST_WEIGHT))
    model.export(format="onnx", imgsz=IMG_SIZE, dynamic=False, simplify=True)
    print("\nModel exported to ONNX successfully (ready for deployment).")


# ------------------------------------------------------------
# Simple CLI
# ------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO26 Template - Home Inspector")
    parser.add_argument("command", choices=["train", "val", "test", "predict", "export"],
                        help="command to run")
    parser.add_argument("--source", default="dataset/test/images",
                        help="image/video source for the predict command")
    args = parser.parse_args()

    if args.command == "train":
        train()
    elif args.command == "val":
        val()
    elif args.command == "test":
        test()
    elif args.command == "predict":
        predict(args.source)
    elif args.command == "export":
        export()
