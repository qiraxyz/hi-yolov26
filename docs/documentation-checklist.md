# Home Inspector - Documentation Checklist

Progress: 0/34 items.

## 1. Environment & reproducibility

_Anyone must be able to rebuild the same working setup._

- [ ] **Toolchain versions** - Python, PyTorch + CUDA build, torchvision, Ultralytics, Bokeh, pandas, OpenCV. Note that PyTorch is installed globally, not in .venv.
- [ ] **GPU and driver** - GPU model, VRAM, driver/CUDA version, and observed VRAM during training (about 1.3 GB for batch 8-16 on the RTX 4050).
- [ ] **Install commands** - Exact pip commands for the CUDA build of torch and the extras; keep requirements.txt aligned with the versions you actually used.
- [ ] **How to run** - Commands for main.py and `python -m bokeh serve dashboard.py --show`, plus the dashboard URL and the port.

## 2. Dataset

_The data section is what reviewers check first._

- [ ] **Class definitions** - crack, hole, leak, mold: one line each on what counts as that defect and what is explicitly excluded.
- [ ] **Composition per split** - Images and instances per class for train/valid/test; the History tab shows the current instance counts and shares.
- [ ] **Label conversion** - Why polygon labels were converted to boxes (fix_labels.py), how many files changed, and where the backups are kept.
- [ ] **Split policy** - How train/valid/test were chosen (random seed or grouped by house/room) and whether one location can appear in more than one split.
- [ ] **Imbalance and small objects** - Sparse classes, box-area distribution and classes dominated by small boxes; use the dataset table in the History tab.
- [ ] **data.yaml path** - Ultralytics resolves `path:` against the process CWD, so the absolute path is required; moving the project means updating data.yaml.

## 3. Training

_The setup must be repeatable and the GPU usage explained._

- [ ] **Model choice** - YOLO26n and the speed/accuracy trade-off; copy parameters and GFLOPs from the training log summary.
- [ ] **Hyperparameter table** - epochs, imgsz, batch, optimizer (auto -> AdamW), lr0, cosine LR, patience, seed, close_mosaic.
- [ ] **Augmentation** - degrees, scale, fliplr, mosaic, mixup, HSV; state which augmentations were disabled and why (e.g. flipud for cracks).
- [ ] **GPU-bound runtime** - AMP on, cache off, workers 2, batch 16: why this keeps RAM low while the GPU stays busy, with measured utilization/VRAM.
- [ ] **Training runs** - One row per run: name, epochs, batch, imgsz, duration, best epoch, hardware, and any interruption or resume.
- [ ] **Training artifacts** - results.csv, args.yaml, weights/best.pt, results.png and batch previews: where they live inside runs/detect/<run>.

## 4. Evaluation

_Report quality from several angles, not a single number._

- [ ] **Overall metrics** - mAP@0.5, mAP@0.5:0.95, precision and recall on the validation split; the Results tab loads the latest run automatically.
- [ ] **Per-class metrics** - mAP per class from the per-class table; call out the weakest class and the likely cause (few instances, small boxes, look-alike defects).
- [ ] **Confusion matrix** - Raw and normalized matrix, the most frequent confusions (e.g. crack vs leak) and background false positives.
- [ ] **PR and F1 curves** - Where the operating point sits and which confidence threshold you would ship.
- [ ] **Test-set results** - Run evaluation with split=test and report it separately from validation; do not tune on test.
- [ ] **Error analysis** - A few examples of missed detections, false positives and duplicates, each with a one-line explanation.

## 5. Run comparison

_Show that the chosen epoch budget is justified._

- [ ] **25 vs 50 vs 100 epochs** - Best mAP per run, epochs actually run (early stopping may stop sooner), wall-clock time and GPU memory.
- [ ] **Curve overlays** - Screenshot of the History & Compare overlays; state whether the gains are still meaningful or flattening.
- [ ] **Final model decision** - Which run you keep and why (accuracy vs compute), plus the exact weights path.

## 6. Inference & packaging

_Prove the model works outside the training loop._

- [ ] **Inference protocol** - Upload flow, imgsz, default confidence/IoU, and what each detection table column means.
- [ ] **Dataset feedback loop** - How the Model Test tab derives suggestions (class share, small boxes, low confidence) with one worked example.
- [ ] **Known limitations** - Failure cases seen in uploads: lighting, occlusion, distance, and defect types that are missing from the dataset.
- [ ] **Export and speed** - ONNX/TensorRT export command, model size and latency on this GPU (about 12.6 ms per image for yolo26n at 640).
- [ ] **Deliverables** - best.pt, README, requirements.txt, dashboard.py and this checklist, packaged in one folder.

## 7. Report & presentation

_Turn the results into a story with figures and tables._

- [ ] **Report structure** - Problem, dataset, method, experiments, results, comparison, limitations, conclusion.
- [ ] **Figure list** - Dataset samples, label preview, loss/metric curves, confusion matrices, comparison charts, dashboard screenshots.
- [ ] **Table list** - Dataset composition, hyperparameters, per-class metrics, 25/50/100 comparison.
- [ ] **Conclusion and future work** - What works, what does not, and next steps (more data for sparse classes, larger imgsz, STAL for small objects).

## Current project snapshot

- **PyTorch:** 2.11.0+cu128
- **CUDA build:** 12.8
- **GPU:** NVIDIA GeForce RTX 4050 Laptop GPU
- **Classes:** crack, hole, leak, mold
- **Instances:** 902 total - crack: 344, hole: 71, leak: 281, mold: 206
- **train images:** 490
- **valid images:** 114
- **test images:** 106
- **Small boxes (<2% area):** crack: 5%, hole: 25%, leak: 9%, mold: 4%
- **Run 'home-inspector-yolo26':** 98 epochs, best mAP@0.5 0.592, mAP@0.5:0.95 0.309, 14 min
- **Evaluations 'home-inspector-yolo26':** eval-val
