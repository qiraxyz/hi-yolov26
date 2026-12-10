# Home Inspector — Deteksi Cacat Bangunan dengan YOLO26

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-0B23A9)
![YOLO26](https://img.shields.io/badge/Model-YOLO26-111111)
![Bokeh](https://img.shields.io/badge/Dashboard-Bokeh%203.9-E8483B)
![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)

Deteksi empat jenis cacat bangunan — **crack, hole, leak, mold** — memakai
Ultralytics **YOLO26**, dilengkapi dashboard **Bokeh** untuk konfigurasi
training, evaluasi, uji model dari gambar upload, perbandingan antar-run, dan
checklist dokumentasi.

Project ini dibuat untuk tugas mata kuliah Pengolahan Citra dan dijalankan
sepenuhnya di GPU (RTX 4050 Laptop, 6 GB VRAM) dengan konsumsi RAM yang rendah.

---

## Daftar Isi

- [Fitur](#fitur)
- [Struktur Repo](#struktur-repo)
- [Persyaratan](#persyaratan)
- [Instalasi](#instalasi)
- [Dataset](#dataset)
- [Cara Pakai](#cara-pakai)
- [Setelan GPU-bound](#setelan-gpu-bound)
- [Perbandingan 25 / 50 / 100 Epoch](#perbandingan-25--50--100-epoch)
- [Hasil](#hasil)
- [Troubleshooting](#troubleshooting)
- [Roadmap & Dokumentasi](#roadmap--dokumentasi)
- [Lisensi & Kredit](#lisensi--kredit)

---

## Fitur

- **Training GPU-bound** — `AMP` aktif, cache dataset mati, worker sedikit, dan
  batch 16 supaya GPU tetap sibuk tanpa memakan RAM.
- **Dashboard Bokeh 5 tab** — konfigurasi training, hasil evaluasi, uji model,
  riwayat & perbandingan run, serta roadmap dokumentasi.
- **Evaluasi lengkap** — mAP@0.5, mAP@0.5:0.95, precision, recall, metrik
  per kelas, confusion matrix (raw & normalized), kurva PR/F1/P/R, dan evaluasi
  split `valid` maupun `test`.
- **Uji model via upload** — gambar di-annotate otomatis, ditampilkan tabel
  deteksi (class, confidence, ukuran, area, koordinat), statistik objek kecil/
  sedang/besar, serta perbandingan komposisi deteksi vs dataset.
- **Saran perbaikan dataset** — dashboard menganalisis kelas yang tidak
  terdeteksi, confidence rendah, objek kecil, dan ketidakseimbangan kelas,
  lalu memberi rekomendasi konkret.
- **Riwayat & compare** — semua run terbaca dari `runs/detect/*/results.csv`,
  bisa dibandingkan lewat overlay kurva mAP dan bar chart best mAP.
- **Roadmap dokumentasi** — 7 fase / 34 item checklist dengan progress yang
  tersimpan otomatis, snapshot project, dan export ke Markdown.
- **Label converter** — `fix_labels.py` mengubah label polygon campuran menjadi
  bounding box (dengan backup otomatis).
- **Demo web Gradio** — `app_gradio.py` untuk simulasi upload **gambar** dan
  **video**: hasil anotasi, tabel deteksi, statistik, perbandingan dengan
  dataset, saran perbaikan, dan video hasil ber-encoding H.264.

---

## Struktur Repo

```
home-inspector-model/
├── dataset/
│   ├── data.yaml                 # konfigurasi dataset (path absolut)
│   ├── train/images, labels      # tidak di-commit (lihat .gitignore)
│   ├── valid/images, labels      # tidak di-commit
│   └── test/images,  labels      # tidak di-commit
├── docs/
│   └── documentation-checklist.md  # hasil export dari tab Roadmap
├── main.py                       # CLI: train / val / test / predict / export
├── dashboard.py                  # dashboard Bokeh (5 tab)
├── app_gradio.py                 # demo web Gradio: upload gambar & video
├── fix_labels.py                 # konversi polygon -> bounding box
├── requirements.txt
├── .gitignore
└── README.md
```

Folder berikut dibuat otomatis saat dipakai dan **tidak di-commit**:

| Path | Isi |
|---|---|
| `runs/detect/<run>/` | `weights/`, `results.csv`, `args.yaml`, grafik evaluasi |
| `temp_uploads/` | gambar/video upload dari dashboard & demo Gradio, hasil anotasi |
| `roadmap_progress.json` | progress checklist Roadmap |
| `*.pt`, `*.onnx` | bobot model dan hasil export |

---

## Persyaratan

| Komponen | Versi yang diuji |
|---|---|
| OS | Windows 10/11 (juga jalan di Linux) |
| Python | 3.10.6 |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| Ultralytics | 8.4.220 |
| Bokeh | 3.9.2 |
| Gradio | 6.33 |
| pandas | 2.3.3 |
| GPU | NVIDIA dengan driver CUDA 12.8 (diuji: RTX 4050 Laptop 6 GB) |
| FFmpeg | opsional, untuk video demo (diuji: 7.1.1) |

> PyTorch GPU dipasang **global** (bukan di dalam `.venv`) agar bisa dipakai
> ulang oleh project lain di mesin yang sama.

---

## Instalasi

```powershell
# 1. Pasang PyTorch dengan CUDA lebih dulu
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Pasang paket lainnya
python -m pip install -r requirements.txt
```

Verifikasi GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Keluaran yang diharapkan: `True NVIDIA GeForce RTX 4050 Laptop GPU`.

Bobot pretrained `yolo26n.pt` akan diunduh otomatis oleh Ultralytics saat
training pertama kali.

---

## Dataset

Dataset **tidak disertakan** di repo ini karena ukurannya besar dan lisensinya
perlu diperhatikan. Letakkan dataset dengan struktur berikut:

```
dataset/
├── data.yaml
├── train/images/*.jpg      train/labels/*.txt
├── valid/images/*.jpg      valid/labels/*.txt
└── test/images/*.jpg       test/labels/*.txt
```

Contoh `dataset/data.yaml`:

```yaml
path: C:/Users/<user>/.../home-inspector-model/dataset  # path absolut wajib
train: train/images
val: valid/images
test: test/images

nc: 4
names: [crack, hole, leak, mold]
```

> **Penting:** Ultralytics me-resolve `path:` relatif terhadap *current working
> directory*, bukan lokasi `data.yaml`. Karena itu `path` harus absolut; kalau
> folder project dipindah, perbarui nilainya.

Komposisi dataset yang dipakai pada eksperimen ini:

| Split | Gambar | Keterangan |
|---|---:|---|
| train | 490 | dipakai untuk training |
| valid | 114 | dipakai untuk evaluasi & early stopping |
| test | 106 | dipakai untuk evaluasi akhir |

Total 902 instance: **crack 344, hole 71, leak 281, mold 206**.

Label awal berupa campuran polygon (segmentasi) dan bounding box. Jalankan
sekali untuk menyeragamkan:

```powershell
python fix_labels.py
```

Script ini mengonversi polygon menjadi bounding box, membuat backup di
`dataset/labels_backup/`, dan menghapus file cache label.

---

## Cara Pakai

### 1. CLI (`main.py`)

Konfigurasi utama ada di bagian atas file (`IMG_SIZE`, `BATCH_SIZE`, `EPOCHS`,
`DEVICE`, `WORKERS`, `CACHE`, `AMP`).

```powershell
python main.py train        # training
python main.py val          # evaluasi di valid
python main.py test         # evaluasi di test
python main.py predict --source dataset/test/images
python main.py export       # export ONNX
```

Hasil training tersimpan di `runs/detect/home-inspector-yolo26/`:

| File | Isi |
|---|---|
| `weights/best.pt` | bobot terbaik |
| `results.csv` | metrik per epoch |
| `args.yaml` | konfigurasi run |
| `results.png` | kurva loss & metrik |
| `confusion_matrix*.png`, `BoxPR_curve.png`, `BoxF1_curve.png` | grafik evaluasi |

### 2. Dashboard (`dashboard.py`)

```powershell
python -m bokeh serve dashboard.py --show --session-token-expiration 86400
```

Buka `http://localhost:5006/dashboard`. Ada 5 tab:

| Tab | Isi |
|---|---|
| **Training Config** | Pilih **folder dataset** (dropdown berisi `dataset/` + folder balanced/temporary, atau ketik path custom; tombol **Scan & cek dataset** menampilkan status balance), model (`yolo26n`–`yolo26x`), epoch, imgsz, batch, device, optimizer, LR, augmentasi, cache, AMP. Tombol **Apply GPU-bound preset** menyetel batch 16, imgsz 640, workers 2, cache none, AMP on. Nama run otomatis `<model>-<epochs>ep`. Log training tampil real-time dan kontrol terkunci saat job berjalan. |
| **Results** | Kurva loss (`box`, `cls`, `l1`) dan metrik (mAP@0.5, mAP@0.5:0.95, precision, recall) per epoch; KPI run; tabel metrik per kelas; confusion matrix (heatmap interaktif + gambar raw/normalized); kurva PR & F1; tombol **Run evaluation** untuk split `valid` atau `test`. |
| **Model Test** | Upload gambar → **Run detection**. Menampilkan gambar beranotasi, tabel deteksi (class, confidence, ukuran, area, koordinat), statistik (jumlah objek, rata-rata confidence, kecil/sedang/besar), perbandingan instance dataset vs deteksi, dan saran perbaikan dataset. |
| **History & Compare** | Tabel semua run (epochs, best mAP, precision, recall, durasi). Pilih beberapa run → **Compare selected** untuk overlay kurva mAP@0.5 / mAP@0.5:0.95 dan bar chart best mAP. Juga menampilkan komposisi dataset. |
| **Roadmap** | Checklist dokumentasi 7 fase/34 item dengan penjelasan tiap poin, progress bar per fase, snapshot project (versi, GPU, jumlah gambar, instance, box kecil, daftar run & evaluasi), export `docs/documentation-checklist.md`, dan reset. |

Catatan implementasi:

- `Checkbox` di Bokeh memakai `active`, bukan `value`.
- YOLO26 memakai `train/l1_loss` (DFL dihapus); dashboard mendukung `l1_loss`
  maupun `dfl_loss` agar run lama tetap terbaca.
- Evaluasi menyimpan grafik ke `runs/detect/<run>/eval-<split>/`.
- Multiprocessing di Windows aman di dalam Bokeh server karena entry point-nya
  sudah dijaga.

### 3. Demo Web Gradio (`app_gradio.py`)

Demo ringan untuk mensimulasikan upload ke model, tanpa perlu Bokeh:

```powershell
python app_gradio.py                 # http://127.0.0.1:7860
python app_gradio.py --port 8080 --open
python app_gradio.py --share         # link publik sementara (opsional)
```

| Tab | Isi |
|---|---|
| **Gambar** | Upload/klik contoh gambar → **Deteksi gambar**. Hasil: gambar beranotasi, chip statistik (jumlah objek, rata-rata confidence, kecil/sedang/besar, resolusi, waktu inferensi), tabel deteksi (kelas, conf, ukuran, area, koordinat), tabel dataset vs deteksi, dan saran perbaikan dataset. |
| **Video** | Upload MP4/MOV/AVI → **Proses video**. Video panjang di-sampling otomatis (maks 900 frame), progress bar berjalan, lalu hasil anotasi diputar langsung di browser dan bisa diunduh. |

Catatan:

- Model otomatis memakai `runs/detect/*/weights/best.pt` terbaru; pilih run lain
  lewat dropdown **Model / run**.
- Video dikodekan ulang ke **H.264 MP4** memakai FFmpeg sistem agar bisa diputar
  di browser. Jika FFmpeg tidak ada di `PATH`, demo jatuh ke encoder `mp4v`
  bawaan OpenCV (beberapa browser mungkin tidak bisa memutarnya).
- Inference diserialisasi dengan lock supaya aman saat gambar dan video diproses
  bersamaan di GPU yang sama.
- File sementara hasil demo disimpan di `temp_uploads/gradio/` (tidak di-commit,
  dibersihkan otomatis setelah 12 jam).

### 4. Auto Balance Dataset (`balance_dataset.py`)

Membuat dataset baru yang **seimbang per class** dengan augmentasi (bbox-aware:
flip, rotasi, brightness/contrast, HSV, blur, noise, gamma). Folder sumber tidak
pernah ditimpa.

- Mode **Auto**: setiap class minoritas di tiap split (`train`/`valid`/`test`)
  ditambah otomatis sampai jumlah instance-nya sama dengan class terbanyak di
  split tersebut. Contoh: `crack=199, hole=62, leak=214, mold=167` → semua
  menjadi `214` (train).
- Mode **Custom**: tentukan jumlah target per split.
- Output bisa ke folder **child** (`dataset_balanced/`) atau **temporary**
  (`temp_uploads/balanced_datasets/`), lengkap dengan `data.yaml` dan
  `balance_report.txt`.

Dari Gradio: buka tab **Auto Balance Dataset** → pilih split → **Jalankan Auto
Balance**. Atau lewat CLI:

```powershell
python balance_dataset.py --source dataset --mode child --out dataset_balanced --splits train,valid,test --target auto
```

Status `BALANCED`/`IMBALANCED`, jumlah before/target/after, dan jumlah instance
yang ditambahkan per class ditampilkan di UI (preview dan tabel hasil).

---

## Setelan GPU-bound

Baik `main.py` maupun dashboard memakai setelan yang mengutamakan GPU:

| Setelan | Nilai | Alasan |
|---|---|---|
| `amp` | `True` | mixed precision: lebih cepat dan hemat VRAM |
| `cache` | `False` | dataset tidak dimuat seluruhnya ke RAM |
| `workers` | `2` | proses dataloader sedikit, RAM rendah |
| `batch` | `16` | GPU tetap sibuk memproses batch |
| `imgsz` | `640` | titik seimbang akurasi vs kecepatan |

Jika GPU masih idle (<50% utilisasi), naikkan `batch`. Jika muncul
`CUDA out of memory`, turunkan `batch` (8 → 4) atau `imgsz` (640 → 512).

---

## Perbandingan 25 / 50 / 100 Epoch

Nama run otomatis mengikuti epoch sehingga perbandingan mudah:

1. Tab **Training Config** → set Epochs `25` → **Start training**
   (tersimpan sebagai `yolo26n-25ep`).
2. Ulangi dengan `50` dan `100` epoch.
3. Tab **History & Compare** → **Refresh runs** → pilih ketiga run →
   **Compare selected**.
4. Amati overlay kurva mAP dan bar chart best mAP, lalu tentukan apakah
   penambahan epoch masih memberi perbaikan berarti (atau sudah flatten).

Gunakan seed yang sama (`42`) agar perbandingan adil, dan catat durasi tiap run
di tabel History.

---

## Hasil

Run referensi: `home-inspector-yolo26` — YOLO26n, 98 epoch (early stopping dari
100, patience 30), imgsz 640, batch 16, AMP on, optimizer auto (AdamW),
cosine LR, seed 42. Waktu training ±14 menit di RTX 4050 Laptop.

Model: 2.390.464 parameter, 5.4 GFLOPs.

Evaluasi pada split **valid** (114 gambar, 147 instance):

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---:|---:|---:|---:|
| 0.736 | 0.525 | 0.590 | 0.310 |

Artefak evaluasi tersimpan di
`runs/detect/home-inspector-yolo26/eval-val/` (confusion matrix, PR/F1/P/R).
Metrik per kelas, kurva per epoch, dan perbandingan run dapat dilihat langsung
di dashboard.

Catatan: recall masih relatif rendah, terutama untuk kelas dengan instance
sedikit (`hole`: 71 instance). Ini menjadi salah satu rekomendasi utama pada
checklist dokumentasi dan saran dataset di tab Model Test.

---

## Troubleshooting

| Masalah | Penyebab & solusi |
|---|---|
| `images not found ... \valid\images` | `path` di `data.yaml` relatif. Ubah menjadi path absolut folder `dataset`. |
| `CUDA out of memory` | Turunkan `batch` (16 → 8 → 4) atau `imgsz` (640 → 512). |
| Training jalan di CPU | `device` masih `cpu` atau PyTorch yang terpasang versi CPU. Pasang ulang dari index `cu128` dan cek `torch.cuda.is_available()`. |
| `RuntimeError` multiprocessing di Windows | Script standalone harus memakai `if __name__ == "__main__":`; `bokeh serve` dan `python -c` sudah aman. |
| Dashboard error `unexpected attribute 'value' to Checkbox` | Bokeh 3.x memakai `active` untuk Checkbox. |
| `UnknownReferenceError: can't resolve reference` / `Token is expired` di dashboard | Tab browser lama masih terhubung ke sesi server sebelumnya. Tutup semua tab dashboard lama, hentikan server, lalu jalankan ulang dengan `--session-token-expiration 86400` dan buka satu tab baru. |
| Run baru tidak muncul di History | Klik **Refresh runs** (daftar juga diperbarui otomatis setelah training selesai). |
| Grafik evaluasi tidak ada | Jalankan **Run evaluation** dulu; grafik disimpan di `eval-<split>/`, bukan di root run. |
| mAP sangat kecil setelah 1 epoch | Normal. Pipeline bisa diuji dengan 1–10 epoch, akurasi butuh puluhan–ratusan epoch. |

---

## Roadmap & Dokumentasi

Tab **Roadmap** membantu menyiapkan laporan dengan 7 fase:

1. Environment & reproducibility
2. Dataset
3. Training
4. Evaluation
5. Run comparison
6. Inference & packaging
7. Report & presentation

Setiap item punya penjelasan singkat tentang apa yang harus dicatat atau
di-screenshot. Progress disimpan di `roadmap_progress.json` (lokal, tidak
di-commit). Tombol **Export checklist (.md)** menghasilkan
`docs/documentation-checklist.md` berisi `[x]/[ ]` plus snapshot project
(versi PyTorch/CUDA, GPU, jumlah gambar per split, instance per kelas, box
kecil, daftar run dan folder evaluasi) yang bisa langsung dipakai sebagai
kerangka laporan.

---

## Lisensi & Kredit

- Kode project ini dibuat untuk keperluan akademik.
- **Ultralytics YOLO26** dan bobot pretrained mengikuti lisensi
  [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE).
- Dataset tidak disertakan di repo karena berasal dari Roboflow dengan lisensi
  **Private**; pastikan lisensi dataset mengizinkan penggunaan dan publikasi
  sebelum membagikannya.
- Dashboard dibangun dengan [Bokeh](https://bokeh.org/) dan
  [Ultralytics](https://docs.ultralytics.com/).
