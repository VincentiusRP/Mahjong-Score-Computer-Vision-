# Skor Mahjong Hong Kong

Aplikasi Android (Flutter) untuk pemula: foto 14 ubin tangan menang, aplikasi mengenali ubinnya
dengan computer vision di HP (tanpa internet), lalu menunjukkan berapa fan tangan itu dan kenapa.

PRD: https://claude.ai/artifact/7wXHp3FszhP4QVsNruTuJq

## Status (13 Des 2026)

| Bagian | Status |
|---|---|
| Model deteksi + classifier | Selesai. 13 foto asli di `Answer/`: 183/183 ubin, 13/13 tangan benar |
| Mesin skor (Dart) | Selesai, aturan fan sudah dikonfirmasi |
| Aplikasi Flutter | Semua fitur PRD (P0 + P1) ada, APK release sudah bisa di-build |
| Uji di HP | Belum (target: Galaxy A52s 5G) |

## Cara kerja

```
foto ──> detektor YOLO11n (640x640) ──> postprocess ──> crop tiap ubin dari foto asli
     ──> classifier YOLO11n-cls (128x128) ──> repair ──> mesin skor ──> fan + penjelasan
```

1. **Detektor** mencari kotak tiap ubin. Dilatih hanya dengan gambar sintetis dari foto set ubin sendiri.
2. **Postprocess**: NMS tanpa kelas, cari garis deretan ubin, buang kotak di luar deretan atau dobel.
3. **Classifier** menebak jenis tiap ubin dari crop resolusi penuh. Lebih akurat daripada kelas dari detektor.
4. **Repair**: foto yang di-scan selalu tangan menang. Kalau tebakan utama tidak valid, 1–2 ubin
   diganti dengan tebakan kedua yang membuat tangan valid dengan skor tertinggi.
5. **Mesin skor** memecah tangan jadi 4 set + 1 pasang (atau 7 pasang / 13 yatim) dan menghitung fan.

## Struktur folder

| Path | Isi |
|---|---|
| `app/` | Aplikasi Flutter. Lihat [app/README.md](app/README.md) |
| `scorer/` | Package Dart murni: mesin skor, postprocess, repair. Lihat [scorer/README.md](scorer/README.md) |
| `synth/` | Generator dataset sintetis (Python) |
| `Dataset mahjong/` | 42 foto referensi, satu per jenis ubin (sumber semua data latih) |
| `Answer/` | 13 foto tangan asli untuk uji akhir |
| `data/tiles/` | Ubin hasil crop dari foto referensi (PNG transparan) |
| `data/backgrounds/` | Latar meja untuk generator |
| `data/synthetic_v2/` | Dataset deteksi sintetis (format YOLO) |
| `data/crops/` | Dataset classifier (crop 128 px dari `synthetic_v2`) |
| `data/real_test/answer_truth.json` | Kunci jawaban 13 foto di `Answer/` |
| `runs/mahjong_y11n/` | Detektor v1 (hanya deretan mendatar). Titik awal v2 |
| `runs/mahjong_y11n_v2/` | **Detektor yang dipakai.** `weights/tflite/best_float32.tflite` |
| `runs/tile_cls/` | **Classifier yang dipakai.** `weights/tflite/best_float32.tflite` + `classes.json` |
| `postprocess.py`, `repair.py` | Acuan Python untuk port Dart di `scorer/` |
| `train.py`, `train_cls.py` | Training detektor / classifier |
| `eval_real.py` | Nilai model `.pt` di 13 foto asli |
| `verify_tflite.py` | Nilai pipeline lengkap pakai file TFLite (sama persis dengan aplikasi) |

## Lingkungan

Dua virtualenv Python, karena paket ekspor TFLite bentrok dengan torch CUDA:

| Venv | Untuk | Paket |
|---|---|---|
| `.venv` | generate data, training, `eval_real.py` | `requirements.txt` (torch CUDA 12.8 dipasang terpisah) |
| `.venv-export` | ONNX → TFLite, `verify_tflite.py`, `app/tool/verify_hand_reader.dart` | `requirements-export.txt` |

Laptop: RTX 4050 6 GB, RAM 11,7 GB. Pakai `--workers 2` dan `cache=False`, dan jangan jalankan
dua training sekaligus: job panjang bisa mati karena RAM habis.

Toolchain aplikasi: Flutter 3.50.3 di `C:\flutter`, JDK 21 di `C:\Users\Vincent\.jdks`
(diatur lewat `flutter config --jdk-dir`), Android SDK di `%LOCALAPPDATA%\Android\Sdk`.

## Melatih ulang dari nol

```bat
:: 1. Crop ubin dari foto referensi -> data/tiles
python synth\crop_tiles.py
:: 2. Dataset deteksi sintetis -> data/synthetic_v2
.venv\Scripts\python synth\generate.py --n 6000
:: 3. Detektor
.venv\Scripts\python train.py --name mahjong_y11n_v2
:: 4. Dataset + training classifier
.venv\Scripts\python synth\make_crops.py
.venv\Scripts\python train_cls.py
:: 5. Uji di foto asli
.venv\Scripts\python eval_real.py
```

Ekspor ke TFLite: ultralytics menolak ekspor TFLite di Windows, jadi lewat ONNX.

```bat
.venv\Scripts\yolo export model=runs\tile_cls\weights\best.pt format=onnx imgsz=128
.venv-export\Scripts\onnx2tf -i runs\tile_cls\weights\best.onnx -o runs\tile_cls\weights\tflite
.venv-export\Scripts\python verify_tflite.py
```

(Sama untuk detektor dengan `imgsz=640`.) Pakai hanya `best_float32.tflite`, karena float16 dari
onnx2tf gagal di TFLite CPU. Setelah itu salin kedua file ke `app/assets/models/` sebagai
`detector.tflite` dan `classifier.tflite`, ditambah `classes.json` sebagai `classifier_classes.json`.
