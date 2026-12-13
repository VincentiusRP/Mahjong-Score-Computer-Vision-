# Skor Mahjong Hong Kong

Aplikasi Android (Flutter) untuk pemula: foto 14 ubin tangan menang, aplikasi mengenali ubinnya
dengan **computer vision klasik** di HP (tanpa internet, tanpa deep learning), lalu menunjukkan
berapa fan tangan itu dan kenapa.

- PRD: https://claude.ai/artifact/7wXHp3FszhP4QVsNruTuJq
- Penjelasan pipeline lengkap (diagram, langkah, kamus istilah): [docs/pipeline.html](docs/pipeline.html),
  juga di https://claude.ai/artifact/BkvjqmhWU3fAH1egLytPJR

## Status (13 Des 2026)

| Bagian | Status |
|---|---|
| Pipeline classical (Python, `classic/`) | Selesai. 13 foto asli di `Answer/`: 183/183 ubin, 13/13 tangan benar |
| Pipeline classical di HP (`app/lib/classic_reader.dart`) | Selesai. Diuji di Galaxy A52s: 183/183, 13/13, sekitar 2,9 detik per foto |
| Mesin skor (Dart) | Selesai, aturan fan sudah dikonfirmasi |
| Aplikasi Flutter | Semua fitur PRD (P0 + P1), memakai pipeline classical (TFLite sudah dicopot) |

Catatan: 13 foto `Answer/` juga dipakai untuk memilih versi model, jadi angka di atas agak
optimis. Untuk angka yang adil, uji dengan foto baru.

## Cara kerja

```
foto ─> cari deretan ─> luruskan jadi strip ─> potong per ubin ─> kenali tiap ubin ─> repair ─> skor
        (grayscale,      (warpAffine,            (DP + SVM "seg"   (SVM "tile" atas     (best      (fan +
         top-hat,         tinggi 160 px)          atas HOG +        HOG + Canny + warna   valid)     penjelasan)
         threshold,                               Canny + warna)    + SIFT + ORB BoVW)
         morphology,
         kontur)
```

1. **Cari deretan** (`classic/detect.py`): foto diperkecil ke 1280 px, grayscale + Gaussian blur.
   Top-hat (gray dikurangi morphological opening) menghapus area terang yang luas seperti meja dan
   silau. Untuk ambang 130–230: mask = terang, top-hat ≥ 25, saturasi rendah. Lalu morphology
   open/close, `findContours`, `minAreaRect`. Blob yang panjang, padat, dan cocok untuk 13–18 ubin
   dipilih.
2. **Luruskan**: `warpAffine` dari foto resolusi penuh jadi strip mendatar tinggi 160 px.
3. **Potong** (`classic/pipeline.py`): dynamic programming memilih batas ubin (kandidat tiap 8 px)
   dengan total skor SVM "seg" tertinggi. SVM ini menilai "ubin utuh vs potongan meleset". Lebar
   ubin dibatasi 0,45–1,0 × tinggi dan berubah pelan karena perspektif. Tiap batas lalu dihaluskan
   per 2 px.
4. **Kenali**: fitur 1762 angka per ubin (`classic/features.py`):
   - HOG 1440 (arah gradien grayscale 48×72)
   - kepadatan edge Canny 24
   - porsi warna HSV merah/hijau/biru/gelap 48
   - bag-of-visual-words SIFT 150 dan ORB 100 (kosakata k-means)

   SVM linear "tile" (35 kelas) memberi skor. Tiap ubin dinilai di 3 posisi (geser ±4%), dan strip
   dicoba tegak dan terbalik 180°.
5. **Repair** (`repair.py`, port Dart di `scorer/`): foto yang di-scan selalu tangan menang. Kalau
   tebakan utama tidak valid, 1–2 ubin diganti dengan tebakan berikutnya yang membuat tangan valid.
6. **Mesin skor** (`scorer/`, Dart, berbasis aturan): pecah tangan jadi 4 set + 1 pasang (atau 7
   pasang / 13 yatim), hitung fan HK mode pemula, maksimum 10.

Machine learning yang dipakai hanya SVM linear (scikit-learn `LinearSVC`) dan k-means. Standarisasi
fitur dilipat ke bobot, jadi di HP SVM cukup perkalian titik.

### Data latih: sintetis dari 42 foto ubin

`Dataset mahjong/` berisi 42 foto, satu per jenis ubin. Langkahnya:

1. `synth/crop_tiles.py` memotongnya jadi PNG transparan di `data/tiles/`.
2. `classic/synth_strips.py` menempelkan ubin-ubin itu jadi 5000 strip deretan palsu. Isinya
   kombinasi tangan yang masuk akal, ditambah perspektif, sisi ubin, bayangan sela, efek cahaya
   dan latar meja. Batas tiap ubin dicatat di `.json` sebagai label.

## Struktur folder

| Path | Isi |
|---|---|
| `classic/` | **Pipeline classical** (Python): `detect.py`, `features.py`, `pipeline.py`, `synth_strips.py`, `train_classic.py`, `eval_classic.py` |
| `runs/classic/` | **Model yang dipakai**: `model.npz` (Python) dan `model.json` (aplikasi) |
| `runs/classic_eval/` | Strip hasil baca 13 foto asli, dengan label |
| `app/` | Aplikasi Flutter. Lihat [app/README.md](app/README.md) |
| `scorer/` | Package Dart murni: mesin skor, repair (dan postprocess YOLO lama). Lihat [scorer/README.md](scorer/README.md) |
| `synth/` | Crop ubin referensi + fungsi generator bersama (pemilih tangan, latar, efek cahaya) |
| `Dataset mahjong/` | 42 foto referensi, satu per jenis ubin (sumber semua data latih) |
| `Answer/` | 13 foto tangan asli untuk uji akhir |
| `data/tiles/` | Ubin hasil crop dari foto referensi (PNG transparan) |
| `data/backgrounds/` | Latar meja untuk generator |
| `data/real_test/answer_truth.json` | Kunci jawaban 13 foto di `Answer/` |
| `repair.py` | Acuan Python untuk repair di `scorer/` |
| `docs/pipeline.html` | Penjelasan pipeline untuk laporan |

`data/classic_strips/` (strip sintetis) tidak masuk git. Buat ulang dengan perintah di bawah.

## Lingkungan

- Python: `.venv` dengan `requirements.txt` + `scikit-learn` (1.10.0).
- Laptop: RTX 4050 6 GB, RAM 11,7 GB. Pipeline classical tidak butuh GPU, tapi RAM terbatas:
  training dengan `--max-strips 1200 --workers 2`. Training lebih besar pernah mati karena RAM habis.
- Toolchain aplikasi: Flutter 3.50.3 di `C:\flutter`, JDK 21 di `C:\Users\Vincent\.jdks`, Android
  SDK di `%LOCALAPPDATA%\Android\Sdk` (CMake 3.22.1 dan NDK 28 dipakai untuk compile OpenCV).

## Melatih ulang dari nol

```bat
:: 1. Crop ubin dari foto referensi -> data/tiles
.venv\Scripts\python synth\crop_tiles.py
:: 2. 5000 strip sintetis -> data/classic_strips
.venv\Scripts\python -m classic.synth_strips --n 5000
:: 3. Kosakata SIFT/ORB + SVM seg & tile (sekitar 11 menit). Tanpa --out, hasilnya MENIMPA model final di runs/classic
.venv\Scripts\python -m classic.train_classic --max-strips 1200 --workers 2 --out runs\classic_new
:: 4. Uji di 13 foto asli (--save menyimpan strip berlabel)
.venv\Scripts\python -m classic.eval_classic --model runs\classic_new\model.npz --save runs\classic_eval_new
:: 5. Kalau lebih bagus: salin ke runs/classic dan ke aplikasi
copy runs\classic_new\model.json app\assets\models\classic_model.json
```

Model yang dipakai sekarang adalah gabungan dua run:
- SVM seg dari run pertama (`train_classic` sebelum junk geser kecil ditambahkan);
- SVM tile dan kosakata dari run ketiga (dengan putaran 180° untuk ubin bulatan/bambu).

Run baru dari script sekarang menghasilkan keduanya sekaligus. SVM seg-nya sedikit lebih lemah di
foto asli (lihat bagian Hasil).

## Hasil di 13 foto asli

| Versi | Ubin benar | Tangan tepat |
|---|---|---|
| Model uji kecil (200 strip) | 131/183 | 6/13 |
| 1200 strip + pencarian deretan baru | 177/183 | 10/13 |
| + penghalusan batas + 3 posisi | 180/183 | 11/13 |
| + latihan ubin terbalik (final) | **183/183** | **13/13** |
| Final di HP (Dart, opencv_dart) | **183/183** | **13/13** |

## Aplikasi Android

```bat
cd app
flutter pub get
flutter build apk --release --target-platform android-arm64
adb install -r build\app\outputs\flutter-apk\app-release.apk
```

`opencv_dart` mengunduh OpenCV untuk Android dan meng-compile wrapper-nya dengan NDK. Build pertama
sekitar 13 menit, berikutnya sekitar 2 menit. Verifikasi 13 foto langsung di HP dijelaskan di
[app/README.md](app/README.md).

## Pipeline lama (YOLO, deep learning, hanya pembanding)

Sebelumnya ubin dibaca dengan detektor YOLO11n dan classifier YOLO11n-cls (TFLite). Hasilnya juga
13/13, tapi tidak memenuhi syarat tugas (harus computer vision klasik). Kodenya masih ada untuk
perbandingan, tapi tidak dipakai aplikasi:
- training dan evaluasi: `train.py`, `train_cls.py`, `eval_real.py`, `verify_tflite.py`,
  `postprocess.py`, `synth/generate.py`, `synth/make_crops.py`;
- model: `runs/mahjong_y11n*`, `runs/tile_cls`;
- sisa di aplikasi: `app/lib/hand_reader.dart`, `app/tool/verify_hand_reader.dart`.

Training-nya butuh torch CUDA dan venv kedua (`.venv-export`, `requirements-export.txt`) untuk
ekspor TFLite.
