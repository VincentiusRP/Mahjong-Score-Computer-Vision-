# Aplikasi Skor Mahjong (Flutter, Android)

Foto tangan → baca ubin di HP (TFLite) → hitung fan → jelaskan untuk pemula.
Antarmuka Bahasa Indonesia, nama pola juga dalam aksara Tionghoa.

## Menjalankan

```bat
cd app
flutter pub get
flutter run --release          :: HP Android tersambung USB (USB debugging aktif)
flutter build apk --release    :: hasil: build\app\outputs\flutter-apk\app-release.apk
```

## Isi `lib/`

| File | Isi |
|---|---|
| `main.dart` | Tema aplikasi; model dimuat sekali saat aplikasi dibuka |
| `home_screen.dart` | Layar utama: cara pakai, tombol kamera dan galeri |
| `camera_screen.dart` | Kamera dengan kotak panduan deretan ubin (PRD F1) |
| `result_screen.dart` | Hasil: total fan, ubin terbaca (tanda kuning = perlu dicek), koreksi, susunan set, kartu pola, peringatan kualitas foto |
| `tile_widgets.dart` | Gambar ubin dan lembar pemilih ubin pengganti (F7) |
| `fan_examples.dart` | Aturan + contoh tangan untuk tiap pola (F13) |
| `hand_reader.dart` | Inti pipeline, Dart murni: letterbox, decode YOLO, crop, classifier, repair, kualitas foto |
| `pipeline.dart` | Menjalankan `hand_reader` dengan model TFLite di isolate latar |

Mesin skor, postprocess, dan repair ada di package `../scorer`.

## Aset

| Path | Isi |
|---|---|
| `assets/models/detector.tflite` | Detektor, dari `runs/mahjong_y11n_v2` |
| `assets/models/classifier.tflite` + `classifier_classes.json` | Classifier, dari `runs/tile_cls` |
| `assets/tiles/*.png` | Gambar ubin dari set sendiri (tinggi 160 px), untuk tampilan |
| `assets/icon/` | Ikon aplikasi, dibuat oleh `tool/make_icon.py` |

Ganti ikon: ubah `tool/make_icon.py`, jalankan `python tool\make_icon.py`, lalu
`dart run flutter_launcher_icons`.

## Tes

```bat
flutter test                                :: unit test (crop, kualitas foto, contoh pola)
dart run tool\verify_hand_reader.dart       :: pipeline Dart pada 13 foto asli, harus 13/13
dart run tool\verify_hand_reader.dart --quality   :: ukuran kualitas foto asli vs versi rusak
```

`tflite_flutter` tidak punya library native resmi untuk Windows. Karena itu
`verify_hand_reader.dart` menjalankan model lewat `tool/tflite_server.py` (Python di
`..\.venv-export`). Semua logika selain inferensi model adalah kode yang sama dengan di HP.

## Catatan build

- `android/gradle.properties`: `kotlin.jvm.target.validation.mode=warning`, karena plugin
  `tflite_flutter` memakai target Java 11 untuk Java dan 17 untuk Kotlin. Heap Gradle 4 GB
  (RAM laptop 11,7 GB).
- Lint Android (AGP 9) butuh JDK 21. JDK 17 membuat lint crash dengan `List.removeLast()`.
- Ukuran APK release sekitar 86 MB; sebagian besar dari dua model dan library TFLite.
