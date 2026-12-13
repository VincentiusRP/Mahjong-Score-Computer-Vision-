# Aplikasi Skor Mahjong (Flutter, Android)

Foto tangan → baca ubin di HP dengan computer vision klasik (OpenCV lewat `opencv_dart` + SVM
linear, tanpa deep learning) → hitung fan → jelaskan untuk pemula.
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
| `classic_reader.dart` | **Inti pipeline**, port dari `../classic/`: cari deretan (top-hat, threshold, morphology, kontur, minAreaRect), strip (warpAffine), potong (DP + SVM seg), fitur HOG/Canny/HSV/SIFT/ORB, SVM tile, repair |
| `pipeline.dart` | Memuat `classic_model.json` dan menjalankan `readHandClassic` di isolate latar |
| `hand_reader.dart` | Kelas hasil (`ScanOutput`, `ScannedTile`) dan ukuran kualitas foto. Bagian YOLO di dalamnya hanya sisa pipeline lama |
| `verify_classic_main.dart` | Entrypoint uji: baca 13 foto `Answer/` langsung di HP dan bandingkan dengan kunci jawaban |

Mesin skor, postprocess, dan repair ada di package `../scorer`.

## Aset

| Path | Isi |
|---|---|
| `assets/models/classic_model.json` | Bobot SVM seg & tile + kosakata SIFT/ORB, salinan `runs/classic/model.json` |
| `assets/models/*.tflite` | Model YOLO lama. Tidak dimasukkan ke APK (pubspec hanya memuat `classic_model.json`) |
| `assets/tiles/*.png` | Gambar ubin dari set sendiri (tinggi 160 px), untuk tampilan |
| `assets/icon/` | Ikon aplikasi, dibuat oleh `tool/make_icon.py` |

Ganti ikon: ubah `tool/make_icon.py`, jalankan `python tool\make_icon.py`, lalu
`dart run flutter_launcher_icons`.

## Tes

```bat
flutter test                                :: unit test (crop, kualitas foto, contoh pola)
```

`opencv_dart` butuh compiler C++ (MSVC) untuk jalan sebagai Dart CLI di Windows, dan laptop ini
tidak punya. Karena itu pipeline diuji langsung di HP:

```bash
# Git Bash: MSYS_NO_PATHCONV=1 supaya path /sdcard tidak diubah
export MSYS_NO_PATHCONV=1
D=/sdcard/Android/data/com.mahjongscorer.mahjong_app/files/answer
adb shell mkdir -p $D
adb push ../Answer/. $D/
adb push ../data/real_test/answer_truth.json $D/
flutter build apk --release --target-platform android-arm64 -t lib/verify_classic_main.dart
adb install -r build/app/outputs/flutter-apk/app-release.apk
adb shell am start -n com.mahjongscorer.mahjong_app/.MainActivity
adb logcat -s flutter:I | grep VERIFY      # harus: TOTAL ubin 183/183, tangan tepat 13/13
```

Setelah itu build ulang tanpa `-t` untuk memasang aplikasi biasa lagi.

`tool/verify_hand_reader.dart` dan `tool/tflite_server.py` hanya untuk pipeline YOLO lama.

## Catatan build

- `opencv_dart` (`dartcv4` 2.3.3, OpenCV 4.13) di-compile lewat build hook dengan CMake + NDK
  dari Android SDK. Modul dibatasi ke imgproc, imgcodecs, features2d (`hooks:` di `pubspec.yaml`).
  Build pertama sekitar 13 menit.
- Heap Gradle 4 GB (RAM laptop 11,7 GB).
- Lint Android (AGP 9) butuh JDK 21. JDK 17 membuat lint crash dengan `List.removeLast()`.
- Ukuran APK release arm64 sekitar 29 MB.
