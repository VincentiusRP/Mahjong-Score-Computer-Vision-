/// Inti pipeline foto -> ubin, Dart murni (tanpa Flutter / TFLite) supaya bisa dites di laptop.
/// Port dari `verify_tflite.py` (acuan, 13/13 tangan benar):
///  1. Detektor: letterbox 640x640 (pad abu 114, di tengah), RGB float 0..1, NHWC.
///  2. postprocess (NMS tanpa kelas + filter deretan) dari package mahjong_scorer.
///  3. Classifier: crop persegi dari foto ASLI (sisi = sisi terpanjang kotak x 1.15), 128x128.
///  4. repair: kalau tebakan utama bukan tangan valid, ganti 1-2 ubin dengan pilihan berikutnya.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:mahjong_scorer/mahjong_scorer.dart';

const int kDetSize = 640;
const int kClsSize = 128;
const double kCropPad = 1.15;

/// Di bawah ini ubin diberi tanda kuning supaya dicek pengguna (PRD F6).
const double kSureProb = 0.80;

/// Satu model: input datar float32 NHWC -> output datar float32.
abstract class TileModel {
  Float32List run(Float32List input);

  /// Bentuk output, mis. [1, 39, 8400].
  List<int> get outputShape;
}

class ScannedTile {
  /// Kode ubin, mis. "3m", "east", "bunga".
  final String code;

  /// Probabilitas classifier untuk [code].
  final double prob;

  /// true kalau [code] bukan tebakan pertama classifier (diganti oleh repair).
  final bool repaired;

  /// Kotak di foto (koordinat sesudah rotasi EXIF).
  final double x1, y1, x2, y2;

  /// Crop ubin 128x128 (JPEG) untuk ditampilkan.
  final Uint8List crop;

  const ScannedTile({
    required this.code,
    required this.prob,
    required this.repaired,
    required this.x1,
    required this.y1,
    required this.x2,
    required this.y2,
    required this.crop,
  });

  bool get unsure => repaired || prob < kSureProb;
}

class ScanOutput {
  final int width, height;
  final List<ScannedTile> tiles;
  final Duration elapsed;
  final PhotoQuality quality;
  const ScanOutput(this.width, this.height, this.tiles, this.elapsed, this.quality);
}

/// Ukuran kualitas foto, dihitung dari crop ubin (PRD F3).
class PhotoQuality {
  /// Rata-rata kecerahan muka ubin, 0..255.
  final double brightness;

  /// Ketajaman: median variansi Laplacian crop abu-abu 128x128.
  final double sharpness;

  /// Porsi piksel muka ubin yang putih jenuh (pantulan lampu).
  final double glare;

  /// Ada ubin yang menempel di tepi foto (kemungkinan ada yang terpotong).
  final bool touchesEdge;

  const PhotoQuality({
    required this.brightness,
    required this.sharpness,
    required this.glare,
    required this.touchesEdge,
  });

  static const none = PhotoQuality(brightness: 0, sharpness: 0, glare: 0, touchesEdge: false);

  // Ambang dikalibrasi di tool/verify_hand_reader.dart --quality (13 foto asli + versi rusak).
  static const double minBrightness = kMinBrightness;
  static const double minSharpness = kMinSharpness;
  static const double maxGlare = kMaxGlare;

  /// Pesan untuk pengguna; kosong kalau foto baik. Ubin di tepi hanya diperingatkan kalau
  /// tangannya belum lengkap ([handComplete] false): di foto asli, deretan lengkap bisa
  /// menempel ke tepi tanpa ada yang terpotong.
  List<String> warnings({bool handComplete = false}) => [
        if (brightness > 0 && brightness < minBrightness) 'Foto terlalu gelap. Cari tempat yang lebih terang.',
        if (sharpness > 0 && sharpness < minSharpness) 'Foto buram. Pegang HP diam-diam dan ketuk layar untuk fokus.',
        if (glare > maxGlare) 'Ada pantulan lampu di ubin. Geser sedikit posisi HP atau lampunya.',
        if (touchesEdge && !handComplete) 'Ada ubin di tepi foto, mungkin terpotong. Mundurkan HP sedikit.',
      ];
}

// Kalibrasi 2026-12-13 (tool/verify_hand_reader.dart --quality). 13 foto asli: terang 161-178,
// tajam 4756-13942, silau maks 3,8%. Versi rusak: gelap 48-53, buram 5-12 (gelap tapi tajam
// 444-1189), terlalu terang 57-65%.
const double kMinBrightness = 90;
const double kMinSharpness = 300;
const double kMaxGlare = 0.08;

PhotoQuality measureQuality(img.Image image, List<Detection> boxes, List<img.Image> crops) {
  if (crops.isEmpty) return PhotoQuality.none;
  var lumSum = 0.0, lumN = 0, bright = 0;
  final sharp = <double>[];
  for (final c in crops) {
    // Hanya bagian tengah crop (muka ubin), bukan meja di sekitarnya.
    final g = List<double>.filled(c.width * c.height, 0);
    for (final p in c) {
      g[p.y * c.width + p.x] = 0.299 * p.r + 0.587 * p.g + 0.114 * p.b;
    }
    final m0 = c.width ~/ 4, m1 = c.width - m0;
    for (var y = m0; y < m1; y++) {
      for (var x = m0; x < m1; x++) {
        final v = g[y * c.width + x];
        lumSum += v;
        lumN++;
        if (v >= 250) bright++;
      }
    }
    var s = 0.0, s2 = 0.0, n = 0;
    for (var y = 1; y < c.height - 1; y++) {
      for (var x = 1; x < c.width - 1; x++) {
        final i = y * c.width + x;
        final l = g[i - 1] + g[i + 1] + g[i - c.width] + g[i + c.width] - 4 * g[i];
        s += l;
        s2 += l * l;
        n++;
      }
    }
    sharp.add(s2 / n - (s / n) * (s / n));
  }
  sharp.sort();
  final margin = 0.005 * math.max(image.width, image.height);
  final edge = boxes.any((d) =>
      d.x1 <= margin || d.y1 <= margin || d.x2 >= image.width - margin || d.y2 >= image.height - margin);
  return PhotoQuality(
    brightness: lumSum / lumN,
    sharpness: sharp[sharp.length ~/ 2],
    glare: bright / lumN,
    touchesEdge: edge,
  );
}

/// Seluruh pipeline, sinkron. [clsNames] = urutan kelas classifier (classes.json).
ScanOutput readHand(Uint8List photo, TileModel det, TileModel cls, List<String> clsNames) {
  final decoded = img.decodeImage(photo);
  if (decoded == null) throw const FormatException('Foto tidak bisa dibaca.');
  return readHandImage(img.bakeOrientation(decoded), det, cls, clsNames);
}

/// Sama dengan [readHand], untuk foto yang sudah di-decode (dan diputar sesuai EXIF).
ScanOutput readHandImage(img.Image image, TileModel det, TileModel cls, List<String> clsNames) {
  final sw = Stopwatch()..start();

  final raw = _detect(det, image);
  final kept = postprocess(raw);

  final toModel = [for (final n in clsNames) kModelClasses.indexOf(n)];
  final options = <List<ClassOption>>[];
  final probs = <List<double>>[];
  final crops = <img.Image>[];
  for (final d in kept) {
    final side = math.max(d.x2 - d.x1, d.y2 - d.y1) * kCropPad;
    final crop = cropSquare(image, d.cx, d.cy, side, kClsSize);
    crops.add(crop);
    final p = cls.run(_toInput(crop));
    final order = List<int>.generate(p.length, (i) => i)..sort((a, b) => p[b].compareTo(p[a]));
    final opt = <ClassOption>[
      for (final i in order.take(5))
        if (p[i] >= 1e-3) (cls: toModel[i], score: math.log(math.max(p[i], 1e-9))),
    ];
    options.add(opt.isEmpty ? [(cls: toModel[order.first], score: 0.0)] : opt);
    final byModel = List<double>.filled(kModelClasses.length, 0);
    for (var i = 0; i < p.length; i++) {
      byModel[toModel[i]] = p[i];
    }
    probs.add(byModel);
  }

  final top = [for (final o in options) o.first.cls];
  final chosen = bestValid(options) ?? top;
  final tiles = [
    for (var i = 0; i < kept.length; i++)
      ScannedTile(
        code: kModelClasses[chosen[i]],
        prob: probs[i][chosen[i]],
        repaired: chosen[i] != top[i],
        x1: kept[i].x1,
        y1: kept[i].y1,
        x2: kept[i].x2,
        y2: kept[i].y2,
        crop: img.encodeJpg(crops[i], quality: 85),
      ),
  ];
  return ScanOutput(image.width, image.height, tiles, sw.elapsed, measureQuality(image, kept, crops));
}

List<Detection> _detect(TileModel det, img.Image image) {
  final r = kDetSize / math.max(image.width, image.height);
  final nw = (image.width * r).round(), nh = (image.height * r).round();
  final px = (kDetSize - nw) ~/ 2, py = (kDetSize - nh) ~/ 2;
  final small = img.copyResize(image, width: nw, height: nh, interpolation: img.Interpolation.linear);
  final input = Float32List(kDetSize * kDetSize * 3)..fillRange(0, kDetSize * kDetSize * 3, 114 / 255);
  for (final p in small) {
    final o = ((p.y + py) * kDetSize + p.x + px) * 3;
    input[o] = p.r / 255;
    input[o + 1] = p.g / 255;
    input[o + 2] = p.b / 255;
  }

  var out = det.run(input);
  final shape = det.outputShape; // [1, 39, 8400] atau [1, 8400, 39]
  const ch = 4 + 35;
  var anchors = shape[2];
  if (shape[1] != ch) {
    anchors = shape[1];
    final t = Float32List(out.length);
    for (var a = 0; a < anchors; a++) {
      for (var c = 0; c < ch; c++) {
        t[c * anchors + a] = out[a * ch + c];
      }
    }
    out = t;
  }
  // Ekspor onnx2tf memberi piksel 640; ekspor ultralytics langsung memberi 0..1.
  var maxXY = 0.0;
  for (var a = 0; a < anchors; a++) {
    maxXY = math.max(maxXY, out[a]);
  }
  final scale = maxXY <= 2 ? kDetSize.toDouble() : 1.0;

  final dets = decodeYolo(out, numAnchors: anchors, scaleX: scale, scaleY: scale);
  return [
    for (final d in dets)
      Detection((d.x1 - px) / r, (d.y1 - py) / r, (d.x2 - px) / r, (d.y2 - py) / r, d.conf, d.cls),
  ];
}

Float32List _toInput(img.Image crop) {
  final x = Float32List(crop.width * crop.height * 3);
  var o = 0;
  for (final p in crop) {
    x[o++] = p.r / 255;
    x[o++] = p.g / 255;
    x[o++] = p.b / 255;
  }
  return x;
}

/// Crop persegi [side] piksel berpusat di (cx, cy), diubah ke [size]x[size]; tepi foto
/// direplikasi. Sama dengan `crop_square()` di synth/make_crops.py: cv2.warpAffine tidak
/// mendukung INTER_AREA dan selalu memakai bilinear, jadi di sini juga bilinear.
img.Image cropSquare(img.Image src, double cx, double cy, double side, int size) {
  final out = img.Image(width: size, height: size);
  final s = side / size; // piksel sumber per piksel keluaran
  final x0 = cx - side / 2, y0 = cy - side / 2;
  final w = src.width, h = src.height;
  int cxi(int x) => x < 0 ? 0 : (x >= w ? w - 1 : x);
  int cyi(int y) => y < 0 ? 0 : (y >= h ? h - 1 : y);

  for (var oy = 0; oy < size; oy++) {
    for (var ox = 0; ox < size; ox++) {
      // Bilinear, pusat piksel seperti cv2.
      final fx = x0 + (ox + 0.5) * s - 0.5, fy = y0 + (oy + 0.5) * s - 0.5;
      final ix = fx.floor(), iy = fy.floor();
      final ax = fx - ix, ay = fy - iy;
      final p00 = src.getPixel(cxi(ix), cyi(iy)), p10 = src.getPixel(cxi(ix + 1), cyi(iy));
      final p01 = src.getPixel(cxi(ix), cyi(iy + 1)), p11 = src.getPixel(cxi(ix + 1), cyi(iy + 1));
      double lerp(num a, num b, num c, num d) =>
          (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay;
      out.setPixelRgb(ox, oy, lerp(p00.r, p10.r, p01.r, p11.r).round(),
          lerp(p00.g, p10.g, p01.g, p11.g).round(), lerp(p00.b, p10.b, p01.b, p11.b).round());
    }
  }
  return out;
}
