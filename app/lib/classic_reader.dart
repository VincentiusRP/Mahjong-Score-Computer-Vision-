/// Pipeline classical computer vision (tanpa deep learning): foto -> daftar ubin.
///
/// Port 1:1 dari `classic/` (Python):
///  1. detect.find_row   : grayscale + top-hat + threshold bertingkat + morphology + kontur
///                         + minAreaRect -> deretan ubin.
///  2. detect.row_strip  : luruskan deretan jadi strip mendatar (warpAffine dari foto asli).
///  3. segment + refine  : dynamic programming memotong strip; skor tiap potongan dari SVM linear
///                         "seg" atas HOG + kepadatan edge Canny + warna HSV.
///  4. classify          : SVM linear "tile" atas HOG + Canny + warna + bag-of-visual-words SIFT
///                         dan ORB; dicoba strip tegak dan terbalik 180 derajat.
///  5. bestValid (repair): kalau tebakan utama bukan tangan menang, ganti 1-2 ubin.
///
/// Bobot SVM dan kosakata SIFT/ORB ada di `assets/models/classic_model.json`
/// (= runs/classic/model.json dari train_classic.py). SVM-nya cukup perkalian titik.
library;

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:mahjong_scorer/mahjong_scorer.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'hand_reader.dart' show PhotoQuality, ScanOutput, ScannedTile, measureQuality;

// ----------------------------------------------------------------------------- konstanta
// Sama dengan classic/detect.py dan classic/features.py.
const int kWork = 1280;
const int kStripH = 160;
const double kTileRatio = 0.78;
const int kMinTiles = 13, kMaxTiles = 18;
const List<int> kThresholds = [130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230];

const int kHogW = 48, kHogH = 72, kKpW = 96, kKpH = 144;
const int kHogCell = 8, kHogBins = 9;
const int kFastDim = 1512;

/// Nilai batas bawaan morphology OpenCV (Python memakainya otomatis; di Dart harus diberikan),
/// supaya tepi gambar tidak dianggap hitam saat erosi.
final cv.Scalar _morphBorder = cv.Scalar.all(double.maxFinite);

// ----------------------------------------------------------------------------- model

class ClassicModel {
  final List<String> classes;
  final Float32List segW; // [kFastDim]
  final double segB;
  final Float32List tileW; // [nClass * dimFull]
  final Float32List tileB;
  final Float32List siftVocab; // [kSift * 128]
  final Uint8List orbVocab; // [kOrb * 32]
  final int kSift, kOrb, dimFull;

  ClassicModel._(this.classes, this.segW, this.segB, this.tileW, this.tileB, this.siftVocab, this.orbVocab,
      this.kSift, this.kOrb, this.dimFull);

  factory ClassicModel.fromJson(String text) {
    final j = jsonDecode(text) as Map<String, dynamic>;
    Float32List flat(List rows) {
      final out = <double>[];
      for (final r in rows) {
        for (final v in r as List) {
          out.add((v as num).toDouble());
        }
      }
      return Float32List.fromList(out);
    }

    final classes = (j['classes'] as List).cast<String>();
    final seg = j['seg'] as Map<String, dynamic>, tile = j['tile'] as Map<String, dynamic>;
    final sift = j['sift_vocab'] as List, orb = j['orb_vocab'] as List;
    final tileW = flat(tile['W'] as List);
    final orbBytes = <int>[for (final r in orb) ...(r as List).cast<num>().map((v) => v.toInt())];
    return ClassicModel._(
      classes,
      flat(seg['W'] as List),
      ((seg['b'] as List).first as num).toDouble(),
      tileW,
      Float32List.fromList([for (final v in tile['b'] as List) (v as num).toDouble()]),
      flat(sift),
      Uint8List.fromList(orbBytes),
      sift.length,
      orb.length,
      tileW.length ~/ classes.length,
    );
  }
}

// ----------------------------------------------------------------------------- fitur

/// Rata-rata [m] (0/1) per sel grid [gx] kolom x [gy] baris; batas sel seperti numpy (j*h//gy).
List<double> _gridMean(Uint8List m, int w, int h, int gx, int gy) {
  final out = <double>[];
  for (var j = 0; j < gy; j++) {
    final y0 = j * h ~/ gy, y1 = (j + 1) * h ~/ gy;
    for (var i = 0; i < gx; i++) {
      final x0 = i * w ~/ gx, x1 = (i + 1) * w ~/ gx;
      var s = 0;
      for (var y = y0; y < y1; y++) {
        for (var x = x0; x < x1; x++) {
          s += m[y * w + x];
        }
      }
      out.add(s / ((y1 - y0) * (x1 - x0)));
    }
  }
  return out;
}

/// HOG Dalal-Triggs, sama dengan features.hog(): gradien [-1,0,1] (batas reflect-101), 9 bin
/// tak bertanda dengan interpolasi linear, sel 8x8, blok 2x2, L2-Hys.
void _hog(Uint8List g, int w, int h, Float32List out, int off) {
  final cy = h ~/ kHogCell, cx = w ~/ kHogCell;
  final cell = Float64List(cy * cx * kHogBins);
  for (var y = 0; y < cy * kHogCell; y++) {
    final ym = y == 0 ? 1 : y - 1, yp = y == h - 1 ? h - 2 : y + 1;
    for (var x = 0; x < cx * kHogCell; x++) {
      final xm = x == 0 ? 1 : x - 1, xp = x == w - 1 ? w - 2 : x + 1;
      final gx = (g[y * w + xp] - g[y * w + xm]).toDouble();
      final gy = (g[yp * w + x] - g[ym * w + x]).toDouble();
      final mag = math.sqrt(gx * gx + gy * gy);
      var ang = math.atan2(gy, gx) * 180 / math.pi;
      ang = ang % 180.0;
      final pos = ang / (180.0 / kHogBins) - 0.5;
      var b0 = pos.floor();
      final w1 = pos - b0;
      b0 %= kHogBins;
      final b1 = (b0 + 1) % kHogBins;
      final ci = ((y ~/ kHogCell) * cx + x ~/ kHogCell) * kHogBins;
      cell[ci + b0] += mag * (1 - w1);
      cell[ci + b1] += mag * w1;
    }
  }
  final blk = Float64List(4 * kHogBins);
  var o = off;
  for (var by = 0; by < cy - 1; by++) {
    for (var bx = 0; bx < cx - 1; bx++) {
      var k = 0;
      for (final (dy, dx) in const [(0, 0), (0, 1), (1, 0), (1, 1)]) {
        final ci = ((by + dy) * cx + bx + dx) * kHogBins;
        for (var b = 0; b < kHogBins; b++) {
          blk[k++] = cell[ci + b];
        }
      }
      for (var pass = 0; pass < 2; pass++) {
        var ss = 0.0;
        for (final v in blk) {
          ss += v * v;
        }
        final n = math.sqrt(ss + 1e-6);
        for (var i = 0; i < blk.length; i++) {
          blk[i] = pass == 0 ? math.min(blk[i] / n, 0.2) : blk[i] / n;
        }
      }
      for (final v in blk) {
        out[o++] = v;
      }
    }
  }
}

Uint8List _bytes(cv.Mat m) => Uint8List.fromList(m.data);

/// fast_features: HOG + edge Canny 4x6 + warna HSV 3x4. [gray] = crop grayscale, [bgr] = crop warna.
Float32List fastFeatures(cv.Mat gray, cv.Mat bgr, {Float32List? out}) {
  out ??= Float32List(kFastDim);
  final g = cv.resize(gray, (kHogW, kHogH), interpolation: cv.INTER_AREA);
  final gd = _bytes(g);
  _hog(gd, kHogW, kHogH, out, 0);
  var o = 1440;
  final e = cv.canny(g, 60, 140);
  final ed = _bytes(e);
  for (var i = 0; i < ed.length; i++) {
    ed[i] = ed[i] > 0 ? 1 : 0;
  }
  for (final v in _gridMean(ed, kHogW, kHogH, 4, 6)) {
    out[o++] = v;
  }
  final small = cv.resize(bgr, (kHogW, kHogH), interpolation: cv.INTER_AREA);
  final hsv = cv.cvtColor(small, cv.COLOR_BGR2HSV);
  final hd = _bytes(hsv);
  final n = kHogW * kHogH;
  final red = Uint8List(n), green = Uint8List(n), blue = Uint8List(n), dark = Uint8List(n);
  for (var i = 0; i < n; i++) {
    final h = hd[3 * i], s = hd[3 * i + 1], v = hd[3 * i + 2];
    final colored = s > 70 && v > 50;
    if (colored && (h < 10 || h > 165)) red[i] = 1;
    if (colored && h > 35 && h < 95) green[i] = 1;
    if (colored && h >= 95 && h < 135) blue[i] = 1;
    if (v < 80 && !colored) dark[i] = 1;
  }
  for (final m in [red, green, blue, dark]) {
    for (final v in _gridMean(m, kHogW, kHogH, 3, 4)) {
      out[o++] = v;
    }
  }
  for (final m in [g, e, small, hsv]) {
    m.dispose();
  }
  return out;
}

class _Kp {
  final cv.SIFT sift = cv.SIFT.create(nfeatures: 60, contrastThreshold: 0.03);
  final cv.ORB orb = cv.ORB.create(
      nFeatures: 80, scaleFactor: 1.2, nLevels: 4, edgeThreshold: 12, patchSize: 12, fastThreshold: 12);
}

/// BoVW SIFT + ORB dari crop grayscale (96x144, equalizeHist), akar + normalisasi L2.
void _bowFeatures(cv.Mat gray, ClassicModel m, _Kp kp, Float32List out, int off) {
  final r = cv.resize(gray, (kKpW, kKpH), interpolation: cv.INTER_AREA);
  final g = cv.equalizeHist(r);
  final empty = cv.Mat.empty();

  // SIFT: kata terdekat (jarak Euclid kuadrat)
  final (k1, d1) = kp.sift.detectAndCompute(g, empty);
  final hs = Float64List(m.kSift);
  if (d1.rows > 0) {
    final raw = Uint8List.fromList(d1.data);
    final dv = raw.buffer.asFloat32List(0, d1.rows * 128);
    for (var i = 0; i < d1.rows; i++) {
      var best = 0, bestD = double.infinity;
      for (var k = 0; k < m.kSift; k++) {
        var s = 0.0;
        for (var c = 0; c < 128; c++) {
          final t = dv[i * 128 + c] - m.siftVocab[k * 128 + c];
          s += t * t;
        }
        if (s < bestD) {
          bestD = s;
          best = k;
        }
      }
      hs[best] += 1;
    }
  }
  // ORB: kata terdekat (jarak Hamming)
  final (k2, d2) = kp.orb.detectAndCompute(g, empty);
  final ho = Float64List(m.kOrb);
  if (d2.rows > 0) {
    final dv = Uint8List.fromList(d2.data);
    for (var i = 0; i < d2.rows; i++) {
      var best = 0, bestD = 1 << 30;
      for (var k = 0; k < m.kOrb; k++) {
        var s = 0;
        for (var c = 0; c < 32; c++) {
          s += _pop[dv[i * 32 + c] ^ m.orbVocab[k * 32 + c]];
        }
        if (s < bestD) {
          bestD = s;
          best = k;
        }
      }
      ho[best] += 1;
    }
  }
  var o = off;
  for (final h in [hs, ho]) {
    var ss = 0.0;
    for (var i = 0; i < h.length; i++) {
      h[i] = math.sqrt(h[i]);
      ss += h[i] * h[i];
    }
    final n = math.sqrt(ss);
    for (final v in h) {
      out[o++] = n > 0 ? v / n : 0;
    }
  }
  for (final x in [r, g, empty, d1, d2]) {
    x.dispose();
  }
  k1.dispose();
  k2.dispose();
}

final Uint8List _pop = Uint8List.fromList([
  for (var i = 0; i < 256; i++) i.toRadixString(2).replaceAll('0', '').length,
]);

// ----------------------------------------------------------------------------- deteksi deretan

class _Prep {
  final Uint8List gray, top, lowSat;
  final int w, h;
  _Prep(this.gray, this.top, this.lowSat, this.w, this.h);
}

_Prep _prep(cv.Mat bgr) {
  final hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV);
  final gray0 = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY);
  final gray = cv.gaussianBlur(gray0, (5, 5), 0);
  final big = (math.max(bgr.rows, bgr.cols) * 0.16).toInt() | 1;
  final small = cv.resize(gray, (0, 0), fx: 0.25, fy: 0.25, interpolation: cv.INTER_AREA);
  final ks = (big ~/ 4) | 1;
  final kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (ks, ks));
  final opened = cv.morphologyEx(small, cv.MORPH_OPEN, kernel, borderValue: _morphBorder);
  final blurred = cv.blur(opened, (5, 5));
  final bg = cv.resize(blurred, (gray.cols, gray.rows), interpolation: cv.INTER_LINEAR);
  final top = cv.subtract(gray, bg);
  final hd = hsv.data;
  final n = bgr.rows * bgr.cols;
  final low = Uint8List(n);
  for (var i = 0; i < n; i++) {
    low[i] = hd[3 * i + 1] < 80 ? 1 : 0;
  }
  final out = _Prep(_bytes(gray), _bytes(top), low, bgr.cols, bgr.rows);
  for (final m in [hsv, gray0, gray, small, kernel, opened, blurred, bg, top]) {
    m.dispose();
  }
  return out;
}

cv.Mat _tileMask(_Prep p, int thr, int minSide) {
  final n = p.w * p.h;
  final m = Uint8List(n);
  for (var i = 0; i < n; i++) {
    if (p.gray[i] >= thr && p.top[i] >= 25 && p.lowSat[i] == 1) m[i] = 255;
  }
  final mat = cv.Mat.fromList(p.h, p.w, cv.MatType.CV_8UC1, m);
  final k = math.max(5, (minSide / 120).round() | 1);
  final k3 = cv.Mat.ones(3, 3, cv.MatType.CV_8UC1);
  final opened = cv.morphologyEx(mat, cv.MORPH_OPEN, k3, borderValue: _morphBorder);
  final rect = cv.getStructuringElement(cv.MORPH_RECT, (k, k));
  final closed = cv.morphologyEx(opened, cv.MORPH_CLOSE, rect, borderValue: _morphBorder);
  for (final x in [mat, k3, opened, rect]) {
    x.dispose();
  }
  return closed;
}

class _Rect {
  final double cx, cy, w, h, angle;
  const _Rect(this.cx, this.cy, this.w, this.h, this.angle);
}

(_Rect, double)? _rowScore(cv.VecPoint cnt, int W, int H) {
  final rr = cv.minAreaRect(cnt);
  final rw = rr.size.width, rh = rr.size.height;
  final long = math.max(rw, rh), short = math.min(rw, rh);
  if (short < 8) return null;
  final nEst = long / short / kTileRatio;
  if (nEst < kMinTiles * 0.6 || nEst > kMaxTiles * 1.5) return null;
  final fill = cv.contourArea(cnt) / (rw * rh + 1e-6);
  if (fill < 0.72) return null;
  final b = cv.boundingRect(cnt);
  final border = b.x <= 2 || b.y <= 2 || b.x + b.width >= W - 2 || b.y + b.height >= H - 2;
  final score = long * short * math.pow(fill, 4) * (border ? 0.8 : 1.0);
  return (_Rect(rr.center.x, rr.center.y, rw, rh, rr.angle), score.toDouble());
}

(_Rect, cv.Mat)? _findRow(cv.Mat small) {
  final p = _prep(small);
  final minSide = math.min(small.rows, small.cols);
  (_Rect, double)? best;
  cv.Mat? bestMask;
  for (final t in kThresholds) {
    final mask = _tileMask(p, t, minSide);
    final (cnts, hier) = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    var improved = false;
    for (var i = 0; i < cnts.length; i++) {
      final s = _rowScore(cnts[i], small.cols, small.rows);
      if (s != null && (best == null || s.$2 > best.$2)) {
        best = s;
        improved = true;
      }
    }
    cnts.dispose();
    hier.dispose();
    if (improved) {
      bestMask?.dispose();
      bestMask = mask;
    } else {
      mask.dispose();
    }
  }
  if (best == null) return null;
  return (best.$1, bestMask!);
}

/// Matriks affine strip -> foto (2x3, baris-utama) dan lebar strip. Sama dengan
/// detect.rect_frame + straighten.
(List<double>, int) _stripFrame(_Rect r, {double pad = 0.06}) {
  final a = r.angle * math.pi / 180;
  var ux = math.cos(a), uy = math.sin(a);
  var vx = -math.sin(a), vy = math.cos(a);
  var L = r.w, Hh = r.h;
  if (r.h > r.w) {
    final nux = vx, nuy = vy;
    vx = -ux;
    vy = -uy;
    ux = nux;
    uy = nuy;
    L = r.h;
    Hh = r.w;
  }
  final lead = ux.abs() >= uy.abs() ? ux : uy;
  if (lead < 0) {
    ux = -ux;
    uy = -uy;
    vx = -vx;
    vy = -vy;
  }
  L *= 1 + pad * 0.3;
  Hh *= 1 + pad;
  final s = kStripH / Hh;
  final outW = (L * s).round();
  final a00 = ux / s, a01 = vx / s, a10 = uy / s, a11 = vy / s;
  final a02 = r.cx - a00 * outW / 2 - a01 * kStripH / 2;
  final a12 = r.cy - a10 * outW / 2 - a11 * kStripH / 2;
  return ([a00, a01, a02, a10, a11, a12], outW);
}

// ----------------------------------------------------------------------------- strip -> ubin

class _Strip {
  final cv.Mat bgr, gray;
  final int w, h;
  final ClassicModel m;
  final _feat = Float32List(kFastDim);
  _Strip(this.bgr, this.gray, this.m)
      : w = bgr.cols,
        h = bgr.rows;

  cv.Rect _roi(int a, int b) => cv.Rect(a, 0, b - a, h);

  double segScore(int a, int b) {
    final r = _roi(a, b);
    final g = gray.region(r), c = bgr.region(r);
    fastFeatures(g, c, out: _feat);
    g.dispose();
    c.dispose();
    var s = m.segB;
    for (var i = 0; i < kFastDim; i++) {
      s += m.segW[i] * _feat[i];
    }
    return s;
  }
}

/// Dynamic programming memotong strip (segment() di pipeline.py) + refine().
List<int> _segment(_Strip st, Uint8List smask,
    {double wMinF = 0.45, double wMaxF = 1.0, double maxStep = 0.15, double smooth = 4.0}) {
  final H = st.h, W = st.w;
  final step = math.max(4, H ~/ 20);
  final cols = <int>[];
  for (var x = 0; x < W; x++) {
    var c = 0;
    for (var y = 0; y < H; y++) {
      if (smask[y * W + x] > 0) c++;
    }
    if (c / H > 0.4) cols.add(x);
  }
  final x0 = cols.isEmpty ? 0 : cols.first, x1 = cols.isEmpty ? W : cols.last + 1;
  final loX = math.max(0, x0 - (0.1 * H).toInt()), hiX = math.min(W, x1 + (0.1 * H).toInt());
  final nodes = <int>[for (var x = loX; x <= hiX; x += step) x];
  if (nodes.last != hiX) nodes.add(hiX);
  final N = nodes.length;
  final wmin = wMinF * H, wmax = wMaxF * H;
  final cache = <int, double>{};
  double seg(int i, int j) => cache.putIfAbsent(i * N + j, () => st.segScore(nodes[i], nodes[j]));

  final best = <int, double>{}; // kunci j*N+i -> skor
  final back = <int, int?>{};
  for (var i = 0; i < N; i++) {
    if (nodes[i] > x0 + 0.3 * H) continue;
    for (var j = i + 1; j < N; j++) {
      final w = nodes[j] - nodes[i];
      if (w < wmin) continue;
      if (w > wmax) break;
      final sc = seg(i, j);
      final key = j * N + i;
      if (sc > (best[key] ?? -1e18)) {
        best[key] = sc;
        back[key] = null;
      }
    }
  }
  for (var j = 0; j < N; j++) {
    for (var i = 0; i < j; i++) {
      final key = j * N + i;
      final cur = best[key];
      if (cur == null) continue;
      final w1 = nodes[j] - nodes[i];
      for (var k = j + 1; k < N; k++) {
        final w2 = nodes[k] - nodes[j];
        if (w2 < wmin) continue;
        if (w2 > wmax) break;
        final r = math.log(w2 / w1).abs();
        if (r > maxStep) continue;
        final sc = cur + seg(j, k) - smooth * r;
        final nk = k * N + j;
        if (sc > (best[nk] ?? -1e18)) {
          best[nk] = sc;
          back[nk] = key;
        }
      }
    }
  }
  int? endKey;
  var endSc = -1e18;
  best.forEach((key, sc) {
    if (nodes[key ~/ N] >= x1 - 0.3 * H && sc > endSc) {
      endSc = sc;
      endKey = key;
    }
  });
  if (endKey == null) return [x0, x1];
  int? key = endKey;
  final path = <int>[nodes[key! ~/ N]];
  while (key != null) {
    path.add(nodes[key % N]);
    key = back[key];
  }
  return _refine(st, path.reversed.toList(), step);
}

List<int> _refine(_Strip st, List<int> bounds, int radius, {int fine = 2, int passes = 2}) {
  final b = List<int>.of(bounds);
  final n = b.length;
  for (var p = 0; p < passes; p++) {
    for (var k = 0; k < n; k++) {
      final lo = k > 0 ? b[k - 1] + 6 : 0;
      final hi = k + 1 < n ? b[k + 1] - 6 : st.w;
      var bestX = b[k];
      double? bestS;
      for (var x = b[k] - radius; x <= b[k] + radius; x += fine) {
        if (x < lo || x > hi) continue;
        var s = 0.0;
        if (k > 0) s += st.segScore(b[k - 1], x);
        if (k + 1 < n) s += st.segScore(x, b[k + 1]);
        if (bestS == null || s > bestS) {
          bestX = x;
          bestS = s;
        }
      }
      b[k] = bestX;
    }
  }
  return b;
}

Float64List _tileScores(cv.Mat gray, cv.Mat bgr, ClassicModel m, _Kp kp) {
  final f = Float32List(m.dimFull);
  fastFeatures(gray, bgr, out: f);
  _bowFeatures(gray, m, kp, f, kFastDim);
  final nc = m.classes.length;
  final s = Float64List(nc);
  for (var c = 0; c < nc; c++) {
    var v = m.tileB[c].toDouble();
    final o = c * m.dimFull;
    for (var i = 0; i < m.dimFull; i++) {
      v += m.tileW[o + i] * f[i];
    }
    s[c] = v;
  }
  return s;
}

Float64List _logSoftmax(Float64List z, double t) {
  var mx = -double.infinity;
  for (final v in z) {
    mx = math.max(mx, v * t);
  }
  var se = 0.0;
  for (final v in z) {
    se += math.exp(v * t - mx);
  }
  final lse = math.log(se);
  return Float64List.fromList([for (final v in z) v * t - mx - lse]);
}

/// classify(): per ubin rata-rata skor dari batas asli dan geser +-4% (TTA), dua arah strip.
(List<List<ClassOption>>, List<Float64List>, bool) _classify(_Strip st, List<int> bounds,
    {double temp = 3.0, int top = 5}) {
  final kp = _Kp();
  final up = <Float64List>[], down = <Float64List>[];
  final nc = st.m.classes.length;
  for (var t = 0; t + 1 < bounds.length; t++) {
    final a = bounds[t], b = bounds[t + 1];
    final d = 0.04 * (b - a);
    final su = Float64List(nc), sd = Float64List(nc);
    for (final s in [0.0, -d, d]) {
      final xa = math.max(0.0, a + s).round(), xb = math.min(st.w.toDouble(), b + s).round();
      final r = cv.Rect(xa, 0, xb - xa, st.h);
      final g = st.gray.region(r), c = st.bgr.region(r);
      final g180 = cv.rotate(g, cv.ROTATE_180), c180 = cv.rotate(c, cv.ROTATE_180);
      final pu = _tileScores(g, c, st.m, kp), pd = _tileScores(g180, c180, st.m, kp);
      for (var i = 0; i < nc; i++) {
        su[i] += pu[i] / 3;
        sd[i] += pd[i] / 3;
      }
      for (final x in [g, c, g180, c180]) {
        x.dispose();
      }
    }
    up.add(su);
    down.add(sd);
  }
  double total(List<Float64List> ss) =>
      ss.fold(0.0, (acc, s) => acc + _logSoftmax(s, temp).reduce(math.max));
  final flipped = total(down) > total(up);
  final scores = flipped ? down : up;
  final toModel = [for (final n in st.m.classes) kModelClasses.indexOf(n)];
  final options = <List<ClassOption>>[];
  final lps = <Float64List>[];
  for (final s in scores) {
    final lp = _logSoftmax(s, temp);
    final order = List<int>.generate(nc, (i) => i)..sort((x, y) => lp[y].compareTo(lp[x]));
    options.add([for (final i in order.take(top)) (cls: toModel[i], score: lp[i])]);
    final byModel = Float64List(kModelClasses.length);
    for (var i = 0; i < nc; i++) {
      byModel[toModel[i]] = math.exp(lp[i]);
    }
    lps.add(byModel);
  }
  return (options, lps, flipped);
}

// ----------------------------------------------------------------------------- utama

/// Foto (JPEG/PNG bytes) -> ScanOutput, sinkron (panggil di isolate).
ScanOutput readHandClassic(Uint8List photo, ClassicModel model) {
  final sw = Stopwatch()..start();
  final full = cv.imdecode(photo, cv.IMREAD_COLOR);
  if (full.isEmpty) throw const FormatException('Foto tidak bisa dibaca.');
  final H0 = full.rows, W0 = full.cols;
  final scale = kWork / math.max(H0, W0);
  final small = cv.resize(full, (0, 0), fx: scale, fy: scale, interpolation: cv.INTER_AREA);
  final found = _findRow(small);
  if (found == null) {
    small.dispose();
    full.dispose();
    return ScanOutput(W0, H0, const [], sw.elapsed, PhotoQuality.none);
  }
  final (rect, mask) = found;

  // strip dari foto resolusi penuh
  final rFull = _Rect(rect.cx / scale, rect.cy / scale, rect.w / scale, rect.h / scale, rect.angle);
  final (A, outW) = _stripFrame(rFull);
  final aMat = cv.Mat.fromList(2, 3, cv.MatType.CV_64FC1, A);
  final strip = cv.warpAffine(full, aMat, (outW, kStripH),
      flags: cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode: cv.BORDER_REPLICATE);
  final aWork = cv.Mat.fromList(2, 3, cv.MatType.CV_64FC1, [for (final v in A) v * scale]);
  final smaskMat =
      cv.warpAffine(mask, aWork, (outW, kStripH), flags: cv.INTER_NEAREST | cv.WARP_INVERSE_MAP);
  final smask = _bytes(smaskMat);
  final gray = cv.cvtColor(strip, cv.COLOR_BGR2GRAY);
  final st = _Strip(strip, gray, model);

  var bounds = _segment(st, smask);
  final (options, probs, flipped) = _classify(st, bounds);
  final top = [for (final o in options) o.first.cls];
  final chosen = bestValid(options) ?? top;

  // kotak & crop tampilan per ubin (urut dari kiri ke kanan seperti dilihat pengguna)
  final quads = <List<double>>[];
  for (var t = 0; t + 1 < bounds.length; t++) {
    final xs = <double>[], ys = <double>[];
    for (final (px, py) in [(bounds[t], 0), (bounds[t + 1], 0), (bounds[t + 1], kStripH), (bounds[t], kStripH)]) {
      xs.add(A[0] * px + A[1] * py + A[2]);
      ys.add(A[3] * px + A[4] * py + A[5]);
    }
    quads.add([xs.reduce(math.min), ys.reduce(math.min), xs.reduce(math.max), ys.reduce(math.max)]);
  }
  final crops = <img.Image>[];
  final jpgs = <Uint8List>[];
  for (var t = 0; t + 1 < bounds.length; t++) {
    final c = _squareCrop(st, bounds[t], bounds[t + 1], flipped);
    jpgs.add(c);
    crops.add(img.decodeJpg(c)!);
  }
  var tiles = <ScannedTile>[
    for (var i = 0; i < options.length; i++)
      ScannedTile(
        code: kModelClasses[chosen[i]],
        prob: probs[i][chosen[i]],
        repaired: chosen[i] != top[i],
        x1: quads[i][0],
        y1: quads[i][1],
        x2: quads[i][2],
        y2: quads[i][3],
        crop: jpgs[i],
      ),
  ];
  if (flipped) tiles = tiles.reversed.toList();
  final boxes = [for (final q in quads) Detection(q[0], q[1], q[2], q[3], 1, 0)];
  final quality = measureQuality(img.Image(width: W0, height: H0, numChannels: 1), boxes, crops);

  for (final m in [full, small, mask, aMat, strip, aWork, smaskMat, gray]) {
    m.dispose();
  }
  bounds = const [];
  return ScanOutput(W0, H0, tiles, sw.elapsed, quality);
}

/// Crop persegi 128x128 berpusat di ubin pada strip (untuk tampilan & ukuran kualitas foto).
Uint8List _squareCrop(_Strip st, int a, int b, bool flipped) {
  const size = 128;
  final side = math.max(b - a, st.h) * 1.0;
  final cx = (a + b) / 2, cy = st.h / 2;
  final s = side / size;
  // keluaran (ox, oy) -> strip (cx - side/2 + ox*s, cy - side/2 + oy*s)
  final m = cv.Mat.fromList(2, 3, cv.MatType.CV_64FC1, [s, 0.0, cx - side / 2, 0.0, s, cy - side / 2]);
  var out = cv.warpAffine(st.bgr, m, (size, size),
      flags: cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode: cv.BORDER_REPLICATE);
  if (flipped) {
    final r = cv.rotate(out, cv.ROTATE_180);
    out.dispose();
    out = r;
  }
  final (_, jpg) = cv.imencode('.jpg', out);
  m.dispose();
  out.dispose();
  return jpg;
}

/// Hasil mentah untuk verifikasi (dibandingkan dengan Python): kode per ubin urut strip.
List<String> debugCodes(ScanOutput out) => [for (final t in out.tiles) t.code];
