/// Pasca-proses deteksi tile: dari keluaran mentah YOLO (TFLite) ke daftar tile satu tangan.
///
/// Port dari `postprocess.py` (acuan Python, dinilai dengan `eval_real.py`):
///  1. [decodeYolo]: tensor [4 + kelas, anchor] -> kotak dengan kelas terbaik per anchor.
///  2. [postprocess]: buang conf rendah, NMS tanpa kelas, cari garis deretan,
///     buang kotak jauh dari garis / dobel / terpisah celah besar.
library;

import 'dart:math' as math;

/// Urutan kelas model YOLO (sama dengan data.yaml).
const List<String> kModelClasses = [
  '1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m',
  '1s', '2s', '3s', '4s', '5s', '6s', '7s', '8s', '9s',
  '1p', '2p', '3p', '4p', '5p', '6p', '7p', '8p', '9p',
  'east', 'south', 'west', 'north', 'white', 'green', 'red', 'bunga',
];

class Detection {
  final double x1, y1, x2, y2;
  final double conf;

  /// Indeks di [kModelClasses].
  final int cls;

  const Detection(this.x1, this.y1, this.x2, this.y2, this.conf, this.cls);

  String get code => kModelClasses[cls];
  double get cx => (x1 + x2) / 2;
  double get cy => (y1 + y2) / 2;
  double get shortSide => math.min(x2 - x1, y2 - y1);

  @override
  String toString() => '$code(${conf.toStringAsFixed(2)})';
}

/// Decode keluaran YOLO11 TFLite: [output] berbentuk [4 + numClasses][numAnchors] dalam satu
/// list datar (channel-first, seperti `[1, 39, 8400]` dari ultralytics). Kotak dalam format
/// cx, cy, w, h; dikali [scale] untuk mengubah ke piksel (TFLite ultralytics: ternormalisasi 0..1).
List<Detection> decodeYolo(
  List<double> output, {
  required int numAnchors,
  int numClasses = 35,
  double minConf = 0.05,
  double scaleX = 1,
  double scaleY = 1,
}) {
  assert(output.length == (4 + numClasses) * numAnchors);
  final dets = <Detection>[];
  for (var a = 0; a < numAnchors; a++) {
    var best = -1;
    var bestScore = minConf;
    for (var c = 0; c < numClasses; c++) {
      final s = output[(4 + c) * numAnchors + a];
      if (s > bestScore) {
        bestScore = s;
        best = c;
      }
    }
    if (best < 0) continue;
    final cx = output[a] * scaleX;
    final cy = output[numAnchors + a] * scaleY;
    final w = output[2 * numAnchors + a] * scaleX;
    final h = output[3 * numAnchors + a] * scaleY;
    dets.add(Detection(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, bestScore, best));
  }
  return dets;
}

double iou(Detection a, Detection b) {
  final ix = math.max(0.0, math.min(a.x2, b.x2) - math.max(a.x1, b.x1));
  final iy = math.max(0.0, math.min(a.y2, b.y2) - math.max(a.y1, b.y1));
  final inter = ix * iy;
  final union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/// NMS tanpa melihat kelas: satu tile fisik hanya boleh punya satu kotak.
List<Detection> agnosticNms(List<Detection> dets, double iouThr) {
  final sorted = [...dets]..sort((a, b) => b.conf.compareTo(a.conf));
  final keep = <Detection>[];
  for (final d in sorted) {
    if (keep.every((k) => iou(d, k) < iouThr)) keep.add(d);
  }
  return keep;
}

double _median(List<double> xs) {
  final s = [...xs]..sort();
  final n = s.length;
  return n.isOdd ? s[n ~/ 2] : (s[n ~/ 2 - 1] + s[n ~/ 2]) / 2;
}

class _Span {
  final double mid, half;
  final Detection d;
  _Span(this.mid, this.half, this.d);
}

/// Dari kandidat mentah ke tile satu tangan, diurutkan sepanjang deretan.
List<Detection> postprocess(
  List<Detection> candidates, {
  double conf = 0.3,
  double iouThr = 0.5,
  double overlapThr = 0.5,
  double gapTiles = 2.5,
}) {
  var dets = agnosticNms(candidates.where((d) => d.conf >= conf).toList(), iouThr);
  if (dets.length < 2) return dets;

  // 1. Garis deretan: pasangan titik tengah dengan inlier terbanyak (seri: jumlah conf).
  final tol = 0.5 * _median(dets.map((d) => d.shortSide).toList());
  List<bool>? bestInl;
  var bestN = -1;
  var bestConf = -1.0;
  for (var i = 0; i < dets.length; i++) {
    for (var j = i + 1; j < dets.length; j++) {
      final vx = dets[j].cx - dets[i].cx, vy = dets[j].cy - dets[i].cy;
      final n = math.sqrt(vx * vx + vy * vy);
      if (n < 1e-6) continue;
      final nx = -vy / n, ny = vx / n;
      final inl = [
        for (final d in dets) ((d.cx - dets[i].cx) * nx + (d.cy - dets[i].cy) * ny).abs() < tol
      ];
      var cnt = 0;
      var cs = 0.0;
      for (var k = 0; k < dets.length; k++) {
        if (inl[k]) {
          cnt++;
          cs += dets[k].conf;
        }
      }
      if (cnt > bestN || (cnt == bestN && cs > bestConf)) {
        bestN = cnt;
        bestConf = cs;
        bestInl = inl;
      }
    }
  }
  if (bestInl == null) return dets;

  // Garis akhir: PCA 2D di semua inlier.
  final inliers = [for (var k = 0; k < dets.length; k++) if (bestInl[k]) dets[k]];
  final mx = inliers.map((d) => d.cx).reduce((a, b) => a + b) / inliers.length;
  final my = inliers.map((d) => d.cy).reduce((a, b) => a + b) / inliers.length;
  var sxx = 0.0, syy = 0.0, sxy = 0.0;
  for (final d in inliers) {
    final dx = d.cx - mx, dy = d.cy - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  final theta = 0.5 * math.atan2(2 * sxy, sxx - syy);
  var ux = math.cos(theta), uy = math.sin(theta);
  // Arah baku supaya urutan stabil: ke kanan, atau ke bawah untuk deretan vertikal.
  if ((ux.abs() >= uy.abs() ? ux : uy) < 0) {
    ux = -ux;
    uy = -uy;
  }
  final nx = -uy, ny = ux;
  dets = dets.where((d) => ((d.cx - mx) * nx + (d.cy - my) * ny).abs() < tol).toList();

  // 2. Proyeksi ke garis; buang kotak yang menumpuk dengan kotak lain yang conf-nya lebih tinggi.
  final spans = [
    for (final d in dets)
      _Span(
        (d.cx - mx) * ux + (d.cy - my) * uy,
        0.5 * ((d.x2 - d.x1) * ux.abs() + (d.y2 - d.y1) * uy.abs()),
        d,
      )
  ]..sort((a, b) => b.d.conf.compareTo(a.d.conf));
  final kept = <_Span>[];
  for (final s in spans) {
    final clash = kept.any((k) {
      final inter = math.min(s.mid + s.half, k.mid + k.half) - math.max(s.mid - s.half, k.mid - k.half);
      return inter > overlapThr * 2 * math.min(s.half, k.half);
    });
    if (!clash) kept.add(s);
  }
  kept.sort((a, b) => a.mid.compareTo(b.mid));
  if (kept.isEmpty) return [];

  // 3. Potong di celah besar; simpan kelompok terbesar.
  final step = _median(kept.map((s) => 2 * s.half).toList());
  final groups = [
    [kept.first]
  ];
  for (var k = 1; k < kept.length; k++) {
    if (kept[k].mid - kept[k - 1].mid > gapTiles * step) groups.add([]);
    groups.last.add(kept[k]);
  }
  var best = groups.first;
  for (final g in groups) {
    if (g.length > best.length) best = g;
  }
  return [for (final s in best) s.d];
}
