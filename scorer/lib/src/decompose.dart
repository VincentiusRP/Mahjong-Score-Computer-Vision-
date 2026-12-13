/// Memecah tangan menjadi set: 4 set (urutan/tiga sama/kong) + 1 pasang,
/// tujuh pasang, atau 13 yatim.
library;

import 'tiles.dart';

enum MeldKind { chow, pong, kong, pair }

class Meld {
  final MeldKind kind;

  /// Ubin pertama. Untuk urutan: ubin terkecil.
  final int tile;

  const Meld(this.kind, this.tile);

  List<int> get tiles => switch (kind) {
        MeldKind.chow => [tile, tile + 1, tile + 2],
        MeldKind.pong => [tile, tile, tile],
        MeldKind.kong => [tile, tile, tile, tile],
        MeldKind.pair => [tile, tile],
      };

  /// Tiga sama atau kong.
  bool get isTriplet => kind == MeldKind.pong || kind == MeldKind.kong;

  @override
  bool operator ==(Object other) => other is Meld && other.kind == kind && other.tile == tile;

  @override
  int get hashCode => Object.hash(kind, tile);

  @override
  String toString() => '${kind.name}(${tiles.map(tileCode).join(' ')})';
}

enum HandForm { standard, sevenPairs, thirteenOrphans }

class Decomposition {
  final HandForm form;

  /// Standar: 4 set lalu pasangan (terakhir). Tujuh pasang: 7 pasangan.
  /// 13 yatim: kosong.
  final List<Meld> melds;

  const Decomposition(this.form, this.melds);

  Meld? get pair => form == HandForm.standard ? melds.last : null;
  Iterable<Meld> get sets => form == HandForm.standard ? melds.take(4) : const [];

  @override
  String toString() => '${form.name}: ${melds.join(', ')}';
}

List<int> countsOf(Iterable<int> tiles) {
  final c = List<int>.filled(kTileTypes, 0);
  for (final t in tiles) {
    c[t]++;
  }
  return c;
}

const _orphans = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

/// Semua cara sah memecah tangan. Kosong = tangan belum menang.
///
/// Tangan berisi 14 ubin + 1 untuk setiap kong. Jumlah kong ditentukan dari
/// banyaknya ubin: 15 ubin = tepat 1 kong, dst.
List<Decomposition> decompose(List<int> tiles) {
  final n = tiles.length;
  if (n < 14 || n > 18) return const [];
  final kongs = n - 14;
  final counts = countsOf(tiles);
  if (counts.any((c) => c > 4)) return const [];

  final out = <Decomposition>[];

  // standar: pilih pasangan, lalu cari 4 set
  for (var p = 0; p < kTileTypes; p++) {
    if (counts[p] < 2) continue;
    counts[p] -= 2;
    for (final sets in _sets(counts, 4, kongs)) {
      out.add(Decomposition(HandForm.standard, [...sets, Meld(MeldKind.pair, p)]));
    }
    counts[p] += 2;
  }

  if (n == 14) {
    // tujuh pasang: tiap jenis muncul 0, 2, atau 4 kali (4 = dua pasang kembar)
    if (counts.every((c) => c == 0 || c == 2 || c == 4)) {
      final pairs = <Meld>[];
      for (var t = 0; t < kTileTypes; t++) {
        for (var k = 0; k < counts[t] ~/ 2; k++) {
          pairs.add(Meld(MeldKind.pair, t));
        }
      }
      out.add(Decomposition(HandForm.sevenPairs, pairs));
    }
    // 13 yatim: satu dari tiap ujung/honor + satu dobel
    if (_orphans.every((t) => counts[t] >= 1) &&
        _orphans.fold<int>(0, (a, t) => a + counts[t]) == 14) {
      out.add(const Decomposition(HandForm.thirteenOrphans, []));
    }
  }
  return out;
}

/// Semua cara membentuk tepat [need] set dari [counts] (habis semua),
/// dengan tepat [kongs] kong.
Iterable<List<Meld>> _sets(List<int> counts, int need, int kongs) sync* {
  var t = 0;
  while (t < kTileTypes && counts[t] == 0) {
    t++;
  }
  if (t == kTileTypes) {
    if (need == 0 && kongs == 0) yield const [];
    return;
  }
  if (need == 0) return;

  if (kongs > 0 && counts[t] >= 4) {
    counts[t] -= 4;
    for (final rest in _sets(counts, need - 1, kongs - 1)) {
      yield [Meld(MeldKind.kong, t), ...rest];
    }
    counts[t] += 4;
  }
  if (counts[t] >= 3) {
    counts[t] -= 3;
    for (final rest in _sets(counts, need - 1, kongs)) {
      yield [Meld(MeldKind.pong, t), ...rest];
    }
    counts[t] += 3;
  }
  if (isSuited(t) && rankOf(t) <= 7 && counts[t + 1] > 0 && counts[t + 2] > 0) {
    counts[t]--;
    counts[t + 1]--;
    counts[t + 2]--;
    for (final rest in _sets(counts, need - 1, kongs)) {
      yield [Meld(MeldKind.chow, t), ...rest];
    }
    counts[t]++;
    counts[t + 1]++;
    counts[t + 2]++;
  }
}

/// Pecahan terbaik untuk tangan yang belum menang: set dan pasangan
/// sebanyak mungkin, plus ubin sisa yang belum cocok.
({List<Meld> melds, List<int> leftover}) bestPartial(List<int> tiles) {
  final counts = countsOf(tiles);
  var bestScore = -1;
  var best = <Meld>[];
  final cur = <Meld>[];

  void go(int t, bool pairUsed) {
    while (t < kTileTypes && counts[t] == 0) {
      t++;
    }
    if (t == kTileTypes) {
      final score = cur.fold<int>(0, (a, m) => a + (m.kind == MeldKind.pair ? 2 : 3)) * 10 -
          cur.length; // seri: pilih yang setnya lebih sedikit tapi lebih besar
      if (score > bestScore) {
        bestScore = score;
        best = List.of(cur);
      }
      return;
    }
    if (counts[t] >= 3) {
      counts[t] -= 3;
      cur.add(Meld(MeldKind.pong, t));
      go(t, pairUsed);
      cur.removeLast();
      counts[t] += 3;
    }
    if (isSuited(t) && rankOf(t) <= 7 && counts[t + 1] > 0 && counts[t + 2] > 0) {
      counts[t]--;
      counts[t + 1]--;
      counts[t + 2]--;
      cur.add(Meld(MeldKind.chow, t));
      go(t, pairUsed);
      cur.removeLast();
      counts[t]++;
      counts[t + 1]++;
      counts[t + 2]++;
    }
    if (!pairUsed && counts[t] >= 2) {
      counts[t] -= 2;
      cur.add(Meld(MeldKind.pair, t));
      go(t, true);
      cur.removeLast();
      counts[t] += 2;
    }
    // lewati satu ubin ini (jadi sisa)
    counts[t]--;
    go(t, pairUsed);
    counts[t]++;
  }

  go(0, false);
  final left = countsOf(tiles);
  for (final m in best) {
    for (final t in m.tiles) {
      left[t]--;
    }
  }
  final leftover = <int>[
    for (var t = 0; t < kTileTypes; t++)
      for (var k = 0; k < left[t]; k++) t
  ];
  // pasangan ditaruh terakhir, sama seperti pecahan standar
  best.sort((a, b) => (a.kind == MeldKind.pair ? 1 : 0) - (b.kind == MeldKind.pair ? 1 : 0));
  return (melds: best, leftover: leftover);
}
