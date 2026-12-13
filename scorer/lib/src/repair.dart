/// Perbaikan tangan: foto yang di-scan selalu tangan menang yang valid.
///
/// Port dari `repair.py`. Kalau tebakan utama classifier tidak membentuk tangan valid,
/// ganti 1-2 tile dengan pilihan kelas berikutnya, ambil kombinasi valid dengan skor
/// (jumlah log-probabilitas) tertinggi.
library;

import 'decompose.dart';
import 'postprocess.dart' show kModelClasses;
import 'tiles.dart';

/// Satu pilihan kelas untuk satu tile: indeks [kModelClasses] + skor (log prob).
typedef ClassOption = ({int cls, double score});

bool isValidHand(List<String> codes) {
  final tiles = [for (final c in codes) if (c != kFlowerCode) parseTile(c)];
  if (tiles.length < 14 || tiles.length > 18) return false;
  return decompose(tiles).isNotEmpty;
}

/// [options][i] = pilihan kelas tile ke-i, urut skor turun. Return kelas terpilih per tile,
/// atau null kalau tidak ada kombinasi valid dengan paling banyak [maxChanges] perubahan.
List<int>? bestValid(List<List<ClassOption>> options, {int maxChanges = 2}) {
  final top = [for (final o in options) o.first.cls];
  bool valid(List<int> cls) => isValidHand([for (final c in cls) kModelClasses[c]]);
  if (valid(top)) return top;

  final base = options.fold<double>(0, (s, o) => s + o.first.score);
  for (var k = 1; k <= maxChanges; k++) {
    double? bestScore;
    List<int>? best;
    for (final idxs in _combinations(options.length, k)) {
      if (idxs.any((i) => options[i].length < 2)) continue;
      for (final choice in _product([for (final i in idxs) options[i].sublist(1)])) {
        var score = base;
        for (var j = 0; j < idxs.length; j++) {
          score += choice[j].score - options[idxs[j]].first.score;
        }
        if (bestScore != null && score <= bestScore) continue;
        final trial = [...top];
        for (var j = 0; j < idxs.length; j++) {
          trial[idxs[j]] = choice[j].cls;
        }
        if (valid(trial)) {
          bestScore = score;
          best = trial;
        }
      }
    }
    if (best != null) return best;
  }
  return null;
}

Iterable<List<int>> _combinations(int n, int k, [int start = 0]) sync* {
  if (k == 0) {
    yield const [];
    return;
  }
  for (var i = start; i <= n - k; i++) {
    for (final rest in _combinations(n, k - 1, i + 1)) {
      yield [i, ...rest];
    }
  }
}

Iterable<List<T>> _product<T>(List<List<T>> lists, [int i = 0]) sync* {
  if (i == lists.length) {
    yield const [];
    return;
  }
  for (final x in lists[i]) {
    for (final rest in _product(lists, i + 1)) {
      yield [x, ...rest];
    }
  }
}
