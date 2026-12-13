import 'dart:math';

import 'package:mahjong_scorer/mahjong_scorer.dart';
import 'package:test/test.dart';

List<String> h(String s) => s.split(RegExp(r'\s+')).where((x) => x.isNotEmpty).toList();

/// Perluas "1m*3" menjadi tiga "1m".
List<String> hx(String s) => [
      for (final p in h(s))
        if (p.contains('*')) ...List.filled(int.parse(p.split('*')[1]), p.split('*')[0]) else p
    ];

Set<String> ids(ScoreResult r) => r.fans.map((f) => f.id).toSet();

class Case {
  final String name;
  final String hand;
  final int fan;
  final Set<String> fans;
  final bool limit;
  const Case(this.name, this.hand, this.fan, this.fans, {this.limit = false});
}

const winning = [
  Case('satu jenis campur + naga + angin', '2m 3m 4m 5m 6m 7m 9m 9m east*3 red*3', 5, {'half_flush', 'dragon_pong', 'wind_pong'}),
  Case('semua kembar tiga + naga hijau', '1p*3 5s*3 9m*3 green*3 east*2', 4, {'all_pongs', 'dragon_pong'}),
  Case('satu jenis murni', '1s 2s 3s 4s 5s 6s 7s 8s 9s 2s*3 5s*2', 7, {'full_flush'}),
  Case('semua urutan', '2m 3m 4m 3p 4p 5p 6s 7s 8s 7p 8p 9p 5m 5m', 1, {'all_chows'}),
  Case('tangan biasa', '1m*3 3s 4s 5s 6p 7p 8p 2s 3s 4s 7m 7m', 0, {'chicken'}),
  Case('tujuh pasang campur jenis', '1m*2 3s*2 5p*2 7m*2 9s*2 east*2 red*2', 4, {'seven_pairs'}),
  Case('tujuh pasang + satu jenis campur', '1m*2 3m*2 5m*2 7m*2 9m*2 east*2 red*2', 7, {'seven_pairs', 'half_flush'}),
  Case('tujuh pasang + satu jenis murni (dibatasi 10)', '1p*2 2p*2 4p*2 5p*2 7p*2 8p*2 9p*2', 10, {'seven_pairs', 'full_flush'}),
  Case('tujuh pasang dengan 4 ubin kembar', '1m*4 3s*2 5p*2 7m*2 9s*2 east*2', 4, {'seven_pairs'}),
  Case('tiga naga kecil', '1m 2m 3m 4s 5s 6s red*3 green*3 white*2', 5, {'small_three_dragons'}),
  Case('tiga naga kecil + satu jenis campur', '1m 2m 3m 4m 5m 6m red*3 green*3 white*2', 8, {'small_three_dragons', 'half_flush'}),
  Case('tiga naga besar', '1m 2m 3m red*3 green*3 white*3 5s 5s', 8, {'big_three_dragons'}),
  Case('tiga naga besar + satu jenis campur (dibatasi 10)', '1m 2m 3m red*3 green*3 white*3 5m 5m', 10, {'big_three_dragons', 'half_flush'}),
  Case('semua kembar tiga + satu jenis campur + angin', '1m*3 5m*3 9m*3 east*3 red*2', 7, {'all_pongs', 'half_flush', 'wind_pong'}),
  Case('dua set angin', '1m 2m 3m east*3 south*3 7p 8p 9p 5s 5s', 2, {'wind_pong'}),
  Case('angin barat dan utara', '1m 2m 3m west*3 north*3 7p 8p 9p 5s 5s', 2, {'wind_pong'}),
  Case('naga putih saja', '1m 2m 3m 4s 5s 6s 7p 8p 9p white*3 9s 9s', 1, {'dragon_pong'}),
  Case('dua naga tanpa pasangan naga', '1m 2m 3m 4s 5s 6s red*3 white*3 9s 9s', 2, {'dragon_pong'}),
  Case('pecahan ambigu: urutan lebih tinggi', '1m*3 2m*3 3m*3 4s 5s 6s 9p 9p', 1, {'all_chows'}),
  Case('pecahan ambigu: kembar tiga + satu jenis', '1m*3 2m*3 3m*3 4m*3 9m 9m', 10, {'full_flush', 'all_pongs'}),
  Case('satu jenis murni + kembar tiga (dibatasi 10)', '2p*3 4p*3 6p*3 8p*3 9p*2', 10, {'full_flush', 'all_pongs'}),
  Case('satu jenis campur + semua urutan', '1s 2s 3s 4s 5s 6s 7s 8s 9s 2s 3s 4s east east', 4, {'half_flush', 'all_chows'}),
  Case('pasangan naga saja tidak dapat fan', '1m 2m 3m 4s 5s 6s 7p 8p 9p 3m 4m 5m red red', 1, {'all_chows'}),
  Case('urutan dengan ubin ujung', '1p 2p 3p 7p 8p 9p 1s 2s 3s 7m 8m 9m 5s 5s', 1, {'all_chows'}),
  Case('satu kong biasa', '1m*4 2s 3s 4s 5p 6p 7p 7m 8m 9m east east', 0, {'chicken'}),
  Case('kong naga merah', '1m 2m 3m 4s 5s 6s 7p 8p 9p red*4 9s 9s', 1, {'dragon_pong'}),
  Case('kong angin + kembar tiga', '1m*3 5s*3 9p*3 east*4 7m 7m', 4, {'all_pongs', 'wind_pong'}),
  Case('dua kong + satu jenis campur', '1m*4 5m*4 7m 8m 9m east*3 red red', 4, {'half_flush', 'wind_pong'}),
  Case('13 yatim', '1m 9m 1s 9s 1p 9p east south west north red green white white', 10, {'thirteen_orphans'}, limit: true),
  Case('13 yatim dobel di 1m', '1m 1m 9m 1s 9s 1p 9p east south west north red green white', 10, {'thirteen_orphans'}, limit: true),
  Case('semua kehormatan', 'east*3 south*3 west*3 red*3 green*2', 10, {'all_honors'}, limit: true),
  Case('semua kehormatan tujuh pasang', 'east*2 south*2 west*2 north*2 red*2 green*2 white*2', 10, {'all_honors'}, limit: true),
  Case('semua angka 1 dan 9', '1m*3 9m*3 1s*3 9p*3 1p*2', 10, {'all_terminals'}, limit: true),
  Case('sembilan gerbang (+5)', '1s*3 2s 3s 4s 5s 6s 7s 8s 9s*3 5s', 10, {'nine_gates'}, limit: true),
  Case('sembilan gerbang (+1)', '1m*4 2m 3m 4m 5m 6m 7m 8m 9m*3', 10, {'nine_gates'}, limit: true),
  Case('sembilan gerbang (+9)', '1p*3 2p 3p 4p 5p 6p 7p 8p 9p*4', 10, {'nine_gates'}, limit: true),
  Case('empat angin besar', 'east*3 south*3 west*3 north*3 2m 2m', 10, {'big_four_winds'}, limit: true),
  Case('empat angin kecil', 'east*3 south*3 west*3 north*2 2m 3m 4m', 10, {'small_four_winds'}, limit: true),
  Case('empat kong', '1m*4 2s*4 3p*4 east*4 red red', 10, {'four_kongs'}, limit: true),
];

void main() {
  group('pola fan', () {
    for (final c in winning) {
      test(c.name, () {
        final r = scoreHand(hx(c.hand));
        expect(r.errors, isEmpty);
        expect(r.isWin, isTrue, reason: 'harus menang');
        expect(r.totalFan, c.fan);
        expect(ids(r), c.fans);
        expect(r.isLimit, c.limit);
      });
    }
  });

  group('sorotan ubin', () {
    test('satu jenis campur: angka = utama, angin/naga = pendukung', () {
      final r = scoreHand(hx('2m 3m 4m 5m 6m 7m 9m 9m east*3 red*3'));
      final hun = r.fans.firstWhere((f) => f.id == 'half_flush');
      expect(hun.main, [0, 1, 2, 3, 4, 5, 6, 7]);
      expect(hun.second, [8, 9, 10, 11, 12, 13]);
      expect(r.fans.firstWhere((f) => f.id == 'dragon_pong').main, [11, 12, 13]);
      expect(r.fans.firstWhere((f) => f.id == 'wind_pong').main, [8, 9, 10]);
    });

    test('posisi bergeser karena bunga di depan', () {
      final r = scoreHand(['bunga', ...hx('2m 3m 4m 5m 6m 7m 9m 9m east*3 red*3')]);
      expect(r.flowersIgnored, 1);
      expect(r.fans.firstWhere((f) => f.id == 'dragon_pong').main, [12, 13, 14]);
    });

    test('urutan foto acak tetap menunjuk ubin yang benar', () {
      final codes = hx('2m 3m 4m 5m 6m 7m 9m 9m east*3 red*3')..shuffle(Random(3));
      final r = scoreHand(codes);
      final red = r.fans.firstWhere((f) => f.id == 'dragon_pong');
      expect(red.main.map((p) => codes[p]), everyElement('red'));
      final hun = r.fans.firstWhere((f) => f.id == 'half_flush');
      expect(hun.main.map((p) => codes[p]), everyElement(endsWith('m')));
    });

    test('setiap set punya posisi berbeda dan menutup semua ubin', () {
      final r = scoreHand(hx('1m 2m 3m 4s 5s 6s red*3 green*3 white*2'));
      final all = r.groups.expand((g) => g.positions).toList()..sort();
      expect(all, List.generate(14, (i) => i));
    });
  });

  group('bunga', () {
    test('bunga diabaikan dan dihitung', () {
      final r = scoreHand(['bunga', 'bunga', ...hx('2m 3m 4m 5m 6m 7m 9m 9m east*3 red*3')]);
      expect(r.isWin, isTrue);
      expect(r.totalFan, 5);
      expect(r.flowersIgnored, 2);
    });
  });

  group('belum menang', () {
    test('kurang satu set: saran ganti 8 萬', () {
      final r = scoreHand(hx('2m 3m 4m 5m 6m 8m 9m 9m east*3 red*3'));
      expect(r.isWin, isFalse);
      expect(r.errors, isEmpty);
      final nw = r.notWin!;
      expect(nw.headline, 'Kurang satu set lagi');
      // 1萬 juga sah: 1-2-3 + 4-5-6
      expect(nw.hint, startsWith('Ganti 8 萬 dengan 1 萬, 4 萬 atau 7 萬.'));
      expect(nw.leftover!.tiles, ['5m', '6m', '8m']);
      expect(nw.done.map((g) => g.kind), containsAll(['urutan', 'tiga sama', 'pasangan']));
    });

    test('tanpa pasangan', () {
      final r = scoreHand(hx('1m 2m 3m 4m 5m 6m 7m 8m 9m 1s 2s 3s 5p 7p'));
      expect(r.isWin, isFalse);
      expect(r.notWin!.headline, 'Kurang pasangan');
      expect(r.notWin!.swaps, isNotEmpty);
    });

    test('jauh dari menang: tidak ada penukaran satu ubin', () {
      final r = scoreHand(h('1m 4m 7m 1s 4s 7s 1p 4p 7p east south west north red'));
      expect(r.isWin, isFalse);
      expect(r.notWin!.swaps, isEmpty);
      expect(r.notWin!.hint, contains('Belum bisa menang'));
    });

    test('posisi sisa ubin cocok dengan kodenya', () {
      final codes = hx('2m 3m 4m 5m 6m 8m 9m 9m east*3 red*3')..shuffle(Random(9));
      final r = scoreHand(codes);
      final left = r.notWin!.leftover!;
      expect(left.positions.map((p) => codes[p]).toList()..sort(), left.tiles.toList()..sort());
    });
  });

  group('input salah', () {
    test('13 ubin', () {
      final r = scoreHand(hx('2m 3m 4m 5m 6m 7m 9m 9m east*3 red*2'));
      expect(r.isWin, isFalse);
      expect(r.errors.single, contains('Terbaca 13 ubin'));
    });
    test('19 ubin', () {
      final r = scoreHand(hx('1m*4 2s*4 3p*4 east*4 red*3'));
      expect(r.errors.single, contains('Terbaca 19 ubin'));
    });
    test('5 ubin sama', () {
      final r = scoreHand(hx('1m*5 2m 3m 4m 5m 6m 7m 8m 9m 9m'));
      expect(r.errors.first, contains('Ada 5 ubin 1 karakter'));
    });
    test('kode tak dikenal', () {
      final r = scoreHand([...hx('2m 3m 4m 5m 6m 7m 9m 9m east*3 red*2'), 'naga']);
      expect(r.errors.first, contains('tidak dikenal'));
    });
    test('15 ubin tanpa kong tidak menang', () {
      final r = scoreHand(hx('2m 3m 4m 5m 6m 7m 9m 9m east*3 red*3 1s'));
      expect(r.isWin, isFalse);
      expect(r.errors, isEmpty);
    });
  });

  group('ubin', () {
    test('kode bolak-balik', () {
      for (var t = 0; t < kTileTypes; t++) {
        expect(parseTile(tileCode(t)), t);
      }
    });
    test('label', () {
      expect(tileLabel(parseTile('8m')), '8 萬');
      expect(tileLabel(parseTile('red')), '中');
      expect(tileName(parseTile('3s')), '3 bambu');
    });
  });

  // Tangan menang acak: 4 set + 1 pasang dari ubin sungguhan (maks 4 per jenis).
  group('tangan acak (menang)', () {
    final rng = Random(2026);
    for (var i = 0; i < 120; i++) {
      final codes = _randomWinning(rng);
      test('acak #$i: ${codes.join(' ')}', () {
        final r = scoreHand(codes);
        expect(r.errors, isEmpty);
        expect(r.isWin, isTrue);
        expect(r.totalFan, inInclusiveRange(0, kMaxFan));
        expect(r.fans, isNotEmpty);
        for (final f in r.fans) {
          for (final p in [...f.main, ...f.second]) {
            expect(p, inInclusiveRange(0, codes.length - 1));
          }
          expect({...f.main, ...f.second}.length, f.main.length + f.second.length,
              reason: 'satu ubin tidak boleh disorot dua kali dalam satu pola');
        }
        final shuffled = List.of(codes)..shuffle(Random(i));
        expect(scoreHand(shuffled).totalFan, r.totalFan, reason: 'urutan foto tidak mengubah skor');
      });
    }
  });

  // Tangan rusak acak: setiap saran penukaran harus benar-benar membuat menang.
  group('tangan acak (belum menang)', () {
    final rng = Random(7);
    var made = 0;
    while (made < 40) {
      final codes = _randomWinning(rng, kongs: false);
      final i = rng.nextInt(codes.length);
      final next = List.of(codes)..[i] = tileCode(rng.nextInt(kTileTypes));
      final counts = countsOf(next.map(parseTile));
      if (counts.any((c) => c > 4) || decompose(next.map(parseTile).toList()).isNotEmpty) continue;
      final n = made++;
      test('rusak #$n: ${next.join(' ')}', () {
        final r = scoreHand(next);
        expect(r.isWin, isFalse);
        for (final s in r.notWin!.swaps) {
          for (final a in s.add) {
            final fixed = List.of(next)..[next.indexOf(s.remove)] = a;
            expect(scoreHand(fixed).isWin, isTrue, reason: 'ganti ${s.remove} -> $a harus menang');
          }
        }
      });
    }
  });
}

List<String> _randomWinning(Random rng, {bool kongs = true}) {
  while (true) {
    final counts = List<int>.filled(kTileTypes, 0);
    final out = <int>[];
    bool add(List<int> ts) {
      final c = List.of(counts);
      for (final t in ts) {
        if (++c[t] > 4) return false;
      }
      counts.setAll(0, c);
      out.addAll(ts);
      return true;
    }

    var ok = true;
    for (var k = 0; k < 4 && ok; k++) {
      var placed = false;
      for (var tries = 0; tries < 20 && !placed; tries++) {
        final r = rng.nextDouble();
        if (r < 0.5) {
          final s = rng.nextInt(3), n = rng.nextInt(7);
          final t = s * 9 + n;
          placed = add([t, t + 1, t + 2]);
        } else {
          final t = rng.nextInt(kTileTypes);
          placed = add(List.filled(kongs && r > 0.92 ? 4 : 3, t));
        }
      }
      ok = placed;
    }
    if (!ok) continue;
    final p = rng.nextInt(kTileTypes);
    if (!add([p, p])) continue;
    return out.map(tileCode).toList();
  }
}
