import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:mahjong_scorer/mahjong_scorer.dart';
import 'package:test/test.dart';

void main() {
  group('postprocess', () {
    test('sama dengan acuan Python di 13 foto asli', () {
      final f = File('test/fixtures/real_dets.json');
      final data = jsonDecode(f.readAsStringSync()) as Map<String, dynamic>;
      expect(data, isNotEmpty);
      data.forEach((name, v) {
        final raw = [
          for (final d in (v['raw'] as List))
            Detection((d[0] as num).toDouble(), (d[1] as num).toDouble(), (d[2] as num).toDouble(),
                (d[3] as num).toDouble(), (d[4] as num).toDouble(), d[5] as int)
        ];
        final got = postprocess(raw).map((d) => d.code).toList();
        expect(got, equals(List<String>.from(v['expected'] as List)), reason: name);
      });
    });

    test('tile jauh dari deretan dibuang', () {
      final dets = [
        for (var i = 0; i < 14; i++) Detection(i * 50.0, 100, i * 50.0 + 45, 160, 0.9, i % 9),
        const Detection(300, 600, 345, 660, 0.95, 20), // di luar deretan
      ];
      final out = postprocess(dets);
      expect(out.length, 14);
      expect(out.any((d) => d.cls == 20), isFalse);
    });

    test('kotak dobel di satu tile: simpan conf tertinggi', () {
      final dets = [
        for (var i = 0; i < 14; i++) Detection(i * 50.0, 100, i * 50.0 + 45, 160, 0.9, 0),
        const Detection(52, 98, 97, 162, 0.6, 5), // menumpuk tile ke-2
      ];
      final out = postprocess(dets);
      expect(out.length, 14);
      expect(out.where((d) => d.cls == 5), isEmpty);
    });

    test('decodeYolo: kelas terbaik per anchor', () {
      const anchors = 2, nc = 35;
      final out = List<double>.filled((4 + nc) * anchors, 0);
      // anchor 0: kotak (0.5,0.5,0.1,0.2), kelas 3 skor 0.9
      out[0] = 0.5; out[anchors] = 0.5; out[2 * anchors] = 0.1; out[3 * anchors] = 0.2;
      out[(4 + 3) * anchors] = 0.9;
      out[(4 + 7) * anchors] = 0.4;
      final d = decodeYolo(out, numAnchors: anchors, scaleX: 640, scaleY: 640);
      expect(d.length, 1);
      expect(d.single.cls, 3);
      expect(d.single.x1, closeTo(288, 1e-6));
      expect(d.single.y2, closeTo(384, 1e-6));
    });
  });

  group('bestValid', () {
    List<ClassOption> opt(List<String> codes, List<double> probs) => [
          for (var i = 0; i < codes.length; i++)
            (cls: kModelClasses.indexOf(codes[i]), score: math.log(probs[i]))
        ];

    test('tangan valid tidak diubah', () {
      final hand = ['1m', '2m', '3m', '4s', '5s', '6s', '7p', '8p', '9p', 'east', 'east', 'east', 'red', 'red'];
      final r = bestValid([for (final c in hand) opt([c], [0.9])]);
      expect(r!.map((c) => kModelClasses[c]), hand);
    });

    test('satu tile salah diperbaiki dengan pilihan kedua', () {
      final hand = ['1m', '2m', '3m', '4s', '5s', '6s', '7p', '8p', '9p', 'east', 'east', 'east', 'red', 'red'];
      final options = [for (final c in hand) opt([c], [0.95])];
      options[1] = opt(['3m', '2m', '9m'], [0.6, 0.35, 0.05]); // 二萬 terbaca 三萬
      final r = bestValid(options);
      expect(r!.map((c) => kModelClasses[c]), hand);
    });

    test('tidak ada kombinasi valid -> null', () {
      const odd = ['1m', '3m', '5m', '7m', '9m', '1s', '3s', '5s', '7s', '9s', '1p', '3p', '5p', '7p'];
      final options = [for (final c in odd) opt([c], [0.9])];
      options[0] = opt(['1m', '9p'], [0.5, 0.4]);
      expect(bestValid(options, maxChanges: 1), isNull);
    });
  });
}
