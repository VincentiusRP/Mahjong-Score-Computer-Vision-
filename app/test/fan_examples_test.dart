import 'package:flutter_test/flutter_test.dart';
import 'package:mahjong_app/fan_examples.dart';
import 'package:mahjong_scorer/mahjong_scorer.dart';

void main() {
  for (final e in kFanExamples.entries) {
    test('contoh ${e.key} memang memenuhi pola itu', () {
      final r = scoreHand(e.value.tiles);
      expect(r.isWin, isTrue, reason: r.errors.join('; '));
      expect(r.fans.map((f) => f.id), contains(e.key), reason: r.fans.join(', '));
    });
  }
}
