import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mahjong_app/hand_reader.dart';
import 'package:image/image.dart' as img;

void main() {
  test('cropSquare: replikasi tepi dan ukuran keluaran', () {
    final src = img.Image(width: 10, height: 10);
    for (final p in src) {
      p.setRgb(p.x * 25, p.y * 25, 0);
    }
    final c = cropSquare(src, 0, 0, 8, 4); // separuh di luar foto
    expect(c.width, 4);
    expect(c.height, 4);
    expect(c.getPixel(0, 0).r, 0); // tepi kiri atas direplikasi
    expect(c.getPixel(3, 3).r, greaterThan(0));
  });

  test('ScannedTile.unsure: prob rendah atau hasil repair', () {
    ScannedTile t(double p, bool rep) =>
        ScannedTile(code: '1m', prob: p, repaired: rep, x1: 0, y1: 0, x2: 1, y2: 1, crop: Uint8List(0));
    expect(t(0.95, false).unsure, isFalse);
    expect(t(0.5, false).unsure, isTrue);
    expect(t(0.95, true).unsure, isTrue);
  });

  test('PhotoQuality: peringatan sesuai ambang', () {
    PhotoQuality q({double b = 170, double s = 6000, double g = 0.01, bool e = false}) =>
        PhotoQuality(brightness: b, sharpness: s, glare: g, touchesEdge: e);
    expect(q().warnings(), isEmpty);
    expect(q(b: 50).warnings().single, contains('gelap'));
    expect(q(s: 10).warnings().single, contains('buram'));
    expect(q(g: 0.6).warnings().single, contains('pantulan'));
    expect(q(e: true).warnings().single, contains('tepi'));
    expect(q(e: true).warnings(handComplete: true), isEmpty);
  });
}
