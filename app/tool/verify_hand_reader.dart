// ignore_for_file: avoid_print
/// Jalankan readHand() (kode Dart yang sama dengan di HP) pada 13 foto asli dan
/// bandingkan dengan kunci jawaban. Model TFLite dijalankan oleh tool/tflite_server.py,
/// karena tflite_flutter tidak punya library native resmi untuk Windows.
///
/// Pakai (dari folder app):  dart run tool/verify_hand_reader.dart
library;
import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;
import 'package:mahjong_app/hand_reader.dart';
import 'package:mahjong_scorer/mahjong_scorer.dart';

const root = '..';

class RemoteModel implements TileModel {
  final Directory dir;
  final int id;
  @override
  final List<int> outputShape;
  RemoteModel(this.dir, this.id, this.outputShape);

  @override
  Float32List run(Float32List input) {
    final b = BytesBuilder()
      ..add((Int32List(1)..[0] = id).buffer.asUint8List())
      ..add(input.buffer.asUint8List(input.offsetInBytes, input.lengthInBytes));
    final tmp = File('${dir.path}/req.tmp')..writeAsBytesSync(b.takeBytes());
    for (var i = 0;; i++) {
      try {
        tmp.renameSync('${dir.path}/req.bin');
        break;
      } on FileSystemException {
        if (i > 1000) rethrow;
        sleep(const Duration(milliseconds: 5));
      }
    }
    final resp = File('${dir.path}/resp.bin');
    final sw = Stopwatch()..start();
    while (!resp.existsSync()) {
      if (sw.elapsed.inSeconds > 60) throw StateError('tflite_server.py tidak menjawab (model $id)');
      sleep(const Duration(milliseconds: 1));
    }
    late Uint8List bytes;
    for (var i = 0;; i++) {
      try {
        bytes = resp.readAsBytesSync();
        resp.deleteSync();
        break;
      } on FileSystemException {
        if (i > 1000) rethrow;
        sleep(const Duration(milliseconds: 5));
      }
    }
    return Float32List.view(Uint8List.fromList(bytes).buffer);
  }
}

Future<void> main(List<String> args) async {
  final dir = Directory.systemTemp.createTempSync('tflite_srv');
  final server = await Process.start('$root/.venv-export/Scripts/python.exe', [
    'tool/tflite_server.py',
    dir.path,
    'assets/models/detector.tflite',
    'assets/models/classifier.tflite',
  ]);
  server.stderr.transform(utf8.decoder).listen(stderr.write);
  final ready = File('${dir.path}/ready.json');
  while (!ready.existsSync()) {
    await Future<void>.delayed(const Duration(milliseconds: 100));
  }
  final shapes = (jsonDecode(ready.readAsStringSync()) as List).map((s) => (s as List).cast<int>()).toList();
  final det = RemoteModel(dir, 0, shapes[0]), cls = RemoteModel(dir, 1, shapes[1]);
  final names = (jsonDecode(File('assets/models/classifier_classes.json').readAsStringSync()) as List).cast<String>();

  final truth = (jsonDecode(File('$root/data/real_test/answer_truth.json').readAsStringSync()) as Map<String, dynamic>)
    ..removeWhere((k, _) => k.startsWith('_'));
  if (args.contains('--quality')) {
    _quality(truth.keys.toList(), det, cls, names);
    File('${dir.path}/stop').writeAsStringSync('');
    await server.exitCode;
    dir.deleteSync(recursive: true);
    return;
  }
  var exact = 0, okTotal = 0, n = 0;
  for (final e in truth.entries) {
    final gt = (e.value as List).cast<String>();
    final out = readHand(File('$root/Answer/${e.key}').readAsBytesSync(), det, cls, names);
    final pred = [for (final t in out.tiles) t.code];
    final left = [...gt];
    var ok = 0;
    for (final p in pred) {
      if (left.remove(p)) ok++;
    }
    okTotal += ok;
    n += gt.length;
    if (ok == gt.length && pred.length == gt.length) exact++;
    final score = scoreHand(pred);
    final unsure = out.tiles.where((t) => t.unsure).length;
    final warn = out.quality.warnings(handComplete: score.isWin);
    print('${e.key}: ${pred.length} ubin, benar $ok/${gt.length}, ragu $unsure, '
        '${score.isWin ? '${score.totalFan} fan' : 'belum menang'}, ${out.elapsed.inMilliseconds} ms  ${pred.join(' ')}'
        '${warn.isEmpty ? '' : '\n   PERINGATAN: ${warn.join(' | ')}'}');
  }
  print('\nDart readHand: ubin benar $okTotal/$n, tangan tepat $exact/${truth.length}');
  File('${dir.path}/stop').writeAsStringSync('');
  await server.exitCode;
  dir.deleteSync(recursive: true);
  exit(exact == truth.length ? 0 : 1);
}

/// Ukuran kualitas untuk foto asli dan versi yang dirusak, untuk memilih ambang PhotoQuality.
void _quality(List<String> files, TileModel det, TileModel cls, List<String> names) {
  String fmt(PhotoQuality q) => 'terang ${q.brightness.toStringAsFixed(0).padLeft(3)}  '
      'tajam ${q.sharpness.toStringAsFixed(0).padLeft(5)}  silau ${(q.glare * 100).toStringAsFixed(2).padLeft(5)}%  '
      'tepi ${q.touchesEdge ? 'YA' : '-'}  peringatan ${q.warnings().length}';
  for (var k = 0; k < files.length; k++) {
    final image = img.bakeOrientation(img.decodeImage(File('$root/Answer/${files[k]}').readAsBytesSync())!);
    print('${files[k]}\n  asli   : ${fmt(readHandImage(image, det, cls, names).quality)}');
    if (k % 3 != 0) continue; // versi rusak untuk sebagian foto saja (lambat)
    final big = math.max(image.width, image.height);
    final variants = <String, img.Image Function()>{
      'buram  ': () => img.gaussianBlur(image.clone(), radius: big ~/ 250),
      'gelap  ': () => img.adjustColor(image.clone(), brightness: 0.3),
      'silau  ': () => img.adjustColor(image.clone(), brightness: 1.8),
      'potong ': () => img.copyCrop(image, x: image.width ~/ 6, y: image.height ~/ 6,
          width: image.width * 2 ~/ 3, height: image.height * 2 ~/ 3),
    };
    for (final v in variants.entries) {
      final out = readHandImage(v.value(), det, cls, names);
      print('  ${v.key}: ${fmt(out.quality)}  (${out.tiles.length} ubin)');
    }
  }
}
