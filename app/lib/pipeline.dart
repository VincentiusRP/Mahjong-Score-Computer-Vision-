/// Pipeline di HP: classical computer vision (OpenCV lewat opencv_dart) + SVM linear,
/// dijalankan di isolate latar. Tidak ada deep learning.
library;

import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;

import 'classic_reader.dart';
import 'hand_reader.dart';

export 'hand_reader.dart' show PhotoQuality, ScannedTile, ScanOutput, kSureProb;

class TilePipeline {
  final String _modelJson;
  TilePipeline._(this._modelJson);

  static Future<TilePipeline> load() async =>
      TilePipeline._(await rootBundle.loadString('assets/models/classic_model.json'));

  Future<ScanOutput> scan(Uint8List photo) {
    final json = _modelJson;
    return Isolate.run(() => readHandClassic(photo, ClassicModel.fromJson(json)));
  }
}
