/// Pipeline di HP: model TFLite dari aset, inferensi di isolate latar.
library;

import 'dart:convert';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:flutter/services.dart' show rootBundle;
import 'package:tflite_flutter/tflite_flutter.dart';

import 'hand_reader.dart';

export 'hand_reader.dart' show PhotoQuality, ScannedTile, ScanOutput, kSureProb;

class TilePipeline {
  final Uint8List _det, _cls;
  final List<String> _clsNames;
  TilePipeline._(this._det, this._cls, this._clsNames);

  static Future<TilePipeline> load() async {
    Future<Uint8List> bytes(String p) async => (await rootBundle.load(p)).buffer.asUint8List();
    final names = (jsonDecode(await rootBundle.loadString('assets/models/classifier_classes.json')) as List)
        .cast<String>();
    return TilePipeline._(
      await bytes('assets/models/detector.tflite'),
      await bytes('assets/models/classifier.tflite'),
      names,
    );
  }

  Future<ScanOutput> scan(Uint8List photo) {
    final det = _det, cls = _cls, names = _clsNames;
    return Isolate.run(() {
      final d = _TfliteModel(det), c = _TfliteModel(cls);
      try {
        return readHand(photo, d, c, names);
      } finally {
        d.close();
        c.close();
      }
    });
  }
}

class _TfliteModel implements TileModel {
  final Interpreter _it;
  _TfliteModel(Uint8List model) : _it = Interpreter.fromBuffer(model, options: InterpreterOptions()..threads = 4) {
    _it.allocateTensors();
  }

  @override
  List<int> get outputShape => _it.getOutputTensor(0).shape;

  /// Input datar; bentuk input model tidak diubah (Interpreter.run akan me-resize ke [N]).
  @override
  Float32List run(Float32List input) {
    _it.getInputTensor(0).setTo(input.buffer.asUint8List(input.offsetInBytes, input.lengthInBytes));
    _it.invoke();
    // Buffer tujuan harus seukuran output (plugin membandingkan bentuknya), dan hasilnya
    // disalin ke buffer ini, bukan selalu dikembalikan.
    final out = _it.getOutputTensor(0);
    final bytes = Uint8List(out.numBytes());
    out.copyTo(bytes);
    return Float32List.view(bytes.buffer, 0, bytes.length ~/ 4);
  }

  void close() => _it.close();
}
