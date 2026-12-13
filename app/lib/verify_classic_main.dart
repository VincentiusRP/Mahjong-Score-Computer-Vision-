/// Verifikasi pipeline classical DI HP (opencv_dart butuh library native Android).
///
/// Siapkan foto & kunci jawaban di folder aplikasi, lalu jalankan entrypoint ini:
///   adb push ../Answer/. /sdcard/Android/data/com.mahjongscorer.mahjong_app/files/answer/
///   adb push ../data/real_test/answer_truth.json /sdcard/Android/data/com.mahjongscorer.mahjong_app/files/answer/
///   flutter run -t lib/verify_classic_main.dart
/// Hasil dicetak ke konsol (baris "VERIFY ...") dan ditampilkan di layar.
library;

import 'dart:convert';
import 'dart:io';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:mahjong_scorer/mahjong_scorer.dart';
import 'package:path_provider/path_provider.dart';

import 'classic_reader.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const MaterialApp(home: _VerifyPage()));
}

class _VerifyPage extends StatefulWidget {
  const _VerifyPage();
  @override
  State<_VerifyPage> createState() => _VerifyPageState();
}

class _VerifyPageState extends State<_VerifyPage> {
  final _lines = <String>[];

  void _log(String s) {
    // ignore: avoid_print
    print('VERIFY $s');
    setState(() => _lines.add(s));
  }

  @override
  void initState() {
    super.initState();
    _run();
  }

  Future<void> _run() async {
    final model = ClassicModel.fromJson(await rootBundle.loadString('assets/models/classic_model.json'));
    final dir = Directory('${(await getExternalStorageDirectory())!.path}/answer');
    final truth = jsonDecode(await File('${dir.path}/answer_truth.json').readAsString()) as Map<String, dynamic>;
    var hands = 0, total = 0, good = 0, n = 0;
    var ms = 0;
    for (final name in truth.keys.where((k) => !k.startsWith('_')).toList()..sort()) {
      final f = File('${dir.path}/$name');
      if (!f.existsSync()) {
        _log('$name: tidak ada');
        continue;
      }
      final out = readHandClassic(await f.readAsBytes(), model);
      final want = (truth[name] as List).cast<String>();
      final got = [for (final t in out.tiles) t.code];
      final left = List<String>.of(want);
      var ok = 0;
      for (final c in got) {
        if (left.remove(c)) ok++;
      }
      final exact = ok == want.length && got.length == want.length;
      final result = scoreHand(got.where((c) => c != 'bunga').toList());
      n++;
      hands += exact ? 1 : 0;
      good += ok;
      total += want.length;
      ms += out.elapsed.inMilliseconds;
      _log('$name ${got.length}/${want.length} benar $ok ${exact ? "TEPAT" : "SALAH"} '
          '${out.elapsed.inMilliseconds} ms fan=${result.isWin ? result.totalFan : "-"} | ${got.join(" ")}');
    }
    _log('TOTAL ubin $good/$total, tangan tepat $hands/$n, rata-rata ${n == 0 ? 0 : ms ~/ n} ms');
  }

  @override
  Widget build(BuildContext context) => Scaffold(
        appBar: AppBar(title: const Text('Verifikasi classical')),
        body: ListView(
          padding: const EdgeInsets.all(8),
          children: [for (final l in _lines) Text(l, style: const TextStyle(fontSize: 11))],
        ),
      );
}
