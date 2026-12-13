/// Pakai: dart run bin/score.dart 2m 3m 4m ... red   (tambah --json untuk keluaran JSON)
import 'dart:convert';

import 'package:mahjong_scorer/mahjong_scorer.dart';

void main(List<String> args) {
  final json = args.contains('--json');
  final codes = args.where((a) => a != '--json').toList();
  final r = scoreHand(codes);
  if (json) {
    print(const JsonEncoder.withIndent('  ').convert(r.toJson()));
    return;
  }
  if (r.errors.isNotEmpty) {
    r.errors.forEach(print);
    return;
  }
  if (!r.isWin) {
    print('Belum menang: ${r.notWin!.headline}');
    print('  Sudah jadi: ${r.notWin!.done.join(', ')}');
    if (r.notWin!.leftover != null) print('  Sisa: ${r.notWin!.leftover}');
    print('  ${r.notWin!.hint}');
    return;
  }
  print('${r.totalFan} fan${r.isLimit ? ' (tangan batas)' : ''}');
  for (final f in r.fans) {
    print('  +${f.fan}  ${f.name} ${f.nameCn}: ${f.explanation}');
  }
  print('  Susunan: ${r.groups.join(', ')}');
  if (r.flowersIgnored > 0) print('  (${r.flowersIgnored} bunga diabaikan)');
}
