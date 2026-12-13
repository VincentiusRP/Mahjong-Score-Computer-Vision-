/// Mesin skor mahjong Hong Kong, mode pemula.
///
/// ```dart
/// final r = scoreHand(['2m','3m','4m','5m','6m','7m','9m','9m',
///                      'east','east','east','red','red','red']);
/// print(r.totalFan); // 5
/// ```
library;

export 'src/decompose.dart' show Decomposition, HandForm, Meld, MeldKind, decompose, bestPartial, countsOf;
export 'src/scorer.dart';
export 'src/tiles.dart';
export 'src/postprocess.dart';
export 'src/repair.dart';
