/// Hitung fan tangan mahjong HK, mode pemula (sesuai PRD):
/// tanpa angin kursi/ronde, tanpa cara menang, bunga diabaikan,
/// tiga angin apa saja = 1 fan, tujuh pasang = 4 fan, maksimum 10 fan.
library;

import 'decompose.dart';
import 'tiles.dart';

const int kMaxFan = 10;

/// Satu pola yang memberi fan, plus ubin mana yang membentuknya
/// (posisi di daftar input) supaya UI bisa menyorotnya.
class FanItem {
  final String id;
  final String name;
  final String nameCn;
  final int fan;
  final String explanation;

  /// Ubin utama pola ini (sorot kuning di UI).
  final List<int> main;

  /// Ubin pendukung, mis. angin/naga pada satu jenis campur (sorot putus-putus).
  final List<int> second;

  const FanItem({
    required this.id,
    required this.name,
    required this.nameCn,
    required this.fan,
    required this.explanation,
    this.main = const [],
    this.second = const [],
  });

  Map<String, Object?> toJson() => {
        'id': id,
        'name': name,
        'nameCn': nameCn,
        'fan': fan,
        'explanation': explanation,
        'main': main,
        'second': second,
      };

  @override
  String toString() => '$name ($nameCn) +$fan';
}

/// Satu set/pasangan/sisa, dengan posisi ubinnya di daftar input.
class TileGroup {
  /// "urutan", "tiga sama", "kong", "pasangan", atau "sisa".
  final String kind;
  final List<String> tiles;
  final List<int> positions;

  const TileGroup(this.kind, this.tiles, this.positions);

  Map<String, Object?> toJson() => {'kind': kind, 'tiles': tiles, 'positions': positions};

  @override
  String toString() => '$kind[${tiles.join(' ')}]';
}

/// Satu penukaran yang membuat tangan menang.
class Swap {
  final String remove;
  final List<String> add;
  const Swap(this.remove, this.add);

  Map<String, Object?> toJson() => {'remove': remove, 'add': add};
}

class NotWinInfo {
  /// Ringkasan, mis. "Kurang satu set lagi".
  final String headline;

  /// Saran, mis. "Ganti 8 萬 dengan 4 萬 atau 7 萬."
  final String hint;
  final List<TileGroup> done;
  final TileGroup? leftover;
  final List<Swap> swaps;

  const NotWinInfo({
    required this.headline,
    required this.hint,
    required this.done,
    required this.leftover,
    required this.swaps,
  });

  Map<String, Object?> toJson() => {
        'headline': headline,
        'hint': hint,
        'done': done.map((g) => g.toJson()).toList(),
        'leftover': leftover?.toJson(),
        'swaps': swaps.map((s) => s.toJson()).toList(),
      };
}

class ScoreResult {
  final bool isWin;
  final int totalFan;

  /// Tangan batas (langsung nilai maksimum).
  final bool isLimit;
  final List<FanItem> fans;
  final List<TileGroup> groups;
  final int flowersIgnored;

  /// Masalah input (jumlah ubin salah, >4 ubin sama, kode tak dikenal).
  final List<String> errors;
  final NotWinInfo? notWin;

  const ScoreResult({
    required this.isWin,
    required this.totalFan,
    this.isLimit = false,
    this.fans = const [],
    this.groups = const [],
    this.flowersIgnored = 0,
    this.errors = const [],
    this.notWin,
  });

  Map<String, Object?> toJson() => {
        'isWin': isWin,
        'totalFan': totalFan,
        'isLimit': isLimit,
        'fans': fans.map((f) => f.toJson()).toList(),
        'groups': groups.map((g) => g.toJson()).toList(),
        'flowersIgnored': flowersIgnored,
        'errors': errors,
        'notWin': notWin?.toJson(),
      };
}

/// Hitung fan dari daftar kode ubin, urut seperti di foto
/// (mis. keluaran model: ["2m", "3m", ..., "bunga", "red"]).
ScoreResult scoreHand(List<String> codes) {
  final errors = <String>[];
  final tiles = <int>[];
  final positions = <int>[]; // posisi input untuk tiap ubin di [tiles]
  var flowers = 0;
  for (var i = 0; i < codes.length; i++) {
    final c = codes[i].trim().toLowerCase();
    if (c == kFlowerCode) {
      flowers++;
      continue;
    }
    try {
      tiles.add(parseTile(c));
      positions.add(i);
    } on FormatException catch (e) {
      errors.add(e.message);
    }
  }

  final counts = countsOf(tiles);
  for (var t = 0; t < kTileTypes; t++) {
    if (counts[t] > 4) {
      errors.add('Ada ${counts[t]} ubin ${tileName(t)}, padahal maksimal 4. Kemungkinan ada yang salah baca.');
    }
  }
  if (tiles.length < 14 || tiles.length > 18) {
    errors.add('Terbaca ${tiles.length} ubin. Tangan menang butuh 14 ubin (+1 untuk tiap kong).');
  }
  if (errors.isNotEmpty) {
    return ScoreResult(isWin: false, totalFan: 0, flowersIgnored: flowers, errors: errors);
  }

  final decs = decompose(tiles);
  if (decs.isEmpty) {
    return ScoreResult(
      isWin: false,
      totalFan: 0,
      flowersIgnored: flowers,
      notWin: _notWin(tiles, positions),
    );
  }

  _Scored? best;
  for (final d in decs) {
    final s = _score(d, tiles, positions);
    if (best == null || s.total > best.total) best = s;
  }
  return ScoreResult(
    isWin: true,
    totalFan: best!.total,
    isLimit: best.isLimit,
    fans: best.items,
    groups: best.groups,
    flowersIgnored: flowers,
  );
}

class _Scored {
  final int total;
  final bool isLimit;
  final List<FanItem> items;
  final List<TileGroup> groups;
  _Scored(this.total, this.isLimit, this.items, this.groups);
}

String _kindName(MeldKind k) => switch (k) {
      MeldKind.chow => 'urutan',
      MeldKind.pong => 'tiga sama',
      MeldKind.kong => 'kong',
      MeldKind.pair => 'pasangan',
    };

/// Bagikan posisi input ke tiap set, sesuai urutan kemunculan di foto.
List<List<int>> _assign(List<Meld> melds, List<int> tiles, List<int> positions) {
  final pool = <int, List<int>>{};
  for (var i = 0; i < tiles.length; i++) {
    pool.putIfAbsent(tiles[i], () => []).add(positions[i]);
  }
  return [
    for (final m in melds) [for (final t in m.tiles) pool[t]!.removeAt(0)]
  ];
}

_Scored _score(Decomposition d, List<int> tiles, List<int> positions) {
  final all = List.of(positions);
  final counts = countsOf(tiles);
  final suits = {for (final t in tiles) if (isSuited(t)) suitOf(t)};
  final hasHonor = tiles.any(isHonor);

  if (d.form == HandForm.thirteenOrphans) {
    return _Scored(kMaxFan, true, [
      FanItem(
        id: 'thirteen_orphans', name: '13 yatim', nameCn: '十三么', fan: kMaxFan,
        explanation: 'Satu dari setiap ubin 1, 9, angin, dan naga, ditambah satu kembarannya. Tangan batas.',
        main: all),
    ], [TileGroup('13 yatim', tiles.map(tileCode).toList(), all)]);
  }

  final pos = _assign(d.melds, tiles, positions);
  final groups = [
    for (var i = 0; i < d.melds.length; i++)
      TileGroup(_kindName(d.melds[i].kind), d.melds[i].tiles.map(tileCode).toList(), pos[i])
  ];
  List<int> posOf(bool Function(Meld m) f) => [
        for (var i = 0; i < d.melds.length; i++)
          if (f(d.melds[i])) ...pos[i]
      ];
  List<int> posWhere(bool Function(int t) f) => [
        for (var i = 0; i < tiles.length; i++)
          if (f(tiles[i])) positions[i]
      ];

  final sets = d.form == HandForm.standard ? d.melds.take(4).toList() : <Meld>[];
  final pair = d.pair;
  final kongCount = sets.where((m) => m.kind == MeldKind.kong).length;
  final windTriplets = sets.where((m) => m.isTriplet && isWind(m.tile)).toList();
  final dragonTriplets = sets.where((m) => m.isTriplet && isDragon(m.tile)).toList();

  // --- tangan batas ---
  final limits = <FanItem>[];
  if (tiles.every(isHonor)) {
    limits.add(FanItem(
        id: 'all_honors', name: 'Semua kehormatan', nameCn: '字一色', fan: kMaxFan,
        explanation: 'Semua ubin angin dan naga, tanpa ubin angka. Tangan batas.', main: all));
  }
  if (tiles.every(isTerminal)) {
    limits.add(FanItem(
        id: 'all_terminals', name: 'Semua angka 1 dan 9', nameCn: '清么九', fan: kMaxFan,
        explanation: 'Semua ubin hanya angka 1 dan 9, tanpa angin atau naga. Tangan batas.', main: all));
  }
  if (d.form == HandForm.standard && suits.length == 1 && !hasHonor && kongCount == 0) {
    final s = suits.first;
    final r = [for (var k = 0; k < 9; k++) counts[s * 9 + k]];
    final gates = r[0] >= 3 && r[8] >= 3 && r.sublist(1, 8).every((c) => c >= 1);
    if (gates) {
      limits.add(FanItem(
          id: 'nine_gates', name: 'Sembilan gerbang', nameCn: '九子連環', fan: kMaxFan,
          explanation: 'Satu jenis ${suitName(s)}: 1-1-1, 2 sampai 8, 9-9-9, plus satu ubin lagi. Tangan batas.',
          main: all));
    }
  }
  if (windTriplets.length == 4) {
    limits.add(FanItem(
        id: 'big_four_winds', name: 'Empat angin besar', nameCn: '大四喜', fan: kMaxFan,
        explanation: 'Keempat angin semuanya jadi tiga sama. Tangan batas.',
        main: posOf((m) => m.isTriplet && isWind(m.tile))));
  } else if (windTriplets.length == 3 && pair != null && isWind(pair.tile)) {
    limits.add(FanItem(
        id: 'small_four_winds', name: 'Empat angin kecil', nameCn: '小四喜', fan: kMaxFan,
        explanation: 'Tiga angin jadi tiga sama, angin keempat jadi pasangan. Tangan batas.',
        main: posOf((m) => isWind(m.tile))));
  }
  if (kongCount == 4) {
    limits.add(FanItem(
        id: 'four_kongs', name: 'Empat kong', nameCn: '十八羅漢', fan: kMaxFan,
        explanation: 'Keempat set berupa kong (empat ubin sama). Tangan batas.',
        main: posOf((m) => m.kind == MeldKind.kong)));
  }
  if (limits.isNotEmpty) return _Scored(kMaxFan, true, limits, groups);

  // --- pola biasa ---
  final items = <FanItem>[];

  if (suits.length == 1) {
    final s = suits.first;
    if (!hasHonor) {
      items.add(FanItem(
          id: 'full_flush', name: 'Satu jenis murni', nameCn: '清一色', fan: 7,
          explanation: 'Semua ${tiles.length} ubin dari satu jenis saja: ${suitName(s)} ${suitChar(s)}.',
          main: all));
    } else {
      items.add(FanItem(
          id: 'half_flush', name: 'Satu jenis campur', nameCn: '混一色', fan: 3,
          explanation: 'Semua ubin angka dari satu jenis saja (${suitName(s)} ${suitChar(s)}), dicampur angin atau naga.',
          main: posWhere(isSuited), second: posWhere(isHonor)));
    }
  }

  if (d.form == HandForm.sevenPairs) {
    items.insert(0, FanItem(
        id: 'seven_pairs', name: 'Tujuh pasang', nameCn: '七對子', fan: 4,
        explanation: 'Tanganmu terdiri dari 7 pasang ubin kembar, bukan 4 set + 1 pasang.', main: all));
  } else {
    if (sets.every((m) => m.kind == MeldKind.chow)) {
      final ex = sets.first.tiles.map((t) => rankOf(t)).join('-');
      items.add(FanItem(
          id: 'all_chows', name: 'Semua urutan', nameCn: '平糊', fan: 1,
          explanation: 'Keempat set kamu berupa urutan angka, misalnya $ex.',
          main: posOf((m) => m.kind == MeldKind.chow)));
    }
    if (sets.every((m) => m.isTriplet)) {
      items.add(FanItem(
          id: 'all_pongs', name: 'Semua kembar tiga', nameCn: '對對糊', fan: 3,
          explanation: 'Keempat set kamu berupa tiga ubin yang sama, tanpa urutan.',
          main: posOf((m) => m.isTriplet)));
    }

    if (dragonTriplets.length == 3) {
      items.add(FanItem(
          id: 'big_three_dragons', name: 'Tiga naga besar', nameCn: '大三元', fan: 8,
          explanation: 'Ketiga naga (merah, hijau, putih) semuanya jadi tiga sama.',
          main: posOf((m) => m.isTriplet && isDragon(m.tile))));
    } else if (dragonTriplets.length == 2 && pair != null && isDragon(pair.tile)) {
      items.add(FanItem(
          id: 'small_three_dragons', name: 'Tiga naga kecil', nameCn: '小三元', fan: 5,
          explanation: 'Dua naga jadi tiga sama, dan ${tileName(pair.tile)} jadi pasangan.',
          main: posOf((m) => isDragon(m.tile))));
    } else {
      for (final m in dragonTriplets) {
        items.add(FanItem(
            id: 'dragon_pong', name: 'Tiga ${tileName(m.tile)}', nameCn: tileLabel(m.tile) * 3, fan: 1,
            explanation: 'Tiga ubin naga yang sama selalu dapat 1 fan.',
            main: posOf((x) => identical(x, m))));
      }
    }
    for (final m in windTriplets) {
      items.add(FanItem(
          id: 'wind_pong', name: 'Tiga ${tileName(m.tile)}', nameCn: tileLabel(m.tile) * 3, fan: 1,
          explanation: 'Tiga ubin angin yang sama juga dapat 1 fan.',
          main: posOf((x) => identical(x, m))));
    }
  }

  if (items.isEmpty) {
    items.add(const FanItem(
        id: 'chicken', name: 'Tangan biasa', nameCn: '雞糊', fan: 0,
        explanation: 'Tanganmu sudah menang, tapi tidak ada pola khusus.'));
  }
  final raw = items.fold<int>(0, (a, f) => a + f.fan);
  return _Scored(raw > kMaxFan ? kMaxFan : raw, false, items, groups);
}

NotWinInfo _notWin(List<int> tiles, List<int> positions) {
  // penukaran satu ubin yang langsung membuat menang
  final swaps = <Swap>[];
  final counts = countsOf(tiles);
  for (var out = 0; out < kTileTypes; out++) {
    if (counts[out] == 0) continue;
    final adds = <String>[];
    for (var add = 0; add < kTileTypes; add++) {
      if (add == out || counts[add] >= 4) continue;
      final next = List.of(tiles)
        ..remove(out)
        ..add(add);
      if (decompose(next).isNotEmpty) adds.add(tileCode(add));
    }
    if (adds.isNotEmpty) swaps.add(Swap(tileCode(out), adds));
  }

  final part = bestPartial(tiles);
  final pos = _assign(part.melds, tiles, positions);
  final done = [
    for (var i = 0; i < part.melds.length; i++)
      TileGroup(_kindName(part.melds[i].kind), part.melds[i].tiles.map(tileCode).toList(), pos[i])
  ];
  final used = {for (final p in pos) ...p};
  final leftPos = [for (final p in positions) if (!used.contains(p)) p];
  final leftover = part.leftover.isEmpty
      ? null
      : TileGroup('sisa', part.leftover.map(tileCode).toList(), leftPos);

  final setCount = part.melds.where((m) => m.kind != MeldKind.pair).length;
  final hasPair = part.melds.any((m) => m.kind == MeldKind.pair);
  final missingSets = (4 - setCount).clamp(0, 4);
  final headline = switch ((missingSets, hasPair)) {
    (0, false) => 'Kurang pasangan',
    (1, true) => 'Kurang satu set lagi',
    (1, false) => 'Kurang satu set dan pasangan',
    (final n, true) => 'Kurang $n set lagi',
    (final n, false) => 'Kurang $n set dan pasangan',
  };

  // saran paling masuk akal dulu: buang ubin yang memang tersisa,
  // lalu yang pilihan penggantinya paling banyak
  final leftCodes = part.leftover.map(tileCode).toSet();
  swaps.sort((a, b) {
    final la = leftCodes.contains(a.remove) ? 0 : 1, lb = leftCodes.contains(b.remove) ? 0 : 1;
    return la != lb ? la - lb : b.add.length - a.add.length;
  });

  String label(String code) => tileLabel(parseTile(code));
  String hint;
  if (swaps.isEmpty) {
    hint = 'Belum bisa menang hanya dengan mengganti satu ubin.';
  } else {
    final s = swaps.first;
    final adds = s.add.map(label).toList();
    final addText = adds.length == 1
        ? adds.first
        : '${adds.sublist(0, adds.length - 1).join(', ')} atau ${adds.last}';
    hint = 'Ganti ${label(s.remove)} dengan $addText.';
    if (swaps.length > 1) hint += ' Ada ${swaps.length - 1} pilihan lain juga.';
  }
  return NotWinInfo(headline: headline, hint: hint, done: done, leftover: leftover, swaps: swaps);
}
