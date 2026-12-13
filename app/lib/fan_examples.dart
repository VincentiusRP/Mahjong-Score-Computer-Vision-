/// Kartu contoh per pola (PRD F13): aturan dalam satu kalimat + satu contoh tangan.
/// Tiap contoh dicek di test/fan_examples_test.dart: scoreHand() harus menemukan pola itu.
library;

class FanExample {
  const FanExample(this.rule, this.tiles);

  /// Aturan pola untuk pemula.
  final String rule;

  /// Contoh tangan menang yang memenuhi pola ini.
  final List<String> tiles;
}

const Map<String, FanExample> kFanExamples = {
  'chicken': FanExample(
    'Tangan menang tanpa pola khusus: campuran urutan dan tiga sama dari beberapa jenis.',
    ['1m', '2m', '3m', '5p', '5p', '5p', '7s', '8s', '9s', '2m', '3m', '4m', '6p', '6p'],
  ),
  'all_chows': FanExample(
    'Keempat set berupa urutan (mis. 3-4-5 jenis yang sama). Pasangannya bebas.',
    ['1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '2m', '3m', '4m', '5p', '5p'],
  ),
  'dragon_pong': FanExample(
    'Tiga ubin naga yang sama (merah, hijau, atau putih). Tiap set naga +1 fan.',
    ['red', 'red', 'red', '1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '2m', '2m'],
  ),
  'wind_pong': FanExample(
    'Tiga ubin angin yang sama. Di mode pemula, tiap set angin +1 fan.',
    ['east', 'east', 'east', '1m', '2m', '3m', '4p', '5p', '6p', '7s', '8s', '9s', '2m', '2m'],
  ),
  'all_pongs': FanExample(
    'Keempat set berupa tiga ubin sama, tanpa urutan.',
    ['2m', '2m', '2m', '7p', '7p', '7p', '4s', '4s', '4s', '9m', '9m', '9m', '5s', '5s'],
  ),
  'half_flush': FanExample(
    'Semua ubin angka dari satu jenis saja, ditambah angin atau naga.',
    ['1s', '2s', '3s', '4s', '5s', '6s', '7s', '7s', '7s', 'east', 'east', 'east', 'north', 'north'],
  ),
  'seven_pairs': FanExample(
    'Tujuh pasang ubin, bukan 4 set + 1 pasang.',
    ['1m', '1m', '4m', '4m', '7p', '7p', '9p', '9p', '3s', '3s', 'east', 'east', 'green', 'green'],
  ),
  'small_three_dragons': FanExample(
    'Dua set naga dan pasangan dari naga ketiga.',
    ['red', 'red', 'red', 'green', 'green', 'green', 'white', 'white', '1m', '2m', '3m', '5p', '6p', '7p'],
  ),
  'full_flush': FanExample(
    'Semua 14 ubin dari satu jenis angka saja, tanpa angin atau naga.',
    ['1p', '2p', '3p', '4p', '5p', '6p', '7p', '8p', '9p', '2p', '2p', '2p', '5p', '5p'],
  ),
  'big_three_dragons': FanExample(
    'Tiga set naga: merah, hijau, dan putih.',
    ['red', 'red', 'red', 'green', 'green', 'green', 'white', 'white', 'white', '1m', '2m', '3m', '5p', '5p'],
  ),
  'small_four_winds': FanExample(
    'Tiga set angin dan pasangan dari angin keempat. Tangan batas.',
    ['east', 'east', 'east', 'south', 'south', 'south', 'west', 'west', 'west', 'north', 'north', '2m', '3m', '4m'],
  ),
  'big_four_winds': FanExample(
    'Empat set angin: timur, selatan, barat, utara. Tangan batas.',
    ['east', 'east', 'east', 'south', 'south', 'south', 'west', 'west', 'west', 'north', 'north', 'north', '2m', '2m'],
  ),
  'all_honors': FanExample(
    'Semua ubin angin dan naga, tanpa ubin angka. Tangan batas.',
    ['east', 'east', 'east', 'south', 'south', 'south', 'west', 'west', 'west', 'red', 'red', 'red', 'green', 'green'],
  ),
  'all_terminals': FanExample(
    'Semua ubin hanya angka 1 dan 9. Tangan batas.',
    ['1m', '1m', '1m', '9m', '9m', '9m', '1p', '1p', '1p', '9s', '9s', '9s', '1s', '1s'],
  ),
  'thirteen_orphans': FanExample(
    'Satu dari tiap angka 1 dan 9 di tiga jenis, tiap angin, tiap naga, plus satu kembar. Tangan batas.',
    ['1m', '9m', '1p', '9p', '1s', '9s', 'east', 'south', 'west', 'north', 'white', 'green', 'red', 'red'],
  ),
  'nine_gates': FanExample(
    'Satu jenis: 1-1-1, 2 sampai 8, 9-9-9, plus satu ubin jenis itu. Tangan batas.',
    ['1m', '1m', '1m', '2m', '3m', '4m', '5m', '6m', '7m', '8m', '9m', '9m', '9m', '5m'],
  ),
  'four_kongs': FanExample(
    'Empat kong (empat ubin sama) dan satu pasangan, total 18 ubin. Tangan batas.',
    ['1m', '1m', '1m', '1m', '5p', '5p', '5p', '5p', '9s', '9s', '9s', '9s', 'east', 'east', 'east', 'east', 'red', 'red'],
  ),
};
