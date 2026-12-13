/// Ubin mahjong HK sebagai indeks 0..33.
///
///  0..8   = 1..9 karakter (萬, "m")
///  9..17  = 1..9 bambu    (條, "s")
/// 18..26  = 1..9 bulatan  (筒, "p")
/// 27..30  = angin timur, selatan, barat, utara
/// 31..33  = naga merah, hijau, putih
///
/// Kode teks sama dengan nama kelas model YOLO ("1m", "east", "red", ...).
library;

const int kTileTypes = 34;

enum Suit { m, s, p }

const _suitLetters = ['m', 's', 'p'];
const _honorCodes = ['east', 'south', 'west', 'north', 'red', 'green', 'white'];

const _suitNames = {'m': 'karakter', 's': 'bambu', 'p': 'bulatan'};
const _suitChars = {'m': '萬', 's': '條', 'p': '筒'};
const _honorNames = [
  'angin timur', 'angin selatan', 'angin barat', 'angin utara',
  'naga merah', 'naga hijau', 'naga putih',
];
const _honorChars = ['東', '南', '西', '北', '中', '發', '白'];

/// Kelas model untuk bunga/musim: dideteksi lalu diabaikan untuk skor.
const String kFlowerCode = 'bunga';

bool isSuited(int t) => t < 27;
bool isHonor(int t) => t >= 27;
bool isWind(int t) => t >= 27 && t <= 30;
bool isDragon(int t) => t >= 31;
bool isTerminal(int t) => isSuited(t) && (t % 9 == 0 || t % 9 == 8);

/// 0 = m, 1 = s, 2 = p; -1 untuk honor.
int suitOf(int t) => isSuited(t) ? t ~/ 9 : -1;

/// Angka 1..9 untuk ubin angka; 0 untuk honor.
int rankOf(int t) => isSuited(t) ? t % 9 + 1 : 0;

/// "3m" -> 2, "east" -> 27. Melempar [FormatException] untuk kode tak dikenal.
int parseTile(String code) {
  final c = code.trim().toLowerCase();
  final h = _honorCodes.indexOf(c);
  if (h >= 0) return 27 + h;
  if (c.length == 2) {
    final n = int.tryParse(c[0]);
    final s = _suitLetters.indexOf(c[1]);
    if (n != null && n >= 1 && n <= 9 && s >= 0) return s * 9 + n - 1;
  }
  throw FormatException('Kode ubin tidak dikenal: "$code"');
}

String tileCode(int t) =>
    isSuited(t) ? '${rankOf(t)}${_suitLetters[suitOf(t)]}' : _honorCodes[t - 27];

/// Nama untuk penjelasan, mis. "3 karakter", "naga merah".
String tileName(int t) =>
    isSuited(t) ? '${rankOf(t)} ${_suitNames[_suitLetters[suitOf(t)]]}' : _honorNames[t - 27];

/// Nama jenis angka, mis. "karakter".
String suitName(int suit) => _suitNames[_suitLetters[suit]]!;

/// Huruf Tionghoa jenis angka, mis. "萬".
String suitChar(int suit) => _suitChars[_suitLetters[suit]]!;

/// Label singkat, mis. "3 萬", "中".
String tileLabel(int t) =>
    isSuited(t) ? '${rankOf(t)} ${_suitChars[_suitLetters[suitOf(t)]]}' : _honorChars[t - 27];
