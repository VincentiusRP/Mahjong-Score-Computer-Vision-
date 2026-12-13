# mahjong_scorer

Package Dart murni (tanpa dependensi) untuk aplikasi Skor Mahjong:

| File | Isi |
|---|---|
| `lib/src/tiles.dart` | Kode ubin (`3m`, `east`, `bunga`), nama, label Tionghoa |
| `lib/src/decompose.dart` | Semua cara memecah tangan: 4 set + 1 pasang, 7 pasang, 13 yatim, termasuk kong |
| `lib/src/scorer.dart` | `scoreHand()`: fan, susunan set, penjelasan; atau apa yang kurang kalau belum menang |
| `lib/src/postprocess.dart` | Keluaran YOLO → ubin satu deretan (port `../postprocess.py`) |
| `lib/src/repair.dart` | Pilih tangan valid dari tebakan classifier (port `../repair.py`) |

## Aturan (mode pemula)

Hanya pola yang terlihat dari ubin. Angin kursi/ronde, cara menang, dan bunga tidak dihitung.

| Pola | Fan |
|---|---|
| Tangan biasa 雞糊 | 0 |
| Semua urutan 平糊 (pasangan bebas) | 1 |
| Tiga naga / tiga angin (per set) | 1 |
| Semua kembar tiga 對對糊 | 3 |
| Satu jenis campur 混一色 | 3 |
| Tujuh pasang 七對子 | 4 |
| Tiga naga kecil 小三元 | 5 |
| Satu jenis murni 清一色 | 7 |
| Tiga naga besar 大三元 | 8 |
| Tangan batas (13 yatim, semua kehormatan, semua 1-9, sembilan gerbang, empat angin, empat kong) | 10 |

Aturan rumah yang dipakai (dikonfirmasi 13 Des 2026):

- 小三元/大三元 sudah termasuk fan set naganya; tidak ditambah lagi.
- Di 七對子, empat ubin sama dihitung dua pasang.
- 七對子 bisa ditumpuk dengan 混一色/清一色. Total maksimal 10 fan.

## Pakai

```dart
final r = scoreHand(['2m','3m','4m','5m','6m','7m','9m','9m',
                     'east','east','east','red','red','red']);
print(r.totalFan); // 5
```

```bat
dart run bin\score.dart 2m 3m 4m 5m 6m 7m 9m 9m east east east red red red [--json]
dart test
```
